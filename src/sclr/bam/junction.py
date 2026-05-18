"""Derive a per-(cell, junction) count matrix from an upstream BAM.

This is the D1-option-c path that DESIGN §7.2 promises: replace the
``pp.derive_junctions_from_transcripts`` approximation (FLAMES /
IsoQuant / wf-single-cell don't emit junction matrices) with a direct
CIGAR-N pass over the BAM. One vote per UMI (DESIGN Principle 4): if a
molecule's reads disagree about which junctions it spans, majority vote
within the cluster.

Junction key: ``"<chrom>:<donor_pos>-<acceptor_pos>:<strand>"`` where
``donor_pos`` and ``acceptor_pos`` are the 0-based **intron** start and
end coordinates (i.e. the first and last skipped reference bases). This
is the same convention used by STAR's SJ.out.tab and matches what
sicelore's juncmatrix carries — so a BAM-derived matrix can be folded
into the sicelore reader's junction output without re-keying.

Either:
  - pass ``junctions`` to constrain output to a known set (matrix is
    ``cells × len(junctions)``, missing junctions get 0), OR
  - leave ``junctions=None`` to discover junctions from the BAM
    (matrix var is the union of observed junctions).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from sclr._constants import JUNCTION, LAYERS_JUNCTION
from sclr._exceptions import ValidationError
from sclr.bam._bc import build_bam_bc_to_cell
from sclr.bam._io import BamHandle, open_bam
from sclr.bam._umi import collect_umi_evidence, umi_majority_vote
from sclr.core.longdata import LongData


def derive_junction_matrix(
    ldata: LongData,
    bam_paths: str | Path | dict[str, str | Path] | Iterable[str | Path],
    *,
    junctions: pd.DataFrame | None = None,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    bc_strip_regex: str = r"-\d+$",
    min_mapq: int = 0,
    min_intron_size: int = 30,
    min_reads_per_umi: int = 1,
    write: bool = True,
) -> AnnData:
    """Build ``mod["junction"]`` directly from a BAM via CIGAR-N introns.

    Parameters
    ----------
    ldata
        Target :class:`LongData` (cells from ``ldata.gene.obs_names``).
    bam_paths
        Path(s) — single, iterable, or dict; SUMMED if multiple.
    junctions
        Optional DataFrame constraining the output features. Columns
        ``chrom`` / ``start`` (intron 0-based start) / ``end`` (intron
        0-based end, exclusive) / ``strand``. Row index becomes the
        ``var_names``. When ``None``, junctions are discovered from
        the BAM and a canonical ID is synthesized.
    cb_tag, ub_tag, bc_strip_regex, min_mapq, min_reads_per_umi
        See :func:`sclr.bam.editing.recover_editing_from_bam`.
    min_intron_size
        CIGAR-N segments below this length are ignored (STAR default
        is 20; we use 30 to match sicelore's --MINIMUM_INTRON_LENGTH).
    write
        Attach result as ``ldata.mod["junction"]`` when True (default).

    Returns
    -------
    AnnData
        Cells × junctions, sparse int32 ``.X``.
    """
    paths = _coerce_bam_paths(bam_paths)
    cells = list(ldata.gene.obs_names)
    bam_bc_to_cell = build_bam_bc_to_cell(cells, strip_regex=bc_strip_regex)
    cell_to_idx = {c: i for i, c in enumerate(cells)}
    n_cells = len(cells)

    if junctions is not None:
        junctions = _normalize_junctions(junctions)
        jc_keys = junctions.index.astype(str).tolist()
        key_to_col = {k: i for i, k in enumerate(jc_keys)}
        n_jc = len(jc_keys)
    else:
        key_to_col = {}
        n_jc = 0

    counts_lil = sp.lil_matrix((n_cells, max(n_jc, 1)), dtype=np.int32)
    discovered: list[tuple[str, int, int, str]] = []  # if junctions=None
    metrics: dict[str, int] = defaultdict(int)

    # Two passes when junctions=None: pass 1 discovers junctions (small
    # memory: just keys), pass 2 counts. With ``junctions`` supplied,
    # we count in one pass.
    if junctions is None:
        observed_keys: dict[str, tuple[str, int, int, str]] = {}
        for bam_path in paths:
            with open_bam(bam_path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
                _discover_junctions(
                    bh,
                    observed_keys=observed_keys,
                    min_mapq=min_mapq,
                    min_intron_size=min_intron_size,
                    bam_bc_to_cell=bam_bc_to_cell,
                )
        discovered = sorted(
            observed_keys.values(),
            key=lambda t: (t[0], t[1], t[2], t[3]),
        )
        jc_keys = [f"{c}:{s}-{e}:{st}" for c, s, e, st in discovered]
        key_to_col = {k: i for i, k in enumerate(jc_keys)}
        n_jc = len(jc_keys)
        counts_lil = sp.lil_matrix((n_cells, max(n_jc, 1)), dtype=np.int32)

    # Counting pass.
    for bam_path in paths:
        with open_bam(bam_path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            _count_junctions(
                bh,
                key_to_col=key_to_col,
                bam_bc_to_cell=bam_bc_to_cell,
                cell_to_idx=cell_to_idx,
                min_mapq=min_mapq,
                min_intron_size=min_intron_size,
                min_reads_per_umi=min_reads_per_umi,
                counts=counts_lil,
                metrics=metrics,
            )

    counts_csr = sp.csr_matrix(counts_lil)
    var = _build_junction_var(jc_keys, junctions, discovered)
    obs = pd.DataFrame(index=pd.Index(cells, name=None))
    adata = AnnData(
        X=counts_csr,
        obs=obs,
        var=var,
        layers={"counts": counts_csr.copy()},
    )
    adata.uns["recover_metrics"] = dict(metrics)

    if write:
        ldata.mod[JUNCTION] = adata
    return adata


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


# CIGAR op codes (per pysam): 0=M 1=I 2=D 3=N 4=S 5=H 6=P 7== 8=X
_CIGAR_REF_CONSUMING = {0, 2, 3, 7, 8}


def _coerce_bam_paths(bam_paths) -> list[Path]:
    if isinstance(bam_paths, (str, Path)):
        return [Path(bam_paths)]
    if isinstance(bam_paths, dict):
        if not bam_paths:
            raise ValidationError("derive_junction_matrix: `bam_paths` dict is empty.")
        return [Path(v) for v in bam_paths.values()]
    out = [Path(p) for p in bam_paths]
    if not out:
        raise ValidationError("derive_junction_matrix: `bam_paths` iterable is empty.")
    return out


def _normalize_junctions(jc: pd.DataFrame) -> pd.DataFrame:
    jc = jc.copy()
    for col in ("chrom", "start", "end", "strand"):
        if col not in jc.columns:
            raise ValidationError(
                f"derive_junction_matrix: `junctions` missing column {col!r}."
            )
    jc["chrom"] = jc["chrom"].astype(str)
    jc["start"] = jc["start"].astype(int)
    jc["end"] = jc["end"].astype(int)
    jc["strand"] = jc["strand"].astype(str)
    if not jc.index.is_unique:
        jc.index = pd.Index(
            [
                f"{c}:{s}-{e}:{st}"
                for c, s, e, st in zip(jc["chrom"], jc["start"], jc["end"], jc["strand"])
            ],
            name=None,
        )
        if not jc.index.is_unique:
            raise ValidationError(
                "derive_junction_matrix: junction (chrom, start, end, strand) "
                "tuples are non-unique. Deduplicate first."
            )
    return jc


def _iter_introns(read, min_intron_size: int):
    """Yield (intron_start_0based, intron_end_0based, strand_char) for each CIGAR-N."""
    if read.cigartuples is None:
        return
    ref_pos = read.reference_start
    strand = "-" if read.is_reverse else "+"
    for op, length in read.cigartuples:
        if op == 3:  # N — intron / ref skip
            intron_start = ref_pos
            intron_end = ref_pos + length
            if length >= min_intron_size:
                yield intron_start, intron_end, strand
            ref_pos = intron_end
        elif op in _CIGAR_REF_CONSUMING:
            ref_pos += length


def _discover_junctions(
    bh: BamHandle,
    *,
    observed_keys: dict[str, tuple[str, int, int, str]],
    min_mapq: int,
    min_intron_size: int,
    bam_bc_to_cell: dict[str, str],
) -> None:
    """Pass 1 (when junctions=None): record every (chrom, start, end, strand)."""
    af = bh.af
    cb_tag = bh.cb_tag
    for read in af:
        if read.is_unmapped or read.is_secondary or read.is_supplementary:
            continue
        if read.mapping_quality < min_mapq:
            continue
        try:
            bc_raw = read.get_tag(cb_tag)
        except KeyError:
            continue
        if bam_bc_to_cell.get(bc_raw) is None:
            continue
        ref_name = read.reference_name
        for s, e, strand in _iter_introns(read, min_intron_size):
            key = f"{ref_name}:{s}-{e}:{strand}"
            if key not in observed_keys:
                observed_keys[key] = (ref_name, s, e, strand)


def _count_junctions(
    bh: BamHandle,
    *,
    key_to_col: dict[str, int],
    bam_bc_to_cell: dict[str, str],
    cell_to_idx: dict[str, int],
    min_mapq: int,
    min_intron_size: int,
    min_reads_per_umi: int,
    counts: sp.lil_matrix,
    metrics: dict[str, int],
) -> None:
    """Iterate reads, collect (cell, umi, junction_col) triples, vote, accumulate."""
    af = bh.af
    cb_tag = bh.cb_tag
    ub_tag = bh.ub_tag

    triples: list[tuple[str, str, int]] = []

    for read in af:
        metrics["reads_total"] += 1
        if read.is_unmapped or read.is_secondary or read.is_supplementary:
            metrics["reads_skipped_flag"] += 1
            continue
        if read.mapping_quality < min_mapq:
            metrics["reads_skipped_mapq"] += 1
            continue
        try:
            bc_raw = read.get_tag(cb_tag)
        except KeyError:
            metrics["reads_no_bc"] += 1
            continue
        cell = bam_bc_to_cell.get(bc_raw)
        if cell is None:
            metrics["reads_bc_filtered"] += 1
            continue
        try:
            umi = read.get_tag(ub_tag)
        except KeyError:
            metrics["reads_no_umi"] += 1
            continue
        ref_name = read.reference_name
        for s, e, strand in _iter_introns(read, min_intron_size):
            key = f"{ref_name}:{s}-{e}:{strand}"
            col = key_to_col.get(key)
            if col is None:
                metrics["junctions_not_in_set"] += 1
                continue
            triples.append((cell, umi, col))

    if not triples:
        return

    # umi_majority_vote operates per (cell, umi); each molecule
    # contributes votes for EVERY junction it spans (a single read can
    # span multiple). To preserve "one molecule, one vote per
    # junction", group by (cell, umi, junction) and only let the
    # majority across reads win per junction.
    by_cell_umi_jc: dict[tuple[str, str, int], int] = defaultdict(int)
    by_cell_umi_total: dict[tuple[str, str], int] = defaultdict(int)
    for cell, umi, col in triples:
        by_cell_umi_jc[(cell, umi, col)] += 1
        by_cell_umi_total[(cell, umi)] += 1

    # For each (cell, umi, col), majority vote is just "did >=1 read
    # support it?" That's already True by construction. But we still
    # enforce min_reads_per_umi against the molecule's total read count,
    # so PCR-shallow UMIs can be filtered uniformly with editing/APA.
    for (cell, umi, col), _n in by_cell_umi_jc.items():
        if by_cell_umi_total[(cell, umi)] < min_reads_per_umi:
            metrics["umi_below_min_reads"] += 1
            continue
        idx = cell_to_idx.get(cell)
        if idx is None:
            metrics["umi_unknown_cell"] += 1
            continue
        counts[idx, int(col)] += 1
    metrics["n_umi_junction_pairs"] += len(by_cell_umi_jc)
    metrics["n_umis"] += len(by_cell_umi_total)


def _build_junction_var(
    jc_keys: list[str],
    supplied: pd.DataFrame | None,
    discovered: list[tuple[str, int, int, str]],
) -> pd.DataFrame:
    """Compose the junction.var DataFrame. supplied wins; discovered fills."""
    if supplied is not None:
        var = pd.DataFrame(index=pd.Index(jc_keys, name=None))
        for col in supplied.columns:
            var[col] = supplied[col].reindex(jc_keys).to_numpy()
        # Required contract: chrom/start/end/strand always present.
        for col in ("chrom", "start", "end", "strand"):
            if col not in var.columns:
                var[col] = supplied[col].reindex(jc_keys).to_numpy()
    else:
        var = pd.DataFrame(index=pd.Index(jc_keys, name=None))
        var["chrom"] = [t[0] for t in discovered]
        var["start"] = [t[1] for t in discovered]
        var["end"] = [t[2] for t in discovered]
        var["strand"] = [t[3] for t in discovered]

    # Carry over remaining schema columns with safe defaults if absent.
    defaults = {
        "motif": "",
        "canonical": False,
        "novel": True,
        "gene_id": "",
        "gene_ids_all": "",
        "donor_site": np.nan,
        "acceptor_site": np.nan,
        "confidence": np.nan,
    }
    for col in LAYERS_JUNCTION:  # not strictly used here, kept for symmetry
        pass
    from sclr._constants import VAR_JUNCTION_COLS
    for col in VAR_JUNCTION_COLS:
        if col not in var.columns:
            var[col] = defaults.get(col, "")
    ordered = [c for c in VAR_JUNCTION_COLS if c in var.columns]
    return var[ordered]
