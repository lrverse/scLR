"""Recover per-(cell, TSS-or-TES) usage counts from an upstream BAM.

Long-read scRNA-seq's most direct ``5'``- and ``3'``-end signal:
each read's first aligned position (``reference_start`` in 0-based;
``reference_start + 1`` in 1-based) is a candidate **TSS** for that
molecule when the read's transcript is on the ``+`` strand, or a
candidate **TES** when on the ``-`` strand — and symmetrically for
the read's last aligned position. Short reads cannot do this
faithfully because each fragment only covers a sub-region of the
transcript; long reads see the whole molecule.

Algorithm (per gene)
--------------------
1. Fetch reads aligned to the gene's locus.
2. Per ``(cell, UMI)`` molecule, collect the read positions on the
   chosen end (``5'`` or ``3'``). The strand to pick comes from the
   gene's annotated strand, NOT ``read.is_reverse`` — the molecule's
   5' end is at a fixed genomic position regardless of how each PCR
   copy was sequenced.
3. Consensus position per molecule = ``int(median(positions))`` after
   an ``RN`` filter (``min_reads_per_umi``). Median is the right
   operator for continuous-valued evidence — majority vote is for
   discrete outcomes (used by editing / APA where the outcome IS a
   base / a site index).
4. **Peak calling** on the molecule consensus positions:

   - ``sites=None`` (default) — *de novo* greedy clustering with a
     ``cluster_window`` (50 bp by default). A new peak starts when a
     position is > ``cluster_window`` past the previous one. Clusters
     with fewer than ``min_reads_per_peak`` supporters are dropped.
   - ``sites=<DataFrame>`` — *annotated* mode. Each consensus position
     is assigned to the nearest annotated site (within
     ``cluster_window``); molecules with no site in range are dropped.

5. Build a per-``(cell, peak)`` count matrix. Each peak gets a row in
   ``var`` carrying genomic coordinates + peak-cluster bounds +
   ``n_supporting_reads`` + ``distance_to_annotated_tss`` (signed bp
   to the nearest catalog-annotated TSS for that gene, NaN when no
   annotated end is reachable).

The contract mirrors :func:`sclr.bam.recover_apa_from_bam` — both
produce cells × per-site sparse-int modalities under the addon §4.7
convention, with each var indexed by ``"<gene_id>:<tss|tes>:<position>:<strand>"``.
That symmetry lets the DTU machinery in :func:`sclr.tl.alt_tss_test`
reuse the same per-gene compositional test framework as
:func:`sclr.tl.apa_test`.

Sicelore-2 BAMs
---------------
sicelore-2 outputs use ``BC`` / ``U8`` tags rather than 10x's
``CB`` / ``UB``. Pass ``cb_tag="BC", ub_tag="U8"`` explicitly when
the BAM was produced by sicelore-2's ``umifound.bam`` stage.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable, Literal, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from sclr._constants import (
    LAYERS_TES, LAYERS_TSS, TES, TSS, VAR_TES_COLS, VAR_TSS_COLS,
)
from sclr._exceptions import CatalogError, ValidationError
from sclr.bam._bc import build_bam_bc_to_cell
from sclr.bam._io import open_bam
from sclr.bam._pysam import require_pysam
from sclr.core.longdata import LongData


__all__ = ["recover_tss_tes_from_bam"]


_END_MODE = Literal["5p", "3p"]


def recover_tss_tes_from_bam(
    ldata: LongData,
    bam_paths: "str | Path | dict[str, str | Path] | Iterable[str | Path]",
    *,
    end: _END_MODE = "5p",
    sites: Optional[pd.DataFrame] = None,
    cluster_window: int = 50,
    min_reads_per_peak: int = 5,
    min_reads_per_umi: int = 1,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    bc_strip_regex: str = r"-\d+$",
    min_mapq: int = 0,
    genes: Optional[Sequence[str]] = None,
    key: Optional[str] = None,
    write: bool = True,
) -> AnnData:
    """Walk the BAM(s) and produce / attach ``mod['tss']`` or ``mod['tes']``.

    Parameters
    ----------
    ldata
        :class:`LongData` with a :class:`TranscriptCatalog`. Cells come
        from ``ldata.gene.obs_names``.
    bam_paths
        BAM file path, an iterable of paths, or a ``{label -> path}``
        dict. Multiple paths are summed (one molecule still counts
        once because ``(cell, UMI)`` dedup is applied across the
        per-gene merge).
    end
        Which end of each molecule to recover. ``"5p"`` (default)
        produces a TSS modality; ``"3p"`` produces a TES modality.
        Strand-aware: for ``"5p"`` on a ``+`` gene the read's
        ``reference_start`` is the candidate position, while for a
        ``-`` gene it's ``reference_end`` (the genomic "5' end" of
        the transcript flips with strand, independent of the read's
        ``is_reverse`` flag).
    sites
        Optional annotated-site table with columns ``gene_id``,
        ``chrom``, ``position`` (1-based), and optionally ``strand``.
        When provided, molecules are assigned to the nearest site of
        the same ``gene_id`` within ``cluster_window`` bp; molecules
        without a site in range are dropped. When ``None`` (default),
        peaks are called de-novo from the molecule consensus positions.
    cluster_window
        Maximum distance (bp) between consecutive molecule consensus
        positions for them to be grouped into the same peak (de-novo
        mode) OR the maximum distance from a molecule's consensus
        position to an annotated site (annotated mode). Default 50 bp,
        the conventional CAGE-style TSS clustering window.
    min_reads_per_peak
        Drop peaks with fewer than this many supporting molecules.
        De-novo mode only — annotated peaks are kept regardless of
        support (so users can compare to a sparse panel).
    min_reads_per_umi
        Per-UMI RN filter; molecules with fewer than this many reads
        are dropped before the median position is taken.
    cb_tag, ub_tag
        BAM tags for cell barcode and UMI. 10x default ``CB`` / ``UB``;
        sicelore-2 uses ``BC`` / ``U8``.
    bc_strip_regex
        Forwarded to :func:`build_bam_bc_to_cell`.
    min_mapq
        Skip reads below this MAPQ.
    genes
        Optional subset of gene IDs to process. ``None`` (default)
        processes every gene in ``ldata.catalog.genes``.
    key
        Modality key to write into. ``None`` defaults to ``"tss"``
        when ``end="5p"`` and ``"tes"`` when ``end="3p"``.
    write
        When True (default), attach the result as ``ldata.mod[key]``
        in place. Always returns the AnnData regardless.

    Returns
    -------
    AnnData
        ``cells × sites`` sparse int32 with the contract-compliant
        ``var`` columns from :data:`VAR_TSS_COLS` /
        :data:`VAR_TES_COLS`. Layers ``"counts"`` (alias of ``X``) and
        ``"proportion"`` (per-(cell, gene)-normalized within-gene
        fraction) are populated.

    Raises
    ------
    CatalogError
        No catalog attached.
    ValidationError
        ``end`` not in ``{'5p', '3p'}``, ``cluster_window`` or
        ``min_reads_per_*`` not positive, ``sites`` malformed,
        ``genes`` contains unknown IDs, ``bam_paths`` empty.
    """
    if end not in ("5p", "3p"):
        raise ValidationError(
            f"recover_tss_tes_from_bam: end={end!r}; expected '5p' or '3p'."
        )
    if cluster_window <= 0:
        raise ValidationError(
            f"recover_tss_tes_from_bam: cluster_window={cluster_window}; "
            "must be > 0."
        )
    if min_reads_per_peak < 1:
        raise ValidationError(
            f"recover_tss_tes_from_bam: min_reads_per_peak={min_reads_per_peak}; "
            "must be ≥ 1."
        )
    if min_reads_per_umi < 1:
        raise ValidationError(
            f"recover_tss_tes_from_bam: min_reads_per_umi={min_reads_per_umi}; "
            "must be ≥ 1."
        )

    require_pysam()
    if not ldata.has_catalog:
        raise CatalogError(
            "recover_tss_tes_from_bam: ldata has no catalog. Build one "
            "via `TranscriptCatalog.from_gtf(...)` and assign to "
            "`ldata.catalog`."
        )
    cat = ldata.catalog

    # Resolve target modality key.
    if key is None:
        key = TSS if end == "5p" else TES
    elif key not in (TSS, TES):
        raise ValidationError(
            f"recover_tss_tes_from_bam: key={key!r}; expected one of "
            f"{TSS!r}, {TES!r}, or None."
        )

    pos_col = "tss_position" if end == "5p" else "tes_position"
    dist_col = (
        "distance_to_annotated_tss" if end == "5p"
        else "distance_to_annotated_tes"
    )

    # Resolve gene list (and validate sub-selection if given).
    if genes is None:
        gene_list = [str(g) for g in cat.genes.index]
    else:
        gene_list = [str(g) for g in genes]
        unknown = [g for g in gene_list if g not in cat.genes.index]
        if unknown:
            raise ValidationError(
                f"recover_tss_tes_from_bam: {len(unknown)} unknown gene_id(s) "
                f"(first: {unknown[:3]!r})."
            )

    # Validate annotated sites table.
    if sites is not None:
        _validate_sites_table(sites)

    # Build BC + chrom lookups (chrom lookup built per-BAM below).
    bam_paths_list = _coerce_bam_paths(bam_paths)
    cells = list(ldata.gene.obs_names)
    cell_to_idx = {c: i for i, c in enumerate(cells)}
    n_cells = len(cells)
    bam_bc_to_cell = build_bam_bc_to_cell(cells, strip_regex=bc_strip_regex)

    # ------------------------------------------------------------------
    # Pass 1 — walk BAM(s), accumulate per-(gene, cell, UMI) → [positions]
    # ------------------------------------------------------------------
    gene_strand: dict[str, str] = {}
    gene_chrom: dict[str, str] = {}
    gene_umi_positions: dict[str, dict[tuple[str, str], list[int]]] = {
        g: defaultdict(list) for g in gene_list
    }
    metrics: dict[str, int] = defaultdict(int)

    for bam_path in bam_paths_list:
        with open_bam(bam_path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            chrom_user_set = {
                str(cat.genes.loc[g, "chrom"]) for g in gene_list
            }
            chrom_map = bh.chrom_map(chrom_user_set)
            af = bh.af
            for gene_id in gene_list:
                gene_row = cat.genes.loc[gene_id]
                chrom_user = str(gene_row["chrom"])
                strand = str(gene_row["strand"])
                gene_strand[gene_id] = strand
                gene_chrom[gene_id] = chrom_user
                bam_chrom = chrom_map.get(chrom_user)
                if bam_chrom is None:
                    metrics[f"gene_chrom_unmapped:{chrom_user}"] += 1
                    continue
                gene_start = int(gene_row["start"])
                gene_end = int(gene_row["end"])
                fetch_start = max(0, gene_start - 1)
                fetch_end = gene_end
                store = gene_umi_positions[gene_id]
                for read in af.fetch(bam_chrom, fetch_start, fetch_end):
                    if read.is_unmapped or read.is_secondary or read.is_supplementary:
                        continue
                    if read.mapping_quality < min_mapq:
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
                    if not umi:
                        metrics["reads_empty_umi"] += 1
                        continue
                    pos = _compute_end_position(read, strand=strand, end=end)
                    store[(cell, umi)].append(pos)
                    metrics["reads_kept"] += 1

    # ------------------------------------------------------------------
    # Pass 2 — per gene: consensus → peak calling → matrix
    # ------------------------------------------------------------------
    coo_rows: list[int] = []
    coo_cols: list[int] = []
    coo_data: list[int] = []
    var_records: list[dict] = []

    site_counter = 0
    for gene_id in gene_list:
        umi_positions = gene_umi_positions[gene_id]
        if not umi_positions:
            continue
        # Per-(cell, UMI) consensus position.
        consensus: list[tuple[str, int]] = []
        for (cell, _umi), positions in umi_positions.items():
            if len(positions) < min_reads_per_umi:
                metrics["umi_below_min_reads"] += 1
                continue
            # Median over an integer sample → integer position.
            consensus.append((cell, int(np.median(positions))))
        if not consensus:
            continue

        chrom = gene_chrom[gene_id]
        strand = gene_strand[gene_id]
        anno_positions = _annotated_end_positions(cat, gene_id, end=end)

        # Peak calling.
        if sites is None:
            peaks = _greedy_peaks(
                positions=[p for _, p in consensus],
                cluster_window=cluster_window,
                min_reads_per_peak=min_reads_per_peak,
            )
        else:
            peaks = _annotated_peaks_for_gene(
                sites=sites, gene_id=gene_id,
                cluster_window=cluster_window,
            )
        if not peaks:
            continue

        # Assign molecules to peaks.
        per_peak_cell_counts: list[dict[str, int]] = [
            defaultdict(int) for _ in peaks
        ]
        per_peak_support = [0] * len(peaks)
        for cell, pos in consensus:
            idx = _assign_to_peak(pos, peaks)
            if idx is None:
                metrics["molecule_outside_peaks"] += 1
                continue
            per_peak_cell_counts[idx][cell] += 1
            per_peak_support[idx] += 1

        # Write rows. Skip peaks that ended up with zero support
        # after assignment (annotated peaks with no molecules in range).
        for k, peak in enumerate(peaks):
            if per_peak_support[k] == 0:
                continue
            site_id = (
                f"{gene_id}:{'tss' if end == '5p' else 'tes'}:"
                f"{peak['center']}:{strand}"
            )
            distance = _nearest_distance(peak["center"], anno_positions)
            var_records.append({
                "site_id": site_id,
                "gene_id": gene_id,
                "chrom": chrom,
                pos_col: int(peak["center"]),
                "strand": strand,
                "peak_start": int(peak["start"]),
                "peak_end": int(peak["end"]),
                "n_supporting_reads": int(per_peak_support[k]),
                dist_col: distance,
            })
            for cell, c in per_peak_cell_counts[k].items():
                coo_rows.append(cell_to_idx[cell])
                coo_cols.append(site_counter)
                coo_data.append(c)
            site_counter += 1

    # ------------------------------------------------------------------
    # Assemble AnnData
    # ------------------------------------------------------------------
    if site_counter == 0:
        # Empty result. Build a 0-column AnnData so downstream callers
        # can still index ldata.mod[key] without conditionals.
        X = sp.csr_matrix((n_cells, 0), dtype=np.int32)
        ordered_cols = list(VAR_TSS_COLS if end == "5p" else VAR_TES_COLS)
        var = pd.DataFrame(columns=ordered_cols)
        var.index.name = None
    else:
        X = sp.coo_matrix(
            (coo_data, (coo_rows, coo_cols)),
            shape=(n_cells, site_counter), dtype=np.int32,
        ).tocsr()
        var = pd.DataFrame(var_records).set_index("site_id")
        var.index.name = None
        # Order columns to match the modality contract; preserve any extras.
        contract_cols = list(VAR_TSS_COLS if end == "5p" else VAR_TES_COLS)
        ordered = [c for c in contract_cols if c in var.columns]
        extras = [c for c in var.columns if c not in contract_cols]
        var = var[ordered + extras]

    layers = {
        "counts": X.copy(),
        "proportion": _per_gene_proportion(X, var, end=end),
    }
    ad = AnnData(
        X=X,
        obs=pd.DataFrame(index=cells),
        var=var,
        layers=layers,
    )
    ad.uns["recovery_metrics"] = dict(metrics)
    ad.uns["recovery_params"] = {
        "end": end,
        "cluster_window": int(cluster_window),
        "min_reads_per_peak": int(min_reads_per_peak),
        "min_reads_per_umi": int(min_reads_per_umi),
        "cb_tag": cb_tag, "ub_tag": ub_tag,
        "min_mapq": int(min_mapq),
        "annotated_sites": sites is not None,
    }

    if write:
        # We can't go through ldata.mod[key] = ad directly when the
        # MuData has the v0.3 pull_on_update semantics, so use the
        # same idiom as the other bam.recover_* helpers.
        import mudata
        with mudata.set_options(pull_on_update=False):
            ldata.mod[key] = ad
            ldata.update()
    return ad


# ===========================================================================
# Internals
# ===========================================================================


def _coerce_bam_paths(bam_paths) -> list[Path]:
    if isinstance(bam_paths, (str, Path)):
        return [Path(bam_paths)]
    if isinstance(bam_paths, dict):
        if not bam_paths:
            raise ValidationError(
                "recover_tss_tes_from_bam: bam_paths dict is empty."
            )
        return [Path(v) for v in bam_paths.values()]
    out = [Path(p) for p in bam_paths]
    if not out:
        raise ValidationError(
            "recover_tss_tes_from_bam: bam_paths is empty."
        )
    return out


def _validate_sites_table(sites: pd.DataFrame) -> None:
    """Ensure the user-supplied annotated-sites table has the right shape."""
    required = ("gene_id", "chrom", "position")
    missing = [c for c in required if c not in sites.columns]
    if missing:
        raise ValidationError(
            f"recover_tss_tes_from_bam: annotated `sites` is missing "
            f"columns {missing!r}. Required: {list(required)!r}."
        )


def _compute_end_position(read, *, strand: str, end: _END_MODE) -> int:
    """Genomic position (1-based) of the molecule's chosen end.

    Strand-aware:

    - end='5p', strand='+': first aligned base   → reference_start + 1
    - end='5p', strand='-': last  aligned base   → reference_end
      (pysam's reference_end is 0-based exclusive == 1-based inclusive last)
    - end='3p', strand='+': last  aligned base   → reference_end
    - end='3p', strand='-': first aligned base   → reference_start + 1
    """
    if (end == "5p" and strand == "+") or (end == "3p" and strand == "-"):
        return int(read.reference_start) + 1
    return int(read.reference_end)


def _greedy_peaks(
    *,
    positions: list[int],
    cluster_window: int,
    min_reads_per_peak: int,
) -> list[dict]:
    """Greedy 1-D peak calling.

    Sort positions, walk left-to-right, start a new peak when the
    current position is more than ``cluster_window`` past the previous
    one. Peaks with fewer than ``min_reads_per_peak`` supporters are
    dropped.

    Each peak dict has ``start`` (leftmost position), ``end`` (rightmost
    position), ``center`` (int median of positions), and ``n_supporting``
    (cluster size).
    """
    if not positions:
        return []
    sorted_pos = sorted(positions)
    peaks: list[dict] = []
    cluster: list[int] = [sorted_pos[0]]
    for p in sorted_pos[1:]:
        if p - cluster[-1] <= cluster_window:
            cluster.append(p)
        else:
            peak = _finalize_cluster(cluster)
            if peak["n_supporting"] >= min_reads_per_peak:
                peaks.append(peak)
            cluster = [p]
    peak = _finalize_cluster(cluster)
    if peak["n_supporting"] >= min_reads_per_peak:
        peaks.append(peak)
    return peaks


def _finalize_cluster(cluster: list[int]) -> dict:
    return {
        "start": int(min(cluster)),
        "end": int(max(cluster)),
        "center": int(np.median(cluster)),
        "n_supporting": len(cluster),
    }


def _annotated_peaks_for_gene(
    *,
    sites: pd.DataFrame,
    gene_id: str,
    cluster_window: int,
) -> list[dict]:
    """For annotated mode: derive a peaks list from the user table.

    Each annotated site becomes a peak with ``[position − window/2,
    position + window/2]`` capture range; ``center`` is the annotated
    position itself.
    """
    sub = sites[sites["gene_id"].astype(str) == str(gene_id)]
    if sub.empty:
        return []
    half = cluster_window // 2
    peaks: list[dict] = []
    for _, row in sub.iterrows():
        pos = int(row["position"])
        peaks.append({
            "start": pos - half,
            "end": pos + half,
            "center": pos,
            "n_supporting": 0,
        })
    return peaks


def _assign_to_peak(pos: int, peaks: list[dict]) -> Optional[int]:
    """Return the index of the peak whose ``[start, end]`` window
    contains ``pos``, or None if no peak does. Linear scan since the
    per-gene peak count is small (~ 1-20)."""
    for i, peak in enumerate(peaks):
        if peak["start"] <= pos <= peak["end"]:
            return i
    return None


def _annotated_end_positions(catalog, gene_id: str, *, end: _END_MODE) -> list[int]:
    """Catalog-annotated TSS/TES positions for this gene (1-based)."""
    tx = catalog.transcripts
    sub = tx[tx["gene_id"].astype(str) == str(gene_id)]
    if sub.empty:
        return []
    starts = sub["start"].astype(int).to_numpy()
    ends = sub["end"].astype(int).to_numpy()
    strand = str(catalog.genes.loc[gene_id, "strand"])
    if (end == "5p" and strand == "+") or (end == "3p" and strand == "-"):
        return sorted(set(int(s) for s in starts))
    return sorted(set(int(e) for e in ends))


def _nearest_distance(pos: int, annotated: list[int]) -> float:
    """Signed bp from ``pos`` to the nearest annotated position; NaN
    if no annotation is available."""
    if not annotated:
        return float("nan")
    diffs = [pos - a for a in annotated]
    nearest = min(diffs, key=abs)
    return float(nearest)


def _per_gene_proportion(
    X: sp.csr_matrix, var: pd.DataFrame, *, end: _END_MODE,
) -> sp.csr_matrix:
    """Per-(cell, gene) within-gene proportion layer.

    Each site is normalised by the sum of sibling sites' counts in
    the same gene for the same cell. Sites with zero per-cell total
    stay 0 in this layer (not NaN — sparse storage convention).
    """
    if X.shape[1] == 0:
        return sp.csr_matrix(X.shape, dtype=np.float32)
    # Group columns by gene_id.
    gene_arr = var["gene_id"].astype(str).to_numpy()
    unique_genes, inv = np.unique(gene_arr, return_inverse=True)
    # Build a per-gene sum projector M (n_sites × n_genes).
    M = sp.csr_matrix(
        (np.ones(len(gene_arr), dtype=np.float32),
         (np.arange(len(gene_arr)), inv)),
        shape=(len(gene_arr), len(unique_genes)),
    )
    # cells × genes = X @ M (sum sibling-site counts per cell-gene).
    cell_gene_total = (X.astype(np.float32) @ M).toarray()
    # Expand back to cells × sites by inverse-of-inv.
    cell_total_per_site = cell_gene_total[:, inv]
    # Safe divide.
    X_dense = X.astype(np.float32).toarray()
    with np.errstate(divide="ignore", invalid="ignore"):
        prop = np.where(
            cell_total_per_site > 0,
            X_dense / cell_total_per_site,
            0.0,
        )
    return sp.csr_matrix(prop)
