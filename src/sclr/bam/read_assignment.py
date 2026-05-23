"""Per-read transcript identity from a long-read BAM.

Walks the BAM and, for each read, matches its CIGAR-N intron set
against each catalog transcript's annotated intron set (via
``catalog.tx2junctions``). The best-matching transcript is the one
with the highest **Jaccard similarity** between the read's intron set
and the transcript's intron set, restricted to transcripts of the
gene whose locus the read falls within.

Use cases
---------
- **QC**: how cleanly do reads map to annotated transcripts? Bulk
  ambiguity / novelty rates expose pipeline issues (poor catalog,
  3'-truncated reads, novel isoforms).
- **Building a "second opinion"** transcript modality alongside
  sicelore-2 / FLAMES quantification.
- **Input to other tools** that need per-molecule transcript identity
  (per-cell isoform diversity, custom velocity, allele-resolved
  splicing).

What "matches" means
--------------------
For a read with intron set ``R`` and a candidate transcript with
catalog intron set ``T``:

  jaccard(R, T)  =  |R ∩ T|  /  |R ∪ T|

The read is assigned to whichever transcript has the highest Jaccard.
Three flags annotate the result:

- ``is_ambiguous`` — multiple transcripts tie for the best Jaccard
  (and the top score is strictly less than 1.0; a Jaccard-1 match is
  unambiguous by definition).
- ``is_novel`` — the best Jaccard is below ``min_match_score`` (no
  catalog transcript explains this read's introns well), OR the read
  has at least one intron not in the catalog's gene-level intron set.
- ``n_matched`` — size of ``R ∩ T_best``.
- ``match_score`` — the Jaccard value at the best match.

Single-exon reads (``|R| == 0``) match any single-exon transcript at
Jaccard 1.0 by convention — also unambiguous when the gene has one
mono-exonic transcript and ambiguous when it has several.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from sclr._exceptions import CatalogError, ValidationError
from sclr.bam._bc import build_bam_bc_to_cell
from sclr.bam._io import open_bam
from sclr.bam._pysam import require_pysam
from sclr.bam.junction import _iter_introns
from sclr.core.longdata import LongData


__all__ = ["assign_reads_to_transcripts"]


def assign_reads_to_transcripts(
    ldata: LongData,
    bam_paths: "str | Path | dict[str, str | Path] | Iterable[str | Path]",
    *,
    genes: Optional[Sequence[str]] = None,
    min_match_score: float = 0.5,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    bc_strip_regex: str = r"-\d+$",
    min_mapq: int = 0,
    min_intron_size: int = 30,
    dedupe_umi: bool = True,
    write: bool = False,
    key_added: str = "read_tx_assignment",
) -> pd.DataFrame:
    """Walk BAM and assign each long read to its best-matching catalog transcript.

    Parameters
    ----------
    ldata
        :class:`LongData` with a :class:`TranscriptCatalog`.
    bam_paths
        BAM file path, iterable, or ``{label -> path}`` dict.
    genes
        Optional subset of gene IDs to process. ``None`` (default)
        walks every gene in the catalog.
    min_match_score
        Below this Jaccard threshold, the read is marked
        ``is_novel=True`` and ``tx_id`` is set to ``""``.
        Default 0.5 (i.e., the best transcript must explain at least
        half the read's introns, by Jaccard).
    cb_tag, ub_tag
        BAM tags. 10x default ``CB`` / ``UB``; sicelore-2 ``BC`` / ``U8``.
    bc_strip_regex
        Strip suffix from ``obs_names`` to match BAM-stored barcodes.
    min_mapq
        Skip reads below this MAPQ.
    min_intron_size
        CIGAR-N segments below this length are not treated as introns.
    dedupe_umi
        When True (default), keep only the first read for each
        ``(gene, cell, UMI)`` triple. When False, every read is
        emitted (useful for raw-read QC).
    write
        When True, attach the result table at ``ldata.uns[key_added]``.
        Default False — the table is large per-read output, attaching
        it bloats the LongData.
    key_added
        ``ldata.uns`` key when ``write=True``.

    Returns
    -------
    pandas.DataFrame
        Long-form per-read table with columns:

        - ``read_id`` (str), ``cell`` (str), ``umi`` (str)
        - ``gene_id`` (str)
        - ``tx_id`` (str; empty when ``is_novel=True``)
        - ``match_score`` (float, Jaccard ∈ [0, 1])
        - ``n_catalog_introns`` — |T_best|
        - ``n_read_introns`` — |R|
        - ``n_matched`` — |R ∩ T_best|
        - ``is_ambiguous`` (bool)
        - ``is_novel`` (bool)

    Raises
    ------
    CatalogError
        ``ldata`` has no catalog.
    ValidationError
        ``min_match_score`` not in ``[0, 1]``; ``genes`` contains
        unknown IDs; ``bam_paths`` empty.
    """
    if not (0.0 <= min_match_score <= 1.0):
        raise ValidationError(
            f"assign_reads_to_transcripts: min_match_score="
            f"{min_match_score!r}; must be in [0, 1]."
        )

    require_pysam()
    if not ldata.has_catalog:
        raise CatalogError(
            "assign_reads_to_transcripts: ldata has no catalog. Build "
            "one via `TranscriptCatalog.from_gtf(...)` and assign to "
            "`ldata.catalog`."
        )
    cat = ldata.catalog

    # Resolve gene list (and validate).
    if genes is None:
        gene_list = [str(g) for g in cat.genes.index]
    else:
        gene_list = [str(g) for g in genes]
        unknown = [g for g in gene_list if g not in cat.genes.index]
        if unknown:
            raise ValidationError(
                f"assign_reads_to_transcripts: {len(unknown)} unknown "
                f"gene_id(s) (first: {unknown[:3]!r})."
            )

    # Per-gene catalog intron sets: gene_id → {tx_id → frozenset[(s, e)]}
    # Coords are 1-based intronic inclusive (matches the CIGAR-N
    # conversion below).
    gene_tx_introns = _build_per_gene_tx_intron_sets(cat, gene_list)
    if not gene_tx_introns:
        df = _empty_results_df()
        if write:
            ldata.uns[key_added] = {
                "params": _make_params(
                    bam_paths=bam_paths, genes=genes,
                    min_match_score=min_match_score,
                    cb_tag=cb_tag, ub_tag=ub_tag,
                    min_mapq=min_mapq, min_intron_size=min_intron_size,
                    dedupe_umi=dedupe_umi,
                ),
                "results": df,
            }
        return df

    paths = _coerce_bam_paths(bam_paths)
    cells = list(ldata.gene.obs_names)
    bam_bc_to_cell = build_bam_bc_to_cell(cells, strip_regex=bc_strip_regex)

    rows: list[dict] = []
    metrics: dict[str, int] = defaultdict(int)
    seen_umi: set[tuple[str, str, str]] = set()

    for bam_path in paths:
        with open_bam(bam_path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            chrom_user_set = {
                str(cat.genes.loc[g, "chrom"]) for g in gene_tx_introns
            }
            chrom_map = bh.chrom_map(chrom_user_set)
            af = bh.af
            for gene_id, tx_intron_sets in gene_tx_introns.items():
                gene_row = cat.genes.loc[gene_id]
                chrom_user = str(gene_row["chrom"])
                bam_chrom = chrom_map.get(chrom_user)
                if bam_chrom is None:
                    metrics[f"gene_chrom_unmapped:{chrom_user}"] += 1
                    continue
                gene_start_1b = int(gene_row["start"])
                gene_end_1b = int(gene_row["end"])
                fetch_start = max(0, gene_start_1b - 1)
                fetch_end = gene_end_1b
                # Gene-level intron pool for novel-junction detection.
                gene_pool = set()
                for s in tx_intron_sets.values():
                    gene_pool.update(s)

                for read in af.fetch(bam_chrom, fetch_start, fetch_end):
                    if read.is_unmapped or read.is_secondary or read.is_supplementary:
                        continue
                    if read.mapping_quality < min_mapq:
                        continue
                    try:
                        bc_raw = read.get_tag(cb_tag)
                    except KeyError:
                        continue
                    cell = bam_bc_to_cell.get(bc_raw)
                    if cell is None:
                        continue
                    try:
                        umi = read.get_tag(ub_tag)
                    except KeyError:
                        umi = ""
                    if dedupe_umi and umi:
                        key = (gene_id, cell, umi)
                        if key in seen_umi:
                            metrics["reads_umi_dup"] += 1
                            continue
                        seen_umi.add(key)
                    # 1-based intronic inclusive intron set from CIGAR-N
                    r_set: set[tuple[int, int]] = set()
                    for s_0b, e_0b_excl, _strand in _iter_introns(
                        read, min_intron_size,
                    ):
                        r_set.add((s_0b + 1, e_0b_excl))
                    novel_introns = r_set - gene_pool
                    best_tx, best_jaccard, best_overlap = _best_match(
                        r_set, tx_intron_sets,
                    )
                    is_ambiguous = _is_ambiguous(
                        r_set, tx_intron_sets,
                        best_jaccard=best_jaccard,
                    )
                    is_novel = (
                        best_jaccard < min_match_score
                        or len(novel_introns) > 0
                    )
                    tx_id = best_tx if (not is_novel) and best_tx else ""
                    rows.append({
                        "read_id": read.query_name,
                        "cell": cell, "umi": umi,
                        "gene_id": gene_id,
                        "tx_id": tx_id,
                        "match_score": float(best_jaccard),
                        "n_catalog_introns": (
                            len(tx_intron_sets[best_tx]) if best_tx else 0
                        ),
                        "n_read_introns": len(r_set),
                        "n_matched": int(best_overlap),
                        "is_ambiguous": bool(is_ambiguous),
                        "is_novel": bool(is_novel),
                    })
                    metrics["reads_assigned"] += 1

    if rows:
        df = pd.DataFrame(rows)
    else:
        df = _empty_results_df()

    if write:
        from sclr._constants import RESULT_SCHEMA_VERSION
        ldata.uns[key_added] = {
            "params": _make_params(
                bam_paths=bam_paths, genes=genes,
                min_match_score=min_match_score,
                cb_tag=cb_tag, ub_tag=ub_tag,
                min_mapq=min_mapq, min_intron_size=min_intron_size,
                dedupe_umi=dedupe_umi,
            ),
            "schema_version": str(RESULT_SCHEMA_VERSION),
            "source_modality": "<catalog+bam>",
            "feature_axis": "read",
            "results": df,
            "tables": {"results": df},
            "summary": {
                "n_reads_assigned": int(metrics.get("reads_assigned", 0)),
                "n_reads_unique": int((~df["is_novel"]).sum())
                if len(df) else 0,
                "n_reads_ambiguous": int(df["is_ambiguous"].sum())
                if len(df) else 0,
                "n_reads_novel": int(df["is_novel"].sum())
                if len(df) else 0,
                "metrics": dict(metrics),
            },
        }
    return df


# ===========================================================================
# Internals
# ===========================================================================


def _coerce_bam_paths(bam_paths) -> list[Path]:
    if isinstance(bam_paths, (str, Path)):
        return [Path(bam_paths)]
    if isinstance(bam_paths, dict):
        if not bam_paths:
            raise ValidationError(
                "assign_reads_to_transcripts: bam_paths dict is empty."
            )
        return [Path(v) for v in bam_paths.values()]
    out = [Path(p) for p in bam_paths]
    if not out:
        raise ValidationError(
            "assign_reads_to_transcripts: bam_paths is empty."
        )
    return out


def _build_per_gene_tx_intron_sets(
    catalog, gene_list: list[str],
) -> dict[str, dict[str, frozenset[tuple[int, int]]]]:
    """Per gene, per tx, the frozenset of catalog intron coord tuples.

    Coords are 1-based intronic inclusive (matching the CIGAR-N
    conversion). Built from ``catalog.tx2junctions`` ⊗
    ``catalog.junctions`` columns ``start`` / ``end``.
    """
    junc = catalog.junctions
    junc_coords = list(zip(
        junc["start"].astype(int).tolist(),
        junc["end"].astype(int).tolist(),
    ))
    tx2j = catalog.tx2junctions
    tx_ids = catalog.transcripts.index.astype(str).tolist()
    tx_gene = catalog.transcripts["gene_id"].astype(str).to_dict()

    target_set = set(gene_list)
    out: dict[str, dict[str, frozenset[tuple[int, int]]]] = defaultdict(dict)
    for i_tx, tx_id in enumerate(tx_ids):
        gene_id = tx_gene.get(tx_id)
        if gene_id not in target_set:
            continue
        row = tx2j[i_tx]
        # tx2junctions is CSR(bool); use .indices on the slice.
        cols = row.indices if hasattr(row, "indices") else np.nonzero(row.toarray()[0])[0]
        s = frozenset(junc_coords[c] for c in cols)
        out[gene_id][tx_id] = s
    return out


def _best_match(
    r_set: frozenset,
    tx_intron_sets: dict[str, frozenset[tuple[int, int]]],
) -> tuple[str, float, int]:
    """Return (best_tx_id, best_jaccard, n_overlap).

    Jaccard of empty-set vs empty-set is defined as 1.0 (both are mono-
    exonic — a perfect match). Jaccard of empty-vs-non-empty is 0.0.
    """
    best_tx = ""
    best_jaccard = -1.0
    best_overlap = 0
    for tx_id, t_set in tx_intron_sets.items():
        union = len(r_set | t_set)
        if union == 0:
            # both empty → mono-exonic match
            jaccard = 1.0
            overlap = 0
        else:
            overlap = len(r_set & t_set)
            jaccard = overlap / union
        if jaccard > best_jaccard:
            best_jaccard = jaccard
            best_tx = tx_id
            best_overlap = overlap
    return best_tx, float(max(best_jaccard, 0.0)), int(best_overlap)


def _is_ambiguous(
    r_set: frozenset,
    tx_intron_sets: dict[str, frozenset[tuple[int, int]]],
    *,
    best_jaccard: float,
) -> bool:
    """A read is ambiguous when multiple transcripts tie for the top
    Jaccard AND that top is strictly less than 1.0 (a Jaccard-1 match
    is unambiguous — the read's introns are exactly one transcript's).
    """
    if best_jaccard >= 1.0:
        # Even multiple tied 1.0's are ambiguous; this is a multi-iso
        # gene where >1 tx share the exact intron chain — uncommon but
        # real. Count them honestly.
        ties = 0
        for t_set in tx_intron_sets.values():
            union = len(r_set | t_set)
            if union == 0:
                j = 1.0
            else:
                j = len(r_set & t_set) / union
            if j >= 1.0 - 1e-9:
                ties += 1
                if ties >= 2:
                    return True
        return False
    if best_jaccard <= 0.0:
        return False
    ties = 0
    for t_set in tx_intron_sets.values():
        union = len(r_set | t_set)
        if union == 0:
            continue
        j = len(r_set & t_set) / union
        if abs(j - best_jaccard) < 1e-9:
            ties += 1
            if ties >= 2:
                return True
    return False


def _empty_results_df() -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "read_id", "cell", "umi", "gene_id", "tx_id",
        "match_score", "n_catalog_introns", "n_read_introns",
        "n_matched", "is_ambiguous", "is_novel",
    ])


def _make_params(**kwargs) -> dict:
    bp = kwargs.pop("bam_paths")
    if isinstance(bp, (str, Path)):
        bp_str = str(bp)
    elif isinstance(bp, dict):
        bp_str = {str(k): str(v) for k, v in bp.items()}
    else:
        bp_str = [str(p) for p in bp]
    return {"bam_paths": bp_str, **kwargs}
