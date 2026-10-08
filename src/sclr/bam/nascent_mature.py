"""Per-(cell, transcript) unspliced / spliced molecule counts from long reads.

A read is matched to the transcript whose annotated introns contain every
intron the read splices, preferring the transcript on which it leaves the
fewest introns retained. It is ``spliced`` when every intron of that
transcript it spans is excised and it enters none; ``unspliced`` when it
aligns through one. Reads of one (cell, UMI, transcript) vote by majority,
ties going to ``spliced``. The ``*_unique`` layers hold the molecules whose
best (retained, spliced) rank named exactly one transcript; compare
isoforms on those, since the tie-breaks hand every 3'-truncated read to
one isoform.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import groupby
from operator import itemgetter

import numpy as np
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData

from sclr._resolvers import gene_modality
from sclr.bam._blocks import _iter_introns
from sclr.bam._io import iter_gene_reads
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context, resolve_gene_ids
from sclr.bam.read_assignment import _build_per_gene_tx_intron_sets

__all__ = ["classify_nascent_mature"]

#: Aligned bases a read needs inside an intron it enters without spanning for
#: the intron to count as retained; smaller overlaps are alignment slop.
_PARTIAL_INTRON_MIN_BP = 10

_LAYERS = ("unspliced", "spliced", "unspliced_unique", "spliced_unique")
_METRIC_KEYS = (
    "reads_novel_introns", "reads_no_spanned_intron", "reads_intronic_only",
    "reads_exonic_in_other_transcript", "reads_classified", "reads_ambiguous_retention",
    "molecules_emitted", "molecules_spliced", "molecules_unspliced", "molecules_below_min_reads",
    "molecules_tx_unique",
)


def classify_nascent_mature(
    ldata: LongData,
    *,
    sample_col: str = "sample_name",
    genes: Sequence[str] | None = None,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    min_intron_size: int = 30,
    min_reads_per_umi: int = 1,
    aggregate_to_gene: bool = True,
    write: bool = True,
) -> tuple[AnnData, AnnData | None]:
    """Write ``unspliced`` / ``spliced`` (+ ``*_unique``) layers on the transcript modality.

    Parameters
    ----------
    ldata
        Container with a catalog, a ``transcript`` modality (its
        ``var_names`` are the feature axis; other transcripts are skipped)
        and BAM provenance.
    sample_col
        ``ldata.obs`` column naming the BAM each cell came from.
    genes
        Catalog gene ids to walk (default: all).
    cb_tag, ub_tag, min_mapq
        BAM tags and MAPQ floor.
    min_intron_size
        CIGAR-N skips shorter than this are not introns.
    min_reads_per_umi
        Minimum classified reads per molecule.
    aggregate_to_gene
        Also sum the layers per gene onto ``ldata.mod["gene"]``.
    write
        Attach the layers in place and the metrics to
        ``ldata.uns["nascent_mature_metrics"]``; otherwise return a copy
        of the transcript modality carrying them in its own ``uns``.

    Returns
    -------
    tuple
        ``(transcript_adata, gene_adata_or_None)``.
    """
    require_pysam()
    if min_reads_per_umi < 1:
        msg = f"min_reads_per_umi={min_reads_per_umi}; must be >= 1"
        raise ValueError(msg)
    if ldata.catalog is None:
        msg = "ldata has no catalog; assign TranscriptCatalog.from_gtf(...) to ldata.catalog"
        raise ValueError(msg)
    tx_ad = ldata.require("transcript")
    cat = ldata.catalog
    tx_names = list(tx_ad.var_names.astype(str))
    tx_to_idx = {t: i for i, t in enumerate(tx_names)}
    gene_tx_introns = {
        g: kept for g, tx_map in _build_per_gene_tx_intron_sets(cat, resolve_gene_ids(cat, genes)).items()
        if (kept := {t: s for t, s in tx_map.items() if t in tx_to_idx})
    }

    ctx = resolve_bam_context(ldata, sample_col=sample_col)
    layers = {k: sp.lil_matrix((ctx.n_cells, len(tx_names)), dtype=np.int32) for k in _LAYERS}
    metrics: dict[str, int] = defaultdict(int)
    reads = iter_gene_reads(
        ctx, cat.genes.loc[list(gene_tx_introns)], cb_tag=cb_tag, ub_tag=ub_tag,
        min_mapq=min_mapq, dedupe_umi=False, metrics=metrics,
    )
    for gene_id, gene_reads in groupby(reads, key=itemgetter(0)):
        _walk_gene(
            gene_reads, tx_intron_sets=gene_tx_introns[gene_id], cell_to_idx=ctx.cell_to_idx,
            tx_to_idx=tx_to_idx, min_intron_size=min_intron_size, min_reads_per_umi=min_reads_per_umi,
            layers=layers, metrics=metrics,
        )

    csr = {k: sp.csr_matrix(v) for k, v in layers.items()}
    summary = {f"n_{k}": int(metrics.get(k, 0)) for k in _METRIC_KEYS}
    out_tx = tx_ad if write else tx_ad.copy()
    for k, v in csr.items():
        out_tx.layers[k] = v
    if write:
        ldata.uns["nascent_mature_metrics"] = summary
    else:
        out_tx.uns["nascent_mature_metrics"] = summary
    gene_ad = _aggregate_to_gene(ldata, tx_ad, csr["unspliced"], csr["spliced"], write=write) if aggregate_to_gene else None
    return out_tx, gene_ad


def _walk_gene(
    reads,
    *,
    tx_intron_sets: dict[str, frozenset[tuple[int, int]]],
    cell_to_idx: dict[str, int],
    tx_to_idx: dict[str, int],
    min_intron_size: int,
    min_reads_per_umi: int,
    layers: dict[str, sp.lil_matrix],
    metrics: dict[str, int],
) -> None:
    """Classify one gene's reads, then emit one molecule per (cell, UMI, transcript) by majority."""
    # (cell_idx, umi, tx_idx) -> [n_spliced, n_unspliced, n_reads_identifying_tx_uniquely]
    votes: dict[tuple[int, str, int], list[int]] = {}
    gene_pool = frozenset().union(*tx_intron_sets.values())
    for _gene, read, cell, umi in reads:
        r_set = set(_iter_introns(read, min_intron_size))
        if not r_set <= gene_pool:
            metrics["reads_novel_introns"] += 1
            continue
        n_before = metrics["reads_intronic_only"] + metrics["reads_exonic_in_other_transcript"]
        match = _best_containment_match(
            r_set=r_set, r_start_1b=read.reference_start + 1, r_end_1b=read.reference_end,
            tx_intron_sets=tx_intron_sets, metrics=metrics,
        )
        if match is None:
            if metrics["reads_intronic_only"] + metrics["reads_exonic_in_other_transcript"] == n_before:
                metrics["reads_no_spanned_intron"] += 1
            continue
        best_tx, t_spanned, t_partial, ambiguous, tx_unique = match
        metrics["reads_ambiguous_retention"] += ambiguous
        metrics["reads_classified"] += 1
        is_spliced = not ((t_spanned - r_set) | t_partial)
        slot = votes.setdefault((cell_to_idx[cell], umi, tx_to_idx[best_tx]), [0, 0, 0])
        slot[0 if is_spliced else 1] += 1
        slot[2] += tx_unique

    for (c, _umi, t), (n_spl, n_uns, n_unique) in votes.items():
        if n_spl + n_uns < min_reads_per_umi:
            metrics["molecules_below_min_reads"] += 1
            continue
        kind = "spliced" if n_spl >= n_uns else "unspliced"
        layers[kind][c, t] += 1
        metrics[f"molecules_{kind}"] += 1
        if n_unique:
            layers[f"{kind}_unique"][c, t] += 1
            metrics["molecules_tx_unique"] += 1
        metrics["molecules_emitted"] += 1


def _best_containment_match(
    *,
    r_set: set[tuple[int, int]],
    r_start_1b: int,
    r_end_1b: int,
    tx_intron_sets: dict[str, frozenset[tuple[int, int]]],
    metrics: dict[str, int],
) -> tuple[str, frozenset[tuple[int, int]], frozenset[tuple[int, int]], bool, bool] | None:
    """Pick the transcript the read is most mature with respect to.

    A transcript T is compatible when ``r_set`` is a subset of its introns
    and the alignment overlaps one of its exons. Per compatible T,
    ``T_spanned`` are its introns inside ``[r_start, r_end]`` and
    ``T_partial`` the introns the alignment enters at one end by at least
    ``_PARTIAL_INTRON_MIN_BP`` bases. Candidates with neither are purely
    exonic readings. The best candidate has the fewest retained introns
    (``|T_spanned - r_set| + |T_partial|``), then the most spliced ones,
    then the most annotated introns, then comes first in catalog order.

    Returns
    -------
    None
        No candidate with an intron to judge; ``metrics`` gets
        ``reads_intronic_only`` (inside an intron of every candidate) or
        ``reads_exonic_in_other_transcript`` (retained on the best candidate
        but purely exonic on another).
    (tx_id, t_spanned, t_partial, ambiguous, tx_unique)
        ``ambiguous``: the best leaves nothing retained while another
        compatible T would. ``tx_unique``: exactly one transcript held the
        best (retained, spliced) rank.
    """
    best: tuple[str, int, int, int, frozenset, frozenset] | None = None
    max_retained = 0
    n_at_best = 0
    exonic_mature = False
    saw_intronic = False
    anchored = False
    for tx_id, t_introns in tx_intron_sets.items():
        if not r_set.issubset(t_introns):
            continue
        if any(s <= r_start_1b and r_end_1b <= e for (s, e) in t_introns):
            saw_intronic = True
            continue
        anchored = True
        t_spanned_set = frozenset((s, e) for (s, e) in t_introns if r_start_1b <= s and e <= r_end_1b)
        t_partial_set = frozenset(
            (s, e) for (s, e) in t_introns
            if (s < r_start_1b <= e and e - r_start_1b + 1 >= _PARTIAL_INTRON_MIN_BP)
            or (s <= r_end_1b < e and r_end_1b - s + 1 >= _PARTIAL_INTRON_MIN_BP)
        )
        if not t_spanned_set and not t_partial_set:
            exonic_mature = True
            continue
        n_spliced = len(r_set & t_spanned_set)
        n_retained = len(t_spanned_set) - n_spliced + len(t_partial_set)
        max_retained = max(max_retained, n_retained)
        cand = (tx_id, n_retained, n_spliced, len(t_introns), t_spanned_set, t_partial_set)
        if best is None or (cand[1] < best[1]) or (cand[1] == best[1] and cand[2] > best[2]):
            best = cand
            n_at_best = 1
        elif cand[1] == best[1] and cand[2] == best[2]:
            n_at_best += 1
            if cand[3] > best[3]:
                best = cand
    if best is None:
        if saw_intronic and not anchored:
            metrics["reads_intronic_only"] += 1
        return None
    tx_id, n_retained_best, _n_spliced, _n_total, t_spanned, t_partial = best
    if n_retained_best > 0 and exonic_mature:
        metrics["reads_exonic_in_other_transcript"] += 1
        return None
    return tx_id, t_spanned, t_partial, n_retained_best == 0 and max_retained > 0, n_at_best == 1


def _aggregate_to_gene(
    ldata: LongData, tx_ad: AnnData, unspliced: sp.csr_matrix, spliced: sp.csr_matrix, *, write: bool,
) -> AnnData:
    """Sum the transcript layers per ``var["gene_id"]`` onto ``mod["gene"].layers`` when ``write``."""
    if "gene_id" not in tx_ad.var.columns:
        msg = "aggregate_to_gene=True needs var['gene_id'] on the transcript modality"
        raise ValueError(msg)
    gene_ad = gene_modality(ldata)
    pos = gene_ad.var_names.get_indexer(tx_ad.var["gene_id"].astype(str))
    ok = pos >= 0
    tx_to_gene = sp.csr_matrix(
        (np.ones(int(ok.sum()), dtype=np.int32), (np.flatnonzero(ok), pos[ok])),
        shape=(tx_ad.n_vars, gene_ad.n_vars), dtype=np.int32,
    )
    if write:
        gene_ad.layers["unspliced"] = sp.csr_matrix((unspliced @ tx_to_gene).astype(np.int32))
        gene_ad.layers["spliced"] = sp.csr_matrix((spliced @ tx_to_gene).astype(np.int32))
    return gene_ad
