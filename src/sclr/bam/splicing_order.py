"""Order of intron excision across intron pairs of the same gene.

Each molecule spanning two annotated introns of a gene puts itself into
one of four buckets: both spliced (``n_ss``), only the 5' intron spliced
(``n_sr``), only the 3' intron spliced (``n_rs``), or both retained
(``n_rr``). A two-sided binomial test on ``n_sr`` vs ``n_rs`` tests
whether one intron is excised before the other.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import groupby
from operator import itemgetter
from typing import Literal

import numpy as np
import pandas as pd
from lrdata import LongData
from scipy.stats import binomtest

from sclr._stats._testing import bh_fdr
from sclr.bam._blocks import _iter_introns
from sclr.bam._io import (
    check_read_strand,
    collapse_umis,
    iter_gene_reads,
    require_gene_strands,
)
from sclr.bam._payload import write_pair_payload
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context, resolve_gene_ids

__all__ = ["splicing_order"]

_INDEX = ["gene_id", "intron_i", "intron_j"]
_COLUMNS = ["intron_i_order", "intron_j_order", "frac_spliced_i", "frac_spliced_j", "n_ss", "n_sr", "n_rs",
            "n_rr", "n_informative", "n_observed", "order_asymmetry", "p_value", "p_adj"]


def splicing_order(  # noqa: PLR0913
    ldata: LongData,
    *,
    sample_col: str = "sample_name",
    genes: Sequence[str] | None = None,
    min_reads_per_pair: int = 20,
    min_informative_per_pair: int = 5,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    min_intron_size: int = 30,
    min_anchor: int = 1,
    min_spliced_fraction: float = 0.5,
    strand: Literal["forward", "reverse"] | None = "forward",
    key_added: str = "splicing_order",
    write: bool = True,
) -> pd.DataFrame:
    """Test every non-overlapping intron pair of every gene for which intron is excised while the other is retained.

    Parameters
    ----------
    ldata
        Container with a catalog and BAM provenance.
    sample_col
        ``ldata.obs`` column naming the BAM each cell came from.
    genes
        Catalog gene ids to test (default: every gene with >= 2 introns).
    min_reads_per_pair
        Minimum molecules spanning both introns of a pair.
    min_informative_per_pair
        Minimum mixed-state molecules (``n_sr + n_rs``) for the test;
        below it ``order_asymmetry`` and ``p_value`` are NaN.
    cb_tag, ub_tag, min_mapq
        BAM tags and MAPQ floor.
    min_intron_size
        CIGAR-N skips shorter than this are not introns, and catalog
        introns shorter than this are left out: an annotated gap the
        aligner never opens would read as retained on every molecule.
    min_anchor
        Minimum aligned exon overhang (bp) required on BOTH sides of an
        intron to count a molecule as spanning it (default ``1`` prevents
        0-bp overhang intronic reads from being called retained).
    min_spliced_fraction
        An intron enters the pairs only when at least this fraction of
        all spanning molecules excise it. Catalog junctions are the union
        over isoforms, so this keeps minor-isoform introns out of the order;
        ``0.0`` keeps every intron. Ranks (``intron_*_order``) are over the
        kept introns. Overlapping mutually exclusive intron pairs are skipped.
    strand
        Orientation of the reads relative to their transcript: ``"forward"``
        keeps the reads aligned to the gene's strand (oriented long reads),
        ``"reverse"`` those on the opposite strand, ``None`` both.
        Gene strand in the catalog is always required to define 5'->3' order.
    key_added, write
        Write the payload to ``ldata.uns[key_added]``.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``(gene_id, intron_i, intron_j)`` (``chrom:start-end:strand``)
        with ``intron_i_order`` / ``intron_j_order`` (0-based 5'->3' rank),
        ``frac_spliced_i`` / ``frac_spliced_j`` (share of the molecules
        that splice or retain the intron which splice it),
        ``n_ss``, ``n_sr``, ``n_rs``, ``n_rr``, ``n_informative``,
        ``n_observed``, ``order_asymmetry`` (positive: ``i`` first),
        ``p_value`` and ``p_adj``.
    """
    for name, value in (("min_reads_per_pair", min_reads_per_pair), ("min_informative_per_pair", min_informative_per_pair),
                        ("min_intron_size", min_intron_size), ("min_anchor", min_anchor)):
        if value < 1:
            msg = f"{name}={value}; must be >= 1"
            raise ValueError(msg)
    if not 0.0 <= min_spliced_fraction <= 1.0:
        msg = f"min_spliced_fraction={min_spliced_fraction}; must be in [0, 1]"
        raise ValueError(msg)
    check_read_strand(strand)
    require_pysam()
    if ldata.catalog is None:
        msg = "ldata has no catalog; assign TranscriptCatalog.from_gtf(...) to ldata.catalog"
        raise ValueError(msg)
    cat = ldata.catalog
    gene_introns = _gene_intron_lists(cat, genes=genes, min_intron_size=min_intron_size)
    params = {"genes": genes, "min_reads_per_pair": min_reads_per_pair, "min_informative_per_pair": min_informative_per_pair,
              "cb_tag": cb_tag, "ub_tag": ub_tag, "min_mapq": min_mapq, "min_intron_size": min_intron_size,
              "min_anchor": min_anchor, "min_spliced_fraction": min_spliced_fraction, "strand": strand}

    rows: list[dict] = []
    metrics: dict[str, int] = defaultdict(int)
    if gene_introns:
        walk_genes = cat.genes.loc[list(gene_introns)].sort_values(["chrom", "start"], kind="mergesort")
        require_gene_strands(walk_genes, reason="5'->3' intron splicing order requires '+'/'-' gene strand")
        ctx = resolve_bam_context(ldata, sample_col=sample_col)

        def molecule(read) -> tuple[set, tuple[int, int]]:
            return set(_iter_introns(read, min_intron_size)), (int(read.reference_start), int(read.reference_end))

        reads = iter_gene_reads(ctx, walk_genes, strand=strand, cb_tag=cb_tag, ub_tag=ub_tag,
                                min_mapq=min_mapq, drop_no_umi=True, metrics=metrics)
        for gene_id, gene_reads in groupby(reads, key=itemgetter(0)):
            mols = collapse_umis(gene_reads, molecule, metrics=metrics)
            metrics["reads_kept"] += len(mols)
            rows.extend(_pair_rows(gene_id, gene_introns[gene_id], [m[0] for _c, _u, m in mols],
                                   [m[1] for _c, _u, m in mols], min_reads_per_pair=min_reads_per_pair,
                                   min_informative_per_pair=min_informative_per_pair,
                                   min_spliced_fraction=min_spliced_fraction,
                                   min_anchor=min_anchor))

    df = pd.DataFrame(rows)
    if rows:
        df["p_adj"] = bh_fdr(df["p_value"].to_numpy(dtype=float))
        df = df.set_index(_INDEX)
    else:
        df.index = pd.MultiIndex.from_tuples([], names=_INDEX)
    df = df.reindex(columns=_COLUMNS)

    if write:
        write_pair_payload(
            ldata, df, key_added, params=params,
            n_genes_tested=int(df.index.get_level_values("gene_id").nunique()),
            n_pairs_tested=len(df), metrics=dict(metrics),
        )
    return df


def _pair_rows(
    gene_id: str, info: dict, isets: list[set], spans: list[tuple[int, int]], *,
    min_reads_per_pair: int, min_informative_per_pair: int, min_spliced_fraction: float,
    min_anchor: int,
) -> list[dict]:
    """2x2 counts and the binomial test for every non-overlapping intron pair of one gene."""
    introns = info["introns_5p_3p"]
    if len(introns) < 2 or not isets:
        return []
    starts = np.array([s for s, _ in introns]) - 1   # 0-based half-open
    ends = np.array([e for _, e in introns])
    rs = np.array([a for a, _ in spans])
    re_ = np.array([b for _, b in spans])
    # Require >= min_anchor bp of flanking exon on both sides of the intron
    spanned = (rs[:, None] <= starts[None, :] - min_anchor) & (re_[:, None] >= ends[None, :] + min_anchor)
    col = {iv: k for k, iv in enumerate(introns)}
    cat_s = np.array([s for s, _ in introns])
    cat_e = np.array([e for _, e in introns])
    spliced = np.zeros_like(spanned)
    alt = np.zeros_like(spanned)            # an overlapping, different intron was excised
    ov_cache: dict[tuple[int, int], tuple[int | None, np.ndarray]] = {}
    for m, iset in enumerate(isets):
        for iv in iset:
            cached = ov_cache.get(iv)
            if cached is None:
                a, b = iv
                ov = (cat_s <= b) & (a <= cat_e)
                k = col.get(iv)
                if k is not None:
                    ov[k] = False
                cached = (k, ov)
                ov_cache[iv] = cached
            k, ov = cached
            if k is not None:
                spliced[m, k] = True
            if ov.any():
                alt[m] |= ov                    # every *other* catalog intron this excision overlaps
    S_all = spanned & spliced
    R_all = spanned & ~spliced & ~alt
    s_sum = S_all.sum(axis=0)
    n_sr_ = s_sum + R_all.sum(axis=0)
    n_spanned = spanned.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(n_sr_ > 0, s_sum / np.maximum(n_sr_, 1), np.nan)
        usage = np.where(n_spanned > 0, s_sum / np.maximum(n_spanned, 1), 0.0)
    keep = np.flatnonzero((n_sr_ > 0) & (usage >= min_spliced_fraction))
    if len(keep) < 2:
        return []
    introns = [introns[k] for k in keep]
    frac = frac[keep]
    S = S_all[:, keep].astype(np.float64)
    R = R_all[:, keep].astype(np.float64)
    n_ss = np.rint(S.T @ S).astype(np.int64)
    n_sr = np.rint(S.T @ R).astype(np.int64)
    n_rs = np.rint(R.T @ S).astype(np.int64)
    n_rr = np.rint(R.T @ R).astype(np.int64)

    rows = []
    for i, j in zip(*np.triu_indices(len(introns), k=1), strict=True):
        # Overlapping introns are mutually exclusive isoforms, never co-excisable on one molecule.
        if introns[i][0] <= introns[j][1] and introns[j][0] <= introns[i][1]:
            continue
        counts = int(n_ss[i, j]), int(n_sr[i, j]), int(n_rs[i, j]), int(n_rr[i, j])
        n_observed = sum(counts)
        if n_observed < min_reads_per_pair:
            continue
        n_inf = counts[1] + counts[2]
        if n_inf < min_informative_per_pair:
            asymmetry, p_value = float("nan"), float("nan")
        else:
            asymmetry = (counts[1] - counts[2]) / n_inf
            p_value = float(binomtest(counts[1], n_inf, p=0.5, alternative="two-sided").pvalue)
        rows.append({
            "gene_id": gene_id,
            "intron_i": _intron_id(info["chrom"], introns[i], info["strand"]),
            "intron_j": _intron_id(info["chrom"], introns[j], info["strand"]),
            "intron_i_order": int(i), "intron_j_order": int(j),
            "frac_spliced_i": float(frac[i]), "frac_spliced_j": float(frac[j]),
            "n_ss": counts[0], "n_sr": counts[1], "n_rs": counts[2], "n_rr": counts[3],
            "n_informative": n_inf, "n_observed": n_observed,
            "order_asymmetry": asymmetry, "p_value": p_value,
        })
    return rows


def _gene_intron_lists(catalog, *, genes: Sequence[str] | None, min_intron_size: int) -> dict[str, dict]:
    """Per gene with >= 2 introns: ``chrom``, ``strand`` and ``introns_5p_3p`` (1-based, in mRNA order)."""
    junc = catalog.junctions
    if "gene_id" not in junc.columns:
        msg = "catalog.junctions has no 'gene_id' column"
        raise ValueError(msg)
    gid = junc["gene_id"].fillna("").astype(str)
    start, end = junc["start"].astype(int), junc["end"].astype(int)
    keep = gid.ne("") & ((end - start + 1) >= min_intron_size)
    if genes is not None:
        wanted = set(resolve_gene_ids(catalog, genes))
        keep &= gid.isin(wanted)
    sub = pd.DataFrame({"gene_id": gid[keep], "start": start[keep], "end": end[keep]}).drop_duplicates()
    out: dict[str, dict] = {}
    for gene_id, grp in sub.groupby("gene_id", sort=False):
        introns = sorted(zip(grp["start"].tolist(), grp["end"].tolist(), strict=True))
        if len(introns) < 2:
            continue
        gene_row = catalog.genes.loc[gene_id]
        strand = str(gene_row["strand"])
        if strand == "-":
            # 5'SS -> 3'SS on minus strand is descending end, then descending start
            introns = sorted(introns, key=lambda t: (-t[1], -t[0]))
        out[gene_id] = {"chrom": str(gene_row["chrom"]), "strand": strand, "introns_5p_3p": introns}
    return out


def _intron_id(chrom: str, intron: tuple[int, int], strand: str) -> str:
    return f"{chrom}:{intron[0]}-{intron[1]}:{strand}"
