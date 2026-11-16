"""Spliced / retained states of intron pairs on molecules that span both introns.

For each ordered intron pair ``(i, j)`` of a gene (``i`` 5' of ``j``), the
molecules spanning both fall into spliced/spliced, spliced/retained,
retained/spliced and retained/retained; the two mixed states carry the
signal, and ``order_asymmetry = (n_sr - n_rs) / (n_sr + n_rs)`` with a
two-sided binomial p-value (BH over pairs). A molecule *retains* an intron
when it spans it without excising it or any intron overlapping it; a
molecule that excised an overlapping alternative intron (another splice
site, a skipped exon) made an isoform choice there, not an order, and is
not observed for that intron. Only introns of the gene's major form enter
the pairs: one spliced in fewer than ``min_spliced_fraction`` of the
molecules that splice or retain it is an intron of a minor isoform (or a
gap the aligner never opens) and would set every pair it enters to ±1.
On nascent RNA the asymmetry reads splicing order; on poly(A)-captured RNA
nearly every constitutive intron is excised, and it reads which intron of
the pair is retained. Results land on ``ldata.uns[key_added]``.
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
from sclr.bam._io import check_read_strand, collapse_umis, iter_gene_reads
from sclr.bam._payload import write_pair_payload
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context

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
    min_spliced_fraction: float = 0.5,
    strand: Literal["forward", "reverse"] | None = "forward",
    key_added: str = "splicing_order",
    write: bool = True,
) -> pd.DataFrame:
    """Test every intron pair of every gene for which intron is excised while the other is retained.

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
    min_spliced_fraction
        An intron enters the pairs only when at least this fraction of
        the molecules that splice or retain it splice it (molecules that
        excised an overlapping intron instead are not counted on either
        side). Catalog junctions are the union over isoforms, so this is
        what keeps a minor isoform's intron — spliced by few molecules,
        fully retained by the unspliced ones — out of the order; ``0.0``
        keeps every intron. Ranks (``intron_*_order``) are over the kept
        introns. A catalog junction shared by several genes enters only
        the pairs of its first gene (``catalog.junctions["gene_id"]``).
    strand
        Orientation of the reads relative to their transcript: ``"forward"``
        keeps the reads aligned to the gene's strand (oriented long reads),
        ``"reverse"`` those on the opposite strand, ``None`` both
        (unoriented reads — an antisense gene's reads then count as
        retaining every intron they run through). One read per molecule
        enters: the one with the longest reference span.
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
                        ("min_intron_size", min_intron_size)):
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
              "min_spliced_fraction": min_spliced_fraction, "strand": strand}

    rows: list[dict] = []
    metrics: dict[str, int] = defaultdict(int)
    if gene_introns:
        ctx = resolve_bam_context(ldata, sample_col=sample_col)

        def molecule(read) -> tuple[set, tuple[int, int]]:
            return set(_iter_introns(read, min_intron_size)), (int(read.reference_start), int(read.reference_end))

        reads = iter_gene_reads(ctx, cat.genes.loc[list(gene_introns)], strand=strand, cb_tag=cb_tag, ub_tag=ub_tag,
                                min_mapq=min_mapq, drop_no_umi=True, metrics=metrics)
        for gene_id, gene_reads in groupby(reads, key=itemgetter(0)):
            mols = collapse_umis(gene_reads, molecule, metrics=metrics)
            metrics["reads_kept"] += len(mols)
            rows.extend(_pair_rows(gene_id, gene_introns[gene_id], [m[0] for _c, _u, m in mols],
                                   [m[1] for _c, _u, m in mols], min_reads_per_pair=min_reads_per_pair,
                                   min_informative_per_pair=min_informative_per_pair,
                                   min_spliced_fraction=min_spliced_fraction))

    df = pd.DataFrame(rows)
    if rows:
        ok = df["p_value"].notna().to_numpy()
        p_adj = np.full(len(df), np.nan)
        p_adj[ok] = bh_fdr(df["p_value"].to_numpy()[ok])
        df["p_adj"] = p_adj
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
) -> list[dict]:
    """2x2 counts and the binomial test for every intron pair of one gene.

    Per molecule and catalog intron: spliced (the molecule excises exactly
    it), retained (spanned, nothing overlapping it excised), or not
    observed (an overlapping intron was excised instead). Introns spliced
    in fewer than ``min_spliced_fraction`` of their spliced + retained
    molecules are dropped first, and the ranks are over the rest.
    """
    introns = info["introns_5p_3p"]
    if len(introns) < 2 or not isets:
        return []
    starts = np.array([s for s, _ in introns]) - 1   # 0-based half-open
    ends = np.array([e for _, e in introns])
    rs = np.array([a for a, _ in spans])
    re_ = np.array([b for _, b in spans])
    spanned = (rs[:, None] <= starts[None, :]) & (re_[:, None] >= ends[None, :])
    col = {iv: k for k, iv in enumerate(introns)}
    cat_s = np.array([s for s, _ in introns])
    cat_e = np.array([e for _, e in introns])
    spliced = np.zeros_like(spanned)
    alt = np.zeros_like(spanned)            # an overlapping, different intron was excised
    for m, iset in enumerate(isets):
        for a, b in iset:
            ov = (cat_s <= b) & (a <= cat_e)
            k = col.get((a, b))
            if k is not None:
                spliced[m, k] = True
                ov[k] = False
            alt[m] |= ov                    # every *other* catalog intron this excision overlaps
    S_all = spanned & spliced
    R_all = spanned & ~spliced & ~alt
    n_sr_ = S_all.sum(axis=0) + R_all.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(n_sr_ > 0, S_all.sum(axis=0) / np.maximum(n_sr_, 1), np.nan)
    keep = np.flatnonzero((n_sr_ > 0) & (frac >= min_spliced_fraction))
    if len(keep) < 2:
        return []
    introns = [introns[k] for k in keep]
    frac = frac[keep]
    S = S_all[:, keep].astype(np.int64)
    R = R_all[:, keep].astype(np.int64)
    n_ss, n_sr, n_rs, n_rr = S.T @ S, S.T @ R, R.T @ S, R.T @ R

    rows = []
    for i, j in zip(*np.triu_indices(len(introns), k=1), strict=False):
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
    gid = junc["gene_id"].astype(str)
    start, end = junc["start"].astype(int), junc["end"].astype(int)
    keep = gid.ne("") & ((end - start + 1) >= min_intron_size)
    if genes is not None:
        wanted = {str(g) for g in genes}
        unknown = wanted - set(catalog.genes.index.astype(str))
        if unknown:
            msg = f"{len(unknown)} unknown gene_id(s) (first: {sorted(unknown)[:3]!r})"
            raise ValueError(msg)
        keep &= gid.isin(wanted)
    sub = pd.DataFrame({"gene_id": gid[keep], "start": start[keep], "end": end[keep]}).drop_duplicates()
    out: dict[str, dict] = {}
    for gene_id, grp in sub.groupby("gene_id", sort=False):
        introns = sorted(zip(grp["start"].tolist(), grp["end"].tolist(), strict=False))
        if len(introns) < 2:
            continue
        gene_row = catalog.genes.loc[gene_id]
        strand = str(gene_row["strand"])
        if strand == "-":
            introns = sorted(introns, key=lambda t: t[0], reverse=True)
        out[gene_id] = {"chrom": str(gene_row["chrom"]), "strand": strand, "introns_5p_3p": introns}
    return out


def _intron_id(chrom: str, intron: tuple[int, int], strand: str) -> str:
    return f"{chrom}:{intron[0]}-{intron[1]}:{strand}"
