"""Co-transcriptional splicing order from molecules that span two introns.

For each ordered intron pair ``(i, j)`` of a gene (``i`` 5' of ``j``), the
molecules spanning both fall into spliced/spliced, spliced/retained,
retained/spliced and retained/retained; the two mixed states are kinetically
informative, and ``order_asymmetry = (n_sr - n_rs) / (n_sr + n_rs)`` with a
two-sided binomial p-value (BH over pairs). Results land on
``ldata.uns[key_added]``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import pandas as pd
from lrdata import LongData
from scipy.stats import binomtest

from sclr._stats._testing import bh_fdr
from sclr.bam._blocks import _iter_introns
from sclr.bam._io import iter_gene_reads
from sclr.bam._payload import write_pair_payload
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context

__all__ = ["splicing_order"]

_INDEX = ["gene_id", "intron_i", "intron_j"]
_COLUMNS = ["intron_i_order", "intron_j_order", "n_ss", "n_sr", "n_rs", "n_rr", "n_informative",
            "n_observed", "order_asymmetry", "p_value", "p_adj"]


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
    key_added: str = "splicing_order",
    write: bool = True,
) -> pd.DataFrame:
    """Test every intron pair of every gene for which intron is spliced first.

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
    key_added, write
        Write the payload to ``ldata.uns[key_added]``.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``(gene_id, intron_i, intron_j)`` (``chrom:start-end:strand``)
        with ``intron_i_order`` / ``intron_j_order`` (0-based 5'->3' rank),
        ``n_ss``, ``n_sr``, ``n_rs``, ``n_rr``, ``n_informative``,
        ``n_observed``, ``order_asymmetry`` (positive: ``i`` first),
        ``p_value`` and ``p_adj``.
    """
    for name, value in (("min_reads_per_pair", min_reads_per_pair), ("min_informative_per_pair", min_informative_per_pair),
                        ("min_intron_size", min_intron_size)):
        if value < 1:
            msg = f"{name}={value}; must be >= 1"
            raise ValueError(msg)
    require_pysam()
    if ldata.catalog is None:
        msg = "ldata has no catalog; assign TranscriptCatalog.from_gtf(...) to ldata.catalog"
        raise ValueError(msg)
    cat = ldata.catalog
    gene_introns = _gene_intron_lists(cat, genes=genes, min_intron_size=min_intron_size)
    params = {"genes": genes, "min_reads_per_pair": min_reads_per_pair, "min_informative_per_pair": min_informative_per_pair,
                  "cb_tag": cb_tag, "ub_tag": ub_tag, "min_mapq": min_mapq, "min_intron_size": min_intron_size}

    rows: list[dict] = []
    metrics: dict[str, int] = defaultdict(int)
    if gene_introns:
        ctx = resolve_bam_context(ldata, sample_col=sample_col)
        isets: dict[str, list[set]] = defaultdict(list)
        spans: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for gene_id, read, _cell, _umi in iter_gene_reads(
            ctx, cat.genes.loc[list(gene_introns)], cb_tag=cb_tag, ub_tag=ub_tag,
            min_mapq=min_mapq, dedupe_umi=True, drop_no_umi=True, metrics=metrics,
        ):
            isets[gene_id].append(set(_iter_introns(read, min_intron_size)))
            spans[gene_id].append((int(read.reference_start), int(read.reference_end)))
            metrics["reads_kept"] += 1
        for gene_id, info in gene_introns.items():
            rows.extend(_pair_rows(gene_id, info, isets[gene_id], spans[gene_id],
                                   min_reads_per_pair=min_reads_per_pair,
                                   min_informative_per_pair=min_informative_per_pair))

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
    min_reads_per_pair: int, min_informative_per_pair: int,
) -> list[dict]:
    """2x2 counts and the binomial test for every intron pair of one gene."""
    introns = info["introns_5p_3p"]
    if len(introns) < 2 or not isets:
        return []
    starts = np.array([s for s, _ in introns]) - 1   # 0-based half-open
    ends = np.array([e for _, e in introns])
    rs = np.array([a for a, _ in spans])
    re_ = np.array([b for _, b in spans])
    spanned = (rs[:, None] <= starts[None, :]) & (re_[:, None] >= ends[None, :])
    col = {iv: k for k, iv in enumerate(introns)}
    spliced = np.zeros_like(spanned)
    for m, iset in enumerate(isets):
        for iv in iset:
            k = col.get(iv)
            if k is not None:
                spliced[m, k] = True
    S = (spanned & spliced).astype(np.int64)
    R = (spanned & ~spliced).astype(np.int64)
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
