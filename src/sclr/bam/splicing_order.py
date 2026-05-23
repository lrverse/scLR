"""Co-transcriptional splicing-order analysis from a long-read BAM.

For each gene with ≥ 2 introns and for each ordered pair of introns
``(i, j)`` (``i`` is 5'-of-``j`` in mRNA order), walk the BAM and ask:
**on a single molecule that spans BOTH introns, which one is more
often already spliced out while the other is still retained?**

A molecule can be in one of four states for the pair ``(i, j)``:

============  ==============  ========================================
intron i      intron j        Interpretation
============  ==============  ========================================
spliced       spliced         Captured post-splicing for both — no
                              kinetic information.
spliced       retained        ``i`` spliced first; ``j`` still pending.
                              **Kinetically informative.**
retained      spliced         ``j`` spliced first; ``i`` still pending.
                              **Kinetically informative.**
retained      retained        Captured pre-splicing for both — no
                              kinetic information.
============  ==============  ========================================

Define the **order asymmetry**::

    n_inf   = n_sr + n_rs                  (kinetic-informative reads)
    order_asymmetry  =  (n_sr − n_rs) / n_inf       ∈ [−1, +1]

  - asymmetry > 0  → intron ``i`` is spliced earlier than ``j``
  - asymmetry < 0  → intron ``j`` is spliced earlier than ``i``
  - asymmetry ≈ 0  → no temporal preference (or sample too small)

The p-value comes from a two-sided binomial test on ``n_sr`` out of
``n_sr + n_rs`` with null probability 0.5. BH-FDR across all tested
pairs.

What this tool is NOT
---------------------
It is not a model of transcription elongation kinetics — there are no
half-lives, no per-intron splicing rates. It is a direct read-out of
**relative order on individual molecules**, exactly the quantity that
short-read scRNA-seq cannot observe (one fragment, one intron at most).
Tools like :mod:`sclr.tl.coordinated_splicing` (cross-cell coupling) and
:func:`sclr.bam.intra_read_coupling` (within-molecule co-occurrence)
answer adjacent questions; ``splicing_order`` is the **directional**
one in the trio.

Implementation note: the "spans both introns" test uses the read's
0-based half-open alignment range against the catalog's 1-based
intronic-inclusive intron coordinates. A read is considered
**observable** for intron ``k`` iff its alignment range covers the
entire intron span (with at least one exonic anchor on each side);
the intron is then **spliced** iff the read's CIGAR-N intron set
contains the catalog intron coords, **retained** otherwise.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from sclr._exceptions import CatalogError, ValidationError
from sclr._stats._fdr import bh_fdr
from sclr.bam._bc import build_bam_bc_to_cell
from sclr.bam._io import open_bam
from sclr.bam._pysam import require_pysam
from sclr.bam.junction import _iter_introns
from sclr.core.longdata import LongData


__all__ = ["splicing_order"]


def splicing_order(
    ldata: LongData,
    bam_paths: "str | Path | dict[str, str | Path] | Iterable[str | Path]",
    *,
    genes: Optional[Sequence[str]] = None,
    min_reads_per_pair: int = 20,
    min_informative_per_pair: int = 5,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    bc_strip_regex: str = r"-\d+$",
    min_mapq: int = 0,
    min_intron_size: int = 30,
    key_added: str = "splicing_order",
    write: bool = True,
) -> pd.DataFrame:
    """Per-gene co-transcriptional splicing order.

    Parameters
    ----------
    ldata
        :class:`LongData` with a :class:`TranscriptCatalog`.
    bam_paths
        BAM file(s) — single path, iterable, or ``{label -> path}`` dict.
    genes
        Optional subset of gene IDs to test. ``None`` (default) tests
        every gene in the catalog with ≥ 2 introns.
    min_reads_per_pair
        Total molecules required to consider the pair (sum across all
        four 2×2 cells). Default 20.
    min_informative_per_pair
        Kinetic-informative molecules (``n_sr + n_rs``) required to
        attempt the test. Default 5 — a binomial test with zero or
        one informative read is uninformative.
    cb_tag, ub_tag
        BAM tags for cell barcode and UMI. 10x default ``CB`` / ``UB``;
        sicelore-2 uses ``BC`` / ``U8``.
    bc_strip_regex
        Strip suffix from ``obs_names`` to match BAM-stored barcodes.
    min_mapq
        Skip reads below this MAPQ.
    min_intron_size
        CIGAR-N segments below this length are not treated as introns
        (matches :func:`sclr.bam.derive_junction_matrix`).
    key_added
        Where the payload lands: ``ldata.uns[key_added]``.
    write
        When True (default), attach the payload to ``ldata.uns``;
        the DataFrame is returned either way.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``(gene_id, intron_i, intron_j)`` (string IDs in
        scLR's canonical ``chrom:start-end:strand`` format, 1-based
        intronic inclusive). Columns:

        - ``intron_i_order``, ``intron_j_order`` — rank of each
          intron in the gene's 5'→3' intron order (0-based).
        - ``n_ss``, ``n_sr``, ``n_rs``, ``n_rr`` — 2×2 cell counts.
        - ``n_informative`` = ``n_sr + n_rs``.
        - ``n_observed`` = sum of all four cells.
        - ``order_asymmetry`` ∈ [−1, +1]; positive = ``i`` spliced first.
        - ``p_value`` — two-sided binomial p; NaN when not testable.
        - ``p_adj`` — BH-FDR across the testable subset (NaN for
          un-testable pairs).

    Raises
    ------
    CatalogError
        ``ldata`` has no catalog.
    ValidationError
        ``min_reads_per_pair`` or ``min_informative_per_pair`` not
        positive; ``genes`` contains unknown IDs; ``bam_paths`` empty.
    """
    if min_reads_per_pair < 1:
        raise ValidationError(
            f"splicing_order: min_reads_per_pair={min_reads_per_pair}; "
            "must be ≥ 1."
        )
    if min_informative_per_pair < 1:
        raise ValidationError(
            f"splicing_order: min_informative_per_pair="
            f"{min_informative_per_pair}; must be ≥ 1."
        )
    if min_intron_size < 1:
        raise ValidationError(
            f"splicing_order: min_intron_size={min_intron_size}; must be ≥ 1."
        )

    require_pysam()
    if not ldata.has_catalog:
        raise CatalogError(
            "splicing_order: ldata has no catalog. Build one via "
            "`TranscriptCatalog.from_gtf(...)` and assign to "
            "`ldata.catalog`."
        )
    cat = ldata.catalog

    # ------------------------------------------------------------------
    # Resolve the per-gene intron list (5'→3' order, gene-strand-aware)
    # ------------------------------------------------------------------
    gene_introns = _gene_intron_lists(cat, genes=genes)
    if not gene_introns:
        empty = _empty_results_df()
        if write:
            _write_payload(
                ldata, empty, key_added,
                params=_make_params(
                    bam_paths=bam_paths, genes=genes,
                    min_reads_per_pair=min_reads_per_pair,
                    min_informative_per_pair=min_informative_per_pair,
                    cb_tag=cb_tag, ub_tag=ub_tag,
                    min_mapq=min_mapq, min_intron_size=min_intron_size,
                ),
                n_genes_tested=0, n_pairs_tested=0,
            )
        return empty

    # ------------------------------------------------------------------
    # BAM walk — accumulate per-gene per-(cell, UMI) → CIGAR-N intron set
    # ------------------------------------------------------------------
    paths = _coerce_bam_paths(bam_paths)
    cells = list(ldata.gene.obs_names)
    bam_bc_to_cell = build_bam_bc_to_cell(cells, strip_regex=bc_strip_regex)
    metrics: dict[str, int] = defaultdict(int)

    # per-gene observation buffer:
    # gene_id → list of (read_intron_set, read_span_0b) tuples
    # (one entry per kept molecule, post-UMI dedup)
    per_gene_obs: dict[str, list[tuple[frozenset, tuple[int, int]]]] = {
        g: [] for g in gene_introns
    }

    for bam_path in paths:
        with open_bam(bam_path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            chrom_user_set = {
                str(cat.genes.loc[g, "chrom"]) for g in gene_introns
            }
            chrom_map = bh.chrom_map(chrom_user_set)
            af = bh.af
            seen_umi: set[tuple[str, str, str]] = set()
            for gene_id, info in gene_introns.items():
                chrom_user = info["chrom"]
                bam_chrom = chrom_map.get(chrom_user)
                if bam_chrom is None:
                    metrics[f"gene_chrom_unmapped:{chrom_user}"] += 1
                    continue
                fetch_start = max(0, info["gene_start_1b"] - 1)
                fetch_end = info["gene_end_1b"]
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
                        continue
                    if not umi:
                        continue
                    key = (gene_id, cell, umi)
                    if key in seen_umi:
                        metrics["reads_umi_dup"] += 1
                        continue
                    seen_umi.add(key)
                    # 1-based intronic inclusive intron set from CIGAR-N
                    iset: set[tuple[int, int]] = set()
                    for s_0b, e_0b_excl, _strand in _iter_introns(
                        read, min_intron_size,
                    ):
                        iset.add((s_0b + 1, e_0b_excl))
                    # 0-based half-open read span
                    span = (int(read.reference_start), int(read.reference_end))
                    per_gene_obs[gene_id].append((frozenset(iset), span))
                    metrics["reads_kept"] += 1

    # ------------------------------------------------------------------
    # Per-(gene, intron_pair) classification + statistic
    # ------------------------------------------------------------------
    rows: list[dict] = []
    for gene_id, info in gene_introns.items():
        obs_list = per_gene_obs[gene_id]
        introns_5p_3p = info["introns_5p_3p"]   # list[tuple[int, int]] 1-based incl
        if len(introns_5p_3p) < 2 or not obs_list:
            continue
        for i in range(len(introns_5p_3p) - 1):
            intron_i = introns_5p_3p[i]
            for j in range(i + 1, len(introns_5p_3p)):
                intron_j = introns_5p_3p[j]
                n_ss = n_sr = n_rs = n_rr = 0
                # 0-based half-open intron spans for "span-both" test
                i_start_0b = intron_i[0] - 1
                i_end_0b   = intron_i[1]       # 1-based incl → 0-based excl
                j_start_0b = intron_j[0] - 1
                j_end_0b   = intron_j[1]
                min_span_lo = min(i_start_0b, j_start_0b)
                max_span_hi = max(i_end_0b,   j_end_0b)
                for iset, (rs, re) in obs_list:
                    if rs > min_span_lo or re < max_span_hi:
                        # Read does not fully span both introns.
                        continue
                    i_spliced = intron_i in iset
                    j_spliced = intron_j in iset
                    if i_spliced and j_spliced:
                        n_ss += 1
                    elif i_spliced and not j_spliced:
                        n_sr += 1
                    elif not i_spliced and j_spliced:
                        n_rs += 1
                    else:
                        n_rr += 1
                n_observed = n_ss + n_sr + n_rs + n_rr
                if n_observed < min_reads_per_pair:
                    continue
                n_inf = n_sr + n_rs
                if n_inf < min_informative_per_pair:
                    asymmetry = float("nan")
                    p_value = float("nan")
                else:
                    asymmetry = (n_sr - n_rs) / n_inf
                    # Two-sided binomial against H0: p = 0.5
                    p_value = float(
                        binomtest(
                            n_sr, n_inf, p=0.5, alternative="two-sided",
                        ).pvalue,
                    )
                rows.append({
                    "gene_id": gene_id,
                    "intron_i": _intron_id(info["chrom"], intron_i, info["strand"]),
                    "intron_j": _intron_id(info["chrom"], intron_j, info["strand"]),
                    "intron_i_order": i,
                    "intron_j_order": j,
                    "n_ss": n_ss, "n_sr": n_sr,
                    "n_rs": n_rs, "n_rr": n_rr,
                    "n_informative": n_inf,
                    "n_observed": n_observed,
                    "order_asymmetry": asymmetry,
                    "p_value": p_value,
                })

    if rows:
        df = pd.DataFrame(rows)
        # BH-FDR over the testable subset (finite p-values)
        mask = df["p_value"].notna().to_numpy()
        p_adj = np.full(len(df), np.nan, dtype=float)
        p_adj[mask] = bh_fdr(df["p_value"].to_numpy()[mask])
        df["p_adj"] = p_adj
        col_order = [
            "intron_i_order", "intron_j_order",
            "n_ss", "n_sr", "n_rs", "n_rr",
            "n_informative", "n_observed",
            "order_asymmetry", "p_value", "p_adj",
        ]
        df = df.set_index(["gene_id", "intron_i", "intron_j"])[col_order]
    else:
        df = _empty_results_df()

    n_genes_tested = int(len({g for g, _, _ in df.index})) if len(df) else 0
    n_pairs_tested = int(len(df))

    if write:
        _write_payload(
            ldata, df, key_added,
            params=_make_params(
                bam_paths=bam_paths, genes=genes,
                min_reads_per_pair=min_reads_per_pair,
                min_informative_per_pair=min_informative_per_pair,
                cb_tag=cb_tag, ub_tag=ub_tag,
                min_mapq=min_mapq, min_intron_size=min_intron_size,
            ),
            n_genes_tested=n_genes_tested,
            n_pairs_tested=n_pairs_tested,
            metrics=dict(metrics),
        )
    return df


# ===========================================================================
# Internals
# ===========================================================================


def _coerce_bam_paths(bam_paths) -> list[Path]:
    if isinstance(bam_paths, (str, Path)):
        return [Path(bam_paths)]
    if isinstance(bam_paths, dict):
        if not bam_paths:
            raise ValidationError("splicing_order: bam_paths dict is empty.")
        return [Path(v) for v in bam_paths.values()]
    out = [Path(p) for p in bam_paths]
    if not out:
        raise ValidationError("splicing_order: bam_paths is empty.")
    return out


def _gene_intron_lists(
    catalog, *, genes: Optional[Sequence[str]],
) -> dict[str, dict]:
    """Per-gene intron list ordered 5'→3' in mRNA orientation.

    Walks ``catalog.junctions`` (the catalog's canonical intron set,
    deduped across transcripts) filtered by gene_id; orders by
    intron_start ascending for ``+`` strand and descending for ``-``
    strand.

    Returns ``{gene_id → {chrom, strand, gene_start_1b, gene_end_1b,
    introns_5p_3p (list[(start_1b, end_1b)])}}``.
    """
    if "gene_id" not in catalog.junctions.columns:
        raise ValidationError(
            "splicing_order: catalog.junctions has no 'gene_id' column."
        )
    if genes is not None:
        wanted = {str(g) for g in genes}
        unknown = wanted - set(catalog.genes.index.astype(str))
        if unknown:
            raise ValidationError(
                f"splicing_order: {len(unknown)} unknown gene_id(s) "
                f"(first: {sorted(unknown)[:3]!r})."
            )

    # Per-gene aggregation.
    by_gene: dict[str, list[tuple[int, int]]] = defaultdict(list)
    j = catalog.junctions
    for _, row in j.iterrows():
        gid = str(row["gene_id"])
        if not gid:
            continue
        if genes is not None and gid not in wanted:
            continue
        by_gene[gid].append((int(row["start"]), int(row["end"])))

    out: dict[str, dict] = {}
    for gene_id, intron_list in by_gene.items():
        unique = sorted(set(intron_list))
        if len(unique) < 2:
            continue
        gene_row = catalog.genes.loc[gene_id]
        strand = str(gene_row["strand"])
        if strand == "-":
            unique = sorted(unique, key=lambda t: t[0], reverse=True)
        else:
            unique = sorted(unique, key=lambda t: t[0])
        out[gene_id] = {
            "chrom": str(gene_row["chrom"]),
            "strand": strand,
            "gene_start_1b": int(gene_row["start"]),
            "gene_end_1b": int(gene_row["end"]),
            "introns_5p_3p": unique,
        }
    return out


def _intron_id(chrom: str, intron: tuple[int, int], strand: str) -> str:
    return f"{chrom}:{intron[0]}-{intron[1]}:{strand}"


def _empty_results_df() -> pd.DataFrame:
    df = pd.DataFrame(columns=[
        "intron_i_order", "intron_j_order",
        "n_ss", "n_sr", "n_rs", "n_rr",
        "n_informative", "n_observed",
        "order_asymmetry", "p_value", "p_adj",
    ])
    df.index = pd.MultiIndex.from_tuples(
        [], names=["gene_id", "intron_i", "intron_j"],
    )
    return df


def _make_params(**kwargs) -> dict:
    bp = kwargs.pop("bam_paths")
    if isinstance(bp, (str, Path)):
        bp_str = str(bp)
    elif isinstance(bp, dict):
        bp_str = {str(k): str(v) for k, v in bp.items()}
    else:
        bp_str = [str(p) for p in bp]
    return {"bam_paths": bp_str, **kwargs}


def _write_payload(
    ldata: LongData,
    df: pd.DataFrame,
    key_added: str,
    *,
    params: dict,
    n_genes_tested: int,
    n_pairs_tested: int,
    metrics: Optional[dict] = None,
) -> None:
    """Write addon §2.7 payload on LongData.uns.

    LongData-level because the analysis combines catalog + raw BAM and
    doesn't sit on a single modality (mirror of intra_read_coupling).
    """
    from sclr._constants import RESULT_SCHEMA_VERSION

    n_sig = (
        int((df["p_adj"] < 0.05).sum())
        if "p_adj" in df.columns and len(df) > 0 else 0
    )
    summary = {
        "n_genes_tested": int(n_genes_tested),
        "n_pairs_tested": int(n_pairs_tested),
        "n_sig_at_fdr_0_05": n_sig,
    }
    if metrics:
        summary["metrics"] = dict(metrics)
    payload = {
        "params": dict(params),
        "schema_version": str(RESULT_SCHEMA_VERSION),
        "source_modality": "<catalog+bam>",
        "feature_axis": "intron_pair",
        "tables": {"results": df},
        "results": df,
        "summary": summary,
    }
    ldata.uns[key_added] = payload
