"""Differential alternative polyadenylation (APA) test.

DTU machinery applied to ``mod["apa"]`` polyA-site usage. The
mathematical model is identical to :func:`sclr.tl.dtu` (the within-
gene compositional shift across groups); the only difference is
that features are polyA-sites instead of transcripts, and the
per-gene grouping comes from ``apa.var["gene_id"]``.

Evidence:
  - SCALPEL [38] — APA characterization in single-cell long-read,
    EM-derived fractional counts. The DM-LRT path handles fractional
    counts correctly (Dirichlet-Multinomial is defined on
    non-negative reals via continuous parameter, and our MLE uses
    ``scipy.optimize`` which accepts floats).
  - scTaILoR-seq [40] — APA in the polyA-site usage analysis arm.

Methods
-------
``"chi2"``
    Pearson χ² on the (groups × polyA-sites) contingency table.
    Fast and the natural default for medium-to-large read totals.

``"dirichlet_multinomial"`` (alias ``"em"`` per DESIGN nomenclature)
    Dirichlet-Multinomial likelihood-ratio of "shared α across
    groups" vs "separate α per group". Principled for sparse APA
    matrices where many sites have few reads; handles fractional
    counts from SCALPEL's EM stage.

``"fisher"``
    Fisher's exact on the (groups × top-K polyA-sites) table — uses
    the same top-K + "other" collapsing as :func:`sclr.tl.die`. Best
    for very small totals.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sclr._constants import APA
from sclr._exceptions import ValidationError
from sclr.core.longdata import LongData
from sclr.tl._utils import apply_bh_per_pair, gene_tx_groups, resolve_group_pairs
from sclr.tl.die import _die_one_gene
from sclr.tl.dtu import _dtu_chi2, _dtu_dirichlet_multinomial


APATestMethod = Literal["chi2", "dirichlet_multinomial", "em", "fisher"]


def apa_test(
    ldata: LongData,
    groupby: str,
    *,
    method: APATestMethod = "chi2",
    reference: Optional[str] = None,
    layer: Optional[str] = None,
    min_reads: int = 10,
    min_sites_per_gene: int = 2,
    top_k_sites: int = 10,
    key_added: str = "apa_test",
    copy: bool = False,
) -> Optional[LongData]:
    """Per-gene differential polyA-site usage between groups.

    Parameters
    ----------
    ldata
        Target :class:`LongData`. ``mod["apa"]`` is required; build
        it with :func:`sclr.read_scalpel` or
        :func:`sclr.bam.recover_apa_from_bam`.
    groupby
        Column in ``ldata.gene.obs`` providing cell group labels.
    method
        ``"chi2"`` — χ² on (groups × sites) contingency. Default.
        ``"dirichlet_multinomial"`` or ``"em"`` — DM-LRT (handles
        SCALPEL EM-fractional counts and sparse / shallow regimes).
        ``"fisher"`` — Fisher exact on top-K sites + "other"
        column. Slow for K > 5 or large totals — auto-falls-back
        to χ² then.
    reference
        If given, one-vs-rest with ``reference`` as ``group_a``.
        ``None`` → all unordered pairs.
    layer
        Layer on ``mod["apa"]`` to read counts from. ``None`` (default)
        reads ``.X``. Set ``layer="counts"`` to be explicit; use
        ``layer="proportion"`` only for diagnostics — proportions
        sum to 1 within gene so the test loses identifiability.
    min_reads
        Minimum total counts at the gene IN EACH GROUP. Genes below
        threshold on either side are skipped for that comparison.
    min_sites_per_gene
        Skip genes with fewer than this many registered polyA sites
        (the test on a single site is meaningless — that's just gene
        expression).
    top_k_sites
        Only used when ``method="fisher"``: cap the contingency table
        at top-K sites by pooled count, plus an "other" residual
        column (same convention as :func:`sclr.tl.die`).
    key_added
        Key under which results land: ``ldata.apa.uns[key_added]``.
    copy
        Standard semantics.

    Results
    -------
    Written under ``ldata.apa.uns[key_added]``::

        {
            "params": {...},
            "results": pd.DataFrame indexed by (gene_id, group_a, group_b)
                       with columns [statistic, p_value, p_adj,
                                     delta_pi, top_site_id?,
                                     n_sites_tested, n_reads_a,
                                     n_reads_b, test_used]
        }
    """
    if copy:
        ldata = ldata.copy()

    ldata.require(APA, _caller="tl.apa_test")
    apa_ad = ldata.apa

    if "gene_id" not in apa_ad.var.columns:
        raise ValidationError(
            "tl.apa_test requires var['gene_id'] on the APA modality. "
            "read_scalpel and bam.recover_apa_from_bam both populate it; "
            "if you attached an apa AnnData manually, ensure the column "
            "is present."
        )
    if groupby not in ldata.gene.obs.columns:
        raise ValidationError(
            f"tl.apa_test: groupby={groupby!r} not in gene.obs.columns."
        )
    # Resolve method alias.
    method_resolved = "dirichlet_multinomial" if method == "em" else method
    if method_resolved not in ("chi2", "dirichlet_multinomial", "fisher"):
        raise ValidationError(
            f"tl.apa_test: method={method!r}; expected one of "
            f"{{chi2, dirichlet_multinomial, em, fisher}}."
        )

    # Counts matrix.
    if layer is None:
        X = apa_ad.X
    else:
        if layer not in apa_ad.layers:
            raise ValidationError(f"tl.apa_test: layer {layer!r} not found.")
        X = apa_ad.layers[layer]
    X_dense = X.toarray() if sp.issparse(X) else np.asarray(X)
    X_dense = X_dense.astype(np.float64)

    groups = ldata.gene.obs[groupby].astype(str).to_numpy()
    if len(groups) != apa_ad.n_obs:
        # Tolerate the case where apa modality was reindexed against
        # ldata.gene; require obs_name set match.
        raise ValidationError(
            f"tl.apa_test: gene.obs has {len(groups)} cells but "
            f"mod['apa'] has {apa_ad.n_obs}. Re-run apa attachment with "
            f"intersect_cells=True or use pp.sync."
        )
    group_labels = sorted(pd.unique(groups).tolist())
    if len(group_labels) < 2:
        raise ValidationError(
            f"tl.apa_test: need ≥2 groups in obs[{groupby!r}]; got "
            f"{group_labels!r}."
        )
    pairs = resolve_group_pairs(group_labels, reference)

    gene_to_idx = gene_tx_groups(apa_ad.var["gene_id"])
    site_ids = list(apa_ad.var_names)

    rows: list[dict] = []
    for gene, idx in gene_to_idx.items():
        if not gene:
            # Sites with empty gene_id (intergenic / unmapped) — skip.
            continue
        if len(idx) < min_sites_per_gene:
            continue
        gene_counts = X_dense[:, idx]
        for g_a, g_b in pairs:
            mask_a = (groups == g_a)
            mask_b = (groups == g_b)
            if not mask_a.any() or not mask_b.any():
                continue
            row = _apa_one_gene(
                gene_counts=gene_counts,
                mask_a=mask_a, mask_b=mask_b,
                method=method_resolved,
                min_reads=min_reads,
                top_k_sites=top_k_sites,
                site_ids=[site_ids[int(i)] for i in idx],
            )
            if row is None:
                continue
            row["gene_id"] = gene
            row["group_a"] = g_a
            row["group_b"] = g_b
            rows.append(row)

    if rows:
        df = pd.DataFrame(rows)
        df = apply_bh_per_pair(df, p_col="p_value")
        ordered_cols = [
            "gene_id", "group_a", "group_b",
            "statistic", "p_value", "p_adj", "delta_pi",
            "top_site_id", "n_sites_tested",
            "n_reads_a", "n_reads_b", "test_used",
        ]
        keep = [c for c in ordered_cols if c in df.columns]
        df = df[keep].set_index(["gene_id", "group_a", "group_b"])
    else:
        df = pd.DataFrame(
            columns=["statistic", "p_value", "p_adj", "delta_pi",
                     "top_site_id", "n_sites_tested",
                     "n_reads_a", "n_reads_b", "test_used"]
        )

    if df.index.name is None and not isinstance(df.index, pd.MultiIndex):
        df.index = pd.Index(df.index, name="gene_id")
    from sclr._resolvers import write_uns_payload
    write_uns_payload(
        apa_ad,
        key_added,
        params={
            "method": method,
            "groupby": groupby,
            "reference": reference,
            "layer": layer,
            "min_reads": min_reads,
            "min_sites_per_gene": min_sites_per_gene,
            "top_k_sites": top_k_sites,
        },
        tables={"results": df},
        source_modality="apa",
        feature_axis="gene",
    )
    return ldata if copy else None


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _apa_one_gene(
    *,
    gene_counts: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    method: str,
    min_reads: int,
    top_k_sites: int,
    site_ids: list[str],
) -> Optional[dict]:
    """Run the chosen test for one gene's (cells × sites) submatrix."""
    counts_a = gene_counts[mask_a].sum(axis=0)
    counts_b = gene_counts[mask_b].sum(axis=0)
    n_a = float(counts_a.sum())
    n_b = float(counts_b.sum())
    if n_a < min_reads or n_b < min_reads:
        return None

    if method == "chi2":
        res = _dtu_chi2(gene_counts, mask_a, mask_b)
        if res is None:
            return None
        # Repack to APA naming + add reads / test_used / top_site_id.
        delta = (
            counts_b / max(n_b, 1e-12) - counts_a / max(n_a, 1e-12)
        )
        j = int(np.abs(delta).argmax())
        return {
            "statistic": res["statistic"],
            "p_value": res["p_value"],
            "delta_pi": res["effect_size"],
            "top_site_id": site_ids[j],
            "n_sites_tested": int(gene_counts.shape[1]),
            "n_reads_a": n_a,
            "n_reads_b": n_b,
            "test_used": "chi2",
        }

    if method == "dirichlet_multinomial":
        res = _dtu_dirichlet_multinomial(gene_counts, mask_a, mask_b)
        if res is None:
            return None
        delta = (
            counts_b / max(n_b, 1e-12) - counts_a / max(n_a, 1e-12)
        )
        j = int(np.abs(delta).argmax())
        return {
            "statistic": res["statistic"],
            "p_value": res["p_value"],
            "delta_pi": res["effect_size"],
            "top_site_id": site_ids[j],
            "n_sites_tested": int(gene_counts.shape[1]),
            "n_reads_a": n_a,
            "n_reads_b": n_b,
            "test_used": "dirichlet_multinomial",
        }

    if method == "fisher":
        # Reuse DIE's top-K + Fisher path, then repack naming.
        res = _die_one_gene(
            a_per_iso=counts_a,
            b_per_iso=counts_b,
            tx_subset_ids=site_ids,
            top_k_isoforms=top_k_sites,
            method="fisher",
            fisher_max_total=50_000,
        )
        if res is None:
            return None
        return {
            "statistic": res["statistic"]
                if not pd.isna(res["statistic"]) else np.nan,
            "p_value": res["p_value"],
            "delta_pi": res["delta_pi"],
            "top_site_id": res["top_isoform_id"],
            "n_sites_tested": res["n_isoforms_tested"],
            "n_reads_a": n_a,
            "n_reads_b": n_b,
            "test_used": res["test_used"],
        }

    return None
