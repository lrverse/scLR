"""Differential alternative TSS / TES usage between cell groups.

DTU machinery applied to ``mod['tss']`` or ``mod['tes']``. The
mathematical model is identical to :func:`sclr.tl.apa_test` and
:func:`sclr.tl.dtu` — per-gene compositional shift across cell
groups. The only differences from APA are:

  - features are TSS / TES peaks (not polyA sites);
  - the var column carrying genomic position is ``tss_position`` /
    ``tes_position`` rather than ``polya_position``;
  - the result payload key defaults to ``"alt_tss"`` / ``"alt_tes"``.

Both functions delegate to the same per-gene scoring kernel
(:func:`sclr.tl.apa._apa_one_gene`) — composition-DTU on a
(cells × sibling-sites) submatrix per gene, with χ² / DM-LRT / Fisher
+ top-K methods.

Methods
-------
``"chi2"`` (default)
    Pearson χ² on the (groups × sites) contingency table.
``"dirichlet_multinomial"`` (alias ``"em"``)
    DM-LRT — principled for sparse modalities where most sites have
    few reads.
``"fisher"``
    Fisher's exact on top-K sites + an "other" residual column;
    best for very small read totals.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sclr._constants import TES, TSS
from sclr._exceptions import ValidationError
from sclr._resolvers import write_uns_payload
from sclr.core.longdata import LongData
from sclr.tl._utils import apply_bh_per_pair, gene_tx_groups, resolve_group_pairs
from sclr.tl.apa import _apa_one_gene


__all__ = ["alt_tss_test", "alt_tes_test"]


AltEndMethod = Literal["chi2", "dirichlet_multinomial", "em", "fisher"]


def alt_tss_test(
    ldata: LongData,
    groupby: str,
    *,
    method: AltEndMethod = "chi2",
    reference: Optional[str] = None,
    layer: Optional[str] = None,
    min_reads: int = 10,
    min_sites_per_gene: int = 2,
    top_k_sites: int = 10,
    key_added: str = "alt_tss",
    copy: bool = False,
) -> Optional[LongData]:
    """Per-gene differential alt-TSS usage between cell groups.

    See module docstring for the method choices. Reads ``mod['tss']``;
    raises if absent.

    Result lives at ``ldata.tss.uns[key_added]`` with the addon §2.7
    payload contract: a DataFrame indexed by
    ``(gene_id, group_a, group_b)`` with columns
    ``statistic`` / ``p_value`` / ``p_adj`` / ``delta_pi`` /
    ``top_site_id`` / ``n_sites_tested`` / ``n_reads_a`` /
    ``n_reads_b`` / ``test_used``.
    """
    return _alt_end_test(
        ldata, groupby,
        modality=TSS,
        method=method, reference=reference, layer=layer,
        min_reads=min_reads, min_sites_per_gene=min_sites_per_gene,
        top_k_sites=top_k_sites,
        key_added=key_added, copy=copy,
    )


def alt_tes_test(
    ldata: LongData,
    groupby: str,
    *,
    method: AltEndMethod = "chi2",
    reference: Optional[str] = None,
    layer: Optional[str] = None,
    min_reads: int = 10,
    min_sites_per_gene: int = 2,
    top_k_sites: int = 10,
    key_added: str = "alt_tes",
    copy: bool = False,
) -> Optional[LongData]:
    """Per-gene differential alt-TES (alt-polyA-cleavage) usage between
    cell groups. Symmetric with :func:`alt_tss_test` on ``mod['tes']``.

    Result lives at ``ldata.tes.uns[key_added]``.
    """
    return _alt_end_test(
        ldata, groupby,
        modality=TES,
        method=method, reference=reference, layer=layer,
        min_reads=min_reads, min_sites_per_gene=min_sites_per_gene,
        top_k_sites=top_k_sites,
        key_added=key_added, copy=copy,
    )


def _alt_end_test(
    ldata: LongData,
    groupby: str,
    *,
    modality: str,
    method: AltEndMethod,
    reference: Optional[str],
    layer: Optional[str],
    min_reads: int,
    min_sites_per_gene: int,
    top_k_sites: int,
    key_added: str,
    copy: bool,
) -> Optional[LongData]:
    """Shared per-gene compositional test for TSS / TES modalities.

    Mirrors :func:`sclr.tl.apa_test`'s structure; the only difference
    is which modality is read and where the payload lands. Per-gene
    scoring delegates to :func:`sclr.tl.apa._apa_one_gene` (already
    generic over the modality)."""
    if copy:
        ldata = ldata.copy()

    ldata.require(modality, _caller=f"tl.alt_{modality}_test")
    mod = ldata.mod[modality]

    if "gene_id" not in mod.var.columns:
        raise ValidationError(
            f"tl.alt_{modality}_test requires var['gene_id'] on "
            f"mod[{modality!r}]. Build the modality via "
            "lr.bam.recover_tss_tes_from_bam(...) (which always populates "
            "gene_id) or attach an AnnData with the column present."
        )
    if groupby not in ldata.gene.obs.columns:
        raise ValidationError(
            f"tl.alt_{modality}_test: groupby={groupby!r} not in "
            "gene.obs.columns."
        )

    method_resolved = "dirichlet_multinomial" if method == "em" else method
    if method_resolved not in ("chi2", "dirichlet_multinomial", "fisher"):
        raise ValidationError(
            f"tl.alt_{modality}_test: method={method!r}; expected one of "
            "{chi2, dirichlet_multinomial, em, fisher}."
        )

    if layer is None:
        X = mod.X
    else:
        if layer not in mod.layers:
            raise ValidationError(
                f"tl.alt_{modality}_test: layer {layer!r} not found in "
                f"mod[{modality!r}].layers (have: {list(mod.layers)!r})."
            )
        X = mod.layers[layer]
    X_dense = X.toarray() if sp.issparse(X) else np.asarray(X)
    X_dense = X_dense.astype(np.float64)

    groups = ldata.gene.obs[groupby].astype(str).to_numpy()
    if len(groups) != mod.n_obs:
        raise ValidationError(
            f"tl.alt_{modality}_test: gene.obs has {len(groups)} cells but "
            f"mod[{modality!r}] has {mod.n_obs}. Use pp.sync or rebuild "
            "the modality against the current LongData."
        )
    group_labels = sorted(pd.unique(groups).tolist())
    if len(group_labels) < 2:
        raise ValidationError(
            f"tl.alt_{modality}_test: need ≥2 groups in obs[{groupby!r}]; "
            f"got {group_labels!r}."
        )
    pairs = resolve_group_pairs(group_labels, reference)

    gene_to_idx = gene_tx_groups(mod.var["gene_id"])
    site_ids = list(mod.var_names)

    rows: list[dict] = []
    for gene, idx in gene_to_idx.items():
        if not gene:
            # Sites with empty gene_id are not testable — skip.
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
            columns=[
                "statistic", "p_value", "p_adj", "delta_pi",
                "top_site_id", "n_sites_tested",
                "n_reads_a", "n_reads_b", "test_used",
            ]
        )

    write_uns_payload(
        mod,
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
        source_modality=modality,
        feature_axis="gene",
    )
    return ldata if copy else None
