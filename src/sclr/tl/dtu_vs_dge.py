"""Separate differential transcript usage from differential gene expression.

Joins a per-(gene, group pair) DTU table (from :func:`sclr.tl.dtu`,
:func:`sclr.tl.die`, or :func:`sclr.tl.apa_test`) with a DGE table (either
supplied explicitly as ``dge_df`` or extracted from a
:func:`sclr.tl.markers` / ``scanpy.tl.rank_genes_groups`` block) and
labels each tested (gene, pair) into:

- ``"both"`` — significant in both DTU and DGE
- ``"usage_only"`` — isoform-ratio shift without gene-level expression change
- ``"dge_only"`` — gene-level expression change without isoform-ratio shift
- ``""`` — significant in neither (kept when ``include_nonsignificant=True``)
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lrdata import LongData

from sclr._resolvers import read_uns_payload, write_uns_payload
from sclr.pp._mudata_utils import safe_copy

__all__ = ["classify_dtu_vs_dge"]

_INDEX_COLS = ["gene_id", "group_a", "group_b"]
_OUT_COLS = ("dtu_delta_pi", "dtu_p_adj", "dge_logfc", "dge_p_adj", "label")
_LABELS = ("both", "usage_only", "dge_only")
_DGE_REQUIRED = frozenset({"gene_id", "group_a", "group_b", "logfc", "p_adj"})


def classify_dtu_vs_dge(  # noqa: PLR0913
    ldata: LongData,
    *,
    dtu_key: str = "dtu",
    dge_key: str = "markers",
    dge_df: pd.DataFrame | None = None,
    dtu_modality: str = "gene",
    dge_modality: str = "gene",
    alpha: float = 0.05,
    min_abs_logfc: float = 0.5,
    min_abs_delta_pi: float = 0.1,
    include_nonsignificant: bool = False,
    key_added: str = "dtu_vs_dge",
    copy: bool = False,
) -> LongData | None:
    """Classify (gene, group pair) rows into ``both``, ``usage_only`` and ``dge_only``.

    Parameters
    ----------
    ldata
        Container holding the DTU result (and the DGE block when
        ``dge_df`` is omitted).
    dtu_key
        Result key under ``ldata.mod[dtu_modality].uns``; its table must
        carry ``p_adj`` and either ``delta_pi`` or ``effect_size``.
    dge_key
        :func:`sclr.tl.markers` result under ``ldata.mod[dge_modality].uns``
        when ``dge_df`` is not given.
    dge_df
        Explicit pairwise DGE table with columns ``gene_id``, ``group_a``,
        ``group_b``, ``logfc``, ``p_adj``. Pair order is matched in either
        direction (``logfc`` is negated for the reverse pair).
    dtu_modality, dge_modality
        Modalities owning the DTU and DGE results.
    alpha
        Adjusted p-value cutoff applied to both DTU and DGE.
    min_abs_logfc, min_abs_delta_pi
        Minimum effect sizes required alongside ``p_adj < alpha``.
    include_nonsignificant
        Keep rows that fail either test (labelled ``""``).
    key_added
        Key under ``ldata.mod[dtu_modality].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. ``ldata.mod[dtu_modality].uns[key_added]``
    stores table ``classification`` (indexed by ``(gene_id, group_a,
    group_b)`` plus any extra DTU index levels) and ``summary`` counts per
    label.
    """
    if not np.isfinite(alpha) or not (0.0 < alpha <= 1.0):
        msg = f"alpha must be in (0, 1]; got {alpha!r}"
        raise ValueError(msg)
    if not np.isfinite(min_abs_logfc) or min_abs_logfc < 0.0:
        msg = f"min_abs_logfc must be finite and >= 0; got {min_abs_logfc!r}"
        raise ValueError(msg)
    if not np.isfinite(min_abs_delta_pi) or min_abs_delta_pi < 0.0:
        msg = f"min_abs_delta_pi must be finite and >= 0; got {min_abs_delta_pi!r}"
        raise ValueError(msg)

    _, dtu_df = read_uns_payload(
        ldata, dtu_key, modality=dtu_modality, table="results", producer="sclr.tl.dtu",
    )
    dtu_df = dtu_df.copy()
    missing_idx = [c for c in _INDEX_COLS if c not in dtu_df.index.names]
    if missing_idx:
        msg = (
            f"DTU table uns[{dtu_key!r}] lacks index level(s) {missing_idx}; "
            "expected a per-(gene_id, group_a, group_b) table from sclr.tl.dtu / die / apa_test."
        )
        raise ValueError(msg)
    if "p_adj" not in dtu_df.columns:
        msg = f"DTU table uns[{dtu_key!r}] lacks required column 'p_adj'."
        raise ValueError(msg)
    if "delta_pi" not in dtu_df.columns:
        if "effect_size" not in dtu_df.columns:
            msg = f"DTU table uns[{dtu_key!r}] lacks both 'delta_pi' and 'effect_size'."
            raise ValueError(msg)
        dtu_df["delta_pi"] = dtu_df["effect_size"]

    if dge_df is None:
        dge_ad = ldata.require(dge_modality)
        dge_pair = _scanpy_dge_to_pair_long(dge_ad, dge_key)
    else:
        missing = _DGE_REQUIRED - set(dge_df.columns)
        if missing:
            msg = f"dge_df is missing required columns {sorted(missing)}"
            raise ValueError(msg)
        dge_pair = dge_df

    res = _classify_frame(
        dtu_df, dge_pair,
        alpha=alpha, min_abs_logfc=min_abs_logfc,
        min_abs_delta_pi=min_abs_delta_pi,
        include_nonsignificant=include_nonsignificant,
    )
    counts = res["label"].value_counts()

    if copy:
        ldata = safe_copy(ldata)
    write_uns_payload(
        ldata.require(dtu_modality),
        key_added,
        params={
            "dtu_key": dtu_key,
            "dge_key": None if dge_df is not None else dge_key,
            "dtu_modality": dtu_modality,
            "dge_modality": dge_modality,
            "alpha": alpha,
            "min_abs_logfc": min_abs_logfc,
            "min_abs_delta_pi": min_abs_delta_pi,
            "include_nonsignificant": include_nonsignificant,
        },
        tables={"classification": res},
        summary={
            "n_rows": len(res),
            "n_both": int(counts.get("both", 0)),
            "n_usage_only": int(counts.get("usage_only", 0)),
            "n_dge_only": int(counts.get("dge_only", 0)),
        },
    )
    return ldata if copy else None


def _scanpy_dge_to_pair_long(adata, key: str) -> pd.DataFrame:
    """Turn ``adata.uns[key]`` (scanpy ``rank_genes_groups``) into pairwise rows.

    When scanpy was run against an explicit ``reference`` group, each group
    already pairs directly with ``reference``. When ``reference="rest"`` on
    a 2-group comparison, ``group_b vs rest`` is exact ``group_b vs group_a``
    (using ``0.5 * (logfc_b - logfc_a)`` to symmetrise float noise); for
    ``>= 3`` groups each unordered pair is approximated by
    ``logfc_b - logfc_a`` and ``min(p_adj_a, p_adj_b)`` over shared genes.
    """
    import scanpy as sc

    if key not in adata.uns or not isinstance(adata.uns[key], dict) or "names" not in adata.uns[key]:
        msg = (
            f"uns[{key!r}] not found or not a rank_genes_groups result; "
            "run sclr.tl.markers first or pass dge_df=."
        )
        raise ValueError(msg)
    block = adata.uns[key]
    for req in ("logfoldchanges", "pvals_adj"):
        if req not in block:
            msg = (
                f"uns[{key!r}] lacks {req!r} (e.g. method='logreg' omits p-values/logFC); "
                "run sclr.tl.markers with method='wilcoxon' or 't-test', or pass dge_df=."
            )
            raise ValueError(msg)

    long = sc.get.rank_genes_groups_df(adata, group=None, key=key)
    # scanpy drops the 'group' column when only a single group is present.
    if "group" not in long.columns:
        group_names = list(block["names"].dtype.names or ())
        if len(group_names) != 1:
            msg = f"uns[{key!r}] rank_genes_groups table has no 'group' column."
            raise ValueError(msg)
        long = long.assign(group=group_names[0])

    # Drop filtered-out NaN gene entries (e.g. from sc.tl.filter_rank_genes_groups).
    long = long.loc[long["names"].notna()].copy()
    long = pd.DataFrame({
        "gene_id": long["names"].astype(str),
        "group": long["group"].astype(str),
        "logfc": long["logfoldchanges"].astype(float),
        "p_adj": long["pvals_adj"].astype(float),
    })
    reference = str(block.get("params", {}).get("reference", "rest"))
    if reference != "rest":
        return long.rename(columns={"group": "group_b"}).assign(group_a=reference)

    groups = list(pd.unique(long["group"]))
    by_group = {str(g): sub for g, sub in long.groupby("group", sort=False)}
    two_group = len(groups) == 2
    frames = []
    for i, g_a in enumerate(groups):
        df_a = by_group[g_a]
        for g_b in groups[i + 1:]:
            m = df_a.merge(by_group[g_b], on="gene_id", suffixes=("_a", "_b"))
            logfc = 0.5 * (m["logfc_b"] - m["logfc_a"]) if two_group else (m["logfc_b"] - m["logfc_a"])
            frames.append(pd.DataFrame({
                "gene_id": m["gene_id"], "group_a": g_a, "group_b": g_b,
                "logfc": logfc,
                "p_adj": np.minimum(m["p_adj_a"], m["p_adj_b"]),
            }))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if out.empty:
        msg = (
            f"the DGE block uns[{key!r}] yields no comparable (gene, pair) rows; "
            "raise tl.markers(n_top=...) so two groups share genes, or pass dge_df="
        )
        raise ValueError(msg)
    return out


def _classify_frame(
    dtu_df: pd.DataFrame,
    dge_df: pd.DataFrame,
    *,
    alpha: float,
    min_abs_logfc: float,
    min_abs_delta_pi: float,
    include_nonsignificant: bool,
) -> pd.DataFrame:
    """Vectorised DTU × DGE join and labelling."""
    extra_levels = [n for n in dtu_df.index.names if n not in _INDEX_COLS]
    dtu = dtu_df.reset_index()[
        _INDEX_COLS + extra_levels + ["p_adj", "delta_pi"]
    ].rename(columns={"p_adj": "dtu_p_adj", "delta_pi": "dtu_delta_pi"})
    for c in _INDEX_COLS:
        dtu[f"_{c}"] = dtu[c].astype(str)

    # Both pair orderings, with logfc negated for the reverse.
    fwd = pd.DataFrame({
        "_gene_id": dge_df["gene_id"].astype(str).to_numpy(),
        "_group_a": dge_df["group_a"].astype(str).to_numpy(),
        "_group_b": dge_df["group_b"].astype(str).to_numpy(),
        "dge_logfc": dge_df["logfc"].to_numpy(dtype=np.float64),
        "dge_p_adj": dge_df["p_adj"].to_numpy(dtype=np.float64),
    })
    rev = fwd.rename(columns={"_group_a": "_group_b", "_group_b": "_group_a"})
    rev["dge_logfc"] = -rev["dge_logfc"]
    dge = pd.concat([fwd, rev[fwd.columns]], ignore_index=True)
    keys = ["_gene_id", "_group_a", "_group_b"]
    if dge.duplicated(subset=keys).any():
        msg = "dge_df has more than one row for the same (gene_id, group pair)"
        raise ValueError(msg)
    merged = dtu.merge(dge, on=keys, how="left")

    has_dtu = merged["dtu_p_adj"].notna().to_numpy()
    tested = has_dtu & merged["dge_p_adj"].notna().to_numpy()
    if not tested.any():
        msg = ("no (gene, group pair) is tested in both the DTU and the DGE table; "
               "check groupby, the group labels and the gene ids")
        raise ValueError(msg)

    dtu_eff_ok = (
        (merged["dtu_delta_pi"].abs() >= min_abs_delta_pi).to_numpy()
        if min_abs_delta_pi > 0.0 else np.ones(len(merged), dtype=bool)
    )
    dtu_sig = (merged["dtu_p_adj"] < alpha).to_numpy() & dtu_eff_ok
    no_dge = has_dtu & ~tested
    if no_dge.any():
        warnings.warn(
            f"{int(no_dge.sum())} DTU-tested (gene, pair) rows, "
            f"{int((no_dge & dtu_sig).sum())} of them DTU-significant, have no DGE "
            "p-value and are left unclassified; raise tl.markers(n_top=...) or pass dge_df=.",
            UserWarning,
            stacklevel=3,
        )
    merged = merged.loc[tested].copy()
    dtu_sig = dtu_sig[tested]

    dge_eff_ok = (
        (merged["dge_logfc"].abs() >= min_abs_logfc).to_numpy()
        if min_abs_logfc > 0.0 else np.ones(len(merged), dtype=bool)
    )
    dge_sig = (merged["dge_p_adj"] < alpha).to_numpy() & dge_eff_ok
    merged["label"] = np.select([dtu_sig & dge_sig, dtu_sig, dge_sig], list(_LABELS), default="")

    if not include_nonsignificant:
        merged = merged.loc[merged["label"] != ""]
    res = merged.set_index(_INDEX_COLS + extra_levels)[list(_OUT_COLS)]
    res["label"] = pd.Categorical(res["label"], categories=[*_LABELS, ""])
    return res
