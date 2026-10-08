"""Cross-classify DTU against DGE per (gene, group_a, group_b).

MARVEL's ``IsoSwitch`` labels (Wen et al. 2023): ``coordinated`` (both
significant, same direction), ``opposing`` (both significant, opposite
direction), ``switch_only`` (DTU only) and ``dge_only`` (DGE only; the
genes MARVEL drops before labelling). Both effect sizes are oriented
positive = up in ``group_b``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lrdata import LongData

from sclr._resolvers import read_uns_payload, write_uns_payload

_LABELS = ("coordinated", "opposing", "switch_only", "dge_only")
_OUT_COLS = (
    "label", "dtu_p_adj", "dtu_delta_pi",
    "dge_p_adj", "dge_logfc", "direction_match",
)
_INDEX_COLS = ["gene_id", "group_a", "group_b"]


def classify_dtu_vs_dge(  # noqa: PLR0913
    ldata: LongData,
    *,
    dtu_key: str = "dtu",
    dge_key: str = "markers",
    dge_modality: str = "gene",
    dtu_modality: str = "gene",
    dge_df: pd.DataFrame | None = None,
    alpha: float = 0.05,
    min_abs_logfc: float = 0.0,
    min_abs_delta_pi: float = 0.0,
    include_nonsignificant: bool = False,
    key_added: str = "dtu_vs_dge",
    copy: bool = False,
) -> LongData | None:
    """Label each DTU-tested (gene, pair) by its gene-level DGE outcome.

    Parameters
    ----------
    ldata
        Container holding a :func:`sclr.tl.dtu` / :func:`sclr.tl.die`
        result and a DGE result.
    dtu_key
        Result key under ``ldata.mod[dtu_modality].uns``; its table must
        carry ``p_adj`` and ``effect_size`` (dtu) or ``delta_pi`` (die).
    dge_key
        :func:`sclr.tl.markers` result under ``ldata.mod[dge_modality].uns``
        (scanpy ``rank_genes_groups`` layout). With ``reference="rest"``
        the pair-relative contrast is approximated as ``logfc_b − logfc_a``
        and ``min(p_adj_a, p_adj_b)``, which calls a pair significant
        whenever the gene marks either group; pass ``dge_df`` for an
        exact pairwise run. Ignored when ``dge_df`` is given.
    dge_modality, dtu_modality
        Modalities holding the two results.
    dge_df
        Long-form DGE table with columns ``gene_id``, ``group_a``,
        ``group_b``, ``logfc`` (positive = up in ``group_b``) and
        ``p_adj``; one row per gene and unordered pair.
    alpha
        Adjusted-p threshold applied to both sides.
    min_abs_logfc, min_abs_delta_pi
        Effect-size floors a significant call must also clear.
    include_nonsignificant
        Keep rows significant on neither side, labelled ``""``.
    key_added
        Key under ``ldata.mod[dtu_modality].uns``.
    copy
        Return a modified copy instead of writing in place.

    Returns
    -------
    ``None`` or the copy. ``ldata.mod[dtu_modality].uns[key_added]
    ['tables']['classification']`` is indexed by ``(gene_id, group_a,
    group_b)`` with ``label``, ``dtu_p_adj``, ``dtu_delta_pi``,
    ``dge_p_adj``, ``dge_logfc`` and ``direction_match`` (``None`` unless
    both sides are significant). DTU rows with no DGE record count as
    not differentially expressed and trigger a warning.
    """
    if copy:
        ldata = ldata.copy()
    if not (0.0 < alpha < 1.0):
        msg = f"alpha={alpha!r}; expected 0 < alpha < 1"
        raise ValueError(msg)

    dtu_ad = ldata.require(dtu_modality)
    _, dtu_df = read_uns_payload(ldata, dtu_key, modality=dtu_modality)
    eff_col = "delta_pi" if "delta_pi" in dtu_df.columns else "effect_size"
    dtu_df = dtu_df[["p_adj", eff_col]].rename(columns={eff_col: "delta_pi"})

    if dge_df is None:
        dge_df = _scanpy_dge_to_pair_long(ldata.require(dge_modality), dge_key)
    missing = [c for c in ("gene_id", "group_a", "group_b", "logfc", "p_adj")
               if c not in dge_df.columns]
    if missing:
        msg = f"dge_df lacks columns {missing!r}"
        raise ValueError(msg)

    res = _classify_frame(
        dtu_df, dge_df,
        alpha=alpha,
        min_abs_logfc=min_abs_logfc,
        min_abs_delta_pi=min_abs_delta_pi,
        include_nonsignificant=include_nonsignificant,
    )
    write_uns_payload(
        dtu_ad,
        key_added,
        params={
            "dtu_key": dtu_key,
            "dge_key": dge_key,
            "dge_modality": dge_modality,
            "dtu_modality": dtu_modality,
            "alpha": alpha,
            "min_abs_logfc": min_abs_logfc,
            "min_abs_delta_pi": min_abs_delta_pi,
            "include_nonsignificant": include_nonsignificant,
        },
        tables={"classification": res},
    )
    return ldata if copy else None


def _scanpy_dge_to_pair_long(adata, key: str) -> pd.DataFrame:
    """Long pair-relative table from a ``rank_genes_groups`` block.

    With ``reference=<group>`` every group column already is the
    contrast against that reference. With ``reference="rest"`` each
    unordered pair is approximated by ``logfc_b − logfc_a`` and
    ``min(p_adj_a, p_adj_b)`` over the genes both groups report.
    """
    import scanpy as sc

    long = sc.get.rank_genes_groups_df(adata, group=None, key=key)
    long = pd.DataFrame({
        "gene_id": long["names"].astype(str),
        "group": long["group"].astype(str),
        "logfc": long["logfoldchanges"].astype(float),
        "p_adj": long["pvals_adj"].astype(float),
    })
    reference = str(adata.uns[key]["params"]["reference"])
    if reference != "rest":
        return long.rename(columns={"group": "group_b"}).assign(group_a=reference)

    groups = list(pd.unique(long["group"]))
    frames = []
    for i, g_a in enumerate(groups):
        for g_b in groups[i + 1:]:
            m = long[long["group"] == g_a].merge(
                long[long["group"] == g_b], on="gene_id", suffixes=("_a", "_b"),
            )
            frames.append(pd.DataFrame({
                "gene_id": m["gene_id"], "group_a": g_a, "group_b": g_b,
                "logfc": m["logfc_b"] - m["logfc_a"],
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
    """Vectorised DTU × DGE join + 4-class labelling."""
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
    dge["_hit"] = True

    shared = set(zip(dtu["_group_a"], dtu["_group_b"], strict=False)) & set(zip(dge["_group_a"], dge["_group_b"], strict=False))
    if not shared:
        msg = "the DTU and DGE tables share no group pair; check groupby and keys"
        raise ValueError(msg)
    merged = dtu.merge(dge, on=keys, how="left")

    dtu_p = merged["dtu_p_adj"].to_numpy(dtype=np.float64)
    dtu_eff = merged["dtu_delta_pi"].to_numpy(dtype=np.float64)
    dge_lfc = merged["dge_logfc"].to_numpy(dtype=np.float64)
    dge_p = merged["dge_p_adj"].to_numpy(dtype=np.float64)
    observed = merged["_hit"].notna().to_numpy()

    dtu_sig = (dtu_p < alpha) & (np.abs(dtu_eff) >= min_abs_delta_pi)
    dge_sig = observed & (dge_p < alpha) & (np.abs(dge_lfc) >= min_abs_logfc)
    same_dir = np.sign(dtu_eff) == np.sign(dge_lfc)
    both_sig = dtu_sig & dge_sig

    merged["label"] = np.select(
        [both_sig & same_dir, both_sig & ~same_dir, dtu_sig, dge_sig],
        list(_LABELS),
        default="",
    )
    direction = np.full(len(merged), None, dtype=object)
    direction[both_sig] = same_dir[both_sig].tolist()
    merged["direction_match"] = direction

    n_unmatched = int((~observed).sum())
    if n_unmatched:
        warnings.warn(
            f"{n_unmatched} of {len(merged)} DTU (gene, pair) rows have no DGE "
            "record and are scored as not differentially expressed; raise "
            "tl.markers(n_top=...) or pass dge_df=.",
            UserWarning,
            stacklevel=3,
        )
    if not include_nonsignificant:
        merged = merged[merged["label"] != ""]
    res = merged.set_index(_INDEX_COLS + extra_levels)[list(_OUT_COLS)]
    res["label"] = pd.Categorical(res["label"], categories=[*_LABELS, ""])
    return res
