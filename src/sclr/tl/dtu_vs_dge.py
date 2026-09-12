"""Cross-classify DTU vs DGE per (gene, group_a, group_b) — MARVEL-inspired 4-class.

For every gene that's been DTU-tested between a pair of groups, also
look at its gene-level differential expression in the same comparison
and emit one of four labels:

  - **coordinated** — gene is differentially expressed AND its isoform
    composition has shifted IN THE SAME DIRECTION (the winning isoform
    of DTU is the same group that's up in DGE).
  - **opposing** — gene is differentially expressed AND isoform
    composition has shifted IN THE OPPOSITE DIRECTION (the winning
    isoform is in the LOSING group of DGE).
  - **switch_only** — DTU is significant but the gene's *total*
    expression isn't. True isoform-usage shift — the field's prize
    finding. Matches MARVEL's "Iso-Switch" category.
  - **dge_only** — DGE is significant but DTU isn't. The gene goes up
    or down, but the isoform mix stays the same. This is "boring
    DGE" from an isoform-biology standpoint.

Genes failing BOTH tests are filtered out by default (controlled
by ``include_nonsignificant``).

Divergence from MARVEL
----------------------
MARVEL's PLATE / DROPLET ``IsoSwitch`` function (Wen et al.,
``R/Script_PLATE_09_DE_5_1_IsoSwitch.R``) defines four labels:
``Coordinated`` / ``Opposing`` / ``Iso-Switch`` / ``Complex``. The
first three match 1:1 (modulo the renaming ``Iso-Switch →
switch_only``). MARVEL's ``Complex`` means **a gene whose per-junction
PSI tests disagree internally** (some junctions coordinated, others
opposing) — i.e., within-gene heterogeneity across multiple SJ tests.
scLR's DTU is already per-gene aggregated (one test per gene), so the
within-gene-heterogeneity case cannot arise and the ``Complex`` label
is repurposed as ``dge_only`` — "DGE significant, DTU not". This is
the same set of genes MARVEL drops from its IsoSwitch output (which
starts from differentially-spliced junctions only).

Inputs
------
Two parallel result tables, both keyed by the same comparison:

  - **DTU** (required): produced by :func:`sclr.tl.dtu` (or
    :func:`sclr.tl.die`). Read from the canonical payload path
    ``ldata.mod[dtu_modality].uns[dtu_key]["tables"]["results"]`` — a
    DataFrame indexed by ``(gene_id, group_a, group_b)`` (plus the
    ``stratum`` level of a stratified ``tl.die`` run, which is carried
    through to the output index) with columns ``p_adj`` and
    ``effect_size`` (``tl.dtu``) or ``delta_pi`` (``tl.die``).

  - **DGE**: either
       (a) scanpy ``rank_genes_groups`` result at
           ``ldata.mod[dge_modality].uns[dge_key]`` (structured
           arrays keyed by group, as written by :func:`sclr.tl.markers`).
       (b) a user-supplied long-form DataFrame ``dge_df=`` with
           columns ``gene_id``, ``group_a``, ``group_b``, ``logfc``,
           ``p_adj`` — clean pair-relative semantics; preferred when
           the user has a pairwise DGE run.

Sign conventions
----------------
Both effect sizes are normalized to **positive = up in ``group_b``**
before they are compared:

  - ``tl.dtu`` emits ``effect_size = π_b − π_a`` for every method, and
    ``tl.die`` defaults to ``sign_convention="alt_minus_ref"`` which is
    the same orientation. ``tl.die(sign_convention="ref_minus_alt")``
    emits the negation; that flip is read back out of the upstream
    ``params`` block and undone here, and the convention that was found
    is echoed into ``params["dtu_sign_convention"]``.
  - ``dge_df["logfc"]`` must already follow "positive = up in
    ``group_b``" — it is taken at face value.

Caveat — "absent from the DGE table" is not "not differentially expressed"
--------------------------------------------------------------------------
:func:`sclr.tl.markers` forwards ``n_top`` to scanpy's ``n_genes``
(default 50), so the DGE block holds only the top-N genes per group.
A DTU gene that never made that cut has no DGE record, is treated as
not-significant, and therefore lands in ``switch_only`` — the most
interesting label — purely because it was truncated away. Those rows
carry ``NaN`` in ``dge_p_adj`` / ``dge_logfc``, are counted in
``summary["n_dge_unmatched"]``, and trigger a :class:`UserWarning`.
Raise ``tl.markers(n_top=...)`` (or supply ``dge_df=``) to close the
gap.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
import scanpy as sc

from lrdata import LongData

from sclr._resolvers import read_uns_payload, resolve_modality, write_uns_payload


_LABELS = ("coordinated", "opposing", "switch_only", "dge_only")
_OUT_COLS = (
    "label", "dtu_p_adj", "dtu_delta_pi",
    "dge_p_adj", "dge_logfc", "direction_match",
)
_INDEX_COLS = ["gene_id", "group_a", "group_b"]


def classify_dtu_vs_dge(
    ldata: LongData,
    *,
    dtu_key: str = "dtu",
    dge_key: str = "markers",
    dge_modality: str = "gene",
    dtu_modality: str = "gene",
    dge_df: Optional[pd.DataFrame] = None,
    alpha: float = 0.05,
    min_abs_logfc: float = 0.0,
    min_abs_delta_pi: float = 0.0,
    include_nonsignificant: bool = False,
    key_added: str = "dtu_vs_dge",
    copy: bool = False,
) -> Optional[LongData]:
    """Per-(gene, pair) MARVEL 4-class join of DTU and DGE results.

    Parameters
    ----------
    ldata
        :class:`LongData` with previously-run DTU + DGE results.
    dtu_key
        Result key of :func:`sclr.tl.dtu` / :func:`sclr.tl.die` under
        ``ldata.mod[dtu_modality].uns``. The ``results`` table must be
        indexed by ``(gene_id, group_a, group_b)`` and carry ``p_adj``
        plus an effect-size column (``effect_size`` for DTU,
        ``delta_pi`` for DIE). ``tl.die``'s ``sign_convention`` is read
        from the upstream ``params`` and un-flipped (see module
        docstring); when ``params`` carries no ``sign_convention`` the
        scLR-wide ``"alt_minus_ref"`` orientation is assumed.
    dge_key
        ``ldata.mod[dge_modality].uns[dge_key]`` — scanpy
        ``rank_genes_groups`` output as written by
        :func:`sclr.tl.markers`. Both ``reference="rest"`` (one-vs-rest,
        approximated per pair) and an explicit ``reference=<group>``
        (exact pair-relative) runs are supported. Ignored when
        ``dge_df`` is provided.
    dge_modality, dtu_modality
        Which modalities to look on. Defaults: gene-level for both
        (DTU results live on the gene feature axis even though counts
        come from transcripts). Note that :func:`sclr.tl.markers`
        defaults to ``modality="transcript"`` — pass
        ``markers(..., modality="gene")`` so the DGE features are gene
        ids on the same axis as the DTU results.
    dge_df
        Optional long-form DGE table to use INSTEAD of the scanpy
        struct. Must have columns ``gene_id``, ``group_a``,
        ``group_b``, ``logfc``, ``p_adj``, with ``logfc`` positive when
        the gene is up in ``group_b``. Both orderings of a pair are
        looked up (``logfc`` sign-flipped for the reverse), so a single
        row per unordered pair is enough; supplying a gene twice for
        the same unordered pair is an error.
    alpha
        Significance threshold applied to both DTU and DGE adjusted
        p-values. Default 0.05.
    min_abs_logfc, min_abs_delta_pi
        Optional effect-size guardrails: a "significant" call requires
        ``|logfc| ≥ min_abs_logfc`` (DGE) / ``|delta_pi| ≥
        min_abs_delta_pi`` (DTU) on top of the p-value cutoff.
        Defaults 0.0 (off).
    include_nonsignificant
        When True, rows where neither DTU nor DGE is significant are
        kept with label ``""``. Default False — drop them (the
        not-interesting case is silent).
    key_added
        Output lands at ``ldata.mod[dtu_modality].uns[key_added]`` as
        the canonical payload, with the single table
        ``tables["classification"]`` — indexed by ``(gene_id, group_a,
        group_b)`` with columns ``label`` (Categorical over the four
        labels plus ``""``), ``dtu_p_adj``, ``dtu_delta_pi``,
        ``dge_p_adj``, ``dge_logfc``, ``direction_match``
        (``True`` / ``False`` / ``None`` when only one side is
        significant).
    copy
        Standard semantics.

    Raises
    ------
    ValueError
        Required inputs missing; DTU/DGE result shapes don't match the
        contract; ``dge_df`` holds a duplicate (gene, pair); the DTU
        and DGE tables share no group pair at all (a wiring error — a
        different ``groupby``, modality or result key on the two
        sides, which would otherwise silently label every gene
        ``switch_only``); ``alpha`` or the effect-size floors out of
        range.

    Warns
    -----
    UserWarning
        Some DTU (gene, pair) rows have no DGE counterpart — see the
        module docstring's truncation caveat.
    """
    if copy:
        ldata = ldata.copy()
    if not (0.0 < alpha < 1.0):
        raise ValueError(
            f"classify_dtu_vs_dge: alpha={alpha!r}; expected 0 < alpha < 1."
        )
    if min_abs_logfc < 0 or min_abs_delta_pi < 0:
        raise ValueError(
            "classify_dtu_vs_dge: min_abs_logfc and min_abs_delta_pi "
            "must be non-negative."
        )

    dtu_ad = resolve_modality(ldata, dtu_modality)
    dtu_df, dtu_sign_convention = _extract_dtu_results(
        ldata, dtu_modality=dtu_modality, dtu_key=dtu_key,
    )

    if dge_df is not None:
        dge_df = _validate_dge_df(dge_df)
        dge_source = "dge_df"
    else:
        if dge_modality not in ldata.mod:
            raise ValueError(
                f"classify_dtu_vs_dge: modality {dge_modality!r} not in "
                f"ldata.mod. Either run tl.markers on it or pass dge_df=."
            )
        dge_ad = ldata.mod[dge_modality]
        if dge_key not in dge_ad.uns:
            raise ValueError(
                f"classify_dtu_vs_dge: ldata.mod[{dge_modality!r}].uns has no "
                f"key {dge_key!r}. Run tl.markers first or pass dge_df=."
            )
        dge_df = _scanpy_dge_to_pair_long(dge_ad, dge_key)
        dge_source = f"mod[{dge_modality}].uns[{dge_key}]"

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
            "dge_source": dge_source,
            "dge_modality": dge_modality,
            "dtu_modality": dtu_modality,
            "dtu_sign_convention": dtu_sign_convention,
            "alpha": alpha,
            "min_abs_logfc": min_abs_logfc,
            "min_abs_delta_pi": min_abs_delta_pi,
            "include_nonsignificant": include_nonsignificant,
        },
        tables={"classification": res},
        source_modality=dtu_modality,
        feature_axis="gene",
        summary={
            "n_genes": int(len(res)),
            "n_coordinated": int((res["label"] == "coordinated").sum()),
            "n_opposing": int((res["label"] == "opposing").sum()),
            "n_switch_only": int((res["label"] == "switch_only").sum()),
            "n_dge_only": int((res["label"] == "dge_only").sum()),
            "n_dge_unmatched": int(res["dge_p_adj"].isna().sum()),
        },
    )
    return ldata if copy else None


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _extract_dtu_results(
    ldata: LongData, *, dtu_modality: str, dtu_key: str,
) -> tuple[pd.DataFrame, str]:
    """Pull, validate and sign-normalize the DTU results DataFrame.

    Accepts both ``tl.dtu`` (column ``effect_size``) and ``tl.die``
    (column ``delta_pi``) outputs, normalizes to a single column named
    ``delta_pi`` oriented "positive = up in ``group_b``", and returns
    ``(frame, sign_convention_found_upstream)``. Any extra index level
    (``tl.die``'s ``stratum``) is kept.
    """
    payload, df = read_uns_payload(
        ldata, dtu_key, caller="classify_dtu_vs_dge", modality=dtu_modality,
        hint="Run tl.dtu / tl.die first.",
    )
    if df.empty:
        raise ValueError(
            f"classify_dtu_vs_dge: dtu.uns[{dtu_key!r}]['results'] is empty."
        )
    needed_levels = set(_INDEX_COLS)
    if not needed_levels.issubset(set(df.index.names or [])):
        raise ValueError(
            f"classify_dtu_vs_dge: DTU results index has levels "
            f"{df.index.names!r}; need at least {sorted(needed_levels)!r}."
        )
    if "p_adj" not in df.columns:
        raise ValueError(
            "classify_dtu_vs_dge: DTU results missing 'p_adj' column."
        )
    if "delta_pi" in df.columns:
        eff_col = "delta_pi"
    elif "effect_size" in df.columns:
        eff_col = "effect_size"
    else:
        raise ValueError(
            "classify_dtu_vs_dge: DTU results need either 'delta_pi' or "
            "'effect_size' column (signed isoform-proportion shift)."
        )

    sign_convention = str(payload["params"].get("sign_convention", "alt_minus_ref"))
    if sign_convention not in ("alt_minus_ref", "ref_minus_alt"):
        raise ValueError(
            f"classify_dtu_vs_dge: dtu.uns[{dtu_key!r}]['params']"
            f"['sign_convention'] = {sign_convention!r}; expected "
            "'alt_minus_ref' or 'ref_minus_alt'. Cannot orient the "
            "effect size against the DGE log-fold-change."
        )

    out = df[["p_adj", eff_col]].rename(columns={eff_col: "delta_pi"})
    if sign_convention == "ref_minus_alt":
        out = out.assign(delta_pi=-out["delta_pi"])
    return out, sign_convention


def _validate_dge_df(df: pd.DataFrame) -> pd.DataFrame:
    """Check a user-supplied long-form DGE table.

    Required columns: ``gene_id``, ``group_a``, ``group_b``, ``logfc``,
    ``p_adj``. The sign convention for ``logfc`` must be "positive =
    gene up in group_b vs group_a" (same as DTU's ``delta_pi``).
    """
    needed = ("gene_id", "group_a", "group_b", "logfc", "p_adj")
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(
            f"classify_dtu_vs_dge: dge_df missing columns {missing!r}. "
            f"Required: {list(needed)!r}."
        )
    return df


def _scanpy_dge_to_pair_long(adata, key: str) -> pd.DataFrame:
    """Convert a scanpy ``rank_genes_groups`` block to a long pair-relative table.

    Two upstream layouts, distinguished by ``params["reference"]``:

    - ``reference="rest"`` (scanpy's default, what :func:`sclr.tl.markers`
      runs): each group carries ``(logfc, p_adj)`` against *all other
      cells*, so no pair-relative quantity exists. It is approximated as

          ``logfc_b − logfc_a``      pair-relative log-fold-change
          ``min(p_adj_a, p_adj_b)``  pair-relative p-value

      ``min`` is **anti-conservative** — it calls the pair significant
      whenever the gene is a marker of *either* group. Pass ``dge_df=``
      with a genuinely pairwise DGE run when the false-positive rate
      matters.

    - ``reference=<group>``: every emitted group column already *is* the
      pair-relative contrast against that reference, so those values are
      used directly and only pairs ``(reference, group)`` are produced.
    """
    long = sc.get.rank_genes_groups_df(adata, group=None, key=key)
    reference = str(adata.uns[key]["params"]["reference"])
    per_group = {
        str(g): dict(zip(
            sub["names"].astype(str),
            zip(sub["logfoldchanges"].astype(float), sub["pvals_adj"].astype(float)),
        ))
        for g, sub in long.groupby("group", sort=False)
    }
    groups = list(per_group)

    rows: list[dict] = []
    if reference != "rest":
        for g_b in groups:
            for gene, (lc, pa) in per_group[g_b].items():
                rows.append({
                    "gene_id": gene, "group_a": reference, "group_b": g_b,
                    "logfc": lc, "p_adj": pa,
                })
        return _require_rows(rows, key, per_group, reference)

    for i, g_a in enumerate(groups):
        for g_b in groups[i + 1:]:
            for gene in per_group[g_a].keys() & per_group[g_b].keys():
                lc_a, pa_a = per_group[g_a][gene]
                lc_b, pa_b = per_group[g_b][gene]
                rows.append({
                    "gene_id": gene, "group_a": g_a, "group_b": g_b,
                    "logfc": lc_b - lc_a, "p_adj": min(pa_a, pa_b),
                })
    return _require_rows(rows, key, per_group, reference)


def _require_rows(
    rows: list[dict], key: str, per_group: dict[str, dict], reference: str
) -> pd.DataFrame:
    """Fail with the cause rather than letting an empty frame lose its columns.

    An empty ``rows`` builds a DataFrame with no columns at all, so the next
    access to ``gene_id`` raises a bare ``KeyError`` several frames away from
    what actually went wrong.
    """
    if rows:
        return pd.DataFrame(rows)
    sizes = {g: len(m) for g, m in per_group.items()}
    detail = (
        "no two groups share a gene"
        if reference == "rest"
        else f"the reference group {reference!r} contributed no genes"
    )
    raise ValueError(
        f"classify_dtu_vs_dge: the scanpy DGE block in uns[{key!r}] yields no "
        f"comparable rows — {detail} (genes per group: {sizes}). "
        f"sclr.tl.markers forwards n_top to scanpy's n_genes (default 50), so "
        f"each group holds only its own top-N markers and two groups' lists "
        f"are often disjoint. Re-run tl.markers with an n_top large enough to "
        f"overlap, or pass a genuinely pairwise DGE table via dge_df=."
    )


def _dge_both_orientations(dge_df: pd.DataFrame) -> pd.DataFrame:
    """Long DGE table expanded to both pair orderings, keyed on strings.

    ``(a, b)`` is kept as-is and ``(b, a)`` gets the negated ``logfc``,
    so a caller only ever has to supply one row per unordered pair.
    """
    fwd = pd.DataFrame({
        "_gene": dge_df["gene_id"].astype(str).to_numpy(),
        "_a": dge_df["group_a"].astype(str).to_numpy(),
        "_b": dge_df["group_b"].astype(str).to_numpy(),
        "dge_logfc": dge_df["logfc"].to_numpy(dtype=np.float64),
        "dge_p_adj": dge_df["p_adj"].to_numpy(dtype=np.float64),
    })
    rev = fwd.rename(columns={"_a": "_b", "_b": "_a"})
    rev["dge_logfc"] = -rev["dge_logfc"]
    both = pd.concat([fwd, rev[fwd.columns]], ignore_index=True)
    dup = both.duplicated(subset=["_gene", "_a", "_b"])
    if dup.any():
        offenders = both.loc[dup, ["_gene", "_a", "_b"]].head(3).to_numpy().tolist()
        raise ValueError(
            "classify_dtu_vs_dge: dge_df has more than one row for the same "
            f"(gene_id, group pair); first offenders {offenders!r}. Supply "
            "exactly one row per gene and unordered group pair."
        )
    both["_hit"] = True
    return both


def _classify_frame(
    dtu_df: pd.DataFrame,
    dge_df: pd.DataFrame,
    *,
    alpha: float,
    min_abs_logfc: float,
    min_abs_delta_pi: float,
    include_nonsignificant: bool,
) -> pd.DataFrame:
    """Vectorized DTU × DGE join + 4-class labelling.

    Index levels beyond ``(gene_id, group_a, group_b)`` — ``tl.die``'s
    ``stratum`` — ride along and stay in the output index; the DGE join
    is on gene and pair only.
    """
    extra_levels = [n for n in dtu_df.index.names if n not in _INDEX_COLS]
    dtu = dtu_df.reset_index()[
        _INDEX_COLS + extra_levels + ["p_adj", "delta_pi"]
    ].rename(columns={"p_adj": "dtu_p_adj", "delta_pi": "dtu_delta_pi"})
    dtu["_gene"] = dtu["gene_id"].astype(str)
    dtu["_a"] = dtu["group_a"].astype(str)
    dtu["_b"] = dtu["group_b"].astype(str)

    dge = _dge_both_orientations(dge_df)
    shared_pairs = set(zip(dtu["_a"], dtu["_b"])) & set(zip(dge["_a"], dge["_b"]))
    if not shared_pairs:
        raise ValueError(
            "classify_dtu_vs_dge: the DTU and DGE tables share no group "
            f"pair. DTU pairs: {sorted(set(zip(dtu['_a'], dtu['_b'])))[:5]!r}; "
            f"DGE pairs: {sorted(set(zip(dge['_a'], dge['_b'])))[:5]!r}. The "
            "two sides were computed on different group labels — every gene "
            "would be mislabelled 'switch_only'."
        )

    keys = ["_gene", "_a", "_b"]
    merged = dtu.merge(dge, on=keys, how="left")

    dtu_p = merged["dtu_p_adj"].to_numpy(dtype=np.float64)
    dtu_eff = merged["dtu_delta_pi"].to_numpy(dtype=np.float64)
    dge_lfc = merged["dge_logfc"].to_numpy(dtype=np.float64)
    dge_p = merged["dge_p_adj"].to_numpy(dtype=np.float64)
    observed = merged["_hit"].notna().to_numpy()

    # NaN on either side compares False throughout, which is the intended
    # "cannot be called significant" outcome.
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
    sig_idx = np.flatnonzero(both_sig)
    direction[sig_idx] = same_dir[sig_idx].tolist()
    merged["direction_match"] = direction
    # A hit whose logfc/p is NaN is indistinguishable from a miss downstream;
    # collapse both to NaN so summary["n_dge_unmatched"] counts them alike.
    merged.loc[~observed, ["dge_p_adj", "dge_logfc"]] = np.nan

    n_unmatched = int((~observed).sum())
    if n_unmatched:
        warnings.warn(
            f"classify_dtu_vs_dge: {n_unmatched} of {len(merged)} DTU "
            "(gene, pair) rows have no DGE record and are scored as "
            "not-differentially-expressed — DTU-significant ones therefore "
            "land in 'switch_only'. If the DGE block came from "
            "tl.markers, raise n_top (scanpy keeps only the top genes per "
            "group) or pass dge_df=.",
            UserWarning,
            stacklevel=3,
        )

    if not include_nonsignificant:
        merged = merged[merged["label"] != ""]
    res = merged.set_index(_INDEX_COLS + extra_levels)[list(_OUT_COLS)]
    res["label"] = pd.Categorical(res["label"], categories=[*_LABELS, ""])
    return res
