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
Two parallel result tables, both indexed by the same comparison key:

  - **DTU** (required): produced by :func:`sclr.tl.dtu` (or
    :func:`sclr.tl.die`). Read from
    ``ldata.mod["gene"].uns[dtu_key]["results"]`` — DataFrame indexed by
    ``(gene_id, group_a, group_b)`` with columns ``p_adj`` and
    ``effect_size`` (or ``delta_pi`` for DIE). Sign convention:
    positive = winning isoform is enriched in ``group_b``.

  - **DGE**: either
       (a) scanpy ``rank_genes_groups`` result at
           ``ldata.mod[dge_modality].uns[dge_key]`` (structured
           arrays keyed by group; default ``reference="rest"``).
           We approximate the pair-relative direction by
           ``logfc(group_b vs rest) - logfc(group_a vs rest)`` and
           the pair-relative significance by ``min(p_adj_a, p_adj_b)``.
       (b) a user-supplied long-form DataFrame ``dge_df=`` with
           columns ``gene_id``, ``group_a``, ``group_b``, ``logfc``,
           ``p_adj`` — clean pair-relative semantics; preferred when
           the user has a pairwise DGE run.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from lrdata import LongData

from sclr._resolvers import write_uns_payload


_LABELS = ("coordinated", "opposing", "switch_only", "dge_only")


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
        ``ldata.mod[dtu_modality].uns[dtu_key]["results"]`` — output of
        :func:`sclr.tl.dtu` or :func:`sclr.tl.die`. Both produce the
        contract this function needs: a DataFrame indexed by
        ``(gene_id, group_a, group_b)`` with columns ``p_adj`` and an
        effect-size column (``effect_size`` for DTU, ``delta_pi`` for
        DIE). The effect-size sign convention is "positive = enriched
        in ``group_b``".
    dge_key
        ``ldata.mod[dge_modality].uns[dge_key]`` — scanpy
        ``rank_genes_groups`` output. Ignored when ``dge_df`` is
        provided.
    dge_modality, dtu_modality
        Which modalities to look on. Defaults: gene-level for both
        (DTU results live on the gene feature axis even though counts
        come from transcripts).
    dge_df
        Optional long-form DGE table to use INSTEAD of the scanpy
        struct. Must have columns ``gene_id``, ``group_a``,
        ``group_b``, ``logfc``, ``p_adj``. Use this when DGE was run
        pair-wise (the scanpy default is one-vs-rest, which we
        approximate as a fallback).
    alpha
        Significance threshold applied to both DTU and DGE adjusted
        p-values. Default 0.05.
    min_abs_logfc, min_abs_delta_pi
        Optional effect-size guardrails: a "significant" call requires
        ``|logfc| ≥ min_abs_logfc`` AND ``|delta_pi| ≥ min_abs_delta_pi``
        on top of the p-value cutoff. Defaults 0.0 (off).
    include_nonsignificant
        When True, rows where neither DTU nor DGE is significant are
        kept with label ``""``. Default False — drop them (the
        not-interesting case is silent).
    key_added
        Output lands at ``ldata.mod[dtu_modality].uns[key_added]``
        with the same ``{"params": {...}, "results": DataFrame}``
        shape as :func:`tl.dtu`. The DataFrame is indexed by
        ``(gene_id, group_a, group_b)`` and has columns
        ``label`` (Categorical over ``_LABELS``), ``dtu_p_adj``,
        ``dtu_delta_pi``, ``dge_p_adj``, ``dge_logfc``,
        ``direction_match`` (bool).
    copy
        Standard semantics.

    Raises
    ------
    ValueError
        Required inputs missing; DTU/DGE result shapes don't match
        the contract; ``alpha`` or other thresholds out of range.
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

    if dtu_modality not in ldata.mod:
        raise ValueError(
            f"classify_dtu_vs_dge: modality {dtu_modality!r} not in ldata.mod."
        )
    dtu_ad = ldata.mod[dtu_modality]
    if dtu_key not in dtu_ad.uns:
        raise ValueError(
            f"classify_dtu_vs_dge: ldata.mod[{dtu_modality!r}].uns has no "
            f"key {dtu_key!r}. Run tl.dtu / tl.die first."
        )
    dtu_payload = dtu_ad.uns[dtu_key]
    dtu_df = _extract_dtu_results(dtu_payload, dtu_key=dtu_key)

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
        dge_df = _scanpy_struct_to_pair_long(dge_ad.uns[dge_key])
        dge_source = f"mod[{dge_modality}].uns[{dge_key}]"

    rows = []
    dge_lookup_a = _index_dge_by_target_group(dge_df)
    for (gene_id, g_a, g_b), row in dtu_df.iterrows():
        dtu_p = float(row["p_adj"])
        dtu_eff = float(row["delta_pi"])  # signed; positive = up in group_b
        dge_logfc, dge_p = _pair_dge_lookup(
            dge_lookup_a, gene_id=gene_id, group_a=g_a, group_b=g_b,
        )

        dtu_sig = (
            (dtu_p < alpha) and (abs(dtu_eff) >= min_abs_delta_pi)
        )
        # DGE may not be observable (gene not in DGE table) — treat as
        # not-significant rather than crashing on a single missing row.
        dge_observable = (dge_logfc is not None and dge_p is not None)
        dge_sig = (
            dge_observable
            and (dge_p < alpha)
            and (abs(dge_logfc) >= min_abs_logfc)
        )

        # Direction match: DTU positive = winning iso UP in group_b.
        # DGE positive logfc = gene UP in group_b vs group_a.
        # Same sign → coordinated.
        direction_match: Optional[bool] = None
        if dtu_sig and dge_sig:
            # numpy bool → Python bool so _classify's identity checks work.
            direction_match = bool(np.sign(dtu_eff) == np.sign(dge_logfc))

        label = _classify(
            dtu_sig=dtu_sig, dge_sig=dge_sig,
            direction_match=direction_match,
        )
        if label == "" and not include_nonsignificant:
            continue
        rows.append({
            "gene_id": gene_id,
            "group_a": g_a,
            "group_b": g_b,
            "label": label,
            "dtu_p_adj": dtu_p,
            "dtu_delta_pi": dtu_eff,
            "dge_p_adj": dge_p if dge_observable else np.nan,
            "dge_logfc": dge_logfc if dge_observable else np.nan,
            "direction_match": direction_match,
        })

    if rows:
        res = pd.DataFrame(rows).set_index(["gene_id", "group_a", "group_b"])
        res["label"] = pd.Categorical(res["label"], categories=list(_LABELS) + [""])
    else:
        # Empty but with the canonical named index so write_uns_payload's
        # stable-ID validation passes (reachable when there are DTU rows
        # but none are significant with include_nonsignificant=False).
        res = pd.DataFrame(
            columns=[
                "label", "dtu_p_adj", "dtu_delta_pi",
                "dge_p_adj", "dge_logfc", "direction_match",
            ],
            index=pd.MultiIndex.from_tuples(
                [], names=["gene_id", "group_a", "group_b"]
            ),
        )
        res["label"] = pd.Categorical(res["label"], categories=list(_LABELS) + [""])

    write_uns_payload(
        dtu_ad,
        key_added,
        params={
            "dtu_key": dtu_key,
            "dge_key": dge_key,
            "dge_source": dge_source,
            "dge_modality": dge_modality,
            "dtu_modality": dtu_modality,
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
        },
    )
    return ldata if copy else None


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _extract_dtu_results(payload, *, dtu_key: str) -> pd.DataFrame:
    """Pull and validate the DTU results DataFrame.

    Accepts both tl.dtu (column ``effect_size``) and tl.die (column
    ``delta_pi``) outputs and normalizes to a single column name
    ``delta_pi``.
    """
    if not isinstance(payload, dict) or "results" not in payload:
        raise ValueError(
            f"classify_dtu_vs_dge: dtu.uns[{dtu_key!r}] does not look like "
            f"a sclr.tl result block (missing 'results' key)."
        )
    df = payload["results"]
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError(
            f"classify_dtu_vs_dge: dtu.uns[{dtu_key!r}]['results'] is empty."
        )
    needed_levels = {"gene_id", "group_a", "group_b"}
    if not needed_levels.issubset(set(df.index.names or [])):
        raise ValueError(
            f"classify_dtu_vs_dge: DTU results index has levels "
            f"{df.index.names!r}; need at least {sorted(needed_levels)!r}."
        )
    if "p_adj" not in df.columns:
        raise ValueError(
            "classify_dtu_vs_dge: DTU results missing 'p_adj' column."
        )
    # Effect-size column: tl.dtu uses 'effect_size', tl.die uses 'delta_pi'.
    if "delta_pi" in df.columns:
        eff_col = "delta_pi"
    elif "effect_size" in df.columns:
        eff_col = "effect_size"
    else:
        raise ValueError(
            "classify_dtu_vs_dge: DTU results need either 'delta_pi' or "
            "'effect_size' column (signed isoform-proportion shift)."
        )
    if eff_col != "delta_pi":
        df = df.rename(columns={eff_col: "delta_pi"})
    # If we have a 'stratum' index level (tl.die hierarchical), collapse it
    # into the gene_id so the join still works one row per (gene, pair).
    # Caller can re-stratify by interpreting gene_id as "gene|stratum" then.
    if "stratum" in (df.index.names or []):
        df = df.reset_index()
        df["gene_id"] = (
            df["gene_id"].astype(str) + "|" + df["stratum"].astype(str)
        )
        df = df.drop(columns=["stratum"]).set_index(["gene_id", "group_a", "group_b"])
    return df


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


def _scanpy_struct_to_pair_long(struct) -> pd.DataFrame:
    """Convert scanpy ``rank_genes_groups`` output to a long pair-relative table.

    Approximation: scanpy default ``reference="rest"`` gives per-group
    (logfc, p_adj) vs all-other-cells. For a pair ``(group_a, group_b)``
    we use
        ``logfc_b - logfc_a``        as the pair-relative log-fold-change
        ``min(p_adj_a, p_adj_b)``    as a conservative pair-relative p-value

    When scanpy was run with ``reference=group_a`` (explicit), the
    ``logfoldchanges`` field for ``group_b`` IS the pair-relative
    value directly; the approximation above still works because
    ``logfc_a`` of group_a vs itself is undefined (NaN) so we degrade
    to using ``logfc_b`` only.
    """
    if not isinstance(struct, dict):
        # scanpy stores structured arrays in an OrderedDict-like obj
        try:
            struct = dict(struct)
        except Exception as e:
            raise ValueError(
                "classify_dtu_vs_dge: cannot interpret the DGE block as a "
                "scanpy rank_genes_groups result."
            ) from e
    required = ("names", "logfoldchanges", "pvals_adj")
    for key in required:
        if key not in struct:
            raise ValueError(
                f"classify_dtu_vs_dge: scanpy DGE block missing "
                f"{key!r}. Run tl.markers first."
            )
    names = struct["names"]
    logfc = struct["logfoldchanges"]
    padj = struct["pvals_adj"]
    # names is a structured array; columns are group names.
    groups = list(names.dtype.names) if hasattr(names, "dtype") else list(names)
    rows: list[dict] = []
    per_group: dict[str, dict[str, tuple[float, float]]] = {}
    for g in groups:
        col_names = list(names[g]) if hasattr(names, "dtype") else list(names[g])
        col_logfc = list(logfc[g]) if hasattr(logfc, "dtype") else list(logfc[g])
        col_padj = list(padj[g]) if hasattr(padj, "dtype") else list(padj[g])
        per_group[g] = {
            str(n): (float(lc), float(pa))
            for n, lc, pa in zip(col_names, col_logfc, col_padj)
        }
    for i, g_a in enumerate(groups):
        for g_b in groups[i + 1:]:
            genes = set(per_group[g_a].keys()) & set(per_group[g_b].keys())
            for gene in genes:
                lc_a, pa_a = per_group[g_a][gene]
                lc_b, pa_b = per_group[g_b][gene]
                rows.append({
                    "gene_id": gene,
                    "group_a": g_a,
                    "group_b": g_b,
                    "logfc": lc_b - lc_a,
                    "p_adj": min(pa_a, pa_b),
                })
    return pd.DataFrame(rows)


def _index_dge_by_target_group(dge_df: pd.DataFrame) -> dict[tuple[str, str, str], tuple[float, float]]:
    """Build ``{(gene, group_a, group_b) -> (logfc, p_adj)}`` for O(1) lookup.

    Both orderings ``(a, b)`` and ``(b, a)`` are indexed so the caller
    can look up either direction; ``logfc`` is sign-flipped for the
    reverse direction.
    """
    out: dict[tuple[str, str, str], tuple[float, float]] = {}
    for _, r in dge_df.iterrows():
        gene = str(r["gene_id"])
        a, b = str(r["group_a"]), str(r["group_b"])
        lc = float(r["logfc"])
        pa = float(r["p_adj"])
        out[(gene, a, b)] = (lc, pa)
        out[(gene, b, a)] = (-lc, pa)
    return out


def _pair_dge_lookup(
    table: dict[tuple[str, str, str], tuple[float, float]],
    *,
    gene_id: str,
    group_a: str,
    group_b: str,
) -> tuple[Optional[float], Optional[float]]:
    """Return (logfc, p_adj) for the (gene, A, B) pair, or (None, None).

    When the DTU gene_id carries a ``|stratum`` suffix (from
    ``tl.die(stratify_by=...)``), fall back to the bare gene_id
    so that DGE lookups still match.
    """
    gid = str(gene_id)
    ga, gb = str(group_a), str(group_b)
    hit = table.get((gid, ga, gb))
    if hit is not None:
        return hit
    if "|" in gid:
        bare = gid.rsplit("|", 1)[0]
        hit = table.get((bare, ga, gb))
        if hit is not None:
            return hit
    return None, None


def _classify(
    *,
    dtu_sig: bool,
    dge_sig: bool,
    direction_match: Optional[bool],
) -> str:
    """Return one of the four labels, or "" for "not interesting"."""
    if dtu_sig and dge_sig:
        if direction_match is True:
            return "coordinated"
        if direction_match is False:
            return "opposing"
        # Both significant but direction undefined is impossible: the
        # caller computes direction_match exactly when both are sig.
        # Raise loudly if a future refactor breaks that invariant.
        raise ValueError(
            "_classify: dtu_sig and dge_sig are both True but "
            "direction_match is None; this is a caller bug."
        )
    if dtu_sig and not dge_sig:
        return "switch_only"
    if dge_sig and not dtu_sig:
        return "dge_only"
    return ""
