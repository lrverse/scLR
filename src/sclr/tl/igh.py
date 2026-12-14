"""Cell-level IgH clone calling, gated rescue, and intra-clonal class switching."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from lrdata import LongData

from sclr._resolvers import read_uns_payload, resolve_obs_groups, write_uns_payload

__all__ = ["call_igh_clones"]


def call_igh_clones(
    ldata: LongData,
    *,
    igh_key: str = "igh",
    clone_col: str | None = None,
    rescue_groups: Sequence[str] | None = None,
    groupby: str | None = None,
    min_match_score: float | None = None,
    min_molecules: int = 3,
    min_dominant_frac: float = 0.6,
    key_added: str = "igh_clones",
    copy: bool = False,
) -> LongData | None:
    """Call cell-level IgH clones, gated plasma rescue, and intra-clonal class switching.

    Pure pandas/numpy post-processing on ``ldata.uns[igh_key]`` built by
    :func:`sclr.bam.profile_igh_from_bam`. Passing ``min_match_score`` requires
    per-molecule scores (``profile_igh_from_bam(..., store_molecules=True)``)
    and fails fast otherwise.

    Heavy-chain needle aliases stored in ``uns[igh_key]['tables']['clone_aliases']``
    are resolved automatically when computing V(D)J concordance and choosing the
    display clone ID (preferring the most abundant 10x clone in ``clone_col``
    when available). Intra-clonal class switching requires clone-member cells
    committed (``>= min_molecules`` own-clone molecules and
    ``>= min_dominant_frac`` class purity) to at least two distinct Ig classes,
    preventing trace chimeric or ambient reads from triggering false switches.

    Parameters
    ----------
    ldata
        Container holding ``ldata.uns[igh_key]``.
    igh_key
        Input payload key written by :func:`sclr.bam.profile_igh_from_bam`.
    clone_col
        Optional ``ldata.obs`` column with existing V(D)J clone calls for
        concordance validation and identifying uncalled cells eligible for
        rescue.
    rescue_groups
        Group label(s) in ``groupby`` eligible for long-read clone rescue when
        ``clone_col`` is missing. Setting this gates rescue strictly to those
        groups (for example ``["Plasma cell"]``) so ambient IgH transcripts in
        other cell types are never rescued.
    groupby
        ``ldata.obs`` column defining cell groups (required when
        ``rescue_groups`` is provided).
    min_match_score
        Optional override for per-molecule CDR3 match score threshold. Requires
        ``store_molecules=True`` in :func:`sclr.bam.profile_igh_from_bam`.
    min_molecules
        Minimum CDR3-matched molecules per cell for clone calling and for
        cell-level Ig class commitment.
    min_dominant_frac
        Minimum fraction of matched molecules supporting the dominant clone
        (and dominant Ig class for cell-level class commitment).
    key_added
        Destination key in ``ldata.uns``.
    copy
        Return a modified copy instead of updating ``ldata`` in place.

    Returns
    -------
    LongData | None
        Updated container if ``copy=True``, otherwise ``None`` (writes
        ``ldata.uns[key_added]`` with tables ``cell_calls``, ``clones``, and
        ``class_switching``).
    """
    if min_molecules < 1:
        msg = f"min_molecules must be >= 1, got {min_molecules}"
        raise ValueError(msg)
    if not (0.5 <= min_dominant_frac <= 1.0):
        msg = f"min_dominant_frac must be in [0.5, 1.0], got {min_dominant_frac}"
        raise ValueError(msg)

    target_ld = ldata.copy() if copy else ldata
    payload, cell_counts = read_uns_payload(
        target_ld,
        igh_key,
        modality=None,
        table="cell_counts",
        require=True,
        producer="sclr.bam.profile_igh_from_bam",
    )

    if min_match_score is not None:
        if "molecules" not in payload.get("tables", {}):
            msg = (
                f"uns[{igh_key!r}]['tables']['molecules'] not found; "
                "cannot override min_match_score on aggregated cell_counts — "
                "re-run sclr.bam.profile_igh_from_bam(..., store_molecules=True)."
            )
            raise ValueError(msg)
        mol_df = payload["tables"]["molecules"].copy()
        unique_best = mol_df["second_best_score"].isna() | (mol_df["best_score"] > mol_df["second_best_score"])
        mol_df["matched_clone"] = mol_df["best_clone"].where(
            (mol_df["best_score"] >= float(min_match_score)) & unique_best, pd.NA
        )
        cc = (
            mol_df.groupby(["cell", "isotype", "ig_class", "form", "matched_clone"], dropna=False, sort=False)
            .agg(n_molecules=("umi", "size"))
            .reset_index()
        )
    else:
        cc = cell_counts.copy()

    if rescue_groups is not None and groupby is None:
        msg = "`groupby` is required when `rescue_groups` is specified"
        raise ValueError(msg)

    group_series: pd.Series | None = None
    rescue_set: set[str] | None = None
    if groupby is not None:
        group_series = resolve_obs_groups(target_ld, groupby, modality=None).astype(str)
        if rescue_groups is not None:
            rescue_list = [rescue_groups] if isinstance(rescue_groups, str) else [str(g) for g in rescue_groups]
            valid_g = set(group_series.dropna())
            unknown = [g for g in rescue_list if g not in valid_g]
            if unknown:
                msg = f"rescue_groups contains unknown label(s) {unknown!r} (available: {sorted(valid_g)!r})"
                raise ValueError(msg)
            rescue_set = set(rescue_list)

    vdj_series: pd.Series | None = None
    if clone_col is not None:
        if clone_col not in target_ld.obs.columns:
            msg = f"clone_col={clone_col!r} not found in ldata.obs"
            raise ValueError(msg)
        vdj_series = target_ld.obs[clone_col]

    donor_col = payload.get("params", {}).get("donor_col")
    has_donor = bool(donor_col) and (str(donor_col) in target_ld.obs.columns)
    cell_to_donor: dict[str, str] = (
        target_ld.obs[str(donor_col)].astype(str).to_dict() if has_donor else {}
    )

    # Resolve heavy-chain needle alias equivalence classes scoped by donor when donor_col is active.
    alias_to_canon: dict[tuple[str, str], str] = {}
    canon_to_display: dict[tuple[str, str], str] = {}
    alias_df = payload.get("tables", {}).get("clone_aliases")
    if isinstance(alias_df, pd.DataFrame) and not alias_df.empty:
        donors_col = alias_df["donor"].astype(str) if ("donor" in alias_df.columns and has_donor) else pd.Series("__all__", index=alias_df.index)
        for d_s, cid_s, can_s in zip(donors_col, alias_df["clone_id"].astype(str), alias_df["canonical_clone"].astype(str), strict=True):
            alias_to_canon[(d_s, cid_s)] = can_s
        obs_counts: dict[tuple[str, str], int] = {}
        if vdj_series is not None:
            for c_id, val in vdj_series.dropna().items():
                dk = cell_to_donor.get(str(c_id), "__all__") if has_donor else "__all__"
                obs_counts[(dk, str(val))] = obs_counts.get((dk, str(val)), 0) + 1
        for (d_s, canon), grp in alias_df.groupby([donors_col, alias_df["canonical_clone"].astype(str)], sort=False):
            cids = grp["clone_id"].astype(str).tolist()
            best_cid = max(cids, key=lambda c: (obs_counts.get((str(d_s), c), 0), c == str(canon), -len(c), c))
            canon_to_display[(str(d_s), str(canon))] = best_cid

    # Per-cell clone calls from matched molecules.
    matched = cc[cc["matched_clone"].notna()].copy()
    call_rows: list[dict] = []

    by_cell_all = {str(c): g for c, g in cc.groupby("cell", sort=False)}
    by_cell_mat = {str(c): g for c, g in matched.groupby("cell", sort=False)}
    cell_to_canon_call: dict[str, tuple[str, str]] = {}

    for cell in sorted(by_cell_all):
        donor_k = cell_to_donor.get(cell, "__all__") if has_donor else "__all__"
        g_all = by_cell_all[cell]
        n_total = int(g_all["n_molecules"].sum())
        n_sec = int(g_all.loc[g_all["form"] == "secreted", "n_molecules"].sum())
        n_mem = int(g_all.loc[g_all["form"] == "membrane", "n_molecules"].sum())

        g_mat = by_cell_mat.get(cell)
        dom_canon: str | None = None
        if g_mat is not None and len(g_mat):
            per_c = g_mat.groupby("matched_clone", sort=False)["n_molecules"].sum().sort_values(ascending=False)
            n_mat = int(per_c.sum())
            dom_canon = str(per_c.index[0])
            dom_n = int(per_c.iloc[0])
            dom_frac = dom_n / n_mat
            lr_called = (n_mat >= min_molecules) and (dom_frac >= min_dominant_frac)
            lr_clone = canon_to_display.get((donor_k, dom_canon), dom_canon) if lr_called else pd.NA
            cls_sub = g_mat.loc[g_mat["matched_clone"] == dom_canon].dropna(subset=["ig_class"]).groupby("ig_class")["n_molecules"].sum()
            dom_class = str(cls_sub.idxmax()) if len(cls_sub) else pd.NA
        else:
            n_mat = 0
            dom_frac = float("nan")
            lr_called = False
            lr_clone = pd.NA
            cls_sub = g_all.dropna(subset=["ig_class"]).groupby("ig_class")["n_molecules"].sum()
            dom_class = str(cls_sub.idxmax()) if len(cls_sub) else pd.NA

        vdj_val = pd.NA
        if vdj_series is not None and cell in vdj_series.index and pd.notna(vdj_series.at[cell]):
            vdj_val = str(vdj_series.at[cell])

        in_rescue_grp = True
        if rescue_set is not None and group_series is not None:
            in_rescue_grp = (cell in group_series.index) and (group_series.at[cell] in rescue_set)

        rescued = bool(pd.isna(vdj_val) and lr_called and in_rescue_grp)
        if pd.notna(vdj_val) and lr_called and dom_canon is not None:
            if alias_to_canon:
                vdj_canon = alias_to_canon.get((donor_k, str(vdj_val)))
                concordant: bool | object = (dom_canon == vdj_canon) if vdj_canon is not None else pd.NA
            else:
                concordant = str(lr_clone) == str(vdj_val)
        else:
            concordant = pd.NA

        if pd.notna(vdj_val):
            final_clone = vdj_val
        elif rescued:
            final_clone = lr_clone
        else:
            final_clone = pd.NA

        if lr_called and dom_canon is not None and (pd.notna(vdj_val) or rescued or rescue_set is None):
            cell_to_canon_call[cell] = (donor_k, dom_canon)

        call_rows.append(
            {
                "cell": cell,
                "group": group_series.at[cell] if (group_series is not None and cell in group_series.index) else pd.NA,
                "n_molecules": n_total,
                "n_matched": n_mat,
                "n_secreted": n_sec,
                "n_membrane": n_mem,
                "dominant_class": dom_class,
                "dominant_frac": float(dom_frac),
                "lr_clone": lr_clone,
                "vdj_clone": vdj_val,
                "rescued": rescued,
                "concordant": concordant,
                "final_clone": final_clone,
            }
        )

    call_cols = [
        "cell", "group", "n_molecules", "n_matched", "n_secreted", "n_membrane",
        "dominant_class", "dominant_frac", "lr_clone", "vdj_clone", "rescued", "concordant", "final_clone",
    ]
    cell_calls = pd.DataFrame(call_rows, columns=call_cols)
    for col in ("cell", "group", "dominant_class", "lr_clone", "vdj_clone", "final_clone"):
        cell_calls[col] = cell_calls[col].astype(pd.StringDtype())
    cell_calls["concordant"] = cell_calls["concordant"].astype("boolean")

    # Per-clone summary and cell-committed intra-clonal class switching.
    clone_rows: list[dict] = []
    switch_rows: list[dict] = []

    if cell_to_canon_call:
        accepted = cell_calls[cell_calls["cell"].astype(str).isin(cell_to_canon_call)].copy()
        accepted["_donor_k"] = accepted["cell"].astype(str).map(lambda c: cell_to_canon_call[c][0])
        accepted["_canon"] = accepted["cell"].astype(str).map(lambda c: cell_to_canon_call[c][1])

        cm = matched[matched["cell"].astype(str).isin(cell_to_canon_call)].copy()
        cm["_donor_k"] = cm["cell"].astype(str).map(lambda c: cell_to_canon_call[c][0])
        cm = cm[cm["matched_clone"].astype(str) == cm["cell"].astype(str).map(lambda c: cell_to_canon_call[c][1])]
        cm_by_key = {(str(dk), str(ck)): g for (dk, ck), g in cm.groupby(["_donor_k", "matched_clone"], sort=False)}

        for (donor_k, canon), g_cells in accepted.groupby(["_donor_k", "_canon"], sort=False):
            donor_s, canon_s = str(donor_k), str(canon)
            cid_s = canon_to_display.get((donor_s, canon_s), canon_s)
            g_mol = cm_by_key.get((donor_s, canon_s))
            if g_mol is None or g_mol.empty:
                continue

            # Cell-level Ig class commitment on own-clone molecules.
            g_cls = g_mol.dropna(subset=["ig_class"])
            committed_cells: dict[str, int] = {}
            committed_cls_order: list[str] = []
            n_committed = 0
            if not g_cls.empty:
                per_cell_cls = g_cls.groupby(["cell", "ig_class"], sort=False)["n_molecules"].sum()
                for _cell_id, sub_s in per_cell_cls.groupby(level=0, sort=False):
                    tot_c = int(sub_s.sum())
                    if tot_c < min_molecules:
                        continue
                    top_idx = sub_s.idxmax()
                    top_cls = str(top_idx[1])
                    if int(sub_s.loc[top_idx]) / tot_c >= min_dominant_frac:
                        committed_cells[top_cls] = committed_cells.get(top_cls, 0) + 1
                        n_committed += 1

            cls_mol = g_cls.groupby("ig_class")["n_molecules"].sum().sort_values(ascending=False)
            if committed_cells:
                committed_cls_order = sorted(
                    committed_cells.keys(),
                    key=lambda k: (-committed_cells[k], -int(cls_mol.get(k, 0)), k),
                )
            dom_cls = committed_cls_order[0] if committed_cls_order else (str(cls_mol.index[0]) if len(cls_mol) else pd.NA)
            n_mol_tot = int(g_mol["n_molecules"].sum())

            clone_rows.append(
                {
                    "clone_id": cid_s,
                    "n_cells_lr": len(g_cells),
                    "n_cells_committed": n_committed,
                    "n_cells_rescued": int(g_cells["rescued"].sum()),
                    "n_molecules": n_mol_tot,
                    "n_secreted": int(g_mol.loc[g_mol["form"] == "secreted", "n_molecules"].sum()),
                    "n_membrane": int(g_mol.loc[g_mol["form"] == "membrane", "n_molecules"].sum()),
                    "dominant_class": dom_cls,
                    "n_classes": len(committed_cls_order),
                    "classes": ";".join(committed_cls_order),
                }
            )
            if len(committed_cls_order) >= 2:
                cls_mol_tot = int(cls_mol.sum())
                major_mol = int(cls_mol.get(committed_cls_order[0], 0))
                minor_share = (cls_mol_tot - major_mol) / cls_mol_tot if cls_mol_tot > 0 else 0.0
                switch_rows.append(
                    {
                        "clone_id": cid_s,
                        "n_classes": len(committed_cls_order),
                        "classes": ";".join(committed_cls_order),
                        "class_cells": ";".join(f"{k}:{committed_cells[k]}" for k in committed_cls_order),
                        "class_molecules": ";".join(f"{k}:{int(cls_mol.get(k, 0))}" for k in committed_cls_order),
                        "minor_molecule_share": float(minor_share),
                        "n_cells_committed": n_committed,
                        "n_cells_lr": len(g_cells),
                    }
                )

    clones_df = pd.DataFrame(
        clone_rows,
        columns=[
            "clone_id", "n_cells_lr", "n_cells_committed", "n_cells_rescued", "n_molecules",
            "n_secreted", "n_membrane", "dominant_class", "n_classes", "classes",
        ],
    )
    for col in ("clone_id", "dominant_class", "classes"):
        clones_df[col] = clones_df[col].astype(pd.StringDtype())

    switch_df = pd.DataFrame(
        switch_rows,
        columns=[
            "clone_id", "n_classes", "classes", "class_cells", "class_molecules",
            "minor_molecule_share", "n_cells_committed", "n_cells_lr",
        ],
    )
    for col in ("clone_id", "classes", "class_cells", "class_molecules"):
        switch_df[col] = switch_df[col].astype(pd.StringDtype())

    valid_conc = cell_calls["concordant"].dropna()
    conc_rate = float(valid_conc.mean()) if len(valid_conc) else float("nan")

    write_uns_payload(
        target_ld,
        key_added,
        params={
            "igh_key": igh_key,
            "clone_col": clone_col,
            "rescue_groups": sorted(rescue_set) if rescue_set is not None else None,
            "groupby": groupby,
            "min_match_score": None if min_match_score is None else float(min_match_score),
            "min_molecules": int(min_molecules),
            "min_dominant_frac": float(min_dominant_frac),
        },
        tables={
            "cell_calls": cell_calls,
            "clones": clones_df,
            "class_switching": switch_df,
        },
        summary={
            "n_cells_profiled": len(cell_calls),
            "n_cells_lr_called": int(cell_calls["lr_clone"].notna().sum()),
            "n_cells_rescued": int(cell_calls["rescued"].sum()),
            "n_clones": len(clones_df),
            "n_switched_clones": len(switch_df),
            "vdj_concordance": conc_rate,
        },
    )
    return target_ld if copy else None
