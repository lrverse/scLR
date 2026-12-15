"""Cell-level IgH clone calling, gated rescue, and intra-clonal class switching."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import pandas as pd
from lrdata import LongData

from sclr._resolvers import read_uns_payload, write_uns_payload
from sclr.pp._mudata_utils import safe_copy
from sclr.tl.allelic import _STR, _resolve_container_groups, _typed_frame

__all__ = ["call_igh_clones"]


def _top_key(counts: dict[str, int]) -> str:
    """Return the key with maximum count, breaking ties deterministically by key."""
    return min(counts, key=lambda k: (-counts[k], k))


def _obs_str_map(series: pd.Series) -> dict[str, str]:
    """Map non-null, non-blank ``obs`` entries to stripped strings (preserving missingness)."""
    s = series.dropna().astype(str).str.strip()
    s = s[s != ""]
    return dict(zip(s.index.astype(str), s, strict=True))


def _resolve_aliases(
    alias_df: pd.DataFrame | None,
    cell_to_vdj: dict[str, str],
    cell_to_donor: dict[str, str],
    *,
    has_donor: bool,
) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], str]]:
    """Map heavy-chain needle aliases to canonical clones and preferred display IDs."""
    alias_to_canon: dict[tuple[str, str], str] = {}
    canon_to_display: dict[tuple[str, str], str] = {}
    if not isinstance(alias_df, pd.DataFrame) or alias_df.empty:
        return alias_to_canon, canon_to_display

    donors = (
        alias_df["donor"].astype(str)
        if ("donor" in alias_df.columns and has_donor)
        else pd.Series("__all__", index=alias_df.index)
    )
    for d_s, cid_s, can_s in zip(donors, alias_df["clone_id"].astype(str), alias_df["canonical_clone"].astype(str), strict=True):
        alias_to_canon[(d_s, cid_s)] = can_s

    obs_counts: dict[tuple[str, str], int] = defaultdict(int)
    for c_id, val in cell_to_vdj.items():
        obs_counts[(cell_to_donor.get(c_id, "__all__") if has_donor else "__all__", val)] += 1
    for (d_s, canon), grp in alias_df.groupby([donors, alias_df["canonical_clone"].astype(str)], sort=False, observed=True):
        cids = grp["clone_id"].astype(str).tolist()
        canon_to_display[(str(d_s), str(canon))] = max(
            cids, key=lambda c: (obs_counts[(str(d_s), c)], c == str(canon), -len(c), c),
        )
    return alias_to_canon, canon_to_display


def _aggregate_counts(cc: pd.DataFrame):
    """Single-pass aggregation of ``cell_counts`` into per-cell and per-(cell, clone) dicts."""
    # cell -> [n_total, n_secreted, n_membrane]
    cell_forms: dict[str, list[int]] = {}
    cell_all_cls: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    cell_clone_n: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    # (cell, clone) -> [n_secreted, n_membrane]
    clone_forms: dict[tuple[str, str], list[int]] = {}
    clone_cls: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))

    if len(cc) == 0:
        return cell_forms, cell_all_cls, cell_clone_n, clone_forms, clone_cls

    for cell_raw, ig_raw, form_raw, mc_raw, nm_val in zip(
        cc["cell"].to_numpy(),
        cc["ig_class"].to_numpy(),
        cc["form"].to_numpy(),
        cc["matched_clone"].to_numpy(),
        cc["n_molecules"].to_numpy(dtype=np.int64),
        strict=True,
    ):
        nm = int(nm_val)
        cell = str(cell_raw)
        cf = cell_forms.get(cell)
        if cf is None:
            cf = [0, 0, 0]
            cell_forms[cell] = cf
        cf[0] += nm
        fi = 1 if form_raw == "secreted" else (2 if form_raw == "membrane" else 0)
        if fi:
            cf[fi] += nm

        ig_s = str(ig_raw) if pd.notna(ig_raw) and str(ig_raw) != "" else ""
        if ig_s:
            cell_all_cls[cell][ig_s] += nm
        if pd.notna(mc_raw):
            mc_s = str(mc_raw)
            if mc_s:
                cell_clone_n[cell][mc_s] += nm
                key_cm = (cell, mc_s)
                if fi:
                    cmf = clone_forms.get(key_cm)
                    if cmf is None:
                        cmf = [0, 0]
                        clone_forms[key_cm] = cmf
                    cmf[fi - 1] += nm
                if ig_s:
                    clone_cls[key_cm][ig_s] += nm

    return cell_forms, cell_all_cls, cell_clone_n, clone_forms, clone_cls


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

    Pure post-processing on ``ldata.uns[igh_key]`` built by
    :func:`sclr.bam.profile_igh_from_bam`. Passing ``min_match_score`` requires
    per-molecule scores (``profile_igh_from_bam(..., store_molecules=True)``)
    and fails fast otherwise.
    """
    if min_molecules < 1:
        msg = f"min_molecules must be >= 1, got {min_molecules}"
        raise ValueError(msg)
    if not (np.isfinite(min_dominant_frac) and 0.5 <= min_dominant_frac <= 1.0):
        msg = f"min_dominant_frac must be in [0.5, 1.0], got {min_dominant_frac}"
        raise ValueError(msg)
    if min_match_score is not None and not (np.isfinite(min_match_score) and 0.0 <= float(min_match_score) <= 100.0):
        msg = f"min_match_score must be in [0, 100], got {min_match_score}"
        raise ValueError(msg)
    if rescue_groups is not None and groupby is None:
        msg = "`groupby` is required when `rescue_groups` is specified"
        raise ValueError(msg)

    payload, cc = read_uns_payload(
        ldata, igh_key, modality=None, table="cell_counts",
        require=True, producer="sclr.bam.profile_igh_from_bam",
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
        # Drop unmatched V-only molecules to match sclr.bam.profile_igh_from_bam.
        mol_df = mol_df[mol_df["isotype"].notna() | mol_df["matched_clone"].notna()]
        cc = (
            mol_df.groupby(["cell", "isotype", "ig_class", "form", "matched_clone"], dropna=False, sort=False, observed=True)
            .size()
            .reset_index(name="n_molecules")
        )

    cell_to_group: dict[str, str] = {}
    rescue_set: set[str] | None = None
    if groupby is not None:
        cell_to_group = _obs_str_map(_resolve_container_groups(ldata, groupby))
        if rescue_groups is not None:
            rescue_list = [rescue_groups] if isinstance(rescue_groups, str) else [str(g) for g in rescue_groups]
            valid_g = set(cell_to_group.values())
            unknown = [g for g in rescue_list if g not in valid_g]
            if not rescue_list or unknown:
                msg = f"rescue_groups contains unknown or empty label(s) {unknown!r} (available: {sorted(valid_g)!r})"
                raise ValueError(msg)
            rescue_set = set(rescue_list)

    cell_to_vdj: dict[str, str] = {}
    if clone_col is not None:
        if clone_col not in ldata.obs.columns:
            msg = f"clone_col={clone_col!r} not found in ldata.obs"
            raise ValueError(msg)
        cell_to_vdj = _obs_str_map(ldata.obs[clone_col])

    donor_col = payload.get("params", {}).get("donor_col")
    has_donor = bool(donor_col)
    if has_donor and str(donor_col) not in ldata.obs.columns:
        msg = (
            f"uns[{igh_key!r}]['params']['donor_col']={donor_col!r} not found in ldata.obs; "
            "restore the donor column so donor-scoped clones are not merged across patients."
        )
        raise ValueError(msg)
    cell_to_donor = _obs_str_map(ldata.obs[str(donor_col)]) if has_donor else {}

    alias_to_canon, canon_to_display = _resolve_aliases(
        payload.get("tables", {}).get("clone_aliases"), cell_to_vdj, cell_to_donor, has_donor=has_donor,
    )
    cell_forms, cell_all_cls, cell_clone_n, clone_forms, clone_cls = _aggregate_counts(cc)

    # Per-cell clone calls.
    call_rows: list[dict] = []
    clone_members: dict[tuple[str, str], list[tuple[str, bool]]] = defaultdict(list)

    for cell in sorted(cell_forms):
        donor_k = cell_to_donor.get(cell, "__all__") if has_donor else "__all__"
        n_total, n_sec, n_mem = cell_forms[cell]
        c_counts = cell_clone_n.get(cell)
        n_mat = sum(c_counts.values()) if c_counts else 0

        if n_mat > 0:
            dom_canon: str | None = _top_key(c_counts)
            dom_frac = c_counts[dom_canon] / n_mat
            lr_called = (n_mat >= min_molecules) and (dom_frac >= min_dominant_frac)
            lr_clone: object = canon_to_display.get((donor_k, dom_canon), dom_canon) if lr_called else pd.NA
            cls_src = (clone_cls.get((cell, dom_canon)) if lr_called else None) or cell_all_cls.get(cell)
        else:
            dom_canon, dom_frac, lr_called, lr_clone = None, float("nan"), False, pd.NA
            cls_src = cell_all_cls.get(cell)
        dom_class: object = _top_key(cls_src) if cls_src else pd.NA

        vdj_val: object = cell_to_vdj.get(cell, pd.NA)
        grp_val: object = cell_to_group.get(cell, pd.NA)
        in_rescue_grp = rescue_set is None or (grp_val in rescue_set)
        rescued = bool(pd.isna(vdj_val) and lr_called and in_rescue_grp)

        if pd.notna(vdj_val) and lr_called and dom_canon is not None:
            if alias_to_canon:
                vdj_canon = alias_to_canon.get((donor_k, str(vdj_val)))
                concordant: bool | object = (dom_canon == vdj_canon) if vdj_canon is not None else pd.NA
            else:
                concordant = str(lr_clone) == str(vdj_val)
        else:
            concordant = pd.NA

        final_clone = vdj_val if pd.notna(vdj_val) else (lr_clone if rescued else pd.NA)
        if lr_called and dom_canon is not None and (concordant is True or (concordant is not False and in_rescue_grp)):
            clone_members[(donor_k, dom_canon)].append((cell, rescued))

        call_rows.append(
            {
                "cell": cell, "group": grp_val, "n_molecules": n_total, "n_matched": n_mat,
                "n_secreted": n_sec, "n_membrane": n_mem, "dominant_class": dom_class,
                "dominant_frac": float(dom_frac), "lr_clone": lr_clone, "vdj_clone": vdj_val,
                "rescued": rescued, "concordant": concordant, "final_clone": final_clone,
            }
        )

    cell_calls = _typed_frame(
        call_rows,
        {
            "cell": _STR, "group": _STR, "n_molecules": np.int64, "n_matched": np.int64,
            "n_secreted": np.int64, "n_membrane": np.int64, "dominant_class": _STR,
            "dominant_frac": np.float64, "lr_clone": _STR, "vdj_clone": _STR,
            "rescued": bool, "concordant": "boolean", "final_clone": _STR,
        },
    )

    # Per-clone summary and cell-committed intra-clonal class switching.
    clone_rows: list[dict] = []
    switch_rows: list[dict] = []
    for (donor_s, canon_s), members in clone_members.items():
        cid_s = canon_to_display.get((donor_s, canon_s), canon_s)
        n_mol_tot = n_sec_tot = n_mem_tot = n_rescued = n_committed = 0
        cls_mol: dict[str, int] = defaultdict(int)
        committed_cells: dict[str, int] = defaultdict(int)

        for cell, was_rescued in members:
            n_rescued += int(was_rescued)
            key_cm = (cell, canon_s)
            n_mol_tot += cell_clone_n[cell].get(canon_s, 0)
            cmf = clone_forms.get(key_cm)
            if cmf is not None:
                n_sec_tot += cmf[0]
                n_mem_tot += cmf[1]
            cls_map = clone_cls.get(key_cm)
            if cls_map:
                tot_c = sum(cls_map.values())
                for ig_k, cnt in cls_map.items():
                    cls_mol[ig_k] += cnt
                if tot_c >= min_molecules:
                    top_cls = _top_key(cls_map)
                    if cls_map[top_cls] / tot_c >= min_dominant_frac:
                        committed_cells[top_cls] += 1
                        n_committed += 1

        if n_mol_tot == 0:
            continue

        committed_order = sorted(committed_cells, key=lambda k: (-committed_cells[k], -cls_mol[k], k))
        dom_cls: object = committed_order[0] if committed_order else (_top_key(cls_mol) if cls_mol else pd.NA)
        donor_prefix = {"donor": donor_s} if has_donor else {}

        clone_rows.append(
            {
                "clone_id": cid_s, **donor_prefix,
                "n_cells_lr": len(members), "n_cells_committed": n_committed, "n_cells_rescued": n_rescued,
                "n_molecules": n_mol_tot, "n_secreted": n_sec_tot, "n_membrane": n_mem_tot,
                "dominant_class": dom_cls, "n_classes": len(committed_order), "classes": ";".join(committed_order),
            }
        )
        if len(committed_order) >= 2:
            cls_mol_tot = sum(cls_mol.values())
            minor_share = (cls_mol_tot - cls_mol[committed_order[0]]) / cls_mol_tot if cls_mol_tot > 0 else 0.0
            switch_rows.append(
                {
                    "clone_id": cid_s, **donor_prefix,
                    "n_classes": len(committed_order), "classes": ";".join(committed_order),
                    "class_cells": ";".join(f"{k}:{committed_cells[k]}" for k in committed_order),
                    "class_molecules": ";".join(f"{k}:{cls_mol[k]}" for k in committed_order),
                    "minor_molecule_share": float(minor_share),
                    "n_cells_committed": n_committed, "n_cells_lr": len(members),
                }
            )

    donor_dt = {"donor": _STR} if has_donor else {}
    clones_df = _typed_frame(
        clone_rows,
        {
            "clone_id": _STR, **donor_dt, "n_cells_lr": np.int64, "n_cells_committed": np.int64,
            "n_cells_rescued": np.int64, "n_molecules": np.int64, "n_secreted": np.int64,
            "n_membrane": np.int64, "dominant_class": _STR, "n_classes": np.int64, "classes": _STR,
        },
    )
    switch_df = _typed_frame(
        switch_rows,
        {
            "clone_id": _STR, **donor_dt, "n_classes": np.int64, "classes": _STR,
            "class_cells": _STR, "class_molecules": _STR, "minor_molecule_share": np.float64,
            "n_cells_committed": np.int64, "n_cells_lr": np.int64,
        },
    )

    valid_conc = cell_calls["concordant"].dropna()
    target_ld = safe_copy(ldata) if copy else ldata
    write_uns_payload(
        target_ld,
        key_added,
        params={
            "igh_key": igh_key, "clone_col": clone_col,
            "rescue_groups": sorted(rescue_set) if rescue_set is not None else None,
            "groupby": groupby, "min_match_score": None if min_match_score is None else float(min_match_score),
            "min_molecules": int(min_molecules), "min_dominant_frac": float(min_dominant_frac),
        },
        tables={"cell_calls": cell_calls, "clones": clones_df, "class_switching": switch_df},
        summary={
            "n_cells_profiled": len(cell_calls),
            "n_cells_lr_called": int(cell_calls["lr_clone"].notna().sum()),
            "n_cells_rescued": int(cell_calls["rescued"].sum()),
            "n_clones": len(clones_df),
            "n_switched_clones": len(switch_df),
            "vdj_concordance": float(valid_conc.mean()) if len(valid_conc) else float("nan"),
        },
    )
    return target_ld if copy else None
