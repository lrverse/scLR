"""Tests for sclr.tl.call_igh_clones."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, read_h5lr, read_zarr, write_h5lr, write_zarr

import sclr


def _make_igh_ldata(*, with_molecules: bool = False) -> LongData:
    obs = pd.DataFrame(
        {
            "cell_type": ["Plasma cell", "Plasma cell", "B", "T"],
            "vdj_clone": ["CL1", pd.NA, pd.NA, pd.NA],
        },
        index=pd.Index(["p_known", "p_rescue", "b_ambient", "t_ambient"]),
    )
    obs["vdj_clone"] = obs["vdj_clone"].astype(pd.StringDtype())
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((4, 1), dtype=np.float32)),
        obs=obs.copy(),
        var=pd.DataFrame(index=pd.Index(["G1"])),
    )
    ld = LongData({"gene": gene_ad})
    for col in obs.columns:
        ld.obs[col] = obs[col]

    # CL1 spans IgG (p_known: 5 secreted) and IgA (p_rescue: 6 secreted) -> intra-clonal class switching!
    # b_ambient & t_ambient carry 4 ambient CL1 molecules, but rescue_groups=["Plasma cell"] blocks rescuing them!
    cc = pd.DataFrame(
        {
            "cell": ["p_known", "p_rescue", "b_ambient", "t_ambient"],
            "isotype": ["IGHG1", "IGHA1", "IGHG1", "IGHG1"],
            "ig_class": ["IgG", "IgA", "IgG", "IgG"],
            "form": ["secreted", "secreted", "secreted", "secreted"],
            "matched_clone": ["CL1", "CL1", "CL1", "CL1"],
            "n_molecules": np.array([5, 6, 4, 4], dtype=np.int32),
            "n_cdr3_scored": np.array([5, 6, 4, 4], dtype=np.int32),
            "mean_match_score": np.array([96.0, 94.0, 95.0, 95.0], dtype=np.float32),
        }
    )
    tables = {"cell_counts": cc, "cells": pd.DataFrame(), "models": pd.DataFrame()}
    if with_molecules:
        # 5 molecules on p_known with score=96, 6 on p_rescue with score=88 (tests min_match_score override!)
        rows = [
            ("p_known", f"U{i}", "IGHG1", "IgG", "secreted", 800, True, "CL1", 96.0, np.nan, "CL1")
            for i in range(5)
        ] + [
            ("p_rescue", f"U{i}", "IGHA1", "IgA", "secreted", 800, True, "CL1", 88.0, np.nan, "CL1")
            for i in range(6)
        ]
        tables["molecules"] = pd.DataFrame(
            rows,
            columns=[
                "cell", "umi", "isotype", "ig_class", "form", "alen",
                "cdr3_scored", "best_clone", "best_score", "second_best_score", "matched_clone",
            ],
        )
    ld.uns["igh"] = {"params": {}, "tables": tables, "summary": {}}
    return ld


def test_call_igh_clones_gated_rescue_switching_and_io(tmp_path):
    ld = _make_igh_ldata()
    sclr.tl.call_igh_clones(
        ld,
        clone_col="vdj_clone",
        groupby="cell_type",
        rescue_groups=["Plasma cell"],
        min_molecules=3,
        min_dominant_frac=0.6,
    )
    payload = ld.uns["igh_clones"]
    calls = payload["tables"]["cell_calls"].set_index("cell")
    sw = payload["tables"]["class_switching"]

    # p_known concordant with 10x VDJ, not rescued
    assert bool(calls.at["p_known", "concordant"]) is True
    assert bool(calls.at["p_known", "rescued"]) is False
    assert calls.at["p_known", "final_clone"] == "CL1"
    # p_rescue rescued (in rescue_groups=["Plasma cell"])
    assert bool(calls.at["p_rescue", "rescued"]) is True
    assert calls.at["p_rescue", "final_clone"] == "CL1"
    # b_ambient & t_ambient strictly gated out of rescue!
    assert bool(calls.at["b_ambient", "rescued"]) is False
    assert pd.isna(calls.at["b_ambient", "final_clone"])
    assert bool(calls.at["t_ambient", "rescued"]) is False
    assert pd.isna(calls.at["t_ambient", "final_clone"])

    # Intra-clonal class switching detects CL1 carrying both IgG and IgA
    assert len(sw) == 1
    assert sw.iloc[0]["clone_id"] == "CL1"
    assert set(sw.iloc[0]["classes"].split(";")) == {"IgG", "IgA"}
    assert payload["summary"]["vdj_concordance"] == pytest.approx(1.0)

    # Round-trip h5lr + zarr
    h5 = tmp_path / "igh_cl.h5lr"
    zr = tmp_path / "igh_cl.zarr"
    write_h5lr(h5, ld)
    write_zarr(zr, ld)
    for loaded in (read_h5lr(h5), read_zarr(zr)):
        assert len(loaded.uns["igh_clones"]["tables"]["class_switching"]) == 1


def test_call_igh_clones_fail_fast_and_molecule_rethreshold():
    ld_empty = LongData({"gene": AnnData(X=sp.csr_matrix((2, 1), dtype=np.float32))})
    with pytest.raises(ValueError, match=r"sclr\.bam\.profile_igh_from_bam"):
        sclr.tl.call_igh_clones(ld_empty)

    # Aggregated-only uns["igh"] must fail fast if min_match_score override is requested
    ld_agg = _make_igh_ldata(with_molecules=False)
    with pytest.raises(ValueError, match="store_molecules=True"):
        sclr.tl.call_igh_clones(ld_agg, min_match_score=92.0)

    # With molecules stored, raising min_match_score to 92.0 drops p_rescue (score=88) while keeping p_known (score=96)
    ld_mol = _make_igh_ldata(with_molecules=True)
    sclr.tl.call_igh_clones(ld_mol, min_match_score=92.0, min_molecules=3)
    calls = ld_mol.uns["igh_clones"]["tables"]["cell_calls"].set_index("cell")
    assert calls.at["p_known", "lr_clone"] == "CL1"
    assert pd.isna(calls.at["p_rescue", "lr_clone"])


def test_call_igh_clones_aliases_and_chimera_resistance():
    """Heavy-chain aliases preserve VDJ concordance & major ID; trace chimeric reads do not trigger switching."""
    obs = pd.DataFrame(
        {
            "cell_type": ["Plasma cell"] * 6,
            "vdj_clone": ["CL_7", "CL_7", "CL_7", "CL_1001", pd.NA, "CL_LIGHT_ONLY"],
        },
        index=pd.Index([f"c{i}" for i in range(6)]),
    )
    obs["vdj_clone"] = obs["vdj_clone"].astype(pd.StringDtype())
    ld = LongData({"gene": AnnData(X=sp.csr_matrix(np.ones((6, 1), dtype=np.float32)), obs=obs.copy(), var=pd.DataFrame(index=["G1"]))})
    for col in obs.columns:
        ld.obs[col] = obs[col]

    # Canonical ID in uns["igh"] is CL_1001, aliased with major clone CL_7 (3 cells in obs vs 1).
    # Each of the 5 cells has 50 IgG + 1 chimeric IgA (= 5 pooled IgA >= min_molecules=3) -> NOT switched!
    rows = []
    for i in range(6):
        rows.append((f"c{i}", "IGHG1", "IgG", "secreted", "CL_1001", 50, 50, 96.0))
        rows.append((f"c{i}", "IGHA1", "IgA", "secreted", "CL_1001", 1, 1, 95.0))
    cc = pd.DataFrame(
        rows,
        columns=["cell", "isotype", "ig_class", "form", "matched_clone", "n_molecules", "n_cdr3_scored", "mean_match_score"],
    )
    aliases = pd.DataFrame(
        [("CL_7", "CL_1001", "D1"), ("CL_1001", "CL_1001", "D1")],
        columns=["clone_id", "canonical_clone", "donor"],
    )
    ld.uns["igh"] = {"params": {}, "tables": {"cell_counts": cc, "cells": pd.DataFrame(), "models": pd.DataFrame(), "clone_aliases": aliases}, "summary": {}}

    sclr.tl.call_igh_clones(ld, clone_col="vdj_clone", groupby="cell_type", rescue_groups=["Plasma cell"], min_molecules=3)
    calls = ld.uns["igh_clones"]["tables"]["cell_calls"].set_index("cell")
    sw = ld.uns["igh_clones"]["tables"]["class_switching"]

    # Display ID promoted to abundant obs clone CL_7; all 4 heavy-chain VDJ cells concordant; light-only is NA
    assert calls.at["c4", "final_clone"] == "CL_7"
    assert bool(calls.at["c4", "rescued"]) is True
    assert all(bool(calls.at[f"c{i}", "concordant"]) is True for i in range(4))
    assert pd.isna(calls.at["c5", "concordant"])
    assert ld.uns["igh_clones"]["summary"]["vdj_concordance"] == pytest.approx(1.0)
    # 6 pooled chimeric IgA reads across 6 >98%-IgG cells must NOT call intra-clonal class switching
    assert len(sw) == 0
