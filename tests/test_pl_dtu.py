"""Tests for ``sclr.pl.dtu_volcano``."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, pl, tl
from tests.conftest import replace_results


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def ldata_with_dtu_results():
    """60 cells, 3 groups (A/B/C), 6 genes × 3 transcripts; G0/G1 switch A→B."""
    rng = np.random.default_rng(7)
    n = 20
    cells = [f"c_{i}" for i in range(3 * n)]
    group = ["A"] * n + ["B"] * n + ["C"] * n
    tx_ids = [f"T{g}_{j}" for g in range(6) for j in range(3)]
    gene_of_tx = [f"G{g}" for g in range(6) for _ in range(3)]
    gene_ids = [f"G{g}" for g in range(6)]

    rate = np.full((3 * n, 18), 5.0)
    for g in (0, 1):
        rate[:n, 3 * g:3 * g + 3] = (20, 2, 2)
        rate[n:2 * n, 3 * g:3 * g + 3] = (2, 2, 20)
        rate[2 * n:, 3 * g:3 * g + 3] = (10, 10, 10)
    X = rng.poisson(rate).astype(np.float32)

    obs = pd.DataFrame({"cluster": group}, index=cells)
    tx_ad = AnnData(X=sp.csr_matrix(X), obs=obs,
                    var=pd.DataFrame({"gene_id": gene_of_tx}, index=tx_ids))
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((3 * n, 6), dtype=np.float32)), obs=obs,
        var=pd.DataFrame({"gene_name": [f"sym_{g}" for g in gene_ids]}, index=gene_ids),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad})
    tl.dtu(ld, groupby="cluster", method="chi2")
    return ld


@pytest.fixture
def ldata_single_pair(ldata_with_dtu_results):
    payload = ldata_with_dtu_results.mod["gene"].uns["dtu"]
    one_pair = payload["tables"]["results"].xs(
        ("A", "B"), level=("group_a", "group_b"), drop_level=False,
    )
    replace_results(payload, one_pair)
    return ldata_with_dtu_results


class TestSmoke:
    def test_returns_axes_and_saves(self, ldata_with_dtu_results, tmp_path):
        out = tmp_path / "v.png"
        ax = pl.dtu_volcano(ldata_with_dtu_results, group_a="A", group_b="B",
                            show=False, save=out)
        assert isinstance(ax, matplotlib.axes.Axes)
        assert out.stat().st_size > 0

    def test_auto_detect_single_pair(self, ldata_single_pair):
        assert pl.dtu_volcano(ldata_single_pair, show=False) is not None

    def test_passes_ax_and_scatter_kwargs(self, ldata_with_dtu_results):
        _, ax = plt.subplots()
        out = pl.dtu_volcano(ldata_with_dtu_results, group_a="A", group_b="B",
                             ax=ax, show=False, s=30)
        assert out is ax
        assert ax.collections[0].get_sizes()[0] == 30


class TestPairSelection:
    @pytest.mark.parametrize(("kwargs", "match"), [
        ({}, "multiple group pairs"),
        ({"group_a": "A"}, "BOTH"),
        ({"group_a": "X", "group_b": "Y"}, "not in results"),
    ])
    def test_bad_pair_raises(self, ldata_with_dtu_results, kwargs, match):
        with pytest.raises(ValueError, match=match):
            pl.dtu_volcano(ldata_with_dtu_results, show=False, **kwargs)


class TestResultFetch:
    def test_missing_key_raises(self, ldata_with_dtu_results):
        with pytest.raises(ValueError, match="not found"):
            pl.dtu_volcano(ldata_with_dtu_results, key="not_a_key",
                           group_a="A", group_b="B", show=False)

    def test_empty_results_raises(self, ldata_with_dtu_results):
        payload = ldata_with_dtu_results.mod["gene"].uns["dtu"]
        replace_results(payload, payload["tables"]["results"].iloc[0:0])
        with pytest.raises(ValueError, match="empty"):
            pl.dtu_volcano(ldata_with_dtu_results, group_a="A", group_b="B", show=False)

    def test_missing_columns_raise(self, ldata_with_dtu_results):
        payload = ldata_with_dtu_results.mod["gene"].uns["dtu"]
        replace_results(payload, payload["tables"]["results"].drop(columns=["p_adj"]))
        with pytest.raises(ValueError, match="columns missing"):
            pl.dtu_volcano(ldata_with_dtu_results, group_a="A", group_b="B", show=False)


class TestDrawing:
    def test_strict_thresholds_empty_up_down(self, ldata_with_dtu_results):
        ax = pl.dtu_volcano(ldata_with_dtu_results, group_a="A", group_b="B",
                            effect_thresh=10.0, pvalue_thresh=1e-50,
                            label_top=0, show=False)
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert any("up (n=0)" in lab for lab in labels)
        assert any("down (n=0)" in lab for lab in labels)
        assert len(ax.lines) == 3  # ±effect_thresh and the p line

    def test_label_top_zero_draws_no_labels(self, ldata_with_dtu_results):
        ax = pl.dtu_volcano(ldata_with_dtu_results, group_a="A", group_b="B",
                            label_top=0, show=False)
        assert not ax.texts

    def test_label_col(self, ldata_with_dtu_results):
        ax = pl.dtu_volcano(ldata_with_dtu_results, group_a="A", group_b="B",
                            label_top=2, label_col="gene_name", show=False)
        texts = [t.get_text() for t in ax.texts]
        assert 0 < len(texts) <= 2
        assert all(t.startswith("sym_") for t in texts)

    def test_label_col_missing_raises(self, ldata_with_dtu_results):
        with pytest.raises(KeyError, match="does_not_exist"):
            pl.dtu_volcano(ldata_with_dtu_results, group_a="A", group_b="B",
                           label_top=2, label_col="does_not_exist", show=False)

    def test_legend_off(self, ldata_with_dtu_results):
        ax = pl.dtu_volcano(ldata_with_dtu_results, group_a="A", group_b="B",
                            legend=False, show=False)
        assert ax.get_legend() is None
