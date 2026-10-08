"""Tests for ``sclr.pl.ir_kinetics`` / ``ir_paired`` / ``ir_distribution``."""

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


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def ldata_with_ri():
    """Build 6 RI events × 60 cells × 2 groups.

    Two events shift between groups, one has too little coverage to pass
    ``min_coverage``.
    """
    rng = np.random.default_rng(11)
    n = 30
    cluster = ["A"] * n + ["B"] * n
    cells = [f"c_{i}" for i in range(2 * n)]
    specs = [("e_cotx", 0.05, 0.05, 20.0), ("e_post", 0.85, 0.85, 20.0),
             ("e_mid", 0.50, 0.50, 20.0), ("e_diffhi", 0.80, 0.20, 22.0),
             ("e_difflo", 0.20, 0.65, 22.0), ("e_lowcov", 0.50, 0.50, 1.0)]
    prob = np.array([[pa] * n + [pb] * n for _, pa, pb, _ in specs]).T
    total = np.maximum(1, rng.poisson([mt for *_, mt in specs], (2 * n, len(specs))))
    incl = rng.binomial(total, prob)
    excl = total - incl
    psi = (incl / total).astype(np.float32)
    event_ids = [s[0] for s in specs]
    obs = pd.DataFrame({"cluster": cluster}, index=cells)
    event_ad = AnnData(
        X=psi, obs=obs,
        var=pd.DataFrame({"event_type": ["RI"] * 6, "gene_id": ["G1"] * 6, "psi_incomputable": False},
                         index=event_ids),
        layers={"inclusion": sp.csr_matrix(incl), "exclusion": sp.csr_matrix(excl)},
    )
    gene_ad = AnnData(X=sp.csr_matrix(np.zeros((2 * n, 1), dtype=np.float32)), obs=obs,
                      var=pd.DataFrame(index=["G1"]))
    ld = LongData({"gene": gene_ad, "event": event_ad})
    tl.dsplice(ld, groupby="cluster", method="t_test", min_coverage=3,
               min_cells_per_group=3, event_types=["RI"])
    return ld


class TestSmoke:
    def test_kinetics(self, ldata_with_ri, tmp_path):
        out = tmp_path / "k.png"
        ax = pl.ir_kinetics(ldata_with_ri, label_top=0, effect_thresh=0.2, show=False, save=out)
        assert isinstance(ax, matplotlib.axes.Axes)
        assert out.stat().st_size > 0
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert any(("up (n=" in lab or "down (n=" in lab) and "n=0" not in lab for lab in labels)
        assert not ax.texts

    def test_paired(self, ldata_with_ri):
        _, ax = plt.subplots()
        out = pl.ir_paired(ldata_with_ri, groupby="cluster", ax=ax, show=False, marker="s")
        assert out is ax
        assert ax.lines  # the y = x reference and regime guides

    def test_distribution(self, ldata_with_ri):
        ax = pl.ir_distribution(ldata_with_ri, groupby="cluster", show=False)
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["A", "B"]
        assert len(ax.lines) == 2

    def test_custom_key(self, ldata_with_ri):
        tl.dsplice(ldata_with_ri, groupby="cluster", min_coverage=3,
                   min_cells_per_group=3, event_types=["RI"], key_added="ri")
        assert pl.ir_kinetics(ldata_with_ri, key="ri", show=False) is not None


class TestValidation:
    def test_threshold_order_raises(self, ldata_with_ri):
        with pytest.raises(ValueError, match="thresholds"):
            pl.ir_kinetics(ldata_with_ri, co_threshold=0.8, post_threshold=0.3, show=False)

    def test_missing_key_raises(self, ldata_with_ri):
        with pytest.raises(ValueError, match="not found"):
            pl.ir_kinetics(ldata_with_ri, key="not_a_key", show=False)

    @pytest.mark.parametrize("fn", [pl.ir_paired, pl.ir_distribution])
    def test_groupby_required(self, ldata_with_ri, fn):
        with pytest.raises(TypeError, match="groupby"):
            fn(ldata_with_ri, show=False)

    def test_min_coverage_too_high_raises(self, ldata_with_ri):
        with pytest.raises(ValueError, match="min_coverage"):
            pl.ir_kinetics(ldata_with_ri, min_coverage=10_000_000, show=False)
