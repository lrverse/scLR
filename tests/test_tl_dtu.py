"""Tests for ``sclr.tl.dtu``."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, tl


@pytest.fixture
def ldata_dtu():
    """50 cells in 2 groups, 3 genes × 3 transcripts; G0 has DTU, G1/G2 are flat."""
    rng = np.random.default_rng(42)
    n_cells = 50
    cells = [f"c_{i}" for i in range(n_cells)]
    group = ["A"] * 25 + ["B"] * 25
    sample = [f"s{i//5}" for i in range(50)]

    tx_ids = [f"T{g}_{j}" for g in range(3) for j in range(3)]
    gene_ids = [f"G{g}" for g in range(3) for _ in range(3)]

    X = np.zeros((n_cells, 9), dtype=np.float32)
    for i in range(25):
        X[i, 0] = rng.poisson(20)
        X[i, 1] = rng.poisson(2)
        X[i, 2] = rng.poisson(2)
    for i in range(25, 50):
        X[i, 0] = rng.poisson(2)
        X[i, 1] = rng.poisson(2)
        X[i, 2] = rng.poisson(20)
    for i in range(n_cells):
        for j in (3, 4, 5, 6, 7, 8):
            X[i, j] = rng.poisson(5)

    obs = pd.DataFrame({"cluster": group, "sample": sample}, index=cells)
    tx_ad = AnnData(
        X=sp.csr_matrix(X), obs=obs.copy(),
        var=pd.DataFrame({"gene_id": gene_ids}, index=tx_ids),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, 3), dtype=np.float32)),
        obs=obs.copy(), var=pd.DataFrame(index=[f"G{g}" for g in range(3)]),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad})


class TestDTUChi2:
    def test_recovers_dtu_gene(self, ldata_dtu):
        tl.dtu(ldata_dtu, groupby="cluster", method="chi2")
        results = ldata_dtu.mod["gene"].uns["dtu"]["tables"]["results"]
        g0 = results.xs(("G0", "A", "B"))
        assert g0["p_adj"] < 0.01
        assert abs(g0["effect_size"]) > 0.5
        assert results.xs(("G1", "A", "B"))["p_adj"] > 0.05

    def test_writes_uns(self, ldata_dtu):
        tl.dtu(ldata_dtu, groupby="cluster", method="chi2", key_added="my_dtu")
        payload = ldata_dtu.mod["gene"].uns["my_dtu"]
        assert "params" in payload
        assert "results" in payload["tables"]

    def test_unknown_method_raises(self, ldata_dtu):
        with pytest.raises(ValueError, match="method"):
            tl.dtu(ldata_dtu, groupby="cluster", method="bogus")

    def test_missing_groupby_raises(self, ldata_dtu):
        with pytest.raises(ValueError, match="groupby"):
            tl.dtu(ldata_dtu, groupby="not_a_col", method="chi2")


class TestDTUDirichletMultinomial:
    def test_recovers_dtu_gene(self, ldata_dtu):
        tl.dtu(ldata_dtu, groupby="cluster", method="dirichlet_multinomial")
        results = ldata_dtu.mod["gene"].uns["dtu"]["tables"]["results"]
        assert results.xs(("G0", "A", "B"))["p_value"] < 0.05

    def test_n_jobs_matches_serial(self, ldata_dtu):
        tl.dtu(ldata_dtu, groupby="cluster", method="dirichlet_multinomial",
               key_added="serial")
        tl.dtu(ldata_dtu, groupby="cluster", method="dirichlet_multinomial",
               n_jobs=2, key_added="parallel")
        a = ldata_dtu.mod["gene"].uns["serial"]["tables"]["results"]
        b = ldata_dtu.mod["gene"].uns["parallel"]["tables"]["results"]
        pd.testing.assert_frame_equal(a, b)


class TestDTUBetaBinomial:
    def test_recovers_dtu_gene(self, ldata_dtu):
        tl.dtu(ldata_dtu, groupby="cluster", method="beta_binomial")
        results = ldata_dtu.mod["gene"].uns["dtu"]["tables"]["results"]
        assert results.xs(("G0", "A", "B"))["p_value"] < 0.05


class TestDTUPseudobulkGLM:
    def test_runs_and_writes_results(self, ldata_dtu):
        tl.dtu(ldata_dtu, groupby="cluster", method="pseudobulk_glm",
               sample="sample")
        results = ldata_dtu.mod["gene"].uns["dtu"]["tables"]["results"]
        assert results.xs(("G0", "A", "B"))["p_value"] < 0.05
        assert results.xs(("G1", "A", "B"))["p_value"] > 0.05

    def test_requires_sample(self, ldata_dtu):
        with pytest.raises(ValueError, match="sample"):
            tl.dtu(ldata_dtu, groupby="cluster", method="pseudobulk_glm")


class TestDTUReference:
    def test_reference_creates_one_vs_rest(self, ldata_dtu):
        for mod in ("gene", "transcript"):
            obs = ldata_dtu.mod[mod].obs
            obs.loc[obs.index[:10], "cluster"] = "C"
        tl.dtu(ldata_dtu, groupby="cluster", method="chi2", reference="A")
        results = ldata_dtu.mod["gene"].uns["dtu"]["tables"]["results"]
        assert set(results.index.get_level_values("group_a")) == {"A"}


class TestMostShiftedTranscript:
    """Two isoforms shift by exactly opposite amounts; the effect is reported for the first."""

    @staticmethod
    def _effects(first, second):
        from sclr.tl.dtu import _chi2_from_totals, _dtu_dirichlet_multinomial

        rng = np.random.default_rng(0)
        # Mild DM overdispersion (rho=0.05) avoids rho=0 boundary stalling.
        a = np.array([rng.multinomial(20, p) for p in rng.dirichlet(np.array([first, second]) * 19.0, size=60)])
        b = np.array([rng.multinomial(20, p) for p in rng.dirichlet(np.array([second, first]) * 19.0, size=60)])
        counts = np.vstack([a, b]).astype(float)
        in_a = np.r_[np.ones(60, dtype=bool), np.zeros(60, dtype=bool)]
        return (_dtu_dirichlet_multinomial(counts, in_a, ~in_a)["effect_size"],
                _chi2_from_totals(a.sum(axis=0), b.sum(axis=0))["effect_size"])

    def test_sign_follows_the_first_transcript(self):
        dm, chi = self._effects(0.8, 0.2)
        assert dm < 0
        assert chi < 0
        dm_swapped, chi_swapped = self._effects(0.2, 0.8)
        assert dm_swapped > 0
        assert chi_swapped > 0


def _ldata_from_counts(counts: np.ndarray, n_tx: int | list[int], **obs_cols) -> LongData:
    """LongData whose transcript matrix is ``counts``, gene by gene with ``n_tx`` transcripts each (or per gene).

    ``obs_cols`` go on both modalities.
    """
    sizes = [n_tx] * (counts.shape[1] // n_tx) if isinstance(n_tx, int) else n_tx
    n_cells, genes = counts.shape[0], [f"G{g}" for g in range(len(sizes))]
    obs = pd.DataFrame(obs_cols, index=[f"c{i}" for i in range(n_cells)])
    tx = AnnData(
        X=sp.csr_matrix(counts.astype(np.float32)), obs=obs.copy(),
        var=pd.DataFrame(
            {"gene_id": np.repeat(genes, sizes)}, index=[f"{g}_{k}" for g, size in zip(genes, sizes, strict=True) for k in range(size)],
        ),
    )
    gene = AnnData(X=sp.csr_matrix((n_cells, len(genes)), dtype=np.float32), obs=obs.copy(), var=pd.DataFrame(index=genes))
    return LongData({"gene": gene, "transcript": tx})


def _clone_design(n_clones: int = 20, cells: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """``(clone, site)`` per cell: site A holds 8 of 10 cells in the first half of the clones, site B in the second."""
    clone = np.repeat(np.arange(n_clones), cells)
    site = np.where((np.tile(np.arange(cells), n_clones) < 8) == (clone < n_clones // 2), "A", "B")
    return clone, site


def _clone_counts(clone, site, shift, *, n_genes, depth=15.0, alpha=None, seed=0) -> np.ndarray:
    """Two-transcript genes whose composition follows the clone, not the site.

    π of transcript 0 is 0.65 in the first half of the clones and 0.2 in the
    second, so the pooled sites differ by clone composition alone; within a
    clone, site B raises it by ``shift``. ``alpha`` draws each cell's π from
    Beta(απ, α(1 − π)): cell-to-cell over-dispersion.
    """
    rng = np.random.default_rng(seed)
    pi = np.where(clone < (clone.max() + 1) // 2, 0.65, 0.2) + shift * (site == "B")
    pi = np.repeat(pi[:, None], n_genes, axis=1)
    if alpha is not None:
        pi = rng.beta(alpha * pi, alpha * (1 - pi))
    total = rng.poisson(depth, pi.shape)
    first = rng.binomial(total, pi)
    return np.stack([first, total - first], axis=2).reshape(len(clone), -1)


def _by_definition(x: np.ndarray, is_b: np.ndarray, strata: np.ndarray) -> tuple[float, np.ndarray, int, int]:
    """One gene's stratified χ², Δπ per transcript, strata holding both groups and their cells, by plain loops."""
    dev, var, weight, n_strata, n_cells = np.zeros(x.shape[1]), np.zeros(x.shape[1]), 0.0, 0, 0
    for s in np.unique(strata):
        x_a, x_b = x[(strata == s) & ~is_b], x[(strata == s) & is_b]
        n_a, n_b = x_a.sum(), x_b.sum()
        if n_a + n_b == 0:
            continue
        pooled = (x_a.sum(axis=0) + x_b.sum(axis=0)) / (n_a + n_b)
        dev += x_b.sum(axis=0) - n_b * pooled
        var += pooled * n_a * n_b / (n_a + n_b)
        weight += n_a * n_b / (n_a + n_b)
        if n_a and n_b:
            n_strata += 1
            n_cells += int((x[strata == s].sum(axis=1) > 0).sum())
    return float((dev[var > 0] ** 2 / var[var > 0]).sum()), dev / weight, n_strata, n_cells


class TestDTUStrata:
    @staticmethod
    def _run(ld, **kw):
        tl.dtu(ld, groupby="site", method="chi2", **{"n_permutations": 999, **kw})
        return ld.mod["gene"].uns["dtu"]["tables"]["results"]

    def test_statistic_and_effect_follow_the_definition(self):
        clone, site = _clone_design()
        counts = _clone_counts(clone, site, 0.15, n_genes=6, depth=1.5)
        res = self._run(_ldata_from_counts(counts, 2, site=site, clone=clone), strata="clone", n_permutations=9)
        for g in range(6):
            stat, delta, n_strata, n_cells = _by_definition(counts[:, 2 * g:2 * g + 2].astype(float), site == "B", clone)
            row = res.loc[(f"G{g}", "A", "B")]
            assert row["statistic"] == pytest.approx(stat)
            assert row["effect_size"] == pytest.approx(delta[0])
            assert (row["n_strata"], row["n_cells"]) == (n_strata, n_cells)
        assert (res["n_strata"] < 20).any()

    def test_genes_of_any_size_in_any_column_order(self):
        clone, site = _clone_design()
        rng = np.random.default_rng(3)
        sizes = [3, 2, 4]
        blocks = [rng.multinomial(12, rng.dirichlet(np.ones(size)), size=len(clone)) for size in sizes]
        blocks[1][:, 1] = 0                     # G1 is expressed through one transcript: not tested
        ld = _ldata_from_counts(np.hstack(blocks), sizes, site=site, clone=clone)
        ld.mod["transcript"] = ld.mod["transcript"][:, rng.permutation(sum(sizes))].copy()
        ld.update()
        res = self._run(ld, strata="clone", n_permutations=9).droplevel(["group_a", "group_b"])
        assert sorted(res.index) == ["G0", "G2"]
        assert res.loc[["G0", "G2"], "n_transcripts"].tolist() == [3, 4]
        for gene, block in (("G0", blocks[0]), ("G2", blocks[2])):
            stat, delta, n_strata, n_cells = _by_definition(block.astype(float), site == "B", clone)
            assert res.loc[gene, "statistic"] == pytest.approx(stat)
            assert abs(res.loc[gene, "effect_size"]) == pytest.approx(np.abs(delta).max())
            assert (res.loc[gene, "n_strata"], res.loc[gene, "n_cells"]) == (n_strata, n_cells)

    def test_p_is_the_share_of_all_labellings(self):
        # Two clones of four cells with 2 and 1 of them in site B: all 6 × 4 labellings, enumerated.
        counts = np.array([[9, 1], [6, 4], [2, 8], [5, 5], [7, 3], [1, 9], [4, 6], [8, 2]])
        clone = np.repeat(["k0", "k1"], 4)
        site = np.array(["B", "B", "A", "A", "B", "A", "A", "A"])
        res = self._run(_ldata_from_counts(counts, 2, site=site, clone=clone), strata="clone", n_permutations=20_000)
        statistics = np.array([
            _by_definition(counts.astype(float), np.isin(np.arange(8), [*in_k0, in_k1]), clone)[0]
            for in_k0 in itertools.combinations(range(4), 2) for in_k1 in range(4, 8)
        ])
        observed = _by_definition(counts.astype(float), site == "B", clone)[0]
        assert res["statistic"].item() == pytest.approx(observed)
        assert res["p_value"].item() == pytest.approx(np.mean(statistics >= observed - 1e-9), abs=0.015)

    def test_one_stratum_is_the_uncorrected_pearson_chi2(self):
        from scipy.stats import chi2_contingency

        clone, site = _clone_design()
        counts = _clone_counts(clone, site, 0.1, n_genes=5)
        ld = _ldata_from_counts(counts, 2, site=site, one=np.zeros(len(site), dtype=int))
        res = self._run(ld, strata="one", n_permutations=9)
        for g in range(5):
            x = counts[:, 2 * g:2 * g + 2]
            table = np.vstack([x[site == "A"].sum(axis=0), x[site == "B"].sum(axis=0)])
            expected = chi2_contingency(table, correction=False)[0]
            assert res.loc[(f"G{g}", "A", "B"), "statistic"] == pytest.approx(expected)

    def test_composition_alone_is_not_called(self):
        clone, site = _clone_design()
        ld = _ldata_from_counts(_clone_counts(clone, site, 0.0, n_genes=100), 2, site=site, clone=clone)
        pooled = self._run(ld)
        within = self._run(ld, strata="clone", n_permutations=199)
        assert (pooled["p_value"] < 1e-6).all()
        assert (within["p_value"] < 0.05).mean() < 0.12

    def test_within_stratum_shift_is_called(self):
        clone, site = _clone_design()
        ld = _ldata_from_counts(_clone_counts(clone, site, 0.3, n_genes=10), 2, site=site, clone=clone)
        within = self._run(ld, strata="clone")
        assert (within["p_value"] == 1 / 1000).all()
        assert within["effect_size"].between(0.2, 0.4).all()
        assert (within["n_strata"] == 20).all()
        assert (within["n_cells"] == 200).all()

    def test_permutation_absorbs_overdispersion(self):
        from scipy.special import chdtrc

        clone, site = _clone_design()
        counts = _clone_counts(clone, site, 0.0, n_genes=200, alpha=2.0)
        within = self._run(_ldata_from_counts(counts, 2, site=site, clone=clone), strata="clone", n_permutations=199)
        assert (chdtrc(1, within["statistic"]) < 0.05).mean() > 0.3
        assert (within["p_value"] < 0.05).mean() < 0.1

    def test_cells_outside_mixed_strata_do_not_enter(self):
        clone, site = _clone_design()
        counts = _clone_counts(clone, site, 0.1, n_genes=5)
        core = _ldata_from_counts(counts, 2, site=site, clone=clone.astype(str))
        # A clone of site A only, one of site B only, and cells without a clone.
        more_site = np.repeat(["A", "B", "A"], 10)
        more_clone = np.array(["only_a"] * 10 + ["only_b"] * 10 + [np.nan] * 10, dtype=object)
        more = _clone_counts(np.zeros(30, dtype=int), more_site, 0.0, n_genes=5, seed=1)
        full = _ldata_from_counts(
            np.vstack([counts, more]), 2,
            site=np.r_[site, more_site], clone=np.r_[clone.astype(str).astype(object), more_clone],
        )
        pd.testing.assert_frame_equal(
            self._run(full, strata="clone", n_permutations=99), self._run(core, strata="clone", n_permutations=99),
        )

    def test_tested_genes_do_not_depend_on_the_labels(self):
        # G0 lives in two cells of one clone; G1 everywhere.
        counts = np.array([[10, 0, 5, 5], [0, 10, 5, 5], [0, 0, 5, 5], [0, 0, 5, 5]])
        clone = ["k"] * 4
        apart = self._run(_ldata_from_counts(counts, 2, site=["A", "B", "A", "B"], clone=clone), strata="clone")
        together = self._run(_ldata_from_counts(counts, 2, site=["A", "A", "B", "B"], clone=clone), strata="clone")
        assert list(apart.index) == list(together.index) == [("G0", "A", "B"), ("G1", "A", "B")]
        g0 = apart.loc[("G0", "A", "B")]
        assert (g0["statistic"], g0["effect_size"], g0["n_strata"], g0["n_cells"]) == (pytest.approx(20), -1.0, 1, 2)
        assert g0["p_value"] == pytest.approx(4 / 6, abs=0.06)
        g0 = together.loc[("G0", "A", "B")]
        assert (g0["statistic"], g0["p_value"], g0["n_strata"], g0["n_cells"]) == (0.0, 1.0, 0, 0)
        assert np.isnan(g0["effect_size"])

    def test_gene_gates_count_the_cells_that_enter(self):
        clone, site = _clone_design()
        counts = _clone_counts(clone, site, 0.0, n_genes=3)
        counts[:, 0:2] = 0
        counts[:5, 0:2] = 1                     # G0: 10 molecules in the clones
        counts[:, 3] = 0                        # G1: one transcript in the clones
        outside = np.tile([15, 15, 5, 5, 5, 5], (20, 1))
        ld = _ldata_from_counts(
            np.vstack([counts, outside]), 2,
            site=np.r_[site, np.repeat(["A", "B"], 10)],
            clone=np.r_[clone.astype(str).astype(object), np.full(20, np.nan, dtype=object)],
        )
        assert set(self._run(ld).index.get_level_values("gene_id")) == {"G0", "G1", "G2"}
        assert list(self._run(ld, strata="clone").index.get_level_values("gene_id")) == ["G2"]

    def test_each_pair_uses_its_own_strata(self):
        clone, site = _clone_design()
        site = np.where((clone % 2 == 1) & (site == "B"), "C", site)    # odd clones span A and C, even ones A and B
        counts = _clone_counts(clone, site, 0.1, n_genes=5)
        full = self._run(_ldata_from_counts(counts, 2, site=site, clone=clone), strata="clone", reference="A")
        keep = site != "B"
        a_c = self._run(_ldata_from_counts(counts[keep], 2, site=site[keep], clone=clone[keep]), strata="clone")
        cols = ["statistic", "effect_size", "n_strata", "n_cells"]
        assert set(full.index.get_level_values("group_b")) == {"B", "C"}
        pd.testing.assert_frame_equal(full.xs("C", level="group_b")[cols], a_c.xs("C", level="group_b")[cols])
        assert (a_c["n_strata"] == 10).all()

    def test_strata_that_never_mix_give_an_empty_table(self):
        clone, site = _clone_design()
        ld = _ldata_from_counts(_clone_counts(clone, site, 0.0, n_genes=3), 2, site=site, clone=site)
        res = self._run(ld, strata="clone")
        assert res.empty
        assert list(res.columns) == [
            "statistic", "p_value", "p_adj", "effect_size", "n_transcripts", "n_strata", "n_cells",
        ]
        ld.mod["gene"].obs["one"] = "s"
        assert self._run(ld, strata="one", min_gene_total=10**9).empty

    def test_stored_zeros_are_not_molecules(self):
        clone, site = _clone_design()
        counts = _clone_counts(clone, site, 0.1, n_genes=4, depth=1.5)
        compact = _ldata_from_counts(counts, 2, site=site, clone=clone)
        padded = _ldata_from_counts(counts, 2, site=site, clone=clone)
        rows, cols = np.indices(counts.shape)
        padded.mod["transcript"].X = sp.csr_matrix((counts.ravel().astype(np.float32), (rows.ravel(), cols.ravel())))
        assert padded.mod["transcript"].X.nnz == counts.size
        pd.testing.assert_frame_equal(
            self._run(padded, strata="clone", n_permutations=99), self._run(compact, strata="clone", n_permutations=99),
        )

    def test_values_are_non_negative_and_may_be_fractional(self):
        clone, site = _clone_design()
        ld = _ldata_from_counts(_clone_counts(clone, site, 0.1, n_genes=4), 2, site=site, clone=clone)
        tx = ld.mod["transcript"]
        tx.layers["half"] = tx.X * 0.5
        tx.layers["centred"] = tx.X.toarray() - 1.0
        whole = self._run(ld, strata="clone", n_permutations=99)
        half = self._run(ld, strata="clone", n_permutations=99, layer="half")
        np.testing.assert_allclose(half["statistic"], 0.5 * whole["statistic"])
        pd.testing.assert_series_equal(half["p_value"], whole["p_value"])
        with pytest.raises(ValueError, match="non-negative"):
            self._run(ld, strata="clone", layer="centred")

    def test_n_jobs_matches_serial(self):
        clone, site = _clone_design()
        counts = _clone_counts(clone, site, 0.1, n_genes=5)
        serial = self._run(_ldata_from_counts(counts, 2, site=site, clone=clone), strata="clone")
        parallel = self._run(_ldata_from_counts(counts, 2, site=site, clone=clone), strata="clone", n_jobs=2)
        pd.testing.assert_frame_equal(serial, parallel)

    def test_needs_chi2(self, ldata_dtu):
        ldata_dtu.mod["gene"].obs["one"] = "s"
        with pytest.raises(ValueError, match="strata= needs method='chi2'"):
            tl.dtu(ldata_dtu, groupby="cluster", method="dirichlet_multinomial", strata="one")


class TestMarkers:
    def test_transcript_markers(self, ldata_dtu):
        tl.markers(ldata_dtu, groupby="cluster", modality="transcript")
        payload = ldata_dtu.mod["transcript"].uns["markers"]
        assert "names" in payload
        assert "T0_0" in set(payload["names"]["A"][:3])
        assert "T0_2" in set(payload["names"]["B"][:3])

    def test_missing_groupby_raises(self, ldata_dtu):
        with pytest.raises(KeyError, match="not_a_col"):
            tl.markers(ldata_dtu, groupby="not_a_col", modality="transcript")
