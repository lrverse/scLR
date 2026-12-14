"""Parity tests for ``sclr.tl.die`` against scisorseqr's ``IsoformTest.R``.

:class:`TestOracleAgreement` carries an independent Python translation of
the R ``deltaPI`` function (index-based contributor tracking) and checks
the segmented production kernel against it on random Δ vectors; the other
classes pin hand-computed end-to-end values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, tl
from sclr.tl.die import _dpi_top2_segments


def _dpi_one_gene(delta, labels):
    """Run the segmented kernel on a single gene and return labelled contributors."""
    delta = np.asarray(delta, dtype=np.float64)
    dpi, i1, i2 = _dpi_top2_segments(
        delta, np.zeros(1, dtype=np.intp), np.array([delta.size], dtype=np.intp),
    )
    return (
        float(dpi[0]),
        str(labels[i1[0]]) if i1[0] >= 0 else None,
        str(labels[i2[0]]) if i2[0] >= 0 else None,
    )


def _ldata(counts: np.ndarray, cluster: list[str], gene_ids: list[str], tx_ids: list[str]) -> LongData:
    cells = [f"c_{i}" for i in range(len(cluster))]
    obs = pd.DataFrame({"cluster": cluster}, index=cells)
    tx_ad = AnnData(
        X=sp.csr_matrix(counts.astype(np.float32)), obs=obs.copy(),
        var=pd.DataFrame({"gene_id": gene_ids}, index=tx_ids),
    )
    genes = list(dict.fromkeys(gene_ids))
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((len(cells), len(genes)), dtype=np.float32)),
        obs=obs.copy(), var=pd.DataFrame(index=genes),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad})


class TestDpiTop2WinningSumKernel:
    LABELS = ("iso0", "iso1", "iso2", "iso3", "iso4")

    @pytest.mark.parametrize(("delta", "dpi", "ids"), [
        # symmetric tie: pos_sum == neg_sum == 0.60 → positive branch
        ([-0.35, -0.25, 0.0, 0.25, 0.35], 0.60, ("iso3", "iso4")),
        ([0.4, 0.2, -0.2, -0.2, -0.2], 0.6, ("iso1", "iso0")),
        ([-0.4, -0.2, 0.2, 0.2, 0.2], -0.6, ("iso0", "iso1")),
        # one real contributor per side: no padded-zero ghost
        ([0.5, 0.0, 0.0, 0.0, -0.5], 0.5, ("iso0", None)),
        ([0.0] * 5, 0.0, (None, None)),
    ])
    def test_hand_values(self, delta, dpi, ids):
        got_dpi, id_1, id_2 = _dpi_one_gene(delta, self.LABELS)
        assert got_dpi == pytest.approx(dpi, abs=1e-9)
        assert (id_1, id_2) == ids

    def test_only_one_isoform_active(self):
        assert _dpi_one_gene([0.3], ["only"]) == (pytest.approx(0.3), "only", None)


def _build_hand_computed_fixture() -> LongData:
    """One gene, 5 isoforms; pooled π_a = [.40 .30 .20 .05 .05], π_b reversed.

    Δ = π_b − π_a = [-0.35, -0.25, 0, 0.25, 0.35] → dPI = +0.60 from iso3, iso4.
    """
    counts = np.zeros((100, 5), dtype=np.float32)
    counts[:50] = [8, 6, 4, 1, 1]
    counts[50:] = [1, 1, 4, 6, 8]
    return _ldata(counts, ["A"] * 50 + ["B"] * 50, ["G0"] * 5, [f"iso{i}" for i in range(5)])


class TestEndToEndCanonicalDpi:
    def test_matches_hand_value(self):
        ld = _build_hand_computed_fixture()
        tl.die(ld, "cluster", top_k_isoforms=10, min_reads=10)
        row = ld.mod["gene"].uns["die"]["tables"]["results"].loc[("G0", "A", "B")]
        assert row["delta_pi"] == pytest.approx(0.60, abs=1e-6)
        assert row["top_isoform_id"] == "iso3"
        assert row["top_isoform_id_2"] == "iso4"
        assert row["p_value"] < 1e-50
        assert bool(row["significant"])


class TestPerGroupMinIsoformsFilter:
    def test_drops_gene_when_one_group_has_single_isoform(self):
        # scisorseqr's ``length(Sum) >= 2``: group A has one active bucket.
        counts = np.zeros((60, 3), dtype=np.float32)
        counts[:30] = [20, 0, 0]
        counts[30:] = [7, 7, 7]
        ld = _ldata(counts, ["A"] * 30 + ["B"] * 30, ["G0"] * 3, [f"iso{i}" for i in range(3)])
        tl.die(ld, "cluster", min_reads=10, min_isoforms_per_group=2)
        res = ld.mod["gene"].uns["die"]["tables"]["results"]
        assert "G0" not in set(res.index.get_level_values("gene_id"))


class TestSignificanceFlag:
    def test_combines_fdr_and_dpi_thresholds(self):
        counts = np.zeros((200, 6), dtype=np.float32)
        counts[:100, :3] = [30, 5, 5]
        counts[100:, :3] = [5, 5, 30]
        counts[:100, 3:] = [12, 10, 10]
        counts[100:, 3:] = [10, 10, 12]
        ld = _ldata(counts, ["A"] * 100 + ["B"] * 100, ["G0"] * 3 + ["G1"] * 3, [f"i{i}" for i in range(6)])
        tl.die(ld, "cluster", min_reads=10, fdr_threshold=0.05, min_abs_dpi=0.1)
        res = ld.mod["gene"].uns["die"]["tables"]["results"]
        g0 = res.loc[("G0", "A", "B")]
        g1 = res.loc[("G1", "A", "B")]
        assert bool(g0["significant"])
        assert not bool(g1["significant"])
        assert abs(g1["delta_pi"]) < 0.1


class TestOracleAgreement:
    """Independent oracle of the dPI algorithm with index-based contributors."""

    @staticmethod
    def _deltaPI_oracle_literal(delta: np.ndarray, iso_ids):
        delta = np.asarray(delta, dtype=np.float64)
        pos_idx = np.where(delta > 0)[0]
        neg_idx = np.where(delta < 0)[0]
        pos_contrib = pos_idx[np.argsort(delta[pos_idx], kind="stable")[-2:]]
        neg_contrib = neg_idx[np.argsort(delta[neg_idx], kind="stable")[:2]]
        pos_sum = float(delta[pos_contrib].sum())
        neg_sum = abs(float(delta[neg_contrib].sum()))
        if pos_sum >= neg_sum - 1e-12:
            signed, winners = +pos_sum, pos_contrib
        else:
            signed, winners = -neg_sum, neg_contrib
        id_1 = str(iso_ids[int(winners[0])]) if winners.size >= 1 else None
        id_2 = str(iso_ids[int(winners[1])]) if winners.size >= 2 else None
        return signed, id_1, id_2

    @pytest.mark.parametrize("seed", range(40))
    def test_agreement_on_random_delta_vectors(self, seed):
        rng = np.random.default_rng(seed)
        K = int(rng.integers(2, 12))
        delta = rng.normal(0.0, 0.3, size=K)
        delta = delta - delta.mean()
        labels = [f"iso{i}" for i in range(K)]
        oracle = self._deltaPI_oracle_literal(delta, labels)
        prod = _dpi_one_gene(delta, labels)
        assert prod[0] == pytest.approx(oracle[0], abs=1e-9)
        assert prod[1:] == oracle[1:]

    @pytest.mark.parametrize("seed", range(20))
    def test_agreement_with_zero_deltas_and_ties(self, seed):
        rng = np.random.default_rng(seed)
        K = int(rng.integers(3, 10))
        delta = np.zeros(K)
        n_changed = int(rng.integers(1, K))
        idx = rng.choice(K, size=n_changed, replace=False)
        delta[idx] = rng.choice([-0.4, -0.2, 0.0, 0.2, 0.4], size=n_changed)
        labels = [f"iso{i}" for i in range(K)]
        oracle = self._deltaPI_oracle_literal(delta, labels)
        prod = _dpi_one_gene(delta, labels)
        assert prod[0] == pytest.approx(oracle[0], abs=1e-9)
        assert prod[1:] == oracle[1:]

    def test_segmented_kernel_matches_per_gene_calls(self):
        """Several genes in one flat axis give the same answer as one call each."""
        rng = np.random.default_rng(0)
        seg_len = rng.integers(2, 8, size=6)
        delta = rng.normal(0.0, 0.3, size=int(seg_len.sum()))
        starts = np.r_[0, np.cumsum(seg_len[:-1])]
        dpi, i1, i2 = _dpi_top2_segments(delta, starts.astype(np.intp), seg_len.astype(np.intp))
        for g, (s, n) in enumerate(zip(starts, seg_len, strict=False)):
            labels = [f"b{j}" for j in range(n)]
            exp = self._deltaPI_oracle_literal(delta[s:s + n], labels)
            assert dpi[g] == pytest.approx(exp[0], abs=1e-9)
            got = tuple(labels[i - s] if i >= 0 else None for i in (i1[g], i2[g]))
            assert got == exp[1:]

    def test_oracle_reproduces_published_vignette_example(self):
        """Scisorseqr vignette row: dPI = 2/3 from IsoIDs 1 and 3."""
        delta = np.array([-1 / 2, 1 / 3, 0.0, 1 / 3, -1 / 6])
        labels = ["iso0", "iso1", "iso2", "iso3", "iso4"]
        oracle = self._deltaPI_oracle_literal(delta, labels)
        assert oracle[0] == pytest.approx(2 / 3, abs=1e-9)
        assert oracle[1:] == ("iso1", "iso3")
        prod = _dpi_one_gene(delta, labels)
        assert prod[0] == pytest.approx(oracle[0], abs=1e-9)
        assert prod[1:] == oracle[1:]


class TestGlobalRanking:
    def test_top_k_shared_across_pairs(self):
        """Ranking pools all cells, so a C-only isoform enters the (A, B) layout."""
        n_per = 30
        counts = np.zeros((3 * n_per, 12), dtype=np.float32)
        counts[:2 * n_per, :10] = 5
        counts[2 * n_per:, 0] = 5
        counts[2 * n_per:, 11] = 80
        ld = _ldata(
            counts, ["A"] * n_per + ["B"] * n_per + ["C"] * n_per,
            ["G0"] * 12, [f"i{i}" for i in range(12)],
        )
        tl.die(ld, "cluster", min_reads=10, top_k_isoforms=10)
        res = ld.mod["gene"].uns["die"]["tables"]["results"]
        # iso11 holds a top-10 bucket but is empty in both A and B, so (A, B) tests ≤ 10.
        assert int(res.loc[("G0", "A", "B"), "n_isoforms_tested"]) <= 10
        assert int(res.loc[("G0", "A", "C"), "n_isoforms_tested"]) >= 10
