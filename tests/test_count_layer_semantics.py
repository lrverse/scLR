"""What a numeric layer means, and who is allowed to consume it.

Two contracts that are easy to break silently:

1. The ``proportion`` layer stores ``0.0`` — not NaN — for a ``(cell, gene)``
   the cell never detected. That is ambiguous per entry but not per *block*
   (detected genes sum to 1, undetected to 0), so consumers decode it with
   :func:`sclr._stats._usage.nan_undetected_composition` before averaging.
   Skipping the decode silently averages undetected cells in as real zeros.
2. The count gate rejects non-integers by default, which is what catches a
   layer somebody normalised in place. Genuine fractional EM counts are
   accepted only when the caller says so, and only where the kernel is
   defined on non-negative reals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, pp, tl
from sclr._resolvers import resolve_counts_matrix, resolve_gene_groups
from sclr._stats._usage import nan_undetected_composition

N_CELLS = 60
N_TX_PER_GENE = 3
N_GENES = 4
N_TX = N_GENES * N_TX_PER_GENE
_CELLS = [f"cell_{i:03d}" for i in range(N_CELLS)]


@pytest.fixture
def undetected_ld() -> LongData:
    """Build a container whose gene ``G0`` is undetected in the first 40 cells.

    Cells 0-29 are state ``a`` and 30-59 state ``b``, so ``G0`` has no
    detected cell at all in ``a`` and 20 of 30 in ``b``.
    """
    rng = np.random.default_rng(0)
    counts = rng.poisson(3.0, size=(N_CELLS, N_TX)).astype(np.float64)
    counts[:40, :N_TX_PER_GENE] = 0.0

    gene_ids = np.repeat([f"G{i}" for i in range(N_GENES)], N_TX_PER_GENE)
    tx = AnnData(
        counts,
        obs=pd.DataFrame(index=_CELLS),
        var=pd.DataFrame(
            {"gene_id": gene_ids}, index=[f"T{i}" for i in range(N_TX)]
        ),
    )
    gene = AnnData(
        rng.poisson(20.0, size=(N_CELLS, N_GENES)).astype(np.float64),
        obs=pd.DataFrame({"state": ["a"] * 30 + ["b"] * 30}, index=_CELLS),
        var=pd.DataFrame(index=[f"G{i}" for i in range(N_GENES)]),
    )
    ld = LongData({"gene": gene, "transcript": tx})
    pp.normalize_proportion(ld)
    return ld


class TestProportionDecode:
    def test_blocks_sum_to_one_or_zero(self, undetected_ld):
        """The encoding the decoder relies on."""
        P = np.asarray(undetected_ld.mod["transcript"].layers["proportion"])
        assert P[0, :N_TX_PER_GENE].sum() == 0.0
        assert P[50, :N_TX_PER_GENE].sum() == pytest.approx(1.0, abs=1e-6)

    def test_decodes_undetected_blocks_to_nan(self, undetected_ld):
        tx = undetected_ld.mod["transcript"]
        out = nan_undetected_composition(
            np.asarray(tx.layers["proportion"]),
            resolve_gene_groups(tx),
        )
        assert np.isnan(out[:40, :N_TX_PER_GENE]).all()
        assert not np.isnan(out[40:, :N_TX_PER_GENE]).any()
        # Only the undetected block is touched.
        assert int(np.isnan(out).sum()) == 40 * N_TX_PER_GENE

    def test_detected_values_unchanged(self, undetected_ld):
        tx = undetected_ld.mod["transcript"]
        P = np.asarray(tx.layers["proportion"], dtype=np.float64)
        out = nan_undetected_composition(
            P, resolve_gene_groups(tx)
        )
        keep = ~np.isnan(out)
        np.testing.assert_allclose(out[keep], P[keep])

    def test_columns_outside_the_groups_are_left_alone(self, undetected_ld):
        tx = undetected_ld.mod["transcript"]
        P = np.asarray(tx.layers["proportion"], dtype=np.float64)
        first_gene = dict(list(resolve_gene_groups(tx).items())[:1])
        out = nan_undetected_composition(P, first_gene)
        assert np.isnan(out[:40, :N_TX_PER_GENE]).all()
        np.testing.assert_array_equal(out[:, N_TX_PER_GENE:], P[:, N_TX_PER_GENE:])

    def test_counts_decode_the_same_way(self, undetected_ld):
        """A zero block means "not measured" for counts too, so this works.

        The decoder validates only what it needs to be correct; it is
        not in the business of second-guessing the caller's layer.
        """
        tx = undetected_ld.mod["transcript"]
        out = nan_undetected_composition(
            np.asarray(tx.X, dtype=np.float64),
            resolve_gene_groups(tx),
        )
        assert np.isnan(out[:40, :N_TX_PER_GENE]).all()
        assert int(np.isnan(out).sum()) == 40 * N_TX_PER_GENE

    def test_rejects_centred_values(self, undetected_ld):
        tx = undetected_ld.mod["transcript"]
        clr_like = np.asarray(tx.layers["proportion"], dtype=np.float64) - 0.5
        with pytest.raises(ValueError, match="negative values"):
            nan_undetected_composition(
                clr_like, resolve_gene_groups(tx)
            )

    def test_accepts_a_partial_composition(self, undetected_ld):
        """Dropping columns after normalising still leaves a composition.

        ``pp.filter_transcripts`` leaves the survivors summing to less
        than 1; only a sum of exactly 0 means "not detected".
        """
        tx = undetected_ld.mod["transcript"]
        keep = [i for i in range(N_TX) if i % N_TX_PER_GENE != 0]
        sub = tx[:, keep].copy()
        out = nan_undetected_composition(
            np.asarray(sub.layers["proportion"]),
            resolve_gene_groups(sub),
        )
        # G0 is still undetected in the first 40 cells, and only there.
        assert np.isnan(out[:40, :2]).all()
        assert not np.isnan(out[40:, :2]).any()

    def test_pseudocount_layer_round_trips(self, undetected_ld):
        """Smoothing is a claim that undetected cells stay informative."""
        tx = undetected_ld.mod["transcript"]
        pp.normalize_proportion(
            undetected_ld, pseudocount=1.0, to_layer="prop_smooth"
        )
        out = nan_undetected_composition(
            np.asarray(tx.layers["prop_smooth"]),
            resolve_gene_groups(tx),
        )
        assert not np.isnan(out).any()

    def test_switch_does_not_invent_a_shift(self, undetected_ld):
        """``G0`` has no detected cell in state ``a``, so Δπ is undefined.

        Before the decode its π there was 0.0 — computed from cells that
        never saw the gene — which produced a large, confident, entirely
        spurious switch.
        """
        tl.switch(undetected_ld, "state")
        payload = undetected_ld.mod["gene"].uns["switch"]
        res = payload["tables"]["results"]
        assert "G0" not in set(res.index.get_level_values("gene_id"))
        assert payload["summary"]["n_genes_skipped"]["no_finite_delta_pi"] >= 1

    def test_hvi_scores_only_detected_cells(self, undetected_ld):
        """A transcript's score must not track its gene's detection rate."""
        tx = undetected_ld.mod["transcript"]
        P = np.asarray(tx.layers["proportion"], dtype=np.float64)
        pp.highly_variable_isoforms(
            undetected_ld, n_top=N_TX, min_mean_gene_count=0
        )
        scored = nan_undetected_composition(
            P, resolve_gene_groups(tx)
        )
        # The undetected zeros inflate variance; dropping them must lower it.
        assert np.nanvar(scored[:, 0]) < np.var(P[:, 0])


class TestFractionalCountsOptIn:
    """Fractional counts are declared by the caller, never inferred."""

    @pytest.fixture
    def em_ld(self, undetected_ld):
        tx = undetected_ld.mod["transcript"]
        X = np.asarray(tx.X, dtype=np.float64)
        tx.layers["em_counts"] = X + 0.7 * (X > 0)
        tx.layers["logged"] = np.log1p(X)
        return undetected_ld

    @pytest.mark.parametrize(
        "method", ["dirichlet_multinomial", "beta_binomial"]
    )
    def test_dtu_rejects_by_default(self, em_ld, method):
        with pytest.raises(ValueError, match="allow_fractional_counts=True"):
            tl.dtu(em_ld, "state", method=method, layer="em_counts")

    @pytest.mark.parametrize(
        "method", ["dirichlet_multinomial", "beta_binomial"]
    )
    def test_dtu_accepts_when_declared(self, em_ld, method):
        tl.dtu(
            em_ld, "state", method=method, layer="em_counts",
            allow_fractional_counts=True,
        )
        payload = em_ld.mod["gene"].uns["dtu"]
        assert payload["params"]["allow_fractional_counts"] is True

    def test_opt_in_does_not_open_the_door_to_normalised_layers(self, em_ld):
        """The flag says "fractional counts", not "skip validation"."""
        with pytest.raises(ValueError, match="non-integer"):
            tl.dtu(
                em_ld, "state", method="dirichlet_multinomial", layer="logged",
            )
        # Negative values stay rejected even with the flag on.
        em_ld.mod["transcript"].layers["signed"] = (
            np.asarray(em_ld.mod["transcript"].X, dtype=np.float64) - 1.0
        )
        with pytest.raises(ValueError, match="non-negative"):
            tl.dtu(
                em_ld, "state", method="dirichlet_multinomial", layer="signed",
                allow_fractional_counts=True,
            )

    def test_splicing_variability_opt_in(self, em_ld):
        with pytest.raises(ValueError, match="allow_fractional_counts=True"):
            tl.splicing_variability(em_ld, "state", counts_layer="em_counts")
        tl.splicing_variability(
            em_ld, "state", counts_layer="em_counts",
            allow_fractional_counts=True,
        )

    def test_isoform_state_opt_in(self, em_ld):
        with pytest.raises(ValueError, match="allow_fractional_counts=True"):
            pp.isoform_state(em_ld, counts_layer="em_counts")
        pp.isoform_state(
            em_ld, counts_layer="em_counts", allow_fractional_counts=True
        )

    def test_die_has_no_such_flag(self, em_ld):
        """χ²/Fisher-only tools must not grow an escape hatch."""
        with pytest.raises(TypeError):
            tl.die(em_ld, "state", allow_fractional_counts=True)


class TestSparseCountGate:
    """``resolve_counts_matrix(sparse=True)`` applies the same gate without densifying."""

    @staticmethod
    def _adata(values) -> AnnData:
        return AnnData(X=sp.csr_matrix(np.array(values, dtype=np.float32)))

    def test_matches_the_dense_form(self):
        adata = self._adata([[0, 2, 0], [1, 0, 3]])
        out = resolve_counts_matrix(adata, None, sparse=True)
        assert sp.isspmatrix_csr(out)
        assert out.dtype == np.float64
        np.testing.assert_array_equal(out.toarray(), resolve_counts_matrix(adata, None))

    @pytest.mark.parametrize(
        ("values", "allow_fractional", "match"),
        [([[0, 1.5]], False, "non-integer"), ([[0, -1.0]], False, "non-negative"), ([[0, -0.5]], True, "non-negative")],
    )
    def test_gate_reads_the_stored_values(self, values, allow_fractional, match):
        with pytest.raises(ValueError, match=match):
            resolve_counts_matrix(self._adata(values), None, sparse=True, allow_fractional=allow_fractional)

    def test_fractions_pass_when_declared(self):
        out = resolve_counts_matrix(self._adata([[0, 1.5]]), None, sparse=True, allow_fractional=True)
        assert out.toarray().tolist() == [[0.0, 1.5]]
