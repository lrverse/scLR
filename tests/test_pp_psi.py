"""Tests for ``sclr.pp.derive_junctions_from_transcripts`` and
``sclr.pp.compute_psi``.

Contract:

- ``derive_junctions_from_transcripts`` creates ``mod['junction']``
  tagged with ``derivation_method='tx_derived'`` and emits a one-shot
  UserWarning at call.
- ``compute_psi`` reads ``mod['junction']`` + ``catalog.events`` and
  writes ``mod['event']`` with X = ψ (NaN under coverage), and layers
  inclusion/exclusion.
- When the junction modality is tx_derived, ``compute_psi`` emits a
  RuntimeWarning about the PSI approximation.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import sclr.pp as pp
from sclr import LongData, TranscriptCatalog
from sclr._exceptions import CatalogError, ModalityMissingError, ValidationError


# A 2-gene GTF that produces at least one SE event so compute_psi has
# something to compute. (Re-uses the same shape as test_events.py's GTF_SE
# fixtures.)
_SE_GTF = """\
chr1\tt\ttranscript\t100\t1000\t.\t+\t.\tgene_id "G1"; transcript_id "TX_A";
chr1\tt\texon\t100\t200\t.\t+\t.\tgene_id "G1"; transcript_id "TX_A"; exon_number "1";
chr1\tt\texon\t400\t500\t.\t+\t.\tgene_id "G1"; transcript_id "TX_A"; exon_number "2";
chr1\tt\texon\t800\t1000\t.\t+\t.\tgene_id "G1"; transcript_id "TX_A"; exon_number "3";
chr1\tt\ttranscript\t100\t1000\t.\t+\t.\tgene_id "G1"; transcript_id "TX_B";
chr1\tt\texon\t100\t200\t.\t+\t.\tgene_id "G1"; transcript_id "TX_B"; exon_number "1";
chr1\tt\texon\t800\t1000\t.\t+\t.\tgene_id "G1"; transcript_id "TX_B"; exon_number "2";
"""


@pytest.fixture
def real_se_catalog(tmp_path):
    gtf = tmp_path / "se.gtf"
    gtf.write_text(_SE_GTF)
    cat = TranscriptCatalog.from_gtf(gtf)
    cat.detect_events()  # populate events table
    return cat


@pytest.fixture
def ldata_for_psi(real_se_catalog):
    """LongData wired to a small catalog whose two transcripts produce
    exactly one SE event."""
    import pandas as pd
    from anndata import AnnData

    n_cells = 20
    cell_names = [f"c_{i}" for i in range(n_cells)]
    tx_ids = list(real_se_catalog.transcripts.index)
    # Gene modality (single gene G1)
    gene_X = sp.csr_matrix(
        np.random.default_rng(0).poisson(5, size=(n_cells, 1)).astype(np.float32)
    )
    gene_ad = AnnData(
        X=gene_X,
        obs=pd.DataFrame(index=cell_names),
        var=pd.DataFrame(index=["G1"]),
    )
    # Transcript modality
    tx_X = sp.csr_matrix(
        np.random.default_rng(1).poisson(3, size=(n_cells, len(tx_ids))).astype(np.float32)
    )
    tx_ad = AnnData(
        X=tx_X,
        obs=pd.DataFrame(index=cell_names),
        var=pd.DataFrame({"gene_id": ["G1"] * len(tx_ids)}, index=tx_ids),
    )
    return LongData(
        {"gene": gene_ad, "transcript": tx_ad},
        catalog=real_se_catalog,
    )


# ===========================================================================
# derive_junctions_from_transcripts
# ===========================================================================


class TestDeriveJunctions:
    def test_creates_junction_modality(self, ldata_for_psi):
        with pytest.warns(UserWarning, match="APPROXIMATION"):
            pp.derive_junctions_from_transcripts(ldata_for_psi)
        assert ldata_for_psi.has_junctions
        # n_junctions matches catalog.junctions
        assert ldata_for_psi.jc.n_vars == len(ldata_for_psi.catalog.junctions)

    def test_tagged_as_tx_derived(self, ldata_for_psi):
        with pytest.warns(UserWarning):
            pp.derive_junctions_from_transcripts(ldata_for_psi)
        assert (
            ldata_for_psi.jc.var["derivation_method"] == "tx_derived"
        ).all()

    def test_math_matches_tx_at_tx2j(self, ldata_for_psi):
        with pytest.warns(UserWarning):
            pp.derive_junctions_from_transcripts(ldata_for_psi)
        # JC = tx_X @ tx2junctions
        tx_X = ldata_for_psi.tx.X.toarray()
        tx2j = ldata_for_psi.catalog.tx2junctions.toarray().astype(np.float32)
        expected = tx_X @ tx2j
        actual = ldata_for_psi.jc.X.toarray()
        np.testing.assert_allclose(actual, expected, rtol=1e-5)

    def test_cells_aligned_with_gene(self, ldata_for_psi):
        with pytest.warns(UserWarning):
            pp.derive_junctions_from_transcripts(ldata_for_psi)
        assert list(ldata_for_psi.jc.obs_names) == list(ldata_for_psi.gene.obs_names)

    def test_no_catalog_raises(self, ldata_for_psi):
        del ldata_for_psi.uns["catalog"]
        with pytest.raises(CatalogError):
            pp.derive_junctions_from_transcripts(ldata_for_psi)

    def test_no_transcript_modality_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        del ld.mod["transcript"]
        with pytest.raises(ModalityMissingError):
            pp.derive_junctions_from_transcripts(ld)

    def test_orphan_transcript_raises(self, ldata_for_psi):
        # Inject a transcript that's NOT in catalog.transcripts
        import pandas as pd

        new_names = list(ldata_for_psi.tx.var_names)
        new_names[0] = "TX_NOT_IN_CATALOG"
        ldata_for_psi.tx.var_names = pd.Index(new_names)
        with pytest.raises(ValidationError, match="not in catalog"):
            pp.derive_junctions_from_transcripts(ldata_for_psi)

    def test_replaces_existing_junction_modality(self, ldata_for_psi):
        import warnings as _warnings

        # First call → creates junction modality, warns about approximation
        with pytest.warns(UserWarning):
            pp.derive_junctions_from_transcripts(ldata_for_psi)
        # Second call → emits BOTH "replacing existing" AND APPROXIMATION
        # warnings; capture both explicitly so neither leaks
        with _warnings.catch_warnings(record=True) as warns:
            _warnings.simplefilter("always")
            pp.derive_junctions_from_transcripts(ldata_for_psi)
        messages = [str(w.message) for w in warns]
        assert any("replacing existing" in m for m in messages)
        assert any("APPROXIMATION" in m for m in messages)

    def test_copy_true_returns_new(self, ldata_for_psi):
        with pytest.warns(UserWarning):
            out = pp.derive_junctions_from_transcripts(ldata_for_psi, copy=True)
        assert isinstance(out, LongData) and out is not ldata_for_psi
        assert out.has_junctions and not ldata_for_psi.has_junctions


# ===========================================================================
# compute_psi
# ===========================================================================


class TestComputePsi:
    def test_creates_event_modality(self, ldata_for_psi):
        with pytest.warns(UserWarning):
            pp.derive_junctions_from_transcripts(ldata_for_psi)
        with pytest.warns(RuntimeWarning, match="approximate"):
            pp.compute_psi(ldata_for_psi, min_total=0)
        assert ldata_for_psi.has_events
        # Our catalog yields one SE event
        assert ldata_for_psi.event.n_vars >= 1

    def test_psi_values_in_range_or_nan(self, ldata_for_psi):
        with pytest.warns(UserWarning):
            pp.derive_junctions_from_transcripts(ldata_for_psi)
        with pytest.warns(RuntimeWarning):
            pp.compute_psi(ldata_for_psi, min_total=0)
        psi = ldata_for_psi.event.X
        # all entries either NaN or in [0, 1]
        finite = ~np.isnan(psi)
        assert ((psi[finite] >= 0.0) & (psi[finite] <= 1.0)).all()

    def test_inclusion_exclusion_layers(self, ldata_for_psi):
        with pytest.warns(UserWarning):
            pp.derive_junctions_from_transcripts(ldata_for_psi)
        with pytest.warns(RuntimeWarning):
            pp.compute_psi(ldata_for_psi, min_total=0)
        assert "inclusion" in ldata_for_psi.event.layers
        assert "exclusion" in ldata_for_psi.event.layers

    def test_auto_detects_exonic_boundary_junction_ids(self, ldata_for_psi):
        def to_exonic_boundary(jid: str) -> str:
            chrom, rest = jid.split(":", 1)
            span, strand = rest.rsplit(":", 1)
            start, end = (int(v) for v in span.split("-", 1))
            return f"{chrom}:{start - 1}-{end + 1}:{strand}"

        with pytest.warns(UserWarning):
            pp.derive_junctions_from_transcripts(ldata_for_psi)
        ldata_for_psi.jc.var_names = [
            to_exonic_boundary(j) for j in ldata_for_psi.jc.var_names
        ]
        with pytest.warns(RuntimeWarning):
            pp.compute_psi(ldata_for_psi, min_total=0)
        assert (
            ldata_for_psi.event.uns["psi_params"]["junction_id_convention"]
            == "exonic_boundary"
        )
        assert np.isfinite(ldata_for_psi.event.X).any()

    def test_min_total_yields_nan_under_coverage(self, ldata_for_psi):
        with pytest.warns(UserWarning):
            pp.derive_junctions_from_transcripts(ldata_for_psi)
        # crank min_total very high → everything NaN
        with pytest.warns(RuntimeWarning):
            pp.compute_psi(ldata_for_psi, min_total=10**6)
        assert np.isnan(ldata_for_psi.event.X).all()

    def test_no_junction_modality_raises(self, ldata_for_psi):
        with pytest.raises(ModalityMissingError):
            pp.compute_psi(ldata_for_psi)

    def test_no_catalog_raises(self, ldata_for_psi):
        with pytest.warns(UserWarning):
            pp.derive_junctions_from_transcripts(ldata_for_psi)
        del ldata_for_psi.uns["catalog"]
        with pytest.raises(CatalogError):
            pp.compute_psi(ldata_for_psi)

    def test_unknown_event_type_raises(self, ldata_for_psi):
        with pytest.warns(UserWarning):
            pp.derive_junctions_from_transcripts(ldata_for_psi)
        with pytest.raises(ValidationError, match="unknown event_types"):
            pp.compute_psi(ldata_for_psi, event_types=["NOT_A_TYPE"])

    def test_no_warning_when_sicelore_native_junctions(self, ldata_for_psi):
        """If junction modality lacks derivation_method, no RuntimeWarning."""
        import warnings as _warnings

        with pytest.warns(UserWarning):
            pp.derive_junctions_from_transcripts(ldata_for_psi)
        # Drop the tx_derived tag — simulate sicelore-native junctions
        ldata_for_psi.jc.var = ldata_for_psi.jc.var.drop(columns=["derivation_method"])
        with _warnings.catch_warnings():
            _warnings.simplefilter("error", RuntimeWarning)
            # Should NOT raise — no RuntimeWarning emitted
            pp.compute_psi(ldata_for_psi, min_total=0)

    def test_copy_true_returns_new(self, ldata_for_psi):
        with pytest.warns(UserWarning):
            pp.derive_junctions_from_transcripts(ldata_for_psi)
        with pytest.warns(RuntimeWarning):
            out = pp.compute_psi(ldata_for_psi, min_total=0, copy=True)
        assert isinstance(out, LongData) and out is not ldata_for_psi
        assert out.has_events and not ldata_for_psi.has_events
