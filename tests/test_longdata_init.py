"""Tests for ``LongData`` construction, validation, alignment, and aliases."""

from __future__ import annotations

import numpy as np
import pytest

from sclr import LongData, TranscriptCatalog
from sclr._exceptions import (
    CatalogError,
    CellAlignmentError,
    ModalityMissingError,
    ValidationError,
)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_gene_only_rejected(self, gene_adata):
        # transcript was promoted to required in v0.1.0; gene-only is now
        # an error rather than a degenerate-but-allowed case.
        with pytest.raises(ModalityMissingError, match="transcript"):
            LongData({"gene": gene_adata})

    def test_minimum_gene_and_transcript(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        assert isinstance(ld, LongData)
        assert ld.has_catalog is False
        assert ld.has_junctions is False
        assert ld.has_events is False
        assert ld.n_obs == gene_adata.n_obs
        assert ld.gene is gene_adata
        assert ld.tx is tx_adata

    def test_with_junction(self, gene_adata, tx_adata, jc_adata):
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata, "junction": jc_adata}
        )
        assert ld.has_junctions is True
        assert ld.jc.n_vars == jc_adata.n_vars

    def test_full(self, gene_adata, tx_adata, jc_adata, event_adata):
        ld = LongData(
            {
                "gene": gene_adata,
                "transcript": tx_adata,
                "junction": jc_adata,
                "event": event_adata,
            }
        )
        assert ld.has_junctions
        assert ld.has_events

    def test_with_catalog(self, gene_adata, tx_adata, minimal_catalog):
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata},
            catalog=minimal_catalog,
        )
        assert ld.has_catalog
        assert ld.catalog is minimal_catalog


# ---------------------------------------------------------------------------
# Validation of modality structure
# ---------------------------------------------------------------------------


class TestValidation:
    def test_missing_gene_raises(self, tx_adata):
        with pytest.raises(ModalityMissingError, match="gene"):
            LongData({"transcript": tx_adata})

    def test_missing_transcript_raises(self, gene_adata):
        with pytest.raises(ModalityMissingError, match="transcript"):
            LongData({"gene": gene_adata})

    def test_empty_dict_raises(self):
        # both gene and transcript are missing — error must list both
        with pytest.raises(ModalityMissingError) as exc_info:
            LongData({})
        msg = str(exc_info.value)
        assert "gene" in msg
        assert "transcript" in msg

    def test_unknown_modality_key_raises(self, gene_adata, tx_adata):
        with pytest.raises(ValidationError, match="Unknown modality"):
            LongData(
                {"gene": gene_adata, "transcript": tx_adata, "weird": gene_adata}
            )

    def test_non_anndata_raises(self, gene_adata):
        with pytest.raises(ValidationError, match="AnnData"):
            LongData({"gene": gene_adata, "transcript": np.zeros((10, 10))})

    def test_catalog_setter_typechecks(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ValidationError, match="TranscriptCatalog"):
            ld.catalog = {"not": "a catalog"}


# ---------------------------------------------------------------------------
# Cell alignment across modalities
# ---------------------------------------------------------------------------


class TestAlignment:
    def test_set_disagreement_raises(self, gene_adata, tx_adata):
        new_names = list(tx_adata.obs_names)
        new_names[0] = "rogue_cell"
        tx_adata.obs_names = new_names
        with pytest.raises(CellAlignmentError, match="disagree"):
            LongData({"gene": gene_adata, "transcript": tx_adata})

    def test_order_disagreement_strict_raises(self, gene_adata, tx_adata):
        reorder = list(tx_adata.obs_names)[::-1]
        tx_adata = tx_adata[reorder].copy()
        with pytest.raises(CellAlignmentError, match="not in order"):
            LongData({"gene": gene_adata, "transcript": tx_adata})

    def test_order_disagreement_nonstrict_reorders(self, gene_adata, tx_adata):
        reorder = list(tx_adata.obs_names)[::-1]
        tx_adata = tx_adata[reorder].copy()
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata},
            strict=False,
        )
        assert list(ld.tx.obs_names) == list(ld.gene.obs_names)

    def test_disjoint_cells_raises(self, gene_adata, tx_adata):
        tx_adata.obs_names = [f"different_{i}" for i in range(tx_adata.n_obs)]
        with pytest.raises(CellAlignmentError):
            LongData({"gene": gene_adata, "transcript": tx_adata})


# ---------------------------------------------------------------------------
# require() contract
# ---------------------------------------------------------------------------


class TestRequire:
    def test_present_passes(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        ld.require("gene", "transcript")  # no raise

    def test_missing_raises_with_hint(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ModalityMissingError) as exc_info:
            ld.require("junction", _caller="pl.sashimi")
        msg = str(exc_info.value)
        assert "junction" in msg
        assert "pl.sashimi" in msg
        # hint must name a real way to obtain junctions
        assert "read_sicelore" in msg
        # hint must NOT advertise a kwarg that doesn't exist on read_flames
        assert "load_junctions=True" not in msg
        # hint should point at the derive helper as the typical escape
        assert "derive_junctions_from_transcripts" in msg

    def test_transcript_hint_does_not_advertise_dead_kwarg(
        self, gene_adata, tx_adata
    ):
        # Simulate a user who removed mod['transcript'] post-construction.
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        del ld.mod["transcript"]
        with pytest.raises(ModalityMissingError) as exc_info:
            ld.require("transcript", _caller="tl.dtu")
        msg = str(exc_info.value)
        # transcript hint should point at concrete reader names but NOT
        # mention `load_transcripts=True` (that kwarg was removed in v0.1.0)
        assert "read_flames" in msg
        assert "load_transcripts" not in msg

    def test_multiple_missing_lists_all(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ModalityMissingError) as exc_info:
            ld.require("junction", "event")
        msg = str(exc_info.value)
        assert "junction" in msg
        assert "event" in msg


# ---------------------------------------------------------------------------
# Modality aliases — should auto-call require()
# ---------------------------------------------------------------------------


class TestAliases:
    def test_gene_alias(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        assert ld.gene is gene_adata

    def test_tx_alias_when_present(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        assert ld.tx is tx_adata

    def test_tx_alias_after_post_init_delete_raises(self, gene_adata, tx_adata):
        # transcript is required at construction; users can still delete
        # post-init, in which case the tx alias must surface a clean
        # ModalityMissingError (not a plain KeyError).
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        del ld.mod["transcript"]
        with pytest.raises(ModalityMissingError):
            _ = ld.tx

    def test_jc_alias_when_absent_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ModalityMissingError):
            _ = ld.jc

    def test_event_alias_when_absent_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ModalityMissingError):
            _ = ld.event


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------


class TestCatalog:
    def test_absent_catalog_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(CatalogError):
            _ = ld.catalog

    def test_assigning_catalog(self, gene_adata, tx_adata, minimal_catalog):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        assert not ld.has_catalog
        ld.catalog = minimal_catalog
        assert ld.has_catalog
        assert ld.catalog is minimal_catalog

    def test_catalog_in_constructor(self, gene_adata, tx_adata, minimal_catalog):
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata},
            catalog=minimal_catalog,
        )
        assert ld.catalog is minimal_catalog


# ---------------------------------------------------------------------------
# Spatial mirroring
# ---------------------------------------------------------------------------


class TestMirrorObsm:
    def test_no_op_when_key_absent(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        ld.mirror_obsm("spatial")  # no error, no mutation
        assert "spatial" not in ld.tx.obsm

    def test_propagates_spatial(self, gene_adata, tx_adata):
        rng = np.random.default_rng(0)
        gene_adata.obsm["spatial"] = rng.normal(size=(gene_adata.n_obs, 2))
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        assert "spatial" not in ld.tx.obsm  # not auto-mirrored
        ld.mirror_obsm("spatial")
        np.testing.assert_array_equal(ld.tx.obsm["spatial"], gene_adata.obsm["spatial"])

    def test_arbitrary_key(self, gene_adata, tx_adata, jc_adata):
        rng = np.random.default_rng(1)
        gene_adata.obsm["X_pca"] = rng.normal(size=(gene_adata.n_obs, 10))
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata, "junction": jc_adata}
        )
        ld.mirror_obsm("X_pca")
        np.testing.assert_array_equal(ld.tx.obsm["X_pca"], gene_adata.obsm["X_pca"])
        np.testing.assert_array_equal(ld.jc.obsm["X_pca"], gene_adata.obsm["X_pca"])


# ---------------------------------------------------------------------------
# IO round-trip (catalog-less path; catalog path defers to a later round)
# ---------------------------------------------------------------------------


class TestIO:
    def test_h5mu_round_trip_no_catalog(self, gene_adata, tx_adata, tmp_path):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        path = tmp_path / "test.h5mu"
        ld.write_h5mu(str(path))

        ld2 = LongData.read_h5mu(str(path))
        assert isinstance(ld2, LongData)
        assert "transcript" in ld2.mod
        assert list(ld2.gene.obs_names) == list(ld.gene.obs_names)
        assert list(ld2.tx.var_names) == list(ld.tx.var_names)

    def test_h5mu_with_catalog_serializes_by_default(
        self, gene_adata, tx_adata, minimal_catalog, tmp_path
    ):
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata},
            catalog=minimal_catalog,
        )
        path = tmp_path / "with_cat.h5mu"
        # default on_catalog="serialize" — round-trips losslessly
        ld.write_h5mu(str(path))
        assert path.exists()
        # in-memory catalog is unchanged
        assert ld.has_catalog
        assert ld.catalog is minimal_catalog
        # reloaded file has the catalog back as a real TranscriptCatalog
        reloaded = LongData.read_h5mu(str(path))
        assert reloaded.has_catalog
        assert isinstance(reloaded.catalog, TranscriptCatalog)
        # core tables match
        assert list(reloaded.catalog.genes.index) == list(minimal_catalog.genes.index)
        assert list(reloaded.catalog.transcripts.index) == list(minimal_catalog.transcripts.index)
        assert list(reloaded.catalog.junctions.index) == list(minimal_catalog.junctions.index)
        # sparse map shape preserved
        assert reloaded.catalog.tx2junctions.shape == minimal_catalog.tx2junctions.shape

    def test_h5mu_with_catalog_raise_is_opt_in(
        self, gene_adata, tx_adata, minimal_catalog, tmp_path
    ):
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata},
            catalog=minimal_catalog,
        )
        path = tmp_path / "with_cat.h5mu"
        with pytest.raises(CatalogError, match="on_catalog='raise'"):
            ld.write_h5mu(str(path), on_catalog="raise")
        # nothing was written
        assert not path.exists()
        # in-memory catalog is unchanged
        assert ld.has_catalog

    def test_h5mu_with_catalog_drop_warns_and_writes(
        self, gene_adata, tx_adata, minimal_catalog, tmp_path
    ):
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata},
            catalog=minimal_catalog,
        )
        path = tmp_path / "with_cat_drop.h5mu"
        with pytest.warns(UserWarning, match="Catalog dropped"):
            ld.write_h5mu(str(path), on_catalog="drop")
        # file written
        assert path.exists()
        # in-memory catalog is unchanged
        assert ld.has_catalog
        assert ld.catalog is minimal_catalog
        # reloaded file has no catalog
        reloaded = LongData.read_h5mu(str(path))
        assert not reloaded.has_catalog

    def test_h5mu_serialize_does_not_mutate_uns(
        self, gene_adata, tx_adata, minimal_catalog, tmp_path
    ):
        # write_h5mu must not pop/restore uns['catalog'] — even during the
        # write window it should remain readable.
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata},
            catalog=minimal_catalog,
        )
        path = tmp_path / "noclobber.h5mu"
        ld.write_h5mu(str(path))
        # catalog object is the same Python instance after write
        assert ld.uns["catalog"] is minimal_catalog

    def test_h5mu_invalid_on_catalog_raises(
        self, gene_adata, tx_adata, minimal_catalog, tmp_path
    ):
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata},
            catalog=minimal_catalog,
        )
        with pytest.raises(ValueError, match="on_catalog="):
            ld.write_h5mu(str(tmp_path / "x.h5mu"), on_catalog="ignore")

    def test_from_mudata(self, gene_adata, tx_adata):
        import mudata

        with mudata.set_options(pull_on_update=False):
            m = mudata.MuData({"gene": gene_adata, "transcript": tx_adata})
        ld = LongData.from_mudata(m)
        assert isinstance(ld, LongData)
        assert "transcript" in ld.mod


# ---------------------------------------------------------------------------
# Repr
# ---------------------------------------------------------------------------


class TestRepr:
    def test_repr_marks_longdata(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        s = repr(ld)
        assert "LongData object" in s
        assert "catalog: <none>" in s

    def test_repr_shows_catalog_when_present(
        self, gene_adata, tx_adata, minimal_catalog
    ):
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata},
            catalog=minimal_catalog,
        )
        s = repr(ld)
        assert "catalog: present" in s
