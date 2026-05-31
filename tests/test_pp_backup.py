"""Tests for ``sclr.pp.backup_counts`` — the scanpy-style raw-counts backup."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, pp


class TestBackupCountsLongData:
    def test_backs_up_gene_by_default(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        pre = ld.mod["gene"].X.toarray().copy()
        pp.backup_counts(ld)
        assert "counts" in ld.mod["gene"].layers
        backup = ld.mod["gene"].layers["counts"]
        if sp.issparse(backup):
            backup = backup.toarray()
        np.testing.assert_array_equal(backup, pre)

    def test_modality_kwarg_routes(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        pp.backup_counts(ld, modality="transcript")
        assert "counts" in ld.mod["transcript"].layers
        assert "counts" not in ld.mod["gene"].layers

    def test_custom_layer_name(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        pp.backup_counts(ld, to_layer="raw")
        assert "raw" in ld.mod["gene"].layers

    def test_unknown_modality_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ValueError, match="not in ldata.mod"):
            pp.backup_counts(ld, modality="bogus")

    def test_collision_without_overwrite_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        ld.mod["gene"].layers["counts"] = ld.mod["gene"].X.copy()
        with pytest.raises(ValueError, match="already exists"):
            pp.backup_counts(ld)

    def test_collision_with_overwrite_replaces(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        # seed with bogus zeros so we can verify it's replaced
        ld.mod["gene"].layers["counts"] = sp.csr_matrix(np.zeros_like(ld.mod["gene"].X.toarray()))
        pp.backup_counts(ld, overwrite=True)
        new = ld.mod["gene"].layers["counts"]
        if sp.issparse(new):
            new = new.toarray()
        np.testing.assert_array_equal(new, ld.mod["gene"].X.toarray())

    def test_independent_of_X(self, gene_adata, tx_adata):
        # The backup must be a real copy, not a view: mutating X afterwards
        # must not corrupt the backup.
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        pp.backup_counts(ld)
        pre_backup = ld.mod["gene"].layers["counts"]
        if sp.issparse(pre_backup):
            pre_backup = pre_backup.toarray()
        ld.mod["gene"].X = sp.csr_matrix(np.ones_like(ld.mod["gene"].X.toarray()))
        post_backup = ld.mod["gene"].layers["counts"]
        if sp.issparse(post_backup):
            post_backup = post_backup.toarray()
        np.testing.assert_array_equal(pre_backup, post_backup)

    def test_copy_true_returns_new(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        out = pp.backup_counts(ld, copy=True)
        assert isinstance(out, LongData) and out is not ld
        assert "counts" in out.mod["gene"].layers
        assert "counts" not in ld.mod["gene"].layers


class TestBackupCountsAnnData:
    def test_anndata_input_backs_up_X(self, gene_adata):
        pre = gene_adata.X.toarray().copy()
        pp.backup_counts(gene_adata)
        assert "counts" in gene_adata.layers
        backup = gene_adata.layers["counts"]
        if sp.issparse(backup):
            backup = backup.toarray()
        np.testing.assert_array_equal(backup, pre)

    def test_anndata_ignores_modality_kwarg(self, gene_adata):
        # modality is meaningless for plain AnnData — must not raise
        pp.backup_counts(gene_adata, modality="something-arbitrary")
        assert "counts" in gene_adata.layers


class TestBackupCountsRejects:
    def test_plain_mudata_rejected(self, gene_adata, tx_adata):
        import mudata

        with mudata.set_options(pull_on_update=False):
            m = mudata.MuData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ValueError, match="plain mudata.MuData"):
            pp.backup_counts(m)

    def test_random_type_rejected(self):
        with pytest.raises(ValueError, match="must be AnnData or LongData"):
            pp.backup_counts(42)
