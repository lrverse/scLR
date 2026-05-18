"""Tests for ``LongData.validate()`` — the opt-in extended schema/dtype check.

Construction-time validation only enforces structural invariants. The
``validate()`` method runs the per-modality var-schema and ``.X``-dtype
contracts spelled out in DESIGN §4 / §12.

No external data dependency — all fixtures synthetic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData
from sclr._constants import (
    LAYERS_TRANSCRIPT,
    VAR_GENE_COLS,
    VAR_TRANSCRIPT_COLS,
    VAR_TRANSCRIPT_COLS_EXTENDED,
)
from sclr._exceptions import ValidationError


# ---------------------------------------------------------------------------
# Schema-complete fixture builders
# ---------------------------------------------------------------------------


def _compliant_gene_adata(cell_names, n_genes=20, seed=0):
    rng = np.random.default_rng(seed)
    n = len(cell_names)
    X = sp.csr_matrix(rng.poisson(2, size=(n, n_genes)).astype(np.float32))
    var = pd.DataFrame(
        {
            "gene_name": [f"v{i}" for i in range(n_genes)],
            "biotype": ["protein_coding"] * n_genes,
            "chrom": ["chr1"] * n_genes,
            "start": list(range(1000, 1000 + n_genes)),
            "end": list(range(2000, 2000 + n_genes)),
            "strand": ["+"] * n_genes,
        },
        index=[f"ENSG{i:08d}" for i in range(n_genes)],
    )
    # Make sure we populate every reserved column (no extras).
    assert set(var.columns) == set(VAR_GENE_COLS)
    return AnnData(X=X, obs=pd.DataFrame(index=cell_names), var=var)


def _compliant_tx_adata(cell_names, n_tx=30, seed=1):
    rng = np.random.default_rng(seed)
    n = len(cell_names)
    X = sp.csr_matrix(rng.poisson(1, size=(n, n_tx)).astype(np.float32))
    var = pd.DataFrame(
        {
            "gene_id": [f"ENSG{i:08d}" for i in range(n_tx)],
            "principal": [False] * n_tx,
            "biotype": ["protein_coding"] * n_tx,
            "length": list(range(500, 500 + n_tx)),
            "cds_length": list(range(100, 100 + n_tx)),
            "novel": [False] * n_tx,
            "nmd": [False] * n_tx,
            "id_base": [f"ENST{i:08d}" for i in range(n_tx)],
        },
        index=[f"ENST{i:08d}" for i in range(n_tx)],
    )
    assert set(var.columns) == set(VAR_TRANSCRIPT_COLS)
    return AnnData(X=X, obs=pd.DataFrame(index=cell_names), var=var)


# ---------------------------------------------------------------------------
# Var-schema validation
# ---------------------------------------------------------------------------


class TestVarSchema:
    def test_default_fixtures_report_missing_columns(self, gene_adata, tx_adata):
        """Default ``conftest`` fixtures populate only a subset of
        ``VAR_*_COLS``; validate() should flag the rest."""
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        issues = ld.validate(check_var_schema=True, check_dtype=False)
        assert len(issues) > 0
        joined = "\n".join(issues)
        # both modalities mentioned
        assert "'gene'" in joined
        assert "'transcript'" in joined

    def test_compliant_fixture_passes(self, cell_names):
        ld = LongData(
            {
                "gene": _compliant_gene_adata(cell_names),
                "transcript": _compliant_tx_adata(cell_names),
            }
        )
        assert ld.validate(check_var_schema=True, check_dtype=False) == []

    def test_strict_raises_on_missing(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ValidationError, match="LongData.validate"):
            ld.validate(check_var_schema=True, check_dtype=False, strict=True)

    def test_strict_pass_returns_empty_list(self, cell_names):
        ld = LongData(
            {
                "gene": _compliant_gene_adata(cell_names),
                "transcript": _compliant_tx_adata(cell_names),
            }
        )
        # strict=True with no issues returns the (empty) list without raising
        assert (
            ld.validate(check_var_schema=True, check_dtype=False, strict=True)
            == []
        )

    def test_extended_columns_not_required(self, cell_names):
        """Extended tx columns (SQANTI3, productivity, ambiguity) are
        opt-in and should NOT be required by validate()."""
        gene = _compliant_gene_adata(cell_names)
        tx = _compliant_tx_adata(cell_names)
        # extended cols absent
        for c in VAR_TRANSCRIPT_COLS_EXTENDED:
            assert c not in tx.var.columns
        ld = LongData({"gene": gene, "transcript": tx})
        # default validate still passes
        assert ld.validate(check_var_schema=True, check_dtype=False) == []


# ---------------------------------------------------------------------------
# Dtype validation
# ---------------------------------------------------------------------------


class TestDtype:
    def test_default_count_like_modalities_pass(
        self, gene_adata, tx_adata, jc_adata
    ):
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata, "junction": jc_adata}
        )
        assert ld.validate(check_var_schema=False, check_dtype=True) == []

    def test_event_float32_passes(self, gene_adata, tx_adata, event_adata):
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata, "event": event_adata}
        )
        assert ld.validate(check_var_schema=False, check_dtype=True) == []

    def test_event_sparse_X_is_flagged(self, gene_adata, tx_adata, cell_names):
        """event modality stores ψ in [0,1] with NaN — must be dense."""
        bad_X = sp.csr_matrix(
            np.random.default_rng(0)
            .random((len(cell_names), 5), dtype=np.float32)
        )
        var = pd.DataFrame(
            {"event_type": ["SE"] * 5, "gene_id": ["ENSG00000001"] * 5},
            index=[f"ev_{i}" for i in range(5)],
        )
        bad_event = AnnData(
            X=bad_X, obs=pd.DataFrame(index=cell_names), var=var
        )
        ld = LongData(
            {
                "gene": gene_adata,
                "transcript": tx_adata,
                "event": bad_event,
            }
        )
        issues = ld.validate(check_var_schema=False, check_dtype=True)
        assert any(("event" in i and "dense" in i.lower()) for i in issues)

    def test_event_float64_is_flagged(self, gene_adata, tx_adata, cell_names):
        """event ψ must be float32 specifically (scanpy default)."""
        n = len(cell_names)
        X = np.random.default_rng(0).random((n, 5)).astype(np.float64)
        var = pd.DataFrame(
            {"event_type": ["SE"] * 5, "gene_id": ["ENSG"] * 5},
            index=[f"ev_{i}" for i in range(5)],
        )
        bad_event = AnnData(
            X=X, obs=pd.DataFrame(index=cell_names), var=var
        )
        ld = LongData(
            {
                "gene": gene_adata,
                "transcript": tx_adata,
                "event": bad_event,
            }
        )
        issues = ld.validate(check_var_schema=False, check_dtype=True)
        assert any(("event" in i and "float32" in i) for i in issues)

    def test_editing_float32_passes(
        self, gene_adata, tx_adata, cell_names
    ):
        n = len(cell_names)
        rng = np.random.default_rng(0)
        X = rng.random((n, 7), dtype=np.float32)
        X[rng.random(X.shape) < 0.3] = np.nan
        var = pd.DataFrame(
            {
                "chrom": ["chr1"] * 7,
                "pos": list(range(1000, 1007)),
                "strand": ["+"] * 7,
                "ref_base": ["A"] * 7,
                "alt_base": ["G"] * 7,
                "gene_id": ["ENSG"] * 7,
                "transcript_ids": [""] * 7,
                "region": ["CDS"] * 7,
                "coverage_min": [10] * 7,
            },
            index=[f"site_{i}" for i in range(7)],
        )
        editing = AnnData(
            X=X, obs=pd.DataFrame(index=cell_names), var=var,
            layers={
                "edited": sp.csr_matrix(np.ones((n, 7), dtype=np.int32)),
                "unedited": sp.csr_matrix(np.ones((n, 7), dtype=np.int32) * 5),
            },
        )
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata, "editing": editing}
        )
        assert ld.validate(check_var_schema=False, check_dtype=True) == []


# ---------------------------------------------------------------------------
# Combined behavior
# ---------------------------------------------------------------------------


class TestCombined:
    def test_returns_list_by_default_not_raise(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        # Default strict=False — must return without raising
        issues = ld.validate()
        assert isinstance(issues, list)

    def test_disabling_checks_returns_empty(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        assert ld.validate(check_var_schema=False, check_dtype=False) == []

    def test_strict_with_both_checks_raises_once(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ValidationError):
            ld.validate(check_var_schema=True, check_dtype=True, strict=True)


# ---------------------------------------------------------------------------
# Layer registry sanity (LAYERS_TRANSCRIPT now includes em_counts, tcc)
# ---------------------------------------------------------------------------


class TestLayerRegistry:
    def test_transcript_layers_include_em_counts_and_tcc(self):
        assert "em_counts" in LAYERS_TRANSCRIPT
        assert "tcc" in LAYERS_TRANSCRIPT

    def test_transcript_layer_can_be_attached(
        self, gene_adata, tx_adata, cell_names
    ):
        """Adding em_counts / tcc layers to mod['transcript'] is a no-op
        for validate() and the LongData accepts it."""
        n = len(cell_names)
        n_tx = tx_adata.n_vars
        tx_adata.layers["em_counts"] = sp.csr_matrix(
            np.random.default_rng(0).poisson(1, (n, n_tx)).astype(np.float32)
        )
        tx_adata.layers["tcc"] = sp.csr_matrix(
            np.random.default_rng(1).poisson(1, (n, n_tx)).astype(np.float32)
        )
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        assert "em_counts" in ld.tx.layers
        assert "tcc" in ld.tx.layers
