"""Schema tests for the APA modality (RNA-only scope, post-DESIGN-rewrite).

Mirrors the structure of ``test_modalities_gene_sr_editing.py``:

  - constants exposed with correct values
  - LongData accepts APA at construction
  - alias ``.apa`` + probe ``has_apa``
  - ``require()`` hint mentions APA
  - h5mu round-trip preserves APA + layers + var

All fixtures are synthetic; no external data dependency.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData
from sclr._constants import (
    ALL_MODALITIES,
    APA,
    LAYERS_APA,
    OPTIONAL_MODALITIES,
    VAR_APA_COLS,
)
from sclr._exceptions import ModalityMissingError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def apa_adata(cell_names):
    """Synthetic per-site APA matrix: sparse int counts, schema-complete var."""
    rng = np.random.default_rng(125)
    n_cells = len(cell_names)
    n_sites = 60
    X = sp.csr_matrix(rng.poisson(0.7, size=(n_cells, n_sites)).astype(np.int32))
    var = pd.DataFrame(
        {
            "gene_id": [f"ENSG{n:08d}" for n in rng.integers(0, 100, n_sites)],
            "chrom": rng.choice(["chr1", "chr2", "chr3"], n_sites),
            "polya_position": rng.integers(1000, 999999, n_sites).astype(int),
            "strand": rng.choice(["+", "-"], n_sites),
            "utr_length": rng.integers(50, 5000, n_sites).astype(int),
            "ip_motif": rng.choice([True, False], n_sites),
        },
        index=[f"apa_site_{i:04d}" for i in range(n_sites)],
    )
    layers = {
        "counts": X.copy(),
        "proportion": sp.csr_matrix(
            rng.random((n_cells, n_sites), dtype=np.float32)
        ),
    }
    return AnnData(
        X=X, obs=pd.DataFrame(index=cell_names), var=var, layers=layers
    )


# ---------------------------------------------------------------------------
# Constants surface
# ---------------------------------------------------------------------------


class TestConstants:
    def test_value(self):
        assert APA == "apa"

    def test_in_optional_set(self):
        assert APA in OPTIONAL_MODALITIES

    def test_in_all_set(self):
        assert APA in ALL_MODALITIES

    def test_var_cols(self):
        assert isinstance(VAR_APA_COLS, tuple) and len(VAR_APA_COLS) > 0
        for col in (
            "gene_id",
            "chrom",
            "polya_position",
            "strand",
            "utr_length",
            "ip_motif",
        ):
            assert col in VAR_APA_COLS

    def test_layers_include_counts_and_proportion(self):
        assert isinstance(LAYERS_APA, tuple)
        assert "counts" in LAYERS_APA
        assert "proportion" in LAYERS_APA


# ---------------------------------------------------------------------------
# Construction + aliases + probes
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_with_apa(self, gene_adata, tx_adata, apa_adata):
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata, "apa": apa_adata}
        )
        assert ld.has_apa
        assert ld.apa is apa_adata
        # X type is sparse int (count-like)
        assert sp.issparse(ld.apa.X)

    def test_absent_apa_returns_false(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        assert ld.has_apa is False

    def test_apa_alias_when_absent_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ModalityMissingError, match="apa"):
            _ = ld.apa

    def test_apa_alongside_all_optional(
        self,
        gene_adata,
        tx_adata,
        jc_adata,
        event_adata,
        apa_adata,
    ):
        """All 5 RNA-level optional modalities coexist (gene_sr is in a
        sibling test file; here we exercise the four that share conftest)."""
        ld = LongData(
            {
                "gene": gene_adata,
                "transcript": tx_adata,
                "junction": jc_adata,
                "event": event_adata,
                "apa": apa_adata,
            }
        )
        assert ld.has_junctions
        assert ld.has_events
        assert ld.has_apa

    def test_apa_obs_names_must_align(self, gene_adata, tx_adata, apa_adata):
        """An APA matrix whose cells disagree with gene/tx must raise."""
        from sclr._exceptions import CellAlignmentError

        new_names = list(apa_adata.obs_names)
        new_names[0] = "rogue_cell"
        apa_adata.obs_names = new_names
        with pytest.raises(CellAlignmentError):
            LongData(
                {"gene": gene_adata, "transcript": tx_adata, "apa": apa_adata}
            )


# ---------------------------------------------------------------------------
# require()
# ---------------------------------------------------------------------------


class TestRequire:
    def test_require_apa_hint(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ModalityMissingError) as exc:
            ld.require("apa", _caller="tl.apa_test")
        msg = str(exc.value)
        assert "apa" in msg
        assert "tl.apa_test" in msg
        # Hint should mention the reader OR direct attachment route
        assert ("read_scalpel" in msg) or ("mod['apa']" in msg)


# ---------------------------------------------------------------------------
# h5mu round-trip
# ---------------------------------------------------------------------------


class TestH5muRoundTrip:
    def test_round_trip_apa_only(self, gene_adata, tx_adata, apa_adata, tmp_path):
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata, "apa": apa_adata}
        )
        out = tmp_path / "with_apa.h5mu"
        ld.write_h5mu(str(out))

        ld2 = LongData.read_h5mu(str(out))
        assert ld2.has_apa
        assert list(ld2.apa.var_names) == list(ld.apa.var_names)
        for col in (
            "gene_id",
            "chrom",
            "polya_position",
            "strand",
            "utr_length",
            "ip_motif",
        ):
            assert col in ld2.apa.var.columns
        assert ld2.apa.n_vars == ld.apa.n_vars
        # layers preserved
        assert "counts" in ld2.apa.layers
        assert "proportion" in ld2.apa.layers

    def test_round_trip_apa_plus_others(
        self,
        gene_adata,
        tx_adata,
        jc_adata,
        event_adata,
        apa_adata,
        tmp_path,
    ):
        ld = LongData(
            {
                "gene": gene_adata,
                "transcript": tx_adata,
                "junction": jc_adata,
                "event": event_adata,
                "apa": apa_adata,
            }
        )
        out = tmp_path / "five.h5mu"
        ld.write_h5mu(str(out))

        ld2 = LongData.read_h5mu(str(out))
        for mod_name in ("gene", "transcript", "junction", "event", "apa"):
            assert mod_name in ld2.mod
        assert ld2.has_apa
        # APA-specific var preserved
        assert "polya_position" in ld2.apa.var.columns
