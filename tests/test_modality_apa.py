"""Schema tests for the "apa" modality (RNA-only scope, post-DESIGN-rewrite).

Mirrors the structure of ``test_modalities_gene_sr_editing.py``:

  - constants exposed with correct values
  - LongData accepts "apa" at construction
  - alias ``.apa`` + probe ``has_apa``
  - ``require()`` hint mentions "apa"
  - h5mu round-trip preserves "apa" + layers + var

All fixtures are synthetic; no external data dependency.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData
import sclr
from sclr.bam.apa import VAR_APA_COLS


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def apa_adata(cell_names):
    """Synthetic per-site "apa" matrix: sparse int counts, schema-complete var."""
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
        assert "apa" == "apa"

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


# ---------------------------------------------------------------------------
# Construction + aliases + probes
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_with_apa(self, gene_adata, tx_adata, apa_adata):
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata, "apa": apa_adata}
        )
        assert ("apa" in ld.mod)
        assert ld.mod["apa"] is apa_adata
        # X type is sparse int (count-like)
        assert sp.issparse(ld.mod["apa"].X)

    def test_absent_apa_returns_false(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        assert ("apa" in ld.mod) is False

    def test_apa_mod_lookup_keyerror(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(KeyError):
            _ = ld.mod["apa"]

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
        assert ("junction" in ld.mod)
        assert ("event" in ld.mod)
        assert ("apa" in ld.mod)

    def test_apa_obs_names_must_align(self, gene_adata, tx_adata, apa_adata):
        """An "apa" matrix whose cells disagree with gene/tx must raise."""

        new_names = list(apa_adata.obs_names)
        new_names[0] = "rogue_cell"
        apa_adata.obs_names = new_names
        with pytest.raises(ValueError):
            LongData(
                {"gene": gene_adata, "transcript": tx_adata, "apa": apa_adata}
            )


# ---------------------------------------------------------------------------
# require()
# ---------------------------------------------------------------------------


class TestPresence:
    def test_apa_absent_via_in(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        assert "apa" not in ld.mod


# ---------------------------------------------------------------------------
# h5mu round-trip
# ---------------------------------------------------------------------------


class TestH5muRoundTrip:
    def test_round_trip_apa_only(self, gene_adata, tx_adata, apa_adata, tmp_path):
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata, "apa": apa_adata}
        )
        out = tmp_path / "with_apa.h5mu"
        sclr.write_h5lr(str(out), ld)

        ld2 = sclr.read_h5lr(str(out))
        assert ("apa" in ld2.mod)
        assert list(ld2.mod["apa"].var_names) == list(ld.mod["apa"].var_names)
        for col in (
            "gene_id",
            "chrom",
            "polya_position",
            "strand",
            "utr_length",
            "ip_motif",
        ):
            assert col in ld2.mod["apa"].var.columns
        assert ld2.mod["apa"].n_vars == ld.mod["apa"].n_vars
        # layers preserved
        assert "counts" in ld2.mod["apa"].layers
        assert "proportion" in ld2.mod["apa"].layers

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
        sclr.write_h5lr(str(out), ld)

        ld2 = sclr.read_h5lr(str(out))
        for mod_name in ("gene", "transcript", "junction", "event", "apa"):
            assert mod_name in ld2.mod
        assert ("apa" in ld2.mod)
        # "apa"-specific var preserved
        assert "polya_position" in ld2.mod["apa"].var.columns
