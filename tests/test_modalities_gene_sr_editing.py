"""Schema tests for the v0.1.0b1 additions: gene_sr + editing.

We verify:
  - constants exposed with correct values
  - LongData accepts both modalities at construction
  - aliases (.gene_sr, .editing) and probes (has_gene_sr, has_editing)
  - require() hints mention the new modalities
  - h5mu round-trip preserves them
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
    EDITING,
    GENE_SR,
    OPTIONAL_MODALITIES,
    VAR_EDITING_COLS,
    VAR_GENE_SR_COLS,
)
from sclr._exceptions import ModalityMissingError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def gene_sr_adata(cell_names):
    """Synthetic short-read gene matrix with overlapping-but-distinct feature set."""
    rng = np.random.default_rng(123)
    n_cells = len(cell_names)
    n_sr_genes = 75
    X = sp.csr_matrix(rng.poisson(3, size=(n_cells, n_sr_genes)).astype(np.float32))
    var = pd.DataFrame(
        {
            "gene_name": [f"SR_GENE_{i}" for i in range(n_sr_genes)],
            "biotype": "protein_coding",
            "chrom": rng.choice(["chr1", "chr2"], n_sr_genes),
            "platform": "Illumina-Visium",
        },
        index=[f"ENSG{n:08d}" for n in range(n_sr_genes)],
    )
    return AnnData(X=X, obs=pd.DataFrame(index=cell_names), var=var)


@pytest.fixture
def editing_adata(cell_names):
    """Synthetic per-site editing modality with dense NaN-bearing ratio matrix."""
    rng = np.random.default_rng(124)
    n_cells = len(cell_names)
    n_sites = 40
    # Editing ratio in [0,1] with ~25% NaN (uncovered) cells per site
    psi = rng.uniform(0, 1, size=(n_cells, n_sites)).astype(np.float32)
    psi[rng.random(psi.shape) < 0.25] = np.nan
    edited = sp.csr_matrix(rng.poisson(2, size=(n_cells, n_sites)).astype(np.int32))
    unedited = sp.csr_matrix(rng.poisson(5, size=(n_cells, n_sites)).astype(np.int32))
    var = pd.DataFrame(
        {
            "chrom": rng.choice(["chr1", "chr2", "chr3"], n_sites),
            "pos": rng.integers(1000, 999999, n_sites).astype(int),
            "strand": rng.choice(["+", "-"], n_sites),
            "ref_base": "A",
            "alt_base": "G",
            "gene_id": [f"ENSG{n:08d}" for n in rng.integers(0, 100, n_sites)],
            "transcript_ids": "",
            "region": rng.choice(["CDS", "UTR3", "UTR5", "intron"], n_sites),
            "coverage_min": rng.integers(5, 100, n_sites),
        },
        index=[
            f"chr{rng.integers(1, 4)}:{rng.integers(1000, 999999)}:+:A>G"
            for _ in range(n_sites)
        ],
    )
    return AnnData(
        X=psi,
        obs=pd.DataFrame(index=cell_names),
        var=var,
        layers={"edited": edited, "unedited": unedited},
    )


# ---------------------------------------------------------------------------
# Constants surface
# ---------------------------------------------------------------------------


class TestConstants:
    def test_values(self):
        assert GENE_SR == "gene_sr"
        assert EDITING == "editing"

    def test_in_optional_set(self):
        assert GENE_SR in OPTIONAL_MODALITIES
        assert EDITING in OPTIONAL_MODALITIES

    def test_in_all_set(self):
        assert GENE_SR in ALL_MODALITIES
        assert EDITING in ALL_MODALITIES

    def test_var_col_registries_are_tuples(self):
        assert isinstance(VAR_GENE_SR_COLS, tuple) and len(VAR_GENE_SR_COLS) > 0
        assert isinstance(VAR_EDITING_COLS, tuple) and len(VAR_EDITING_COLS) > 0


# ---------------------------------------------------------------------------
# Construction + aliases + probes
# ---------------------------------------------------------------------------


class TestConstructionWithNewMods:
    def test_with_gene_sr(self, gene_adata, tx_adata, gene_sr_adata):
        ld = LongData({
            "gene": gene_adata,
            "transcript": tx_adata,
            "gene_sr": gene_sr_adata,
        })
        assert ld.has_gene_sr
        assert not ld.has_editing
        assert ld.gene_sr is gene_sr_adata
        # gene_sr feature set differs from gene
        assert set(ld.gene_sr.var_names) != set(ld.gene.var_names)

    def test_with_editing(self, gene_adata, tx_adata, editing_adata):
        ld = LongData({
            "gene": gene_adata,
            "transcript": tx_adata,
            "editing": editing_adata,
        })
        assert ld.has_editing
        assert not ld.has_gene_sr
        assert ld.editing is editing_adata
        # X is dense float32 with NaN
        x = ld.editing.X
        assert x.dtype == np.float32
        assert np.isnan(x).any()

    def test_with_both_plus_junction_event(
        self, gene_adata, tx_adata, jc_adata, event_adata, gene_sr_adata, editing_adata,
    ):
        # All five optionals + both requireds
        ld = LongData({
            "gene": gene_adata,
            "transcript": tx_adata,
            "junction": jc_adata,
            "event": event_adata,
            "gene_sr": gene_sr_adata,
            "editing": editing_adata,
        })
        assert ld.has_junctions
        assert ld.has_events
        assert ld.has_gene_sr
        assert ld.has_editing
        assert ld.n_obs == gene_adata.n_obs


# ---------------------------------------------------------------------------
# Missing-modality semantics
# ---------------------------------------------------------------------------


class TestAbsent:
    def test_gene_sr_absent_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ModalityMissingError, match="gene_sr"):
            _ = ld.gene_sr

    def test_editing_absent_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ModalityMissingError, match="editing"):
            _ = ld.editing

    def test_require_hint_for_gene_sr(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ModalityMissingError) as exc:
            ld.require("gene_sr", _caller="tl.integrate_short_long")
        msg = str(exc.value)
        # Hint must explain how to provide it
        assert "harmonize_barcodes" in msg or "mod['gene_sr']" in msg

    def test_require_hint_for_editing(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ModalityMissingError) as exc:
            ld.require("editing")
        msg = str(exc.value)
        assert "editing" in msg


# ---------------------------------------------------------------------------
# h5mu round-trip
# ---------------------------------------------------------------------------


class TestH5muRoundTrip:
    def test_round_trip_all_five(
        self,
        gene_adata, tx_adata, jc_adata, event_adata,
        gene_sr_adata, editing_adata,
        tmp_path,
    ):
        ld = LongData({
            "gene": gene_adata,
            "transcript": tx_adata,
            "junction": jc_adata,
            "event": event_adata,
            "gene_sr": gene_sr_adata,
            "editing": editing_adata,
        })
        out = tmp_path / "all_five.h5mu"
        ld.write_h5mu(str(out))
        ld2 = LongData.read_h5mu(str(out))
        assert ld2.has_gene_sr
        assert ld2.has_editing
        # SR feature set preserved
        assert list(ld2.gene_sr.var_names) == list(ld.gene_sr.var_names)
        # Editing NaN pattern preserved
        nan_before = np.isnan(np.asarray(ld.editing.X)).sum()
        nan_after = np.isnan(np.asarray(ld2.editing.X)).sum()
        assert nan_before == nan_after
        # edited / unedited count layers survived
        assert "edited" in ld2.editing.layers
        assert "unedited" in ld2.editing.layers
