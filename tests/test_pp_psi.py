"""Tests for ``sclr.pp.compute_psi``.

Contract:

- ``compute_psi`` reads ``mod['junction']`` + ``catalog.events`` and
  writes ``mod['event']`` with X = ψ (NaN under coverage), and layers
  inclusion/exclusion.
- Without a junction modality, raises ``ModalityMissingError``.
- Without a catalog, raises ``CatalogError``.
- Unknown event types raise ``ValidationError``.
- ``junction_id_convention='auto'`` picks between intronic and
  exonic-boundary coordinates by overlap with the events table.

Junction modalities in this file are built directly from
``tx_counts @ catalog.tx2junctions`` and attached via
``ld.mod['junction'] = adata``. This stands in for a sicelore-native
or :func:`sclr.bam.derive_junction_matrix`-built matrix; the math is
identical for a fixture where every transcript read trivially spans
all of its junctions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

import sclr.pp as pp
from sclr import LongData, TranscriptCatalog
from sclr._constants import JUNCTION
from sclr._exceptions import CatalogError, ModalityMissingError, ValidationError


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
    cat.detect_events()
    return cat


def _attach_synthetic_junctions(ld: LongData) -> None:
    """Build a cells × junctions modality from ``tx_X @ catalog.tx2junctions``
    and attach it directly.

    For the SE fixture (no novel transcripts, every read fully spans its
    transcript's intron chain) this is mathematically equivalent to a
    sicelore-native or BAM-derived junction matrix, so it serves as a
    valid input for ``compute_psi``.
    """
    import mudata

    tx_X = ld.tx.X if sp.issparse(ld.tx.X) else sp.csr_matrix(ld.tx.X)
    tx2j = ld.catalog.tx2junctions.astype(np.float32)
    JC = sp.csr_matrix(tx_X @ tx2j)
    jc_ad = AnnData(
        X=JC,
        obs=pd.DataFrame(index=ld.tx.obs_names.copy()),
        var=ld.catalog.junctions.copy(),
    )
    with mudata.set_options(pull_on_update=False):
        ld.mod[JUNCTION] = jc_ad
        ld.update()


@pytest.fixture
def ldata_for_psi(real_se_catalog):
    """LongData wired to a small catalog whose two transcripts produce
    exactly one SE event, with junctions already attached."""
    n_cells = 20
    cell_names = [f"c_{i}" for i in range(n_cells)]
    tx_ids = list(real_se_catalog.transcripts.index)
    gene_X = sp.csr_matrix(
        np.random.default_rng(0).poisson(5, size=(n_cells, 1)).astype(np.float32)
    )
    gene_ad = AnnData(
        X=gene_X,
        obs=pd.DataFrame(index=cell_names),
        var=pd.DataFrame(index=["G1"]),
    )
    tx_X = sp.csr_matrix(
        np.random.default_rng(1).poisson(3, size=(n_cells, len(tx_ids))).astype(np.float32)
    )
    tx_ad = AnnData(
        X=tx_X,
        obs=pd.DataFrame(index=cell_names),
        var=pd.DataFrame({"gene_id": ["G1"] * len(tx_ids)}, index=tx_ids),
    )
    ld = LongData(
        {"gene": gene_ad, "transcript": tx_ad},
        catalog=real_se_catalog,
    )
    _attach_synthetic_junctions(ld)
    return ld


# ===========================================================================
# compute_psi
# ===========================================================================


class TestComputePsi:
    def test_creates_event_modality(self, ldata_for_psi):
        pp.compute_psi(ldata_for_psi, min_total=0)
        assert ldata_for_psi.has_events
        # Our catalog yields one SE event
        assert ldata_for_psi.event.n_vars >= 1

    def test_psi_values_in_range_or_nan(self, ldata_for_psi):
        pp.compute_psi(ldata_for_psi, min_total=0)
        psi = ldata_for_psi.event.X
        finite = ~np.isnan(psi)
        assert ((psi[finite] >= 0.0) & (psi[finite] <= 1.0)).all()

    def test_inclusion_exclusion_layers(self, ldata_for_psi):
        pp.compute_psi(ldata_for_psi, min_total=0)
        assert "inclusion" in ldata_for_psi.event.layers
        assert "exclusion" in ldata_for_psi.event.layers

    def test_auto_detects_exonic_boundary_junction_ids(self, ldata_for_psi):
        def to_exonic_boundary(jid: str) -> str:
            chrom, rest = jid.split(":", 1)
            span, strand = rest.rsplit(":", 1)
            start, end = (int(v) for v in span.split("-", 1))
            return f"{chrom}:{start - 1}-{end + 1}:{strand}"

        ldata_for_psi.jc.var_names = [
            to_exonic_boundary(j) for j in ldata_for_psi.jc.var_names
        ]
        pp.compute_psi(ldata_for_psi, min_total=0)
        assert (
            ldata_for_psi.event.uns["psi_params"]["junction_id_convention"]
            == "exonic_boundary"
        )
        assert np.isfinite(ldata_for_psi.event.X).any()

    def test_min_total_yields_nan_under_coverage(self, ldata_for_psi):
        pp.compute_psi(ldata_for_psi, min_total=10**6)
        assert np.isnan(ldata_for_psi.event.X).all()

    def test_no_junction_modality_raises(self, real_se_catalog):
        n_cells = 5
        cells = [f"c_{i}" for i in range(n_cells)]
        tx_ids = list(real_se_catalog.transcripts.index)
        gene_ad = AnnData(
            X=sp.csr_matrix(np.zeros((n_cells, 1), dtype=np.float32)),
            obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(index=["G1"]),
        )
        tx_ad = AnnData(
            X=sp.csr_matrix(np.zeros((n_cells, len(tx_ids)), dtype=np.float32)),
            obs=pd.DataFrame(index=cells),
            var=pd.DataFrame({"gene_id": ["G1"] * len(tx_ids)}, index=tx_ids),
        )
        ld = LongData(
            {"gene": gene_ad, "transcript": tx_ad}, catalog=real_se_catalog,
        )
        with pytest.raises(ModalityMissingError):
            pp.compute_psi(ld)

    def test_no_catalog_raises(self, ldata_for_psi):
        del ldata_for_psi.uns["catalog"]
        with pytest.raises(CatalogError):
            pp.compute_psi(ldata_for_psi)

    def test_unknown_event_type_raises(self, ldata_for_psi):
        with pytest.raises(ValidationError, match="unknown event_types"):
            pp.compute_psi(ldata_for_psi, event_types=["NOT_A_TYPE"])

    def test_copy_true_returns_new(self, ldata_for_psi):
        out = pp.compute_psi(ldata_for_psi, min_total=0, copy=True)
        assert isinstance(out, LongData) and out is not ldata_for_psi
        assert out.has_events and not ldata_for_psi.has_events
