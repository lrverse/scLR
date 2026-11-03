"""Tests for ``sclr.pp.compute_psi`` and ``sclr.pp.knn_impute_psi``.

Contract:

- ``compute_psi`` reads ``mod['junction']`` + ``catalog.events`` and
  writes ``mod['event']`` with X = ψ (NaN under coverage), and layers
  inclusion/exclusion.
- Without a junction modality, raises ``ValueError``.
- Without a catalog, raises ``ValueError``.
- Unknown event types raise ``ValueError``.
- Junction ids must be the catalog's intron-span ids; an exon-boundary
  keyed matrix is realigned with ``pp.harmonize_junction_ids`` first.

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

from sclr import LongData, TranscriptCatalog, pp
from tests._fixtures.planted import event_longdata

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
    """Build a cells × junctions modality from ``tx_X @ catalog.tx2junctions`` and attach it.

    For the SE fixture (no novel transcripts, every read fully spans its
    transcript's intron chain) this is mathematically equivalent to a
    sicelore-native or BAM-derived junction matrix, so it serves as a
    valid input for ``compute_psi``.
    """
    import mudata

    tx_X = ld.mod["transcript"].X if sp.issparse(ld.mod["transcript"].X) else sp.csr_matrix(ld.mod["transcript"].X)
    tx2j = ld.catalog.tx2junctions.astype(np.float32)
    JC = sp.csr_matrix(tx_X @ tx2j)
    jc_ad = AnnData(
        X=JC,
        obs=pd.DataFrame(index=ld.mod["transcript"].obs_names.copy()),
        var=ld.catalog.junctions.copy(),
    )
    with mudata.set_options(pull_on_update=False):
        ld.mod["junction"] = jc_ad
        ld.update()


@pytest.fixture
def ldata_for_psi(real_se_catalog):
    """Build a LongData on a small catalog whose two transcripts produce exactly one SE event.

    Junctions are already attached.
    """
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
        assert ("event" in ldata_for_psi.mod)
        # Our catalog yields one SE event
        assert ldata_for_psi.mod["event"].n_vars >= 1

    def test_psi_values_in_range_or_nan(self, ldata_for_psi):
        pp.compute_psi(ldata_for_psi, min_total=0)
        psi = ldata_for_psi.mod["event"].X
        finite = ~np.isnan(psi)
        assert ((psi[finite] >= 0.0) & (psi[finite] <= 1.0)).all()

    def test_events_with_identical_junctions_enter_once(self, ldata_for_psi):
        cat = ldata_for_psi.catalog
        cat.detect_events()
        events = cat.events
        cat.events = pd.concat([events, events.iloc[[0]].rename(index=lambda i: f"{i}_twin")])
        pp.compute_psi(ldata_for_psi, min_total=0)
        assert list(ldata_for_psi.mod["event"].var_names) == list(events.index)

    def test_inclusion_exclusion_layers(self, ldata_for_psi):
        pp.compute_psi(ldata_for_psi, min_total=0)
        assert "inclusion" in ldata_for_psi.mod["event"].layers
        assert "exclusion" in ldata_for_psi.mod["event"].layers

    def test_se_psi_is_transcript_proportion_not_double_counted(
        self, real_se_catalog
    ):
        # Known-truth regression for the asymmetric-event bias: the SE
        # event has TWO inclusion junctions (from the 3-exon TX_A) and ONE
        # exclusion junction (from the 2-exon TX_B). A cell with TX_A=4,
        # TX_B=8 has true inclusion proportion 4/12 = 1/3. Summing the two
        # inclusion junctions (the old bug) double-counts each TX_A read to
        # 8 and reports 8/(8+8) = 0.5; averaging over inclusion junctions
        # recovers the correct 1/3.
        n_cells = 6
        cells = [f"c_{i}" for i in range(n_cells)]
        tx_ids = list(real_se_catalog.transcripts.index)
        counts = np.zeros((n_cells, len(tx_ids)), dtype=np.float32)
        counts[:, tx_ids.index("TX_A")] = 4.0
        counts[:, tx_ids.index("TX_B")] = 8.0
        gene_ad = AnnData(
            X=sp.csr_matrix(counts.sum(axis=1, keepdims=True)),
            obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(index=["G1"]),
        )
        tx_ad = AnnData(
            X=sp.csr_matrix(counts),
            obs=pd.DataFrame(index=cells),
            var=pd.DataFrame({"gene_id": ["G1"] * len(tx_ids)}, index=tx_ids),
        )
        ld = LongData(
            {"gene": gene_ad, "transcript": tx_ad}, catalog=real_se_catalog,
        )
        _attach_synthetic_junctions(ld)
        pp.compute_psi(ld, min_total=0)

        ev = ld.mod["event"]
        etypes = ev.var["event_type"].astype(str).str.upper()
        se_cols = np.where(
            etypes.str.contains("SE") | etypes.str.contains("SKIP")
        )[0]
        se_col = int(se_cols[0]) if len(se_cols) else 0
        psi = np.asarray(ev.X)[:, se_col]
        assert np.allclose(psi, 1.0 / 3.0, atol=1e-4), (
            f"SE PSI should equal the transcript proportion 1/3; got {psi[:3]}"
        )
        # Guard against re-introducing the sum-based double-count (→ 0.5).
        assert not np.allclose(psi, 0.5, atol=1e-4)

    def test_exon_boundary_ids_need_harmonize_junction_ids(self, ldata_for_psi):
        def to_exonic_boundary(jid: str) -> str:
            chrom, rest = jid.split(":", 1)
            span, strand = rest.rsplit(":", 1)
            start, end = (int(v) for v in span.split("-", 1))
            return f"{chrom}:{start - 1}-{end + 1}:{strand}"

        catalog_ids = list(ldata_for_psi.mod["junction"].var_names)
        ldata_for_psi.mod["junction"].var_names = [
            to_exonic_boundary(j) for j in catalog_ids
        ]
        with pytest.raises(ValueError, match="harmonize_junction_ids"):
            pp.compute_psi(ldata_for_psi, min_total=0)
        pp.harmonize_junction_ids(ldata_for_psi)
        assert list(ldata_for_psi.mod["junction"].var_names) == catalog_ids
        pp.compute_psi(ldata_for_psi, min_total=0)
        assert np.isfinite(ldata_for_psi.mod["event"].X).any()

    def test_harmonize_junction_ids_requires_a_match(self, ldata_for_psi):
        with pytest.raises(ValueError, match="no junction id matched"):
            pp.harmonize_junction_ids(ldata_for_psi, start_offset=7, end_offset=7)

    def test_min_total_yields_nan_under_coverage(self, ldata_for_psi):
        pp.compute_psi(ldata_for_psi, min_total=10**6)
        assert np.isnan(ldata_for_psi.mod["event"].X).all()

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
        with pytest.raises(ValueError, match="modality 'junction' not present"):
            pp.compute_psi(ld)

    def test_no_catalog_raises(self, ldata_for_psi):
        ldata_for_psi.catalog = None
        with pytest.raises(ValueError, match=r"ldata\.catalog is required"):
            pp.compute_psi(ldata_for_psi)

    def test_unknown_event_type_raises(self, ldata_for_psi):
        with pytest.raises(ValueError, match="unknown event_types"):
            pp.compute_psi(ldata_for_psi, event_types=["NOT_A_TYPE"])

    def test_copy_true_returns_new(self, ldata_for_psi):
        out = pp.compute_psi(ldata_for_psi, min_total=0, copy=True)
        assert isinstance(out, LongData)
        assert out is not ldata_for_psi
        assert ("event" in out.mod)
        assert "event" not in ldata_for_psi.mod


# ===========================================================================
# knn_impute_psi
# ===========================================================================


class TestKnnImputePsi:
    def test_fills_nans_into_new_layer(self):
        ld = event_longdata(n_cells=120, n_events=20, seed=0)
        n_nan_before = int(np.isnan(ld.mod["event"].X).sum())
        assert n_nan_before > 0
        pp.knn_impute_psi(ld, on="event", n_neighbors=10, n_iter=3)
        imputed = ld.mod["event"].layers["psi_imputed"]
        assert np.isnan(imputed).sum() < n_nan_before
        assert ld.mod["event"].uns["psi_imputation"]["n_originally_nan"] == n_nan_before

    def test_writes_indicator_layer(self):
        """The originally-NaN indicator sits next to the imputed values.

        ``cluster_by_splicing`` feeds both to PCA.
        """
        ld = event_longdata(n_cells=80, n_events=15, seed=0)
        pp.knn_impute_psi(ld, on="event", n_neighbors=5, n_iter=2)
        ind = np.asarray(ld.mod["event"].layers["psi_observed_mask"])
        assert ind.shape == ld.mod["event"].X.shape
        np.testing.assert_array_equal(ind.astype(bool), np.isnan(np.asarray(ld.mod["event"].X)))

    def test_x_is_left_intact(self):
        ld = event_longdata(n_cells=80, n_events=15, seed=0)
        X_before = ld.mod["event"].X.copy()
        pp.knn_impute_psi(ld, on="event", n_neighbors=8, n_iter=2)
        np.testing.assert_array_equal(np.isnan(X_before), np.isnan(ld.mod["event"].X))
