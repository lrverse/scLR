"""Fail-fast explicit-prerequisite contracts across ``sclr``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog

from sclr import bam, ext, pl, pp, tl
from sclr._resolvers import read_uns_payload, require_layer
from tests._fixtures.builders import make_ldata


def _mini_catalog(*, detect: bool = False) -> TranscriptCatalog:
    genes = pd.DataFrame(
        {"name": ["G1"], "chrom": ["chr1"], "start": [100], "end": [1000], "strand": ["+"]},
        index=pd.Index(["G1"], name="gene_id"),
    )
    transcripts = pd.DataFrame(
        {"gene_id": ["G1", "G1"], "chrom": ["chr1", "chr1"], "start": [100, 100],
         "end": [1000, 1000], "strand": ["+", "+"]},
        index=pd.Index(["T1", "T2"], name="tx_id"),
    )
    exons = pd.DataFrame(
        {
            "tx_id": ["T1", "T1", "T1", "T2", "T2"],
            "exon_number": [1, 2, 3, 1, 2],
            "start": [100, 400, 800, 100, 800],
            "end": [200, 500, 1000, 200, 1000],
        }
    )
    junctions = pd.DataFrame(
        [
            {"jid": "chr1:201-399:+", "chrom": "chr1", "start": 201, "end": 399, "strand": "+",
             "motif": "GT-AG", "canonical": True, "novel": False, "gene_id": "G1",
             "gene_ids_all": ["G1"], "donor_site": 201, "acceptor_site": 399},
            {"jid": "chr1:501-799:+", "chrom": "chr1", "start": 501, "end": 799, "strand": "+",
             "motif": "GT-AG", "canonical": True, "novel": False, "gene_id": "G1",
             "gene_ids_all": ["G1"], "donor_site": 501, "acceptor_site": 799},
            {"jid": "chr1:201-799:+", "chrom": "chr1", "start": 201, "end": 799, "strand": "+",
             "motif": "GT-AG", "canonical": True, "novel": False, "gene_id": "G1",
             "gene_ids_all": ["G1"], "donor_site": 201, "acceptor_site": 799},
        ],
    ).set_index("jid")
    tx2j = sp.csr_matrix(np.array([[1, 1, 0], [0, 0, 1]], dtype=bool))
    cat = TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons,
        junctions=junctions, tx2junctions=tx2j,
    )
    if detect:
        cat.detect_events()
    return cat


class TestResolvers:
    def test_require_layer_none_returns_x(self):
        ad = AnnData(X=np.eye(3, dtype=np.float32))
        assert require_layer(ad, None) is ad.X

    def test_require_layer_returns_layer_when_present(self):
        ad = AnnData(X=np.eye(3, dtype=np.float32), layers={"proportion": np.ones((3, 3))})
        np.testing.assert_array_equal(require_layer(ad, "proportion"), np.ones((3, 3)))

    def test_require_layer_missing_names_modality_layers_and_producer(self):
        ad = AnnData(X=np.eye(3, dtype=np.float32), layers={"counts": np.eye(3)})
        with pytest.raises(ValueError, match=r"mod\['transcript'\]\.layers\['proportion'\].*counts.*normalize_proportion"):
            require_layer(
                ad, "proportion", modality="transcript", producer="sclr.pp.normalize_proportion",
            )

    def test_read_uns_payload_names_producer(self):
        ld = make_ldata(4, {"G1": 2}, seed=0)
        with pytest.raises(ValueError, match=r"sclr\.tl\.dtu"):
            read_uns_payload(ld, "dtu", producer="sclr.tl.dtu")


class TestNoImplicitAutoCompute:
    def test_compute_psi_fails_fast_without_detect_events(self):
        cat = _mini_catalog(detect=False)
        assert cat.events is None
        cells = ["c0", "c1", "c2"]
        gene = AnnData(X=sp.csr_matrix(np.ones((3, 1), dtype=np.float32)),
                       obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=["G1"]))
        tx = AnnData(X=sp.csr_matrix(np.ones((3, 2), dtype=np.float32)),
                     obs=pd.DataFrame(index=cells),
                     var=pd.DataFrame({"gene_id": ["G1", "G1"]}, index=["T1", "T2"]))
        jc = AnnData(X=sp.csr_matrix(np.ones((3, len(cat.junctions)), dtype=np.float32)),
                     obs=pd.DataFrame(index=cells), var=cat.junctions.copy())
        ld = LongData({"gene": gene, "transcript": tx, "junction": jc}, catalog=cat)

        with pytest.raises(ValueError, match="detect_events"):
            pp.compute_psi(ld, min_total=0)
        assert ld.catalog.events is None
        assert "event" not in ld.mod

    def test_proportion_plots_require_proportion_layer(self):
        ld = make_ldata(8, {"G1": 4, "G2": 2}, seed=0)
        ld.mod["gene"].obs["cluster"] = ["A"] * 4 + ["B"] * 4
        ld.mod["gene"].obsm["spatial"] = np.random.default_rng(0).uniform(0, 10, (8, 2))
        pp.mirror_obsm(ld, "spatial")

        with pytest.raises(ValueError, match="normalize_proportion"):
            pl.isoform_heatmap_percell(ld, "G1", groupby="cluster", normalize="psi", show=False)
        with pytest.raises(ValueError, match="normalize_proportion"):
            pl.spatial_isoform(ld, "G1", normalize="psi", show=False)
        with pytest.raises(ValueError, match="normalize_proportion"):
            pl.spatial_isoform_pie(ld, "G1", show=False)

    def test_isoform_heatmap_percell_preserves_full_gene_proportion_when_top_n_caps(self):
        # 3 isoforms with counts (6, 2, 2) -> true proportions (0.6, 0.2, 0.2).
        # With top_n=2, top 2 should stay 0.6 and 0.2 (sum 0.8), NOT re-inflated to (0.75, 0.25).
        cells = ["c0", "c1", "c2", "c3"]
        gene = AnnData(X=sp.csr_matrix(np.full((4, 1), 10.0, dtype=np.float32)),
                       obs=pd.DataFrame({"cluster": ["A", "A", "B", "B"]}, index=cells),
                       var=pd.DataFrame(index=["G1"]))
        tx_x = np.array([[6, 2, 2], [6, 2, 2], [6, 2, 2], [0, 0, 0]], dtype=np.float32)
        tx = AnnData(X=sp.csr_matrix(tx_x), obs=pd.DataFrame(index=cells),
                     var=pd.DataFrame({"gene_id": ["G1", "G1", "G1"]}, index=["T1", "T2", "T3"]))
        ld = LongData({"gene": gene, "transcript": tx})
        pp.normalize_proportion(ld)
        p = ld.mod["transcript"].layers["proportion"].toarray()
        np.testing.assert_allclose(p[0, :2], [0.6, 0.2], atol=1e-6)
        fig = pl.isoform_heatmap_percell(ld, "G1", groupby="cluster", top_n=2, normalize="psi", show=False)
        vals = []
        for ax in fig.axes:
            for col in ax.collections:
                arr = col.get_array()
                if arr is not None:
                    a = np.asarray(arr, dtype=float).ravel()
                    vals.append(a[np.isfinite(a)])
            for im in ax.images:
                a = np.asarray(im.get_array(), dtype=float).ravel()
                vals.append(a[np.isfinite(a)])
        # Find the heatmap array (has 6 finite entries: 3 detected cells × 2 isoforms)
        heat_vals = next(v for v in vals if v.size == 6)
        assert np.allclose(np.sort(np.unique(np.round(heat_vals, 4))), [0.2, 0.6], atol=1e-4)


class TestFailLateNoPartialMutation:
    def test_nascent_mature_fails_before_bam_or_mutation_when_gene_id_missing(self):
        cat = _mini_catalog(detect=False)
        cells = ["c0", "c1"]
        gene = AnnData(X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
                       obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=["G1"]))
        tx = AnnData(X=sp.csr_matrix(np.ones((2, 2), dtype=np.float32)),
                     obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=["T1", "T2"]))
        ld = LongData({"gene": gene, "transcript": tx}, catalog=cat)
        with pytest.raises(ValueError, match="gene_id"):
            bam.classify_nascent_mature(ld, aggregate_to_gene=True)
        assert "unspliced" not in ld.mod["transcript"].layers
        assert "nascent_mature_metrics" not in ld.uns

    def test_joint_embedding_fails_before_mutating_when_gene_missing(self):
        ld = make_ldata(10, {"G1": 3, "G2": 3}, seed=0)
        ld.mod["tx2"] = ld.mod["transcript"].copy()
        del ld.mod["gene"]
        with pytest.raises(ValueError, match="modality 'gene' not present"):
            tl.joint_embedding(ld, modalities=["transcript", "tx2"], n_components=2)
        assert "X_joint" not in ld.obsm
        assert "X_joint" not in ld.uns

    def test_isoform_diversity_fails_before_writing_layers_on_bad_groupby(self):
        ld = make_ldata(8, {"G1": 3, "G2": 2}, seed=0)
        ld.mod["gene"].obs["one_group"] = "A"
        with pytest.raises(ValueError, match="≥2 groups"):
            tl.isoform_diversity(ld, groupby="one_group")
        assert "isoform_entropy" not in ld.mod["gene"].layers
        assert "isoform_entropy_mean" not in ld.mod["gene"].obs.columns

    def test_export_ucsc_fails_fast_without_mkdir_and_skips_bam_for_bed_only(self, tmp_path):
        ld = make_ldata(4, {"G1": 2}, seed=0)
        out_missing = tmp_path / "should_not_exist"
        with pytest.raises(ValueError, match="catalog"):
            ext.export_ucsc(ld, out_missing, formats=("bed",))
        assert not out_missing.exists()

        # Bed-only succeeds without any registered BAMs
        cat = _mini_catalog(detect=False)
        ld_cat = LongData(
            {
                "gene": AnnData(X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
                                obs=pd.DataFrame(index=["c0", "c1"]), var=pd.DataFrame(index=["G1"])),
                "transcript": AnnData(X=sp.csr_matrix(np.ones((2, 2), dtype=np.float32)),
                                      obs=pd.DataFrame(index=["c0", "c1"]),
                                      var=pd.DataFrame({"gene_id": ["G1", "G1"]}, index=["T1", "T2"])),
            },
            catalog=cat,
        )
        out_bed = tmp_path / "bed_only"
        written = ext.export_ucsc(ld_cat, out_bed, formats=("bed",))
        assert "transcripts" in written
        assert written["transcripts"][0].exists()

    def test_scisox_bridge_fails_before_mkdir_or_writing_counts(self, tmp_path):
        ld = make_ldata(4, {"G1": 2}, seed=0)
        out_dir = tmp_path / "no_partial"
        with pytest.raises(KeyError):
            ext.scisox_bridge(ld, out_dir, obs_cols=["no_such_col"])
        assert not out_dir.exists()


class TestProducerHintsAndCatalogGuards:
    def test_collect_read_event_matrix_missing_catalog_raises_value_error(self):
        ld = make_ldata(4, {"G1": 2}, seed=0)
        with pytest.raises(ValueError, match="catalog"):
            bam.collect_read_event_matrix(ld, "G1", ["E1"], payload_params={})

    def test_downstream_producer_hints(self):
        ld = make_ldata(6, {"G1": 2, "G2": 2}, seed=0)
        ld.mod["gene"].obs["cluster"] = ["A"] * 3 + ["B"] * 3
        with pytest.raises(ValueError, match=r"sclr\.tl\.dtu"):
            pl.dtu_volcano(ld, show=False)
        with pytest.raises(ValueError, match=r"sclr\.pp\.normalize_proportion"):
            tl.switch(ld, along="cluster")
        with pytest.raises(ValueError, match=r"sclr\.pp\.utr3_length_matrix"):
            tl.differential_utr3_length(ld, groupby="cluster")
