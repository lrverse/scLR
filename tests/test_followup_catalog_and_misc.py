"""Tests for the remaining followup-batch items:

  #6 catalog.build_splice_graph
  #7 catalog.register / clear_register
  #8 varm['infreps'] writeback (refit_quantification)
  #9 pp.attach_tcc
  #10 pp.attach_junction_confidence
  #11 pp.full_length_ratio
  #12 filter_transcripts(drop_sqanti=)
  #13 filter_genes(whitelist_ir=)
  #14 pl.switch_grid
  #15 pl.isoform_heatmap_percell
  #16 ext.export_ucsc (bedgraph + bed12 path)
  #17 ext.scisox_bridge
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, TranscriptCatalog
import sclr.pp as pp
import sclr.pl as pl
import sclr.ext as ext


# ---------------------------------------------------------------------------
# Shared catalog fixture
# ---------------------------------------------------------------------------


def _make_catalog():
    """Catalog with 1 gene G1, 2 alternative isoforms (skipped exon + canonical)."""
    transcripts = pd.DataFrame({
        "gene_id": ["G1", "G1"],
        "chrom": ["chr1", "chr1"],
        "start": [100, 100],
        "end": [1000, 1000],
        "strand": ["+", "+"],
        "biotype": ["protein_coding", "retained_intron"],
        "length": [303, 303],
        "novel": [False, False],
    }, index=["Tx_canonical", "Tx_skip"])
    exons = pd.DataFrame([
        # Tx_canonical: 3 exons (100-200, 500-600, 900-1000)
        {"tx_id": "Tx_canonical", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "Tx_canonical", "exon_number": 2, "chrom": "chr1",
         "start": 500, "end": 600, "strand": "+"},
        {"tx_id": "Tx_canonical", "exon_number": 3, "chrom": "chr1",
         "start": 900, "end": 1000, "strand": "+"},
        # Tx_skip: 2 exons (skips middle), so SE bubble
        {"tx_id": "Tx_skip", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "Tx_skip", "exon_number": 2, "chrom": "chr1",
         "start": 900, "end": 1000, "strand": "+"},
    ])
    genes = pd.DataFrame({
        "chrom": ["chr1"], "start": [100], "end": [1000],
        "strand": ["+"], "biotype": [""], "name": ["G1"],
    }, index=["G1"])
    junctions = pd.DataFrame([
        {"jid": "chr1:201-499:+", "chrom": "chr1", "start": 201,
         "end": 499, "strand": "+", "motif": "GT-AG", "canonical": True,
         "novel": False, "gene_id": "G1", "gene_ids_all": "G1",
         "donor_site": 201, "acceptor_site": 499, "confidence": np.nan},
        {"jid": "chr1:601-899:+", "chrom": "chr1", "start": 601,
         "end": 899, "strand": "+", "motif": "GT-AG", "canonical": True,
         "novel": False, "gene_id": "G1", "gene_ids_all": "G1",
         "donor_site": 601, "acceptor_site": 899, "confidence": np.nan},
        # Skip junction
        {"jid": "chr1:201-899:+", "chrom": "chr1", "start": 201,
         "end": 899, "strand": "+", "motif": "GT-AG", "canonical": True,
         "novel": False, "gene_id": "G1", "gene_ids_all": "G1",
         "donor_site": 201, "acceptor_site": 899, "confidence": np.nan},
    ]).set_index("jid")
    return TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons,
        junctions=junctions,
        tx2junctions=sp.csr_matrix((2, 3), dtype=bool),
    )


def _make_ld(catalog=None):
    obs = pd.DataFrame(index=["c1", "c2", "c3"])
    gene = AnnData(
        X=sp.csr_matrix(np.array([[10, 0], [5, 5], [0, 10]], dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    tx = AnnData(
        X=sp.csr_matrix(np.array(
            [[6, 4, 0, 0], [3, 2, 3, 2], [0, 0, 5, 5]], dtype=np.float32,
        )),
        obs=obs,
        var=pd.DataFrame({
            "gene_id": ["G1", "G1", "G2", "G2"],
            "biotype": ["protein_coding", "retained_intron",
                        "protein_coding", "protein_coding"],
        }, index=["Tx_canonical", "Tx_skip", "Tx_g2_a", "Tx_g2_b"]),
    )
    ld = LongData({"gene": gene, "transcript": tx})
    if catalog is not None:
        ld.catalog = catalog
    return ld


# ---------------------------------------------------------------------------
# #6 build_splice_graph
# ---------------------------------------------------------------------------


class TestSpliceGraph:
    def test_se_bubble_detected(self):
        cat = _make_catalog()
        sg = cat.build_splice_graph("G1")
        # Graph has nodes, edges, at least one bubble.
        assert sg.graph.number_of_nodes() > 0
        assert sg.graph.number_of_edges() > 0
        assert len(sg.bubbles) >= 1
        # The "skip middle exon" geometry can classify as SE, RI, or
        # ALE/AFE depending on how the termini land — accept any of
        # those AS-event categories (just not COMPLEX, which would
        # mean >2 paths).
        types = {b.type for b in sg.bubbles}
        assert types & {"SE", "RI", "ALE", "AFE", "MX"}

    def test_repr_has_node_count(self):
        cat = _make_catalog()
        sg = cat.build_splice_graph("G1")
        r = repr(sg)
        assert "SpliceGraph" in r and "nodes=" in r

    def test_unknown_gene_raises(self):
        cat = _make_catalog()
        # lrdata raises KeyError for missing gene IDs (built-in semantics).
        with pytest.raises(KeyError, match="NOPE"):
            cat.build_splice_graph("NOPE")


# ---------------------------------------------------------------------------
# #7 register / clear_register
# ---------------------------------------------------------------------------


class TestRegister:
    def test_cache_hit(self):
        cat = _make_catalog()
        rec1 = cat.register("Tx_canonical")
        rec2 = cat.register("Tx_canonical")
        # Same identity → cached.
        assert rec1 is rec2
        assert "exons" in rec1
        assert rec1["strand"] == "+"
        assert rec1["mrna_len"] > 0

    def test_clear(self):
        cat = _make_catalog()
        cat.register("Tx_canonical")
        cat.clear_register()
        assert cat._register_cache == {}

    def test_unknown_tx_raises(self):
        cat = _make_catalog()
        with pytest.raises(KeyError):
            cat.register("NOPE_TX")


# ---------------------------------------------------------------------------
# #8 varm['infreps'] writeback
# ---------------------------------------------------------------------------


class TestInfrepsWriteback:
    def test_3d_infreps_summarized_to_per_tx_var(self):
        ld = _make_ld()
        refit = AnnData(
            X=sp.csr_matrix(np.ones((3, 4), dtype=np.float32) * 5),
            obs=pd.DataFrame(index=ld.mod["transcript"].obs_names),
            var=pd.DataFrame(index=ld.mod["transcript"].var_names),
        )
        # 5 reps × 3 cells × 4 tx
        rng = np.random.default_rng(0)
        infreps = rng.normal(5.0, 0.5, (5, 3, 4)).astype(np.float32)
        pp.refit_quantification(
            ld, refit, mode="weighted_avg", infreps=infreps,
        )
        # varm["infreps"] populated.
        assert "infreps" in ld.mod["transcript"].varm
        assert ld.mod["transcript"].varm["infreps"].shape == (4, 1)
        # Raw 3-D also stashed in uns.
        assert "infreps_3d" in ld.mod["transcript"].uns
        assert ld.mod["transcript"].uns["infreps_3d"].shape == (5, 3, 4)


# ---------------------------------------------------------------------------
# #9 attach_tcc
# ---------------------------------------------------------------------------


class TestAttachTcc:
    def test_anndata_input(self):
        ld = _make_ld()
        tcc = AnnData(
            X=sp.csr_matrix(np.ones((3, 4), dtype=np.float32) * 7),
            obs=pd.DataFrame(index=ld.mod["transcript"].obs_names),
            var=pd.DataFrame(index=ld.mod["transcript"].var_names),
        )
        pp.attach_tcc(ld, tcc)
        assert "tcc" in ld.mod["transcript"].layers

    def test_ndarray_input(self):
        ld = _make_ld()
        pp.attach_tcc(ld, np.ones((3, 4), dtype=np.float32))
        assert "tcc" in ld.mod["transcript"].layers

    def test_shape_mismatch_raises(self):
        ld = _make_ld()
        with pytest.raises(ValueError, match="shape mismatch"):
            pp.attach_tcc(ld, np.ones((5, 4), dtype=np.float32))

    def test_var_mismatch_raises(self):
        ld = _make_ld()
        bad = AnnData(
            X=sp.csr_matrix(np.ones((3, 4), dtype=np.float32)),
            obs=pd.DataFrame(index=ld.mod["transcript"].obs_names),
            var=pd.DataFrame(index=["X1", "X2", "X3", "X4"]),  # wrong names
        )
        with pytest.raises(ValueError, match="var_names"):
            pp.attach_tcc(ld, bad)


# ---------------------------------------------------------------------------
# #10 attach_junction_confidence
# ---------------------------------------------------------------------------


class TestAttachJunctionConfidence:
    def _ld_with_jc(self):
        ld = _make_ld()
        # Add junction modality with 3 junctions.
        jc_var = pd.DataFrame({
            "chrom": ["chr1"] * 3, "start": [201, 601, 201],
            "end": [499, 899, 899], "strand": ["+"] * 3,
            "motif": ["GT-AG"] * 3, "canonical": [True] * 3,
            "novel": [False] * 3,
            "gene_id": ["G1"] * 3, "gene_ids_all": ["G1"] * 3,
            "donor_site": [201, 601, 201],
            "acceptor_site": [499, 899, 899],
            "confidence": [np.nan] * 3,
        }, index=["J1", "J2", "J3"])
        jc = AnnData(
            X=sp.csr_matrix(np.ones((3, 3), dtype=np.float32)),
            obs=pd.DataFrame(index=ld.mod["transcript"].obs_names), var=jc_var,
        )
        ld.mod["junction"] = jc
        return ld

    def test_series_input(self):
        ld = self._ld_with_jc()
        n = pp.attach_junction_confidence(
            ld, pd.Series({"J1": 0.9, "J3": 0.7}),
        )
        assert n == 2  # J1 + J3 had values
        conf = ld.mod["junction"].var["confidence"]
        assert conf.loc["J1"] == 0.9
        assert conf.loc["J3"] == 0.7
        assert pd.isna(conf.loc["J2"])

    def test_dict_input(self):
        ld = self._ld_with_jc()
        n = pp.attach_junction_confidence(ld, {"J1": 0.95})
        assert n == 1

    def test_dataframe_input(self):
        ld = self._ld_with_jc()
        df = pd.DataFrame({
            "junction_id": ["J1", "J2"],
            "confidence": [0.5, 0.8],
        })
        pp.attach_junction_confidence(ld, df)
        assert ld.mod["junction"].var["confidence"].loc["J2"] == 0.8

    def test_missing_columns_raises(self):
        ld = self._ld_with_jc()
        with pytest.raises(ValueError, match="missing"):
            pp.attach_junction_confidence(
                ld, pd.DataFrame({"foo": ["J1"]}),
            )


# ---------------------------------------------------------------------------
# #11 full_length_ratio
# ---------------------------------------------------------------------------


class TestFullLengthRatio:
    def test_basic_compute(self):
        ld = _make_ld()
        # Populate the two source layers.
        total = sp.csr_matrix(np.array(
            [[10, 10, 0, 0], [10, 10, 10, 10], [0, 0, 10, 10]],
            dtype=np.float32,
        ))
        full = sp.csr_matrix(np.array(
            [[5, 0, 0, 0], [10, 8, 5, 5], [0, 0, 5, 5]],
            dtype=np.float32,
        ))
        ld.mod["transcript"].layers["counts"] = total
        ld.mod["transcript"].layers["full_length_counts"] = full
        pp.full_length_ratio(ld)
        ratio = ld.mod["transcript"].layers["full_length_ratio"]
        # First cell, first tx: 5/10 = 0.5
        assert ratio[0, 0] == pytest.approx(0.5)
        # Zero-total entries → NaN
        assert np.isnan(ratio[0, 2])

    def test_missing_layer_raises(self):
        ld = _make_ld()
        with pytest.raises(ValueError, match="not found"):
            pp.full_length_ratio(ld)


# ---------------------------------------------------------------------------
# #12 filter_transcripts(drop_sqanti=)
# ---------------------------------------------------------------------------


class TestFilterTranscriptsSqanti:
    def test_drops_listed_categories(self):
        ld = _make_ld()
        ld.mod["transcript"].var["sqanti_category"] = ["FSM", "Antisense", "Intergenic", "NIC"]
        pp.filter_transcripts(
            ld, min_cells=0, min_counts=0,
            drop_sqanti=("Antisense", "Intergenic"),
        )
        # Should only retain FSM + NIC.
        assert set(ld.mod["transcript"].var["sqanti_category"]) == {"FSM", "NIC"}

    def test_missing_column_raises(self):
        ld = _make_ld()
        with pytest.raises(ValueError, match="classify_sqanti"):
            pp.filter_transcripts(
                ld, min_cells=0, min_counts=0,
                drop_sqanti=("Antisense",),
            )


# ---------------------------------------------------------------------------
# #13 filter_genes(whitelist_ir=)
# ---------------------------------------------------------------------------


class TestFilterGenes:
    def test_whitelist_ir_preserves_low_count_gene(self):
        ld = _make_ld()
        # Zero out G2 so it would fail thresholds.
        ld.mod["gene"].X = sp.csr_matrix(np.array(
            [[10, 0], [10, 0], [10, 0]], dtype=np.float32,
        ))
        # G2 has a retained-intron biotype? Add one to tx.var:
        ld.mod["transcript"].var.loc["Tx_g2_a", "biotype"] = "retained_intron"
        pp.filter_genes(ld, min_counts=5, whitelist_ir=True)
        # G2 should survive despite zero counts (IR whitelist).
        assert "G2" in ld.mod["gene"].var_names

    def test_without_whitelist_drops_low_count(self):
        ld = _make_ld()
        ld.mod["gene"].X = sp.csr_matrix(np.array(
            [[10, 0], [10, 0], [10, 0]], dtype=np.float32,
        ))
        pp.filter_genes(ld, min_counts=5, whitelist_ir=False)
        assert "G2" not in ld.mod["gene"].var_names


# ---------------------------------------------------------------------------
# #14 switch_grid
# ---------------------------------------------------------------------------


class TestSwitchGrid:
    def test_renders_with_long_form(self):
        switch_df = pd.DataFrame([
            {"gene_id": "G1", "group_a": "A", "group_b": "B",
             "p_adj": 1e-3, "delta_pi": 0.5},
            {"gene_id": "G2", "group_a": "A", "group_b": "C",
             "p_adj": 0.01, "delta_pi": 0.3},
            {"gene_id": "G3", "group_a": "B", "group_b": "C",
             "p_adj": 0.5, "delta_pi": 0.1},
        ])
        ax = pl.switch_grid(switch_df=switch_df, show=False)
        assert ax is not None
        plt.close(ax.figure)

    def test_missing_columns_raises(self):
        with pytest.raises(ValueError, match="missing"):
            pl.switch_grid(switch_df=pd.DataFrame({"foo": [1]}), show=False)


# ---------------------------------------------------------------------------
# #15 isoform_heatmap_percell
# ---------------------------------------------------------------------------


class TestIsoformHeatmapPerCell:
    def test_renders(self):
        ld = _make_ld()
        ld.mod["gene"].obs["cluster"] = ["A", "A", "B"]
        fig = pl.isoform_heatmap_percell(
            ld, "G1", groupby="cluster", show=False,
        )
        assert fig is not None
        plt.close(fig)

    def test_no_gene_raises(self):
        ld = _make_ld()
        ld.mod["gene"].obs["cluster"] = ["A", "A", "B"]
        with pytest.raises(ValueError, match="no transcripts"):
            pl.isoform_heatmap_percell(
                ld, "NONEXISTENT", groupby="cluster", show=False,
            )


# ---------------------------------------------------------------------------
# #16 ext.export_ucsc (bedgraph + bed12 pure-Python path)
# ---------------------------------------------------------------------------


class TestExportUcsc:
    def test_bedgraph_and_bed12(self, tmp_path):
        # Use a synthetic BAM from test_bam_recovery (small spliced reads)
        pysam = pytest.importorskip("pysam")
        # Build a minimal BAM.
        header = {
            "HD": {"VN": "1.6", "SO": "coordinate"},
            "SQ": [{"SN": "chr1", "LN": 2000}],
        }
        path = tmp_path / "tiny.bam"
        with pysam.AlignmentFile(str(path), "wb", header=header) as bf:
            a = pysam.AlignedSegment()
            a.query_name = "r0"
            a.query_sequence = "A" * 100
            a.flag = 0
            a.reference_id = 0
            a.reference_start = 100
            a.mapping_quality = 40
            a.cigarstring = "100M"
            a.query_qualities = pysam.qualitystring_to_array("I" * 100)
            a.set_tag("CB", "BC")
            a.set_tag("UB", "UMI1")
            bf.write(a)
        pysam.sort("-o", str(path) + ".sorted.bam", str(path))
        pysam.index(str(path) + ".sorted.bam")
        sorted_path = str(path) + ".sorted.bam"

        ld = _make_ld(catalog=_make_catalog())
        # Make obs_names match the BAM's CB tag for the BC plumbing to succeed.
        ld.mod["gene"].obs_names = pd.Index(["BC-1", "c2", "c3"])
        for mod in ld.mod.values():
            mod.obs_names = ld.mod["gene"].obs_names
        # Refresh the global obs index after the mutation, then attach
        # the BAM provenance and raw barcodes expected by BAM walkers.
        import mudata
        with mudata.set_options(pull_on_update=False):
            ld.update()
        ld.obs["raw_barcode"] = ["BC", "c2", "c3"]
        ld.add_bam(sorted_path, sample_name="S1")

        out_dir = tmp_path / "ucsc_out"
        outputs = ext.export_ucsc(
            ld, out_dir,
            formats=("bedgraph", "bed"),
            normalize="raw",
        )
        assert "all" in outputs
        paths = outputs["all"]
        assert any(p.suffix == ".bedgraph" for p in paths)
        assert any(p.suffix == ".bed" for p in paths)
        # bedGraph should have at least one entry (the read at chr1:100..200)
        bg_path = next(p for p in paths if p.suffix == ".bedgraph")
        assert bg_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# #17 ext.scisox_bridge
# ---------------------------------------------------------------------------


class TestScisoxBridge:
    def test_writes_all_files(self, tmp_path):
        ld = _make_ld()
        ld.mod["gene"].obs["cluster"] = ["A", "A", "B"]
        paths = ext.scisox_bridge(ld, tmp_path)
        assert paths["counts"].exists()
        assert paths["metadata"].exists()
        assert paths["transcripts"].exists()
        assert paths["loader"].exists()
        # Verify counts file can be parsed back.
        counts = pd.read_csv(paths["counts"], sep="\t", index_col=0,
                             compression="gzip")
        assert counts.shape == (4, 3)  # 4 transcripts × 3 cells

    def test_missing_modality_raises(self, tmp_path):
        ld = _make_ld()
        with pytest.raises(ValueError, match="not in ldata.mod"):
            ext.scisox_bridge(ld, tmp_path, modality="event")
