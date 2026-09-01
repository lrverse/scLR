"""Tests for ``sclr.pp`` id / barcode harmonization."""

from __future__ import annotations

import lrdata
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

import sclr.pp as pp
from sclr import LongData, TranscriptCatalog


@pytest.fixture
def ldata(gene_adata, tx_adata, jc_adata):
    return LongData({"gene": gene_adata, "transcript": tx_adata, "junction": jc_adata})


class TestStripSuffix:
    def test_basic_strip(self, ldata):
        # add a -1 suffix to all modalities first
        for ad in ldata.mod.values():
            ad.obs_names = pd.Index([n + "-1" for n in ad.obs_names])
        pp.harmonize_barcodes(ldata, strip_suffix="-1")
        # no longer ends with -1
        assert not any(n.endswith("-1") for n in ldata.mod["gene"].obs_names)
        assert list(ldata.mod["gene"].obs_names) == list(ldata.mod["transcript"].obs_names)

    def test_strip_when_suffix_absent_is_noop_per_cell(self, ldata):
        # only half have the suffix
        names = list(ldata.mod["gene"].obs_names)
        new = [n + "-1" if i < 25 else n for i, n in enumerate(names)]
        for ad in ldata.mod.values():
            ad.obs_names = pd.Index(new[:])
        pp.harmonize_barcodes(ldata, strip_suffix="-1")
        # the 25 that had -1 lost it; the 25 that didn't are unchanged
        assert ldata.mod["gene"].obs_names[0] == names[0]
        assert ldata.mod["gene"].obs_names[25] == names[25]


class TestAddSuffix:
    def test_basic_add(self, ldata):
        original = list(ldata.mod["gene"].obs_names)
        pp.harmonize_barcodes(ldata, add_suffix="-A")
        # Not just "ends with -A": the barcode bodies and their order must
        # survive, or a rename that scrambled cells would pass unnoticed.
        assert list(ldata.mod["gene"].obs_names) == [f"{n}-A" for n in original]
        # tx and jc also got the suffix
        assert all(n.endswith("-A") for n in ldata.mod["transcript"].obs_names)
        assert all(n.endswith("-A") for n in ldata.mod["junction"].obs_names)


class TestStripThenAdd:
    def test_combined(self, ldata):
        for ad in ldata.mod.values():
            ad.obs_names = pd.Index([n + "-1" for n in ad.obs_names])
        pp.harmonize_barcodes(ldata, strip_suffix="-1", add_suffix="_long")
        assert all(n.endswith("_long") for n in ldata.mod["gene"].obs_names)
        assert not any(n.endswith("-1_long") for n in ldata.mod["gene"].obs_names)


class TestPartialModalities:
    def test_targeting_subset_can_break_alignment(self, ldata):
        # add suffix to all modalities first
        for ad in ldata.mod.values():
            ad.obs_names = pd.Index([n + "-1" for n in ad.obs_names])
        # only harmonize gene — this will leave tx/jc with -1, mismatching gene
        with pytest.raises(ValueError):
            pp.harmonize_barcodes(ldata, strip_suffix="-1", modalities=["gene"])

    def test_explicit_full_set_is_ok(self, ldata):
        for ad in ldata.mod.values():
            ad.obs_names = pd.Index([n + "-1" for n in ad.obs_names])
        pp.harmonize_barcodes(
            ldata,
            strip_suffix="-1",
            modalities=["gene", "transcript", "junction"],
        )
        # all aligned
        assert list(ldata.mod["gene"].obs_names) == list(ldata.mod["transcript"].obs_names) == list(ldata.mod["junction"].obs_names)


class TestErrors:
    def test_no_change_args_raises(self, ldata):
        with pytest.raises(ValueError, match="at least one"):
            pp.harmonize_barcodes(ldata)

    def test_unknown_modality_raises(self, ldata):
        with pytest.raises(ValueError, match="not present"):
            pp.harmonize_barcodes(ldata, strip_suffix="-1", modalities=["bogus"])


def _versioned_ld():
    """A tiny LongData whose catalog + modalities carry Ensembl version suffixes."""
    cells = [f"c{i}" for i in range(4)]
    gene = AnnData(
        X=sp.csr_matrix(np.ones((4, 3))),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(index=["ENSG01.1", "ENSG02.2", "ENSG03.1"]),
    )
    tx = AnnData(
        X=sp.csr_matrix(np.ones((4, 2))),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(index=["ENST01.3", "ENST02.1"]),
    )
    genes = pd.DataFrame(
        {"chrom": "chr1", "start": 1, "end": 100, "strand": "+",
         "biotype": "", "name": ""},
        index=pd.Index(["ENSG01.1", "ENSG02.2", "ENSG03.1"], name="gene_id"),
    )
    transcripts = pd.DataFrame(
        {"gene_id": ["ENSG01.1", "ENSG02.2"], "chrom": "chr1", "start": 1,
         "end": 100, "strand": "+", "length": 100, "biotype": ""},
        index=pd.Index(["ENST01.3", "ENST02.1"], name="tx_id"),
    )
    exons = pd.DataFrame(
        {"tx_id": ["ENST01.3", "ENST02.1"], "exon_number": 1,
         "chrom": "chr1", "start": 1, "end": 100}
    )
    junctions = pd.DataFrame(
        columns=["chrom", "start", "end", "strand", "gene_id", "gene_ids_all"],
        index=pd.Index([], name="junction_id"),
    )
    cat = TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons,
        junctions=junctions, tx2junctions=sp.csr_matrix((2, 0), dtype=bool),
    )
    return LongData({"gene": gene, "transcript": tx}, catalog=cat)


class TestHarmonizeIds:
    def test_strips_versions_catalog_and_modalities(self):
        ld = _versioned_ld()
        pp.harmonize_ids(ld)
        assert list(ld.catalog.genes.index) == ["ENSG01", "ENSG02", "ENSG03"]
        assert list(ld.catalog.transcripts.index) == ["ENST01", "ENST02"]
        assert list(ld.catalog.transcripts["gene_id"]) == ["ENSG01", "ENSG02"]
        assert list(ld.mod["gene"].var_names) == ["ENSG01", "ENSG02", "ENSG03"]
        assert list(ld.mod["transcript"].var_names) == ["ENST01", "ENST02"]

    def test_copy_leaves_original_untouched(self):
        ld = _versioned_ld()
        out = pp.harmonize_ids(ld, copy=True)
        assert out is not None
        assert list(ld.mod["gene"].var_names) == ["ENSG01.1", "ENSG02.2", "ENSG03.1"]
        assert list(out.mod["gene"].var_names) == ["ENSG01", "ENSG02", "ENSG03"]

    def test_collapsing_features_are_summed(self):
        cells = [f"c{i}" for i in range(3)]
        X = sp.csr_matrix(
            np.array([[1, 10, 100], [2, 20, 200], [3, 30, 300]], dtype=float)
        )
        gene = AnnData(
            X=X, obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(index=["ENSG01.1", "ENSG01.2", "ENSG02.1"]),
        )
        ld = LongData({"gene": gene})
        pp.harmonize_ids(ld)
        assert list(ld.mod["gene"].var_names) == ["ENSG01", "ENSG02"]
        gx = ld.mod["gene"][:, "ENSG01"].X
        gx = gx.toarray() if sp.issparse(gx) else np.asarray(gx)
        assert list(gx.ravel()) == [11, 22, 33]

    def test_coordinate_ids_untouched(self):
        cells = [f"c{i}" for i in range(3)]
        gene = AnnData(
            X=sp.csr_matrix(np.ones((3, 1))), obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(index=["ENSG01.1"]),
        )
        jc = AnnData(
            X=sp.csr_matrix(np.ones((3, 2))), obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(index=["chr1:100-200:+", "chr2:5-9:-"]),
        )
        ld = LongData({"gene": gene, "junction": jc})
        pp.harmonize_ids(ld)
        assert list(ld.mod["gene"].var_names) == ["ENSG01"]
        assert list(ld.mod["junction"].var_names) == ["chr1:100-200:+", "chr2:5-9:-"]

    def test_unknown_modality_raises(self):
        ld = _versioned_ld()
        with pytest.raises(ValueError, match="not present"):
            pp.harmonize_ids(ld, modalities=["bogus"])


class TestQualifyModalityIds:
    def test_prefixes_only_target_modality(self, ldata):
        pp.qualify_modality_ids(ldata, "transcript", prefix="tx:")
        assert all(v.startswith("tx:") for v in ldata.mod["transcript"].var_names)
        assert not any(v.startswith("tx:") for v in ldata.mod["gene"].var_names)

    def test_resolves_collision_for_concat(self):
        def mk(prefix):
            cells = [f"{prefix}{i}" for i in range(3)]
            g = AnnData(X=sp.csr_matrix(np.ones((3, 2))),
                        obs=pd.DataFrame(index=cells),
                        var=pd.DataFrame(index=["ENSG1", "ENSG2"]))
            gsr = AnnData(X=sp.csr_matrix(np.ones((3, 2))),
                          obs=pd.DataFrame(index=cells),
                          var=pd.DataFrame(index=["ENSG1", "ENSG3"]))
            return LongData({"gene": g, "gene_sr": gsr})

        a, b = mk("a"), mk("b")
        with pytest.raises(ValueError, match="across modalities"):
            lrdata.concat([a, b], join="outer")
        pp.qualify_modality_ids(a, "gene_sr", prefix="sr:")
        pp.qualify_modality_ids(b, "gene_sr", prefix="sr:")
        merged = lrdata.concat([a, b], join="outer")
        assert merged.n_obs == 6

    def test_unknown_modality_raises(self, ldata):
        with pytest.raises(ValueError, match="not present"):
            pp.qualify_modality_ids(ldata, "bogus", prefix="x:")


class TestHarmonizeBarcodesCopy:
    def test_copy_returns_new_leaves_original(self, ldata):
        for ad in ldata.mod.values():
            ad.obs_names = pd.Index([n + "-1" for n in ad.obs_names])
        out = pp.harmonize_barcodes(ldata, strip_suffix="-1", copy=True)
        assert out is not None
        assert all(n.endswith("-1") for n in ldata.mod["gene"].obs_names)
        assert not any(n.endswith("-1") for n in out.mod["gene"].obs_names)


class TestHarmonizeGeneIdsAll:
    def test_gene_ids_all_tokens_are_transformed(self):
        """Every token of the list-valued ``gene_ids_all`` must go through
        the transform (regression: multi-gene junctions once kept their
        versioned ids)."""
        cells = ["c0", "c1"]
        gene = AnnData(
            X=sp.csr_matrix(np.ones((2, 2))),
            obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(index=["ENSG01.1", "ENSG02.2"]),
        )
        genes = pd.DataFrame(
            {"chrom": "chr1", "start": 1, "end": 100, "strand": "+",
             "biotype": "", "name": ""},
            index=pd.Index(["ENSG01.1", "ENSG02.2"], name="gene_id"),
        )
        transcripts = pd.DataFrame(
            {"gene_id": ["ENSG01.1"], "chrom": "chr1", "start": 1,
             "end": 100, "strand": "+", "length": 100, "biotype": ""},
            index=pd.Index(["ENST01.3"], name="tx_id"),
        )
        exons = pd.DataFrame(
            {"tx_id": ["ENST01.3"], "exon_number": 1, "chrom": "chr1",
             "start": 1, "end": 100}
        )
        junctions = pd.DataFrame(
            {"chrom": ["chr1"], "start": [40], "end": [60],
             "strand": ["+"], "gene_id": ["ENSG01.1"],
             "gene_ids_all": [["ENSG01.1", "ENSG02.2"]]},
            index=pd.Index(["chr1:40-60:+"], name="junction_id"),
        )
        cat = TranscriptCatalog(
            genes=genes, transcripts=transcripts, exons=exons,
            junctions=junctions,
            tx2junctions=sp.csr_matrix((1, 1), dtype=bool),
        )
        ld = LongData({"gene": gene}, catalog=cat)
        pp.harmonize_ids(ld)
        assert ld.catalog.junctions["gene_ids_all"].iloc[0] == ["ENSG01", "ENSG02"]
        assert ld.catalog.junctions["gene_id"].iloc[0] == "ENSG01"
