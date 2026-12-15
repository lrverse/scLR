"""Tests for ``sclr.pp`` id / barcode harmonization."""

from __future__ import annotations

import lrdata
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, TranscriptCatalog, pp


@pytest.fixture
def ldata(gene_adata, tx_adata, jc_adata):
    return LongData({"gene": gene_adata, "transcript": tx_adata, "junction": jc_adata})


class TestStripSuffix:
    def test_basic_strip(self, ldata):
        # add a -1 suffix to all modalities first
        for ad in ldata.mod.values():
            ad.obs_names = pd.Index([n + "-1" for n in ad.obs_names])
        pp.harmonize_barcodes(ldata, strip_suffix="-1")
        # the suffix is gone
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


    def test_partial_barcode_strip_preserves_obs_obsm_obsp(self, ldata):
        # Only some barcodes end with '-1'; LongData.obs_names setter must handle partial renames cleanly.
        names = [f"{n}-1" if i % 2 == 0 else n for i, n in enumerate(ldata.obs_names)]
        ldata.obs_names = pd.Index(names)
        ldata.obs["tag"] = list(range(ldata.n_obs))
        ldata.obsm["int_tag"] = np.arange(ldata.n_obs, dtype=np.int64)[:, None]
        ldata.obsp["graph"] = sp.eye(ldata.n_obs, format="csr", dtype=np.float32)

        pp.harmonize_barcodes(ldata, strip_suffix="-1")
        assert not any(n.endswith("-1") for n in ldata.obs_names)
        assert all(ad.obs_names.equals(ldata.obs_names) for ad in ldata.mod.values())
        assert ldata.obs["tag"].tolist() == list(range(ldata.n_obs))
        assert ldata.obsm["int_tag"].dtype == np.int64
        assert sp.issparse(ldata.obsp["graph"])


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
        with pytest.raises(ValueError, match="out of alignment"):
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
    """Build a tiny LongData whose catalog + modalities carry Ensembl version suffixes."""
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

    def test_symbol_like_ids_not_treated_as_versioned(self):
        """Only real ``ENS...`` version suffixes are stripped; clone-based symbols are left alone.

        GENCODE clone-based gene symbols (e.g. ``AC079680.2``) end in
        ``.<digit>`` just like a versioned Ensembl accession, but two such
        symbols are distinct genes, not two versions of one gene — a
        Space Ranger ``gene_sr`` reference regularly mixes both styles in
        one modality. Stripping them would silently sum unrelated genes
        together (reproduces a real corruption seen concatenating two SiT
        samples).
        """
        cells = [f"c{i}" for i in range(3)]
        X = sp.csr_matrix(
            np.array([[1, 10, 100], [2, 20, 200], [3, 30, 300]], dtype=float)
        )
        gene_sr = AnnData(
            X=X, obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(
                index=["ENSG01.1", "AC079680.2", "AC079680.1"]
            ),
        )
        ld = LongData({"gene_sr": gene_sr})
        pp.harmonize_ids(ld)
        # the real accession lost its version; the two distinct clone-based
        # symbols survive untouched and unmerged
        assert list(ld.mod["gene_sr"].var_names) == [
            "ENSG01", "AC079680.2", "AC079680.1",
        ]
        gx = ld.mod["gene_sr"].X
        gx = gx.toarray() if sp.issparse(gx) else np.asarray(gx)
        np.testing.assert_array_equal(gx, X.toarray())

    def test_var_foreign_key_columns_are_rewritten(self):
        """The transform reaches ``transcript.var['gene_id']``, which points at the rewritten gene ids.

        Leaving it versioned while the catalog and the gene modality go bare
        is silent: nothing raises, but ``resolve_gene_groups`` (which backs
        ``tl.dtu`` / ``tl.die``) then groups transcripts by ids no gene
        modality or catalog holds. Reproduces what a versioned SiT build
        looked like after ``harmonize_ids``.
        """
        cells = [f"c{i}" for i in range(3)]

        def mat(n):
            return sp.csr_matrix(np.ones((len(cells), n), dtype=float))

        gene = AnnData(
            X=mat(2), obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(index=["ENSMUSG01.3", "ENSMUSG02.1"]),
        )
        tx = AnnData(
            X=mat(3), obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(
                {"gene_id": pd.Categorical(
                    ["ENSMUSG01.3", "ENSMUSG01.3", "ENSMUSG02.1"]
                )},
                index=["ENSMUST01.2", "ENSMUST02.1", "ENSMUST03.4"],
            ),
        )
        ld = LongData({"gene": gene, "transcript": tx})
        pp.harmonize_ids(ld)

        assert list(ld.mod["gene"].var_names) == ["ENSMUSG01", "ENSMUSG02"]
        assert list(ld.mod["transcript"].var_names) == [
            "ENSMUST01", "ENSMUST02", "ENSMUST03",
        ]
        gene_id = ld.mod["transcript"].var["gene_id"]
        assert list(gene_id) == ["ENSMUSG01", "ENSMUSG01", "ENSMUSG02"]
        # the column stays categorical, and every value resolves to a gene
        assert isinstance(gene_id.dtype, pd.CategoricalDtype)
        assert set(gene_id) <= set(ld.mod["gene"].var_names)

    def test_var_foreign_key_preserves_missing_values(self):
        """A NaN / empty ``gene_id`` passes through instead of becoming a bogus feature id."""
        cells = [f"c{i}" for i in range(2)]
        tx = AnnData(
            X=sp.csr_matrix(np.ones((2, 3), dtype=float)),
            obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(
                {"gene_id": ["ENSMUSG01.3", np.nan, ""]},
                index=["ENSMUST01.2", "ENSMUST02.1", "ENSMUST03.4"],
            ),
        )
        ld = LongData({"transcript": tx})
        pp.harmonize_ids(ld)
        out = list(ld.mod["transcript"].var["gene_id"])
        assert out[0] == "ENSMUSG01"
        assert pd.isna(out[1])
        assert out[2] == ""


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
        # Default lrdata.concat allows shared feature ids across distinct modalities.
        merged_default = lrdata.concat([a, b], join="outer")
        assert merged_default.n_obs == 6
        # Merging global var requires globally unique var_names; qualify_modality_ids resolves it.
        with pytest.raises(ValueError, match="unique"):
            lrdata.concat([a, b], join="outer", merge="first")
        pp.qualify_modality_ids(a, "gene_sr", prefix="sr:")
        pp.qualify_modality_ids(b, "gene_sr", prefix="sr:")
        merged = lrdata.concat([a, b], join="outer", merge="first")
        assert merged.n_obs == 6

    def test_unknown_modality_raises(self, ldata):
        with pytest.raises(ValueError, match="modality 'bogus' not present"):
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
        """Every token of the list-valued ``gene_ids_all`` goes through the transform.

        Regression: multi-gene junctions once kept their versioned ids.
        """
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
        cat.events = pd.DataFrame(
            {"event_type": ["SE"], "gene_id": ["ENSG01.1"], "chrom": ["chr1"],
             "alt_start": [40], "alt_end": [60], "strand": ["+"],
             "inclusion_junctions": [("chr1:40-60:+",)], "exclusion_junctions": [()]},
            index=pd.Index(["ENSG01.1;SE:chr1:39-40:60-61:+"], name="event_id"),
        )
        ld = LongData({"gene": gene}, catalog=cat)
        pp.harmonize_ids(ld)
        assert ld.catalog.junctions["gene_ids_all"].iloc[0] == ("ENSG01", "ENSG02")
        assert ld.catalog.junctions["gene_id"].iloc[0] == "ENSG01"
        assert ld.catalog.events.index.tolist() == ["ENSG01;SE:chr1:39-40:60-61:+"]
        assert ld.catalog.events["gene_id"].iloc[0] == "ENSG01"
