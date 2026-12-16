"""Tests for ``sclr.tl.alt_tss_test`` / ``alt_tes_test`` and ``sclr.pl.tss_arch``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, TranscriptCatalog, pl, tl

CELLS = [f"c_{i:04d}-1" for i in range(1, 9)]


@pytest.fixture
def cat_2genes():
    genes = pd.DataFrame({
        "chrom": ["chr1", "chr1"],
        "start": [100, 1500],
        "end": [1000, 2400],
        "strand": ["+", "-"],
        "biotype": ["pc", "pc"],
        "name": ["GENE_PLUS", "GENE_MINUS"],
    }, index=pd.Index(["GENE_PLUS", "GENE_MINUS"], name="gene_id"))
    transcripts = pd.DataFrame({
        "gene_id": ["GENE_PLUS", "GENE_MINUS"],
        "chrom": ["chr1", "chr1"],
        "start": [100, 1500], "end": [1000, 2400],
        "strand": ["+", "-"],
        "length": [901, 901],
        "biotype": ["pc", "pc"], "novel": [False, False],
    }, index=pd.Index(["TX_PLUS", "TX_MINUS"], name="tx_id"))
    exons = pd.DataFrame([
        {"tx_id": "TX_PLUS", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 1000, "strand": "+"},
        {"tx_id": "TX_MINUS", "exon_number": 1, "chrom": "chr1",
         "start": 1500, "end": 2400, "strand": "-"},
    ])
    juncs = pd.DataFrame(
        {
            "chrom": pd.Series([], dtype=str),
            "start": pd.Series([], dtype=int),
            "end": pd.Series([], dtype=int),
            "strand": pd.Series([], dtype=str),
            "motif": pd.Series([], dtype=str),
            "canonical": pd.Series([], dtype=bool),
            "novel": pd.Series([], dtype=bool),
            "gene_id": pd.Series([], dtype=str),
            "gene_ids_all": pd.Series([], dtype=object),
            "donor_site": pd.Series([], dtype=int),
            "acceptor_site": pd.Series([], dtype=int),
        },
        index=pd.Index([], name="junction_id"),
    )
    return TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons,
        junctions=juncs, tx2junctions=sp.csr_matrix((2, 0), dtype=bool),
    )


@pytest.fixture
def ld_with_tss(cat_2genes):
    """Hand-built mod['tss']: GENE_PLUS peak 150 dominates A, peak 700 dominates B."""
    obs = pd.DataFrame({"cluster": ["A"] * 4 + ["B"] * 4}, index=CELLS)
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((8, 2), dtype=np.float32)),
        obs=obs, var=pd.DataFrame(index=["GENE_PLUS", "GENE_MINUS"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones((8, 2), dtype=np.float32)), obs=obs,
        var=pd.DataFrame({"gene_id": ["GENE_PLUS", "GENE_MINUS"]}, index=["TX_PLUS", "TX_MINUS"]),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad}, catalog=cat_2genes)

    sites = ["GENE_PLUS:tss:150:+", "GENE_PLUS:tss:700:+",
             "GENE_PLUS:tss:920:+", "GENE_MINUS:tss:2350:-"]
    var = pd.DataFrame({
        "gene_id": ["GENE_PLUS", "GENE_PLUS", "GENE_PLUS", "GENE_MINUS"],
        "chrom": ["chr1"] * 4,
        "tss_position": [150, 700, 920, 2350],
        "strand": ["+", "+", "+", "-"],
        "peak_start": [148, 698, 918, 2348],
        "peak_end": [152, 702, 922, 2352],
        "n_supporting_reads": [40, 40, 16, 40],
        "distance_to_annotated_tss": [50.0, 0.0, -80.0, 50.0],
    }, index=pd.Index(sites, name=None))
    X = np.array([
        [10, 1, 2, 5], [11, 0, 2, 4], [9, 1, 1, 6], [10, 0, 2, 5],
        [1, 10, 2, 5], [0, 12, 2, 4], [1, 11, 1, 6], [0, 10, 2, 5],
    ], dtype=np.float32)
    tss_ad = AnnData(X=sp.csr_matrix(X), obs=obs, var=var)
    import contextlib

    import mudata
    cm = mudata.set_options(pull_on_update=False) if hasattr(mudata, "set_options") else contextlib.nullcontext()
    with cm:
        ld.mod["tss"] = tss_ad
        ld.update()
    return ld


class TestAltTssTest:
    def test_significant_gene_detected(self, ld_with_tss):
        tl.alt_tss_test(ld_with_tss, "cluster", method="chi2", min_sites_per_gene=2, min_reads=5)
        df = ld_with_tss.mod["tss"].uns["alt_tss"]["tables"]["results"]
        assert isinstance(df, pd.DataFrame)
        gp = df.xs("GENE_PLUS", level="gene_id").iloc[0]
        assert gp["p_adj"] < 0.01
        assert gp["top_site_id"] in {"GENE_PLUS:tss:150:+", "GENE_PLUS:tss:700:+"}

    def test_dirichlet_multinomial_runs(self, ld_with_tss):
        tl.alt_tss_test(ld_with_tss, "cluster", method="dirichlet_multinomial")
        df = ld_with_tss.mod["tss"].uns["alt_tss"]["tables"]["results"]
        assert df.xs("GENE_PLUS", level="gene_id").iloc[0]["p_value"] < 0.05

    def test_missing_groupby_raises(self, ld_with_tss):
        with pytest.raises(ValueError, match="groupby"):
            tl.alt_tss_test(ld_with_tss, "not_a_column")

    def test_no_tss_modality_raises(self, ld_with_tss):
        del ld_with_tss.mod["tss"]
        with pytest.raises(ValueError, match="modality 'tss' not present"):
            tl.alt_tss_test(ld_with_tss, "cluster")


class TestAltTesTest:
    def test_runs_on_tes(self, ld_with_tss):
        tss_ad = ld_with_tss.mod["tss"]
        tes_var = tss_ad.var.rename(columns={
            "tss_position": "tes_position",
            "distance_to_annotated_tss": "distance_to_annotated_tes",
        })
        tes_ad = AnnData(X=tss_ad.X.copy(), obs=tss_ad.obs.copy(), var=tes_var)
        import contextlib

        import mudata
        cm = mudata.set_options(pull_on_update=False) if hasattr(mudata, "set_options") else contextlib.nullcontext()
        with cm:
            ld_with_tss.mod["tes"] = tes_ad
            ld_with_tss.update()
        tl.alt_tes_test(ld_with_tss, "cluster", method="chi2")
        df = ld_with_tss.mod["tes"].uns["alt_tes"]["tables"]["results"]
        assert df.xs("GENE_PLUS", level="gene_id").iloc[0]["p_adj"] < 0.01


class TestTssArch:
    def test_renders_no_groupby(self, ld_with_tss):
        from ggplot2_py.plot import GGPlot, ggplot_build
        p = pl.tss_arch(ld_with_tss, "GENE_PLUS")
        assert isinstance(p, GGPlot)
        assert any(d is not None and not d.empty for d in ggplot_build(p).data)

    def test_renders_per_group(self, ld_with_tss):
        from ggplot2_py.plot import ggplot_build
        p = pl.tss_arch(ld_with_tss, "GENE_PLUS", groupby="cluster")
        groups = set()
        for d in ggplot_build(p).data:
            if d is not None and "group" in d.columns:
                groups.update(d["group"].unique())
        assert len(groups) == 2

    def test_proportion_normalize_sums_to_one(self, ld_with_tss):
        from ggplot2_py.plot import ggplot_build
        p = pl.tss_arch(ld_with_tss, "GENE_PLUS", groupby="cluster", normalize="proportion")
        seg = next((d for d in ggplot_build(p).data
                    if d is not None and "yend" in d.columns and "x" in d.columns), None)
        assert seg is not None
        for _, sub in seg.groupby("x"):
            assert abs(float(sub["yend"].sum()) - 1.0) < 1e-5

    def test_single_peak_gene_renders(self, ld_with_tss):
        from ggplot2_py.plot import GGPlot, ggplot_build
        p = pl.tss_arch(ld_with_tss, "GENE_MINUS")
        assert isinstance(p, GGPlot)
        assert any(d is not None and not d.empty for d in ggplot_build(p).data)

    def test_unknown_gene_raises(self, ld_with_tss):
        with pytest.raises(ValueError, match="catalog"):
            pl.tss_arch(ld_with_tss, "BOGUS_GENE")

    def test_modality_validation(self, ld_with_tss):
        with pytest.raises(ValueError, match="modality"):
            pl.tss_arch(ld_with_tss, "GENE_PLUS", modality="bad")

