"""Tests for ``sclr.tl.alt_tss_test`` / ``sclr.tl.alt_tes_test`` and
``sclr.pl.tss_arch`` / ``sclr.pl.browser`` 's ``tss_peaks`` panel.

We hand-roll a ``mod['tss']`` directly (no BAM) so the test stays fast
and isolates the differential test + plot from the BAM walker.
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

import sclr.tl as tl
import sclr.pl as pl
from sclr import LongData, TranscriptCatalog
from sclr._constants import TSS, TES
from sclr._exceptions import ValidationError


CELLS = ["c_0001-1", "c_0002-1", "c_0003-1", "c_0004-1",
         "c_0005-1", "c_0006-1", "c_0007-1", "c_0008-1"]


@pytest.fixture
def cat_2genes():
    """1 gene to test alt-TSS on; one helper gene."""
    genes = pd.DataFrame({
        "chrom":   ["chr1", "chr1"],
        "start":   [100,    1500],
        "end":     [1000,   2400],
        "strand":  ["+",    "-"],
        "biotype": ["pc", "pc"],
        "name":    ["GENE_PLUS", "GENE_MINUS"],
    }, index=pd.Index(["GENE_PLUS", "GENE_MINUS"], name="gene_id"))
    transcripts = pd.DataFrame({
        "gene_id": ["GENE_PLUS", "GENE_MINUS"],
        "chrom":   ["chr1", "chr1"],
        "start":   [100, 1500], "end": [1000, 2400],
        "strand":  ["+", "-"],
        "length":  [901, 901],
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
            "end":   pd.Series([], dtype=int),
            "strand": pd.Series([], dtype=str),
            "motif": pd.Series([], dtype=str),
            "canonical": pd.Series([], dtype=bool),
            "novel": pd.Series([], dtype=bool),
            "gene_id": pd.Series([], dtype=str),
            "gene_ids_all": pd.Series([], dtype=str),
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
    """LongData + a hand-rolled mod['tss'] with strong A-vs-B alt-TSS
    on GENE_PLUS (peak 150 dominates A; peak 700 dominates B)."""
    obs = pd.DataFrame(
        {"cluster": ["A"] * 4 + ["B"] * 4},
        index=CELLS,
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((8, 2), dtype=np.float32)),
        obs=obs, var=pd.DataFrame(index=["GENE_PLUS", "GENE_MINUS"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones((8, 2), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(
            {"gene_id": ["GENE_PLUS", "GENE_MINUS"]},
            index=["TX_PLUS", "TX_MINUS"],
        ),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad}, catalog=cat_2genes)

    # Hand-build a tss modality directly: 3 peaks on GENE_PLUS,
    # 1 peak on GENE_MINUS. Strong cluster-A vs cluster-B shift on
    # GENE_PLUS peaks 1 vs 2 (peak 3 is uniform background).
    sites = ["GENE_PLUS:tss:150:+", "GENE_PLUS:tss:700:+",
             "GENE_PLUS:tss:920:+", "GENE_MINUS:tss:2350:-"]
    var = pd.DataFrame({
        "gene_id":  ["GENE_PLUS", "GENE_PLUS", "GENE_PLUS", "GENE_MINUS"],
        "chrom":    ["chr1"] * 4,
        "tss_position": [150, 700, 920, 2350],
        "strand":   ["+", "+", "+", "-"],
        "peak_start": [148, 698, 918, 2348],
        "peak_end":   [152, 702, 922, 2352],
        "n_supporting_reads": [40, 40, 16, 40],
        "distance_to_annotated_tss": [50.0, 0.0, -80.0, 50.0],
    }, index=pd.Index(sites, name=None))

    # cells × 4 counts: clusters A favour peak 1; clusters B favour peak 2.
    X = np.array([
        # A
        [10, 1, 2, 5],
        [11, 0, 2, 4],
        [9,  1, 1, 6],
        [10, 0, 2, 5],
        # B
        [1, 10, 2, 5],
        [0, 12, 2, 4],
        [1, 11, 1, 6],
        [0, 10, 2, 5],
    ], dtype=np.float32)
    tss_ad = AnnData(
        X=sp.csr_matrix(X),
        obs=obs,
        var=var,
    )
    import mudata
    with mudata.set_options(pull_on_update=False):
        ld.mod[TSS] = tss_ad
        ld.update()
    return ld


# ===========================================================================
# tl.alt_tss_test
# ===========================================================================


class TestAltTssTest:
    def test_runs_and_writes_payload(self, ld_with_tss):
        tl.alt_tss_test(ld_with_tss, "cluster", method="chi2")
        assert "alt_tss" in ld_with_tss.tss.uns
        payload = ld_with_tss.tss.uns["alt_tss"]
        assert payload["schema_version"] == "1.0"
        assert payload["source_modality"] == "tss"
        assert isinstance(payload["results"], pd.DataFrame)

    def test_significant_gene_detected(self, ld_with_tss):
        tl.alt_tss_test(
            ld_with_tss, "cluster", method="chi2",
            min_sites_per_gene=2, min_reads=5,
        )
        df = ld_with_tss.tss.uns["alt_tss"]["results"]
        # GENE_PLUS should be in the results — strong alt-TSS by design.
        assert "GENE_PLUS" in df.index.get_level_values("gene_id")
        gp = df.xs("GENE_PLUS", level="gene_id").iloc[0]
        # χ² with the designed contingency table is highly significant.
        assert gp["p_adj"] < 0.01

    def test_dirichlet_multinomial_runs(self, ld_with_tss):
        tl.alt_tss_test(ld_with_tss, "cluster", method="dirichlet_multinomial")
        df = ld_with_tss.tss.uns["alt_tss"]["results"]
        assert len(df) >= 1

    def test_fisher_runs(self, ld_with_tss):
        tl.alt_tss_test(ld_with_tss, "cluster", method="fisher")
        df = ld_with_tss.tss.uns["alt_tss"]["results"]
        assert len(df) >= 1

    def test_missing_groupby_raises(self, ld_with_tss):
        with pytest.raises(ValidationError, match="groupby"):
            tl.alt_tss_test(ld_with_tss, "not_a_column")

    def test_no_tss_modality_raises(self, ld_with_tss):
        from sclr._exceptions import ModalityMissingError
        del ld_with_tss.mod[TSS]
        with pytest.raises(ModalityMissingError):
            tl.alt_tss_test(ld_with_tss, "cluster")


# ===========================================================================
# tl.alt_tes_test (same modality contract → symmetric)
# ===========================================================================


class TestAltTesTest:
    def test_runs_on_tes(self, ld_with_tss):
        # Reuse the tss fixture's data shape but expose it as `tes`.
        tss_ad = ld_with_tss.mod[TSS]
        tes_var = tss_ad.var.rename(
            columns={
                "tss_position": "tes_position",
                "distance_to_annotated_tss": "distance_to_annotated_tes",
            },
        )
        tes_ad = AnnData(
            X=tss_ad.X.copy(), obs=tss_ad.obs.copy(), var=tes_var,
        )
        import mudata
        with mudata.set_options(pull_on_update=False):
            ld_with_tss.mod[TES] = tes_ad
            ld_with_tss.update()
        tl.alt_tes_test(ld_with_tss, "cluster", method="chi2")
        assert "alt_tes" in ld_with_tss.tes.uns


# ===========================================================================
# pl.tss_arch
# ===========================================================================


class TestTssArch:
    def test_renders_no_groupby(self, ld_with_tss):
        ax = pl.tss_arch(ld_with_tss, "GENE_PLUS", show=False)
        # Bars are matplotlib BarContainers → check there's ≥ 1 patch.
        assert any(getattr(c, "patches", []) for c in ax.containers)
        plt.close(ax.figure)

    def test_renders_per_group(self, ld_with_tss):
        ax = pl.tss_arch(
            ld_with_tss, "GENE_PLUS", groupby="cluster", show=False,
        )
        # Stacked: 2 group labels → 2 BarContainers
        assert len(ax.containers) == 2
        plt.close(ax.figure)

    def test_proportion_normalize_bars_sum_to_one(self, ld_with_tss):
        ax = pl.tss_arch(
            ld_with_tss, "GENE_PLUS",
            groupby="cluster", normalize="proportion",
            show=False,
        )
        # Each peak (bar position) total height across groups must be ≈ 1.
        # Pull heights from containers (sorted by x-position).
        per_peak_totals: dict[float, float] = {}
        for cont in ax.containers:
            for rect in cont.patches:
                x = rect.get_x() + rect.get_width() / 2
                per_peak_totals[round(x, 4)] = (
                    per_peak_totals.get(round(x, 4), 0.0) + rect.get_height()
                )
        for x, total in per_peak_totals.items():
            assert abs(total - 1.0) < 1e-5, (x, total)
        plt.close(ax.figure)

    def test_empty_gene_returns_axes(self, ld_with_tss):
        # GENE_MINUS has only 1 TSS peak; tss_arch still renders.
        ax = pl.tss_arch(ld_with_tss, "GENE_MINUS", show=False)
        assert ax is not None
        plt.close(ax.figure)

    def test_unknown_gene_raises(self, ld_with_tss):
        with pytest.raises(ValidationError, match="not in catalog"):
            pl.tss_arch(ld_with_tss, "BOGUS_GENE", show=False)

    def test_modality_validation(self, ld_with_tss):
        with pytest.raises(ValidationError, match="modality="):
            pl.tss_arch(ld_with_tss, "GENE_PLUS", modality="bad", show=False)


# ===========================================================================
# pl.browser tss_peaks panel
# ===========================================================================


class TestBrowserTssPeaks:
    def test_panel_renders(self, ld_with_tss):
        panels = pl.browser(
            ld_with_tss, "GENE_PLUS",
            panels=("tss_peaks", "tracks"),
            show=False,
        )
        assert "tss_peaks" in panels
        plt.close(panels["tracks"].figure)

    def test_tss_peaks_without_modality_raises(self, ld_with_tss):
        del ld_with_tss.mod[TSS]
        with pytest.raises(ValidationError, match="tss_peaks"):
            pl.browser(
                ld_with_tss, "GENE_PLUS",
                panels=("tss_peaks", "tracks"),
                show=False,
            )
