"""Tests for ``sclr.pl.editing_track`` and ``sclr.pl.editing_pie``.

A minimal catalog + mod['editing'] fixture: 1 gene with 3 exons and 4
A-to-I sites at varied genomic positions. Two cell groups with very
different editing patterns to exercise per-group lollipop colouring
and edited/unedited pie composition.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, TranscriptCatalog, pl

_EDITING_GTF = """\
chr1\tt\ttranscript\t100\t1000\t.\t+\t.\tgene_id "G1"; transcript_id "TX_1";
chr1\tt\texon\t100\t300\t.\t+\t.\tgene_id "G1"; transcript_id "TX_1"; exon_number "1";
chr1\tt\texon\t500\t700\t.\t+\t.\tgene_id "G1"; transcript_id "TX_1"; exon_number "2";
chr1\tt\texon\t850\t1000\t.\t+\t.\tgene_id "G1"; transcript_id "TX_1"; exon_number "3";
"""


@pytest.fixture(scope="module")
def ldata_editing(tmp_path_factory):
    gtf = tmp_path_factory.mktemp("pl_editing") / "ed.gtf"
    gtf.write_text(_EDITING_GTF)
    cat = TranscriptCatalog.from_gtf(gtf)

    n_cells = 40
    cells = [f"c_{i}" for i in range(n_cells)]
    cluster = ["A"] * 20 + ["B"] * 20

    # Four sites with different editing patterns
    site_ids = ["site_A_hi", "site_B_hi", "site_flat", "site_low"]
    var = pd.DataFrame(
        {
            "chrom": ["chr1"] * 4,
            "pos": [180, 600, 920, 250],
            "strand": ["+"] * 4,
            "ref_base": ["A"] * 4,
            "alt_base": ["G"] * 4,
            "gene_id": ["G1"] * 4,
            "transcript_ids": ["TX_1"] * 4,
            "region": ["UTR5", "CDS", "CDS", "UTR5"],
            "coverage_min": [1, 1, 1, 1],
        },
        index=site_ids,
    )

    # Layers: edited / unedited integer counts. Set up:
    #   site_A_hi: A=mostly edited, B=mostly unedited
    #   site_B_hi: B=mostly edited, A=mostly unedited
    #   site_flat: both ~50/50
    #   site_low:  near-zero coverage everywhere
    rng = np.random.default_rng(2)
    edited = np.zeros((n_cells, 4), dtype=np.int32)
    unedited = np.zeros((n_cells, 4), dtype=np.int32)
    for i in range(n_cells):
        is_A = i < 20
        # site_A_hi
        if is_A:
            edited[i, 0] = rng.integers(5, 10)
            unedited[i, 0] = rng.integers(0, 2)
        else:
            edited[i, 0] = rng.integers(0, 2)
            unedited[i, 0] = rng.integers(5, 10)
        # site_B_hi (mirror)
        if is_A:
            edited[i, 1] = rng.integers(0, 2)
            unedited[i, 1] = rng.integers(5, 10)
        else:
            edited[i, 1] = rng.integers(5, 10)
            unedited[i, 1] = rng.integers(0, 2)
        # site_flat
        edited[i, 2] = rng.integers(3, 7)
        unedited[i, 2] = rng.integers(3, 7)
        # site_low — zeros mostly; tiny coverage in a handful of cells
        if i % 6 == 0:
            edited[i, 3] = 1
            unedited[i, 3] = 1

    total = (edited + unedited).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(total > 0, edited / total, np.nan).astype(np.float32)
    var["coverage_min"] = total.min(axis=0).astype(np.int64)

    editing_ad = AnnData(
        X=ratio,
        obs=pd.DataFrame({"cluster": cluster}, index=cells),
        var=var,
        layers={
            "edited": sp.csr_matrix(edited),
            "unedited": sp.csr_matrix(unedited),
        },
    )

    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, 1), dtype=np.float32)),
        obs=pd.DataFrame({"cluster": cluster}, index=cells),
        var=pd.DataFrame(
            {"gene_name": ["sym_G1"]},
            index=["G1"],
        ),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones((n_cells, 1), dtype=np.float32)),
        obs=pd.DataFrame({"cluster": cluster}, index=cells),
        var=pd.DataFrame({"gene_id": ["G1"]}, index=["TX_1"]),
    )
    return LongData(
        {"gene": gene_ad, "transcript": tx_ad, "editing": editing_ad},
        catalog=cat,
    )


# ---------------------------------------------------------------------------
# editing_track
# ---------------------------------------------------------------------------


from ggplot2_py.plot import GGPlot, ggplot_build


class TestEditingTrackSmoke:
    def test_returns_ggplot(self, ldata_editing):
        p = pl.editing_track(ldata_editing, "G1")
        assert isinstance(p, GGPlot)
        ggplot_build(p)

    def test_saves_file(self, ldata_editing, tmp_path):
        out = tmp_path / "t.png"
        pl.editing_track(ldata_editing, "G1", save=out)
        assert out.exists()
        assert out.stat().st_size > 0


class TestEditingTrackHeights:
    def test_mean_ratio_per_group_directionally_correct(self, ldata_editing):
        # site_A_hi (A high, B low) and site_B_hi (mirror) → per-group mean
        # ratios should span a high (>0.7) and a low (<0.3) value.
        p = pl.editing_track(ldata_editing, "G1", groupby="cluster")
        built = ggplot_build(p)
        ys = []
        for d in built.data:
            if d is not None and "yend" in d.columns:
                ys += [float(v) for v in d["yend"] if np.isfinite(v)]
        assert max(ys) > 0.7
        assert min(ys) < 0.3


class TestEditingTrackOptions:
    def test_color_by_region(self, ldata_editing):
        p = pl.editing_track(ldata_editing, "G1", color_by="region")
        assert isinstance(p, GGPlot)
        ggplot_build(p)

    def test_color_by_edit_type(self, ldata_editing):
        p = pl.editing_track(ldata_editing, "G1", color_by="edit_type")
        assert isinstance(p, GGPlot)
        ggplot_build(p)

    def test_invalid_color_by_raises(self, ldata_editing):
        with pytest.raises(ValueError, match="color_by"):
            pl.editing_track(
                ldata_editing, "G1", color_by="nope",
            )

    def test_unknown_gene_in_catalog_raises(self, ldata_editing):
        with pytest.raises(ValueError, match="not in catalog"):
            pl.editing_track(ldata_editing, "G_not_here")

    def test_missing_modality_raises(self):
        ld = LongData({
            "gene": AnnData(
                X=np.zeros((2, 1), dtype=np.float32),
                obs=pd.DataFrame(index=["c0", "c1"]),
                var=pd.DataFrame(index=["G1"]),
            ),
            "transcript": AnnData(
                X=np.zeros((2, 1), dtype=np.float32),
                obs=pd.DataFrame(index=["c0", "c1"]),
                var=pd.DataFrame({"gene_id": ["G1"]}, index=["T1"]),
            ),
        })
        with pytest.raises(ValueError, match=r"ldata\.catalog is required"):
            pl.editing_track(ld, "G1")


class TestEditingTrackEmptyGene:
    def test_no_sites_raises(self, ldata_editing):
        # no editing sites for the gene → ValueError, not an empty figure
        ld = ldata_editing.copy()
        ld.mod["editing"].var["gene_id"] = "G_other"
        with pytest.raises(ValueError, match="no editing sites"):
            pl.editing_track(ld, "G1")


# ---------------------------------------------------------------------------
# editing_pie
# ---------------------------------------------------------------------------


class TestEditingPieSmoke:
    def test_pooled_sites(self, ldata_editing):
        fig = pl.editing_pie(
            ldata_editing, ["site_A_hi", "site_flat"], "cluster",
            show=False,
        )
        edited_frac = {}
        for ax in fig.axes:
            wedges = [c for c in ax.patches if hasattr(c, "theta1")]
            if not wedges:
                continue
            spans = [(w.theta2 - w.theta1) / 360.0 for w in wedges]
            assert abs(sum(spans) - 1.0) < 1e-6
            edited_frac[ax.get_title()] = spans[0]
        assert set(edited_frac) == {"A", "B"}
        assert edited_frac["A"] > 0.6
        assert edited_frac["B"] < 0.45
        assert edited_frac["A"] > edited_frac["B"]


class TestEditingPieValidation:
    def test_unknown_site_raises(self, ldata_editing):
        with pytest.raises(ValueError, match="not in"):
            pl.editing_pie(
                ldata_editing, "does_not_exist", "cluster",
                show=False,
            )

    def test_missing_groupby_raises(self, ldata_editing):
        with pytest.raises(ValueError, match="groupby"):
            pl.editing_pie(
                ldata_editing, "site_A_hi", "no_such_col",
                show=False,
            )


class TestEditingPieComposition:
    def test_molecule_mode_proportions_sum_to_one(self, ldata_editing):
        fig = pl.editing_pie(
            ldata_editing, "site_A_hi", "cluster",
            show=False,
        )
        for ax in fig.axes:
            wedges = [c for c in ax.patches if hasattr(c, "theta1")]
            if not wedges:
                continue
            spans = [(w.theta2 - w.theta1) / 360.0 for w in wedges]
            assert abs(sum(spans) - 1.0) < 1e-6

    def test_directional_signal_group_A_dominant_edited(self, ldata_editing):
        # site_A_hi is strongly edited in A (cells 0–19) and unedited in B.
        fig = pl.editing_pie(ldata_editing, "site_A_hi", "cluster", show=False)
        edited_frac = {}
        for ax in fig.axes:
            wedges = [c for c in ax.patches if hasattr(c, "theta1")]
            if wedges:
                edited_frac[ax.get_title()] = (wedges[0].theta2 - wedges[0].theta1) / 360.0
        assert set(edited_frac) == {"A", "B"}
        assert edited_frac["A"] > 0.7
        assert edited_frac["B"] < 0.3
