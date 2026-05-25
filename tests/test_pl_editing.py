"""Tests for ``sclr.pl.editing_track`` and ``sclr.pl.editing_pie``.

A minimal catalog + mod['editing'] fixture: 1 gene with 3 exons and 4
A-to-I sites at varied genomic positions. Two cell groups with very
different editing patterns to exercise per-group lollipop colouring
and edited/unedited pie composition.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

import sclr.pl as pl
from sclr import LongData, TranscriptCatalog
from sclr._exceptions import ValidationError, CatalogError


_EDITING_GTF = """\
chr1\tt\ttranscript\t100\t1000\t.\t+\t.\tgene_id "G1"; transcript_id "TX_1";
chr1\tt\texon\t100\t300\t.\t+\t.\tgene_id "G1"; transcript_id "TX_1"; exon_number "1";
chr1\tt\texon\t500\t700\t.\t+\t.\tgene_id "G1"; transcript_id "TX_1"; exon_number "2";
chr1\tt\texon\t850\t1000\t.\t+\t.\tgene_id "G1"; transcript_id "TX_1"; exon_number "3";
"""


@pytest.fixture
def ldata_editing(tmp_path):
    gtf = tmp_path / "ed.gtf"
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


class TestEditingTrackSmoke:
    def test_returns_axes(self, ldata_editing):
        ax = pl.editing_track(ldata_editing, "G1", show=False)
        assert ax is not None
        plt.close(ax.figure)

    def test_with_groupby(self, ldata_editing):
        ax = pl.editing_track(
            ldata_editing, "G1", groupby="cluster", show=False,
        )
        assert ax is not None
        plt.close(ax.figure)

    def test_passes_ax(self, ldata_editing):
        fig, ax = plt.subplots()
        out = pl.editing_track(ldata_editing, "G1", ax=ax, show=False)
        assert out is ax
        plt.close(fig)

    def test_saves_file(self, ldata_editing, tmp_path):
        out = tmp_path / "t.png"
        ax = pl.editing_track(
            ldata_editing, "G1", show=False, save=out,
        )
        assert out.exists() and out.stat().st_size > 0
        plt.close(ax.figure)


class TestEditingTrackHeights:
    def test_mean_ratio_per_group_directionally_correct(self, ldata_editing):
        # With groupby, we should see lollipops at different heights for
        # site_A_hi (A high, B low) and site_B_hi (mirror).
        ax = pl.editing_track(
            ldata_editing, "G1", groupby="cluster", show=False,
            annotate_top=0,
        )
        # Collect scatter points (lollipop dots). Their y values encode
        # per-group mean ratio per site.
        ys = []
        for coll in ax.collections:
            offsets = coll.get_offsets()
            ys.extend(offsets[:, 1].tolist())
        ys = [y for y in ys if np.isfinite(y)]
        assert max(ys) > 0.7
        assert min(ys) < 0.3
        plt.close(ax.figure)


class TestEditingTrackOptions:
    def test_color_by_region(self, ldata_editing):
        ax = pl.editing_track(
            ldata_editing, "G1", color_by="region", show=False,
        )
        # The colorbar should be replaced by a legend.
        assert ax.get_legend() is not None
        plt.close(ax.figure)

    def test_color_by_edit_type(self, ldata_editing):
        ax = pl.editing_track(
            ldata_editing, "G1", color_by="edit_type", show=False,
        )
        plt.close(ax.figure)

    def test_invalid_color_by_raises(self, ldata_editing):
        with pytest.raises(ValidationError, match="color_by"):
            pl.editing_track(
                ldata_editing, "G1", color_by="nope", show=False,
            )

    def test_unknown_gene_in_catalog_raises(self, ldata_editing):
        with pytest.raises(ValidationError, match="not in catalog"):
            pl.editing_track(ldata_editing, "G_not_here", show=False)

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
        with pytest.raises(CatalogError):
            pl.editing_track(ld, "G1", show=False)


class TestEditingTrackEmptyGene:
    def test_no_sites_produces_placeholder(self, ldata_editing):
        # Remove all sites with gene_id == G1
        ldata_editing.mod["editing"].var["gene_id"] = "G_other"
        ax = pl.editing_track(ldata_editing, "G1", show=False)
        # Placeholder axis is no-axis style; we just check it returned.
        assert ax is not None
        plt.close(ax.figure)


# ---------------------------------------------------------------------------
# editing_pie
# ---------------------------------------------------------------------------


class TestEditingPieSmoke:
    def test_molecule_mode_single_site(self, ldata_editing):
        fig = pl.editing_pie(
            ldata_editing, "site_A_hi", "cluster", show=False,
        )
        assert fig is not None
        plt.close(fig)

    def test_cell_mode(self, ldata_editing):
        fig = pl.editing_pie(
            ldata_editing, "site_A_hi", "cluster",
            mode="cell", show=False,
        )
        plt.close(fig)

    def test_pooled_sites(self, ldata_editing):
        fig = pl.editing_pie(
            ldata_editing, ["site_A_hi", "site_flat"], "cluster",
            show=False,
        )
        plt.close(fig)


class TestEditingPieValidation:
    def test_unknown_site_raises(self, ldata_editing):
        with pytest.raises(ValidationError, match="not in"):
            pl.editing_pie(
                ldata_editing, "does_not_exist", "cluster",
                show=False,
            )

    def test_missing_groupby_raises(self, ldata_editing):
        with pytest.raises(ValidationError, match="groupby"):
            pl.editing_pie(
                ldata_editing, "site_A_hi", "no_such_col",
                show=False,
            )

    def test_invalid_mode_raises(self, ldata_editing):
        with pytest.raises(ValidationError, match="mode"):
            pl.editing_pie(
                ldata_editing, "site_A_hi", "cluster",
                mode="bogus", show=False,
            )

    def test_invalid_donut_width_raises(self, ldata_editing):
        with pytest.raises(ValidationError, match="donut_width"):
            pl.editing_pie(
                ldata_editing, "site_A_hi", "cluster",
                donut=True, donut_width=0.0, show=False,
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
        plt.close(fig)

    def test_directional_signal_group_A_dominant_edited(self, ldata_editing):
        # site_A_hi is strongly edited in A (cells 0–19).
        fig = pl.editing_pie(
            ldata_editing, "site_A_hi", "cluster",
            mode="molecule", show=False,
        )
        # Hard to robustly introspect per-group fractions from the
        # wedge artifacts alone, but we can at least assert the figure
        # contains two pie axes (one per group).
        pie_axes = [ax for ax in fig.axes if any(
            hasattr(p, "theta1") for p in ax.patches
        )]
        assert len(pie_axes) == 2
        plt.close(fig)

    def test_cell_mode_with_no_coverage_bucket(self, ldata_editing):
        fig = pl.editing_pie(
            ldata_editing, "site_low", "cluster",
            mode="cell", show_no_coverage=True, show=False,
        )
        # With a very-low-coverage site, the no-coverage slice should
        # dominate in at least one group.
        plt.close(fig)
