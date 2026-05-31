"""Tests for the remaining T3 surface:

- T3.3 ``pp.mirror_obsm`` / ``pp.concat_sections`` / ``pp.align_sections``
- T3.4 ``pl.spatial_isoform`` / ``pl.spatial_isoform_pie``
- T3.5 ``tl.celltype_isoform_matrix`` / ``tl.region_isoform_marker``
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # headless

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

import sclr  # noqa: F401  (registers subpackages)
import sclr.pl as pl
import sclr.pp as pp
import sclr.tl as tl
from sclr import LongData
from sclr.bam.junction import VAR_JUNCTION_COLS


# ---------------------------------------------------------------------------
# Common section fixture builder
# ---------------------------------------------------------------------------


def _make_section(label: str, n_cells: int = 5, seed: int = 0) -> LongData:
    rng = np.random.default_rng(seed)
    cells = [f"{label}_c{i}" for i in range(n_cells)]
    obs = pd.DataFrame(index=cells)
    gene = AnnData(
        X=sp.csr_matrix(rng.poisson(3, (n_cells, 3)).astype(np.float32)),
        obs=obs,
        var=pd.DataFrame(index=["G1", "G2", "G3"]),
    )
    tx = AnnData(
        X=sp.csr_matrix(rng.poisson(2, (n_cells, 4)).astype(np.float32)),
        obs=obs,
        var=pd.DataFrame({"gene_id": ["G1", "G1", "G2", "G3"]},
                         index=["T1a", "T1b", "T2", "T3"]),
    )
    ld = LongData({"gene": gene, "transcript": tx})
    # Per-section coords on a 100x100 patch.
    coords = rng.uniform(0, 100, (n_cells, 2)).astype(np.float64)
    ld.mod["gene"].obsm["spatial"] = coords
    pp.mirror_obsm(ld, "spatial")
    return ld


# ---------------------------------------------------------------------------
# T3.3 — mirror_obsm
# ---------------------------------------------------------------------------


class TestMirrorObsm:
    def test_module_level_function_equiv(self):
        ld = _make_section("A")
        # Clear obsm on a non-gene modality, then mirror.
        del ld.mod["transcript"].obsm["spatial"]
        pp.mirror_obsm(ld)
        assert "spatial" in ld.mod["transcript"].obsm

    def test_noop_when_key_absent(self):
        ld = _make_section("A")
        del ld.mod["gene"].obsm["spatial"]
        # No exception even though gene has no spatial.
        pp.mirror_obsm(ld, key="spatial")


# ---------------------------------------------------------------------------
# T3.3 — concat_sections
# ---------------------------------------------------------------------------


class TestConcatSections:
    def test_basic_dict(self):
        a = _make_section("A")
        b = _make_section("B")
        merged = pp.concat_sections({"A": a, "B": b})
        assert merged.n_obs == 10
        # batch_key populated
        assert set(merged.mod["gene"].obs["section"]) == {"A", "B"}
        # obs_names disambiguated by suffix
        assert all(n.endswith("-A") or n.endswith("-B")
                   for n in merged.mod["gene"].obs_names)
        # uns carries section roster
        assert merged.uns["sections"] == ["A", "B"]

    def test_basic_list_default_labels(self):
        a = _make_section("A")
        b = _make_section("B")
        merged = pp.concat_sections([a, b])
        assert set(merged.mod["gene"].obs["section"]) == {"S0", "S1"}

    def test_outer_join_pads_missing_vars(self):
        a = _make_section("A")
        # B has a different transcript set
        b_cells = [f"B_c{i}" for i in range(3)]
        obs = pd.DataFrame(index=b_cells)
        b_gene = AnnData(
            X=sp.csr_matrix(np.ones((3, 3), dtype=np.float32)),
            obs=obs, var=pd.DataFrame(index=["G1", "G2", "G3"]),
        )
        # B has a unique transcript "T_NEW"
        b_tx = AnnData(
            X=sp.csr_matrix(np.ones((3, 2), dtype=np.float32)),
            obs=obs,
            var=pd.DataFrame({"gene_id": ["G1", "G_NEW"]},
                             index=["T1a", "T_NEW"]),
        )
        b = LongData({"gene": b_gene, "transcript": b_tx})
        b.mod["gene"].obsm["spatial"] = np.zeros((3, 2))
        pp.mirror_obsm(b, "spatial")
        merged = pp.concat_sections({"A": a, "B": b}, join="outer")
        # Outer join → union of vars across sections
        assert "T_NEW" in set(merged.mod["transcript"].var_names)
        assert "T1b" in set(merged.mod["transcript"].var_names)  # only in A

    def test_inner_join_keeps_intersection(self):
        a = _make_section("A")
        # B with a non-overlapping transcript set
        b_cells = [f"B_c{i}" for i in range(3)]
        obs = pd.DataFrame(index=b_cells)
        b_gene = AnnData(
            X=sp.csr_matrix(np.ones((3, 3), dtype=np.float32)),
            obs=obs, var=pd.DataFrame(index=["G1", "G2", "G3"]),
        )
        b_tx = AnnData(
            X=sp.csr_matrix(np.ones((3, 2), dtype=np.float32)),
            obs=obs,
            var=pd.DataFrame({"gene_id": ["G1", "G_NEW"]},
                             index=["T1a", "T_NEW"]),
        )
        b = LongData({"gene": b_gene, "transcript": b_tx})
        b.mod["gene"].obsm["spatial"] = np.zeros((3, 2))
        pp.mirror_obsm(b, "spatial")
        merged = pp.concat_sections({"A": a, "B": b}, join="inner")
        # Inner: only T1a survives in tx
        assert set(merged.mod["transcript"].var_names) == {"T1a"}

    def test_reset_coords_shifts_sections(self):
        a = _make_section("A", seed=1)
        b = _make_section("B", seed=2)
        merged = pp.concat_sections(
            {"A": a, "B": b},
            reset_coords=True, coord_offset_axis="x",
        )
        coords = merged.mod["gene"].obsm["spatial"]
        mask_a = merged.mod["gene"].obs["section"] == "A"
        mask_b = merged.mod["gene"].obs["section"] == "B"
        # Section A starts at x=0; section B starts to the right of A's max.
        assert coords[mask_a, 0].min() == pytest.approx(0.0)
        assert coords[mask_b, 0].min() >= coords[mask_a, 0].max() * 0.999

    def test_no_offset_preserves_overlap(self):
        a = _make_section("A", seed=1)
        b = _make_section("B", seed=2)
        merged = pp.concat_sections({"A": a, "B": b}, reset_coords=False)
        # Both still in [0, 100] range — they overlap.
        coords = merged.mod["gene"].obsm["spatial"]
        assert coords[:, 0].max() <= 100.5

    def test_modality_mismatch_raises(self):
        a = _make_section("A")
        # B without transcript — but LongData requires it; build by hand.
        b_cells = [f"B_c{i}" for i in range(3)]
        b_gene = AnnData(
            X=sp.csr_matrix(np.ones((3, 3), dtype=np.float32)),
            obs=pd.DataFrame(index=b_cells),
            var=pd.DataFrame(index=["G1", "G2", "G3"]),
        )
        b_tx = AnnData(
            X=sp.csr_matrix(np.ones((3, 2), dtype=np.float32)),
            obs=pd.DataFrame(index=b_cells),
            var=pd.DataFrame({"gene_id": ["G1", "G_NEW"]},
                             index=["T1a", "T_NEW"]),
        )
        # Add a junction to B that A doesn't have.
        from sclr.bam.junction import VAR_JUNCTION_COLS
        jc_var = pd.DataFrame(
            {col: [""] for col in VAR_JUNCTION_COLS}, index=["chr1:1-10:+"]
        )
        jc_var["start"] = 1
        jc_var["end"] = 10
        jc_var["chrom"] = "chr1"
        jc_var["strand"] = "+"
        jc = AnnData(
            X=sp.csr_matrix(np.ones((3, 1), dtype=np.float32)),
            obs=pd.DataFrame(index=b_cells),
            var=jc_var,
        )
        b = LongData({"gene": b_gene, "transcript": b_tx, "junction": jc})
        with pytest.raises(ValueError, match="modality set"):
            pp.concat_sections({"A": a, "B": b})


# ---------------------------------------------------------------------------
# T3.3 — align_sections
# ---------------------------------------------------------------------------


class TestAlignSections:
    def test_min_distance_centers(self):
        a = _make_section("A", seed=1)
        b = _make_section("B", seed=2)
        # Shift B's coords way off so centering is detectable.
        b.mod["gene"].obsm["spatial"] = b.mod["gene"].obsm["spatial"] + np.array([1000.0, 0])
        pp.mirror_obsm(b, "spatial")
        merged = pp.concat_sections({"A": a, "B": b}, reset_coords=False)
        pp.align_sections(merged, method="min_distance", reference="A")
        coords = merged.mod["gene"].obsm["spatial"]
        labels = merged.mod["gene"].obs["section"]
        c_a = coords[(labels == "A").to_numpy()].mean(axis=0)
        c_b = coords[(labels == "B").to_numpy()].mean(axis=0)
        # Centroids should now coincide.
        assert np.allclose(c_a, c_b)

    def test_min_distance_default_reference(self):
        a = _make_section("A", seed=1)
        b = _make_section("B", seed=2)
        merged = pp.concat_sections({"A": a, "B": b}, reset_coords=False)
        # No reference= → first section
        pp.align_sections(merged, method="min_distance")
        # Doesn't crash; result attached.
        assert "spatial" in merged.mod["gene"].obsm

    def test_paste_raises_not_implemented(self):
        a = _make_section("A", seed=1)
        b = _make_section("B", seed=2)
        merged = pp.concat_sections({"A": a, "B": b}, reset_coords=False)
        with pytest.raises(NotImplementedError, match="paste"):
            pp.align_sections(merged, method="paste")

    def test_unknown_method_raises(self):
        a = _make_section("A", seed=1)
        b = _make_section("B", seed=2)
        merged = pp.concat_sections({"A": a, "B": b}, reset_coords=False)
        with pytest.raises(ValueError, match="expected"):
            pp.align_sections(merged, method="bogus")

    def test_missing_batch_key_raises(self):
        a = _make_section("A", seed=1)
        with pytest.raises(ValueError, match="no column 'section'"):
            pp.align_sections(a, method="min_distance")


# ---------------------------------------------------------------------------
# T3.4 — pl.spatial_isoform / spatial_isoform_pie
# ---------------------------------------------------------------------------


class TestSpatialIsoform:
    def test_basic_isoform_facet(self):
        ld = _make_section("A", n_cells=20, seed=10)
        fig = pl.spatial_isoform(ld, "G1", show=False)
        # Two isoforms of G1 → two panels (+ colorbars).
        assert any("T1a" in ax.get_title() for ax in fig.axes)
        plt.close(fig)

    def test_section_facet(self):
        a = _make_section("A", n_cells=10, seed=1)
        b = _make_section("B", n_cells=10, seed=2)
        merged = pp.concat_sections({"A": a, "B": b}, reset_coords=False)
        fig = pl.spatial_isoform(
            merged, "G1", facet="section", show=False,
        )
        titles = [ax.get_title() for ax in fig.axes]
        assert any("A" == t for t in titles)
        assert any("B" == t for t in titles)
        plt.close(fig)

    def test_region_facet(self):
        ld = _make_section("A", n_cells=10, seed=1)
        ld.mod["gene"].obs["region"] = (["cortex"] * 5 + ["striatum"] * 5)
        fig = pl.spatial_isoform(ld, "G1", facet="region", show=False)
        plt.close(fig)

    def test_psi_normalize(self):
        ld = _make_section("A", n_cells=10, seed=1)
        fig = pl.spatial_isoform(ld, "G1", normalize="psi", show=False)
        plt.close(fig)

    def test_no_isoforms_raises(self):
        ld = _make_section("A")
        with pytest.raises(ValueError, match="no transcripts"):
            pl.spatial_isoform(ld, "NONEXISTENT_GENE", show=False)

    def test_missing_coords_raises(self):
        ld = _make_section("A")
        del ld.mod["transcript"].obsm["spatial"]
        with pytest.raises(ValueError, match="spatial"):
            pl.spatial_isoform(ld, "G1", show=False)

    def test_unknown_facet_raises(self):
        ld = _make_section("A")
        with pytest.raises(ValueError, match="facet="):
            pl.spatial_isoform(ld, "G1", facet="bogus", show=False)


class TestSpatialIsoformPie:
    def test_basic(self):
        ld = _make_section("A", n_cells=10, seed=1)
        ax = pl.spatial_isoform_pie(ld, "G1", show=False)
        # Pies are Wedge patches — at least some drawn.
        from matplotlib.patches import Wedge
        wedges = [p for p in ax.patches if isinstance(p, Wedge)]
        assert len(wedges) > 0
        plt.close(ax.figure)

    def test_top_n_capped(self):
        ld = _make_section("A", n_cells=10, seed=1)
        # Force G1 to have 2 isoforms (it already does); cap to 1 → top1 + other
        ax = pl.spatial_isoform_pie(ld, "G1", top_n=1, show=False)
        plt.close(ax.figure)


# ---------------------------------------------------------------------------
# T3.5 — tl.celltype_isoform_matrix
# ---------------------------------------------------------------------------


class TestCelltypeIsoformMatrix:
    def test_sum_grouping(self):
        ld = _make_section("A", n_cells=12, seed=1)
        ld.mod["gene"].obs["cell_type"] = (["X"] * 6 + ["Y"] * 6)
        df = tl.celltype_isoform_matrix(ld, celltype_key="cell_type")
        assert set(df.index) == {"X", "Y"}
        assert list(df.columns) == ["T1a", "T1b", "T2", "T3"]
        # Sum matches per-celltype manual sum.
        X_x = (
            ld.mod["transcript"].X.toarray()[(ld.mod["gene"].obs["cell_type"] == "X").to_numpy()].sum(axis=0)
        )
        assert np.allclose(df.loc["X"].values, X_x)

    def test_region_multiindex(self):
        ld = _make_section("A", n_cells=12, seed=1)
        ld.mod["gene"].obs["cell_type"] = (["X"] * 6 + ["Y"] * 6)
        ld.mod["gene"].obs["region"] = (["L"] * 3 + ["R"] * 3 + ["L"] * 3 + ["R"] * 3)
        df = tl.celltype_isoform_matrix(
            ld, celltype_key="cell_type", region_key="region",
        )
        # MultiIndex (celltype, region) with 4 unique pairs.
        assert isinstance(df.index, pd.MultiIndex)
        assert df.shape[0] == 4

    def test_mean_psi(self):
        ld = _make_section("A", n_cells=10, seed=1)
        ld.mod["gene"].obs["cell_type"] = (["X"] * 5 + ["Y"] * 5)
        df = tl.celltype_isoform_matrix(
            ld, celltype_key="cell_type", agg="mean_psi",
        )
        # PSI values are in [0, 1] (NaN-safe).
        v = df.values[~np.isnan(df.values)]
        assert np.all((v >= 0) & (v <= 1))

    def test_writes_to_uns(self):
        ld = _make_section("A", n_cells=6, seed=1)
        ld.mod["gene"].obs["cell_type"] = (["X"] * 3 + ["Y"] * 3)
        tl.celltype_isoform_matrix(ld, celltype_key="cell_type",
                                   key_added="cim")
        assert "cim" in ld.uns

    def test_missing_celltype_raises(self):
        ld = _make_section("A")
        with pytest.raises(ValueError, match="cell_type"):
            tl.celltype_isoform_matrix(ld, celltype_key="cell_type")


# ---------------------------------------------------------------------------
# T3.5 — tl.region_isoform_marker
# ---------------------------------------------------------------------------


def _build_die_ready(n_per_group: int = 40, seed: int = 7):
    """Build a LongData where region matters for isoform usage."""
    rng = np.random.default_rng(seed)
    cells = [f"c{i}" for i in range(n_per_group * 2)]
    region = ["cortex"] * n_per_group + ["striatum"] * n_per_group
    obs = pd.DataFrame({"region": region, "cell_type": "neuron"}, index=cells)
    # G0: 3 isoforms; cortex favors T0_0, striatum favors T0_2.
    X = np.zeros((len(cells), 3), dtype=np.float32)
    for i in range(n_per_group):
        X[i, 0] = rng.poisson(30); X[i, 1] = rng.poisson(2); X[i, 2] = rng.poisson(2)
    for i in range(n_per_group, n_per_group * 2):
        X[i, 0] = rng.poisson(2); X[i, 1] = rng.poisson(2); X[i, 2] = rng.poisson(30)
    tx = AnnData(
        X=sp.csr_matrix(X),
        obs=obs,
        var=pd.DataFrame({"gene_id": ["G0", "G0", "G0"]},
                         index=["T0_0", "T0_1", "T0_2"]),
    )
    gene = AnnData(
        X=sp.csr_matrix(np.zeros((len(cells), 1), dtype=np.float32)),
        obs=obs, var=pd.DataFrame(index=["G0"]),
    )
    return LongData({"gene": gene, "transcript": tx})


class TestRegionIsoformMarker:
    def test_die_finds_region_marker(self):
        ld = _build_die_ready()
        tl.region_isoform_marker(ld, groupby="region", method="die")
        res = ld.mod["gene"].uns["region_isoform_marker"]["results"]
        # G0 should be significant between cortex and striatum.
        g0 = res.xs("G0", level="gene_id").iloc[0]
        assert g0["p_adj"] < 1e-3

    def test_restrict_to_celltype(self):
        ld = _build_die_ready()
        # Distribute cell types ACROSS regions so restricting still leaves
        # both regions populated (otherwise DIE has only 1 group → raises).
        # Fixture is 40 cortex (rows 0..39) then 40 striatum (rows 40..79).
        n_half = ld.n_obs // 2
        celltype = (
            ["neuron"] * (n_half // 2) + ["microglia"] * (n_half // 2)  # cortex
            + ["neuron"] * (n_half // 2) + ["microglia"] * (n_half // 2)  # striatum
        )
        ld.mod["gene"].obs["cell_type"] = celltype
        tl.region_isoform_marker(
            ld, groupby="region", restrict_to_celltype="neuron",
        )
        res = ld.mod["gene"].uns["region_isoform_marker"]["results"]
        assert len(res) >= 1

    def test_wilcoxon_path(self):
        ld = _build_die_ready()
        tl.region_isoform_marker(
            ld, groupby="region", method="wilcoxon",
        )
        # scanpy's rank_genes_groups stashes its result under the
        # selected modality (default transcript). region_isoform_marker
        # only writes to gene.uns for the DIE path (where the test is
        # gene-axis); the wilcoxon path produces transcript-axis
        # results and therefore stays on the transcript modality.
        assert "region_isoform_marker" in ld.mod["transcript"].uns

    def test_unknown_method_raises(self):
        ld = _build_die_ready()
        with pytest.raises(ValueError, match="method="):
            tl.region_isoform_marker(ld, groupby="region", method="bogus")

    def test_restrict_to_celltype_unknown_raises(self):
        ld = _build_die_ready()
        with pytest.raises(ValueError, match="celltype"):
            tl.region_isoform_marker(
                ld, groupby="region",
                restrict_to_celltype="NOTACELL", celltype_key="cell_type",
            )
