"""Tests for the spatial + long-read joint readers.

Each reader is exercised with a stub LR reader and a small on-disk
coords / Space Ranger layout. ``read_visium_lr`` calls
``scanpy.read_visium`` internally, so the files it expects are written
to ``tmp_path``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData
from sclr.core.spatial_io import (
    read_slide_seq_lr,
    read_slide_tags,
    read_stereo_lr,
    read_visium_lr,
)

# ---------------------------------------------------------------------------
# Common: tiny LR reader factory
# ---------------------------------------------------------------------------


def _make_lr_ldata(cells: list[str]) -> LongData:
    obs = pd.DataFrame(index=cells)
    gene = AnnData(
        X=sp.csr_matrix(np.arange(len(cells) * 3, dtype=np.float32).reshape(len(cells), 3)),
        obs=obs,
        var=pd.DataFrame(index=["GENE1", "GENE2", "GENE3"]),
    )
    tx = AnnData(
        X=sp.csr_matrix(np.ones((len(cells), 4), dtype=np.float32) * 2),
        obs=obs,
        var=pd.DataFrame({"gene_id": ["GENE1", "GENE1", "GENE2", "GENE3"]},
                         index=["Tx_1a", "Tx_1b", "Tx_2", "Tx_3"]),
    )
    return LongData({"gene": gene, "transcript": tx})


def _stub_lr_reader(cells):
    def _read(path, **kwargs):
        return _make_lr_ldata(cells)
    return _read


# ---------------------------------------------------------------------------
# read_slide_seq_lr
# ---------------------------------------------------------------------------


class TestSlideSeqLr:
    def test_csv_coords(self, tmp_path):
        cells = ["BC_001-1", "BC_002-1", "BC_003-1"]
        coords_path = tmp_path / "beads.csv"
        pd.DataFrame({
            "barcode": cells,
            "x": [10.0, 20.0, 30.0],
            "y": [11.0, 21.0, 31.0],
        }).to_csv(coords_path, index=False)
        ld = read_slide_seq_lr(
            coords_path, "ignored_path",
            lr_reader=_stub_lr_reader(cells),
        )
        # Spatial coords on every modality.
        for mod_name in ("gene", "transcript"):
            assert "spatial" in ld.mod[mod_name].obsm
            coords = ld.mod[mod_name].obsm["spatial"]
            assert coords.shape == (3, 2)

    def test_require_all_spots_raises(self, tmp_path):
        cells = ["BC_001-1", "BC_002-1", "BC_003-1"]
        coords_path = tmp_path / "beads_short.csv"
        pd.DataFrame({
            "barcode": cells[:2], "x": [10.0, 20.0], "y": [1.0, 2.0],
        }).to_csv(coords_path, index=False)
        with pytest.raises(ValueError, match="have no coords"):
            read_slide_seq_lr(
                coords_path, "ignored",
                lr_reader=_stub_lr_reader(cells),
                require_all_spots=True,
            )

    def test_intersect_drops_missing(self, tmp_path):
        cells = ["BC_001-1", "BC_002-1", "BC_003-1"]
        coords_path = tmp_path / "beads_partial.csv"
        pd.DataFrame({
            "barcode": cells[:2], "x": [10.0, 20.0], "y": [1.0, 2.0],
        }).to_csv(coords_path, index=False)
        ld = read_slide_seq_lr(
            coords_path, "ignored",
            lr_reader=_stub_lr_reader(cells),
            require_all_spots=False,
        )
        # Only 2 cells retained (BC_003 was dropped).
        assert ld.n_obs == 2

    def test_custom_column_names(self, tmp_path):
        cells = ["BC_001-1", "BC_002-1", "BC_003-1"]
        coords_path = tmp_path / "beads_oddnames.csv"
        pd.DataFrame({
            "cell_id": cells,
            "X": [10.0, 20.0, 30.0],
            "Y": [11.0, 21.0, 31.0],
        }).to_csv(coords_path, index=False)
        ld = read_slide_seq_lr(
            coords_path, "ignored",
            lr_reader=_stub_lr_reader(cells),
            barcode_col="cell_id", x_col="X", y_col="Y",
        )
        assert ld.n_obs == 3

    def test_dataframe_coords_accepted(self):
        cells = ["BC_001-1", "BC_002-1", "BC_003-1"]
        coords_df = pd.DataFrame({
            "barcode": cells,
            "x": [10.0, 20.0, 30.0],
            "y": [11.0, 21.0, 31.0],
        })
        ld = read_slide_seq_lr(
            coords_df, "ignored",
            lr_reader=_stub_lr_reader(cells),
        )
        assert ld.n_obs == 3

    def test_lr_reader_returning_non_longdata_raises(self, tmp_path):
        coords_path = tmp_path / "beads.csv"
        pd.DataFrame({"barcode": ["A"], "x": [1.0], "y": [1.0]}).to_csv(
            coords_path, index=False)

        def bad_reader(path, **kw):
            return "not a longdata"
        with pytest.raises(ValueError, match="lr_reader must return"):
            read_slide_seq_lr(coords_path, "x", lr_reader=bad_reader)


# ---------------------------------------------------------------------------
# read_stereo_lr
# ---------------------------------------------------------------------------


class TestStereoLr:
    def test_tsv_coords(self, tmp_path):
        cells = ["bin_1", "bin_2", "bin_3"]
        coords_path = tmp_path / "stereo.tsv"
        pd.DataFrame({
            "barcode": cells, "x": [1.0, 2.0, 3.0], "y": [10.0, 20.0, 30.0],
        }).to_csv(coords_path, index=False, sep="\t")
        ld = read_stereo_lr(
            coords_path, "ignored",
            lr_reader=_stub_lr_reader(cells),
        )
        assert ld.n_obs == 3
        assert "spatial" in ld.mod["gene"].obsm


# ---------------------------------------------------------------------------
# read_slide_tags
# ---------------------------------------------------------------------------


class TestSlideTags:
    def test_snrna_only_returns_anndata(self, tmp_path):
        cells = ["nuc_1", "nuc_2", "nuc_3"]
        snrna = AnnData(
            X=sp.csr_matrix(np.ones((3, 5), dtype=np.float32)),
            obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(index=[f"GENE_{i}" for i in range(5)]),
        )
        snrna_path = tmp_path / "snrna.h5ad"
        snrna.write_h5ad(snrna_path)
        coords_path = tmp_path / "coords.csv"
        pd.DataFrame({
            "barcode": cells, "x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0],
        }).to_csv(coords_path, index=False)

        out = read_slide_tags(snrna_path, coords_path)
        assert isinstance(out, AnnData)
        assert "spatial" in out.obsm
        assert (out.var["platform"] == "10x-snRNA").all()

    def test_with_lr_returns_longdata(self, tmp_path):
        cells = ["nuc_1", "nuc_2", "nuc_3"]
        snrna = AnnData(
            X=sp.csr_matrix(np.ones((3, 5), dtype=np.float32)),
            obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(index=[f"GENE_{i}" for i in range(5)]),
        )
        snrna_path = tmp_path / "snrna.h5ad"
        snrna.write_h5ad(snrna_path)
        coords_path = tmp_path / "coords.csv"
        pd.DataFrame({
            "barcode": cells, "x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0],
        }).to_csv(coords_path, index=False)

        ld = read_slide_tags(
            snrna_path, coords_path,
            lr_path="ignored",
            lr_reader=_stub_lr_reader(cells),
        )
        assert isinstance(ld, LongData)
        assert ("gene_sr" in ld.mod)
        assert "spatial" in ld.mod["gene"].obsm

    def test_lr_cells_need_a_located_nucleus(self, tmp_path):
        # nuc_3 has an snRNA row but no coordinate, nuc_4 a coordinate but no snRNA row.
        snrna = AnnData(
            X=sp.csr_matrix(np.arange(15, dtype=np.float32).reshape(3, 5)),
            obs=pd.DataFrame(index=["nuc_1", "nuc_2", "nuc_3"]),
            var=pd.DataFrame(index=[f"GENE_{i}" for i in range(5)]),
        )
        snrna.write_h5ad(tmp_path / "snrna.h5ad")
        coords = pd.DataFrame({"barcode": ["nuc_1", "nuc_2", "nuc_4"], "x": [1.0, 2.0, 4.0], "y": [4.0, 5.0, 7.0]})
        ld = read_slide_tags(
            tmp_path / "snrna.h5ad", coords, lr_path="ignored",
            lr_reader=_stub_lr_reader(["nuc_4", "nuc_2", "nuc_3", "nuc_1"]),
        )
        assert list(ld.obs_names) == ["nuc_2", "nuc_1"]
        np.testing.assert_array_equal(ld.mod["gene_sr"].X.toarray(), snrna.X.toarray()[[1, 0]])
        for mod in ("gene", "transcript", "gene_sr"):
            np.testing.assert_array_equal(ld.mod[mod].obsm["spatial"], [[2.0, 5.0], [1.0, 4.0]])

        snrna[:2].write_h5ad(tmp_path / "located.h5ad")
        with pytest.raises(ValueError, match=r"1 cells have no located snRNA nucleus \(e\.g\. \['nuc_4'\]\)"):
            read_slide_tags(
                tmp_path / "located.h5ad", coords, lr_path="ignored",
                lr_reader=_stub_lr_reader(["nuc_1", "nuc_2", "nuc_4"]), require_all_spots=True,
            )

    def test_lr_path_without_reader_raises(self, tmp_path):
        snrna = AnnData(
            X=sp.csr_matrix(np.ones((1, 1), dtype=np.float32)),
            obs=pd.DataFrame(index=["X"]),
            var=pd.DataFrame(index=["G"]),
        )
        snrna_path = tmp_path / "snrna.h5ad"
        snrna.write_h5ad(snrna_path)
        coords_path = tmp_path / "coords.csv"
        pd.DataFrame({"barcode": ["X"], "x": [1.0], "y": [1.0]}).to_csv(
            coords_path, index=False)
        # lr_path supplied but lr_reader missing → still
        # works as SR-only path because we only check both when one is given.
        # Reverse: lr_reader without lr_path must raise.
        with pytest.raises(ValueError, match="lr_path"):
            read_slide_tags(snrna_path, coords_path,
                            lr_reader=_stub_lr_reader(["X"]))


# ---------------------------------------------------------------------------
# read_visium_lr (using scanpy.read_visium directly)
# ---------------------------------------------------------------------------


def _write_minimal_visium(outs_dir: Path, cells: list[str]) -> None:
    """Create a minimal Space Ranger outs/ tree readable by scanpy.read_visium.

    We need:
      - <outs>/filtered_feature_bc_matrix.h5  (the count matrix)
      - <outs>/spatial/tissue_positions.csv   (per-spot coords)
      - <outs>/spatial/scalefactors_json.json (image scale factors)
      - <outs>/spatial/tissue_hires_image.png AND tissue_lowres_image.png

    For our test we write a hand-rolled HDF5 in the 10x cellranger
    matrix format.
    """
    import h5py
    from PIL import Image  # type: ignore
    outs_dir.mkdir(parents=True, exist_ok=True)
    spatial_dir = outs_dir / "spatial"
    spatial_dir.mkdir(exist_ok=True)

    # filtered_feature_bc_matrix.h5
    n_cells = len(cells)
    n_genes = 5
    gene_names = [f"GENE_{i}" for i in range(n_genes)]
    feature_ids = [f"ENSG{i:08d}" for i in range(n_genes)]
    # 10x H5 format: shape is [n_features, n_barcodes] (genes, cells)
    # BUT the underlying CSR data/indices/indptr represent the matrix
    # in cells × genes orientation (scanpy swaps shape on read).
    counts_cells_x_genes = sp.csr_matrix(
        np.random.default_rng(0).integers(0, 5, (n_cells, n_genes)).astype(np.int32)
    )
    h5_path = outs_dir / "filtered_feature_bc_matrix.h5"
    with h5py.File(h5_path, "w") as h:
        m = h.create_group("matrix")
        m.create_dataset("barcodes", data=np.array(cells, dtype="S"))
        m.create_dataset("data", data=counts_cells_x_genes.data)
        m.create_dataset("indices", data=counts_cells_x_genes.indices.astype(np.int32))
        m.create_dataset("indptr", data=counts_cells_x_genes.indptr.astype(np.int32))
        m.create_dataset("shape", data=np.array([n_genes, n_cells], dtype=np.int32))
        feats = m.create_group("features")
        feats.create_dataset("id", data=np.array(feature_ids, dtype="S"))
        feats.create_dataset("name", data=np.array(gene_names, dtype="S"))
        feats.create_dataset(
            "feature_type", data=np.array(["Gene Expression"] * n_genes, dtype="S")
        )
        feats.create_dataset(
            "genome", data=np.array(["mm10"] * n_genes, dtype="S")
        )

    # spatial/tissue_positions.csv — Space Ranger v2 header
    # in_tissue, array_row, array_col, pxl_row_in_fullres, pxl_col_in_fullres
    pos = pd.DataFrame({
        "barcode": cells,
        "in_tissue": [1] * n_cells,
        "array_row": list(range(n_cells)),
        "array_col": list(range(n_cells)),
        "pxl_row_in_fullres": [100.0 * (i + 1) for i in range(n_cells)],
        "pxl_col_in_fullres": [200.0 * (i + 1) for i in range(n_cells)],
    })
    pos.to_csv(spatial_dir / "tissue_positions.csv", index=False)

    # scalefactors_json.json
    sf = {
        "tissue_hires_scalef": 0.1,
        "tissue_lowres_scalef": 0.05,
        "fiducial_diameter_fullres": 100.0,
        "spot_diameter_fullres": 50.0,
    }
    (spatial_dir / "scalefactors_json.json").write_text(json.dumps(sf))

    # Minimal 4×4 RGB tissue images.
    img = Image.new("RGB", (4, 4), color=(200, 100, 50))
    img.save(spatial_dir / "tissue_hires_image.png")
    img.save(spatial_dir / "tissue_lowres_image.png")


class TestVisiumLr:
    def test_full_round_trip(self, tmp_path):
        # 3 visium spots that match an LR LongData.
        cells = ["AAACCT-1", "AAACGA-1", "AAACTG-1"]
        outs = tmp_path / "outs"
        _write_minimal_visium(outs, cells)
        ld = read_visium_lr(
            outs, "ignored",
            lr_reader=_stub_lr_reader(cells),
            library_id="testlib",
        )
        assert isinstance(ld, LongData)
        # mod["gene_sr"] attached from Visium.
        assert ("gene_sr" in ld.mod)
        # Spatial coords mirrored to every modality.
        for mod in ("gene", "transcript", "gene_sr"):
            assert "spatial" in ld.mod[mod].obsm
            assert ld.mod[mod].obsm["spatial"].shape == (3, 2)
        # uns["spatial"] carries scalefactors / images.
        assert "spatial" in ld.uns
        assert "testlib" in ld.uns["spatial"]

    def test_lr_cells_off_the_spots(self, tmp_path):
        import scanpy as sc

        spots = ["AAACCT-1", "AAACGA-1", "AAACTG-1"]
        outs = tmp_path / "outs"
        _write_minimal_visium(outs, spots)
        lr_reader = _stub_lr_reader(["AAACTG-1", "OFFTIS-1", "AAACCT-1", "AAACGA-1"])
        ld = read_visium_lr(outs, "ignored", lr_reader=lr_reader, library_id="testlib")
        assert list(ld.obs_names) == ["AAACTG-1", "AAACCT-1", "AAACGA-1"]
        visium = sc.read_visium(outs, library_id="testlib")[ld.obs_names]
        np.testing.assert_array_equal(ld.mod["gene_sr"].X.toarray(), visium.X.toarray())
        for mod in ("gene", "transcript", "gene_sr"):
            np.testing.assert_array_equal(ld.mod[mod].obsm["spatial"], visium.obsm["spatial"])
        with pytest.raises(ValueError, match=r"1 cells have no coords row \(e\.g\. \['OFFTIS-1'\]\)"):
            read_visium_lr(outs, "ignored", lr_reader=lr_reader, library_id="testlib", require_all_spots=True)

    def test_rejects_non_longdata_lr(self, tmp_path):
        cells = ["AAACCT-1", "AAACGA-1", "AAACTG-1"]
        outs = tmp_path / "outs"
        _write_minimal_visium(outs, cells)

        def bad_reader(path, **kw):
            return None
        with pytest.raises(ValueError, match="lr_reader must return"):
            read_visium_lr(outs, "ignored", lr_reader=bad_reader,
                           library_id="testlib")
