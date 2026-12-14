"""Tests for ``attach_spatial``, ``read_visium_lr``, and ``read_slide_tags``."""

from __future__ import annotations

import gzip
import json
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp
from anndata import AnnData
from PIL import Image

from sclr import LongData, attach_spatial, read_slide_tags, read_visium_lr


def _make_lr_ldata(cells: list[str]) -> LongData:
    obs = pd.DataFrame(index=cells)
    gene = AnnData(
        X=sp.csr_matrix(np.arange(len(cells) * 3, dtype=np.float32).reshape(len(cells), 3)),
        obs=obs,
        var=pd.DataFrame(index=["ENSG00000000", "ENSG00000001", "ENSG00000002"]),
    )
    tx = AnnData(
        X=sp.csr_matrix(np.ones((len(cells), 3), dtype=np.float32) * 2),
        obs=obs,
        var=pd.DataFrame(
            {"gene_id": ["ENSG00000000", "ENSG00000001", "ENSG00000002"]},
            index=["Tx_0", "Tx_1", "Tx_2"],
        ),
    )
    ld = LongData({"gene": gene, "transcript": tx})
    ld.obs["raw_barcode"] = list(ld.obs_names)
    return ld


def _stub_lr_reader(cells: list[str]):
    def _read(_path, **_kwargs):
        return _make_lr_ldata(cells)
    return _read


class TestAttachSpatial:
    def test_slideseq_bead_locations_and_imagerow_col_axis_order(self, tmp_path):
        cells = ["BC1", "BC2", "BC3"]
        bead_csv = tmp_path / "BeadLocationsForR.csv"
        pd.DataFrame({
            "barcodes": cells,
            "xcoord": [10.0, 20.0, 30.0],
            "ycoord": [11.0, 21.0, 31.0],
        }).to_csv(bead_csv, index=False)

        ld = attach_spatial(_make_lr_ldata(cells), bead_csv)
        assert ld.obsm["spatial"].dtype == np.float64
        for mod in ("gene", "transcript"):
            np.testing.assert_array_equal(
                ld.mod[mod].obsm["spatial"],
                [[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]],
            )

        # imagecol = horizontal X (col 0), imagerow = vertical Y (col 1)
        img_df = pd.DataFrame({"barcode": ["BC1"], "imagerow": [100.0], "imagecol": [200.0]})
        ld_img = attach_spatial(_make_lr_ldata(["BC1"]), img_df)
        np.testing.assert_array_equal(ld_img.obsm["spatial"], [[200.0, 100.0]])

    def test_h5ad_coords_and_barcode_transform(self, tmp_path):
        cells_lr = ["AAACCT", "AAACGA"]
        ad = AnnData(
            X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
            obs=pd.DataFrame(index=["AAACCT-1", "AAACGA-1"]),
            var=pd.DataFrame(index=["G1"]),
        )
        ad.obsm["spatial"] = np.array([[5, 6], [7, 8]], dtype=np.int64)
        h5ad = tmp_path / "stereo_cellbin.h5ad"
        ad.write_h5ad(h5ad)

        ld = attach_spatial(
            _make_lr_ldata(cells_lr),
            h5ad,
            require_all=True,
            barcode_transform=lambda bc: bc.removesuffix("-1"),
        )
        assert ld.obsm["spatial"].dtype == np.float64
        np.testing.assert_array_equal(ld.obsm["spatial"], [[5.0, 6.0], [7.0, 8.0]])

    def test_partial_nan_in_y_or_inf_rejected(self):
        cells = ["BC1", "BC2"]
        bad_y = pd.DataFrame({"barcode": cells, "x": [1.0, 2.0], "y": [10.0, np.nan]})
        with pytest.raises(ValueError, match="no finite coords row"):
            attach_spatial(_make_lr_ldata(cells), bad_y, require_all=True)
        ld_sub = attach_spatial(_make_lr_ldata(cells), bad_y, require_all=False)
        assert list(ld_sub.obs_names) == ["BC1"]

        bad_inf = pd.DataFrame({"barcode": cells, "x": [np.inf, 2.0], "y": [10.0, 20.0]})
        with pytest.raises(ValueError, match="no finite coords row"):
            attach_spatial(_make_lr_ldata(cells), bad_inf, require_all=True)


def _write_visium_outs(
    outs_dir: Path,
    cells: list[str],
    *,
    use_h5: bool = True,
    v1_positions: bool = False,
    with_images: bool = True,
    library_attr: str | None = "LIB1",
) -> None:
    spatial_dir = outs_dir / "spatial"
    spatial_dir.mkdir(parents=True, exist_ok=True)
    n_cells, n_genes = len(cells), 4
    gene_ids = [f"ENSG{i:08d}" for i in range(n_genes)]
    gene_names = [f"GENE_{i}" for i in range(n_genes)]
    mat = np.random.default_rng(0).integers(0, 5, (n_cells, n_genes)).astype(np.int32)

    if use_h5:
        csr = sp.csr_matrix(mat)
        with h5py.File(outs_dir / "filtered_feature_bc_matrix.h5", "w") as h:
            if library_attr is not None:
                h.attrs["library_ids"] = np.array([library_attr.encode()])
                h.attrs["software_version"] = b"spaceranger-2.1.0"
            m = h.create_group("matrix")
            m.create_dataset("barcodes", data=np.array(cells, dtype="S"))
            m.create_dataset("data", data=csr.data)
            m.create_dataset("indices", data=csr.indices.astype(np.int32))
            m.create_dataset("indptr", data=csr.indptr.astype(np.int32))
            m.create_dataset("shape", data=np.array([n_genes, n_cells], dtype=np.int32))
            fg = m.create_group("features")
            fg.create_dataset("id", data=np.array(gene_ids, dtype="S"))
            fg.create_dataset("name", data=np.array(gene_names, dtype="S"))
            fg.create_dataset("feature_type", data=np.array(["Gene Expression"] * n_genes, dtype="S"))
    else:
        mex = outs_dir / "filtered_feature_bc_matrix"
        mex.mkdir()
        with gzip.open(mex / "barcodes.tsv.gz", "wt") as fh:
            fh.write("\n".join(cells) + "\n")
        with gzip.open(mex / "features.tsv.gz", "wt") as fh:
            for gid, gn in zip(gene_ids, gene_names, strict=True):
                fh.write(f"{gid}\t{gn}\tGene Expression\n")
        tmp_mtx = mex / "matrix.mtx"
        scipy.io.mmwrite(str(tmp_mtx), sp.coo_matrix(mat.T))
        with open(tmp_mtx, "rb") as src, gzip.open(mex / "matrix.mtx.gz", "wb") as dst:
            dst.write(src.read())
        tmp_mtx.unlink()

    pos = pd.DataFrame({
        "barcode": cells,
        "in_tissue": [1] * n_cells,
        "array_row": list(range(n_cells)),
        "array_col": list(range(n_cells)),
        "pxl_row_in_fullres": [100 * (i + 1) for i in range(n_cells)],
        "pxl_col_in_fullres": [200 * (i + 1) for i in range(n_cells)],
    })
    if v1_positions:
        pos.to_csv(spatial_dir / "tissue_positions_list.csv", index=False, header=False)
    else:
        pos.to_csv(spatial_dir / "tissue_positions.csv", index=False)

    (spatial_dir / "scalefactors_json.json").write_text(
        json.dumps({"tissue_hires_scalef": 0.1, "tissue_lowres_scalef": 0.05})
    )
    if with_images:
        img = Image.new("RGB", (4, 4), color=(200, 100, 50))
        img.save(spatial_dir / "tissue_hires_image.png")
        img.save(spatial_dir / "tissue_lowres_image.png")


class TestVisiumLr:
    def test_h5_and_mex_zero_warnings_and_unified_gene_sr_schema(self, tmp_path):
        cells = ["AAACCT-1", "AAACGA-1", "AAACTG-1"]
        outs_h5 = tmp_path / "outs_h5"
        outs_mex = tmp_path / "outs_mex"
        _write_visium_outs(outs_h5, cells, use_h5=True, v1_positions=False, with_images=True)
        _write_visium_outs(outs_mex, cells, use_h5=False, v1_positions=True, with_images=False)

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            ld_h5 = read_visium_lr(outs_h5, "ignored", lr_reader=_stub_lr_reader(cells))
            ld_mex = read_visium_lr(outs_mex, "ignored", lr_reader=_stub_lr_reader(cells))
        assert not [w for w in rec if issubclass(w.category, FutureWarning)]

        assert "LIB1" in ld_h5.uns["spatial"]
        assert "hires" in ld_h5.uns["spatial"]["LIB1"]["images"]
        assert "outs_mex" in ld_mex.uns["spatial"]
        assert ld_mex.uns["spatial"]["outs_mex"]["images"] == {}

        expected_xy = np.array([[200.0, 100.0], [400.0, 200.0], [600.0, 300.0]])
        for ld in (ld_h5, ld_mex):
            assert list(ld.mod["gene_sr"].var_names) == [f"ENSG{i:08d}" for i in range(4)]
            assert list(ld.mod["gene_sr"].var["gene_name"]) == [f"GENE_{i}" for i in range(4)]
            assert "biotype" not in ld.mod["gene_sr"].var.columns
            assert ld.obsm["spatial"].dtype == np.float64
            for mod in ("gene", "transcript", "gene_sr"):
                assert ld.mod[mod].obsm["spatial"].dtype == np.float64
                np.testing.assert_array_equal(ld.mod[mod].obsm["spatial"], expected_xy)
        np.testing.assert_array_equal(ld_h5.mod["gene_sr"].X.toarray(), ld_mex.mod["gene_sr"].X.toarray())

    def test_barcode_transform_and_off_spot_cells(self, tmp_path):
        spots = ["AAACCT-1", "AAACGA-1", "AAACTG-1"]
        outs = tmp_path / "outs"
        _write_visium_outs(outs, spots, use_h5=True, with_images=False, library_attr=None)

        lr_bare = _stub_lr_reader(["AAACTG", "OFFTIS", "AAACCT", "AAACGA"])
        ld = read_visium_lr(
            outs, "ignored", lr_reader=lr_bare, barcode_transform=lambda bc: bc.removesuffix("-1"),
        )
        assert list(ld.obs_names) == ["AAACTG", "AAACCT", "AAACGA"]
        with pytest.raises(ValueError, match="1 cells have no finite coords row"):
            read_visium_lr(
                outs, "ignored", lr_reader=lr_bare,
                barcode_transform=lambda bc: bc.removesuffix("-1"),
                require_all_spots=True,
            )


class TestSlideTags:
    def _write_snrna(self, tmp_path: Path, cells: list[str]) -> Path:
        ad = AnnData(
            X=sp.csr_matrix(np.ones((len(cells), 2), dtype=np.float32)),
            obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(index=["ENSG1", "ENSG2"]),
        )
        p = tmp_path / "snrna.h5ad"
        ad.write_h5ad(p)
        return p

    def test_snrna_only_and_with_lr_and_scp_columns(self, tmp_path):
        cells = ["N1", "N2", "N3"]
        snrna_p = self._write_snrna(tmp_path, cells)
        coords_p = tmp_path / "spatial.csv"
        pd.DataFrame({"NAME": cells[:2], "X": [1.0, 2.0], "Y": [10.0, 20.0]}).to_csv(coords_p, index=False)

        sn = read_slide_tags(snrna_p, coords_p, platform="Slide-tags-snRNA")
        assert isinstance(sn, AnnData)
        assert sn.n_obs == 2
        assert sn.obsm["spatial"].dtype == np.float64
        assert (sn.var["platform"] == "Slide-tags-snRNA").all()

        ld = read_slide_tags(snrna_p, coords_p, lr_path="x", lr_reader=_stub_lr_reader(cells))
        assert isinstance(ld, LongData)
        assert ld.n_obs == 2
        assert "gene_sr" in ld.mod

    def test_zero_overlap_y_nan_and_unpaired_lr_args_raise(self, tmp_path):
        snrna_p = self._write_snrna(tmp_path, ["N1", "N2"])
        disjoint = pd.DataFrame({"barcode": ["OTHER"], "x": [1.0], "y": [2.0]})
        with pytest.raises(ValueError, match="no overlap"):
            read_slide_tags(snrna_p, disjoint)

        bad_y = pd.DataFrame({"barcode": ["N1", "N2"], "x": [1.0, 2.0], "y": [10.0, np.nan]})
        with pytest.raises(ValueError, match="no finite coords"):
            read_slide_tags(snrna_p, bad_y, require_all_spots=True)

        good = pd.DataFrame({"barcode": ["N1"], "x": [1.0], "y": [2.0]})
        with pytest.raises(ValueError, match="must be passed together"):
            read_slide_tags(snrna_p, good, lr_path="only_path")
        with pytest.raises(ValueError, match="must be passed together"):
            read_slide_tags(snrna_p, good, lr_reader=_stub_lr_reader(["N1"]))
