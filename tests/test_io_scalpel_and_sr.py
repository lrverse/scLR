"""Tests for ``read_scalpel`` (APA), ``read_visium_sr`` and ``attach_gene_sr``.

``read_visium_sr`` and ``attach_gene_sr`` build the short-read companion modality.

The APADGE.txt format is faithfully reproduced from
``SCALPEL/src/merge_DGE_PRED.R`` (row index = ``<gene>***<tx>``, columns
= barcodes, values = float ``tr_prob × counts``).
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, attach_gene_sr, read_scalpel, read_visium_sr
from sclr.bam.apa import VAR_APA_COLS
from sclr.core.readers import VAR_GENE_SR_COLS

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ldata_3cells():
    obs = pd.DataFrame(index=["cell_0001-1", "cell_0002-1", "cell_0003-1"])
    gene = AnnData(
        X=sp.csr_matrix(np.ones((3, 1), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=["GENE_A"]),
    )
    tx = AnnData(
        X=sp.csr_matrix(np.ones((3, 1), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=["ENST_A"]),
    )
    return LongData({"gene": gene, "transcript": tx})


@pytest.fixture
def scalpel_apadge_file(tmp_path):
    """Write a minimal SCALPEL APADGE.txt with 3 sites x 3 cells."""
    df = pd.DataFrame(
        {
            "cell_0001-1": [3.2, 0.0, 5.7],
            "cell_0002-1": [0.0, 4.1, 0.0],
            "cell_0003-1": [1.1, 0.0, 0.0],
        },
        index=pd.Index(
            ["MyoG***ENST00000000001",
             "MyoG***ENST00000000002",
             "Pax7***ENST00000000003"],
            name="gene_transcript",
        ),
    )
    f = tmp_path / "demo_APADGE.txt"
    df.to_csv(f, sep="\t")
    return f


# ---------------------------------------------------------------------------
# read_scalpel
# ---------------------------------------------------------------------------


class TestReadScalpel:
    def test_basic_file_input(self, scalpel_apadge_file):
        ad = read_scalpel(scalpel_apadge_file)
        assert isinstance(ad, AnnData)
        assert ad.n_obs == 3
        assert ad.n_vars == 3
        # Default int rounding turns 3.2 → 3, 5.7 → 6, 4.1 → 4, 1.1 → 1
        X = np.asarray(ad.X.todense(), dtype=np.int32)
        assert X[0, 0] == 3
        assert X[0, 2] == 6
        assert X[1, 1] == 4
        assert X[2, 0] == 1
        # var schema
        for col in VAR_APA_COLS:
            assert col in ad.var.columns, f"missing var col {col!r}"
        # gene_name / transcript_id / scalpel_id preserved for round-trip
        assert "scalpel_id" in ad.var.columns
        assert "gene_name" in ad.var.columns
        assert "transcript_id" in ad.var.columns
        # int_round True → sparse int32
        assert ad.X.dtype == np.int32
        # layers
        assert "counts" in ad.layers
        assert "proportion" in ad.layers

    def test_proportion_within_gene(self, scalpel_apadge_file):
        ad = read_scalpel(scalpel_apadge_file)
        # cell_0001-1 has counts 3 (MyoG t1), 0 (MyoG t2), 6 (Pax7 t3).
        # MyoG sum = 3, Pax7 sum = 6 → proportions: t1=1.0, t2=0.0, t3=1.0
        prop = np.asarray(ad.layers["proportion"].todense(), dtype=np.float32)
        c0 = list(ad.obs_names).index("cell_0001-1")
        var_idx = {v: i for i, v in enumerate(ad.var_names)}
        # Look up by gene_name then transcript.
        t1_idx = ad.var.index[(ad.var["gene_name"] == "MyoG") & (ad.var["transcript_id"] == "ENST00000000001")][0]
        t2_idx = ad.var.index[(ad.var["gene_name"] == "MyoG") & (ad.var["transcript_id"] == "ENST00000000002")][0]
        t3_idx = ad.var.index[(ad.var["gene_name"] == "Pax7") & (ad.var["transcript_id"] == "ENST00000000003")][0]
        assert prop[c0, var_idx[t1_idx]] == pytest.approx(1.0)
        assert prop[c0, var_idx[t2_idx]] == pytest.approx(0.0)
        assert prop[c0, var_idx[t3_idx]] == pytest.approx(1.0)

    def test_float_mode(self, scalpel_apadge_file):
        ad = read_scalpel(scalpel_apadge_file, int_round=False)
        X = np.asarray(ad.X.todense(), dtype=np.float32)
        # Float mode preserves original tr_counts (no rounding).
        assert X[0, 0] == pytest.approx(3.2)
        assert X[2, 0] == pytest.approx(1.1)

    def test_directory_autodetect(self, tmp_path, scalpel_apadge_file):
        # When path is a directory containing exactly one *_APADGE.txt,
        # the reader should find it without sample=.
        ad = read_scalpel(scalpel_apadge_file.parent)
        assert ad.n_vars == 3

    def test_directory_with_sample(self, tmp_path, scalpel_apadge_file):
        # Rename to add a second file; require sample= to disambiguate.
        second = tmp_path / "other_APADGE.txt"
        second.write_text(scalpel_apadge_file.read_text())
        with pytest.raises(ValueError, match="multiple"):
            read_scalpel(tmp_path)
        # Pin to the original via sample=
        ad = read_scalpel(tmp_path, sample="demo")
        assert ad.n_vars == 3

    def test_attach_to_ldata(self, scalpel_apadge_file, ldata_3cells):
        ad = read_scalpel(scalpel_apadge_file, ldata=ldata_3cells)
        assert ("apa" in ldata_3cells.mod)
        # Cells aligned to ldata.mod["gene"].obs_names order
        assert list(ldata_3cells.mod["apa"].obs_names) == list(ldata_3cells.mod["gene"].obs_names)
        assert ad is ldata_3cells.mod["apa"]

    def test_attach_with_missing_cells_uses_zero_rows(self, tmp_path, ldata_3cells):
        # SCALPEL output only covers 2 of the 3 ldata cells.
        df = pd.DataFrame(
            {
                "cell_0001-1": [5.0],
                "cell_0002-1": [10.0],
            },
            index=pd.Index(["MyoG***ENST_A"], name="gene_transcript"),
        )
        f = tmp_path / "subset_APADGE.txt"
        df.to_csv(f, sep="\t")
        read_scalpel(f, ldata=ldata_3cells)
        X = np.asarray(ldata_3cells.mod["apa"].X.todense(), dtype=np.int32).ravel()
        cells = list(ldata_3cells.mod["apa"].obs_names)
        assert X[cells.index("cell_0001-1")] == 5
        assert X[cells.index("cell_0002-1")] == 10
        # Missing cell got a zero row.
        assert X[cells.index("cell_0003-1")] == 0

    def test_attach_no_overlap_raises(self, tmp_path, ldata_3cells):
        # SCALPEL output uses entirely different barcodes — must raise.
        df = pd.DataFrame(
            {"OTHER_BC1-1": [5.0], "OTHER_BC2-1": [10.0]},
            index=pd.Index(["MyoG***ENST_A"], name="gene_transcript"),
        )
        f = tmp_path / "off_APADGE.txt"
        df.to_csv(f, sep="\t")
        with pytest.raises(ValueError, match="no overlap"):
            read_scalpel(f, ldata=ldata_3cells)

    def test_missing_separator_raises(self, tmp_path):
        df = pd.DataFrame(
            {"cell_0001-1": [1.0]},
            index=pd.Index(["malformed_no_separator"]),
        )
        f = tmp_path / "bad_APADGE.txt"
        df.to_csv(f, sep="\t")
        with pytest.raises(ValueError, match=r"\*\*\*"):
            read_scalpel(f)


# ---------------------------------------------------------------------------
# read_visium_sr + attach_gene_sr
# ---------------------------------------------------------------------------


def _write_mex(dir_path: Path, gene_ids, gene_names, barcodes, matrix):
    """Write a 10x MEX triplet (gz-compressed)."""
    dir_path.mkdir(parents=True, exist_ok=True)
    # barcodes.tsv.gz
    with gzip.open(dir_path / "barcodes.tsv.gz", "wt") as fh:
        fh.write("\n".join(barcodes) + "\n")
    # features.tsv.gz (gene_id, gene_name, feature_type)
    with gzip.open(dir_path / "features.tsv.gz", "wt") as fh:
        for gid, gn in zip(gene_ids, gene_names, strict=False):
            fh.write(f"{gid}\t{gn}\tGene Expression\n")
    # matrix.mtx.gz (features × cells, 1-based MM)
    n_feat, n_cell = len(gene_ids), len(barcodes)
    entries = []
    for i in range(n_feat):
        for j in range(n_cell):
            v = int(matrix[i, j])
            if v != 0:
                entries.append((i + 1, j + 1, v))
    with gzip.open(dir_path / "matrix.mtx.gz", "wt") as fh:
        fh.write("%%MatrixMarket matrix coordinate integer general\n")
        fh.write(f"{n_feat} {n_cell} {len(entries)}\n")
        for r, c, v in entries:
            fh.write(f"{r} {c} {v}\n")


class TestReadVisiumSr:
    def test_loads_filtered_matrix(self, tmp_path):
        outs = tmp_path / "outs"
        mex = outs / "filtered_feature_bc_matrix"
        gene_ids = ["ENSG_A", "ENSG_B", "ENSG_C"]
        gene_names = ["Gapdh", "Actb", "Pax7"]
        barcodes = ["cell_0001-1", "cell_0002-1", "cell_0003-1"]
        mat = np.array([[5, 0, 1], [0, 3, 0], [2, 2, 4]], dtype=np.int32)
        _write_mex(mex, gene_ids, gene_names, barcodes, mat)
        ad = read_visium_sr(outs)
        assert ad.n_obs == 3
        assert ad.n_vars == 3
        assert list(ad.var_names) == gene_ids
        assert list(ad.var["gene_name"]) == gene_names
        assert (ad.var["platform"] == "Illumina-Visium").all()
        # All VAR_GENE_SR_COLS columns present (even if empty).
        for col in VAR_GENE_SR_COLS:
            assert col in ad.var.columns

    def test_mex_dir_directly(self, tmp_path):
        mex = tmp_path / "filtered_feature_bc_matrix"
        _write_mex(mex, ["ENSG_A"], ["Gapdh"], ["cell_0001-1"], np.array([[7]]))
        ad = read_visium_sr(mex)
        assert ad.n_obs == 1
        assert ad.n_vars == 1

    def test_missing_filtered_dir_raises(self, tmp_path):
        outs = tmp_path / "outs"
        outs.mkdir()
        # Only raw_ exists.
        raw = outs / "raw_feature_bc_matrix"
        _write_mex(raw, ["ENSG_A"], ["A"], ["c1"], np.array([[1]]))
        with pytest.raises(FileNotFoundError, match="use_filtered"):
            read_visium_sr(outs, use_filtered=True)


class TestAttachGeneSr:
    def test_basic_attach(self, tmp_path, ldata_3cells):
        # Build an SR AnnData with matching cells.
        sr = AnnData(
            X=sp.csr_matrix(np.ones((3, 4), dtype=np.float32) * 2),
            obs=pd.DataFrame(index=["cell_0001-1", "cell_0002-1", "cell_0003-1"]),
            var=pd.DataFrame(index=[f"SR_GENE_{i}" for i in range(4)]),
        )
        attach_gene_sr(ldata_3cells, sr, platform="Illumina-Visium")
        assert ("gene_sr" in ldata_3cells.mod)
        assert list(ldata_3cells.mod["gene_sr"].obs_names) == list(
            ldata_3cells.mod["gene"].obs_names
        )
        assert (ldata_3cells.mod["gene_sr"].var["platform"] == "Illumina-Visium").all()
        for col in VAR_GENE_SR_COLS:
            assert col in ldata_3cells.mod["gene_sr"].var.columns

    def test_missing_cells_raise(self, ldata_3cells):
        # A cell the short-read library did not measure has no counts, not zero counts.
        sr = AnnData(
            X=sp.csr_matrix(np.ones((2, 4), dtype=np.float32) * 9),
            obs=pd.DataFrame(index=["cell_0001-1", "cell_0002-1"]),
            var=pd.DataFrame(index=[f"SR_GENE_{i}" for i in range(4)]),
        )
        with pytest.raises(ValueError, match="1 of 3 cells of mod\\['gene'\\] have no short-read row"):
            attach_gene_sr(ldata_3cells, sr)
        attach_gene_sr(ldata_3cells[["cell_0001-1", "cell_0002-1"]].copy(), sr)

    def test_rows_obs_and_awkward_obsm_follow_the_container_cells(self, ldata_3cells):
        ak = pytest.importorskip("awkward")
        cells = ["cell_0003-1", "cell_0001-1", "extra-1", "cell_0002-1"]
        sr = AnnData(
            X=sp.csr_matrix(np.arange(4, dtype=np.float32).reshape(4, 1)),
            obs=pd.DataFrame({"clone": cells}, index=cells),
            var=pd.DataFrame(index=["SR_A"]),
        )
        sr.obsm["airr"] = ak.Array([[{"locus": c}] for c in cells])
        out = attach_gene_sr(ldata_3cells, sr)
        assert list(out.obs_names) == list(ldata_3cells.mod["gene"].obs_names)
        assert list(out.obs["clone"]) == list(out.obs_names)
        assert [chains[0]["locus"] for chains in ak.to_list(out.obsm["airr"])] == list(out.obs_names)
        assert out.X.toarray().ravel().tolist() == [1.0, 3.0, 0.0]
        assert sr.n_obs == 4

    def test_barcode_suffix_must_be_fixed_upstream(self, ldata_3cells):
        # SR barcodes lack the LR "-1" suffix: no silent regex repair —
        # the caller renames, then the attach lines up.
        sr = AnnData(
            X=sp.csr_matrix(np.ones((3, 2), dtype=np.float32)),
            obs=pd.DataFrame(index=["cell_0001", "cell_0002", "cell_0003"]),
            var=pd.DataFrame(index=["SR_A", "SR_B"]),
        )
        with pytest.raises(ValueError, match="no short-read row"):
            attach_gene_sr(ldata_3cells, sr)
        sr.obs_names = sr.obs_names + "-1"
        attach_gene_sr(ldata_3cells, sr)
        assert "cell_0001-1" in ldata_3cells.mod["gene_sr"].obs_names

    def test_no_overlap_raises(self, ldata_3cells):
        sr = AnnData(
            X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
            obs=pd.DataFrame(index=["foreign_bc_1", "foreign_bc_2"]),
            var=pd.DataFrame(index=["SR_A"]),
        )
        with pytest.raises(ValueError, match="no short-read row"):
            attach_gene_sr(ldata_3cells, sr)
