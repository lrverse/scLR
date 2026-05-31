"""Tests for IsoQuant, wf-single-cell, Scywalker, sicelore readers.

Each test constructs a tiny but format-faithful synthetic output
directory in ``tmp_path`` and exercises the corresponding reader. We
verify shape, modality contract, and round-trip of cell barcodes.

These cover the readers we cannot easily test against real data
(we have FLAMES output only on this machine).
"""

from __future__ import annotations

import gzip
import io as _io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp

import sclr


# ---------------------------------------------------------------------------
# Common helpers for synthesizing pipeline output
# ---------------------------------------------------------------------------


def _make_counts(n_features: int, n_cells: int, seed: int) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    return sp.csr_matrix(
        rng.poisson(1.5, size=(n_features, n_cells)).astype(np.float32)
    )


def _write_mtx_gz(path: Path, mat: sp.csr_matrix) -> None:
    buf = _io.BytesIO()
    scipy.io.mmwrite(buf, mat)
    with gzip.open(path, "wb") as fh:
        fh.write(buf.getvalue())


def _write_mtx_plain(path: Path, mat: sp.csr_matrix) -> None:
    scipy.io.mmwrite(str(path), mat)


def _write_lines_gz(path: Path, lines: list[str]) -> None:
    with gzip.open(path, "wt") as fh:
        fh.write("\n".join(lines) + "\n")


def _write_lines(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n")


def _zstd_compress(data: bytes) -> bytes:
    import zstandard

    cctx = zstandard.ZstdCompressor()
    return cctx.compress(data)


# ===========================================================================
# IsoQuant
# ===========================================================================


def _make_isoquant_dir(tmp_path: Path, prefix: str = "sample1") -> Path:
    d = tmp_path / "isoquant"
    d.mkdir()
    n_genes, n_tx, n_cells = 30, 60, 20
    barcodes = [f"BC_{i:03d}" for i in range(n_cells)]
    gene_features = [f"ENSG{i:08d}" for i in range(n_genes)]
    tx_features = [f"ENST{i:08d}" for i in range(n_tx)]

    _write_mtx_plain(
        d / f"{prefix}.gene_grouped_counts.matrix.mtx",
        _make_counts(n_genes, n_cells, seed=10),
    )
    _write_lines(d / f"{prefix}.gene_grouped_counts.features.tsv", gene_features)
    _write_lines(d / f"{prefix}.gene_grouped_counts.barcodes.tsv", barcodes)

    _write_mtx_plain(
        d / f"{prefix}.transcript_grouped_counts.matrix.mtx",
        _make_counts(n_tx, n_cells, seed=11),
    )
    _write_lines(d / f"{prefix}.transcript_grouped_counts.features.tsv", tx_features)
    _write_lines(d / f"{prefix}.transcript_grouped_counts.barcodes.tsv", barcodes)

    return d


class TestIsoQuant:
    def test_full_load(self, tmp_path):
        d = _make_isoquant_dir(tmp_path)
        ld = sclr.read_isoquant(d)
        assert ld.n_obs == 20
        assert ld.mod["gene"].n_vars == 30
        assert ld.mod["transcript"].n_vars == 60
        assert list(ld.mod["gene"].obs_names) == list(ld.mod["transcript"].obs_names)

    def test_autodetect_prefix(self, tmp_path):
        d = _make_isoquant_dir(tmp_path, prefix="mysample")
        ld = sclr.read_isoquant(d)  # no prefix arg
        assert ld.n_obs == 20

    def test_multiple_prefixes_raise(self, tmp_path):
        d = _make_isoquant_dir(tmp_path, prefix="s1")
        # add a second triplet with another prefix
        other = tmp_path / "more"
        other.mkdir()
        d2 = _make_isoquant_dir(other, prefix="s2")
        for p in d2.iterdir():
            p.rename(d / p.name)
        with pytest.raises(ValueError, match="multiple IsoQuant prefixes"):
            sclr.read_isoquant(d)

    def test_explicit_prefix(self, tmp_path):
        d = _make_isoquant_dir(tmp_path, prefix="explicit")
        ld = sclr.read_isoquant(d, prefix="explicit")
        assert ld.n_obs == 20

    def test_missing_triplet_raises(self, tmp_path):
        d = _make_isoquant_dir(tmp_path)
        (d / "sample1.gene_grouped_counts.features.tsv").unlink()
        with pytest.raises(FileNotFoundError, match="incomplete"):
            sclr.read_isoquant(d)


# ===========================================================================
# wf-single-cell (10x MEX layout)
# ===========================================================================


def _make_wf_dir(tmp_path: Path, alias: str = "sample1", matrix_type: str = "processed") -> Path:
    root = tmp_path / "wf_single_cell"
    sample = root / alias
    sample.mkdir(parents=True)

    n_genes, n_tx, n_cells = 25, 50, 15
    barcodes = [f"AAA{i:05d}-1" for i in range(n_cells)]
    gene_features = [f"ENSG{i:08d}\tGENE{i}\tGene Expression" for i in range(n_genes)]
    tx_features = [f"ENST{i:08d}\tTX{i}\tGene Expression" for i in range(n_tx)]

    for kind, n_feat, feats, seed in [
        ("gene", n_genes, gene_features, 20),
        ("transcript", n_tx, tx_features, 21),
    ]:
        sub = sample / f"{alias}.{kind}_{matrix_type}_feature_bc_matrix"
        sub.mkdir()
        _write_mtx_gz(sub / "matrix.mtx.gz", _make_counts(n_feat, n_cells, seed=seed))
        _write_lines_gz(sub / "barcodes.tsv.gz", barcodes)
        _write_lines_gz(sub / "features.tsv.gz", feats)
    return root


class TestWfSingleCell:
    def test_full_load(self, tmp_path):
        root = _make_wf_dir(tmp_path)
        ld = sclr.read_wf_single_cell(root)
        assert ld.n_obs == 15
        assert ld.mod["gene"].n_vars == 25
        assert ld.mod["transcript"].n_vars == 50

    def test_alias_autodetect_root(self, tmp_path):
        root = _make_wf_dir(tmp_path, alias="solo")
        ld = sclr.read_wf_single_cell(root)
        assert ld.n_obs == 15

    def test_explicit_alias(self, tmp_path):
        root = _make_wf_dir(tmp_path, alias="myrun")
        ld = sclr.read_wf_single_cell(root, alias="myrun")
        assert ld.n_obs == 15

    def test_raw_variant(self, tmp_path):
        root = _make_wf_dir(tmp_path, matrix_type="raw")
        ld = sclr.read_wf_single_cell(root, matrix_type="raw")
        assert ld.n_obs == 15

    def test_missing_mex_raises(self, tmp_path):
        root = _make_wf_dir(tmp_path)
        # remove a file from the MEX dir
        sample = root / "sample1"
        gene_dir = sample / "sample1.gene_processed_feature_bc_matrix"
        (gene_dir / "matrix.mtx.gz").unlink()
        with pytest.raises(FileNotFoundError, match="MEX triplet incomplete"):
            sclr.read_wf_single_cell(root)


# ===========================================================================
# Scywalker (zstd-compressed TSV)
# ===========================================================================


def _make_scywalker_dir(tmp_path: Path, sample: str = "S1", filtered: bool = True) -> Path:
    """Synthesize a scywalker output directory matching the documented
    long-form schema (see scywalker README.md): one row per (cell, feature)
    pair, with cell barcode in the ``cell`` column, the feature id in
    ``gene_id`` / ``transcript_id``, and per-count-flavor count columns.
    """
    d = tmp_path / "scywalker"
    d.mkdir()
    state = "filtered" if filtered else "raw"
    n_cells = 12
    cells = [f"CB_{i:03d}" for i in range(n_cells)]
    gene_ids = [f"ENSG{i:08d}" for i in range(20)]
    tx_ids = [f"ENST{i:08d}" for i in range(40)]

    # Gene long-form TSV: columns documented in scywalker/README.md
    #   gene_id, cell, count, nicount, maxcount, uniquecount
    gene_rng = np.random.default_rng(30)
    gene_rows = []
    for gid in gene_ids:
        for c in cells:
            v = int(gene_rng.poisson(1.5))
            if v == 0:
                continue
            gene_rows.append(f"{gid}\t{c}\t{v}\t{v}\t{v}\t{v}")
    gene_header = "gene_id\tcell\tcount\tnicount\tmaxcount\tuniquecount\n"
    gene_tsv = gene_header + "\n".join(gene_rows) + "\n"
    (d / f"sc_gene_counts_{state}-isoquant_sc-sminimap2_splice-{sample}.tsv.zst").write_bytes(
        _zstd_compress(gene_tsv.encode())
    )

    # Isoform long-form TSV: documented columns are
    #   transcript_id, cell, counts_weighed, counts_unique, counts_strict, ...
    iso_rng = np.random.default_rng(31)
    iso_rows = []
    for tid in tx_ids:
        for c in cells:
            v = float(iso_rng.poisson(1.0))
            if v == 0:
                continue
            iso_rows.append(f"{tid}\t{c}\t{v:.1f}\t{v:.1f}\t{v:.1f}")
    iso_header = "transcript_id\tcell\tcounts_weighed\tcounts_unique\tcounts_strict\n"
    iso_tsv = iso_header + "\n".join(iso_rows) + "\n"
    (d / f"sc_isoform_counts_{state}-isoquant_sc-sminimap2_splice-{sample}.tsv.zst").write_bytes(
        _zstd_compress(iso_tsv.encode())
    )
    return d


class TestScywalker:
    def test_full_load(self, tmp_path):
        d = _make_scywalker_dir(tmp_path)
        ld = sclr.read_scywalker(d)
        assert ld.n_obs == 12
        assert ld.mod["gene"].n_vars == 20
        assert ld.mod["transcript"].n_vars == 40

    def test_autodetect_sample(self, tmp_path):
        d = _make_scywalker_dir(tmp_path, sample="onlysample")
        ld = sclr.read_scywalker(d)
        assert ld.n_obs == 12

    def test_explicit_sample(self, tmp_path):
        d = _make_scywalker_dir(tmp_path, sample="explicit")
        ld = sclr.read_scywalker(d, sample="explicit")
        assert ld.n_obs == 12

    def test_raw_variant(self, tmp_path):
        d = _make_scywalker_dir(tmp_path, filtered=False)
        ld = sclr.read_scywalker(d, filtered=False)
        assert ld.n_obs == 12

    def test_missing_sample_raises(self, tmp_path):
        d = _make_scywalker_dir(tmp_path, sample="S1")
        with pytest.raises(FileNotFoundError):
            sclr.read_scywalker(d, sample="NOT_A_SAMPLE")


# ===========================================================================
# sicelore — includes a junction matrix
# ===========================================================================


def _make_sicelore_dir(tmp_path: Path, prefix: str = "run1") -> Path:
    d = tmp_path / "sicelore"
    d.mkdir()
    n_cells = 10
    cells = [f"CELL_{i:03d}" for i in range(n_cells)]
    rng = np.random.default_rng(40)

    def _wide_tsv(features: list[str], path: Path, lam: float, seed: int) -> None:
        df = pd.DataFrame(
            np.random.default_rng(seed).poisson(lam, size=(len(features), n_cells)),
            index=features, columns=cells,
        )
        df.to_csv(path, sep="\t", index_label="feature_id")

    _wide_tsv([f"ENSG{i:08d}" for i in range(15)], d / f"{prefix}_genematrix.txt", 2.0, 41)
    _wide_tsv([f"ENST{i:08d}" for i in range(30)], d / f"{prefix}_isomatrix.txt", 1.0, 42)
    _wide_tsv(
        [f"chr1:{i*100}-{i*100+50}:+" for i in range(20)],
        d / f"{prefix}_juncmatrix.txt", 0.5, 43,
    )
    return d


class TestSicelore:
    def test_full_load_includes_junctions(self, tmp_path):
        d = _make_sicelore_dir(tmp_path)
        ld = sclr.read_sicelore(d)
        assert ld.n_obs == 10
        assert ld.mod["gene"].n_vars == 15
        assert ld.mod["transcript"].n_vars == 30
        assert ("junction" in ld.mod)
        assert ld.mod["junction"].n_vars == 20

    def test_autodetect_prefix(self, tmp_path):
        d = _make_sicelore_dir(tmp_path, prefix="only")
        ld = sclr.read_sicelore(d)
        assert ("junction" in ld.mod)

    def test_load_without_junctions(self, tmp_path):
        d = _make_sicelore_dir(tmp_path)
        ld = sclr.read_sicelore(d, load_junctions=False)
        assert not ("junction" in ld.mod)

    def test_missing_junction_file_raises_when_requested(self, tmp_path):
        d = _make_sicelore_dir(tmp_path)
        (d / "run1_juncmatrix.txt").unlink()
        with pytest.raises(FileNotFoundError, match="junction matrix"):
            sclr.read_sicelore(d, load_junctions=True)

    def test_barcodes_aligned_across_three_modalities(self, tmp_path):
        d = _make_sicelore_dir(tmp_path)
        ld = sclr.read_sicelore(d)
        assert (
            list(ld.mod["gene"].obs_names)
            == list(ld.mod["transcript"].obs_names)
            == list(ld.mod["junction"].obs_names)
        )

    def test_junction_var_names_preserved(self, tmp_path):
        d = _make_sicelore_dir(tmp_path)
        ld = sclr.read_sicelore(d)
        assert all(name.startswith("chr1:") for name in ld.mod["junction"].var_names[:5])
