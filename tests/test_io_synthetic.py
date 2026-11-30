"""Tests for the pipeline-output readers, the FLAMES QC sidecar and ``sclr.concat``.

The readers covered are IsoQuant, wf-single-cell, Scywalker, sicelore,
oarfish and targeted-panel. Each test constructs a tiny but format-faithful synthetic output
directory in ``tmp_path`` and exercises the corresponding reader,
checking shape, the modality contract and the round-trip of cell
barcodes.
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


_WF_GENES = [  # (gene_id, gene_name, transcript ids); the two DUP genes share a name
    (f"ENSG{g:011d}.1", name, [f"ENST{g:011d}{k}.1" for k in range(2)])
    for g, name in enumerate(["GENE0", "GENE1", "GENE2", "GENE3", "DUP", "DUP"])
]


def _write_wf_gtf(path: Path, genes=_WF_GENES) -> Path:
    lines = []
    for g, (gid, name, txs) in enumerate(genes):
        s0 = 1000 * (g + 1)
        lines.append(f'chr1\tt\tgene\t{s0}\t{s0 + 500}\t.\t+\t.\tgene_id "{gid}"; gene_name "{name}";')
        for tid in txs:
            attrs = f'gene_id "{gid}"; transcript_id "{tid}";'
            lines.append(f"chr1\tt\ttranscript\t{s0}\t{s0 + 500}\t.\t+\t.\t{attrs}")
            lines.append(f"chr1\tt\texon\t{s0}\t{s0 + 100}\t.\t+\t.\t{attrs}")
            lines.append(f"chr1\tt\texon\t{s0 + 300}\t{s0 + 500}\t.\t+\t.\t{attrs}")
    path.write_text("\n".join(lines) + "\n")
    return path


def _make_wf_dir(tmp_path: Path, alias: str = "sample1", gene_names: list[str] | None = None) -> Path:
    """wf-single-cell v2 MEX layout: ``unknown_N`` placeholder ids in features column 0."""
    root = tmp_path / "wf_single_cell"
    sample = root / alias
    sample.mkdir(parents=True)
    n_cells = 15
    barcodes = [f"AAA{i:05d}-1" for i in range(n_cells)]
    features = {
        "gene": gene_names or list(dict.fromkeys(name for _, name, _ in _WF_GENES)),
        "transcript": [t for _, _, txs in _WF_GENES for t in txs],
    }
    for seed, (kind, names) in enumerate(features.items()):
        raw = _make_counts(len(names), n_cells, seed=20 + seed)
        processed = raw.multiply(1e4 / np.maximum(raw.sum(0), 1)).log1p().tocsr()
        lines = [f"unknown_{i:05d}\t{n}\tGene Expression" for i, n in enumerate(names)]
        for matrix_type, mat in (("raw", raw), ("processed", processed)):
            sub = sample / f"{alias}.{kind}_{matrix_type}_feature_bc_matrix"
            sub.mkdir()
            _write_mtx_gz(sub / "matrix.mtx.gz", mat)
            _write_lines_gz(sub / "barcodes.tsv.gz", barcodes)
            _write_lines_gz(sub / "features.tsv.gz", lines)
    return root


class TestWfSingleCell:
    def test_full_load(self, tmp_path):
        root = _make_wf_dir(tmp_path)
        ld = sclr.read_wf_single_cell(root, build_catalog=True, gtf=_write_wf_gtf(tmp_path / "a.gtf"))
        gene, tx = ld.mod["gene"], ld.mod["transcript"]
        assert ld.n_obs == 15
        assert list(gene.var_names) == [gid for gid, _, _ in _WF_GENES[:4]] + ["DUP"]
        assert list(gene.var["gene_name"]) == ["GENE0", "GENE1", "GENE2", "GENE3", "DUP"]
        assert list(tx.var_names) == [t for _, _, txs in _WF_GENES for t in txs]
        assert tx.var.loc["ENST000000000001.1", "gene_id"] == "ENSG00000000000.1"

    def test_reads_raw_counts(self, tmp_path):
        catalog = sclr.TranscriptCatalog.from_gtf(_write_wf_gtf(tmp_path / "a.gtf"))
        ld = sclr.read_wf_single_cell(_make_wf_dir(tmp_path), catalog=catalog)
        assert ld.catalog is catalog
        for seed, (kind, n_features) in enumerate([("gene", 5), ("transcript", 12)]):
            expected = _make_counts(n_features, 15, seed=20 + seed).T.toarray()
            np.testing.assert_array_equal(ld.mod[kind].X.toarray(), expected)

    def test_raw_barcode_drops_the_suffix(self, tmp_path):
        root = _make_wf_dir(tmp_path)
        ld = sclr.read_wf_single_cell(root, build_catalog=True, gtf=_write_wf_gtf(tmp_path / "a.gtf"))
        assert ld.obs_names[0] == "AAA00000-1"
        assert ld.obs["raw_barcode"].iloc[0] == "AAA00000"

    def test_explicit_alias(self, tmp_path):
        root = _make_wf_dir(tmp_path, alias="myrun")
        ld = sclr.read_wf_single_cell(root, alias="myrun", build_catalog=True, gtf=_write_wf_gtf(tmp_path / "a.gtf"))
        assert ld.n_obs == 15

    def test_catalog_is_required(self, tmp_path):
        with pytest.raises(ValueError, match="needs the annotation"):
            sclr.read_wf_single_cell(_make_wf_dir(tmp_path))

    def test_gene_name_absent_from_catalog_raises(self, tmp_path):
        root = _make_wf_dir(tmp_path, gene_names=["GENE0", "GENE1", "GENE2", "GENE3", "GHOST"])
        with pytest.raises(ValueError, match="gene names are not in the catalog"):
            sclr.read_wf_single_cell(root, build_catalog=True, gtf=_write_wf_gtf(tmp_path / "a.gtf"))

    def test_transcript_absent_from_catalog_raises(self, tmp_path):
        root = _make_wf_dir(tmp_path)
        gtf = _write_wf_gtf(tmp_path / "a.gtf", genes=[*_WF_GENES[:5], (_WF_GENES[5][0], "DUP", ["ENST_other.1"])])
        with pytest.raises(ValueError, match="transcripts are not in the catalog"):
            sclr.read_wf_single_cell(root, build_catalog=True, gtf=gtf)

    def test_missing_mex_raises(self, tmp_path):
        root = _make_wf_dir(tmp_path)
        (root / "sample1" / "sample1.gene_raw_feature_bc_matrix" / "matrix.mtx.gz").unlink()
        with pytest.raises(FileNotFoundError, match="MEX triplet incomplete"):
            sclr.read_wf_single_cell(root, build_catalog=True, gtf=_write_wf_gtf(tmp_path / "a.gtf"))


# ===========================================================================
# Scywalker (zstd-compressed TSV)
# ===========================================================================


def _make_scywalker_dir(tmp_path: Path, sample: str = "S1", filtered: bool = True) -> Path:
    """Synthesize a scywalker output directory in the documented long-form schema.

    Per scywalker README.md: one row per (cell, feature) pair, with the cell
    barcode in the ``cell`` column, the feature id in ``gene_id`` /
    ``transcript_id``, and per-count-flavor count columns.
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
        assert "junction" not in ld.mod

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


# ---------------------------------------------------------------------------
# IsoQuant linear TSV + FLAMES layouts for concat / sidecar / panel tests
# ---------------------------------------------------------------------------


def _make_isoquant_linear_dir(tmp_path: Path, label: str = "S1") -> Path:
    r"""Minimal IsoQuant dir in the linear ``feature_id\\tgroup_id\\tcount`` format."""
    d = tmp_path / f"isoquant_{label}"
    d.mkdir()
    for kind in ("gene", "transcript"):
        prefix_id = "G" if kind == "gene" else "T"
        rows = ["feature_id\tgroup_id\tcount"]
        for i in range(3):
            for c in range(5):
                rows.append(f"{prefix_id}{i:03d}\tCB_{c:03d}\t{(i + c) * 2}")
        _write_lines(d / f"{label}.{kind}_grouped_counts.linear.tsv", rows)
    return d


def _make_flames_dir(tmp_path: Path, label: str = "S1", with_sidecar: bool = False) -> Path:
    """Minimal FLAMES layout: gene CSV + oarfish triplet (+ barcode_stats sidecar)."""
    d = tmp_path / f"flames_{label}"
    d.mkdir()
    cells = [f"CB_{i:03d}" for i in range(5)]
    gene_df = pd.DataFrame(
        np.arange(3 * 5).reshape(3, 5) + (1 if label == "S1" else 100),
        index=[f"G{i:03d}" for i in range(3)],
        columns=cells,
    )
    gene_df.to_csv(d / "gene_count.csv")
    tx_mat = sp.csr_matrix(np.arange(4 * 5).reshape(4, 5).astype(np.float32))
    _write_mtx_gz(d / "oarfish.count.mtx.gz", tx_mat)
    _write_lines(d / "oarfish.barcodes.txt", cells)
    _write_lines(d / "oarfish.features.txt", [f"T{i:03d}" for i in range(4)])
    if with_sidecar:
        pd.DataFrame({
            "barcode": cells,
            "num_reads": [100, 200, 150, 80, 90],
            "num_full_length": [70, 150, 100, 50, 60],
        }).to_csv(d / "barcode_stats.csv", index=False)
    return d


class TestMultiSampleConcat:
    def test_concat_explicit_keys(self, tmp_path):
        ld1 = sclr.read_isoquant(_make_isoquant_linear_dir(tmp_path, "S1"), sample_name="S1")
        ld2 = sclr.read_isoquant(_make_isoquant_linear_dir(tmp_path, "S2"), sample_name="S2")
        ld = sclr.concat([ld1, ld2])
        assert ld.n_obs == 10
        assert set(ld.mod["gene"].obs["sample_name"].astype(str)) == {"S1", "S2"}
        assert any(n.endswith("-S1") for n in ld.mod["gene"].obs_names)
        assert any(n.endswith("-S2") for n in ld.mod["gene"].obs_names)

    def test_concat_keys_must_match_inputs(self, tmp_path):
        ld1 = sclr.read_isoquant(_make_isoquant_linear_dir(tmp_path, "S1"), sample_name="S1")
        ld2 = sclr.read_isoquant(_make_isoquant_linear_dir(tmp_path, "S2"), sample_name="S2")
        with pytest.raises(ValueError, match="does not match the number of inputs"):
            sclr.concat([ld1, ld2], keys=["S1", "S2", "S3"])
        with pytest.raises(ValueError, match="does not match keys"):
            sclr.concat([ld1, ld2], keys=["S1", "other"])

    def test_single_sample_has_no_sample_column(self, tmp_path):
        ld = sclr.read_isoquant(_make_isoquant_linear_dir(tmp_path, "S1"))
        assert ld.n_obs == 5
        assert "sample_name" not in ld.mod["gene"].obs.columns

    def test_concat_mapping_form(self, tmp_path):
        ld1 = sclr.read_isoquant(_make_isoquant_linear_dir(tmp_path, "S1"))
        ld2 = sclr.read_isoquant(_make_isoquant_linear_dir(tmp_path, "S2"))
        ld = sclr.concat({"S1": ld1, "S2": ld2})
        assert set(ld.mod["gene"].obs["sample_name"].astype(str)) == {"S1", "S2"}
        assert "sample_name" not in ld1.obs.columns
        assert "sample_name" not in ld2.obs.columns


class TestFlamesQCSidecar:
    def test_barcode_stats_loaded_with_prefix(self, tmp_path):
        ld = sclr.read_flames(_make_flames_dir(tmp_path, "S1", with_sidecar=True))
        obs = ld.mod["gene"].obs
        assert "upstream_num_reads" in obs.columns
        assert obs.loc[obs.index[0], "upstream_num_reads"] == 100

    def test_no_sidecar_adds_no_columns(self, tmp_path):
        ld = sclr.read_flames(_make_flames_dir(tmp_path, "S1", with_sidecar=False))
        assert not any(c.startswith("upstream_") for c in ld.mod["gene"].obs.columns)


class TestReadOarfish:
    def test_basic(self, tmp_path):
        d = tmp_path / "oarfish_out"
        d.mkdir()
        _write_mtx_gz(d / "oarfish.count.mtx.gz",
                      sp.csr_matrix(np.arange(3 * 4, dtype=np.float32).reshape(3, 4)))
        _write_lines(d / "oarfish.barcodes.txt", [f"CB_{i:03d}" for i in range(4)])
        _write_lines(d / "oarfish.features.txt", [f"T{i:03d}" for i in range(3)])
        ad = sclr.read_oarfish(d)
        assert (ad.n_obs, ad.n_vars) == (4, 3)

    def test_missing_file_raises(self, tmp_path):
        d = tmp_path / "empty"
        d.mkdir()
        with pytest.raises(FileNotFoundError, match="missing"):
            sclr.read_oarfish(d)


class TestReadTargetedPanel:
    def test_panel_columns_populated(self, tmp_path):
        d = _make_isoquant_linear_dir(tmp_path, "S1")
        panel_bed = tmp_path / "panel.bed"
        panel_bed.write_text("chr1\t100\t200\tG000\n")
        ld = sclr.read_targeted_panel(d, panel_bed)
        assert "on_panel" in ld.mod["gene"].var.columns
        assert "on_panel" in ld.mod["transcript"].var.columns
        assert ld.mod["gene"].var["on_panel"].to_dict()["G000"] == True  # noqa: E712
        assert "on_target_frac" in ld.mod["gene"].obs.columns
        assert "n_panel_genes" in ld.mod["gene"].obs.columns
        assert ld.uns["panel"]["genes"] == ["G000"]

    def test_missing_bed_raises(self, tmp_path):
        d = _make_isoquant_linear_dir(tmp_path, "S1")
        with pytest.raises(FileNotFoundError, match="panel BED"):
            sclr.read_targeted_panel(d, tmp_path / "nonexistent.bed")

    def test_empty_bed_raises(self, tmp_path):
        d = _make_isoquant_linear_dir(tmp_path, "S1")
        bed = tmp_path / "empty.bed"
        bed.write_text("")
        with pytest.raises(ValueError, match=r"No columns to parse|panel BED is empty"):
            sclr.read_targeted_panel(d, bed)
