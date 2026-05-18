"""Tests for the followup-batch reader features:

  - #3 multi-sample dispatch (dict[label, path] → concat)
  - #5 structured provenance writes
  - #4 upstream-QC sidecar loading
  - #1 read_oarfish
  - #2 read_targeted_panel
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
from sclr._exceptions import ValidationError


# ---------------------------------------------------------------------------
# Synthetic-output helpers reused from test_io_synthetic.py
# ---------------------------------------------------------------------------


def _write_mtx_gz(path: Path, mat: sp.csr_matrix) -> None:
    buf = _io.BytesIO()
    scipy.io.mmwrite(buf, mat)
    with gzip.open(path, "wb") as fh:
        fh.write(buf.getvalue())


def _write_lines(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n")


def _make_isoquant_dir(tmp_path: Path, label: str = "S1") -> Path:
    """Minimal IsoQuant dir using linear TSV format (current default)."""
    d = tmp_path / f"isoquant_{label}"
    d.mkdir()
    # Linear TSV: feature_id\tgroup_id\tcount
    for kind in ("gene", "transcript"):
        prefix_id = "G" if kind == "gene" else "T"
        rows = [f"feature_id\tgroup_id\tcount"]
        for i in range(3):
            for c in range(5):
                rows.append(f"{prefix_id}{i:03d}\tCB_{c:03d}\t{(i + c) * 2}")
        (d / f"{label}.{kind}_grouped_counts.linear.tsv").write_text(
            "\n".join(rows) + "\n",
        )
    return d


def _make_flames_dir(tmp_path: Path, label: str = "S1", with_sidecar: bool = False) -> Path:
    """Minimal FLAMESv1 layout: gene CSV + oarfish triplet."""
    d = tmp_path / f"flames_{label}"
    d.mkdir()
    cells = [f"CB_{i:03d}" for i in range(5)]
    # gene_count.csv
    gene_df = pd.DataFrame(
        np.arange(3 * 5).reshape(3, 5) + (1 if label == "S1" else 100),
        index=[f"G{i:03d}" for i in range(3)],
        columns=cells,
    )
    gene_df.to_csv(d / "gene_count.csv")
    # oarfish triplet
    tx_mat = sp.csr_matrix(np.arange(4 * 5).reshape(4, 5).astype(np.float32))
    _write_mtx_gz(d / "oarfish.count.mtx.gz", tx_mat)
    _write_lines(d / "oarfish.barcodes.txt", cells)
    _write_lines(d / "oarfish.features.txt", [f"T{i:03d}" for i in range(4)])
    if with_sidecar:
        side = pd.DataFrame({
            "barcode": cells,
            "num_reads": [100, 200, 150, 80, 90],
            "num_full_length": [70, 150, 100, 50, 60],
        })
        side.to_csv(d / "barcode_stats.csv", index=False)
    return d


# ---------------------------------------------------------------------------
# Multi-sample dispatch (#3)
# ---------------------------------------------------------------------------


class TestMultiSampleDispatch:
    def test_dict_input_concatenates(self, tmp_path):
        d1 = _make_isoquant_dir(tmp_path, "S1")
        d2 = _make_isoquant_dir(tmp_path, "S2")
        ld = sclr.read_isoquant({"S1": d1, "S2": d2})
        # 5 cells × 2 samples = 10 cells total
        assert ld.n_obs == 10
        assert set(ld.gene.obs["sample_id"].astype(str)) == {"S1", "S2"}
        # obs_names disambiguated by suffix
        assert any(n.endswith("-S1") for n in ld.gene.obs_names)
        assert any(n.endswith("-S2") for n in ld.gene.obs_names)

    def test_single_path_unchanged(self, tmp_path):
        d = _make_isoquant_dir(tmp_path, "S1")
        ld = sclr.read_isoquant(d)
        assert ld.n_obs == 5
        # No sample_id column
        assert "sample_id" not in ld.gene.obs.columns

    def test_list_auto_labels(self, tmp_path):
        d1 = _make_isoquant_dir(tmp_path, "S1")
        d2 = _make_isoquant_dir(tmp_path, "S2")
        ld = sclr.read_isoquant([d1, d2])
        # Auto-labeled S0 / S1 from the wrapper
        assert set(ld.gene.obs["sample_id"].astype(str)) == {"S0", "S1"}


# ---------------------------------------------------------------------------
# Provenance (#5)
# ---------------------------------------------------------------------------


class TestProvenance:
    def test_block_written(self, tmp_path):
        d = _make_isoquant_dir(tmp_path, "S1")
        ld = sclr.read_isoquant(d)
        assert "provenance" in ld.uns
        prov = ld.uns["provenance"]
        assert "gene" in prov and "transcript" in prov
        assert prov["gene"]["source_tool"] == "IsoQuant"
        assert "reader_version" in prov["gene"]
        assert "read_at" in prov["gene"]
        assert prov["gene"]["input_files"]

    def test_opt_out(self, tmp_path):
        d = _make_isoquant_dir(tmp_path, "S1")
        ld = sclr.read_isoquant(d, provenance=False)
        assert "provenance" not in ld.uns or not ld.uns["provenance"]


# ---------------------------------------------------------------------------
# Upstream QC sidecar (#4)
# ---------------------------------------------------------------------------


class TestQCSidecar:
    def test_flames_barcode_stats_loaded(self, tmp_path):
        d = _make_flames_dir(tmp_path, "S1", with_sidecar=True)
        ld = sclr.read_flames(d)
        # Columns from sidecar appear with upstream_ prefix.
        assert "upstream_num_reads" in ld.gene.obs.columns
        assert ld.gene.obs.loc[
            ld.gene.obs_names[0], "upstream_num_reads"
        ] == 100

    def test_no_sidecar_silent(self, tmp_path):
        d = _make_flames_dir(tmp_path, "S1", with_sidecar=False)
        # Should NOT raise.
        ld = sclr.read_flames(d)
        assert all(not c.startswith("upstream_") for c in ld.gene.obs.columns)

    def test_opt_out(self, tmp_path):
        d = _make_flames_dir(tmp_path, "S1", with_sidecar=True)
        ld = sclr.read_flames(d, load_qc_sidecar=False)
        assert all(not c.startswith("upstream_") for c in ld.gene.obs.columns)


# ---------------------------------------------------------------------------
# read_oarfish (#1)
# ---------------------------------------------------------------------------


class TestReadOarfish:
    def test_basic(self, tmp_path):
        d = tmp_path / "oarfish_out"
        d.mkdir()
        cells = [f"CB_{i:03d}" for i in range(4)]
        features = [f"T{i:03d}" for i in range(3)]
        tx_mat = sp.csr_matrix(
            np.arange(3 * 4, dtype=np.float32).reshape(3, 4),
        )
        _write_mtx_gz(d / "oarfish.count.mtx.gz", tx_mat)
        _write_lines(d / "oarfish.barcodes.txt", cells)
        _write_lines(d / "oarfish.features.txt", features)
        ad = sclr.read_oarfish(d)
        assert ad.n_obs == 4
        assert ad.n_vars == 3
        assert "provenance" in ad.uns

    def test_with_infreps(self, tmp_path):
        d = tmp_path / "oarfish_out"
        d.mkdir()
        cells = [f"CB_{i:03d}" for i in range(4)]
        features = [f"T{i:03d}" for i in range(3)]
        tx_mat = sp.csr_matrix(
            np.ones((3, 4), dtype=np.float32) * 5,
        )
        _write_mtx_gz(d / "oarfish.count.mtx.gz", tx_mat)
        _write_lines(d / "oarfish.barcodes.txt", cells)
        _write_lines(d / "oarfish.features.txt", features)
        # 3-D infreps: (n_reps, n_cells, n_tx)
        infreps = np.random.default_rng(0).normal(
            5.0, 0.5, (10, 4, 3),
        ).astype(np.float32)
        np.savez(d / "oarfish.infreps.npz", infreps=infreps)
        ad = sclr.read_oarfish(d)
        assert "infreps" in ad.uns
        assert ad.uns["infreps"].shape == (10, 4, 3)

    def test_missing_file_raises(self, tmp_path):
        d = tmp_path / "empty"
        d.mkdir()
        with pytest.raises(FileNotFoundError, match="missing"):
            sclr.read_oarfish(d)


# ---------------------------------------------------------------------------
# read_targeted_panel (#2)
# ---------------------------------------------------------------------------


class TestReadTargetedPanel:
    def test_panel_columns_populated(self, tmp_path):
        d = _make_isoquant_dir(tmp_path, "S1")
        # Panel includes G000 only (gene ID matching IsoQuant output).
        panel_bed = tmp_path / "panel.bed"
        panel_bed.write_text("chr1\t100\t200\tG000\n")
        ld = sclr.read_targeted_panel(d, panel_bed)
        assert "on_panel" in ld.gene.var.columns
        assert "on_panel" in ld.tx.var.columns
        # G000 should be flagged true, G001/G002 false.
        on_panel_gene = ld.gene.var["on_panel"].to_dict()
        assert on_panel_gene["G000"] == True  # noqa: E712
        # Per-cell on_target_frac populated.
        assert "on_target_frac" in ld.gene.obs.columns
        assert "n_panel_genes" in ld.gene.obs.columns
        # uns["panel"] block.
        assert "panel" in ld.uns
        assert ld.uns["panel"]["genes"] == ["G000"]

    def test_missing_bed_raises(self, tmp_path):
        d = _make_isoquant_dir(tmp_path, "S1")
        with pytest.raises(FileNotFoundError, match="panel BED"):
            sclr.read_targeted_panel(d, tmp_path / "nonexistent.bed")

    def test_empty_bed_raises(self, tmp_path):
        d = _make_isoquant_dir(tmp_path, "S1")
        bed = tmp_path / "empty.bed"
        bed.write_text("")
        with pytest.raises(ValidationError, match="empty"):
            sclr.read_targeted_panel(d, bed)
