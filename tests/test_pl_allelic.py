"""Tests for sclr.pl.allelic_browser and sclr.pl.allelic_imbalance."""

from __future__ import annotations

import matplotlib.axes
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog

import sclr
from tests._fixtures.bam import write_bam


def _make_browser_ldata(tmp_path):
    genes = pd.DataFrame(
        {"name": ["TRAPPC2L"], "chrom": ["chr1"], "start": [101], "end": [600], "strand": ["+"]},
        index=pd.Index(["G1"], name="gene_id"),
    )
    transcripts = pd.DataFrame(
        {"gene_id": ["G1", "G1"], "chrom": ["chr1", "chr1"], "start": [101, 101], "end": [600, 600], "strand": ["+", "+"]},
        index=pd.Index(["T_inc", "T_skip"], name="tx_id"),
    )
    exons = pd.DataFrame(
        {
            "tx_id": ["T_inc", "T_inc", "T_inc", "T_skip", "T_skip"],
            "chrom": ["chr1"] * 5,
            "start": [101, 251, 401, 101, 401],
            "end": [200, 350, 600, 200, 600],
            "strand": ["+"] * 5,
        }
    )
    junctions = pd.DataFrame(
        {"chrom": pd.Series(dtype=str), "start": pd.Series(dtype=int), "end": pd.Series(dtype=int), "strand": pd.Series(dtype=str)},
        index=pd.Index([], name="junction_id"),
    )
    cat = TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons, junctions=junctions,
        tx2junctions=sp.csr_matrix((2, 0), dtype=bool),
    )
    obs = pd.DataFrame(
        {
            "sample_name": ["S1", "S1"],
            "raw_barcode": ["BC1", "BC2"],
            "clone": ["het", "loh"],
        },
        index=pd.Index(["c_het", "c_loh"]),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
        obs=obs.copy(),
        var=pd.DataFrame(index=pd.Index(["G1"])),
    )
    ld = LongData({"gene": gene_ad}, catalog=cat)
    for col in obs.columns:
        ld.obs[col] = obs[col]

    # SNP at 1-based pos 120 (0-based 119): ref A (inclusion), alt G (skipping).
    # c_het carries 5 ref + 5 alt; c_loh carries 5 ref + 0 alt (complete LOH zero-read track!).
    reads = []
    for k in range(5):
        reads.append(
            {
                "name": f"het_ref_{k}", "ref_start_0based": 100, "cigar": "100M50N100M50N100M",
                "seq": "A" * 19 + "A" + "A" * 280, "cb": "BC1", "ub": f"HR{k}",
            }
        )
        reads.append(
            {
                "name": f"het_alt_{k}", "ref_start_0based": 100, "cigar": "100M200N100M",
                "seq": "A" * 19 + "G" + "A" * 180, "cb": "BC1", "ub": f"HA{k}",
            }
        )
        reads.append(
            {
                "name": f"loh_ref_{k}", "ref_start_0based": 100, "cigar": "100M50N100M50N100M",
                "seq": "A" * 19 + "A" + "A" * 280, "cb": "BC2", "ub": f"LR{k}",
            }
        )
    bam = write_bam(tmp_path / "browser.bam", reads, ref_name="chr1", ref_len=2000)
    ld.add_bam(str(bam), sample_name="S1")
    return ld


def test_allelic_browser_mirror_and_complete_loh_tracks(tmp_path):
    ld = _make_browser_ldata(tmp_path)
    variant = ("chr1", 120, "A", "G")

    # 1. Read-only BAM mode with mirror=True including complete-LOH 0-alt track
    out_png = tmp_path / "mirrored.png"
    p1 = sclr.pl.allelic_browser(
        ld, "TRAPPC2L", variant, groupby="clone", groups=["het", "loh"], mirror=True, save=out_png,
    )
    assert p1 is not None
    assert out_png.exists()
    assert out_png.stat().st_size > 0
    assert "allele" not in ld.mod  # strictly read-only on ldata

    # 2. Pre-extracted molecules mode with mirror=False and show_gene_model=False
    mols = sclr.bam.extract_molecules(ld, "G1", variant=variant)
    out_sep = tmp_path / "separate.png"
    p2 = sclr.pl.allelic_browser(
        ld, "G1", variant, molecules=mols, groupby="clone", mirror=False, show_gene_model=False, save=out_sep,
    )
    assert p2 is not None
    assert out_sep.exists()
    assert out_sep.stat().st_size > 0

    # Fail-fast without catalog or BAM
    ld_no_cat = LongData({"gene": ld.mod["gene"].copy()})
    with pytest.raises(ValueError, match=r"ldata\.catalog"):
        sclr.pl.allelic_browser(ld_no_cat, "G1", variant)


def test_allelic_imbalance_profile_plot(tmp_path):
    from tests.test_tl_allelic import _make_synthetic_allele_ldata

    ld = _make_synthetic_allele_ldata()
    # Fail fast before segment_allelic_imbalance
    with pytest.raises(ValueError, match=r"sclr\.tl\.segment_allelic_imbalance"):
        sclr.pl.allelic_imbalance(ld, show=False)

    sclr.tl.segment_allelic_imbalance(
        ld, groupby="group", reference_group=["imm_a", "imm_b"], target_groups=["tum_A", "tum_B"],
    )
    out_png = tmp_path / "imbalance.png"
    axes = sclr.pl.allelic_imbalance(ld, show=False, save=out_png)
    assert isinstance(axes, list)
    assert len(axes) == 2
    assert all(isinstance(ax, matplotlib.axes.Axes) for ax in axes)
    # Verify scatter collections and HMM segment lines were drawn
    assert len(axes[0].collections) >= 1
    assert len(axes[0].lines) >= 2
    assert out_png.exists()
    assert out_png.stat().st_size > 0

    # Single-group call returns single Axes when show=False and None when show=True
    ax1 = sclr.pl.allelic_imbalance(ld, groups=["tum_B"], show=False)
    assert isinstance(ax1, matplotlib.axes.Axes)
    assert sclr.pl.allelic_imbalance(ld, groups=["tum_B"], show=True) is None
