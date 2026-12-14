"""Tests for sclr.bam.extract_molecules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog

import sclr
from tests._fixtures.bam import write_bam


def _make_catalog() -> TranscriptCatalog:
    genes = pd.DataFrame(
        {
            "name": ["GENE_PLUS", "GENE_MINUS", "DUP_SYM", "DUP_SYM"],
            "chrom": ["chr1", "chr1", "chr1", "chr1"],
            "start": [101, 501, 801, 901],
            "end": [400, 750, 850, 950],
            "strand": ["+", "-", "+", "+"],
        },
        index=pd.Index(["G1", "G2", "G3", "G4"], name="gene_id"),
    )
    transcripts = pd.DataFrame(
        {
            "gene_id": ["G1", "G2", "G3", "G4"],
            "chrom": ["chr1"] * 4,
            "start": [101, 501, 801, 901],
            "end": [400, 750, 850, 950],
            "strand": ["+", "-", "+", "+"],
        },
        index=pd.Index(["T1", "T2", "T3", "T4"], name="tx_id"),
    )
    exons = pd.DataFrame(
        {
            "tx_id": ["T1", "T1", "T2", "T2", "T3", "T4"],
            "chrom": ["chr1"] * 6,
            "start": [101, 251, 501, 651, 801, 901],
            "end": [200, 400, 600, 750, 850, 950],
            "strand": ["+", "+", "-", "-", "+", "+"],
        }
    )
    junctions = pd.DataFrame(
        {"chrom": pd.Series(dtype=str), "start": pd.Series(dtype=int), "end": pd.Series(dtype=int), "strand": pd.Series(dtype=str)},
        index=pd.Index([], name="junction_id"),
    )
    return TranscriptCatalog(
        genes=genes,
        transcripts=transcripts,
        exons=exons,
        junctions=junctions,
        tx2junctions=sp.csr_matrix((4, 0), dtype=bool),
    )


def _make_ldata(tmp_path, reads, *, with_catalog: bool = True, with_bam: bool = True) -> LongData:
    obs = pd.DataFrame(
        {"sample_name": ["S1", "S1"], "raw_barcode": ["BC1", "BC2"]},
        index=pd.Index(["cell1", "cell2"]),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((2, 2), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=pd.Index(["G1", "G2"])),
    )
    ld = LongData({"gene": gene_ad}, catalog=_make_catalog() if with_catalog else None)
    ld.obs["sample_name"] = obs["sample_name"]
    ld.obs["raw_barcode"] = obs["raw_barcode"]
    if with_bam:
        bam = write_bam(tmp_path / "s1.bam", reads, ref_name="chr1", ref_len=2000)
        ld.add_bam(str(bam), sample_name="S1")
    return ld


def test_extract_molecules_umi_collapse_coords_and_snv(tmp_path):
    # G1 (+): chr1:101-400. SNP at 1-based pos 120 (0-based 119): ref A, alt G.
    # cell1 UMI1 has two reads: short unspliced (50M at 100) and longer spliced (100M50N100M at 100).
    seq_short = "A" * 50
    seq_long = "A" * 19 + "G" + "A" * 180  # offset 19 -> 0-based 119 = G (alt)
    seq_del_absorbed = "A" * 19 + "A" + "A" * 128  # 50M2D48M50N50M -> 2D absorbed into block 1
    reads = [
        {"name": "r1_short", "ref_start_0based": 100, "cigar": "50M", "seq": seq_short, "cb": "BC1", "ub": "U1"},
        {"name": "r1_long", "ref_start_0based": 100, "cigar": "100M50N100M", "seq": seq_long, "cb": "BC1", "ub": "U1"},
        # antisense read on G1 should be dropped under strand="forward"
        {"name": "r1_anti", "ref_start_0based": 100, "cigar": "100M", "seq": "A" * 100, "cb": "BC1", "ub": "U_ANTI", "is_reverse": True},
        # cell2 U2: 2bp deletion inside exon 1 absorbed by aligned_blocks, SNP pos 120 = A (ref)
        {"name": "r2", "ref_start_0based": 100, "cigar": "50M2D48M50N50M", "seq": seq_del_absorbed, "cb": "BC2", "ub": "U2"},
        # cell2 U3: does not cover pos 120 -> allele should be pd.NA
        {"name": "r3", "ref_start_0based": 250, "cigar": "60M", "seq": "A" * 60, "cb": "BC2", "ub": "U3"},
    ]
    ld = _make_ldata(tmp_path, reads)

    df = sclr.bam.extract_molecules(ld, "GENE_PLUS", variant=("chr1", 120, "A", "G"))
    assert list(df.columns) == ["cell", "sample", "umi", "five_prime", "three_prime", "blocks", "junctions", "allele"]
    assert len(df) == 3
    by_umi = df.set_index("umi")

    # U1 picked longest spliced read: 1-based inclusive [101, 200], [251, 350] and intron [201, 250]
    assert by_umi.at["U1", "blocks"] == [(101, 200), (251, 350)]
    assert by_umi.at["U1", "junctions"] == [(201, 250)]
    assert by_umi.at["U1", "five_prime"] == 101
    assert by_umi.at["U1", "three_prime"] == 350
    assert by_umi.at["U1", "allele"] == "alt"
    assert by_umi.at["U1", "sample"] == "S1"

    # U2 absorbed 2D into block 1: [101, 200], [251, 300]
    assert by_umi.at["U2", "blocks"] == [(101, 200), (251, 300)]
    assert by_umi.at["U2", "junctions"] == [(201, 250)]
    assert by_umi.at["U2", "allele"] == "ref"

    # U3 does not cover variant -> pd.NA
    assert pd.isna(by_umi.at["U3", "allele"])

    # Also test cells= filtering
    df_c1 = sclr.bam.extract_molecules(ld, "G1", cells=["cell1"])
    assert list(df_c1["cell"]) == ["cell1"]
    assert "allele" not in df_c1.columns


def test_extract_molecules_minus_strand_tuple_and_indel(tmp_path):
    # G2 (-): chr1:501-750. 4bp deletion at 1-based pos 540 (ref TACTT -> alt T; deleted 0-based [540, 544)).
    reads = [
        # Alt read carrying 4bp deletion shifted +2bp (0-based 542): 42M4D54M starting at 500
        {"name": "m_alt", "ref_start_0based": 500, "cigar": "42M4D54M", "cb": "BC1", "ub": "U1", "is_reverse": True},
        # Ref read carrying no deletion: 100M starting at 500
        {"name": "m_ref", "ref_start_0based": 500, "cigar": "100M", "cb": "BC2", "ub": "U2", "is_reverse": True},
    ]
    ld = _make_ldata(tmp_path, reads, with_catalog=False)
    df = sclr.bam.extract_molecules(ld, ("chr1", 501, 750, "-"), variant=("chr1", 540, "TACTT", "T"))
    by_umi = df.set_index("umi")
    # Minus strand: 5' is rightmost base (600), 3' is leftmost base (501)
    assert by_umi.at["U1", "five_prime"] == 600
    assert by_umi.at["U1", "three_prime"] == 501
    assert by_umi.at["U1", "allele"] == "alt"
    assert by_umi.at["U2", "allele"] == "ref"


def test_extract_molecules_fail_fast_errors(tmp_path):
    ld_no_bam = _make_ldata(tmp_path, [], with_bam=False)
    with pytest.raises(ValueError, match=r"ldata\.bams"):
        sclr.bam.extract_molecules(ld_no_bam, "G1")

    ld_no_cat = _make_ldata(tmp_path, [], with_catalog=False)
    with pytest.raises(ValueError, match=r"ldata\.catalog"):
        sclr.bam.extract_molecules(ld_no_cat, "G1")

    ld = _make_ldata(tmp_path, [])
    with pytest.raises(ValueError, match="matches 2 catalog genes"):
        sclr.bam.extract_molecules(ld, "DUP_SYM")
    with pytest.raises(ValueError, match="does not match locus chrom"):
        sclr.bam.extract_molecules(ld, "G1", variant=("chr2", 120, "A", "G"))
