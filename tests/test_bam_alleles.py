"""Tests for sclr.bam.recover_alleles_from_bam."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, read_h5lr, read_zarr, write_h5lr, write_zarr

import sclr
from tests._fixtures.bam import write_bam


def _make_ldata(tmp_path, reads_s1, reads_s2=None) -> LongData:
    obs_rows = [
        {"sample_name": "S1", "raw_barcode": "BC1"},
        {"sample_name": "S1", "raw_barcode": "BC2"},
    ]
    idx = ["c1", "c2"]
    if reads_s2 is not None:
        obs_rows.append({"sample_name": "S2", "raw_barcode": "BC1"})
        idx.append("c3")
    obs = pd.DataFrame(obs_rows, index=pd.Index(idx))
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((len(idx), 2), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=pd.Index(["G1", "G2"])),
    )
    ld = LongData({"gene": gene_ad})
    ld.obs["sample_name"] = obs["sample_name"]
    ld.obs["raw_barcode"] = obs["raw_barcode"]
    refs = {"chr1": 50_000, "chr2": 50_000}
    bam1 = write_bam(tmp_path / "s1.bam", reads_s1, refs=refs)
    ld.add_bam(str(bam1), sample_name="S1")
    if reads_s2 is not None:
        bam2 = write_bam(tmp_path / "s2.bam", reads_s2, refs=refs)
        ld.add_bam(str(bam2), sample_name="S2")
    return ld


def test_recover_alleles_snv_mnv_indel_and_majority_vote(tmp_path):
    # Variants on chr1:
    # V0: SNV at pos 110 (0-based 109) A>G
    # V1: MNV at pos 120 (0-based 119..121) AC>GT
    # V2: 4bp deletion at pos 140 TACTT>T (deleted 0-based [140, 144))
    # V3: 3bp insertion at pos 170 A>AGTG (inserted at 0-based 170)
    # V4: SNV on chr2 at pos 200 C>T (for multi-chrom + n_jobs=2 test)
    variants = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr1", "chr1", "chr2"],
            "pos": [110, 120, 140, 170, 200],
            "ref": ["A", "AC", "TACTT", "A", "C"],
            "alt": ["G", "GT", "T", "AGTG", "T"],
            "gene_id": ["G1", "G1", "G1", "G1", "G2"],
        }
    )

    def _seq_100(snv_base="A", mnv="AC"):
        s = list("A" * 100)
        s[9] = snv_base        # 0-based 109
        s[19] = mnv[0]         # 0-based 119
        s[20] = mnv[1]         # 0-based 120
        return "".join(s)

    reads = [
        # c1 U1: ref at all chr1 variants (100M starting at 100 -> covers 100..200)
        {"name": "c1_u1", "ref_start_0based": 100, "cigar": "100M", "seq": _seq_100("A", "AC"), "cb": "BC1", "ub": "U1"},
        # c1 U2: alt SNV(G), alt MNV(GT), shifted 4bp del (+2bp at 142: 42M4D54M), and 3bp ins at 170
        # Build 42M 4D 24M 3I 30M -> ref len = 42+4+24+30=100 (100..200), query len = 42+24+3+30=99
        {
            "name": "c1_u2",
            "ref_start_0based": 100,
            "cigar": "42M4D24M3I30M",
            "seq": "A" * 9 + "G" + "A" * 9 + "GT" + "A" * 21 + "A" * 24 + "GTG" + "A" * 30,
            "cb": "BC1",
            "ub": "U2",
        },
        # c1 U3: tie vote at SNV (1 ref read, 1 alt read) -> dropped as ambiguous!
        {"name": "c1_u3a", "ref_start_0based": 100, "cigar": "20M", "seq": "A" * 9 + "A" + "A" * 10, "cb": "BC1", "ub": "U3"},
        {"name": "c1_u3b", "ref_start_0based": 100, "cigar": "20M", "seq": "A" * 9 + "G" + "A" * 10, "cb": "BC1", "ub": "U3"},
        # c2 U4: 2 alt + 1 ref at SNV -> strict majority alt; other base 'C' on U5
        {"name": "c2_u4a", "ref_start_0based": 100, "cigar": "20M", "seq": "A" * 9 + "G" + "A" * 10, "cb": "BC2", "ub": "U4"},
        {"name": "c2_u4b", "ref_start_0based": 100, "cigar": "20M", "seq": "A" * 9 + "G" + "A" * 10, "cb": "BC2", "ub": "U4"},
        {"name": "c2_u4c", "ref_start_0based": 100, "cigar": "20M", "seq": "A" * 9 + "A" + "A" * 10, "cb": "BC2", "ub": "U4"},
        {"name": "c2_u5", "ref_start_0based": 100, "cigar": "20M", "seq": "A" * 9 + "C" + "A" * 10, "cb": "BC2", "ub": "U5"},
        # chr2 variant at pos 200 (0-based 199): ref C, alt T
        {"name": "c2_chr2", "ref_start_0based": 190, "cigar": "20M", "seq": "A" * 9 + "T" + "A" * 10, "cb": "BC2", "ub": "U6", "reference_id": 1},
    ]
    ld = _make_ldata(tmp_path, reads)
    ad1 = sclr.bam.recover_alleles_from_bam(ld, variants, n_jobs=1)
    ad2 = sclr.bam.recover_alleles_from_bam(ld, variants, n_jobs=2, write=False)

    assert "allele" in ld.mod
    assert sp.issparse(ad1.X)
    assert ad1.X.dtype == np.int32
    assert list(ad1.var["kind"]) == ["snv", "mnv", "indel", "indel", "snv"]
    assert isinstance(ad1.uns["recover_metrics"], dict)
    assert ad1.uns["recover_metrics"]["umi_ambiguous"] == 1

    ref = ad1.layers["ref"].toarray()
    alt = ad1.layers["alt"].toarray()
    oth = ad1.layers["other"].toarray()
    # c1: U1 ref + U2 alt across all 4 chr1 variants (U3 tied -> dropped)
    assert ref[0, :4].tolist() == [1, 1, 1, 1]
    assert alt[0, :4].tolist() == [1, 1, 1, 1]
    # c2: U4 alt at V0, U5 other at V0, U6 alt at chr2 V4
    assert alt[1, 0] == 1
    assert oth[1, 0] == 1
    assert ref[1, 0] == 0
    assert alt[1, 4] == 1
    assert np.array_equal(ad1.X.toarray(), ref + alt)

    # n_jobs=2 parity with n_jobs=1
    assert np.array_equal(ad1.layers["ref"].toarray(), ad2.layers["ref"].toarray())
    assert np.array_equal(ad1.layers["alt"].toarray(), ad2.layers["alt"].toarray())
    assert np.array_equal(ad1.var["molecule_block"].to_numpy(), ad2.var["molecule_block"].to_numpy())

    # Exact indel mode rejects shifted deletion (+2bp) as 'other'
    ad_exact = sclr.bam.recover_alleles_from_bam(ld, variants, indel_pos_tol=0, indel_len_tol=0, write=False)
    assert ad_exact.layers["alt"].toarray()[0, 2] == 0
    assert ad_exact.layers["other"].toarray()[0, 2] == 1

    # h5lr and zarr round-trips
    h5 = tmp_path / "test.h5lr"
    zr = tmp_path / "test.zarr"
    write_h5lr(h5, ld)
    write_zarr(zr, ld)
    for loaded in (read_h5lr(h5), read_zarr(zr)):
        la = loaded.mod["allele"]
        assert np.array_equal(la.X.toarray(), ad1.X.toarray())
        assert np.array_equal(la.layers["alt"].toarray(), alt)
        assert list(la.var["molecule_block"]) == list(ad1.var["molecule_block"])


def test_recover_alleles_molecule_blocks_and_vcf_and_cells_scoping(tmp_path):
    # Plant two linked SNPs spanning a 15kb intron (pos 110 and 15210) on 3 shared molecules,
    # plus an independent SNP at pos 20000 never sharing molecules with them.
    vcf_path = tmp_path / "vars.vcf"
    vcf_path.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=50000>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t110\t.\tA\tG,C\t.\tPASS\t.\n"       # multi-allelic -> 2 rows
        "chr1\t120\t.\tA\t<DEL>\t.\tPASS\t.\n"     # symbolic -> skipped
        "chr1\t15210\t.\tC\tT\t.\tPASS\t.\n"
        "chr1\t20010\t.\tG\tA\t.\tPASS\t.\n"
    )
    # Long spliced reads spanning 15kb intron: 0-based [100,150) + 15050N + [15200,15250)
    # offset 9 -> 0-based 109 (pos 110), offset 59 -> 0-based 15209 (pos 15210)
    def _linked_seq(b1, b2):
        s = list("A" * 100)
        s[9] = b1
        s[59] = b2
        return "".join(s)

    reads = [
        {"name": "l1", "ref_start_0based": 100, "cigar": "50M15050N50M", "seq": _linked_seq("A", "C"), "cb": "BC1", "ub": "U1"},
        {"name": "l2", "ref_start_0based": 100, "cigar": "50M15050N50M", "seq": _linked_seq("G", "T"), "cb": "BC1", "ub": "U2"},
        {"name": "l3", "ref_start_0based": 100, "cigar": "50M15050N50M", "seq": _linked_seq("G", "T"), "cb": "BC2", "ub": "U3"},
        # Independent reads at pos 20010 (0-based 20009)
        {"name": "i1", "ref_start_0based": 20000, "cigar": "30M", "seq": "A" * 9 + "G" + "A" * 20, "cb": "BC1", "ub": "U4"},
        {"name": "i2", "ref_start_0based": 20000, "cigar": "30M", "seq": "A" * 9 + "A" + "A" * 20, "cb": "BC2", "ub": "U5"},
    ]
    ld = _make_ldata(tmp_path, reads)
    ad = sclr.bam.recover_alleles_from_bam(ld, vcf_path)
    # Multi-allelic split into A>G and A>C, symbolic <DEL> skipped -> 4 total variants
    assert len(ad.var) == 4
    assert ad.uns["recover_metrics"]["variants_skipped_symbolic"] == 1
    # chr1:110:A>G (idx 0) and chr1:15210:C>T (idx 2) share 3 molecules across 15kb intron -> SAME molecule_block
    blks = ad.var["molecule_block"].to_numpy()
    assert blks[0] == blks[2]
    # Independent SNP chr1:20010:G>A (idx 3) -> DIFFERENT molecule_block
    assert blks[3] != blks[0]

    # cells= scoping zeroes out excluded cells while preserving obs_names alignment
    ad_sub = sclr.bam.recover_alleles_from_bam(ld, vcf_path, cells=["c1"], write=False)
    assert list(ad_sub.obs_names) == ["c1", "c2"]
    assert ad_sub.X[0].sum() > 0
    assert ad_sub.X[1].sum() == 0
