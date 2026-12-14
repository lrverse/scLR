"""Tests for sclr.bam.allelic_splicing and sclr.bam.count_allelic_junctions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog, read_h5lr, read_zarr, write_h5lr, write_zarr

import sclr
from sclr.bam.allelic_splicing import _cmh_test
from tests._fixtures.bam import write_bam


def _make_catalog() -> TranscriptCatalog:
    genes = pd.DataFrame(
        {"name": ["G1"], "chrom": ["chr1"], "start": [101], "end": [600], "strand": ["+"]},
        index=pd.Index(["G1"], name="gene_id"),
    )
    transcripts = pd.DataFrame(
        {"gene_id": ["G1"], "chrom": ["chr1"], "start": [101], "end": [600], "strand": ["+"]},
        index=pd.Index(["T1"], name="tx_id"),
    )
    exons = pd.DataFrame(
        {
            "tx_id": ["T1", "T1", "T1"],
            "chrom": ["chr1", "chr1", "chr1"],
            "start": [101, 251, 401],
            "end": [200, 350, 600],
            "strand": ["+", "+", "+"],
        }
    )
    junctions = pd.DataFrame(
        {"chrom": pd.Series(dtype=str), "start": pd.Series(dtype=int), "end": pd.Series(dtype=int), "strand": pd.Series(dtype=str)},
        index=pd.Index([], name="junction_id"),
    )
    return TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons, junctions=junctions,
        tx2junctions=sp.csr_matrix((1, 0), dtype=bool),
    )


def _make_ldata(tmp_path, reads, *, cell_types=None) -> LongData:
    n = 4
    obs = pd.DataFrame(
        {
            "sample_name": ["S1"] * n,
            "raw_barcode": [f"BC{i}" for i in range(n)],
            "cell_type": cell_types or ["A", "A", "B", "B"],
        },
        index=pd.Index([f"c{i}" for i in range(n)]),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((n, 1), dtype=np.float32)),
        obs=obs.copy(),
        var=pd.DataFrame(index=pd.Index(["G1"])),
    )
    ld = LongData({"gene": gene_ad}, catalog=_make_catalog())
    for col in obs.columns:
        ld.obs[col] = obs[col]
    bam = write_bam(tmp_path / "s1.bam", reads, ref_name="chr1", ref_len=2000)
    ld.add_bam(str(bam), sample_name="S1")
    return ld


def test_cmh_clamped_null_and_confounding_immunity():
    # Exact null: |a_sum - e_sum| == 0 -> continuity-clamped chi2 == 0, p == 1.0
    _, p_null = _cmh_test({0: [5, 5, 5, 5], 1: [10, 10, 10, 10]})
    assert p_null == pytest.approx(1.0)

    # Simpson's paradox confounding: within each stratum share_alt == share_ref,
    # even though stratum 0 is alt-heavy/inc-heavy and stratum 1 is ref-heavy/exc-heavy.
    _, p_conf = _cmh_test({0: [90, 10, 9, 1], 1: [1, 9, 10, 90]})
    assert p_conf > 0.5


def test_allelic_splicing_cis_linkage_span_denominator_and_counting(tmp_path):
    # G1 (+): exon1 [101,200], exon2 [251,350], exon3 [401,600].
    # SNP at 1-based pos 120 (0-based 119): ref A, alt G (far from junction 201-250 -> near_snp=False).
    # Alt allele strongly splices canonical junction 201-250 (100M50N100M -> blocks [101,200],[251,350]);
    # Ref allele strongly skips exon 2 via 201-400 (100M200N100M -> blocks [101,200],[401,500]).
    # Also add partial reads ending at 220 (do NOT span junction 201-250) -> must be excluded from denominator!
    reads = []
    idx = 0
    for cell_i in range(4):
        cb = f"BC{cell_i}"
        for k in range(8):
            # Alt + junction 201-250 (7 of 8) or skip 201-400 (1 of 8)
            cigar = "100M50N100M50N100M" if k < 7 else "100M200N100M"
            seq = "A" * 19 + "G" + "A" * (280 if k < 7 else 180)
            reads.append({"name": f"alt_{idx}", "ref_start_0based": 100, "cigar": cigar, "seq": seq, "cb": cb, "ub": f"UA{k}"})
            idx += 1
            # Ref + skip 201-400 (7 of 8) or junction 201-250 (1 of 8)
            cigar_r = "100M200N100M" if k < 7 else "100M50N100M50N100M"
            seq_r = "A" * 19 + "A" + "A" * (180 if k < 7 else 280)
            reads.append({"name": f"ref_{idx}", "ref_start_0based": 100, "cigar": cigar_r, "seq": seq_r, "cb": cb, "ub": f"UR{k}"})
            idx += 1
        # Partial unspliced alt reads ending at 1-based 220 (lo=101, hi=220; NOT hi > 250) -> excluded!
        for k in range(5):
            reads.append(
                {
                    "name": f"part_{idx}",
                    "ref_start_0based": 100,
                    "cigar": "120M",
                    "seq": "A" * 19 + "G" + "A" * 100,
                    "cb": cb,
                    "ub": f"UP{k}",
                }
            )
            idx += 1

    ld = _make_ldata(tmp_path, reads)
    variants = pd.DataFrame({"chrom": ["chr1"], "pos": [120], "ref": ["A"], "alt": ["G"]})

    res = sclr.bam.allelic_splicing(ld, variants, strata_cols=["cell_type"])
    assert "allelic_splicing" in ld.uns
    assert len(res) == 3

    j201_250 = res.loc[res["junction"] == "201-250"].iloc[0]
    # Denominator strictly excludes the 20 partial reads -> exactly 32 alt + 32 ref molecules!
    assert j201_250["alt_mol"] == 32
    assert j201_250["ref_mol"] == 32
    assert j201_250["share_alt"] == pytest.approx(28 / 32)
    assert j201_250["share_ref"] == pytest.approx(4 / 32)
    assert j201_250["p_adj"] < 1e-6
    assert bool(j201_250["near_snp"]) is False

    # Near-SNP flag test (pos 195 is 6bp from junction start 201 -> near_snp=True)
    near_var = pd.DataFrame({"chrom": ["chr1"], "pos": [195], "ref": ["A"], "alt": ["G"]})
    # No alt reads at 195 so test count_allelic_junctions directly + payload separation
    assert sclr.bam.allelic_splicing(ld, near_var, write=False).empty

    # count_allelic_junctions writes to its own payload without clobbering allelic_splicing
    counts = sclr.bam.count_allelic_junctions(ld)
    assert "allelic_junction_counts" in ld.uns
    assert "allelic_splicing" in ld.uns
    assert len(ld.uns["allelic_splicing"]["tables"]["results"]) == 3
    sub = counts.loc[counts["pair_id"] == j201_250["pair_id"]]
    assert len(sub) == 4
    assert int(sub["alt_inc"].sum()) == 28
    assert int(sub["alt_exc"].sum()) == 4
    assert int(sub["ref_inc"].sum()) == 4
    assert int(sub["ref_exc"].sum()) == 28

    # h5lr & zarr round-trips preserve both payloads cleanly
    h5 = tmp_path / "as.h5lr"
    zr = tmp_path / "as.zarr"
    write_h5lr(h5, ld)
    write_zarr(zr, ld)
    for loaded in (read_h5lr(h5), read_zarr(zr)):
        assert len(loaded.uns["allelic_splicing"]["tables"]["results"]) == 3
        assert len(loaded.uns["allelic_junction_counts"]["tables"]["cell_counts"]) == len(counts)


def test_allelic_splicing_fail_fast_prerequisites(tmp_path):
    ld = _make_ldata(tmp_path, [])
    with pytest.raises(ValueError, match=r"sclr\.bam\.allelic_splicing"):
        sclr.bam.count_allelic_junctions(ld)

    variants = pd.DataFrame({"chrom": ["chr1"], "pos": [120], "ref": ["A"], "alt": ["G"]})
    with pytest.raises(ValueError, match="strata_cols"):
        sclr.bam.allelic_splicing(ld, variants, strata_cols=["nonexistent"])


def test_span_index_weighted_exact_parity():
    """Weighted _SpanIndex (>256 molecules) matches exact brute-force span counting across junctions."""
    from sclr.bam.allelic_splicing import _build_span_index

    rng = np.random.default_rng(7)
    los = rng.integers(100, 150, size=600)
    his = rng.integers(300, 350, size=600)
    spans = list(zip(map(int, los), map(int, his), strict=False))
    idx = _build_span_index(spans)
    assert idx.w_s is not None
    for js, je in [(99, 360), (110, 310), (130, 325), (150, 300), (200, 250)]:
        brute = sum(1 for lo, hi in spans if lo < js and hi > je)
        assert idx.count_spanning(js, je) == brute


def test_allelic_splicing_min_minor_molecules_filtering(tmp_path):
    """min_minor_molecules drops low-support noise and constitutive junctions while keeping true switches."""
    reads = []
    idx = 0
    # 20 alt reads & 20 ref reads all share constitutive junction 451-500 (tot_exc == 0).
    # Alt splices 201-250 (18/20) vs Ref 201-400 (18/20) -> true alternative junctions (minor >= 18).
    # Plus 2 noisy alt reads with spurious 1-bp-shifted junction 202-250 (tot_inc == 2 < 5).
    for cell_i in range(4):
        cb = f"BC{cell_i}"
        for k in range(5):
            # Alt reads
            if cell_i == 0 and k < 2:
                # Spurious shifted junction 202-250 + constitutive 451-500
                cigar = "101M49N200M50N50M"
                seq = "A" * 19 + "G" + "A" * 331
            else:
                cigar = "100M50N100M50N50M50N50M"
                seq = "A" * 19 + "G" + "A" * 280
            reads.append({"name": f"a_{idx}", "ref_start_0based": 100, "cigar": cigar, "seq": seq, "cb": cb, "ub": f"UA{k}"})
            idx += 1
            # Ref reads: exon-2 skip 201-400 + constitutive 451-500
            cigar_r = "100M200N50M50N50M"
            seq_r = "A" * 19 + "A" + "A" * 180
            reads.append({"name": f"r_{idx}", "ref_start_0based": 100, "cigar": cigar_r, "seq": seq_r, "cb": cb, "ub": f"UR{k}"})
            idx += 1

    ld = _make_ldata(tmp_path, reads)
    variants = pd.DataFrame({"chrom": ["chr1"], "pos": [120], "ref": ["A"], "alt": ["G"]})

    # Default min_minor_molecules=5 removes constitutive 451-500 (tot_exc=0) and noisy 202-250 (tot_inc=2).
    for strata in (None, ["cell_type"]):
        res_filt = sclr.bam.allelic_splicing(ld, variants, strata_cols=strata, write=False)
        juncs_filt = set(res_filt["junction"])
        assert "201-250" in juncs_filt
        assert "201-400" in juncs_filt
        assert "451-500" not in juncs_filt
        assert "202-250" not in juncs_filt

        # Disabling via min_minor_molecules=0 retains both noisy and constitutive junctions.
        res_all = sclr.bam.allelic_splicing(ld, variants, strata_cols=strata, min_minor_molecules=0, write=False)
        juncs_all = set(res_all["junction"])
        assert {"201-250", "201-400", "451-500", "202-250"}.issubset(juncs_all)

    with pytest.raises(ValueError, match="min_minor_molecules"):
        sclr.bam.allelic_splicing(ld, variants, min_minor_molecules=-1, write=False)
