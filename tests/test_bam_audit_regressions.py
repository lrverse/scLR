"""Targeted regression tests for bugs uncovered during the src/sclr/bam/ audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog

pysam = pytest.importorskip("pysam")

import sclr
from sclr import bam
from sclr.bam._bc import build_bam_bc_to_cell
from sclr.bam._io import build_chrom_map, iter_reads, open_bam
from sclr.bam._resolve import resolve_bam_context
from sclr.bam._txmatch import TxModels
from sclr.bam._variants import call_variants_on_read, load_variants
from tests._fixtures.bam import write_bam


def _tx_only_ldata(cells=("c1", "c2"), raw_bcs=("BC1", "BC2")) -> LongData:
    obs = pd.DataFrame({"sample_name": ["S1"] * len(cells), "raw_barcode": list(raw_bcs)}, index=list(cells))
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones((len(cells), 1), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame({"gene_id": ["G1"]}, index=["T1"]),
    )
    ld = LongData({"transcript": tx_ad})
    ld.obs["sample_name"] = obs["sample_name"]
    ld.obs["raw_barcode"] = obs["raw_barcode"]
    return ld


# ---------------------------------------------------------------------------
# 1. Core BAM infrastructure regressions
# ---------------------------------------------------------------------------


def test_iter_reads_drops_placeholder_tags_qcfail_and_rewinds(tmp_path):
    p = tmp_path / "infra.bam"
    header = {"HD": {"VN": "1.6"}, "SQ": [{"SN": "chr1", "LN": 5000}]}
    with pysam.AlignmentFile(str(p), "wb", header=header) as out:
        def _mk(name, flag, cigar, cb, ub):
            a = pysam.AlignedSegment()
            a.query_name = name
            a.flag = flag
            a.reference_id = 0
            a.reference_start = 100
            a.mapping_quality = 60
            if cigar is not None:
                a.cigartuples = cigar
                a.query_sequence = "A" * sum(l for op, l in cigar if op in (0, 1, 4))
            else:
                a.query_sequence = "A" * 50
            if cb is not None:
                a.set_tag("CB", cb)
            if ub is not None:
                a.set_tag("UB", ub)
            out.write(a)

        _mk("ok", 0, [(0, 50)], "BC1", "UMI1")
        _mk("dash_umi", 0, [(0, 50)], "BC1", "-")
        _mk("star_umi", 0, [(0, 50)], "BC1", "*")
        _mk("dot_umi", 0, [(0, 50)], "BC1", ".")
        _mk("dash_cb", 0, [(0, 50)], "-", "UMI2")
        _mk("qcfail", 0x200, [(0, 50)], "BC1", "UMI3")
        _mk("no_cigar", 0, None, "BC1", "UMI4")

    pysam.sort("-o", str(p) + ".s.bam", str(p))
    (p.parent / (p.name + ".s.bam")).replace(p)
    pysam.index(str(p))

    with open_bam(p) as bh:
        first = [r.query_name for r, _c, _u in iter_reads(bh, bam_bc_to_cell={"BC1": "c1"}, drop_no_umi=True)]
        # Reusing the same BamHandle with region=None must rewind cleanly.
        second = [r.query_name for r, _c, _u in iter_reads(bh, bam_bc_to_cell={"BC1": "c1"}, drop_no_umi=True)]
    assert first == ["ok"]
    assert second == ["ok"]


def test_chrom_map_mito_bc_na_and_transcript_only_resolve(tmp_path):
    assert build_chrom_map(["chrMT"], ["chrM", "M"]) == {"chrM": "chrMT", "M": "chrMT"}
    assert build_chrom_map(["M"], ["MT", "chrMT"]) == {"MT": "M", "chrMT": "M"}

    with pytest.raises(ValueError, match="missing or empty"):
        build_bam_bc_to_cell(["c1"], [pd.NA])
    with pytest.raises(ValueError, match="missing or empty"):
        build_bam_bc_to_cell(["c1"], [np.float32("nan")])

    # Transcript-only LongData without mod["gene"] resolves cleanly; duplicate cells raise.
    ld = _tx_only_ldata()
    p = write_bam(tmp_path / "t.bam", [])
    ld.add_bam(str(p), sample_name="S1")
    ctx = resolve_bam_context(ld)
    assert ctx.cells == ["c1", "c2"]
    with pytest.raises(ValueError, match="duplicate"):
        resolve_bam_context(ld, cells=["c1", "c1"])


def test_txmodels_ignores_explicit_sparse_zeros():
    genes = pd.DataFrame({"chrom": ["chr1"], "start": [100], "end": [500], "strand": ["+"]}, index=["G1"])
    txs = pd.DataFrame({"gene_id": ["G1"], "chrom": ["chr1"], "start": [100], "end": [500], "strand": ["+"]}, index=["T1"])
    exons = pd.DataFrame({"tx_id": ["T1"], "chrom": ["chr1"], "start": [100], "end": [500], "strand": ["+"]})
    juncs = pd.DataFrame({"chrom": ["chr1"], "start": [201], "end": [300], "strand": ["+"]}, index=["chr1:201-300:+"])
    tx2j = sp.csr_matrix(([False], ([0], [0])), shape=(1, 1), dtype=bool)
    cat = TranscriptCatalog(genes=genes, transcripts=txs, exons=exons, junctions=juncs, tx2junctions=tx2j)
    models = TxModels(cat, min_intron_size=30)
    assert models["G1"][0].introns == frozenset()


def test_coverage_profile_multi_bam_preserves_early_transcripts(tmp_path):
    genes = pd.DataFrame({"chrom": ["chr1"], "start": [100], "end": [900], "strand": ["+"]}, index=["G1"])
    txs = pd.DataFrame(
        {"gene_id": ["G1", "G1"], "chrom": ["chr1", "chr1"], "start": [100, 400], "end": [500, 900], "strand": ["+", "+"]},
        index=["T0", "T1"],
    )
    exons = pd.DataFrame(
        {"tx_id": ["T0", "T1"], "chrom": ["chr1", "chr1"], "start": [100, 400], "end": [500, 900], "strand": ["+", "+"]},
    )
    juncs = pd.DataFrame(columns=["chrom", "start", "end", "strand"], index=pd.Index([], name="junction_id"))
    cat = TranscriptCatalog(genes=genes, transcripts=txs, exons=exons, junctions=juncs, tx2junctions=sp.csr_matrix((2, 0), dtype=bool))

    b1 = write_bam(tmp_path / "s1.bam", [
        {"name": "r1", "ref_start_0based": 100, "cigar": "300M", "seq": "A" * 300, "cb": "BC1", "ub": "U1"},
        {"name": "r2", "ref_start_0based": 600, "cigar": "200M", "seq": "A" * 200, "cb": "BC1", "ub": "U2"},
    ])
    b2 = write_bam(tmp_path / "s2.bam", [
        {"name": f"s2_{i}", "ref_start_0based": 100, "cigar": "300M", "seq": "A" * 300, "cb": "BC1", "ub": f"V{i}"}
        for i in range(5)
    ])
    obs = pd.DataFrame({"sample_name": ["S1", "S2"], "raw_barcode": ["BC1", "BC1"]}, index=["c1", "c2"])
    tx_ad = AnnData(X=sp.csr_matrix(np.ones((2, 2), dtype=np.float32)), obs=obs, var=pd.DataFrame({"gene_id": ["G1", "G1"]}, index=["T0", "T1"]))
    ld = LongData({"transcript": tx_ad}, catalog=cat)
    ld.obs["sample_name"] = obs["sample_name"]
    ld.obs["raw_barcode"] = obs["raw_barcode"]
    ld.add_bam(str(b1), sample_name="S1", cells=["c1"])
    ld.add_bam(str(b2), sample_name="S2", cells=["c2"])

    df = sclr.pp.coverage_profile(ld, min_counts=2, n_bins=10, write=False)
    assert "T0" in set(df["tx_id"])
    assert float(df.loc[df["tx_id"] == "T0", "depth"].max()) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 2. APA, TSS/TES, Editing & Junction regressions
# ---------------------------------------------------------------------------


def test_apa_exact_1based_window_zero_and_variable_windows(tmp_path):
    ld = _tx_only_ldata(cells=("c1",), raw_bcs=("BC1",))
    # + read 0-based [350, 400) -> 1-based 3' end = 400; - read 0-based [350, 400) -> 1-based 3' end = 351
    # + read 0-based [1000, 1060) -> 1-based 3' end = 1060 (site A=1000 w=100 vs site B=1050 w=5 -> must match A!)
    p = write_bam(tmp_path / "apa.bam", [
        {"name": "p1", "ref_start_0based": 350, "cigar": "50M", "seq": "A" * 50, "cb": "BC1", "ub": "U1"},
        {"name": "m1", "ref_start_0based": 350, "cigar": "50M", "seq": "A" * 50, "cb": "BC1", "ub": "U2", "is_reverse": True},
        {"name": "v1", "ref_start_0based": 1000, "cigar": "60M", "seq": "A" * 60, "cb": "BC1", "ub": "U3"},
    ], ref_len=5000)
    ld.add_bam(str(p), sample_name="S1")
    sites = pd.DataFrame({
        "chrom": ["chr1", "chr1", "chr1", "chr1"],
        "polya_position": [400, 351, 1000, 1050],
        "strand": ["+", "-", "+", "+"],
        "gene_id": ["G1", "G2", "G3", "G3"],
        "window": [0, 0, 100, 5],
    })
    ad = bam.recover_apa_from_bam(ld, sites, write=False)
    cnt = np.asarray(ad.X.todense()).ravel()
    assert list(cnt) == [1, 1, 1, 0]


def test_tss_nested_gene_ignores_host_intron_skip(tmp_path):
    genes = pd.DataFrame(
        {"chrom": ["chr1", "chr1"], "start": [1000, 10000], "end": [20000, 10500], "strand": ["+", "+"]},
        index=["HOST", "NESTED"],
    )
    txs = pd.DataFrame(
        {"gene_id": ["HOST", "NESTED"], "chrom": ["chr1", "chr1"], "start": [1000, 10000], "end": [20000, 10500], "strand": ["+", "+"]},
        index=["TH", "TN"],
    )
    exons = pd.DataFrame({
        "tx_id": ["TH", "TH", "TN"], "chrom": ["chr1"] * 3,
        "start": [1000, 19800, 10000], "end": [1200, 20000, 10500], "strand": ["+"] * 3,
    })
    juncs = pd.DataFrame({"chrom": ["chr1"], "start": [1201], "end": [19799], "strand": ["+"]}, index=["chr1:1201-19799:+"])
    cat = TranscriptCatalog(genes=genes, transcripts=txs, exons=exons, junctions=juncs, tx2junctions=sp.csr_matrix(([True], ([0], [0])), shape=(2, 1)))

    # 10 host-gene spliced reads jumping right over NESTED via CIGAR N!
    reads = [
        {"name": f"h{i}", "ref_start_0based": 999, "cigar": "201M18599N201M", "seq": "A" * 402, "cb": "BC1", "ub": f"U{i}"}
        for i in range(10)
    ]
    p = write_bam(tmp_path / "nest.bam", reads, ref_len=25000)
    ld = _tx_only_ldata(cells=("c1",), raw_bcs=("BC1",))
    ld.catalog = cat
    ld.add_bam(str(p), sample_name="S1")

    ad = bam.recover_tss_tes_from_bam(ld, end="5p", genes=["NESTED"], min_reads_per_peak=1, write=False)
    assert ad.n_vars == 0


def test_editing_rejects_minority_base_n_skip_and_respects_custom_bases_and_strand(tmp_path):
    ld = _tx_only_ldata(cells=("c1",), raw_bcs=("BC1",))
    # Site 0: chr1:300 (+) A>G. U1 has 5 'C' + 1 'G' -> consensus is C (must NOT call G!).
    # U2 has 4 CIGAR-N skips + 1 'G' -> N skips do NOT count toward min_reads_per_umi=3!
    # Site 1: chr1:400 (+) C>T (APOBEC). U3 has 3 'T' -> edited! Plus antisense read ignored under strand="forward".
    reads = [
        {"name": f"c{i}", "ref_start_0based": 280, "cigar": "50M", "seq": "A" * 19 + "C" + "A" * 30, "cb": "BC1", "ub": "U1"}
        for i in range(5)
    ] + [
        {"name": "g0", "ref_start_0based": 280, "cigar": "50M", "seq": "A" * 19 + "G" + "A" * 30, "cb": "BC1", "ub": "U1"},
    ] + [
        {"name": f"ns{i}", "ref_start_0based": 250, "cigar": "20M100N20M", "seq": "A" * 40, "cb": "BC1", "ub": "U2"}
        for i in range(4)
    ] + [
        {"name": "g2", "ref_start_0based": 280, "cigar": "50M", "seq": "A" * 19 + "G" + "A" * 30, "cb": "BC1", "ub": "U2"},
    ] + [
        {"name": f"ap{i}", "ref_start_0based": 380, "cigar": "50M", "seq": "A" * 19 + "T" + "A" * 30, "cb": "BC1", "ub": "U3"}
        for i in range(3)
    ] + [
        {"name": f"anti{i}", "ref_start_0based": 380, "cigar": "50M", "seq": "A" * 19 + "C" + "A" * 30, "cb": "BC1", "ub": "U4", "is_reverse": True}
        for i in range(3)
    ]
    p = write_bam(tmp_path / "ed.bam", reads, ref_len=2000)
    ld.add_bam(str(p), sample_name="S1")
    sites = pd.DataFrame({
        "chrom": ["chr1", "chr1"],
        "pos": [300, 400],
        "strand": ["+", "+"],
        "ref_base": ["A", "C"],
        "alt_base": ["G", "T"],
    })
    ad = bam.recover_editing_from_bam(ld, sites, min_reads_per_umi=3, strand="forward", write=False)
    ed = np.asarray(ad.layers["edited"].todense()).ravel()
    un = np.asarray(ad.layers["unedited"].todense()).ravel()
    assert (ed[0], un[0]) == (0, 0)  # U1 consensus=C rejected; U2 had only 1 covering read (<3)
    assert (ed[1], un[1]) == (1, 0)  # U3 C>T edited counted; U4 antisense filtered out


def test_junction_ts_strand_rangeindex_and_min_anchor(tmp_path):
    ld = _tx_only_ldata(cells=("c1",), raw_bcs=("BC1",))
    p = tmp_path / "jc_ts.bam"
    header = {"HD": {"VN": "1.6"}, "SQ": [{"SN": "chr1", "LN": 5000}]}
    with pysam.AlignmentFile(str(p), "wb", header=header) as out:
        # Read 1: reverse-mapped (flag=16) with minimap2 ts:A:- -> transcript strand = '-' XOR True = '+'!
        # Read 2: forward-mapped (flag=0) with 2-bp left anchor (2M100N50M) -> filtered by min_anchor=5!
        for name, flag, cigar, ts, ub in [
            ("r_ts", 16, [(0, 50), (3, 100), (0, 50)], "-", "U1"),
            ("r_tiny_anchor", 0, [(0, 2), (3, 100), (0, 50)], "+", "U2"),
        ]:
            a = pysam.AlignedSegment()
            a.query_name = name
            a.flag = flag
            a.reference_id = 0
            a.reference_start = 200
            a.mapping_quality = 60
            a.cigartuples = cigar
            a.query_sequence = "A" * sum(l for op, l in cigar if op == 0)
            a.set_tag("CB", "BC1")
            a.set_tag("UB", ub)
            a.set_tag("ts", ts)
            out.write(a)
    pysam.sort("-o", str(p) + ".s.bam", str(p))
    (p.parent / (p.name + ".s.bam")).replace(p)
    pysam.index(str(p))
    ld.add_bam(str(p), sample_name="S1")

    # RangeIndex supplied junctions must preserve non-NaN var columns and match ts-resolved '+' strand.
    jc_df = pd.DataFrame({"chrom": ["chr1"], "start": [251], "end": [350], "strand": ["+"]})
    ad = bam.derive_junction_matrix(ld, junctions=jc_df, strand="ts", min_anchor=5, n_jobs=1, write=False)
    assert ad.var["chrom"].notna().all()
    assert int(ad.X[0, 0]) == 1


# ---------------------------------------------------------------------------
# 3. Variants, Alleles & Allelic Splicing regressions
# ---------------------------------------------------------------------------


def test_variants_nan_indel_boundaries_and_delins(tmp_path):
    # NaN ref/alt dropped (never turned into "NAN" indel!)
    df = pd.DataFrame({"chrom": ["chr1", "chr1"], "pos": [100, 120], "ref": ["A", "A"], "alt": [np.nan, "G"]})
    vdf, _nvars, metrics = load_variants(df)
    assert len(vdf) == 1
    assert metrics["variants_skipped_symbolic"] == 1

    # Build a BAM testing:
    # v0: pure insertion at pos 170 (A>AGTG -> start0=170, ref="", alt="GTG") with read carrying 10D spanning 170 -> code 2 (other, NOT 0!)
    # v1: exact deletion TACTT>T at pos 139 (start0=139, end0=143) with read carrying unrelated adjacent 1D at 143 -> code 0 (ref, NOT 2!)
    # v2: complex delins AT>GGG at pos 200 (start0=199, end0=201) -> ref='AT' (0), alt='GGG' (1), other='CG' (2)
    _, nv_ins, _ = load_variants(pd.DataFrame({"chrom": ["chr1"], "pos": [170], "ref": ["A"], "alt": ["AGTG"]}))
    _, nv_del, _ = load_variants(pd.DataFrame({"chrom": ["chr1"], "pos": [139], "ref": ["TACTT"], "alt": ["T"]}))
    _, nv_di, _ = load_variants(pd.DataFrame({"chrom": ["chr1"], "pos": [200], "ref": ["AT"], "alt": ["GGG"]}))

    p = write_bam(tmp_path / "v.bam", [
        {"name": "del_over_ins", "ref_start_0based": 100, "cigar": "65M10D25M", "seq": "A" * 90, "cb": "BC1", "ub": "U1"},
        {"name": "adj_del", "ref_start_0based": 100, "cigar": "43M1D20M", "seq": "A" * 63, "cb": "BC1", "ub": "U2"},
        {"name": "di_ref", "ref_start_0based": 190, "cigar": "20M", "seq": "C" * 9 + "AT" + "C" * 9, "cb": "BC1", "ub": "U3"},
        {"name": "di_alt", "ref_start_0based": 190, "cigar": "11M1I9M", "seq": "C" * 9 + "GGG" + "C" * 9, "cb": "BC1", "ub": "U4"},
        {"name": "di_oth", "ref_start_0based": 190, "cigar": "20M", "seq": "C" * 9 + "CG" + "C" * 9, "cb": "BC1", "ub": "U5"},
    ], ref_len=1000)
    with open_bam(p) as bh:
        reads_by_name = {r.query_name: r for r in bh.af}
    assert call_variants_on_read(reads_by_name["del_over_ins"], nv_ins) == [(0, 2)]
    assert call_variants_on_read(reads_by_name["adj_del"], nv_del, indel_pos_tol=0, indel_len_tol=0) == [(0, 0)]
    assert call_variants_on_read(reads_by_name["di_ref"], nv_di) == [(0, 0)]
    assert call_variants_on_read(reads_by_name["di_alt"], nv_di) == [(0, 1)]
    assert call_variants_on_read(reads_by_name["di_oth"], nv_di) == [(0, 2)]


def test_alleles_locus_flush_prevents_cross_gene_umi_collision(tmp_path):
    # Two distant loci (pos 120 and pos 20020) share the exact same (cell, UMI) across 3 cells ->
    # MUST NOT be merged into the same molecule_block!
    reads = []
    for k in range(4):
        reads.append({"name": f"a{k}", "ref_start_0based": 100, "cigar": "50M", "seq": "A" * 50, "cb": "BC1", "ub": f"U{k}"})
        reads.append({"name": f"b{k}", "ref_start_0based": 20000, "cigar": "50M", "seq": "A" * 50, "cb": "BC1", "ub": f"U{k}"})
    p = write_bam(tmp_path / "coll.bam", reads, ref_len=30000)
    ld = _tx_only_ldata(cells=("c1",), raw_bcs=("BC1",))
    ld.add_bam(str(p), sample_name="S1")
    vdf = pd.DataFrame({"chrom": ["chr1", "chr1"], "pos": [120, 20020], "ref": ["A", "A"], "alt": ["G", "G"]})
    ad = bam.recover_alleles_from_bam(ld, vdf, write=False)
    assert ad.var["molecule_block"].nunique() == 2


def test_allelic_splicing_chrom_norm_dedup_pairs_and_loh_strata(tmp_path):
    genes = pd.DataFrame({"chrom": ["chr1"], "start": [100], "end": [600], "strand": ["+"]}, index=["G1"])
    txs = pd.DataFrame({"gene_id": ["G1"], "chrom": ["chr1"], "start": [100], "end": [600], "strand": ["+"]}, index=["T1"])
    exons = pd.DataFrame({"tx_id": ["T1", "T1"], "chrom": ["chr1", "chr1"], "start": [100, 401], "end": [200, 600], "strand": ["+", "+"]})
    juncs = pd.DataFrame({"chrom": ["chr1"], "start": [201], "end": [400], "strand": ["+"]}, index=["chr1:201-400:+"])
    cat = TranscriptCatalog(genes=genes, transcripts=txs, exons=exons, junctions=juncs, tx2junctions=sp.csr_matrix(([True], ([0], [0])), shape=(1, 1)))

    # Stratum 0 (c1): LOH alt-only; Stratum 1 (c2): LOH ref-only -> ZERO informative CMH strata (must drop, not enter bh_fdr).
    reads = []
    for k in range(12):
        reads.append({"name": f"a{k}", "ref_start_0based": 100, "cigar": "100M200N100M", "seq": "A" * 19 + "G" + "A" * 180, "cb": "BC1", "ub": f"UA{k}"})
        reads.append({"name": f"r{k}", "ref_start_0based": 100, "cigar": "100M50N100M50N100M", "seq": "A" * 19 + "A" + "A" * 280, "cb": "BC2", "ub": f"UR{k}"})
    p = write_bam(tmp_path / "loh.bam", reads, ref_len=1000)
    ld = _tx_only_ldata(cells=("c1", "c2"), raw_bcs=("BC1", "BC2"))
    ld.catalog = cat
    ld.obs["stratum"] = ["S_ALT", "S_REF"]
    ld.add_bam(str(p), sample_name="S1")

    # Ensembl "1" against catalog "chr1" must map cleanly!
    v_ens = pd.DataFrame({"chrom": ["1"], "pos": [120], "ref": ["A"], "alt": ["G"]})
    res_unstrat = bam.allelic_splicing(ld, v_ens, write=False)
    assert len(res_unstrat) >= 1
    # Stratified LOH (zero both-allele strata) must yield 0 rows (not emit p=1.0 dead rows).
    res_loh = bam.allelic_splicing(ld, v_ens, strata_cols=["stratum"], write=False)
    assert res_loh.empty

    # Duplicate pair_id rows in count_allelic_junctions must NOT double-count cell molecules.
    row_201_400 = res_unstrat.loc[res_unstrat["junction"] == "201-400"].iloc[[0]]
    dup_pairs = pd.concat([row_201_400, row_201_400], ignore_index=True)
    cnt = bam.count_allelic_junctions(ld, pairs=dup_pairs, write=False)
    assert int(cnt["alt_inc"].sum()) == 12


# ---------------------------------------------------------------------------
# 4. IgH & Multi-donor tl.call_igh_clones regressions
# ---------------------------------------------------------------------------


def test_igh_short_read_symmetry_nan_needle_tie_and_multidonor_clonotype(tmp_path):
    pytest.importorskip("rapidfuzz")
    from rapidfuzz import fuzz

    from sclr.bam.igh import _score_cdr3

    # Short read < needle must NEVER match 100% via partial_ratio symmetry.
    nd = "ACGTACGTCTAGCTGACTAGCTGATCGA"  # 28 bp
    c_hit, sc_hit, _ = _score_cdr3(nd[:14], {"CL1": nd}, 9, {}, fuzz)
    assert c_hit is None
    assert sc_hit == 0.0

    # Multi-donor clonotype1 collision: Donor D1 has clonotype1 (IgG), Donor D2 has clonotype1 (IgA).
    # Must NEVER merge into false intra-clonal class switching!
    genes = pd.DataFrame(
        {"name": ["IGHG1", "IGHA1"], "chrom": ["chr14", "chr14"], "start": [1001, 3001], "end": [2900, 4900], "strand": ["-", "-"]},
        index=["G_G1", "G_A1"],
    )
    txs = pd.DataFrame(
        {"gene_id": ["G_G1", "G_A1"], "chrom": ["chr14", "chr14"], "start": [1001, 3001], "end": [2900, 4900], "strand": ["-", "-"]},
        index=["T_G1", "T_A1"],
    )
    exons = pd.DataFrame({
        "tx_id": ["T_G1", "T_A1"], "chrom": ["chr14", "chr14"],
        "start": [1801, 3801], "end": [2500, 4500], "strand": ["-", "-"],
    })
    juncs = pd.DataFrame(columns=["chrom", "start", "end", "strand"], index=pd.Index([], name="junction_id"))
    cat = TranscriptCatalog(genes=genes, transcripts=txs, exons=exons, junctions=juncs, tx2junctions=sp.csr_matrix((2, 0), dtype=bool))

    comp = str.maketrans("ACGT", "TGCA")
    def _rc(s: str) -> str:
        return s[::-1].translate(comp)

    nd1 = "ACGTACGTCTAGCTGACTAGCTGATCGA"
    nd2 = "TTTTGGGGCCCCAAAATTTTGGGGCCCC"
    reads = [
        {"name": f"d1_{k}", "ref_start_0based": 1800, "cigar": "500M", "seq": _rc(nd1 + "A" * 472), "cb": "BC1", "ub": f"U1_{k}", "is_reverse": True}
        for k in range(5)
    ] + [
        {"name": f"d2_{k}", "ref_start_0based": 3800, "cigar": "500M", "seq": _rc(nd2 + "A" * 472), "cb": "BC2", "ub": f"U2_{k}", "is_reverse": True}
        for k in range(5)
    ]
    p = write_bam(tmp_path / "igh_md.bam", reads, ref_name="chr14", ref_len=10000)
    ld = _tx_only_ldata(cells=("c_d1", "c_d2"), raw_bcs=("BC1", "BC2"))
    ld.catalog = cat
    ld.obs["donor"] = ["D1", "D2"]
    ld.add_bam(str(p), sample_name="S1")

    # Include a NaN needle row too -> must be cleanly ignored without breaking k-mer index!
    vdj = pd.DataFrame({
        "clone_id": ["clonotype1", "clonotype1", "bad_nan"],
        "needle_nt": [nd1, nd2, np.nan],
        "donor": ["D1", "D2", "D1"],
    })
    bam.profile_igh_from_bam(ld, vdj_clones=vdj, donor_col="donor", store_molecules=True)
    sclr.tl.call_igh_clones(ld, min_molecules=3)
    sw = ld.uns["igh_clones"]["tables"]["class_switching"]
    clones = ld.uns["igh_clones"]["tables"]["clones"]
    assert len(clones) == 2
    assert len(sw) == 0  # D1 IgG and D2 IgA must NEVER be merged as intra-clonal CSR!
