"""Tests for ``sclr.bam.classify_nascent_mature``.

Synthetic BAM fixture with 4 deliberate read categories so the
containment-based scoring + retention classification can be verified
against ground truth.

Catalog
-------
One gene G (chr1, +) with TWO transcripts that share their first and
last exons but differ in the middle:

  TX_short:  E1(100-200) + E2_short(500-600) + E4(900-1000)
             → introns {(201-499), (601-899)}
  TX_long:   E1(100-200) + E2_long(400-700)  + E4(900-1000)
             → introns {(201-399), (701-899)}

Reads (all start at ref_start_0based = 99)
------------------------------------------
- ``short_mature``    101M299N101M299N101M       → r_set = {(201,499),(601,899)}
                                                   → fully spliced ⊂ TX_short
                                                   → spliced[TX_short] += 1
- ``long_mature``     101M199N301M199N101M       → r_set = {(201,399),(701,899)}
                                                   → fully spliced ⊂ TX_long
                                                   → spliced[TX_long] += 1
- ``short_retained``  101M299N702M               → r_set = {(201,499)}
                                                   → TX_short compatible
                                                     (spliced 201-499, retained 601-899)
                                                   → unspliced[TX_short] += 1
- ``short_both_retained``  1101M                 → r_set = {} (no CIGAR-N)
                                                   → compatible with BOTH txs (empty ⊂ anything),
                                                     T_short_spanned = both introns,
                                                     T_long_spanned = both introns,
                                                     both leave 2 retained, 0 spliced, 2 annotated
                                                     → every rank key ties → first-iter wins: TX_short
                                                   → unspliced[TX_short] += 1
- ``novel_intron``    101M200N600M               → r_set = {(201,400)} not in any T
                                                   → dropped (no compatible T)
- ``one_exon``        101M                       → r_set = {}, span [100, 200] —
                                                   ZERO intron spanned by any T
                                                   → dropped (uninformative)

Per-(cell, UMI) majority-vote test
----------------------------------
Three reads with cell ``c_0001`` and UMI ``UMI_dup`` on transcript
TX_short: two mature + one retained → majority = mature → spliced += 1
(one molecule emitted from three reads).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

pysam = pytest.importorskip("pysam")

from sclr import LongData, TranscriptCatalog, bam


REF_NAME = "chr1"
REF_LEN = 2000
CELLS = ["c_0001-1", "c_0002-1"]
RAW_BCS = ["c_0001", "c_0002"]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cat_two_tx():
    """Same 2-transcript catalog as test_bam_read_assignment.py for parity."""
    genes = pd.DataFrame({
        "chrom": ["chr1"], "start": [100], "end": [1000],
        "strand": ["+"], "biotype": ["pc"], "name": ["G"],
    }, index=pd.Index(["G"], name="gene_id"))
    transcripts = pd.DataFrame({
        "gene_id": ["G", "G"],
        "chrom": ["chr1", "chr1"], "start": [100, 100], "end": [1000, 1000],
        "strand": ["+", "+"], "length": [303, 503],
        "biotype": ["pc", "pc"], "novel": [False, False],
    }, index=pd.Index(["TX_short", "TX_long"], name="tx_id"))
    exons = pd.DataFrame([
        {"tx_id": "TX_short", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "TX_short", "exon_number": 2, "chrom": "chr1",
         "start": 500, "end": 600, "strand": "+"},
        {"tx_id": "TX_short", "exon_number": 3, "chrom": "chr1",
         "start": 900, "end": 1000, "strand": "+"},
        {"tx_id": "TX_long", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "TX_long", "exon_number": 2, "chrom": "chr1",
         "start": 400, "end": 700, "strand": "+"},
        {"tx_id": "TX_long", "exon_number": 3, "chrom": "chr1",
         "start": 900, "end": 1000, "strand": "+"},
    ])
    juncs = pd.DataFrame({
        "chrom": ["chr1", "chr1", "chr1", "chr1"],
        "start": [201, 601, 201, 701],
        "end":   [499, 899, 399, 899],
        "strand": ["+", "+", "+", "+"],
        "motif": ["GT-AG"] * 4, "canonical": [True] * 4, "novel": [False] * 4,
        "gene_id": ["G"] * 4, "gene_ids_all": [["G"]] * 4,
        "donor_site": [201, 601, 201, 701],
        "acceptor_site": [499, 899, 399, 899],
    }, index=pd.Index([
        "chr1:201-499:+", "chr1:601-899:+",
        "chr1:201-399:+", "chr1:701-899:+",
    ], name="junction_id"))
    tx2j = sp.csr_matrix(np.array([
        [True,  True,  False, False],
        [False, False, True,  True],
    ]), dtype=bool)
    return TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons,
        junctions=juncs, tx2junctions=tx2j,
    )


@pytest.fixture
def ld_2cells(cat_two_tx, classify_bam):
    obs = pd.DataFrame({"cluster": ["A", "B"]}, index=CELLS)
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
        obs=obs, var=pd.DataFrame(index=["G"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones((2, 2), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame({"gene_id": ["G", "G"]},
                        index=["TX_short", "TX_long"]),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad},
                  catalog=cat_two_tx)
    ld.obs["raw_barcode"] = RAW_BCS
    ld.add_bam(str(classify_bam), sample_name="sample1")
    return ld


def _make_header():
    return {"HD": {"VN": "1.6", "SO": "coordinate"},
            "SQ": [{"SN": REF_NAME, "LN": REF_LEN}]}


def _q_len(cigar):
    import re
    n = 0
    for m, op in re.findall(r"(\d+)([MIDNSHP=X])", cigar):
        if op in "MIS=X":
            n += int(m)
    return n


def _make_read(name, ref_start_0based, cigar, cb, ub, mapq=40):
    a = pysam.AlignedSegment()
    a.query_name = name
    a.query_sequence = "A" * _q_len(cigar)
    a.flag = 0
    a.reference_id = 0
    a.reference_start = ref_start_0based
    a.mapping_quality = mapq
    a.cigarstring = cigar
    a.query_qualities = pysam.qualitystring_to_array(
        "I" * len(a.query_sequence),
    )
    a.set_tag("CB", cb)
    a.set_tag("UB", ub)
    return a


@pytest.fixture
def classify_bam(tmp_path):
    """Synthetic BAM with the 6 read categories from the module docstring."""
    reads: list = []
    umi_counter = 0

    def add(name, cigar, cb, n, *, umi_override=None):
        nonlocal umi_counter
        for i in range(n):
            ub = umi_override if umi_override else f"UMI{umi_counter:06d}"
            reads.append(_make_read(
                name=f"{name}_{i}", ref_start_0based=99,
                cigar=cigar, cb=cb, ub=ub,
            ))
            if not umi_override:
                umi_counter += 1

    # All-cell-A reads to give an easy assertion target.
    add("short_mature",    "101M299N101M299N101M", RAW_BCS[0], 10)
    add("long_mature",     "101M199N301M199N101M", RAW_BCS[0], 6)
    add("short_retained",  "101M299N702M",         RAW_BCS[0], 4)
    add("short_both_ret",  "1101M",                RAW_BCS[0], 2)
    add("novel_intron",    "101M200N600M",         RAW_BCS[0], 3)
    add("one_exon",        "101M",                 RAW_BCS[0], 5)

    # Some reads for cell B
    add("short_mature_B",  "101M299N101M299N101M", RAW_BCS[1], 5)
    add("long_mature_B",   "101M199N301M199N101M", RAW_BCS[1], 3)

    # UMI-dedup test cluster: 3 reads with same UMI on cell A.
    # 2 mature + 1 retained → majority vote = mature.
    reads.append(_make_read(
        name="dedup_mat_1", ref_start_0based=99,
        cigar="101M299N101M299N101M", cb=RAW_BCS[0], ub="UMI_dup",
    ))
    reads.append(_make_read(
        name="dedup_mat_2", ref_start_0based=99,
        cigar="101M299N101M299N101M", cb=RAW_BCS[0], ub="UMI_dup",
    ))
    reads.append(_make_read(
        name="dedup_ret_1", ref_start_0based=99,
        cigar="101M299N702M", cb=RAW_BCS[0], ub="UMI_dup",
    ))

    reads.sort(key=lambda r: r.reference_start)
    bam_path = tmp_path / "classify.bam"
    with pysam.AlignmentFile(str(bam_path), "wb", header=_make_header()) as bf:
        for r in reads:
            bf.write(r)
    sorted_path = tmp_path / "classify.sorted.bam"
    pysam.sort("-o", str(sorted_path), str(bam_path))
    pysam.index(str(sorted_path))
    return sorted_path


# ---------------------------------------------------------------------------
# Smoke + return contract
# ---------------------------------------------------------------------------


class TestSmoke:
    def test_returns_anndata_tuple(self, ld_2cells, classify_bam):
        out = bam.classify_nascent_mature(ld_2cells)
        assert isinstance(out, tuple) and len(out) == 2
        tx_ad, gene_ad = out
        assert tx_ad is ld_2cells.mod["transcript"]
        assert gene_ad is ld_2cells.mod["gene"]

    def test_layers_attached(self, ld_2cells, classify_bam):
        bam.classify_nascent_mature(ld_2cells)
        assert "unspliced" in ld_2cells.mod["transcript"].layers
        assert "spliced" in ld_2cells.mod["transcript"].layers
        # gene-level layers attached by default
        assert "unspliced" in ld_2cells.mod["gene"].layers
        assert "spliced" in ld_2cells.mod["gene"].layers

    def test_aggregate_to_gene_false_skips_gene_layers(self, ld_2cells, classify_bam):
        ld_2cells.mod["gene"].layers.pop("unspliced", None)
        ld_2cells.mod["gene"].layers.pop("spliced", None)
        _, gene_ret = bam.classify_nascent_mature(
            ld_2cells, aggregate_to_gene=False,
        )
        assert gene_ret is None
        assert "unspliced" not in ld_2cells.mod["gene"].layers
        assert "spliced" not in ld_2cells.mod["gene"].layers


# ---------------------------------------------------------------------------
# Per-(cell, transcript) counts: ground truth
# ---------------------------------------------------------------------------


def _dense(layer):
    return layer.toarray() if sp.issparse(layer) else np.asarray(layer)


class TestCountsGroundTruth:
    def test_short_mature_counts(self, ld_2cells, classify_bam):
        bam.classify_nascent_mature(ld_2cells)
        spliced = _dense(ld_2cells.mod["transcript"].layers["spliced"])
        # cell A, TX_short: 10 short_mature + 1 dedup-cluster molecule
        # (3 reads voted majority-mature → 1 molecule)
        cell_a_idx = list(ld_2cells.mod["transcript"].obs_names).index(CELLS[0])
        tx_short_idx = list(ld_2cells.mod["transcript"].var_names).index("TX_short")
        # 10 short_mature reads (each unique UMI → each emits 1 molecule)
        # + 1 dedup_short cluster = 11 mature molecules
        assert spliced[cell_a_idx, tx_short_idx] == 11

    def test_long_mature_counts(self, ld_2cells, classify_bam):
        bam.classify_nascent_mature(ld_2cells)
        spliced = _dense(ld_2cells.mod["transcript"].layers["spliced"])
        cell_a_idx = list(ld_2cells.mod["transcript"].obs_names).index(CELLS[0])
        tx_long_idx = list(ld_2cells.mod["transcript"].var_names).index("TX_long")
        # 6 long_mature reads → 6 molecules
        assert spliced[cell_a_idx, tx_long_idx] == 6

    def test_short_retained_counts(self, ld_2cells, classify_bam):
        bam.classify_nascent_mature(ld_2cells)
        unspliced = _dense(ld_2cells.mod["transcript"].layers["unspliced"])
        cell_a_idx = list(ld_2cells.mod["transcript"].obs_names).index(CELLS[0])
        tx_short_idx = list(ld_2cells.mod["transcript"].var_names).index("TX_short")
        # 4 short_retained + 2 short_both_ret = 6 nascent molecules on TX_short
        # (no-CIGAR-N reads are compatible with both and retain two introns
        # on either; every rank key ties, first-iter = TX_short)
        assert unspliced[cell_a_idx, tx_short_idx] == 6

    def test_cell_b_independence(self, ld_2cells, classify_bam):
        bam.classify_nascent_mature(ld_2cells)
        spliced = _dense(ld_2cells.mod["transcript"].layers["spliced"])
        cell_b_idx = list(ld_2cells.mod["transcript"].obs_names).index(CELLS[1])
        tx_short_idx = list(ld_2cells.mod["transcript"].var_names).index("TX_short")
        tx_long_idx = list(ld_2cells.mod["transcript"].var_names).index("TX_long")
        assert spliced[cell_b_idx, tx_short_idx] == 5
        assert spliced[cell_b_idx, tx_long_idx] == 3


# ---------------------------------------------------------------------------
# UMI majority vote
# ---------------------------------------------------------------------------


class TestUmiDedup:
    def test_majority_mature_in_dedup_cluster(self, ld_2cells, classify_bam):
        bam.classify_nascent_mature(ld_2cells)
        # The UMI_dup cluster has 2 mature + 1 retained on TX_short.
        # Majority → mature → spliced += 1 (already counted under
        # test_short_mature_counts as the +1 in the 10+1 = 11 total).
        # Verify by isolating: rerun with only the dedup reads.
        # (Easier: check the metric counters.)
        m = ld_2cells.uns["nascent_mature_metrics"]
        # 10 short_mature + 6 long_mature + 4 short_retained
        # + 2 short_both_ret + 5 short_mature_B + 3 long_mature_B
        # + 3 dedup = 33 classified reads (novel + one_exon were dropped)
        assert m["n_reads_classified"] == 33
        # Molecules: 10 + 6 + 4 + 2 + 5 + 3 + 1 (dedup cluster) = 31
        assert m["n_molecules_emitted"] == 31


# ---------------------------------------------------------------------------
# Drop categories: novel + uninformative
# ---------------------------------------------------------------------------


class TestDropCategories:
    def test_novel_intron_reads_dropped(self, ld_2cells, classify_bam):
        bam.classify_nascent_mature(ld_2cells)
        m = ld_2cells.uns["nascent_mature_metrics"]
        # Exactly 3 novel_intron reads (CIGAR introduces (201, 400) which
        # isn't in any annotated transcript of G).
        assert m["n_reads_novel_introns"] == 3

    def test_one_exon_reads_dropped_as_no_span(self, ld_2cells, classify_bam):
        bam.classify_nascent_mature(ld_2cells)
        m = ld_2cells.uns["nascent_mature_metrics"]
        # The 5 one-exon reads have empty r_set (no CIGAR-N) AND span
        # [100, 200], which doesn't include either intron of either
        # transcript → no T has a spanned intron → bucketed as
        # 'no_spanned_intron', NOT as novel.
        assert m["n_reads_no_spanned_intron"] == 5


# ---------------------------------------------------------------------------
# Gene-level aggregation
# ---------------------------------------------------------------------------


class TestGeneAggregation:
    def test_gene_layer_equals_sum_of_tx(self, ld_2cells, classify_bam):
        bam.classify_nascent_mature(ld_2cells)
        gene_spliced = _dense(ld_2cells.mod["gene"].layers["spliced"])
        tx_spliced = _dense(ld_2cells.mod["transcript"].layers["spliced"])
        # G is the only gene, both transcripts belong to G.
        assert gene_spliced[:, 0].sum() == tx_spliced.sum()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_missing_catalog_raises(self, ld_2cells, classify_bam):
        # Strip the catalog
        ld_2cells.catalog = None
        with pytest.raises(ValueError, match="catalog"):
            bam.classify_nascent_mature(ld_2cells)

    def test_unknown_gene_raises(self, ld_2cells, classify_bam):
        with pytest.raises(ValueError, match="unknown gene_id"):
            bam.classify_nascent_mature(
                ld_2cells, genes=["G", "G_not_real"],
            )

    def test_min_reads_per_umi_too_small_raises(self, ld_2cells, classify_bam):
        with pytest.raises(ValueError, match="min_reads_per_umi"):
            bam.classify_nascent_mature(
                ld_2cells, min_reads_per_umi=0,
            )

    def test_no_bam_provenance_raises(self, cat_two_tx):
        """LongData without add_bam should fail when running classify."""
        obs = pd.DataFrame({"cluster": ["A", "B"]}, index=CELLS)
        gene_ad = AnnData(
            X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
            obs=obs, var=pd.DataFrame(index=["G"]),
        )
        tx_ad = AnnData(
            X=sp.csr_matrix(np.ones((2, 2), dtype=np.float32)),
            obs=obs,
            var=pd.DataFrame({"gene_id": ["G", "G"]},
                            index=["TX_short", "TX_long"]),
        )
        ld_no_bam = LongData({"gene": gene_ad, "transcript": tx_ad},
                             catalog=cat_two_tx)
        with pytest.raises(ValueError, match="ldata.bams"):
            bam.classify_nascent_mature(ld_no_bam)


# ---------------------------------------------------------------------------
# scVelo-compatible layer naming
# ---------------------------------------------------------------------------
#
# The exact layer names ``unspliced`` / ``spliced`` (scvelo's convention) are
# asserted by ``TestSmoke::test_layers_attached`` — kept there to avoid
# duplicating the same fixture-driven assertion in a second class.


# ---------------------------------------------------------------------------
# exclude_detained_introns
# ---------------------------------------------------------------------------
#
# The classify_bam fixture has 4 short_retained reads (CIGAR 101M299N702M):
#   r_set = {(201, 499)}; T_short_spanned = {(201, 499), (601, 899)}
#   → retained = {(601, 899)}
# Plus 2 short_both_ret reads (CIGAR 1101M, no CIGAR-N):
#   r_set = {}; T_short_spanned = {(201, 499), (601, 899)}
#   → retained = {(201, 499), (601, 899)}
#
# So:
#   - If detained_set = {(601, 899)} (1-based) → the 4 short_retained reads
#     have ALL their retained introns covered → they flip to spliced.
#     The 2 short_both_ret reads have one retained intron NOT in detained
#     → they stay unspliced.
#   - If detained_set = {(201, 499), (601, 899)} → all short_retained
#     AND all short_both_ret flip to spliced.


@pytest.fixture
def detained_df_partial():
    """DataFrame covering only intron (601-899) of TX_short.

    BED coords: chr1 600 899 (0-based half-open) → 1-based intronic
    inclusive (601, 899). Matches the TX_short second intron.
    """
    return pd.DataFrame({
        "chrom": ["chr1"],
        "start": [600],   # BED 0-based inclusive
        "end":   [899],   # BED 0-based exclusive
    })


@pytest.fixture
def detained_df_full():
    """DataFrame covering BOTH TX_short introns: (201, 499) and (601, 899)."""
    return pd.DataFrame({
        "chrom": ["chr1", "chr1"],
        "start": [200, 600],
        "end":   [499, 899],
    })


class TestDetainedFilter:
    def test_partial_rescues_some_short_retained(
        self, ld_2cells, classify_bam, detained_df_partial,
    ):
        # Without filter: unspliced[TX_short] on cell A = 4 + 2 = 6.
        # With partial filter (only (601-899) detained):
        #   - 4 short_retained reads: retained = {(601, 899)} ⊂ detained
        #     → rescued to spliced
        #   - 2 short_both_ret reads: retained = {(201, 499), (601, 899)},
        #     (201, 499) NOT in detained → still nascent
        bam.classify_nascent_mature(
            ld_2cells,
            exclude_detained_introns=detained_df_partial,
        )
        u = _dense(ld_2cells.mod["transcript"].layers["unspliced"])
        s = _dense(ld_2cells.mod["transcript"].layers["spliced"])
        cell_a = list(ld_2cells.mod["transcript"].obs_names).index(CELLS[0])
        tx_short = list(ld_2cells.mod["transcript"].var_names).index("TX_short")
        # short_both_ret remains nascent (2 reads, each unique UMI → 2 mol)
        assert u[cell_a, tx_short] == 2
        # spliced: 10 short_mature + 1 dedup molecule + 4 rescued = 15
        assert s[cell_a, tx_short] == 15

    def test_full_rescues_all_retained(
        self, ld_2cells, classify_bam, detained_df_full,
    ):
        bam.classify_nascent_mature(
            ld_2cells,
            exclude_detained_introns=detained_df_full,
        )
        u = _dense(ld_2cells.mod["transcript"].layers["unspliced"])
        s = _dense(ld_2cells.mod["transcript"].layers["spliced"])
        cell_a = list(ld_2cells.mod["transcript"].obs_names).index(CELLS[0])
        tx_short = list(ld_2cells.mod["transcript"].var_names).index("TX_short")
        # 0 nascent for cell A on TX_short (both retained intron sets
        # are subsets of the detained catalog)
        assert u[cell_a, tx_short] == 0
        # spliced: 10 short_mature + 1 dedup + 4 + 2 = 17
        assert s[cell_a, tx_short] == 17

    def test_rescue_metric_reported(
        self, ld_2cells, classify_bam, detained_df_partial,
    ):
        bam.classify_nascent_mature(
            ld_2cells,
            exclude_detained_introns=detained_df_partial,
        )
        m = ld_2cells.uns["nascent_mature_metrics"]
        # 4 short_retained reads + 1 dedup_ret_1 read (same CIGAR) each
        # had their per-read vote flipped → 5 reads rescued. (Of the
        # 5: 4 emit one rescued molecule each; the 5th lives inside
        # the UMI_dup cluster which was already majority-mature, so
        # no new molecule but the per-read vote count is honest.)
        assert m["n_reads_rescued_by_detained_filter"] == 5
        assert m["n_detained_introns_provided"] == 1
        assert m["n_detained_intron_hits"] > 0

    def test_bed_file_input(self, ld_2cells, classify_bam, tmp_path):
        bed = tmp_path / "detained.bed"
        # BED format: chrom \t start_0based \t end_excl
        bed.write_text("chr1\t600\t899\n")
        bam.classify_nascent_mature(
            ld_2cells,
            exclude_detained_introns=str(bed),
        )
        m = ld_2cells.uns["nascent_mature_metrics"]
        # Same 5 reads flipped as the DataFrame-input test
        assert m["n_reads_rescued_by_detained_filter"] == 5

    def test_chrom_mismatch_emits_warning(self, ld_2cells, classify_bam):
        # Use chrom '1' (no 'chr' prefix) — won't match catalog's 'chr1'.
        bad = pd.DataFrame({"chrom": ["1"], "start": [600], "end": [899]})
        with pytest.warns(UserWarning, match="chrom-naming mismatch"):
            bam.classify_nascent_mature(
                ld_2cells,
                exclude_detained_introns=bad,
            )

    def test_dataframe_missing_columns_raises(self, ld_2cells, classify_bam):
        bad = pd.DataFrame({"chrom": ["chr1"], "start": [600]})  # missing 'end'
        with pytest.raises(ValueError, match="missing columns"):
            bam.classify_nascent_mature(
                ld_2cells,
                exclude_detained_introns=bad,
            )

    def test_invalid_input_type_raises(self, ld_2cells, classify_bam):
        with pytest.raises(ValueError, match="expected None"):
            bam.classify_nascent_mature(
                ld_2cells,
                exclude_detained_introns=[("chr1", 600, 899)],  # list, not df
            )

    def test_empty_dataframe_raises(self, ld_2cells, classify_bam):
        empty = pd.DataFrame(columns=["chrom", "start", "end"])
        with pytest.raises(ValueError, match="zero entries"):
            bam.classify_nascent_mature(
                ld_2cells,
                exclude_detained_introns=empty,
            )

    def test_bad_width_raises(self, ld_2cells, classify_bam):
        bad = pd.DataFrame({"chrom": ["chr1"], "start": [600], "end": [500]})
        with pytest.raises(ValueError, match="end <= start"):
            bam.classify_nascent_mature(
                ld_2cells,
                exclude_detained_introns=bad,
            )

    def test_missing_file_raises(self, ld_2cells, classify_bam, tmp_path):
        with pytest.raises(FileNotFoundError, match="not found"):
            bam.classify_nascent_mature(
                ld_2cells,
                exclude_detained_introns=str(tmp_path / "missing.bed"),
            )

    def test_none_keeps_default_behavior(self, ld_2cells, classify_bam):
        # Pass-through: with explicit None we get the same numbers as
        # the no-arg call. This anchors backward compatibility.
        bam.classify_nascent_mature(
            ld_2cells,
            exclude_detained_introns=None,
        )
        u = _dense(ld_2cells.mod["transcript"].layers["unspliced"])
        cell_a = list(ld_2cells.mod["transcript"].obs_names).index(CELLS[0])
        tx_short = list(ld_2cells.mod["transcript"].var_names).index("TX_short")
        assert u[cell_a, tx_short] == 6   # 4 + 2 — unchanged by None


# ---------------------------------------------------------------------------
# Isoform ambiguity: an intron of one isoform inside an exon of another
# ---------------------------------------------------------------------------
# Gene G2 on chr1 100-1100:
#   TX_a exons (100,200) (500,1100)            → introns {(201,499)}
#   TX_b exons (100,200) (500,700) (900,1100)  → introns {(201,499),(701,899)}
# TX_b's second intron lies inside TX_a's second exon, so a read aligned
# continuously through 500-1100 is a mature TX_a molecule *or* a nascent
# TX_b molecule. The rule "fewest retained first" reads it as mature TX_a;
# the former "most annotated introns" tie-break called every such read
# unspliced TX_b.
#
# Reads (all start at ref_start_0based = 99):
#   a_mature   101M299N601M            r_set {(201,499)}; TX_a retains 0, TX_b retains 1
#                                       → spliced[TX_a] += 1, ambiguous += 1
#   b_mature   101M299N201M199N201M    r_set = TX_b's introns; TX_a incompatible
#                                       → spliced[TX_b] += 1
#   both_ret   1101M                   r_set {}; TX_a retains 1, TX_b retains 2
#                                       → unspliced[TX_a] += 1 (fewest retained)
#   b_partial  251M199N201M at 449     alignment starts 50 bp inside TX_b's first
#                                       intron (201-499) — entered, not spanned;
#                                       r_set {(701,899)}; TX_a incompatible
#                                       → unspliced[TX_b] += 1 (partial retention)


@pytest.fixture
def cat_ambig():
    genes = pd.DataFrame({
        "chrom": ["chr1"], "start": [100], "end": [1100],
        "strand": ["+"], "biotype": ["pc"], "name": ["G2"],
    }, index=pd.Index(["G2"], name="gene_id"))
    transcripts = pd.DataFrame({
        "gene_id": ["G2", "G2"],
        "chrom": ["chr1", "chr1"], "start": [100, 100], "end": [1100, 1100],
        "strand": ["+", "+"], "length": [702, 503],
        "biotype": ["pc", "pc"], "novel": [False, False],
    }, index=pd.Index(["TX_a", "TX_b"], name="tx_id"))
    exons = pd.DataFrame([
        {"tx_id": "TX_a", "exon_number": 1, "chrom": "chr1", "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "TX_a", "exon_number": 2, "chrom": "chr1", "start": 500, "end": 1100, "strand": "+"},
        {"tx_id": "TX_b", "exon_number": 1, "chrom": "chr1", "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "TX_b", "exon_number": 2, "chrom": "chr1", "start": 500, "end": 700, "strand": "+"},
        {"tx_id": "TX_b", "exon_number": 3, "chrom": "chr1", "start": 900, "end": 1100, "strand": "+"},
    ])
    juncs = pd.DataFrame({
        "chrom": ["chr1", "chr1"], "start": [201, 701], "end": [499, 899], "strand": ["+", "+"],
        "motif": ["GT-AG"] * 2, "canonical": [True] * 2, "novel": [False] * 2,
        "gene_id": ["G2"] * 2, "gene_ids_all": [["G2"]] * 2,
        "donor_site": [201, 701], "acceptor_site": [499, 899],
    }, index=pd.Index(["chr1:201-499:+", "chr1:701-899:+"], name="junction_id"))
    tx2j = sp.csr_matrix(np.array([[True, False], [True, True]]), dtype=bool)
    return TranscriptCatalog(genes=genes, transcripts=transcripts, exons=exons,
                             junctions=juncs, tx2junctions=tx2j)


@pytest.fixture
def ambig_bam(tmp_path):
    reads: list = []
    k = 0
    for name, cigar, start, n in (("a_mature", "101M299N601M", 99, 5),
                                  ("b_mature", "101M299N201M199N201M", 99, 3),
                                  ("both_ret", "1101M", 99, 2),
                                  ("b_partial", "251M199N201M", 449, 2)):
        for i in range(n):
            reads.append(_make_read(name=f"{name}_{i}", ref_start_0based=start, cigar=cigar,
                                    cb=RAW_BCS[0], ub=f"UMI{k:06d}"))
            k += 1
    reads.sort(key=lambda r: r.reference_start)
    raw = tmp_path / "ambig.bam"
    with pysam.AlignmentFile(str(raw), "wb", header=_make_header()) as bf:
        for r in reads:
            bf.write(r)
    out = tmp_path / "ambig.sorted.bam"
    pysam.sort("-o", str(out), str(raw))
    pysam.index(str(out))
    return out


@pytest.fixture
def ld_ambig(cat_ambig, ambig_bam):
    obs = pd.DataFrame({"cluster": ["A", "B"]}, index=CELLS)
    gene_ad = AnnData(X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)), obs=obs,
                      var=pd.DataFrame(index=["G2"]))
    tx_ad = AnnData(X=sp.csr_matrix(np.ones((2, 2), dtype=np.float32)), obs=obs,
                    var=pd.DataFrame({"gene_id": ["G2", "G2"]}, index=["TX_a", "TX_b"]))
    ld = LongData({"gene": gene_ad, "transcript": tx_ad}, catalog=cat_ambig)
    ld.obs["raw_barcode"] = RAW_BCS
    ld.add_bam(str(ambig_bam), sample_name="sample1")
    return ld


@pytest.fixture
def intronic_bam(tmp_path):
    """Two reads with no junction: one wholly inside the intron shared by
    TX_a and TX_b (201-499), one wholly inside TX_b's second intron
    (701-899), which is exonic in TX_a."""
    reads = [_make_read(name="in_shared_intron", ref_start_0based=249, cigar="201M",
                        cb=RAW_BCS[0], ub="UMI000100"),
             _make_read(name="in_b_intron", ref_start_0based=749, cigar="101M",
                        cb=RAW_BCS[0], ub="UMI000101")]
    raw = tmp_path / "intronic.bam"
    with pysam.AlignmentFile(str(raw), "wb", header=_make_header()) as bf:
        for r in reads:
            bf.write(r)
    out = tmp_path / "intronic.sorted.bam"
    pysam.sort("-o", str(out), str(raw))
    pysam.index(str(out))
    return out


class TestIntronicOnlyReads:
    def test_no_exonic_anchor_is_dropped(self, cat_ambig, intronic_bam):
        obs = pd.DataFrame({"cluster": ["A", "B"]}, index=CELLS)
        gene_ad = AnnData(X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)), obs=obs,
                          var=pd.DataFrame(index=["G2"]))
        tx_ad = AnnData(X=sp.csr_matrix(np.ones((2, 2), dtype=np.float32)), obs=obs,
                        var=pd.DataFrame({"gene_id": ["G2", "G2"]}, index=["TX_a", "TX_b"]))
        ld = LongData({"gene": gene_ad, "transcript": tx_ad}, catalog=cat_ambig)
        ld.obs["raw_barcode"] = RAW_BCS
        ld.add_bam(str(intronic_bam), sample_name="sample1")
        bam.classify_nascent_mature(ld)
        tx = ld.mod["transcript"]
        s = _dense(tx.layers["spliced"])
        u = _dense(tx.layers["unspliced"])
        a, b = list(tx.var_names).index("TX_a"), list(tx.var_names).index("TX_b")
        cell = list(tx.obs_names).index(CELLS[0])
        m = ld.uns["nascent_mature_metrics"]
        # inside the intron every transcript shares: no anchor anywhere -> dropped
        assert m["n_reads_intronic_only"] == 1
        # inside TX_b's intron but on TX_a's exon: an exonic read of TX_a that
        # spans no intron -> uninformative, never "retained TX_b"
        assert m["n_reads_no_spanned_intron"] == 1
        assert u[cell, b] == 0 and s[cell, a] == 0
        assert m["n_reads_classified"] == 0


class TestIsoformAmbiguity:
    def test_mature_explanation_wins(self, ld_ambig):
        bam.classify_nascent_mature(ld_ambig)
        tx = ld_ambig.mod["transcript"]
        s = _dense(tx.layers["spliced"])
        u = _dense(tx.layers["unspliced"])
        a, b = list(tx.var_names).index("TX_a"), list(tx.var_names).index("TX_b")
        cell = list(tx.obs_names).index(CELLS[0])
        assert s[cell, a] == 5          # continuous through TX_b's intron = mature TX_a
        assert s[cell, b] == 3
        assert u[cell, a] == 2          # retains an intron under every compatible T
        assert u[cell, b] == 2          # b_partial: alignment starts inside TX_b's intron

    def test_ambiguous_reads_counted(self, ld_ambig):
        bam.classify_nascent_mature(ld_ambig)
        m = ld_ambig.uns["nascent_mature_metrics"]
        assert m["n_reads_ambiguous_retention"] == 5
        assert m["n_reads_classified"] == 12
