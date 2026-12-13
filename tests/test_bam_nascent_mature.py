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

pytest.importorskip("pysam")

from sclr import LongData, TranscriptCatalog, bam
from tests._fixtures.bam import write_bam

CELLS = ["c_0001-1", "c_0002-1"]
RAW_BCS = ["c_0001", "c_0002"]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cat_two_tx():
    """Build the same 2-transcript catalog as test_bam_read_assignment.py, for parity."""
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


@pytest.fixture(scope="module")
def classify_bam(tmp_path_factory):
    """Synthetic BAM with the 6 read categories from the module docstring."""
    reads: list = []
    umi_counter = 0

    def add(name, cigar, cb, n, *, umi_override=None):
        nonlocal umi_counter
        for i in range(n):
            ub = umi_override if umi_override else f"UMI{umi_counter:06d}"
            reads.append({
                "name": f"{name}_{i}", "ref_start_0based": 99,
                "cigar": cigar, "cb": cb, "ub": ub,
            })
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
    reads.append({
        "name": "dedup_mat_1", "ref_start_0based": 99,
        "cigar": "101M299N101M299N101M", "cb": RAW_BCS[0], "ub": "UMI_dup",
    })
    reads.append({
        "name": "dedup_mat_2", "ref_start_0based": 99,
        "cigar": "101M299N101M299N101M", "cb": RAW_BCS[0], "ub": "UMI_dup",
    })
    reads.append({
        "name": "dedup_ret_1", "ref_start_0based": 99,
        "cigar": "101M299N702M", "cb": RAW_BCS[0], "ub": "UMI_dup",
    })

    return write_bam(tmp_path_factory.mktemp("nm_classify") / "classify.bam", reads)


# ---------------------------------------------------------------------------
# Smoke + return contract
# ---------------------------------------------------------------------------


class TestSmoke:
    def test_returns_anndata_tuple(self, ld_2cells, classify_bam):
        out = bam.classify_nascent_mature(ld_2cells)
        assert isinstance(out, tuple)
        assert len(out) == 2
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
        with pytest.raises(ValueError, match=r"ldata\.bams"):
            bam.classify_nascent_mature(ld_no_bam)


# ---------------------------------------------------------------------------
# scVelo-compatible layer naming
# ---------------------------------------------------------------------------
#
# The exact layer names ``unspliced`` / ``spliced`` (scvelo's convention) are
# asserted by ``TestSmoke::test_layers_attached`` — kept there to avoid
# duplicating the same fixture-driven assertion in a second class.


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


@pytest.fixture(scope="module")
def ambig_bam(tmp_path_factory):
    reads: list = []
    k = 0
    for name, cigar, start, n in (("a_mature", "101M299N601M", 99, 5),
                                  ("b_mature", "101M299N201M199N201M", 99, 3),
                                  ("both_ret", "1101M", 99, 2),
                                  ("b_partial", "251M199N201M", 449, 2)):
        for i in range(n):
            reads.append({"name": f"{name}_{i}", "ref_start_0based": start, "cigar": cigar,
                                    "cb": RAW_BCS[0], "ub": f"UMI{k:06d}"})
            k += 1
    return write_bam(tmp_path_factory.mktemp("nm_ambig") / "ambig.bam", reads)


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


@pytest.fixture(scope="module")
def intronic_bam(tmp_path_factory):
    """Write two junction-free reads, each wholly inside an intron.

    One lies inside the intron shared by TX_a and TX_b (201-499), one inside
    TX_b's second intron (701-899), which is exonic in TX_a.
    """
    reads = [{"name": "in_shared_intron", "ref_start_0based": 249, "cigar": "201M",
                        "cb": RAW_BCS[0], "ub": "UMI000100"},
             {"name": "in_b_intron", "ref_start_0based": 749, "cigar": "101M",
                        "cb": RAW_BCS[0], "ub": "UMI000101"}]
    return write_bam(tmp_path_factory.mktemp("nm_intronic") / "intronic.bam", reads)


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
        assert u[cell, b] == 0
        assert s[cell, a] == 0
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


# ---------------------------------------------------------------------------
# Isoform-identified subset — the ``*_unique`` layers
# ---------------------------------------------------------------------------


class TestIsoformUniqueLayers:
    def test_tie_assigned_molecules_leave_the_unique_layers(self, ld_2cells, classify_bam):
        bam.classify_nascent_mature(ld_2cells)
        tx = ld_2cells.mod["transcript"]
        s, u = _dense(tx.layers["spliced"]), _dense(tx.layers["unspliced"])
        su, uu = _dense(tx.layers["spliced_unique"]), _dense(tx.layers["unspliced_unique"])
        a = list(tx.var_names).index("TX_short")
        cell = list(tx.obs_names).index(CELLS[0])
        # short_both_ret (1101M, two molecules) ties TX_short and TX_long on
        # (2 retained, 0 spliced); the tie-break hands it to TX_short, the
        # unique layer does not
        assert u[cell, a] == 6
        assert uu[cell, a] == 4
        # every spliced molecule names its transcript through its junctions
        assert (su == s).all()
        m = ld_2cells.uns["nascent_mature_metrics"]
        assert m["n_molecules_tx_unique"] == m["n_molecules_emitted"] - 2

    def test_rank_differences_count_as_identified(self, ld_ambig):
        # both_ret (1101M) retains 1 intron under TX_a and 2 under TX_b: a
        # rank difference, not a tie, so the molecule is isoform-identified.
        # b_partial is TX_b's only through a read end 50 bases inside an
        # intron: unspliced, but not in the unique layer
        bam.classify_nascent_mature(ld_ambig)
        tx = ld_ambig.mod["transcript"]
        a, b = list(tx.var_names).index("TX_a"), list(tx.var_names).index("TX_b")
        cell = list(tx.obs_names).index(CELLS[0])
        u, uu = _dense(tx.layers["unspliced"]), _dense(tx.layers["unspliced_unique"])
        assert (uu[cell, a], u[cell, a]) == (2, 2)
        assert (uu[cell, b], u[cell, b]) == (0, 2)
        assert (_dense(tx.layers["spliced_unique"]) == _dense(tx.layers["spliced"])).all()
        m = ld_ambig.uns["nascent_mature_metrics"]
        assert m["n_molecules_unspliced_end_only"] == 2
        assert m["n_molecules_tx_unique"] == m["n_molecules_emitted"] - 2

    @pytest.mark.parametrize(("start", "cigar", "unique"), [
        (1100, "1201M", True),     # 1100-2300 runs through intron 1 (1201-1999)
        (1100, "151M", False),     # 1100-1250: its 3' end lies 50 bases inside intron 1
        (1950, "251M799N201M", False),   # starts 50 bases inside intron 1, splices intron 2
    ])
    def test_an_unspliced_molecule_identifies_its_state_only_through_a_spanned_intron(
        self, tmp_path, start, cigar, unique,
    ):
        ld = _gtf_ld(tmp_path, [("G", "+", {"G.T1": T3})], [("r", start, cigar, "U1")])
        bam.classify_nascent_mature(ld)
        assert _counts(ld, "unspliced") == {"G.T1": 1}
        assert _counts(ld, "unspliced_unique") == ({"G.T1": 1} if unique else {})

    def test_a_read_excising_the_retained_intron_does_not_identify_the_state(self, tmp_path):
        # two reads of the molecule start 50 and 40 bases inside intron 1, a third
        # spans it and excises it: the vote (2 to 1) keeps intron 1 retained, but
        # no read runs through it unexcised
        reads = [("e1", 1950, "251M799N201M", "U1"), ("e2", 1960, "241M799N201M", "U1"),
                 ("s", 1100, "101M799N201M", "U1")]
        ld = _gtf_ld(tmp_path, [("G", "+", {"G.T1": T3})], reads)
        bam.classify_nascent_mature(ld)
        assert _counts(ld, "unspliced") == {"G.T1": 1}
        assert _counts(ld, "unspliced_unique") == {}
        assert ld.uns["nascent_mature_metrics"]["n_molecules_unspliced_end_only"] == 1

    def test_a_gene_listed_twice_is_counted_once(self, tmp_path):
        ld = _gtf_ld(tmp_path, [("G", "+", {"G.T1": T3})], [("r", 1100, "1201M", "U1")])
        bam.classify_nascent_mature(ld, genes=["G", "G"])
        assert _counts(ld, "unspliced") == {"G.T1": 1}

    def test_write_false_carries_unique_layers(self, ld_2cells, classify_bam):
        out, _ = bam.classify_nascent_mature(ld_2cells, write=False)
        assert "unspliced_unique" in out.layers
        assert "spliced_unique" in out.layers
        assert "unspliced_unique" not in ld_2cells.mod["transcript"].layers

    def test_write_false_returns_the_gene_sums_on_a_copy(self, ld_2cells, classify_bam):
        out, gene = bam.classify_nascent_mature(ld_2cells, write=False)
        assert gene is not ld_2cells.mod["gene"]
        assert "spliced" not in ld_2cells.mod["gene"].layers
        assert _dense(gene.layers["spliced"]).sum() == _dense(out.layers["spliced"]).sum()
        assert _dense(gene.layers["unspliced"]).sum() == _dense(out.layers["unspliced"]).sum()


# ---------------------------------------------------------------------------
# A read inside one isoform's exon is not a retained read of its sibling
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def exonic_bam(tmp_path_factory):
    """Write reads lying within TX_long's second exon (400-700) plus one retained read.

    The exon overlaps both TX_short introns (201-499, 601-899): under TX_long
    the reads span no intron, under TX_short they enter two. The extra read
    spans TX_short's second intron unspliced *and* reaches exon 1 —
    genuinely retained, not explained by any exon.
    """
    reads = [{"name": f"in_long_exon_{i}", "ref_start_0based": 449, "cigar": "201M",
                        "cb": RAW_BCS[0], "ub": f"UMI00020{i}"} for i in range(4)]
    reads.append({"name": "short_ret_spanned", "ref_start_0based": 99, "cigar": "101M299N702M",
                            "cb": RAW_BCS[0], "ub": "UMI000300"})
    return write_bam(tmp_path_factory.mktemp("nm_exonic") / "exonic.bam", reads)


class TestExonicInOtherTranscript:
    def test_exonic_elsewhere_is_uninformative(self, cat_two_tx, exonic_bam):
        obs = pd.DataFrame({"cluster": ["A", "B"]}, index=CELLS)
        gene_ad = AnnData(X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)), obs=obs,
                          var=pd.DataFrame(index=["G"]))
        tx_ad = AnnData(X=sp.csr_matrix(np.ones((2, 2), dtype=np.float32)), obs=obs,
                        var=pd.DataFrame({"gene_id": ["G", "G"]}, index=["TX_short", "TX_long"]))
        ld = LongData({"gene": gene_ad, "transcript": tx_ad}, catalog=cat_two_tx)
        ld.obs["raw_barcode"] = RAW_BCS
        ld.add_bam(str(exonic_bam), sample_name="sample1")
        bam.classify_nascent_mature(ld)
        tx = ld.mod["transcript"]
        u = _dense(tx.layers["unspliced"])
        a = list(tx.var_names).index("TX_short")
        cell = list(tx.obs_names).index(CELLS[0])
        m = ld.uns["nascent_mature_metrics"]
        # the four exonic reads: not retained TX_short molecules
        assert m["n_reads_exonic_in_other_transcript"] == 4
        assert m["n_reads_no_spanned_intron"] == 0
        # the spanned retention is still called
        assert u[cell, a] == 1
        assert m["n_reads_classified"] == 1


# ---------------------------------------------------------------------------
# Scenarios from the long-read audit (GTF-built catalogs)
# ---------------------------------------------------------------------------


def _gtf_ld(tmp_path, genes, reads, *, ref_len=10_000):
    """LongData over a catalog from ``[(gene_id, strand, {tx_id: exons})]`` and a BAM of ``reads``.

    ``reads``: ``(name, start_1based, cigar, umi[, is_reverse])`` on cell c_0001.
    """
    lines = []
    for gid, strand, txs in genes:
        gs = min(a for ex in txs.values() for a, _ in ex)
        ge = max(b for ex in txs.values() for _, b in ex)
        lines.append(f'chr1\tsim\tgene\t{gs}\t{ge}\t.\t{strand}\t.\tgene_id "{gid}"; gene_name "{gid}";')
        for tx, ex in txs.items():
            lines.append(f'chr1\tsim\ttranscript\t{ex[0][0]}\t{ex[-1][1]}\t.\t{strand}\t.\t'
                         f'gene_id "{gid}"; transcript_id "{tx}";')
            lines += [f'chr1\tsim\texon\t{a}\t{b}\t.\t{strand}\t.\tgene_id "{gid}"; transcript_id "{tx}";'
                      for a, b in ex]
    (tmp_path / "cat.gtf").write_text("\n".join(lines) + "\n")
    cat = TranscriptCatalog.from_gtf(tmp_path / "cat.gtf")
    bam_reads = [{"name": r[0], "ref_start_0based": r[1] - 1, "cigar": r[2], "cb": RAW_BCS[0], "ub": r[3],
                  "is_reverse": r[4] if len(r) > 4 else False} for r in reads]
    bam_path = write_bam(tmp_path / "scenario.bam", bam_reads, ref_len=ref_len)
    obs = pd.DataFrame({"cluster": ["A", "B"]}, index=CELLS)
    gids = [g for g, _, _ in genes]
    txs = [t for _, _, m in genes for t in m]
    gene_ad = AnnData(X=sp.csr_matrix((2, len(gids)), dtype=np.float32), obs=obs, var=pd.DataFrame(index=gids))
    tx_ad = AnnData(X=sp.csr_matrix((2, len(txs)), dtype=np.float32), obs=obs,
                    var=pd.DataFrame({"gene_id": [g for g, _, m in genes for _ in m]}, index=txs))
    ld = LongData({"gene": gene_ad, "transcript": tx_ad}, catalog=cat)
    ld.obs["raw_barcode"] = RAW_BCS
    ld.add_bam(str(bam_path), sample_name="sample1")
    return ld


def _counts(ld, layer):
    """``{tx_id: molecules in cell c_0001}`` for one transcript layer, zeros left out."""
    tx = ld.mod["transcript"]
    m = _dense(tx.layers[layer])[list(tx.obs_names).index(CELLS[0])]
    return {t: int(v) for t, v in zip(tx.var_names, m, strict=True) if v}


T4 = [(1000, 1200), (2000, 2200), (3000, 3200), (4000, 4500)]      # introns 1201-1999, 2201-2999, 3201-3999
T3 = [(1000, 1200), (2000, 2200), (3000, 3500)]                    # introns 1201-1999, 2201-2999


class TestTranscriptSpan:
    """A transcript explains a read only if it lies under most of it."""

    def test_a_fragment_under_part_of_the_read_does_not_explain_it(self, tmp_path):
        # 2050-3200 | 4000-4400: intron 2 run through, intron 3 spliced. The 3'
        # fragment (exons 3-4) covers 652 of the read's 1,551 bases, T1 all of
        # them: the fragment is no explanation, and T1 calls the retention
        read = [("ret_I2", 2050, "1151M799N401M", "U1")]
        for txs in ({"G.T1": T4}, {"G.T1": T4, "G.frag": [(3000, 3200), (4000, 4500)]}):
            ld = _gtf_ld(tmp_path, [("G", "+", txs)], read)
            bam.classify_nascent_mature(ld)
            assert _counts(ld, "unspliced_unique") == {"G.T1": 1}, txs
            assert _counts(ld, "spliced") == {}

    def test_a_read_past_its_best_transcripts_end_does_not_identify_it(self, tmp_path):
        # the same read, with a fragment starting 200 bases upstream of exon 3
        # (2800): it covers most of the read and explains it as mature with a
        # start 750 bases further upstream — annotated ends are often short —
        # so the molecule is called spliced and identifies neither isoform
        read = [("ret_I2", 2050, "1151M799N401M", "U1")]
        ld = _gtf_ld(tmp_path, [("G", "+", {"G.T1": T4, "G.frag": [(2800, 3200), (4000, 4500)]})], read)
        bam.classify_nascent_mature(ld)
        assert _counts(ld, "spliced") == {"G.frag": 1}
        assert _counts(ld, "spliced_unique") == {}
        assert _counts(ld, "unspliced_unique") == {}

    @pytest.mark.parametrize("sibling", [None, [(3300, 3500)], [(1000, 1100)], [(1000, 1200), (1500, 1700)]])
    def test_a_sibling_under_little_or_none_of_the_read_is_no_explanation(self, tmp_path, sibling):
        # 2100-3400 runs through intron 2; a mono-exonic or multi-exon sibling
        # under the read's 3' end, or elsewhere in the gene, used to read it
        # as exonic and drop it
        txs = {"G.T1": T3} if sibling is None else {"G.T1": T3, "G.sib": sibling}
        ld = _gtf_ld(tmp_path, [("G", "+", txs)], [("nojunc", 2100, "1301M", "U1")])
        bam.classify_nascent_mature(ld)
        assert _counts(ld, "unspliced_unique") == {"G.T1": 1}
        assert ld.uns["nascent_mature_metrics"]["n_reads_exonic_in_other_transcript"] == 0

    def test_read_past_a_shorter_isoform_end_identifies_the_longer(self, tmp_path):
        # same introns, last exon ending at 4200 vs 4500: a read reaching 4400
        # is the long isoform's; one ending at 4150 fits both
        txs = {"G.long": T4, "G.short": [*T4[:3], (4000, 4200)]}
        reads = [("past", 3100, "101M799N401M", "U1"), ("inside", 3100, "101M799N151M", "U2")]
        ld = _gtf_ld(tmp_path, [("G", "+", txs)], reads)
        bam.classify_nascent_mature(ld)
        assert _counts(ld, "spliced_unique") == {"G.long": 1}
        assert sum(_counts(ld, "spliced").values()) == 2


class TestTranscriptEndTolerance:
    """A read may run 50 bases past an annotated start or end before those bases count against it."""

    @pytest.mark.parametrize(("upstream", "unique"), [(40, True), (100, False)])
    def test_alternative_start_inside_another_isoforms_intron(self, tmp_path, upstream, unique):
        # G.short starts at exon 3 (3000), right after G.long's intron 2; a
        # spliced read starting `upstream` bases before 3000 lies in that
        # intron. G.short explains it as mature either way: at 40 bases the
        # start is within its spread, at 100 it may as well be G.long
        # retaining intron 2, so it identifies neither
        txs = {"G.long": T4, "G.short": T4[2:]}
        read = [("r", 3000 - upstream, f"{201 + upstream}M799N301M", "U1")]
        ld = _gtf_ld(tmp_path, [("G", "+", txs)], read)
        bam.classify_nascent_mature(ld)
        assert _counts(ld, "spliced") == {"G.short": 1}
        assert _counts(ld, "spliced_unique") == ({"G.short": 1} if unique else {})

    @pytest.mark.parametrize(("past", "unique"), [(30, False), (100, True)])
    def test_read_end_past_a_shorter_isoform(self, tmp_path, past, unique):
        txs = {"G.long": T4, "G.short": [*T4[:3], (4000, 4200)]}
        ld = _gtf_ld(tmp_path, [("G", "+", txs)], [("r", 3100, f"101M799N{201 + past}M", "U1")])
        bam.classify_nascent_mature(ld)
        assert _counts(ld, "spliced_unique") == ({"G.long": 1} if unique else {})
        assert sum(_counts(ld, "spliced").values()) == 1


class TestCatalogIntronSize:
    def test_a_gap_the_aligner_never_opens_is_not_retained(self, tmp_path):
        # exon records 2 bp apart (1201-1202): reads crossing the gap with M,
        # D or a short N are spliced molecules
        txs = {"G.T1": [(1000, 1200), (1203, 1400), (2000, 2300)]}
        reads = [("M_over_gap", 1100, "301M599N201M", "U1"), ("D_over_gap", 1100, "101M2D198M599N201M", "U2"),
                 ("N_over_gap", 1100, "101M2N198M599N201M", "U3")]
        ld = _gtf_ld(tmp_path, [("G", "+", txs)], reads)
        bam.classify_nascent_mature(ld)
        assert _counts(ld, "spliced") == {"G.T1": 3}
        assert _counts(ld, "unspliced") == {}


class TestMolecules:
    def test_reads_without_a_umi_are_dropped(self, tmp_path):
        reads = [(f"spl{i}", 1100, "101M799N201M", "") for i in range(5)] + \
                [(f"uns{i}", 1100, "1101M", "") for i in range(3)]
        ld = _gtf_ld(tmp_path, [("G", "+", {"G.T1": [(1000, 1200), (2000, 2300)]})], reads)
        bam.classify_nascent_mature(ld)
        m = ld.uns["nascent_mature_metrics"]
        assert m["n_reads_no_umi"] == 8
        assert m["n_molecules_emitted"] == 0

    def test_a_read_that_does_not_reach_an_intron_casts_no_vote_on_it(self, tmp_path):
        # one long read retains intron 2; two short reads of the same UMI
        # splice intron 3 and never reach intron 2
        reads = [("long_ret", 1100, "101M799N1201M799N401M", "UX"), ("short1", 3100, "101M799N401M", "UX"),
                 ("short2", 3150, "51M799N401M", "UX")]
        ld = _gtf_ld(tmp_path, [("G", "+", {"G.T1": T4})], reads)
        bam.classify_nascent_mature(ld)
        assert _counts(ld, "unspliced") == {"G.T1": 1}
        assert ld.uns["nascent_mature_metrics"]["n_molecules_emitted"] == 1

    def test_one_umi_is_one_molecule_on_the_transcript_all_its_reads_fit(self, tmp_path):
        # the long read skips exon 2 (only Tskip has 1201-2999); the truncated
        # read fits both isoforms
        txs = {"G.Tfull": T4, "G.Tskip": [(1000, 1200), (3000, 3200), (4000, 4500)]}
        reads = [("full_skip", 1100, "101M1799N201M799N401M", "UY"), ("trunc", 3100, "101M799N401M", "UY")]
        ld = _gtf_ld(tmp_path, [("G", "+", txs)], reads)
        bam.classify_nascent_mature(ld)
        assert _counts(ld, "spliced_unique") == {"G.Tskip": 1}
        assert ld.uns["nascent_mature_metrics"]["n_molecules_emitted"] == 1

    def test_reads_with_no_common_transcript_are_not_a_molecule(self, tmp_path):
        txs = {"G.a": [(1000, 1200), (2000, 2200)], "G.b": [(1000, 1200), (2500, 2700)]}
        reads = [("to_a", 1100, "101M799N101M", "UZ"), ("to_b", 1100, "101M1299N101M", "UZ")]
        ld = _gtf_ld(tmp_path, [("G", "+", txs)], reads)
        bam.classify_nascent_mature(ld)
        m = ld.uns["nascent_mature_metrics"]
        assert m["n_molecules_conflicting"] == 1
        assert m["n_molecules_emitted"] == 0


class TestOverlappingGenes:
    def test_antisense_gene_read_is_not_this_genes(self, tmp_path):
        # a reverse-mapped read inside a '-' gene's exon that straddles the
        # '+' gene's exon 1 / intron 1 boundary
        genes = [("G", "+", {"G.T1": [(1000, 1200), (2000, 2300)]}), ("Gas", "-", {"Gas.T1": [(1150, 1350)]})]
        ld = _gtf_ld(tmp_path, genes, [("antisense", 1160, "181M", "U1", True)])
        bam.classify_nascent_mature(ld)
        assert _counts(ld, "unspliced") == {}
        assert ld.uns["nascent_mature_metrics"]["n_reads_wrong_strand"] == 1

    def test_a_read_two_genes_explain_equally_is_counted_in_neither(self, tmp_path):
        # a read-through gene shares the first gene's two exons
        genes = [("Ga", "+", {"Ga.T1": [(1000, 1200), (2000, 2200)]}),
                 ("Grt", "+", {"Grt.T1": [(1000, 1200), (2000, 2200), (5000, 5200)]})]
        ld = _gtf_ld(tmp_path, genes, [("shared", 1100, "101M799N101M", "U1")])
        bam.classify_nascent_mature(ld)
        assert _counts(ld, "spliced") == {}
        assert ld.uns["nascent_mature_metrics"]["n_reads_multi_gene"] == 2   # one per locus walked

    def test_a_read_goes_to_the_gene_that_explains_it_better(self, tmp_path):
        # a gene nested in the host's intron: a host pre-mRNA read running
        # through the nested gene retains one host intron, but the nested
        # gene's intron and the host intron beyond its span
        genes = [("Host", "+", {"Host.T1": [(1000, 1200), (5000, 5200)]}),
                 ("Nest", "+", {"Nest.T1": [(2000, 2200), (3000, 3200)]})]
        ld = _gtf_ld(tmp_path, genes, [("host_pre", 1100, "4001M", "U1")])
        bam.classify_nascent_mature(ld)
        assert _counts(ld, "unspliced_unique") == {"Host.T1": 1}
        m = ld.uns["nascent_mature_metrics"]
        assert m["n_reads_other_gene"] == 1
        # walking one gene at a time reaches the same verdict
        bam.classify_nascent_mature(ld, genes=["Nest"])
        assert _counts(ld, "unspliced") == {}


class TestReadsOverlappingTwoLoci:
    def test_a_read_running_from_one_gene_into_the_next_is_weighed_against_both(self, tmp_path):
        # tandem genes whose loci do not overlap; a read-through read runs
        # through A's intron and 100 bases into B's. Each walk weighs it
        # against both genes: A lies under most of it, so it is A's
        # retaining molecule, counted once
        genes = [("A", "+", {"A.T1": [(1000, 1200), (2000, 2200)]}),
                 ("B", "+", {"B.T1": [(3000, 3200), (4000, 4200)]})]
        ld = _gtf_ld(tmp_path, genes, [("through", 1100, "2201M", "U1")])      # 1100-3300
        bam.classify_nascent_mature(ld)
        assert _counts(ld, "unspliced") == {"A.T1": 1}
        assert ld.uns["nascent_mature_metrics"]["n_reads_other_gene"] == 1    # B's walk

    def test_a_small_gene_under_a_host_pre_mrna_does_not_take_it(self, tmp_path):
        # a mono-exonic gene (a snoRNA, say) inside the host's intron: it
        # lies under 201 of the read's 2,001 bases and is no explanation
        genes = [("Host", "+", {"Host.T1": [(1000, 1200), (3000, 3200)]}),
                 ("Sno", "+", {"Sno.T1": [(2000, 2100)]})]
        ld = _gtf_ld(tmp_path, genes, [("host_pre", 1100, "2001M", "U1")])     # 1100-3100
        bam.classify_nascent_mature(ld)
        assert _counts(ld, "unspliced_unique") == {"Host.T1": 1}
        assert ld.uns["nascent_mature_metrics"]["n_reads_exonic_in_other_transcript"] == 0

    def test_a_read_two_tandem_genes_explain_equally_is_counted_in_neither(self, tmp_path):
        # the read covers as much of A as of B: neither walk takes it
        genes = [("A", "+", {"A.T1": [(1000, 1200), (2000, 2200)]}),
                 ("B", "+", {"B.T1": [(2400, 2600), (3400, 3600)]})]
        ld = _gtf_ld(tmp_path, genes, [("through", 1601, "1400M", "U1")])      # 1601-3000
        bam.classify_nascent_mature(ld)
        assert _counts(ld, "unspliced") == {}
        assert ld.uns["nascent_mature_metrics"]["n_reads_multi_gene"] == 2

    def test_outside_every_transcript_is_not_intronic(self, tmp_path):
        # two isoforms of one gene that do not overlap; a read between them
        txs = {"G.a": [(1000, 1200), (2000, 2200)], "G.b": [(5000, 5200), (6000, 6200)]}
        ld = _gtf_ld(tmp_path, [("G", "+", txs)], [("between", 3000, "500M", "U1"), ("in_a_intron", 1400, "300M", "U2")])
        bam.classify_nascent_mature(ld)
        m = ld.uns["nascent_mature_metrics"]
        assert m["n_reads_outside_transcripts"] == 1
        assert m["n_reads_intronic_only"] == 1


class TestReadCategories:
    def test_known_introns_in_a_novel_combination(self, tmp_path):
        txs = {"G.s": [(100, 200), (500, 600), (900, 1000)], "G.l": [(100, 200), (400, 700), (900, 1000)]}
        ld = _gtf_ld(tmp_path, [("G", "+", txs)], [("combo", 100, "101M299N201M199N101M", "U1")])
        bam.classify_nascent_mature(ld)
        m = ld.uns["nascent_mature_metrics"]
        assert m["n_reads_novel_combination"] == 1
        assert m["n_reads_novel_introns"] == 0
        assert m["n_reads_no_spanned_intron"] == 0

    @pytest.mark.parametrize(("start", "cigar", "kind"), [
        (1100, "120M", "not_unspliced"),      # ends 1219: 19 bases into intron 1 — slop
        (1100, "121M", "unspliced"),          # ends 1220: 20 bases into intron 1
        (1981, "220M799N201M", "not_unspliced"),  # starts 19 bases inside intron 1
        (1980, "221M799N201M", "unspliced"),  # starts 20 bases inside intron 1
    ])
    def test_intron_entry_threshold(self, tmp_path, start, cigar, kind):
        ld = _gtf_ld(tmp_path, [("G", "+", {"G.T1": T3})], [("r", start, cigar, "U1")])
        bam.classify_nascent_mature(ld)
        m = ld.uns["nascent_mature_metrics"]
        if kind == "unspliced":
            assert _counts(ld, "unspliced") == {"G.T1": 1}
            assert m["n_molecules_unspliced_end_only"] == 1
        else:
            assert _counts(ld, "unspliced") == {}
