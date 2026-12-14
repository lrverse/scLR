"""Tests for ``sclr.bam.splicing_order`` and ``sclr.pl.splicing_order_arrows``.

Design
------
Synthetic 1-gene catalog with 2 introns:

    Gene G  (chr1, + strand)
      exon1: 100..200
      intron1: 201..499
      exon2: 500..600
      intron2: 601..899
      exon3: 900..1000

A long read spanning the whole transcript can be in one of four states
for the (intron1, intron2) pair:

    (s, s)  CIGAR 101M 299N 101M 299N 101M   — both spliced; not informative
    (s, r)  CIGAR 101M 299N 401M             — intron1 first; informative
    (r, s)  CIGAR 501M 299N 101M             — intron2 first; informative
    (r, r)  CIGAR 901M                       — both retained; not informative

We synthesise:
  - 30 (s, r) reads  → strong evidence that intron 1 is spliced before 2
  -  5 (r, s) reads  → minority opposite
  - 30 (s, s) reads  → uninformative ballast
  -  5 (r, r) reads  → uninformative ballast

Expected: asymmetry = (30 - 5) / (30 + 5) = +0.714; binomial 30/35 is
highly significant against p=0.5.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

pytest.importorskip("pysam")

from sclr import LongData, TranscriptCatalog, bam, pl
from tests._fixtures.bam import write_bam

CELLS = ["c_0001-1", "c_0002-1"]
RAW_BCS = ["c_0001", "c_0002"]


# ---------------------------------------------------------------------------
# Catalog + LongData fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cat_gene_2_introns():
    """1 gene with 1 transcript through 3 exons (= 2 introns)."""
    genes = pd.DataFrame({
        "chrom": ["chr1"], "start": [100], "end": [1000],
        "strand": ["+"], "biotype": ["pc"], "name": ["G"],
    }, index=pd.Index(["G"], name="gene_id"))
    transcripts = pd.DataFrame({
        "gene_id": ["G"], "chrom": ["chr1"],
        "start": [100], "end": [1000], "strand": ["+"],
        "length": [303], "biotype": ["pc"], "novel": [False],
    }, index=pd.Index(["TX1"], name="tx_id"))
    exons = pd.DataFrame([
        {"tx_id": "TX1", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "TX1", "exon_number": 2, "chrom": "chr1",
         "start": 500, "end": 600, "strand": "+"},
        {"tx_id": "TX1", "exon_number": 3, "chrom": "chr1",
         "start": 900, "end": 1000, "strand": "+"},
    ])
    junctions = pd.DataFrame({
        "chrom": ["chr1", "chr1"],
        "start": [201, 601], "end": [499, 899],
        "strand": ["+", "+"],
        "motif": ["GT-AG", "GT-AG"],
        "canonical": [True, True], "novel": [False, False],
        "gene_id": ["G", "G"], "gene_ids_all": [["G"], ["G"]],
        "donor_site": [201, 601], "acceptor_site": [499, 899],
    }, index=pd.Index(["chr1:201-499:+", "chr1:601-899:+"],
                      name="junction_id"))
    tx2j = sp.csr_matrix(np.array([[True, True]]), dtype=bool)
    return TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons,
        junctions=junctions, tx2junctions=tx2j,
    )


@pytest.fixture
def ld_2cells(cat_gene_2_introns, order_bam):
    obs = pd.DataFrame({"cluster": ["A", "B"]}, index=CELLS)
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
        obs=obs, var=pd.DataFrame(index=["G"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
        obs=obs, var=pd.DataFrame({"gene_id": ["G"]}, index=["TX1"]),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad},
                  catalog=cat_gene_2_introns)
    ld.obs["raw_barcode"] = RAW_BCS
    ld.add_bam(str(order_bam), sample_name="sample1")
    return ld


@pytest.fixture(scope="module")
def order_bam(tmp_path_factory):
    """Synthesize the four splicing-state populations."""
    # Read CIGARs for each state:
    #   (s, s) : exon1(101bp) N(intron1, 299bp) exon2(101bp) N(intron2, 299bp) exon3(101bp)
    #   (s, r) : exon1(101bp) N(intron1, 299bp) [exon2+intron2+exon3 = 501bp continuous]
    #   (r, s) : [exon1+intron1+exon2 = 501bp continuous] N(intron2, 299bp) exon3(101bp)
    #   (r, r) : 901bp continuous (no splices)
    state_to_cigar = {
        "ss": "101M299N101M299N101M",
        "sr": "101M299N501M",
        "rs": "501M299N101M",
        "rr": "901M",
    }
    state_counts = {"ss": 30, "sr": 30, "rs": 5, "rr": 5}

    reads = []
    umi = 0
    for state, cigar in state_to_cigar.items():
        n = state_counts[state]
        for i in range(n):
            # alternate cells (irrelevant to the kinetic test)
            cb_raw = RAW_BCS[i % 2]
            reads.append({
                "name": f"{state}_{i}", "ref_start_0based": 99,
                "cigar": cigar, "cb": cb_raw, "ub": f"UMI{umi:06d}",
            })
            umi += 1
    return write_bam(tmp_path_factory.mktemp("so_order") / "order.bam", reads)


# ===========================================================================
# Contract
# ===========================================================================


class TestSplicingOrder:
    def test_runs_and_writes_payload(self, ld_2cells, order_bam):
        df = bam.splicing_order(
            ld_2cells,
            min_reads_per_pair=10, min_informative_per_pair=5,
        )
        assert isinstance(df, pd.DataFrame)
        assert "splicing_order" in ld_2cells.uns
        payload = ld_2cells.uns["splicing_order"]
        assert payload["summary"]["n_pairs_tested"] == 1
        assert "results" in payload["tables"]

    def test_asymmetry_matches_designed_direction(self, ld_2cells, order_bam):
        df = bam.splicing_order(
            ld_2cells,
            min_reads_per_pair=10, min_informative_per_pair=5,
        )
        # 1 gene, 2 introns → exactly 1 pair
        assert len(df) == 1
        row = df.iloc[0]
        assert row["n_sr"] == 30
        assert row["n_rs"] == 5
        assert row["n_ss"] == 30
        assert row["n_rr"] == 5
        # Asymmetry positive (intron1 spliced first), close to +0.714
        assert row["order_asymmetry"] == pytest.approx(25 / 35, abs=1e-6)
        # Highly significant
        assert row["p_value"] < 1e-3
        assert row["p_adj"] < 1e-3

    def test_below_threshold_not_tested(self, ld_2cells, order_bam):
        """Setting min_informative very high → asymmetry / p stays NaN."""
        df = bam.splicing_order(
            ld_2cells,
            min_reads_per_pair=10, min_informative_per_pair=10_000,
        )
        assert len(df) == 1
        row = df.iloc[0]
        assert np.isnan(row["order_asymmetry"])
        assert np.isnan(row["p_value"])
        assert np.isnan(row["p_adj"])

    def test_below_min_reads_skipped(self, ld_2cells, order_bam):
        df = bam.splicing_order(
            ld_2cells,
            min_reads_per_pair=10_000,
        )
        assert len(df) == 0

    def test_no_catalog_raises(self, ld_2cells, order_bam):
        ld_2cells.catalog = None
        with pytest.raises(ValueError, match="no catalog"):
            bam.splicing_order(ld_2cells)

    def test_genes_filter_unknown_raises(self, ld_2cells, order_bam):
        with pytest.raises(ValueError, match="unknown gene_id"):
            bam.splicing_order(
                ld_2cells,
                genes=["NOT_A_GENE"],
            )

    def test_bad_min_reads_per_pair_raises(self, ld_2cells, order_bam):
        with pytest.raises(ValueError, match="min_reads_per_pair"):
            bam.splicing_order(
                ld_2cells, min_reads_per_pair=0,
            )

    def test_strand_minus_reverses_intron_order(
        self, ld_2cells, order_bam,
    ):
        """Flipping the gene strand flips the intron order labels but maps the buckets symmetrically."""
        ld_2cells.catalog.genes.loc["G", "strand"] = "-"
        # the reads are forward-mapped, i.e. on the strand opposite to the
        # now '-' gene: strand="reverse" keeps exactly those
        df = bam.splicing_order(
            ld_2cells,
            min_reads_per_pair=10, min_informative_per_pair=5, strand="reverse",
        )
        assert len(df) == 1
        row = df.iloc[0]
        # When the gene is on '-' strand, intron at chr1:601-899 is now
        # listed first (it's the 5' intron in mRNA orientation), so n_sr
        # is the count of "601-899 spliced AND 201-499 retained" — which
        # corresponds to our designed (r, s) bucket = 5.
        assert row["n_sr"] == 5
        assert row["n_rs"] == 30
        # Asymmetry should be negative now
        assert row["order_asymmetry"] < 0


# ===========================================================================
# pl.splicing_order_arrows
# ===========================================================================


class TestArrowsPlot:
    def _run(self, ld):
        bam.splicing_order(
            ld,
            min_reads_per_pair=10, min_informative_per_pair=5,
        )
        return ld

    def test_plot_renders(self, ld_2cells, order_bam):
        from ggplot2_py.plot import GGPlot, ggplot_build
        self._run(ld_2cells)
        p = pl.splicing_order_arrows(ld_2cells, "G")
        assert isinstance(p, GGPlot)
        ggplot_build(p)

    def test_no_payload_raises(self, ld_2cells):
        with pytest.raises(ValueError, match="not found"):
            pl.splicing_order_arrows(ld_2cells, "G")

    def test_unknown_gene_raises(self, ld_2cells, order_bam):
        self._run(ld_2cells)
        with pytest.raises(ValueError, match="not in results"):
            pl.splicing_order_arrows(ld_2cells, "BOGUS")

    def test_show_insignificant_doesnt_crash(self, ld_2cells, order_bam):
        self._run(ld_2cells)
        from ggplot2_py.plot import GGPlot
        p = pl.splicing_order_arrows(
            ld_2cells, "G",
            show_insignificant=True,
        )
        assert isinstance(p, GGPlot)


# ===========================================================================
# Catalog introns the aligner can never open
# ===========================================================================


@pytest.fixture
def cat_with_tiny_intron(cat_gene_2_introns):
    """Add a 2-bp gap between two exon records to the gene's junction table.

    GENCODE carries such records: no read ever splices it, so it would be
    'retained' on every molecule.
    """
    j = cat_gene_2_introns.junctions.copy()
    tiny = pd.DataFrame({
        "chrom": ["chr1"], "start": [541], "end": [542], "strand": ["+"],
        "motif": ["NN-NN"], "canonical": [False], "novel": [False],
        "gene_id": ["G"], "gene_ids_all": [["G"]],
        "donor_site": [541], "acceptor_site": [542],
    }, index=pd.Index(["chr1:541-542:+"], name="junction_id"))
    junctions = pd.concat([j, tiny])
    tx2j = sp.csr_matrix(np.array([[True, True, True]]), dtype=bool)
    return TranscriptCatalog(
        genes=cat_gene_2_introns.genes, transcripts=cat_gene_2_introns.transcripts,
        exons=cat_gene_2_introns.exons, junctions=junctions, tx2junctions=tx2j,
    )


@pytest.fixture
def ld_tiny(cat_with_tiny_intron, order_bam):
    obs = pd.DataFrame({"cluster": ["A", "B"]}, index=CELLS)
    gene_ad = AnnData(X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
                      obs=obs, var=pd.DataFrame(index=["G"]))
    tx_ad = AnnData(X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
                    obs=obs, var=pd.DataFrame({"gene_id": ["G"]}, index=["TX1"]))
    ld = LongData({"gene": gene_ad, "transcript": tx_ad}, catalog=cat_with_tiny_intron)
    ld.obs["raw_barcode"] = RAW_BCS
    ld.add_bam(str(order_bam), sample_name="sample1")
    return ld


class TestTinyCatalogIntron:
    def test_shorter_than_min_intron_size_is_left_out(self, ld_tiny, order_bam):
        df = bam.splicing_order(ld_tiny, min_reads_per_pair=10, min_informative_per_pair=5, write=False)
        introns = set(df.index.get_level_values("intron_i")) | set(df.index.get_level_values("intron_j"))
        assert "chr1:541-542:+" not in introns
        assert len(df) == 1                      # the two real introns, one pair
        assert df["intron_j_order"].iloc[0] == 1  # ranks are over the kept introns

    def test_min_intron_size_one_keeps_it_and_pins_the_asymmetry(self, ld_tiny, order_bam):
        df = bam.splicing_order(ld_tiny, min_reads_per_pair=10, min_informative_per_pair=5,
                                min_intron_size=1, min_spliced_fraction=0.0, write=False)
        tiny = df[df.index.get_level_values("intron_j") == "chr1:541-542:+"]
        assert len(tiny) == 1
        assert tiny["order_asymmetry"].iloc[0] == 1.0   # retained on every molecule
        assert tiny["frac_spliced_j"].iloc[0] == 0.0

    def test_default_spliced_fraction_drops_it_even_at_min_intron_size_one(self, ld_tiny, order_bam):
        df = bam.splicing_order(ld_tiny, min_reads_per_pair=10, min_informative_per_pair=5,
                                min_intron_size=1, write=False)
        introns = set(df.index.get_level_values("intron_i")) | set(df.index.get_level_values("intron_j"))
        assert "chr1:541-542:+" not in introns


# ===========================================================================
# An alternative intron of a minor isoform
# ===========================================================================


@pytest.fixture
def ld_minor_isoform(cat_gene_2_introns, order_bam):
    """Add the exon-2-skipping intron (201..899) of a minor isoform.

    No read in the BAM splices it, so the major form's molecules span it
    unspliced: isoform choice, not an intron the molecules are waiting to
    excise.
    """
    j = cat_gene_2_introns.junctions.copy()
    skip = pd.DataFrame({
        "chrom": ["chr1"], "start": [201], "end": [899], "strand": ["+"],
        "motif": ["GT-AG"], "canonical": [True], "novel": [False],
        "gene_id": ["G"], "gene_ids_all": [["G"]],
        "donor_site": [201], "acceptor_site": [899],
    }, index=pd.Index(["chr1:201-899:+"], name="junction_id"))
    cat = TranscriptCatalog(
        genes=cat_gene_2_introns.genes, transcripts=cat_gene_2_introns.transcripts,
        exons=cat_gene_2_introns.exons, junctions=pd.concat([j, skip]),
        tx2junctions=sp.csr_matrix(np.array([[True, True, False]]), dtype=bool),
    )
    obs = pd.DataFrame({"cluster": ["A", "B"]}, index=CELLS)
    gene_ad = AnnData(X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
                      obs=obs, var=pd.DataFrame(index=["G"]))
    tx_ad = AnnData(X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
                    obs=obs, var=pd.DataFrame({"gene_id": ["G"]}, index=["TX1"]))
    ld = LongData({"gene": gene_ad, "transcript": tx_ad}, catalog=cat)
    ld.obs["raw_barcode"] = RAW_BCS
    ld.add_bam(str(order_bam), sample_name="sample1")
    return ld


class TestMinorIsoformIntron:
    def test_unspliced_alternative_intron_is_left_out_by_default(self, ld_minor_isoform):
        df = bam.splicing_order(ld_minor_isoform, min_reads_per_pair=10, min_informative_per_pair=5, write=False)
        introns = set(df.index.get_level_values("intron_i")) | set(df.index.get_level_values("intron_j"))
        assert "chr1:201-899:+" not in introns
        assert len(df) == 1
        assert df["intron_j_order"].iloc[0] == 1          # ranks are over the kept introns
        assert df["frac_spliced_i"].iloc[0] == pytest.approx(60 / 70)   # (s,s) + (s,r) of 70 spanning
        assert df["frac_spliced_j"].iloc[0] == pytest.approx(35 / 70)   # (s,s) + (r,s)

    def test_overlapping_mutually_exclusive_intron_pairs_are_excluded(self, ld_minor_isoform):
        # Even with min_spliced_fraction=0.0, overlapping mutually exclusive intron pairs
        # (201-499 vs 201-899 and 201-899 vs 601-899) are skipped rather than emitting dead rows.
        df = bam.splicing_order(ld_minor_isoform, min_reads_per_pair=5, min_informative_per_pair=1,
                                min_spliced_fraction=0.0, write=False)
        is_i = df.index.get_level_values("intron_i") == "chr1:201-899:+"
        is_j = df.index.get_level_values("intron_j") == "chr1:201-899:+"
        assert len(df[is_i | is_j]) == 0
        assert len(df) == 1

    def test_minor_isoform_usage_denominator_and_minus_strand_5p_sort(self):
        from sclr.bam.splicing_order import _gene_intron_lists, _pair_rows

        # 1% minor skipping intron (S=10, R=5, alt=950) must NOT leak past min_spliced_fraction=0.5.
        info = {"chrom": "chr1", "strand": "+", "introns_5p_3p": [(201, 499), (201, 899), (601, 899), (1001, 1299)]}
        isets = (
            [{(201, 499), (601, 899), (1001, 1299)}] * 950
            + [{(201, 899), (1001, 1299)}] * 10
            + [set()] * 5
        )
        spans = [(100, 1400)] * len(isets)
        rows = _pair_rows(
            "G", info, isets, spans,
            min_reads_per_pair=5, min_informative_per_pair=1, min_spliced_fraction=0.5, min_anchor=1,
        )
        introns_seen = {r["intron_i"] for r in rows} | {r["intron_j"] for r in rows}
        assert "chr1:201-899:+" not in introns_seen
        assert len(rows) == 3  # (I1,I2), (I1,I3), (I2,I3)

        # 0-bp exon overhang read [200, 499) must NOT count as retaining intron [201, 499].
        info2 = {"chrom": "chr1", "strand": "+", "introns_5p_3p": [(201, 499), (601, 899)]}
        rows_ov = _pair_rows(
            "G", info2, [set()] * 10, [(200, 899)] * 10,
            min_reads_per_pair=1, min_informative_per_pair=1, min_spliced_fraction=0.0, min_anchor=1,
        )
        assert rows_ov == []

        # Minus-strand introns sharing 3'SS (start=201) sort by descending 5'SS (end: 599 before 499).
        cat_minus = type("Cat", (), {
            "junctions": pd.DataFrame({
                "gene_id": ["GM", "GM"],
                "start": [201, 201],
                "end": [499, 599],
            }),
            "genes": pd.DataFrame({"chrom": ["chr1"], "strand": ["-"]}, index=["GM"]),
        })()
        gi = _gene_intron_lists(cat_minus, genes=["GM"], min_intron_size=30)
        assert gi["GM"]["introns_5p_3p"] == [(201, 599), (201, 499)]

    def test_bad_fraction_raises(self, ld_minor_isoform):
        with pytest.raises(ValueError, match="min_spliced_fraction"):
            bam.splicing_order(ld_minor_isoform, min_spliced_fraction=1.5, write=False)


# ===========================================================================
# Reads on the strand opposite to the gene
# ===========================================================================


def _ld_for(cat, bam_path):
    obs = pd.DataFrame({"cluster": ["A", "B"]}, index=CELLS)
    gene_ad = AnnData(X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
                      obs=obs, var=pd.DataFrame(index=["G"]))
    tx_ad = AnnData(X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
                    obs=obs, var=pd.DataFrame({"gene_id": ["G"]}, index=["TX1"]))
    ld = LongData({"gene": gene_ad, "transcript": tx_ad}, catalog=cat)
    ld.obs["raw_barcode"] = RAW_BCS
    ld.add_bam(str(bam_path), sample_name="sample1")
    return ld


@pytest.fixture(scope="module")
def antisense_bam(tmp_path_factory):
    """Write the order BAM plus 60 reverse-mapped reads running through both introns.

    They stand for an antisense gene's exonic reads: on the '+' gene they
    would read as retaining both introns and push intron 1 below the
    default ``min_spliced_fraction``.
    """
    reads = []
    for state, cigar, n in (("ss", "101M299N101M299N101M", 30), ("sr", "101M299N501M", 30),
                            ("rs", "501M299N101M", 5), ("rr", "901M", 5)):
        reads += [{"name": f"{state}_{i}", "ref_start_0based": 99, "cigar": cigar,
                   "cb": RAW_BCS[i % 2], "ub": f"{state}{i:04d}"} for i in range(n)]
    reads += [{"name": f"anti_{i}", "ref_start_0based": 99, "cigar": "901M", "cb": RAW_BCS[i % 2],
               "ub": f"AS{i:04d}", "is_reverse": True} for i in range(60)]
    return write_bam(tmp_path_factory.mktemp("so_anti") / "antisense.bam", reads)


class TestReadStrand:
    def test_antisense_reads_are_left_out(self, cat_gene_2_introns, antisense_bam):
        ld = _ld_for(cat_gene_2_introns, antisense_bam)
        df = bam.splicing_order(ld, min_reads_per_pair=10, min_informative_per_pair=5, write=False)
        row = df.iloc[0]
        assert (row["n_ss"], row["n_sr"], row["n_rs"], row["n_rr"]) == (30, 30, 5, 5)

    def test_strand_none_keeps_them(self, cat_gene_2_introns, antisense_bam):
        # unoriented reads: the antisense reads join, retain intron 2 and
        # intron 1 alike, and intron 1 (60 of 130 molecules spliced) drops
        # below min_spliced_fraction — the pair is gone
        ld = _ld_for(cat_gene_2_introns, antisense_bam)
        df = bam.splicing_order(ld, min_reads_per_pair=10, min_informative_per_pair=5, strand=None, write=False)
        assert len(df) == 0

    def test_bad_strand_raises(self, ld_2cells, order_bam):
        with pytest.raises(ValueError, match="strand="):
            bam.splicing_order(ld_2cells, strand="+")

    def test_payload_records_strand(self, ld_2cells, order_bam):
        bam.splicing_order(ld_2cells, min_reads_per_pair=10, min_informative_per_pair=5)
        assert ld_2cells.uns["splicing_order"]["params"]["strand"] == "forward"


@pytest.fixture(scope="module")
def minus_umi_bam(tmp_path_factory):
    """Write a '-' gene's molecules, each read twice: a short read first in the file, then the full one.

    On '-' the 5' end is on the right, so a molecule's reads share their
    left (3') end and the first one in coordinate order is arbitrary — here
    the short one, which spans only intron 1 (201-499).
    """
    reads = []
    for i in range(20):
        for name, cigar in (("short", "101M299N101M"), ("full", "101M299N101M299N401M")):
            reads.append({"name": f"{name}_{i}", "ref_start_0based": 99, "cigar": cigar, "cb": RAW_BCS[0],
                          "ub": f"M{i:04d}", "is_reverse": True})
    return write_bam(tmp_path_factory.mktemp("so_minus") / "minus_umi.bam", reads)


class TestOneReadPerMolecule:
    def test_the_longest_read_of_a_molecule_enters(self, cat_gene_2_introns, minus_umi_bam):
        cat_gene_2_introns.genes.loc["G", "strand"] = "-"
        ld = _ld_for(cat_gene_2_introns, minus_umi_bam)
        df = bam.splicing_order(ld, min_reads_per_pair=10, min_informative_per_pair=5, write=False)
        # every molecule spans both introns through its full read (s, r on
        # the '-' gene's mRNA order); the short reads would observe nothing
        assert len(df) == 1
        assert df["n_observed"].iloc[0] == 20
