"""Tests for ``sclr.bam.assign_reads_to_transcripts``.

Design
------
One gene with **two annotated transcripts** sharing the first and
last exons but differing in the middle:

  Gene G (chr1, +)
    TX_short  uses exons E1 + E2_short + E4   → introns {(201-499), (601-899)}
    TX_long   uses exons E1 + E2_long  + E4   → introns {(201-399), (701-899)}

Synthesise reads:
  - 20 with TX_short's CIGAR  → assigned to TX_short
  - 20 with TX_long's  CIGAR  → assigned to TX_long
  - 10 with a novel intron set (single intron 201-400 not in either)
    → status novel_junction
  - 5 with an annotated intron plus novel ones → status novel_junction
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


@pytest.fixture(scope="module")
def cat_two_tx():
    """2 transcripts sharing E1+E4 but differing in middle exons.

    TX_short:  E1(100-200) + E2s(500-600) + E4(900-1000)
               → introns {(201-499), (601-899)}
    TX_long:   E1(100-200) + E2l(400-700) + E4(900-1000)
               → introns {(201-399), (701-899)}
    """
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
    # 4 distinct catalog junctions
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
    # tx2junctions: row = tx, col = junction (in junctions.index order)
    # TX_short uses (201-499) + (601-899)  → cols 0, 1
    # TX_long  uses (201-399) + (701-899)  → cols 2, 3
    tx2j = sp.csr_matrix(np.array([
        [True,  True,  False, False],
        [False, False, True,  True],
    ]), dtype=bool)
    return TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons,
        junctions=juncs, tx2junctions=tx2j,
    )


@pytest.fixture
def ld_2cells(cat_two_tx, assignment_bam):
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
    ld.add_bam(str(assignment_bam), sample_name="sample1")
    return ld


@pytest.fixture(scope="module")
def assignment_bam(tmp_path_factory):
    """Synthetic BAM with reads in 4 categories."""
    # CIGAR for each category:
    #   TX_short — 101M 299N 101M 299N 101M  (introns 201-499 & 601-899)
    #   TX_long  — 101M 199N 301M 199N 101M  (introns 201-399 & 701-899)
    #   novel    — 101M 200N 600M            (single intron 251-450 ≈ 251-450)
    #     Actually: ref_start=99, 101M -> covers 100-200, then 200N covers
    #     201-400, then 600M covers 401-1000. So intron is 201-400 → not
    #     in catalog (catalog has 201-399 and 201-499). The intron 201-400
    #     is NOT in either tx.
    #   novel+TX_short_pattern — 101M 299N 50M 50N 50M 199N 101M  (extra spurious N)
    reads = []
    umi = 0

    def add(state, cigar, n):
        nonlocal umi
        for i in range(n):
            cb_raw = RAW_BCS[i % 2]
            reads.append({
                "name": f"{state}_{i}", "ref_start_0based": 99,
                "cigar": cigar, "cb": cb_raw, "ub": f"UMI{umi:06d}",
            })
            umi += 1

    add("TX_short",   "101M299N101M299N101M", 20)
    add("TX_long",    "101M199N301M199N101M", 20)
    add("novel_only", "101M200N600M",         10)
    # ↑ creates an intron at 201..400 (1-based incl) — not in catalog.
    #   Pure novel: r_set = {(201, 400)}; gene_pool = {(201,499), (601,899),
    #   (201,399), (701,899)} → novel_introns = {(201,400)} → is_novel=True.
    add("TX_short_plus_novel",
        "101M199N50M250N50M199N101M", 5)
    # ↑ introns at 201..399 (matches catalog!), 450..699 (NOVEL), and
    #   750..899 (NOT in catalog either). So r_set has 1 catalog intron and
    #   2 novel introns. Best match would be TX_long (201-399 in common =
    #   Jaccard 1/4), but the novel introns trigger is_novel.

    return write_bam(tmp_path_factory.mktemp("bam_assign") / "assign.bam", reads)


# ===========================================================================
# Assignment contract
# ===========================================================================


class TestAssign:
    def test_tx_short_correctly_assigned(self, ld_2cells, assignment_bam):
        df = bam.assign_reads_to_transcripts(ld_2cells)
        short = df[df["read_id"].str.match(r"^TX_short_\d+$")]
        assert len(short) == 20
        assert (short["status"] == "assigned").all()
        assert (short["tx_id"] == "TX_short").all()
        assert (short["n_compatible"] == 1).all()
        assert (short["n_spanned_introns"] == short["n_catalog_introns"]).all()

    def test_tx_long_correctly_assigned(self, ld_2cells, assignment_bam):
        df = bam.assign_reads_to_transcripts(ld_2cells)
        lon = df[df["read_id"].str.match(r"^TX_long_\d+$")]
        assert len(lon) == 20
        assert (lon["status"] == "assigned").all()
        assert (lon["tx_id"] == "TX_long").all()

    def test_novel_junction(self, ld_2cells, assignment_bam):
        df = bam.assign_reads_to_transcripts(ld_2cells)
        novel = df[df["read_id"].str.startswith("novel_only_")]
        assert len(novel) == 10
        assert (novel["status"] == "novel_junction").all()
        assert (novel["tx_id"] == "").all()
        assert (novel["n_compatible"] == 0).all()

    def test_annotated_plus_novel_junction(self, ld_2cells, assignment_bam):
        df = bam.assign_reads_to_transcripts(ld_2cells)
        mixed = df[df["read_id"].str.startswith("TX_short_plus_novel_")]
        assert len(mixed) == 5
        assert (mixed["status"] == "novel_junction").all()

    def test_write_to_uns(self, ld_2cells, assignment_bam):
        bam.assign_reads_to_transcripts(ld_2cells, write=True)
        payload = ld_2cells.uns["read_tx_assignment"]
        assert payload["summary"]["n_reads"] == 55
        assert payload["summary"]["n_assigned"] == 40
        assert payload["summary"]["n_novel_junction"] == 15
        assert payload["params"]["strand"] == "forward"

    def test_bad_min_intron_entry_raises(self, ld_2cells, assignment_bam):
        with pytest.raises(ValueError, match="min_intron_entry"):
            bam.assign_reads_to_transcripts(ld_2cells, min_intron_entry=0)

    def test_no_catalog_raises(self, ld_2cells, assignment_bam):
        ld_2cells.catalog = None
        with pytest.raises(ValueError, match="no catalog"):
            bam.assign_reads_to_transcripts(ld_2cells)

    def test_unknown_gene_raises(self, ld_2cells, assignment_bam):
        with pytest.raises(ValueError, match="unknown gene_id"):
            bam.assign_reads_to_transcripts(ld_2cells, genes=["BOGUS"])

    def test_dedupe_umi_false_keeps_duplicates(self, tmp_path):
        # 3 PCR duplicates sharing (CB, U_DUP) + 1 distinct molecule (CB, U_UNIQ)
        txs = {"G.T1": [(100, 200), (500, 600), (900, 1000)]}
        reads = [
            ("dup_0", 100, "101M299N101M299N101M", "U_DUP"),
            ("dup_1", 100, "101M299N101M299N101M", "U_DUP"),
            ("dup_2", 100, "101M299N101M299N101M", "U_DUP"),
            ("uniq",  100, "101M299N101M299N101M", "U_UNIQ"),
        ]
        ld = _gtf_ld(tmp_path, [("G", "+", txs)], reads)
        df_dedup = bam.assign_reads_to_transcripts(ld, dedupe_umi=True)
        df_nodedup = bam.assign_reads_to_transcripts(ld, dedupe_umi=False)
        assert len(df_dedup) == 2
        assert len(df_nodedup) == 4


# ===========================================================================
# Truncated reads, junction-free reads, retention, strand
# ===========================================================================

T5 = [(1000, 1200), (2000, 2200), (3000, 3200), (4000, 4200), (5000, 5500)]


def _gtf_ld(tmp_path, genes, reads):
    """LongData over a GTF-built catalog and a BAM of ``(name, start_1based, cigar, umi[, is_reverse])`` reads."""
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
    bam_path = write_bam(tmp_path / "a.bam", [
        {"name": r[0], "ref_start_0based": r[1] - 1, "cigar": r[2], "cb": RAW_BCS[0], "ub": r[3],
         "is_reverse": r[4] if len(r) > 4 else False} for r in reads], ref_len=10_000)
    obs = pd.DataFrame({"cluster": ["A", "B"]}, index=CELLS)
    gids = [g for g, _, _ in genes]
    gene_ad = AnnData(X=sp.csr_matrix((2, len(gids)), dtype=np.float32), obs=obs, var=pd.DataFrame(index=gids))
    ld = LongData({"gene": gene_ad}, catalog=cat)
    ld.obs["raw_barcode"] = RAW_BCS
    ld.add_bam(str(bam_path), sample_name="sample1")
    return ld


def _by_read(df):
    return df.set_index("read_id")


class TestCompatibility:
    def test_truncated_read_is_assigned_not_novel(self, tmp_path):
        # splices only the last of T1's four introns: a 5'-truncated T1 read
        ld = _gtf_ld(tmp_path, [("G", "+", {"G.T1": T5, "G.Tmono": [(1000, 1100)]})],
                     [("trunc", 4100, "101M799N301M", "U1")])
        row = _by_read(bam.assign_reads_to_transcripts(ld)).loc["trunc"]
        assert (row["status"], row["tx_id"]) == ("assigned", "G.T1")
        assert (row["n_spanned_introns"], row["n_catalog_introns"]) == (1, 4)

    def test_junction_free_read_goes_to_the_transcript_it_lies_on(self, tmp_path):
        # inside T1's last exon, 4 kb from the mono-exonic transcript
        ld = _gtf_ld(tmp_path, [("G", "+", {"G.T1": T5, "G.Tmono": [(1000, 1100)]})],
                     [("exonic", 5100, "300M", "U1"), ("anti", 5100, "300M", "U2", True)])
        df = _by_read(bam.assign_reads_to_transcripts(ld))
        assert (df.loc["exonic", "status"], df.loc["exonic", "tx_id"]) == ("assigned", "G.T1")
        assert "anti" not in df.index                       # the antisense read is left out
        df = _by_read(bam.assign_reads_to_transcripts(ld, strand=None))
        assert df.loc["anti", "tx_id"] == "G.T1"

    def test_shared_exon_read_is_ambiguous(self, tmp_path):
        txs = {"G.a": T5, "G.b": [(1000, 1200), (3000, 3200), (4000, 4200), (5000, 5500)]}
        ld = _gtf_ld(tmp_path, [("G", "+", txs)], [("shared", 4100, "101M799N301M", "U1")])
        row = _by_read(bam.assign_reads_to_transcripts(ld)).loc["shared"]
        assert (row["status"], row["tx_id"], row["n_compatible"]) == ("ambiguous", "", 2)

    def test_retained_intron_intronic_and_novel_combination(self, tmp_path):
        txs = {"G.s": [(100, 200), (500, 600), (900, 1000)], "G.l": [(100, 200), (400, 700), (900, 1000)]}
        reads = [("retains", 100, "101M299N401M", "U1"),            # splices 201-499, runs through 601-899
                 ("intronic", 250, "120M", "U2"),                    # inside 201-399 and 201-499
                 ("combo", 100, "101M299N201M199N101M", "U3")]       # 201-499 with 701-899
        ld = _gtf_ld(tmp_path, [("G", "+", txs)], reads)
        df = _by_read(bam.assign_reads_to_transcripts(ld))
        assert (df.loc["retains", "status"], df.loc["retains", "tx_id"]) == ("retained_intron", "G.s")
        assert df.loc["retains", "n_retained_introns"] == 1
        assert df.loc["intronic", "status"] == "intronic"
        assert df.loc["combo", "status"] == "novel_combination"


class TestOverlappingGenes:
    def test_a_read_is_assigned_in_the_gene_that_explains_it(self, tmp_path):
        # a gene nested in the host's intron; the host pre-mRNA read retains one
        # host intron, but the nested gene's intron and reaches past its ends
        genes = [("Host", "+", {"Host.T1": [(1000, 1200), (5000, 5200)]}),
                 ("Nest", "+", {"Nest.T1": [(2000, 2200), (3000, 3200)]})]
        df = bam.assign_reads_to_transcripts(_gtf_ld(tmp_path, genes, [("host_pre", 1100, "4001M", "U1")]))
        rows = df.set_index("gene_id")
        assert (rows.loc["Host", "status"], rows.loc["Host", "tx_id"]) == ("retained_intron", "Host.T1")
        assert (rows.loc["Nest", "status"], rows.loc["Nest", "tx_id"]) == ("other_gene", "")

    def test_a_read_two_genes_explain_equally_is_assigned_in_neither(self, tmp_path):
        genes = [("Ga", "+", {"Ga.T1": [(1000, 1200), (2000, 2200)]}),
                 ("Grt", "+", {"Grt.T1": [(1000, 1200), (2000, 2200), (5000, 5200)]})]
        df = bam.assign_reads_to_transcripts(_gtf_ld(tmp_path, genes, [("shared", 1100, "101M799N101M", "U1")]))
        assert (df["status"] == "multi_gene").all()
        assert len(df) == 2

    def test_a_small_gene_under_the_read_end_does_not_tie_with_its_gene(self, tmp_path):
        # a read runs 100 bases past its gene's end into a 71-base gene (a
        # tRNA after a mitochondrial mRNA, say): the small gene lies under 91
        # of its 1,501 bases and is no explanation
        genes = [("Big", "+", {"Big.T1": [(1000, 2500)]}), ("Tiny", "+", {"Tiny.T1": [(2560, 2630)]})]
        df = bam.assign_reads_to_transcripts(_gtf_ld(tmp_path, genes, [("long", 1100, "1501M", "U1")])).set_index("gene_id")
        assert (df.loc["Big", "status"], df.loc["Big", "tx_id"]) == ("assigned", "Big.T1")
        assert df.loc["Tiny", "status"] == "other_gene"

    def test_outside_every_transcript(self, tmp_path):
        txs = {"G.a": [(1000, 1200), (2000, 2200)], "G.b": [(5000, 5200), (6000, 6200)]}
        df = bam.assign_reads_to_transcripts(_gtf_ld(tmp_path, [("G", "+", txs)], [("between", 3000, "500M", "U1")]))
        assert df["status"].tolist() == ["outside"]

