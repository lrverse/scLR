"""Tests for ``sclr.bam.recover_tss_tes_from_bam``.

Build a synthetic indexed BAM where two genes are placed in the
reference with known "tss" / "tes" geometry:

  - ``GENE_PLUS`` on chr1:100..1000 (+ strand)
      transcripts span the gene; reads from cluster A start at ~150,
      cluster B reads start at ~700 → two distinct "tss" peaks.
  - ``GENE_MINUS`` on chr1:1500..2400 (- strand)
      transcripts on the negative strand; reads from cluster A end at
      ~2350 (= 5' end of the - strand transcript), cluster B reads
      end at ~1800 → two distinct "tss" peaks on the - strand.

The strand-handling test specifically checks that the - strand gene's
5' end is the genomic-rightmost position, not the leftmost.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

pytest.importorskip("pysam")

from sclr import LongData, TranscriptCatalog, bam
from sclr.bam.tss_tes import VAR_TSS_COLS
from tests._fixtures.bam import write_bam

REF_NAME = "chr1"
REF_LEN = 3000
CELLS = ["c_0001-1", "c_0002-1", "c_0003-1", "c_0004-1"]
RAW_BCS = ["c_0001", "c_0002", "c_0003", "c_0004"]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cat_2genes():
    genes = pd.DataFrame({
        "chrom":   ["chr1", "chr1"],
        "start":   [100,    1500],
        "end":     [1000,   2400],
        "strand":  ["+",    "-"],
        "biotype": ["pc",   "pc"],
        "name":    ["GENE_PLUS", "GENE_MINUS"],
    }, index=pd.Index(["GENE_PLUS", "GENE_MINUS"], name="gene_id"))
    transcripts = pd.DataFrame({
        "gene_id": ["GENE_PLUS", "GENE_MINUS"],
        "chrom":   ["chr1", "chr1"],
        "start":   [100, 1500],
        "end":     [1000, 2400],
        "strand":  ["+", "-"],
        "length":  [901, 901],
        "biotype": ["pc", "pc"],
        "novel":   [False, False],
    }, index=pd.Index(["TX_PLUS", "TX_MINUS"], name="tx_id"))
    exons = pd.DataFrame([
        {"tx_id": "TX_PLUS",  "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 1000, "strand": "+"},
        {"tx_id": "TX_MINUS", "exon_number": 1, "chrom": "chr1",
         "start": 1500, "end": 2400, "strand": "-"},
    ])
    junctions = pd.DataFrame(
        {
            "chrom": pd.Series([], dtype=str),
            "start": pd.Series([], dtype=int),
            "end":   pd.Series([], dtype=int),
            "strand": pd.Series([], dtype=str),
            "motif": pd.Series([], dtype=str),
            "canonical": pd.Series([], dtype=bool),
            "novel": pd.Series([], dtype=bool),
            "gene_id": pd.Series([], dtype=str),
            "gene_ids_all": pd.Series([], dtype=object),
            "donor_site": pd.Series([], dtype=int),
            "acceptor_site": pd.Series([], dtype=int),
        },
        index=pd.Index([], name="junction_id"),
    )
    return TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons,
        junctions=junctions,
        tx2junctions=sp.csr_matrix((2, 0), dtype=bool),
    )


@pytest.fixture
def ld_4cells(cat_2genes, synthetic_bam):
    obs = pd.DataFrame({"cluster": ["A", "A", "B", "B"]}, index=CELLS)
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((4, 2), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=["GENE_PLUS", "GENE_MINUS"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones((4, 2), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(
            {"gene_id": ["GENE_PLUS", "GENE_MINUS"]},
            index=["TX_PLUS", "TX_MINUS"],
        ),
    )
    ld = LongData(
        {"gene": gene_ad, "transcript": tx_ad}, catalog=cat_2genes,
    )
    ld.obs["raw_barcode"] = RAW_BCS
    ld.add_bam(str(synthetic_bam), sample_name="sample1")
    return ld


@pytest.fixture(scope="module")
def synthetic_bam(tmp_path_factory):
    """20 reads per gene per peak; 2 peaks per gene; ± strand genes."""
    reads = []
    umi_counter = 0
    # GENE_PLUS, + strand: 5' end = read.reference_start + 1
    #   peak1 @ position 150 (reads start at ref0 = 149 → 1-based start 150)
    #   peak2 @ position 700
    # Cluster A uses peak1 heavily; cluster B uses peak2.
    for _cell, cb_raw, peak_pos_for_cell in (
        (CELLS[0], RAW_BCS[0], 150),
        (CELLS[1], RAW_BCS[1], 150),
        (CELLS[2], RAW_BCS[2], 700),
        (CELLS[3], RAW_BCS[3], 700),
    ):
        for i in range(20):
            ref_start = peak_pos_for_cell - 1 + (i % 3 - 1)  # ±1 bp jitter
            cigar = "400M"
            reads.append({
                "name": f"plus_{cb_raw}_{i}",
                "ref_start_0based": ref_start,
                "cigar": cigar, "cb": cb_raw, "ub": f"UMI{umi_counter:06d}",
            })
            umi_counter += 1

    # GENE_MINUS, - strand: 5' end = read.reference_end
    #   For - strand, "5' end" is genomic-rightmost.
    #   peak1 @ position 2350 (read aligns 1950..2349 → reference_end = 2350)
    #   peak2 @ position 1800
    # Cluster A uses peak1 (= position 2350); cluster B uses peak2.
    for _cell, cb_raw, peak_pos_for_cell in (
        (CELLS[0], RAW_BCS[0], 2350),
        (CELLS[1], RAW_BCS[1], 2350),
        (CELLS[2], RAW_BCS[2], 1800),
        (CELLS[3], RAW_BCS[3], 1800),
    ):
        for i in range(20):
            # We want reference_end = peak_pos_for_cell (1-based inclusive).
            # pysam reference_end is 0-based exclusive — equals 1-based incl
            # last, so we set ref_start so that start + len(read) == peak_pos.
            jitter = i % 3 - 1
            cigar = "400M"
            ref_start = peak_pos_for_cell - 400 + jitter
            reads.append({
                "name": f"minus_{cb_raw}_{i}",
                "ref_start_0based": ref_start,
                "cigar": cigar, "cb": cb_raw, "ub": f"UMI{umi_counter:06d}",
                "is_reverse": True,
            })
            umi_counter += 1

    return write_bam(tmp_path_factory.mktemp("tss_tes") / "tss_tes.bam", reads, ref_len=REF_LEN)


# ---------------------------------------------------------------------------
# Recovery contract
# ---------------------------------------------------------------------------


class TestRecovery:
    def test_returns_anndata_and_attaches_mod(self, ld_4cells, synthetic_bam):
        ad = bam.recover_tss_tes_from_bam(
            ld_4cells, end="5p",
            cluster_window=50, min_reads_per_peak=5, min_reads_per_umi=1,
        )
        assert isinstance(ad, AnnData)
        assert "tss" in ld_4cells.mod
        # 2 genes × 2 peaks = 4 sites
        assert ad.n_vars == 4
        assert ad.n_obs == 4

    def test_var_schema_complete(self, ld_4cells, synthetic_bam):
        bam.recover_tss_tes_from_bam(
            ld_4cells, end="5p",
            cluster_window=50, min_reads_per_peak=5,
        )
        for col in VAR_TSS_COLS:
            assert col in ld_4cells.mod["tss"].var.columns, f"missing {col!r}"

    def test_layers_populated(self, ld_4cells, synthetic_bam):
        bam.recover_tss_tes_from_bam(
            ld_4cells, end="5p",
            cluster_window=50, min_reads_per_peak=5,
        )
        assert "counts" in ld_4cells.mod["tss"].layers
        assert "proportion" in ld_4cells.mod["tss"].layers

    def test_peak_centres_match_design(self, ld_4cells, synthetic_bam):
        """De-novo peak calling finds peaks at ~150 / ~700 (+ gene) and ~2350 / ~1800 (- gene)."""
        bam.recover_tss_tes_from_bam(
            ld_4cells, end="5p",
            cluster_window=50, min_reads_per_peak=5,
        )
        var = ld_4cells.mod["tss"].var
        plus_peaks = sorted(
            var.loc[var["gene_id"] == "GENE_PLUS", "tss_position"].astype(int)
        )
        minus_peaks = sorted(
            var.loc[var["gene_id"] == "GENE_MINUS", "tss_position"].astype(int)
        )
        # Allow ±2 bp jitter.
        assert any(abs(p - 150) <= 2 for p in plus_peaks), plus_peaks
        assert any(abs(p - 700) <= 2 for p in plus_peaks), plus_peaks
        assert any(abs(p - 1800) <= 2 for p in minus_peaks), minus_peaks
        assert any(abs(p - 2350) <= 2 for p in minus_peaks), minus_peaks

    def test_strand_handling_minus_gene_5p_is_rightmost(
        self, ld_4cells, synthetic_bam,
    ):
        """On a - strand gene the 5' end is the genomic-rightmost position, not the leftmost.

        Checked by comparing 5p vs 3p recovery on the minus gene.
        """
        bam.recover_tss_tes_from_bam(
            ld_4cells, end="5p",
            cluster_window=50, min_reads_per_peak=5,
        )
        tss_var = ld_4cells.mod["tss"].var
        minus_5p = sorted(
            tss_var.loc[tss_var["gene_id"] == "GENE_MINUS", "tss_position"].astype(int)
        )

        # Re-run for 3p; expect MINUS peaks at the LEFT (ref start side).
        bam.recover_tss_tes_from_bam(
            ld_4cells, end="3p",
            cluster_window=50, min_reads_per_peak=5,
        )
        tes_var = ld_4cells.mod["tes"].var
        minus_3p = sorted(
            tes_var.loc[tes_var["gene_id"] == "GENE_MINUS", "tes_position"].astype(int)
        )

        # 5' peak centres of minus gene are large genomic positions (1800, 2350)
        # 3' peak centres of minus gene are small genomic positions (~1551, ~1401)
        assert min(minus_5p) > 1500
        assert max(minus_3p) < 2000

    def test_proportion_layer_sums_to_one_per_gene_per_cell(
        self, ld_4cells, synthetic_bam,
    ):
        bam.recover_tss_tes_from_bam(
            ld_4cells, end="5p",
            cluster_window=50, min_reads_per_peak=5,
        )
        prop = ld_4cells.mod["tss"].layers["proportion"].toarray()
        gene_ids = ld_4cells.mod["tss"].var["gene_id"].astype(str).to_numpy()
        for g in pd.unique(gene_ids):
            cols = np.where(gene_ids == g)[0]
            per_cell_sum = prop[:, cols].sum(axis=1)
            # Each cell with non-zero counts at this gene → sums to 1.
            mask = per_cell_sum > 0
            np.testing.assert_allclose(
                per_cell_sum[mask], 1.0, atol=1e-5,
            )


# ---------------------------------------------------------------------------
# Annotated mode
# ---------------------------------------------------------------------------


class TestAnnotatedMode:
    def test_assigns_to_provided_sites(self, ld_4cells, synthetic_bam):
        sites = pd.DataFrame({
            "gene_id":  ["GENE_PLUS", "GENE_PLUS",
                         "GENE_MINUS", "GENE_MINUS"],
            "chrom":    ["chr1"] * 4,
            "position": [150, 700, 1800, 2350],
            "strand":   ["+", "+", "-", "-"],
        })
        bam.recover_tss_tes_from_bam(
            ld_4cells, end="5p",
            sites=sites, cluster_window=20, min_reads_per_peak=1,
        )
        assert ld_4cells.mod["tss"].n_vars == 4


# ---------------------------------------------------------------------------
# Validation paths
# ---------------------------------------------------------------------------


class TestEndPosition:
    def test_strand_and_end_pick_the_molecule_end(self):
        from types import SimpleNamespace

        from sclr.bam.tss_tes import _end_position

        read = SimpleNamespace(reference_start=99, reference_end=200)
        assert _end_position(read, strand="+", end="5p") == 100
        assert _end_position(read, strand="-", end="5p") == 200
        assert _end_position(read, strand="+", end="3p") == 200
        assert _end_position(read, strand="-", end="3p") == 100


class TestValidation:
    def test_bad_end_raises(self, ld_4cells, synthetic_bam):
        with pytest.raises(ValueError, match="end="):
            bam.recover_tss_tes_from_bam(
                ld_4cells, end="middle",
            )

    def test_no_catalog_raises(self, ld_4cells, synthetic_bam):
        ld_4cells.catalog = None
        with pytest.raises(ValueError, match="no catalog"):
            bam.recover_tss_tes_from_bam(
                ld_4cells, end="5p",
            )

    def test_zero_cluster_window_raises(self, ld_4cells, synthetic_bam):
        with pytest.raises(ValueError, match="cluster_window"):
            bam.recover_tss_tes_from_bam(
                ld_4cells, end="5p",
                cluster_window=0,
            )

    def test_min_reads_per_peak_floor(self, ld_4cells, synthetic_bam):
        """A min_reads_per_peak above any cluster's support leaves no peaks: an empty AnnData."""
        ad = bam.recover_tss_tes_from_bam(
            ld_4cells, end="5p",
            cluster_window=50, min_reads_per_peak=100,
        )
        assert ad.n_vars == 0


class TestAnnotatedCatalogMode:
    def test_sites_annotated_builds_the_table_from_the_catalog(self, ld_4cells, synthetic_bam):
        bam.recover_tss_tes_from_bam(
            ld_4cells, end="5p", sites="annotated", cluster_window=120, min_reads_per_peak=1,
        )
        ad = ld_4cells.mod["tss"]
        # one annotated start per gene; the de novo peaks at 700 / 1800 are
        # 5' ends that no transcript starts at and are dropped
        assert ad.n_vars == 2
        assert set(ad.var["tss_position"].astype(int)) == {100, 2400}
        assert (ad.var["distance_to_annotated_tss"] == 0).all()
        assert int(ad.X.sum()) == 80
        assert ad.uns["recover_metrics"]["molecule_outside_peaks"] == 80

    def test_table_mode_keeps_only_listed_sites(self, ld_4cells, synthetic_bam):
        sites = pd.DataFrame({"gene_id": ["GENE_PLUS"], "chrom": ["chr1"],
                              "position": [150], "strand": ["+"]})
        bam.recover_tss_tes_from_bam(ld_4cells, end="5p", sites=sites, cluster_window=20,
                                     min_reads_per_peak=1)
        ad = ld_4cells.mod["tss"]
        assert list(ad.var["tss_position"].astype(int)) == [150]
        assert ad.uns["recover_metrics"]["molecule_outside_peaks"] > 0

    def test_unknown_sites_string_raises(self, ld_4cells, synthetic_bam):
        with pytest.raises(ValueError, match="sites="):
            bam.recover_tss_tes_from_bam(ld_4cells, end="5p", sites="catalog")


# ---------------------------------------------------------------------------
# Molecule ends, site windows, peak shape, read strand
# ---------------------------------------------------------------------------


def _mono_catalog(gene_strand, tx_spans, gene_span=(100, 2900)):
    """One gene ``G`` whose transcripts are single exons at ``tx_spans``."""
    names = [f"T{i}" for i in range(len(tx_spans))]
    genes = pd.DataFrame({"chrom": ["chr1"], "start": [gene_span[0]], "end": [gene_span[1]],
                          "strand": [gene_strand], "biotype": ["pc"], "name": ["G"]},
                         index=pd.Index(["G"], name="gene_id"))
    transcripts = pd.DataFrame({
        "gene_id": ["G"] * len(names), "chrom": ["chr1"] * len(names),
        "start": [a for a, _ in tx_spans], "end": [b for _, b in tx_spans], "strand": [gene_strand] * len(names),
        "length": [b - a + 1 for a, b in tx_spans], "biotype": ["pc"] * len(names), "novel": [False] * len(names),
    }, index=pd.Index(names, name="tx_id"))
    exons = pd.DataFrame([{"tx_id": t, "exon_number": 1, "chrom": "chr1", "start": a, "end": b,
                           "strand": gene_strand} for t, (a, b) in zip(names, tx_spans, strict=True)])
    junctions = pd.DataFrame({c: pd.Series([], dtype=d) for c, d in (
        ("chrom", str), ("start", int), ("end", int), ("strand", str), ("motif", str), ("canonical", bool),
        ("novel", bool), ("gene_id", str), ("gene_ids_all", object), ("donor_site", int), ("acceptor_site", int))},
        index=pd.Index([], name="junction_id"))
    return TranscriptCatalog(genes=genes, transcripts=transcripts, exons=exons, junctions=junctions,
                             tx2junctions=sp.csr_matrix((len(names), 0), dtype=bool))


def _ld_one_gene(cat, bam_path):
    obs = pd.DataFrame({"cluster": ["A"] * 4}, index=CELLS)
    gene_ad = AnnData(X=sp.csr_matrix(np.ones((4, 1), dtype=np.float32)), obs=obs, var=pd.DataFrame(index=["G"]))
    tx_ids = list(cat.transcripts.index)
    tx_ad = AnnData(X=sp.csr_matrix(np.ones((4, len(tx_ids)), dtype=np.float32)), obs=obs,
                    var=pd.DataFrame({"gene_id": ["G"] * len(tx_ids)}, index=tx_ids))
    ld = LongData({"gene": gene_ad, "transcript": tx_ad}, catalog=cat)
    ld.obs["raw_barcode"] = RAW_BCS
    ld.add_bam(str(bam_path), sample_name="sample1")
    return ld


def _reads(specs):
    """``(name, start_0based, cigar, umi[, is_reverse])`` -> make_read kwargs on cell c_0001."""
    out = []
    for spec in specs:
        name, start, cigar, umi = spec[:4]
        out.append({"name": name, "ref_start_0based": start, "cigar": cigar, "cb": RAW_BCS[0], "ub": umi,
                    "is_reverse": spec[4] if len(spec) > 4 else False})
    return out


class TestMoleculeEnd:
    def test_furthest_read_toward_the_end_is_the_molecule_end(self, tmp_path):
        # one molecule, two reads: 5' ends at 1000 and 2100 on a '+' gene; a
        # median would report 1550, where neither read starts
        bam_path = write_bam(tmp_path / "e1.bam", _reads([("long", 999, "1201M", "U1"), ("short", 2099, "401M", "U1")]),
                             ref_len=REF_LEN)
        ld = _ld_one_gene(_mono_catalog("+", [(1000, 2600)]), bam_path)
        ad = bam.recover_tss_tes_from_bam(ld, end="5p", min_reads_per_peak=1, write=False)
        assert ad.var["tss_position"].tolist() == [1000]

    def test_minus_gene_5p_end_is_the_rightmost_read_end(self, tmp_path):
        bam_path = write_bam(tmp_path / "e1m.bam", _reads([("long", 999, "1201M", "U1", True),
                                                           ("short", 999, "401M", "U1", True)]), ref_len=REF_LEN)
        ld = _ld_one_gene(_mono_catalog("-", [(1000, 2600)]), bam_path)
        ad = bam.recover_tss_tes_from_bam(ld, end="5p", min_reads_per_peak=1, write=False)
        assert ad.var["tss_position"].tolist() == [2200]

    def test_gene_without_strand_raises(self, tmp_path):
        bam_path = write_bam(tmp_path / "dot.bam", _reads([("r", 999, "401M", "U1")]), ref_len=REF_LEN)
        ld = _ld_one_gene(_mono_catalog(".", [(1000, 2600)]), bam_path)
        with pytest.raises(ValueError, match="no 5' or 3' end"):
            bam.recover_tss_tes_from_bam(ld, end="5p", strand=None, write=False)


class TestAnnotatedSiteWindow:
    def test_a_cluster_wider_than_the_window_captures_all_its_starts(self, tmp_path):
        # annotated starts 100, 140, 180: one cluster (gaps of 40 <= 50), site
        # at its median 140; molecules starting at each annotated start all
        # belong to it (the window runs from 75 to 205)
        reads = [(f"r{p}_{i}", p - 1, "300M", f"U{p}{i}") for p in (100, 140, 180) for i in range(3)]
        bam_path = write_bam(tmp_path / "tt2.bam", _reads(reads), ref_len=REF_LEN)
        ld = _ld_one_gene(_mono_catalog("+", [(100, 900), (140, 900), (180, 900)]), bam_path)
        ad = bam.recover_tss_tes_from_bam(ld, end="5p", sites="annotated", cluster_window=50, write=False)
        assert ad.var["tss_position"].tolist() == [140]
        assert (ad.var["peak_start"].iloc[0], ad.var["peak_end"].iloc[0]) == (75, 205)
        assert int(ad.X.sum()) == 9
        assert ad.uns["recover_metrics"].get("molecule_outside_peaks", 0) == 0

    def test_listed_sites_capture_the_nearest(self, tmp_path):
        # sites 150 and 170, radius 20: a molecule at 165 is in both windows
        # and goes to the nearer site
        bam_path = write_bam(tmp_path / "near.bam", _reads([("r", 164, "300M", "U1")]), ref_len=REF_LEN)
        ld = _ld_one_gene(_mono_catalog("+", [(100, 900)]), bam_path)
        sites = pd.DataFrame({"gene_id": ["G", "G"], "chrom": ["chr1", "chr1"], "position": [150, 170]})
        ad = bam.recover_tss_tes_from_bam(ld, end="5p", sites=sites, cluster_window=40, write=False)
        assert ad.var["tss_position"].tolist() == [170]


class TestDeNovoPeaks:
    def test_peaks_stay_within_the_window_at_any_depth(self, tmp_path):
        # 200 molecule 3' ends spread evenly over 400 bp plus two spikes of
        # 50: chained clustering would merge them into one 400-bp peak
        ends = [1200 + 2 * i for i in range(200)] + [1300] * 50 + [1500] * 50
        reads = [(f"r{i}", e - 300, "300M", f"U{i:05d}") for i, e in enumerate(ends)]
        bam_path = write_bam(tmp_path / "tt3.bam", _reads(reads), ref_len=REF_LEN)
        ld = _ld_one_gene(_mono_catalog("+", [(100, 1700)]), bam_path)
        ad = bam.recover_tss_tes_from_bam(ld, end="3p", cluster_window=50, min_reads_per_peak=5, write=False)
        var = ad.var
        assert ((var["peak_end"] - var["peak_start"]) <= 50).all()
        assert {1300, 1500} <= set(var["tes_position"].astype(int))
        spikes = var[var["tes_position"].isin([1300, 1500])]
        assert (spikes["n_supporting_reads"] >= 50).all()


class TestReadStrand:
    def test_antisense_reads_call_no_peaks(self, tmp_path):
        # reverse-mapped reads ending inside a '+' gene's body: their right
        # end is not this gene's 3' end
        reads = [(f"as{i}", 1499, "301M", f"A{i}", True) for i in range(6)]
        bam_path = write_bam(tmp_path / "e2.bam", _reads(reads), ref_len=REF_LEN)
        ld = _ld_one_gene(_mono_catalog("+", [(1000, 2600)]), bam_path)
        ad = bam.recover_tss_tes_from_bam(ld, end="3p", write=False)
        assert ad.n_vars == 0
        assert ad.uns["recover_metrics"]["reads_wrong_strand"] == 6
        ad = bam.recover_tss_tes_from_bam(ld, end="3p", strand=None, write=False)
        assert ad.var["tes_position"].tolist() == [1800]
