"""Tests for ``sclr.core.junction_motif.score_motifs`` + ``catalog.score_motifs``.

Verifies:

- **+ and - strand sequence extraction** lands the canonical 9-nt /
  23-nt windows on the right genomic positions and applies the
  reverse-complement to the - strand correctly.
- **Catalog write-back** populates ``maxent_5p`` / ``maxent_3p`` columns.
- **NaN handling** for chrom-naming mismatches and chromosome-edge
  windows, with matching UserWarnings.
- **SpliceAI path** smoke-test gated by ``pytest.importorskip("spliceai")``
  + ``importorskip("tensorflow")``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

pysam = pytest.importorskip("pysam")

from sclr import TranscriptCatalog
import sclr


# ---------------------------------------------------------------------------
# Synthetic catalog + FASTA fixtures
# ---------------------------------------------------------------------------


def _build_catalog():
    """2 genes, one each strand. Each has a single intron / junction."""
    genes = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "start": [100, 5000],
            "end": [2100, 7100],
            "strand": ["+", "-"],
            "biotype": ["pc", "pc"],
            "name": ["G_plus", "G_minus"],
        },
        index=pd.Index(["G_plus", "G_minus"], name="gene_id"),
    )
    txs = pd.DataFrame(
        {
            "gene_id": ["G_plus", "G_minus"],
            "chrom": ["chr1", "chr1"],
            "start": [100, 5000],
            "end": [2100, 7100],
            "strand": ["+", "-"],
            "length": [100, 100],
            "biotype": ["pc", "pc"],
            "novel": [False, False],
        },
        index=pd.Index(["TX_p", "TX_m"], name="tx_id"),
    )
    exons = pd.DataFrame(
        [
            {"tx_id": "TX_p", "exon_number": 1, "chrom": "chr1",
             "start": 100, "end": 200, "strand": "+"},
            {"tx_id": "TX_p", "exon_number": 2, "chrom": "chr1",
             "start": 2000, "end": 2100, "strand": "+"},
            {"tx_id": "TX_m", "exon_number": 1, "chrom": "chr1",
             "start": 5000, "end": 5100, "strand": "-"},
            {"tx_id": "TX_m", "exon_number": 2, "chrom": "chr1",
             "start": 7000, "end": 7100, "strand": "-"},
        ]
    )
    juncs = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "start": [201, 5101],
            "end": [1999, 6999],
            "strand": ["+", "-"],
            "motif": ["GT-AG"] * 2,
            "canonical": [True] * 2,
            "novel": [False] * 2,
            "gene_id": ["G_plus", "G_minus"],
            "gene_ids_all": [["G_plus"], ["G_minus"]],
            "donor_site": [201, 6999],
            "acceptor_site": [1999, 5101],
        },
        index=pd.Index(
            ["chr1:201-1999:+", "chr1:5101-6999:-"], name="junction_id",
        ),
    )
    tx2j = sp.csr_matrix(
        np.array([[True, False], [False, True]]), dtype=bool,
    )
    return TranscriptCatalog(
        genes=genes, transcripts=txs, exons=exons,
        junctions=juncs, tx2junctions=tx2j,
    )


def _write_fasta(tmp_path, chrom_seq, name="chr1"):
    """Write a single-record FASTA + index, return its path."""
    path = tmp_path / f"{name}.fa"
    with path.open("w") as f:
        f.write(f">{name}\n")
        f.write(chrom_seq + "\n")
    pysam.faidx(str(path))
    return path


# Canonical sequence pieces from the MaxEntScan doctests.
_DONOR_5P_CAN = "cagGTAAGT"           # → score5 = 10.86
_ACCEPTOR_3P_CAN = "ttccaaacgaacttttgtAGgga"   # → score3 = 2.89

# Reverse-complement to plant on the - strand so the mRNA-orientation
# reads also produce the canonical scores.
_TRANS = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")
_DONOR_5P_CAN_RC = _DONOR_5P_CAN.translate(_TRANS)[::-1]
_ACCEPTOR_3P_CAN_RC = _ACCEPTOR_3P_CAN.translate(_TRANS)[::-1]


@pytest.fixture
def cat_two_strand():
    return _build_catalog()


@pytest.fixture
def fasta_canonical(tmp_path, cat_two_strand):
    """Plant canonical donor/acceptor windows at exactly the positions
    the catalog points at, so MaxEntScan should return 10.86 / 2.89
    for both junctions.
    """
    chrom = ["N"] * 8000

    # Junction 1: + strand, intron [201, 1999]
    # 5'ss window: genomic [198, 206] inclusive = 9 nt
    for i, b in enumerate(_DONOR_5P_CAN):
        chrom[197 + i] = b
    # 3'ss window: genomic [1980, 2002] inclusive = 23 nt
    for i, b in enumerate(_ACCEPTOR_3P_CAN):
        chrom[1979 + i] = b

    # Junction 2: - strand, intron [5101, 6999]
    # 5'ss window (mRNA) = RC of genomic [6994, 7002] = 9 nt
    for i, b in enumerate(_DONOR_5P_CAN_RC):
        chrom[6993 + i] = b
    # 3'ss window (mRNA) = RC of genomic [5098, 5120] = 23 nt
    for i, b in enumerate(_ACCEPTOR_3P_CAN_RC):
        chrom[5097 + i] = b

    return _write_fasta(tmp_path, "".join(chrom))


# ---------------------------------------------------------------------------
# MaxEntScan branch — correctness on +/- strand
# ---------------------------------------------------------------------------


class TestMaxEntCorrectness:
    def test_plus_strand_canonical_scores(self, cat_two_strand, fasta_canonical):
        df = sclr.tl.score_motifs(cat_two_strand, str(fasta_canonical), method="maxent")
        row = df.loc["chr1:201-1999:+"]
        assert round(row["maxent_5p"], 2) == 10.86
        assert round(row["maxent_3p"], 2) == 2.89

    def test_minus_strand_canonical_scores(self, cat_two_strand, fasta_canonical):
        df = sclr.tl.score_motifs(cat_two_strand, str(fasta_canonical), method="maxent")
        row = df.loc["chr1:5101-6999:-"]
        # Same canonical sequences planted in mRNA orientation → same scores
        assert round(row["maxent_5p"], 2) == 10.86
        assert round(row["maxent_3p"], 2) == 2.89

    def test_writes_columns_to_catalog(self, cat_two_strand, fasta_canonical):
        sclr.tl.score_motifs(cat_two_strand, str(fasta_canonical), method="maxent")
        assert "maxent_5p" in cat_two_strand.junctions.columns
        assert "maxent_3p" in cat_two_strand.junctions.columns
        # Score columns should be float dtype, no NaN here
        assert cat_two_strand.junctions["maxent_5p"].notna().all()
        assert cat_two_strand.junctions["maxent_3p"].notna().all()

    def test_write_false_does_not_mutate(self, cat_two_strand, fasta_canonical):
        df = sclr.tl.score_motifs(cat_two_strand, 
            str(fasta_canonical), method="maxent", write=False,
        )
        assert "maxent_5p" not in cat_two_strand.junctions.columns
        # But the returned DataFrame is populated
        assert df["maxent_5p"].notna().all()


# ---------------------------------------------------------------------------
# Chrom-naming mismatch + edge windows
# ---------------------------------------------------------------------------


class TestEdgeAndMismatch:
    def test_chrom_naming_mismatch_warns_and_nans(self, cat_two_strand, tmp_path):
        # Catalog uses 'chr1' but FASTA uses '1' → no junction matches.
        fasta = _write_fasta(tmp_path, "N" * 8000, name="1")
        with pytest.warns(UserWarning, match="chrom-naming mismatch"):
            df = sclr.tl.score_motifs(cat_two_strand, str(fasta), method="maxent")
        assert df["maxent_5p"].isna().all()
        assert df["maxent_3p"].isna().all()

    def test_chromosome_edge_truncation_warns(self, cat_two_strand, tmp_path):
        # FASTA too short — the second junction's window (~7000) falls off.
        # First junction (~1999) should still score.
        fasta = _write_fasta(tmp_path, "A" * 3000)
        with pytest.warns(UserWarning, match="truncated"):
            df = sclr.tl.score_motifs(cat_two_strand, str(fasta), method="maxent")
        # The - strand junction is off-chrom → NaN
        assert np.isnan(df.loc["chr1:5101-6999:-", "maxent_5p"])
        # The + strand junction has flanks inside [0, 3000) so it scores
        # (just a poor score because we filled with 'A')
        assert not np.isnan(df.loc["chr1:201-1999:+", "maxent_5p"])


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_unknown_method_raises(self, cat_two_strand, fasta_canonical):
        with pytest.raises(ValueError, match="method"):
            sclr.tl.score_motifs(cat_two_strand, str(fasta_canonical), method="bogus")

    def test_missing_fasta_raises(self, cat_two_strand, tmp_path):
        bad = tmp_path / "does_not_exist.fa"
        with pytest.raises(FileNotFoundError):
            sclr.tl.score_motifs(cat_two_strand, str(bad), method="maxent")

    def test_empty_junctions_raises(self, cat_two_strand, fasta_canonical):
        cat_two_strand.junctions = cat_two_strand.junctions.iloc[0:0]
        with pytest.raises(ValueError, match="empty"):
            sclr.tl.score_motifs(cat_two_strand, str(fasta_canonical), method="maxent")


# ---------------------------------------------------------------------------
# SpliceAI branch — smoke + license warning
# ---------------------------------------------------------------------------
#
# The optional spliceai / tensorflow / keras stack is gated *per fixture* so
# the MaxEnt tests above always run regardless of whether the optional
# stack is installed. (A module-top ``pytest.importorskip("spliceai")``
# would skip the whole file, which is wrong — only the SpliceAI tests
# should depend on the optional install.)


@pytest.fixture(scope="module")
def fasta_random_long(tmp_path_factory):
    """A long enough random-ish chromosome so SpliceAI's 10kb window fits."""
    pytest.importorskip("spliceai")
    pytest.importorskip("tensorflow")
    rng = np.random.default_rng(0)
    n = 30_000
    bases = ("A", "C", "G", "T")
    chrom = "".join(bases[i] for i in rng.integers(0, 4, size=n))
    tmp_path = tmp_path_factory.mktemp("fa_long")
    return _write_fasta(tmp_path, chrom)


@pytest.fixture
def cat_central_junction():
    """One + strand junction at coordinates with enough margin
    (~15 kb from chromosome edges)."""
    genes = pd.DataFrame(
        {"chrom": ["chr1"], "start": [12000], "end": [18000],
         "strand": ["+"], "biotype": ["pc"], "name": ["G"]},
        index=pd.Index(["G"], name="gene_id"),
    )
    txs = pd.DataFrame(
        {"gene_id": ["G"], "chrom": ["chr1"], "start": [12000], "end": [18000],
         "strand": ["+"], "length": [100], "biotype": ["pc"], "novel": [False]},
        index=pd.Index(["TX"], name="tx_id"),
    )
    exons = pd.DataFrame([
        {"tx_id": "TX", "exon_number": 1, "chrom": "chr1",
         "start": 12000, "end": 12100, "strand": "+"},
        {"tx_id": "TX", "exon_number": 2, "chrom": "chr1",
         "start": 17900, "end": 18000, "strand": "+"},
    ])
    juncs = pd.DataFrame({
        "chrom": ["chr1"], "start": [12101], "end": [17899],
        "strand": ["+"], "motif": ["GT-AG"], "canonical": [True], "novel": [False],
        "gene_id": ["G"], "gene_ids_all": [["G"]],
        "donor_site": [12101], "acceptor_site": [17899],
    }, index=pd.Index(["chr1:12101-17899:+"], name="junction_id"))
    tx2j = sp.csr_matrix(np.array([[True]]), dtype=bool)
    return TranscriptCatalog(
        genes=genes, transcripts=txs, exons=exons,
        junctions=juncs, tx2junctions=tx2j,
    )


class TestSpliceAI:
    def test_smoke_runs_and_writes_columns(
        self, cat_central_junction, fasta_random_long,
    ):
        with pytest.warns(UserWarning, match="CC BY-NC"):
            df = sclr.tl.score_motifs(cat_central_junction, 
                str(fasta_random_long), method="spliceai",
                spliceai_n_jobs_models=1,   # 1-model ensemble keeps the test fast
                spliceai_batch_size=2,
            )
        assert "spliceai_donor" in df.columns
        assert "spliceai_acceptor" in df.columns
        # Scores are probabilities in [0, 1] (or NaN if window failed)
        for col in ("spliceai_donor", "spliceai_acceptor"):
            v = df[col].dropna()
            assert ((v >= 0) & (v <= 1)).all()
        # Catalog write-back happened
        assert "spliceai_donor" in cat_central_junction.junctions.columns

    def test_invalid_n_models_raises(self, cat_central_junction, fasta_random_long):
        with pytest.raises(ValueError, match="n_jobs_models"):
            sclr.tl.score_motifs(cat_central_junction, 
                str(fasta_random_long), method="spliceai",
                spliceai_n_jobs_models=99,
            )

    def test_invalid_batch_size_raises(self, cat_central_junction, fasta_random_long):
        with pytest.raises(ValueError, match="batch_size"):
            sclr.tl.score_motifs(cat_central_junction, 
                str(fasta_random_long), method="spliceai",
                spliceai_batch_size=0,
            )
