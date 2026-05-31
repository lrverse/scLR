"""Tests for catalog enrichment helpers (T1.1, T1.2, T1.3).

  - ``predict_productivity``: PRO / PTC / NGO classification on both
    strands; NMD 55-nt rule; single-exon → PRO; NGO when no CDS.
  - ``classify_sqanti``: FSM / ISM / NIC / NNC / Antisense / Intergenic.
  - ``coords.GenomicMapper``: piecewise linear; round-trip;
    ``from_intervals`` and ``from_gene``; intron compression math.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sclr import TranscriptCatalog
import sclr
from lrdata._core.coords import GenomicMapper


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_cat(
    *,
    transcripts: list[dict],
    exons: list[dict],
    cds: list[dict] | None = None,
    utr: list[dict] | None = None,
):
    tx_df = pd.DataFrame(transcripts).set_index("tx_id")
    ex_df = pd.DataFrame(exons)
    gene_rows = []
    for gid, grp in tx_df.groupby("gene_id"):
        gene_rows.append({
            "gene_id": gid,
            "chrom": grp["chrom"].iloc[0],
            "start": int(grp["start"].min()),
            "end": int(grp["end"].max()),
            "strand": grp["strand"].iloc[0],
            "biotype": "",
            "name": gid,
        })
    genes_df = pd.DataFrame(gene_rows).set_index("gene_id")
    juncs = []
    for tx_id, sub in ex_df.groupby("tx_id"):
        sub = sub.sort_values("start")
        s = sub["start"].astype(int).tolist()
        e = sub["end"].astype(int).tolist()
        ch = sub["chrom"].iloc[0]
        st = sub["strand"].iloc[0]
        for i in range(len(s) - 1):
            d, a = e[i] + 1, s[i + 1] - 1
            juncs.append({
                "jid": f"{ch}:{d}-{a}:{st}",
                "chrom": ch, "start": d, "end": a, "strand": st,
                "motif": "GT-AG", "canonical": True, "novel": False,
                "gene_id": tx_df.loc[tx_id, "gene_id"],
                "gene_ids_all": tx_df.loc[tx_id, "gene_id"],
                "donor_site": d, "acceptor_site": a,
            })
    junc_df = (
        pd.DataFrame(juncs).drop_duplicates(subset="jid").set_index("jid")
        if juncs
        else pd.DataFrame(
            columns=[
                "chrom", "start", "end", "strand", "motif", "canonical", "novel",
                "gene_id", "gene_ids_all", "donor_site", "acceptor_site",
            ]
        )
    )
    return TranscriptCatalog(
        genes=genes_df, transcripts=tx_df, exons=ex_df, junctions=junc_df,
        tx2junctions=sp.csr_matrix((len(tx_df), len(junc_df)), dtype=bool),
        cds=pd.DataFrame(cds) if cds else None,
        utr=pd.DataFrame(utr) if utr else None,
    )


@pytest.fixture
def cat_for_productivity():
    """3 transcripts of a + strand gene with 3 exons each.

    Exons 100-200 (len 101), 500-600 (len 101), 900-1000 (len 101).
    Last EJ on mRNA at index 202; PTC threshold (55nt) crosses at 147.
    """
    return _make_cat(
        transcripts=[
            {"tx_id": "Tx_PRO", "gene_id": "G1", "chrom": "chr1", "start": 100,
             "end": 1000, "strand": "+", "biotype": "", "length": 303, "novel": False},
            {"tx_id": "Tx_PTC", "gene_id": "G1", "chrom": "chr1", "start": 100,
             "end": 1000, "strand": "+", "biotype": "", "length": 303, "novel": False},
            {"tx_id": "Tx_NGO", "gene_id": "G1", "chrom": "chr1", "start": 100,
             "end": 200, "strand": "+", "biotype": "", "length": 101, "novel": False},
            {"tx_id": "Tx_MONO", "gene_id": "G1", "chrom": "chr1", "start": 100,
             "end": 200, "strand": "+", "biotype": "", "length": 101, "novel": False},
        ],
        exons=[
            *(
                {"tx_id": tx, "exon_number": i + 1, "chrom": "chr1",
                 "start": s, "end": e, "strand": "+"}
                for tx in ("Tx_PRO", "Tx_PTC")
                for i, (s, e) in enumerate([(100, 200), (500, 600), (900, 1000)])
            ),
            {"tx_id": "Tx_NGO", "exon_number": 1, "chrom": "chr1",
             "start": 100, "end": 200, "strand": "+"},
            {"tx_id": "Tx_MONO", "exon_number": 1, "chrom": "chr1",
             "start": 100, "end": 200, "strand": "+"},
        ],
        cds=[
            # PRO: stop at 950, deep into the last exon → PRO.
            {"tx_id": "Tx_PRO", "chrom": "chr1", "start": 150,
             "end": 200, "strand": "+", "frame": 0},
            {"tx_id": "Tx_PRO", "chrom": "chr1", "start": 500,
             "end": 600, "strand": "+", "frame": 0},
            {"tx_id": "Tx_PRO", "chrom": "chr1", "start": 900,
             "end": 950, "strand": "+", "frame": 0},
            # PTC: stop at 525, ~mRNA pos 126; last EJ at 202; 76 > 55 → PTC.
            {"tx_id": "Tx_PTC", "chrom": "chr1", "start": 150,
             "end": 200, "strand": "+", "frame": 0},
            {"tx_id": "Tx_PTC", "chrom": "chr1", "start": 500,
             "end": 525, "strand": "+", "frame": 0},
            # Mono has CDS but only one exon → no EJ → PRO.
            {"tx_id": "Tx_MONO", "chrom": "chr1", "start": 100,
             "end": 200, "strand": "+", "frame": 0},
            # NGO: no CDS rows.
        ],
    )


# ---------------------------------------------------------------------------
# T1.1 — predict_productivity
# ---------------------------------------------------------------------------


class TestPredictProductivity:
    def test_pro_ptc_ngo(self, cat_for_productivity):
        s = sclr.tl.predict_productivity(cat_for_productivity)
        assert s["Tx_PRO"] == "PRO"
        assert s["Tx_PTC"] == "PTC"
        assert s["Tx_NGO"] == "NGO"

    def test_monoexonic_is_pro(self, cat_for_productivity):
        # Single-exon tx never triggers NMD rule.
        s = sclr.tl.predict_productivity(cat_for_productivity)
        assert s["Tx_MONO"] == "PRO"

    def test_writes_categorical(self, cat_for_productivity):
        sclr.tl.predict_productivity(cat_for_productivity)
        c = cat_for_productivity.transcripts["productivity"]
        assert isinstance(c.dtype, pd.CategoricalDtype)
        assert set(c.cat.categories) == {"PRO", "PTC", "NST", "NGO"}

    def test_nmd_column(self, cat_for_productivity):
        sclr.tl.predict_productivity(cat_for_productivity)
        nmd = cat_for_productivity.transcripts["nmd"]
        assert nmd.loc["Tx_PTC"] == True  # noqa: E712
        assert nmd.loc["Tx_PRO"] == False
        assert nmd.loc["Tx_NGO"] == False

    def test_minus_strand(self):
        cat = _make_cat(
            transcripts=[
                {"tx_id": "Tx_M_PRO", "gene_id": "G", "chrom": "chr1",
                 "start": 100, "end": 1000, "strand": "-", "biotype": "",
                 "length": 303, "novel": False},
                {"tx_id": "Tx_M_PTC", "gene_id": "G", "chrom": "chr1",
                 "start": 100, "end": 1000, "strand": "-", "biotype": "",
                 "length": 303, "novel": False},
            ],
            exons=[
                *(
                    {"tx_id": tx, "exon_number": i + 1, "chrom": "chr1",
                     "start": s, "end": e, "strand": "-"}
                    for tx in ("Tx_M_PRO", "Tx_M_PTC")
                    for i, (s, e) in enumerate([(100, 200), (500, 600), (900, 1000)])
                ),
            ],
            cds=[
                # - strand PRO: stop in mRNA's LAST exon = leftmost genomic.
                {"tx_id": "Tx_M_PRO", "chrom": "chr1", "start": 130,
                 "end": 200, "strand": "-", "frame": 0},
                {"tx_id": "Tx_M_PRO", "chrom": "chr1", "start": 500,
                 "end": 600, "strand": "-", "frame": 0},
                {"tx_id": "Tx_M_PRO", "chrom": "chr1", "start": 900,
                 "end": 950, "strand": "-", "frame": 0},
                # - strand PTC: stop in mRNA's FIRST exon = rightmost
                # genomic (well upstream of last EJ).
                {"tx_id": "Tx_M_PTC", "chrom": "chr1", "start": 925,
                 "end": 950, "strand": "-", "frame": 0},
            ],
        )
        s = sclr.tl.predict_productivity(cat)
        assert s["Tx_M_PRO"] == "PRO"
        assert s["Tx_M_PTC"] == "PTC"

    def test_ptc_window_threshold_inclusive(self):
        """Boundary: a stop exactly at last_EJ - ptc_window → PRO (not PTC)."""
        cat = _make_cat(
            transcripts=[
                {"tx_id": "T", "gene_id": "G", "chrom": "chr1",
                 "start": 100, "end": 1000, "strand": "+", "biotype": "",
                 "length": 303, "novel": False},
            ],
            exons=[
                {"tx_id": "T", "exon_number": 1, "chrom": "chr1",
                 "start": 100, "end": 200, "strand": "+"},
                {"tx_id": "T", "exon_number": 2, "chrom": "chr1",
                 "start": 500, "end": 600, "strand": "+"},
                {"tx_id": "T", "exon_number": 3, "chrom": "chr1",
                 "start": 900, "end": 1000, "strand": "+"},
            ],
            cds=[
                # Stop at genomic 546 → mRNA pos 101 + (546-500) = 147.
                # Last EJ at 202. Distance = 55. Exactly the threshold → PRO.
                {"tx_id": "T", "chrom": "chr1", "start": 150,
                 "end": 200, "strand": "+", "frame": 0},
                {"tx_id": "T", "chrom": "chr1", "start": 500,
                 "end": 546, "strand": "+", "frame": 0},
            ],
        )
        assert sclr.tl.predict_productivity(cat)["T"] == "PRO"


# ---------------------------------------------------------------------------
# T1.2 — classify_sqanti
# ---------------------------------------------------------------------------


@pytest.fixture
def sqanti_ref():
    return _make_cat(
        transcripts=[
            {"tx_id": "ENSREF1", "gene_id": "GENE1", "chrom": "chr1",
             "start": 100, "end": 1000, "strand": "+", "biotype": "",
             "length": 900, "novel": False},
            {"tx_id": "ENSREF2", "gene_id": "GENE1", "chrom": "chr1",
             "start": 100, "end": 1000, "strand": "+", "biotype": "",
             "length": 900, "novel": False},
        ],
        exons=[
            {"tx_id": "ENSREF1", "exon_number": 1, "chrom": "chr1",
             "start": 100, "end": 200, "strand": "+"},
            {"tx_id": "ENSREF1", "exon_number": 2, "chrom": "chr1",
             "start": 500, "end": 600, "strand": "+"},
            {"tx_id": "ENSREF1", "exon_number": 3, "chrom": "chr1",
             "start": 900, "end": 1000, "strand": "+"},
            # Alt 5' splice for ENSREF2: exon 1 ends at 220 (different donor).
            {"tx_id": "ENSREF2", "exon_number": 1, "chrom": "chr1",
             "start": 100, "end": 220, "strand": "+"},
            {"tx_id": "ENSREF2", "exon_number": 2, "chrom": "chr1",
             "start": 500, "end": 600, "strand": "+"},
            {"tx_id": "ENSREF2", "exon_number": 3, "chrom": "chr1",
             "start": 900, "end": 1000, "strand": "+"},
        ],
    )


@pytest.fixture
def sqanti_query():
    return _make_cat(
        transcripts=[
            # Q_FSM: identical chain to ENSREF1.
            {"tx_id": "Q_FSM", "gene_id": "GENE1", "chrom": "chr1",
             "start": 100, "end": 1000, "strand": "+", "biotype": "",
             "length": 900, "novel": False},
            # Q_ISM: subset of ENSREF1 (drops last exon).
            {"tx_id": "Q_ISM", "gene_id": "GENE1", "chrom": "chr1",
             "start": 100, "end": 600, "strand": "+", "biotype": "",
             "length": 500, "novel": False},
            # Q_NIC: known donors/acceptors, new combination (skip middle).
            {"tx_id": "Q_NIC", "gene_id": "GENE1", "chrom": "chr1",
             "start": 100, "end": 1000, "strand": "+", "biotype": "",
             "length": 900, "novel": True},
            # Q_NNC: brand-new donor at 250.
            {"tx_id": "Q_NNC", "gene_id": "GENE1", "chrom": "chr1",
             "start": 100, "end": 1000, "strand": "+", "biotype": "",
             "length": 900, "novel": True},
            # Q_INTER: chr2, off-genome.
            {"tx_id": "Q_INTER", "gene_id": "GENEX", "chrom": "chr2",
             "start": 100, "end": 500, "strand": "+", "biotype": "",
             "length": 400, "novel": True},
            # Q_ANTI: opposite strand of GENE1.
            {"tx_id": "Q_ANTI", "gene_id": "GENEX", "chrom": "chr1",
             "start": 150, "end": 550, "strand": "-", "biotype": "",
             "length": 400, "novel": True},
        ],
        exons=[
            {"tx_id": "Q_FSM", "exon_number": 1, "chrom": "chr1",
             "start": 100, "end": 200, "strand": "+"},
            {"tx_id": "Q_FSM", "exon_number": 2, "chrom": "chr1",
             "start": 500, "end": 600, "strand": "+"},
            {"tx_id": "Q_FSM", "exon_number": 3, "chrom": "chr1",
             "start": 900, "end": 1000, "strand": "+"},
            {"tx_id": "Q_ISM", "exon_number": 1, "chrom": "chr1",
             "start": 100, "end": 200, "strand": "+"},
            {"tx_id": "Q_ISM", "exon_number": 2, "chrom": "chr1",
             "start": 500, "end": 600, "strand": "+"},
            {"tx_id": "Q_NIC", "exon_number": 1, "chrom": "chr1",
             "start": 100, "end": 200, "strand": "+"},
            {"tx_id": "Q_NIC", "exon_number": 2, "chrom": "chr1",
             "start": 900, "end": 1000, "strand": "+"},
            {"tx_id": "Q_NNC", "exon_number": 1, "chrom": "chr1",
             "start": 100, "end": 250, "strand": "+"},
            {"tx_id": "Q_NNC", "exon_number": 2, "chrom": "chr1",
             "start": 500, "end": 600, "strand": "+"},
            {"tx_id": "Q_NNC", "exon_number": 3, "chrom": "chr1",
             "start": 900, "end": 1000, "strand": "+"},
            {"tx_id": "Q_INTER", "exon_number": 1, "chrom": "chr2",
             "start": 100, "end": 500, "strand": "+"},
            {"tx_id": "Q_ANTI", "exon_number": 1, "chrom": "chr1",
             "start": 150, "end": 550, "strand": "-"},
        ],
    )


class TestClassifySqanti:
    def test_six_categories(self, sqanti_query, sqanti_ref):
        df = sclr.tl.classify_sqanti(sqanti_query, sqanti_ref)
        assert df.loc["Q_FSM", "sqanti_category"] == "FSM"
        assert df.loc["Q_ISM", "sqanti_category"] == "ISM"
        assert df.loc["Q_NIC", "sqanti_category"] == "NIC"
        assert df.loc["Q_NNC", "sqanti_category"] == "NNC"
        assert df.loc["Q_INTER", "sqanti_category"] == "Intergenic"
        assert df.loc["Q_ANTI", "sqanti_category"] == "Antisense"

    def test_fsm_reference_match_subcat(self, sqanti_query, sqanti_ref):
        df = sclr.tl.classify_sqanti(sqanti_query, sqanti_ref)
        # Same TSS/polyA → reference_match
        assert df.loc["Q_FSM", "sqanti_subcategory"] == "reference_match"
        assert df.loc["Q_FSM", "reference_tx_id"] == "ENSREF1"

    def test_ism_subcat_is_fragment(self, sqanti_query, sqanti_ref):
        df = sclr.tl.classify_sqanti(sqanti_query, sqanti_ref)
        sub = df.loc["Q_ISM", "sqanti_subcategory"]
        # Q_ISM agrees with ref on the first junction and lacks the
        # last one. In SQANTI3 nomenclature the query IS the 5' fragment
        # of the reference (it represents the ref's 5' portion). On +
        # strand: agree_front + ¬agree_end → ``5prime_fragment``.
        assert sub == "5prime_fragment"

    def test_all_canonical_junctions(self, sqanti_query, sqanti_ref):
        df = sclr.tl.classify_sqanti(sqanti_query, sqanti_ref)
        # All synthetic junctions have canonical=True
        for tx in ("Q_FSM", "Q_ISM", "Q_NIC", "Q_NNC"):
            assert df.loc[tx, "all_canonical_junctions"] == True  # noqa: E712
        # Single-exon → vacuously canonical
        assert df.loc["Q_INTER", "all_canonical_junctions"] == True  # noqa: E712

    def test_columns_written_to_catalog(self, sqanti_query, sqanti_ref):
        sclr.tl.classify_sqanti(sqanti_query, sqanti_ref)
        for col in (
            "sqanti_category", "sqanti_subcategory", "reference_tx_id",
            "RTS_stage", "intra_priming_flag", "all_canonical_junctions",
            "coding_potential",
        ):
            assert col in sqanti_query.transcripts.columns

    def test_no_write_returns_df(self, sqanti_query, sqanti_ref):
        df = sclr.tl.classify_sqanti(sqanti_query, sqanti_ref, write=False)
        assert "sqanti_category" not in sqanti_query.transcripts.columns
        assert "sqanti_category" in df.columns


# ---------------------------------------------------------------------------
# T1.3 — GenomicMapper
# ---------------------------------------------------------------------------


class TestGenomicMapper:
    def test_from_intervals_basic(self):
        m = GenomicMapper.from_intervals(
            [(1000, 1200), (3000, 3500), (5000, 5300)],
            intron_scale=0.1,
        )
        # First exon length 200 → display length 200.
        assert m.to_display(1000) == 0.0
        assert m.to_display(1200) == 200.0
        # Intron 1200-3000 (len 1800) → display 180.
        assert m.to_display(3000) == pytest.approx(380.0)
        # Last exon ends at 5300 → display 200+180+500+170+300 = 1350.
        # Wait: exon 3000-3500 = 500. Intron 3500-5000 = 1500 -> *0.1 = 150.
        # So total = 200 + 180 + 500 + 150 + 300 = 1330.
        assert m.to_display(5300) == pytest.approx(1330.0)

    def test_round_trip(self):
        m = GenomicMapper.from_intervals(
            [(1000, 1200), (3000, 3500), (5000, 5300)],
            intron_scale=0.1,
        )
        # Position inside an exon is exactly recoverable.
        for p in (1000, 1100, 1200, 3100, 3499, 5000, 5300):
            d = m.to_display(p)
            back = m.to_genomic(d)
            assert back == pytest.approx(p)

    def test_intron_min_preserves_short_introns(self):
        # 10 bp intron → preserved (below intron_min default 20).
        m = GenomicMapper.from_intervals(
            [(1000, 1100), (1110, 1200)],
            intron_scale=0.1, intron_min=20,
        )
        # First exon length 100 → display 100.
        # Intron 1100..1110 = 10 bp, below intron_min → preserved → display 10.
        # Second exon 1110..1200 = 90 → display 90.
        # Total = 200.
        assert m.to_display(1200) == pytest.approx(200.0)

    def test_no_compression(self):
        m = GenomicMapper.from_intervals(
            [(1000, 1200), (3000, 3500)], collapse_introns=False,
        )
        # Identity map for the whole 4500 bp span.
        assert m.to_display(3500) == pytest.approx(2500.0)

    def test_from_gene(self):
        cat = _make_cat(
            transcripts=[
                {"tx_id": "T1", "gene_id": "G1", "chrom": "chr1",
                 "start": 1000, "end": 5300, "strand": "+", "biotype": "",
                 "length": 800, "novel": False},
            ],
            exons=[
                {"tx_id": "T1", "exon_number": 1, "chrom": "chr1",
                 "start": 1000, "end": 1199, "strand": "+"},
                {"tx_id": "T1", "exon_number": 2, "chrom": "chr1",
                 "start": 3000, "end": 3499, "strand": "+"},
                {"tx_id": "T1", "exon_number": 3, "chrom": "chr1",
                 "start": 5000, "end": 5299, "strand": "+"},
            ],
        )
        m = GenomicMapper.from_gene(cat, "G1", intron_scale=0.1)
        # genomic_extent: leftmost exon start to rightmost exon end+1 (half-open).
        assert m.genomic_extent[0] == 1000
        assert m.display_extent[0] == 0.0

    def test_validation_overlapping_spans_raises(self):
        with pytest.raises(ValueError, match="overlap"):
            GenomicMapper([
                (100, 200, "exon"),
                (150, 300, "exon"),  # starts before previous end
            ])

    def test_validation_unknown_kind(self):
        with pytest.raises(ValueError, match="kind"):
            GenomicMapper([(100, 200, "unknown")])  # type: ignore[arg-type]

    def test_validation_zero_length(self):
        with pytest.raises(ValueError, match="non-positive"):
            GenomicMapper([(100, 100, "exon")])

    def test_tick_positions(self):
        m = GenomicMapper.from_intervals([(1000, 2000)])
        disp, gen = m.tick_positions(n=3)
        assert len(disp) == 3
        assert int(gen[0]) == 1000
        assert int(gen[-1]) == 2000
