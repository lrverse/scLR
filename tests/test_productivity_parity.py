"""Oracle parity tests for :func:`sclr.core.productivity.predict_productivity` against FLAIR.

The canonical reference is FLAIR's ``predictProductivity.py``
(``github.com/BrooksLabUCSC/flair`` ``src/flair/predictProductivity.py``).

Two layers:

1. **`checkPTC` byte parity** — the FLAIR exon-walk PTC algorithm
   is reproduced inline here as the oracle, and scLR's
   ``_flair_ptc_rule`` is required to agree on every output across
   a randomised set of exon/stop configurations. The oracle is
   transcribed line-by-line from FLAIR's ``predictProductivity.py``
   so that a future reviewer can diff them against the upstream.

2. **End-to-end fixture parity** — small downstream exons where a
   "distance to the last junction" rule disagrees with FLAIR's
   per-exon walk; the second-to-last-exon ≤ 55-nt PRO branch; the
   3rd-to-last-or-earlier always-PTC branch; single-exon PRO;
   minus-strand variants.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sclr import TranscriptCatalog
from sclr.tl.productivity import (
    _flair_ptc_rule,
    _orf_end_mrna_position,
    predict_productivity,
)

# ===========================================================================
# Oracle: line-by-line port of FLAIR's checkPTC
# ===========================================================================


def _flair_checkPTC_oracle(orfEndPos, exonSizes, maxdistfromexonedge=55):
    """Port ``predictProductivity.checkPTC`` for the no-fusion, no-NMD-exception case.

    Those branches are out of scope for scLR catalog-only operation.

    Inputs:
      orfEndPos : mRNA position immediately after the stop codon
                  (matches FLAIR's ``orfEndPos``).
      exonSizes : list of exon lengths in mRNA order.

    Returns "PRO" or "PTC".
    """
    ptc = None
    distance = 0
    for num, e in enumerate(exonSizes):
        distance += e
        if num == len(exonSizes) - 1:
            ptc = False
            break
        elif orfEndPos < distance:
            distToJunc = distance - orfEndPos
            if distToJunc > maxdistfromexonedge or num < len(exonSizes) - 2:
                ptc = True
                break
            else:
                ptc = False
                break
    if ptc is None:
        ptc = False
    return "PTC" if ptc else "PRO"


# ===========================================================================
# Layer 1: byte-parity on the PTC decision rule
# ===========================================================================


class TestFlairPtcByteParity:
    @pytest.mark.parametrize("seed", range(80))
    def test_random_configs(self, seed):
        rng = np.random.default_rng(seed)
        n_exons = int(rng.integers(1, 6))
        exon_sizes = [int(rng.integers(20, 300)) for _ in range(n_exons)]
        total = sum(exon_sizes)
        orf_end = int(rng.integers(1, total + 1))
        oracle = _flair_checkPTC_oracle(orf_end, exon_sizes)
        scLR = _flair_ptc_rule(
            orf_end_pos=orf_end, exon_sizes=exon_sizes, ptc_window_nt=55,
        )
        assert scLR == oracle, (
            f"orf_end={orf_end}, exon_sizes={exon_sizes}: "
            f"oracle={oracle}, scLR={scLR}"
        )

    def test_single_exon_always_pro(self):
        for orf_end in (1, 50, 200, 999):
            assert _flair_ptc_rule(
                orf_end_pos=orf_end, exon_sizes=[1000], ptc_window_nt=55,
            ) == "PRO"

    def test_second_to_last_threshold(self):
        """The 55-nt boundary rule fires in the second-to-last exon."""
        # 3 exons of 100, stop at mRNA 145 (in exon 1, 5 nt before junction
        # at 200). dist_to_junc = 55 → NOT PTC (rule is strict >).
        assert _flair_ptc_rule(
            orf_end_pos=145, exon_sizes=[100, 100, 100], ptc_window_nt=55,
        ) == "PRO"
        # Stop at 144 → dist=56 > 55 → PTC.
        assert _flair_ptc_rule(
            orf_end_pos=144, exon_sizes=[100, 100, 100], ptc_window_nt=55,
        ) == "PTC"

    def test_earlier_exon_always_ptc(self):
        """A stop in the 3rd-to-last or an earlier exon is always PTC.

        Even with zero distance to the next junction (FLAIR's ``num < n-2``
        short circuit).
        """
        # 4 exons, stop at end of exon 0 → dist=0 to next junction, but
        # num=0 < n-2=2 → PTC.
        assert _flair_ptc_rule(
            orf_end_pos=100, exon_sizes=[100, 100, 100, 100], ptc_window_nt=55,
        ) == "PTC"


# ===========================================================================
# Layer 2: end-to-end fixture coverage
# ===========================================================================


def _make_cat(*, transcripts, exons, cds=None):
    tx_df = pd.DataFrame(transcripts).set_index("tx_id")
    ex_df = pd.DataFrame(exons)
    gene_rows = []
    for gid, grp in tx_df.groupby("gene_id"):
        gene_rows.append({
            "gene_id": gid, "chrom": grp["chrom"].iloc[0],
            "start": int(grp["start"].min()),
            "end": int(grp["end"].max()),
            "strand": grp["strand"].iloc[0], "biotype": "", "name": gid,
        })
    genes_df = pd.DataFrame(gene_rows).set_index("gene_id")
    juncs = []
    for tx_id, grp in ex_df.groupby("tx_id"):
        sub = grp.sort_values("start")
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
                "gene_ids_all": [tx_df.loc[tx_id, "gene_id"]],
                "donor_site": d, "acceptor_site": a,
            })
    junc_df = (
        pd.DataFrame(juncs).drop_duplicates(subset="jid").set_index("jid")
        if juncs else pd.DataFrame(
            columns=["chrom", "start", "end", "strand", "motif", "canonical",
                     "novel", "gene_id", "gene_ids_all",
                     "donor_site", "acceptor_site"]
        )
    )
    return TranscriptCatalog(
        genes=genes_df, transcripts=tx_df, exons=ex_df, junctions=junc_df,
        tx2junctions=sp.csr_matrix((len(tx_df), len(junc_df)), dtype=bool),
        cds=pd.DataFrame(cds) if cds else None,
    )


def _exons_for(tx_id, chrom, strand, *intervals):
    return [
        {"tx_id": tx_id, "exon_number": i + 1, "chrom": chrom,
         "start": s, "end": e, "strand": strand}
        for i, (s, e) in enumerate(intervals)
    ]


def _cds_for(tx_id, chrom, strand, *intervals):
    return [
        {"tx_id": tx_id, "chrom": chrom, "start": s, "end": e,
         "strand": strand, "frame": 0}
        for (s, e) in intervals
    ]


class TestEndToEndProductivity:
    def test_small_downstream_exon_is_ptc(self):
        """Exon sizes [200, 30, 30, 200] with the stop deep in exon 0 are PTC under FLAIR's walk.

        A distance-to-last-junction rule can call this PRO; FLAIR's walk
        sees num=0 < n - 2 and returns PTC.
        """
        # Exons in genomic order (+ strand): 100..299, 500..529, 700..729, 900..1099
        # mRNA order is the same on + strand. mRNA sizes: 200, 30, 30, 200.
        transcripts = [
            {"tx_id": "T", "gene_id": "G", "chrom": "chr1",
             "start": 100, "end": 1099, "strand": "+",
             "biotype": "", "length": 460, "novel": False},
        ]
        exons = _exons_for(
            "T", "chr1", "+",
            (100, 299), (500, 529), (700, 729), (900, 1099),
        )
        # CDS ending at genomic 250 (deep in exon 0). Stop codon is then
        # at genomic 251..253. mRNA orf_end = 154 (151 + 3).
        cds = _cds_for("T", "chr1", "+", (100, 250))
        cat = _make_cat(transcripts=transcripts, exons=exons, cds=cds)
        s = predict_productivity(cat, write=False)
        assert s["T"] == "PTC", (
            "stop in 3rd-to-last-or-earlier exon must be PTC by FLAIR's rule "
            f"(got {s['T']!r})"
        )

    def test_second_to_last_with_short_distance_is_pro(self):
        """A stop ≤ 55 nt upstream of the next junction in the second-to-last exon is PRO."""
        transcripts = [
            {"tx_id": "T", "gene_id": "G", "chrom": "chr1",
             "start": 100, "end": 1099, "strand": "+",
             "biotype": "", "length": 460, "novel": False},
        ]
        exons = _exons_for(
            "T", "chr1", "+",
            (100, 299), (500, 529), (700, 729), (900, 1099),
        )
        # CDS ends at 723 → stop at 724..726 (still in exon 2 [700, 729]).
        # exon 2 is second-to-last; orf_end_mrna = sizes[0]+sizes[1]+(727-700)
        # = 200+30+27 = 257. cumulative at end of exon 2 = 260. dist=3 → PRO.
        cds = _cds_for(
            "T", "chr1", "+",
            (100, 299), (500, 529), (700, 723),
        )
        cat = _make_cat(transcripts=transcripts, exons=exons, cds=cds)
        s = predict_productivity(cat, write=False)
        assert s["T"] == "PRO"

    def test_minus_strand_round_trip(self):
        """A CDS on the - strand classifies the same as its + strand mirror."""
        transcripts = [
            {"tx_id": "Tm", "gene_id": "G", "chrom": "chr1",
             "start": 100, "end": 1099, "strand": "-",
             "biotype": "", "length": 460, "novel": False},
        ]
        # Same exon spans; strand = -. CDS placed at the - strand 5' end
        # of mRNA = the genomic 3' end. Stop should be in 3rd-to-last
        # mRNA exon → PTC.
        exons = _exons_for(
            "Tm", "chr1", "-",
            (100, 299), (500, 529), (700, 729), (900, 1099),
        )
        # mRNA order on - strand: exons reversed (900..1099, 700..729,
        # 500..529, 100..299). For PTC at mRNA exon 0 (genomic exon 3
        # i.e. 900..1099), put CDS that ends at genomic 950 (with stop
        # at 947..949). On - strand, cds.start.min() is the 3'-most
        # base of the CDS in mRNA.
        cds = _cds_for("Tm", "chr1", "-", (950, 1099))
        cat = _make_cat(transcripts=transcripts, exons=exons, cds=cds)
        s = predict_productivity(cat, write=False)
        assert s["Tm"] == "PTC"

    def test_single_exon_with_full_cds(self):
        """A single-exon transcript whose CDS occupies the entire exon is PRO.

        This is the no-3'-UTR pathological case.
        """
        transcripts = [
            {"tx_id": "Tm", "gene_id": "G", "chrom": "chr1",
             "start": 100, "end": 200, "strand": "+",
             "biotype": "", "length": 101, "novel": False},
        ]
        exons = _exons_for("Tm", "chr1", "+", (100, 200))
        cds = _cds_for("Tm", "chr1", "+", (100, 200))
        cat = _make_cat(transcripts=transcripts, exons=exons, cds=cds)
        s = predict_productivity(cat, write=False)
        assert s["Tm"] == "PRO"

    def test_no_cds_is_ngo(self):
        transcripts = [
            {"tx_id": "T", "gene_id": "G", "chrom": "chr1",
             "start": 100, "end": 200, "strand": "+",
             "biotype": "", "length": 101, "novel": False},
        ]
        exons = _exons_for("T", "chr1", "+", (100, 200))
        cat = _make_cat(transcripts=transcripts, exons=exons, cds=[])
        s = predict_productivity(cat, write=False)
        assert s["T"] == "NGO"

    def test_orf_end_uses_stop_codon_offset(self):
        """A CDS ending at the last base of exon 0 (100..200) gives orf_end = 104.

        The stop codon sits 3 nt into exon 1, so orf_end = 101 + 3.
        """
        pos = _orf_end_mrna_position(
            strand="+",
            exon_starts=np.array([100, 500]), exon_ends=np.array([200, 600]),
            cds_starts=np.array([150]), cds_ends=np.array([200]),
        )
        assert pos == 104

    def test_minus_strand_orf_end_uses_offset(self):
        """On the - strand the same CDS gives orf_end = 155.

        The mRNA runs 500..600 then 100..200; the last coding base (genomic
        150) is mRNA 101 + (200 - 150) = 151, so orf_end = 151 + 4.
        """
        pos = _orf_end_mrna_position(
            strand="-",
            exon_starts=np.array([100, 500]), exon_ends=np.array([200, 600]),
            cds_starts=np.array([150]), cds_ends=np.array([200]),
        )
        assert pos == 155

    def test_writes_categorical_and_nmd_bool(self):
        """write=True writes Categorical ``productivity`` and boolean ``nmd`` columns."""
        transcripts = [
            {"tx_id": "Tx_PRO", "gene_id": "G", "chrom": "chr1", "start": 100, "end": 1000,
             "strand": "+", "biotype": "", "length": 303, "novel": False},
            {"tx_id": "Tx_PTC", "gene_id": "G", "chrom": "chr1", "start": 100, "end": 1000,
             "strand": "+", "biotype": "", "length": 303, "novel": False},
            {"tx_id": "Tx_NGO", "gene_id": "G", "chrom": "chr1", "start": 100, "end": 200,
             "strand": "+", "biotype": "", "length": 101, "novel": False},
        ]
        exons = [
            *_exons_for("Tx_PRO", "chr1", "+", (100, 200), (500, 600), (900, 1000)),
            *_exons_for("Tx_PTC", "chr1", "+", (100, 200), (500, 600), (900, 1000)),
            *_exons_for("Tx_NGO", "chr1", "+", (100, 200)),
        ]
        cds = [
            *_cds_for("Tx_PRO", "chr1", "+", (150, 200), (500, 600), (900, 950)),
            *_cds_for("Tx_PTC", "chr1", "+", (150, 200), (500, 525)),
        ]
        cat = _make_cat(transcripts=transcripts, exons=exons, cds=cds)
        predict_productivity(cat, write=True)
        prod = cat.transcripts["productivity"]
        assert isinstance(prod.dtype, pd.CategoricalDtype)
        assert set(prod.cat.categories) == {"PRO", "PTC", "NST", "NGO"}
        nmd = cat.transcripts["nmd"]
        assert nmd.dtype == bool
        assert nmd.loc["Tx_PTC"]
        assert not nmd.loc["Tx_PRO"]
        assert not nmd.loc["Tx_NGO"]
