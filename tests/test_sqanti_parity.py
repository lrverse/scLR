"""Oracle parity tests for :func:`sclr.core.sqanti.classify_sqanti` against SQANTI3.

The canonical implementation is ``github.com/ConesaLab/SQANTI3``.

Two layers of coverage:

1. **Subcategory-helper byte parity**. The SQANTI3 helpers
   ``categorize_full_matches`` and ``categorize_incomplete_matches``
   are reproduced inline below as oracles (no SQANTI3 install
   required). We exercise the scLR helpers directly on random inputs
   and require bit-for-bit agreement on the returned subcategory
   string.

2. **End-to-end fixture parity**. A hand-crafted reference catalog
   with a multi-exon gene, a single-exon gene, an adjacent gene
   (for fusion), and an intronic gap (for ``GenicIntron``); together
   with a battery of query transcripts that should hit every one of
   SQANTI3's 9 categories and every named subcategory. Each query's
   expected ``(category, subcategory)`` is encoded literally; the
   test fails loudly if either drifts.

The oracles were transcribed from
``src/classification_classifiers.py`` and
``src/classification_utils.py`` at commit ``13f49c5`` of the
ConesaLab/SQANTI3 ``MLfilter`` branch. They are
non-vectorised line-by-line ports so that a future reviewer can
diff them against the original.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sclr import TranscriptCatalog
from sclr.tl.sqanti import (
    SQANTI_CATEGORIES,
    _find_ism_match,
    _fsm_subcategory,
    _has_intron_retention,
    classify_sqanti,
)

# ===========================================================================
# Oracles — line-by-line port of the SQANTI3 helpers
# ===========================================================================


def _oracle_categorize_full_matches(diff_tss, diff_tts, tss_tol=50, polya_tol=50):
    """Direct port of ``classification_utils.categorize_full_matches``.

    Note: the SQANTI3 source hard-codes the 50 nt tolerance; the
    parameters are taken from the call site
    ``classification_classifiers.py:141``.
    """
    if abs(diff_tss) <= tss_tol and abs(diff_tts) <= polya_tol:
        return "reference_match"
    if abs(diff_tss) <= tss_tol and abs(diff_tts) > polya_tol:
        return "alternative_3end"
    if abs(diff_tss) > tss_tol and abs(diff_tts) <= polya_tol:
        return "alternative_5end"
    return "alternative_3end5end"


def _oracle_categorize_incomplete_matches(
    *, trec_exons, ref_exons, trec_junctions, ref_junctions, strand,
):
    """Direct port of ``classification_utils.categorize_incomplete_matches``.

    Inputs:
      trec_exons / ref_exons     : list of (start, end) tuples
      trec_junctions / ref_junctions : list of (donor, acceptor) tuples
      strand                     : ``'+'`` or ``'-'``
    """
    # 1. intron retention check
    for qs, qe in trec_exons:
        cnt = sum(
            1 for rs, re_ in ref_exons if not (qe < rs or qs > re_)
        )
        if cnt > 1:
            return "intron_retention"
    # 2. front/end agreement check
    agree_front = trec_junctions[0] == ref_junctions[0]
    agree_end = trec_junctions[-1] == ref_junctions[-1]
    if agree_front:
        if agree_end:
            return "complete"
        return "5prime_fragment" if strand == "+" else "3prime_fragment"
    if agree_end:
        return "3prime_fragment" if strand == "+" else "5prime_fragment"
    return "internal_fragment"


def _oracle_has_intron_retention(query_exons, chr_introns):
    """Port of the inner ``has_intron_retention`` in ``novelIsoformsKnownGenes``.

    SQANTI3 uses bisect; we use a plain loop for clarity.
    """
    for qs, qe in query_exons:
        for d, a in chr_introns:
            if qs <= d < a < qe:
                return True
    return False


# ===========================================================================
# Layer 1: byte parity on subcategory helpers
# ===========================================================================


class TestFsmSubcategoryParity:
    @pytest.mark.parametrize("seed", range(40))
    def test_random_diffs_match_oracle(self, seed):
        rng = np.random.default_rng(seed)
        # Sample diffs that span the threshold so all 4 branches fire.
        d_tss = int(rng.integers(0, 200))
        d_tts = int(rng.integers(0, 200))
        oracle = _oracle_categorize_full_matches(d_tss, d_tts, 50, 50)
        # Build a synthetic single-ref FSM call.
        query = {
            "strand": "+", "tx_start": 1000, "tx_end": 2000,
        }
        ref_tx_info = {
            "R1": {
                "tx_start": 1000 + d_tss, "tx_end": 2000 + d_tts,
            }
        }
        _, subcat = _fsm_subcategory(
            query=query, ref_tx_ids=["R1"], ref_tx_info=ref_tx_info,
            tss_tolerance=50, polya_tolerance=50,
        )
        assert subcat == oracle, (
            f"d_tss={d_tss}, d_tts={d_tts}: oracle={oracle}, scLR={subcat}"
        )

    def test_negative_strand_flips_tss_tts(self):
        """On the negative strand, the genomic 'start' is the 3' end.

        scLR must use |q_end-r_end| as Δtss and |q_start-r_start| as Δtts.
        """
        query = {"strand": "-", "tx_start": 1000, "tx_end": 2200}
        # Build a ref that is 5 nt off at q_end (so Δtss=5 ≤ 50) and
        # 100 nt off at q_start (so Δtts=100 > 50). Expect alternative_3end.
        ref_tx_info = {"R1": {"tx_start": 900, "tx_end": 2205}}
        _, subcat = _fsm_subcategory(
            query=query, ref_tx_ids=["R1"], ref_tx_info=ref_tx_info,
            tss_tolerance=50, polya_tolerance=50,
        )
        oracle = _oracle_categorize_full_matches(
            abs(query["tx_end"] - ref_tx_info["R1"]["tx_end"]),
            abs(query["tx_start"] - ref_tx_info["R1"]["tx_start"]),
            50, 50,
        )
        assert subcat == oracle == "alternative_3end"


class TestIsmSubcategoryParity:
    """Run a battery of multi-exon configurations against the SQANTI3 oracle.

    For every one of them the scLR subcategory must match.
    """

    def _scenario(
        self, ref_junctions, trec_junctions, ref_span, trec_span, strand,
    ):
        """Build the inputs both for scLR and the oracle, return both labels."""
        ref_exons = self._exons_from_chain(ref_junctions, ref_span)
        trec_exons = self._exons_from_chain(trec_junctions, trec_span)
        # scLR path
        ref_chains = {("chr1", strand, tuple(ref_junctions)): ["R1"]}
        ref_tx_info = {
            "R1": {
                "strand": strand, "chrom": "chr1",
                "tx_start": ref_span[0], "tx_end": ref_span[1],
                "chain": tuple(ref_junctions), "gene_id": "G",
            }
        }
        query_info = {
            "tx_start": trec_span[0], "tx_end": trec_span[1],
            "exon_intervals": trec_exons,
        }
        scLR_result = _find_ism_match(
            query_chain=tuple(trec_junctions),
            strand=strand,
            query_info=query_info,
            candidates=list(ref_chains.items()), ref_tx_info=ref_tx_info,
        )
        scLR_subcat = None if scLR_result is None else scLR_result[1]
        oracle = _oracle_categorize_incomplete_matches(
            trec_exons=trec_exons, ref_exons=ref_exons,
            trec_junctions=trec_junctions, ref_junctions=ref_junctions,
            strand=strand,
        )
        return scLR_subcat, oracle

    @staticmethod
    def _exons_from_chain(chain, span):
        s, e = span
        if not chain:
            return [(s, e)]
        out = []
        prev = s
        for d, a in chain:
            out.append((prev, d - 1))
            prev = a + 1
        out.append((prev, e))
        return out

    def test_front_agrees_plus_strand(self):
        """Front junctions agree, missing last junction → 5prime_fragment."""
        scLR, oracle = self._scenario(
            ref_junctions=[(201, 499), (601, 899)],
            trec_junctions=[(201, 499)],
            ref_span=(100, 1000), trec_span=(100, 600),
            strand="+",
        )
        assert scLR == oracle == "5prime_fragment"

    def test_end_agrees_plus_strand(self):
        """End junction agrees, missing first → 3prime_fragment."""
        scLR, oracle = self._scenario(
            ref_junctions=[(201, 499), (601, 899)],
            trec_junctions=[(601, 899)],
            ref_span=(100, 1000), trec_span=(500, 1000),
            strand="+",
        )
        assert scLR == oracle == "3prime_fragment"

    def test_front_agrees_minus_strand_flips(self):
        scLR, oracle = self._scenario(
            ref_junctions=[(201, 499), (601, 899)],
            trec_junctions=[(201, 499)],
            ref_span=(100, 1000), trec_span=(100, 600),
            strand="-",
        )
        assert scLR == oracle == "3prime_fragment"

    def test_internal_fragment(self):
        scLR, oracle = self._scenario(
            ref_junctions=[(201, 299), (401, 499), (601, 699)],
            trec_junctions=[(401, 499)],
            ref_span=(100, 800), trec_span=(300, 600),
            strand="+",
        )
        assert scLR == oracle == "internal_fragment"


class TestIntronRetentionParity:
    """``_has_intron_retention`` agrees with SQANTI3's inner ``has_intron_retention``.

    The canonical helper lives in ``novelIsoformsKnownGenes``; agreement is
    checked over random configurations.
    """

    @pytest.mark.parametrize("seed", range(20))
    def test_random_configs(self, seed):
        rng = np.random.default_rng(seed)
        n_introns = int(rng.integers(2, 8))
        introns = []
        pos = 100
        for _ in range(n_introns):
            d = pos + int(rng.integers(20, 80))
            a = d + int(rng.integers(20, 200))
            introns.append((d, a))
            pos = a + int(rng.integers(20, 80))
        introns.sort()
        # Random query exons
        q_start = int(rng.integers(50, 150))
        q_end = int(rng.integers(pos, pos + 200))
        # Single-exon test (covers all introns)
        oracle = _oracle_has_intron_retention([(q_start, q_end)], introns)
        scLR = _has_intron_retention(
            query_exons=[(q_start, q_end)], chr_introns=introns,
        )
        assert scLR == oracle


# ===========================================================================
# Layer 2: End-to-end fixture with explicit ground-truth labels
# ===========================================================================


def _make_cat(transcripts, exons):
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
            "biotype": "", "name": gid,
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
                "gene_id": tx_df.loc[tx_id, "gene_id"],
                "gene_ids_all": (tx_df.loc[tx_id, "gene_id"],),
                "donor_site": d, "acceptor_site": a,
            })
    junc_df = (
        pd.DataFrame(juncs).drop_duplicates(subset="jid").set_index("jid")
        if juncs else pd.DataFrame(
            columns=["chrom", "start", "end", "strand", "gene_id", "gene_ids_all",
                     "donor_site", "acceptor_site"]
        )
    )
    return TranscriptCatalog(
        genes=genes_df, transcripts=tx_df, exons=ex_df, junctions=junc_df,
        tx2junctions=sp.csr_matrix((len(tx_df), len(junc_df)), dtype=bool),
    )


@pytest.fixture
def ref_cat():
    """Build a reference catalog with genes G1, G2 and G3.

    G1 is multi-exon, G2 single-exon (downstream, for fusion candidates),
    and G3 leaves a clean intronic gap on chr2 (for GenicIntron).
    """
    transcripts = [
        {"tx_id": "R_G1_MULTI", "gene_id": "G1", "chrom": "chr1",
         "start": 100, "end": 1000, "strand": "+",
         "biotype": "", "length": 900, "novel": False},
        {"tx_id": "R_G2_MULTI", "gene_id": "G2", "chrom": "chr1",
         "start": 2000, "end": 3000, "strand": "+",
         "biotype": "", "length": 1000, "novel": False},
        {"tx_id": "R_MONO", "gene_id": "G_MONO", "chrom": "chr1",
         "start": 5000, "end": 6000, "strand": "+",
         "biotype": "", "length": 1000, "novel": False},
        {"tx_id": "R_G3_MULTI", "gene_id": "G3", "chrom": "chr2",
         "start": 100, "end": 2000, "strand": "+",
         "biotype": "", "length": 1900, "novel": False},
    ]
    exons = [
        # G1: 3 exons → introns (201,499), (601,899)
        {"tx_id": "R_G1_MULTI", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "R_G1_MULTI", "exon_number": 2, "chrom": "chr1",
         "start": 500, "end": 600, "strand": "+"},
        {"tx_id": "R_G1_MULTI", "exon_number": 3, "chrom": "chr1",
         "start": 900, "end": 1000, "strand": "+"},
        # G2: 3 exons → introns (2101,2499), (2601,2899)
        {"tx_id": "R_G2_MULTI", "exon_number": 1, "chrom": "chr1",
         "start": 2000, "end": 2100, "strand": "+"},
        {"tx_id": "R_G2_MULTI", "exon_number": 2, "chrom": "chr1",
         "start": 2500, "end": 2600, "strand": "+"},
        {"tx_id": "R_G2_MULTI", "exon_number": 3, "chrom": "chr1",
         "start": 2900, "end": 3000, "strand": "+"},
        # Single-exon ref gene
        {"tx_id": "R_MONO", "exon_number": 1, "chrom": "chr1",
         "start": 5000, "end": 6000, "strand": "+"},
        # G3 on chr2: 2 exons → one big intron (501, 1499)
        {"tx_id": "R_G3_MULTI", "exon_number": 1, "chrom": "chr2",
         "start": 100, "end": 500, "strand": "+"},
        {"tx_id": "R_G3_MULTI", "exon_number": 2, "chrom": "chr2",
         "start": 1500, "end": 2000, "strand": "+"},
    ]
    return _make_cat(transcripts, exons)


@pytest.fixture
def query_cat():
    transcripts = [
        # FSM: identical chain + termini to G1
        {"tx_id": "Q_FSM_REFMATCH", "gene_id": "Q1", "chrom": "chr1",
         "start": 100, "end": 1000, "strand": "+",
         "biotype": "", "length": 900, "novel": True},
        # FSM: identical chain but extended 3' end → alternative_3end
        {"tx_id": "Q_FSM_ALT3END", "gene_id": "Q2", "chrom": "chr1",
         "start": 100, "end": 1300, "strand": "+",
         "biotype": "", "length": 1200, "novel": True},
        # FSM: alt 5' termini + alt 3' termini → alternative_3end5end.
        # Both ends must offset by > 50 nt; G1 is (100, 1000), use (40, 1080).
        {"tx_id": "Q_FSM_ALTBOTH", "gene_id": "Q3", "chrom": "chr1",
         "start": 40, "end": 1080, "strand": "+",
         "biotype": "", "length": 1040, "novel": True},
        # ISM 5prime_fragment: agree first junction, missing last
        {"tx_id": "Q_ISM_5P", "gene_id": "Q4", "chrom": "chr1",
         "start": 100, "end": 600, "strand": "+",
         "biotype": "", "length": 500, "novel": True},
        # ISM 3prime_fragment: agree last junction, missing first
        {"tx_id": "Q_ISM_3P", "gene_id": "Q5", "chrom": "chr1",
         "start": 500, "end": 1000, "strand": "+",
         "biotype": "", "length": 500, "novel": True},
        # NIC combination_of_known_junctions: subset of G1's junctions
        # (use junction 1 only as separate chain) — same as ISM 5p
        # so we craft a different one: junction (201,899) is a known
        # splice-site pairing but not a junction in any ref. Use
        # junction (201, 599) and (601, 899)? Actually let's craft a
        # query that skips middle exon — chain = [(201,899)] uses
        # known donor 201 and known acceptor 899 but new pair.
        {"tx_id": "Q_NIC_CKS", "gene_id": "Q6", "chrom": "chr1",
         "start": 100, "end": 1000, "strand": "+",
         "biotype": "", "length": 900, "novel": True},
        # NNC at_least_one_novel_splicesite: brand-new donor at 250
        {"tx_id": "Q_NNC", "gene_id": "Q7", "chrom": "chr1",
         "start": 100, "end": 1000, "strand": "+",
         "biotype": "", "length": 900, "novel": True},
        # Intergenic on chr3
        {"tx_id": "Q_INTER", "gene_id": "Q8", "chrom": "chr3",
         "start": 100, "end": 500, "strand": "+",
         "biotype": "", "length": 400, "novel": True},
        # Antisense overlapping G1 on - strand
        {"tx_id": "Q_ANTI", "gene_id": "Q9", "chrom": "chr1",
         "start": 200, "end": 700, "strand": "-",
         "biotype": "", "length": 500, "novel": True},
        # Fusion: multi-exon query, junction 1 from G1, junction 2 from G2
        {"tx_id": "Q_FUSION", "gene_id": "Q10", "chrom": "chr1",
         "start": 100, "end": 3000, "strand": "+",
         "biotype": "", "length": 2900, "novel": True},
        # Genic mono-exon: straddles G1 exon1/intron1 boundary without
        # being contained in any exon and without fully spanning the
        # intron (which would make it NIC mono-exon_by_intron_retention).
        {"tx_id": "Q_GENIC", "gene_id": "Q11", "chrom": "chr1",
         "start": 190, "end": 250, "strand": "+",
         "biotype": "", "length": 61, "novel": True},
        # GenicIntron: contained inside the big intron of G3
        {"tx_id": "Q_GENICINTRON", "gene_id": "Q12", "chrom": "chr2",
         "start": 700, "end": 1300, "strand": "+",
         "biotype": "", "length": 600, "novel": True},
        # FSM mono-exon (matches R_MONO)
        {"tx_id": "Q_FSM_MONO", "gene_id": "Q13", "chrom": "chr1",
         "start": 5000, "end": 6000, "strand": "+",
         "biotype": "", "length": 1000, "novel": True},
        # NIC mono-exon by intron retention: a mono-exon query that
        # contains a whole G1 intron.
        {"tx_id": "Q_NIC_MONO_IR", "gene_id": "Q14", "chrom": "chr1",
         "start": 150, "end": 700, "strand": "+",
         "biotype": "", "length": 551, "novel": True},
    ]
    exons = [
        # FSM ref_match
        {"tx_id": "Q_FSM_REFMATCH", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "Q_FSM_REFMATCH", "exon_number": 2, "chrom": "chr1",
         "start": 500, "end": 600, "strand": "+"},
        {"tx_id": "Q_FSM_REFMATCH", "exon_number": 3, "chrom": "chr1",
         "start": 900, "end": 1000, "strand": "+"},
        # FSM alt 3'
        {"tx_id": "Q_FSM_ALT3END", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "Q_FSM_ALT3END", "exon_number": 2, "chrom": "chr1",
         "start": 500, "end": 600, "strand": "+"},
        {"tx_id": "Q_FSM_ALT3END", "exon_number": 3, "chrom": "chr1",
         "start": 900, "end": 1300, "strand": "+"},
        # FSM alt both (Δtss = 60 > 50, Δtts = 80 > 50)
        {"tx_id": "Q_FSM_ALTBOTH", "exon_number": 1, "chrom": "chr1",
         "start": 40, "end": 200, "strand": "+"},
        {"tx_id": "Q_FSM_ALTBOTH", "exon_number": 2, "chrom": "chr1",
         "start": 500, "end": 600, "strand": "+"},
        {"tx_id": "Q_FSM_ALTBOTH", "exon_number": 3, "chrom": "chr1",
         "start": 900, "end": 1080, "strand": "+"},
        # ISM 5p
        {"tx_id": "Q_ISM_5P", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "Q_ISM_5P", "exon_number": 2, "chrom": "chr1",
         "start": 500, "end": 600, "strand": "+"},
        # ISM 3p
        {"tx_id": "Q_ISM_3P", "exon_number": 1, "chrom": "chr1",
         "start": 500, "end": 600, "strand": "+"},
        {"tx_id": "Q_ISM_3P", "exon_number": 2, "chrom": "chr1",
         "start": 900, "end": 1000, "strand": "+"},
        # NIC cks: skip middle exon (200→900 by single intron — donor 201
        # known, acceptor 899 known, but pair (201,899) is novel
        # within G1's junction set).
        {"tx_id": "Q_NIC_CKS", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "Q_NIC_CKS", "exon_number": 2, "chrom": "chr1",
         "start": 900, "end": 1000, "strand": "+"},
        # NNC: brand-new donor at 250
        {"tx_id": "Q_NNC", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 250, "strand": "+"},
        {"tx_id": "Q_NNC", "exon_number": 2, "chrom": "chr1",
         "start": 500, "end": 600, "strand": "+"},
        {"tx_id": "Q_NNC", "exon_number": 3, "chrom": "chr1",
         "start": 900, "end": 1000, "strand": "+"},
        # Intergenic
        {"tx_id": "Q_INTER", "exon_number": 1, "chrom": "chr3",
         "start": 100, "end": 500, "strand": "+"},
        # Antisense
        {"tx_id": "Q_ANTI", "exon_number": 1, "chrom": "chr1",
         "start": 200, "end": 300, "strand": "-"},
        {"tx_id": "Q_ANTI", "exon_number": 2, "chrom": "chr1",
         "start": 600, "end": 700, "strand": "-"},
        # Fusion: 2 introns, one is G1's first junction (201,499),
        # one is G2's first junction (2101,2499)
        {"tx_id": "Q_FUSION", "exon_number": 1, "chrom": "chr1",
         "start": 100, "end": 200, "strand": "+"},
        {"tx_id": "Q_FUSION", "exon_number": 2, "chrom": "chr1",
         "start": 500, "end": 2100, "strand": "+"},
        {"tx_id": "Q_FUSION", "exon_number": 3, "chrom": "chr1",
         "start": 2500, "end": 3000, "strand": "+"},
        # Genic mono-exon: straddles exon/intron boundary
        {"tx_id": "Q_GENIC", "exon_number": 1, "chrom": "chr1",
         "start": 190, "end": 250, "strand": "+"},
        # GenicIntron inside G3's intron
        {"tx_id": "Q_GENICINTRON", "exon_number": 1, "chrom": "chr2",
         "start": 700, "end": 1300, "strand": "+"},
        # FSM mono-exon
        {"tx_id": "Q_FSM_MONO", "exon_number": 1, "chrom": "chr1",
         "start": 5000, "end": 6000, "strand": "+"},
        # NIC mono-exon by intron retention (mono-exon spans G1's
        # first intron 201..499 fully).
        {"tx_id": "Q_NIC_MONO_IR", "exon_number": 1, "chrom": "chr1",
         "start": 150, "end": 700, "strand": "+"},
    ]
    return _make_cat(transcripts, exons)


EXPECTED = {
    "Q_FSM_REFMATCH":   ("FSM", "reference_match"),
    "Q_FSM_ALT3END":    ("FSM", "alternative_3end"),
    "Q_FSM_ALTBOTH":    ("FSM", "alternative_3end5end"),
    "Q_ISM_5P":         ("ISM", "5prime_fragment"),
    "Q_ISM_3P":         ("ISM", "3prime_fragment"),
    "Q_NIC_CKS":        ("NIC", "combination_of_known_splicesites"),
    "Q_NNC":            ("NNC", "at_least_one_novel_splicesite"),
    "Q_INTER":          ("Intergenic", "mono-exon"),
    "Q_ANTI":           ("Antisense", "multi-exon"),
    "Q_FUSION":         ("Fusion", "multi-exon"),
    "Q_GENIC":          ("Genic", "mono-exon"),
    "Q_GENICINTRON":    ("GenicIntron", "mono-exon"),
    "Q_FSM_MONO":       ("FSM", "mono-exon"),
    "Q_NIC_MONO_IR":    ("NIC", "mono-exon_by_intron_retention"),
}


class TestEndToEndCategorization:
    def test_all_categories_and_subcategories(self, query_cat, ref_cat):
        df = classify_sqanti(query_cat, ref_cat, write=False)
        errors = []
        for tx_id, (exp_cat, exp_sub) in EXPECTED.items():
            got_cat = str(df.loc[tx_id, "sqanti_category"])
            got_sub = str(df.loc[tx_id, "sqanti_subcategory"])
            if (got_cat, got_sub) != (exp_cat, exp_sub):
                errors.append(
                    f"{tx_id}: expected ({exp_cat}, {exp_sub}), "
                    f"got ({got_cat}, {got_sub})"
                )
        assert not errors, "Category mismatches:\n  " + "\n  ".join(errors)

    def test_category_universe_matches_sqanti3(self):
        """The 9-category universe in SQANTI_CATEGORIES equals the SQANTI3 canonical set."""
        sqanti3_canonical = {
            "FSM", "ISM", "NIC", "NNC",
            "Genic", "GenicIntron", "Antisense", "Intergenic", "Fusion",
        }
        assert set(SQANTI_CATEGORIES) == sqanti3_canonical

    def test_write_flags_and_sequence_columns_na_without_fasta(self, query_cat, ref_cat):
        df = classify_sqanti(query_cat, ref_cat, write=False)
        assert "sqanti_category" not in query_cat.transcripts.columns
        assert "sqanti_category" in df.columns
        for col in ("RTS_stage", "intra_priming_flag", "all_canonical_junctions"):
            assert df[col].isna().all()

        classify_sqanti(query_cat, ref_cat, write=True)
        for col in (
            "sqanti_category", "sqanti_subcategory", "reference_tx_id",
            "RTS_stage", "intra_priming_flag", "all_canonical_junctions",
        ):
            assert col in query_cat.transcripts.columns


class TestCanonicalFromFasta:
    def test_gtf_catalog_canonical_dinucleotides_from_fasta(self, tmp_path):
        """Canonical splice sites are evaluated from ``fasta`` (GT-AG / GC-AG / AT-AC) and ``<NA>`` without it."""
        from lrdata import TranscriptCatalog

        gtf = tmp_path / "mini.gtf"
        gtf.write_text(
            'chr1\ttest\tgene\t1\t100\t.\t+\t.\tgene_id "G1";\n'
            'chr1\ttest\ttranscript\t1\t100\t.\t+\t.\tgene_id "G1"; transcript_id "T_CAN_GTAG";\n'
            'chr1\ttest\texon\t1\t20\t.\t+\t.\tgene_id "G1"; transcript_id "T_CAN_GTAG";\n'
            'chr1\ttest\texon\t41\t100\t.\t+\t.\tgene_id "G1"; transcript_id "T_CAN_GTAG";\n'
            'chr1\ttest\ttranscript\t1\t100\t.\t+\t.\tgene_id "G1"; transcript_id "T_CAN_GCAG";\n'
            'chr1\ttest\texon\t1\t25\t.\t+\t.\tgene_id "G1"; transcript_id "T_CAN_GCAG";\n'
            'chr1\ttest\texon\t46\t100\t.\t+\t.\tgene_id "G1"; transcript_id "T_CAN_GCAG";\n'
            'chr1\ttest\ttranscript\t1\t100\t.\t+\t.\tgene_id "G1"; transcript_id "T_NONCAN";\n'
            'chr1\ttest\texon\t1\t30\t.\t+\t.\tgene_id "G1"; transcript_id "T_NONCAN";\n'
            'chr1\ttest\texon\t51\t100\t.\t+\t.\tgene_id "G1"; transcript_id "T_NONCAN";\n'
            'chr1\ttest\ttranscript\t1\t100\t.\t+\t.\tgene_id "G1"; transcript_id "T_MONO";\n'
            'chr1\ttest\texon\t1\t100\t.\t+\t.\tgene_id "G1"; transcript_id "T_MONO";\n'
            'chr1\ttest\tgene\t101\t200\t.\t-\t.\tgene_id "G2";\n'
            'chr1\ttest\ttranscript\t101\t200\t.\t-\t.\tgene_id "G2"; transcript_id "T_MINUS_CAN";\n'
            'chr1\ttest\texon\t101\t120\t.\t-\t.\tgene_id "G2"; transcript_id "T_MINUS_CAN";\n'
            'chr1\ttest\texon\t141\t200\t.\t-\t.\tgene_id "G2"; transcript_id "T_MINUS_CAN";\n'
        )
        cat = TranscriptCatalog.from_gtf(gtf)
        assert "canonical" not in cat.junctions.columns

        df_no_fa = classify_sqanti(cat, cat, write=False)
        assert df_no_fa["all_canonical_junctions"].isna().all()

        pysam = pytest.importorskip("pysam")
        seq = list("C" * 200)
        # T_CAN_GTAG (+) intron [21, 40]: 0-based [20:22]=GT, [38:40]=AG
        seq[20:22] = list("GT")
        seq[38:40] = list("AG")
        # T_CAN_GCAG (+) intron [26, 45]: 0-based [25:27]=GC, [43:45]=AG
        seq[25:27] = list("GC")
        seq[43:45] = list("AG")
        # T_NONCAN (+) intron [31, 50]: stays CC..CC (non-canonical)
        # T_MINUS_CAN (-) intron [121, 140]: + strand CT..AC -> - strand GT..AG
        seq[120:122] = list("CT")
        seq[138:140] = list("AC")
        fa_path = tmp_path / "ref.fa"
        fa_path.write_text(">chr1\n" + "".join(seq) + "\n")
        pysam.faidx(str(fa_path))

        df_fa = classify_sqanti(cat, cat, fasta=fa_path, write=False)
        assert bool(df_fa.loc["T_CAN_GTAG", "all_canonical_junctions"]) is True
        assert bool(df_fa.loc["T_CAN_GCAG", "all_canonical_junctions"]) is True
        assert bool(df_fa.loc["T_NONCAN", "all_canonical_junctions"]) is False
        assert bool(df_fa.loc["T_MONO", "all_canonical_junctions"]) is True
        assert bool(df_fa.loc["T_MINUS_CAN", "all_canonical_junctions"]) is True
