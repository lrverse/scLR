"""Targeted regression tests for Stage 4 (sclr.tl Wave B) audit fixes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog, read_h5lr, read_zarr, write_h5lr, write_zarr

import sclr
from sclr import tl
from sclr._fasta import reverse_complement, slice_1b
from sclr._stats._usage import dominant_fraction
from sclr.tl.wnn import _spectral_embedding


def _add_mudata_hazards(ld: LongData) -> LongData:
    """Attach int64 obsm and sparse obsp that crash raw mudata 0.3.10 ldata.copy()."""
    ld.obsm["int_coords"] = np.arange(ld.n_obs * 2, dtype=np.int64).reshape(ld.n_obs, 2)
    ld.obsp["sparse_graph"] = sp.eye(ld.n_obs, format="csr", dtype=np.float32)
    return ld


def _mini_catalog(transcripts, exons, *, junctions=None, cds=None) -> TranscriptCatalog:
    tx_df = pd.DataFrame(transcripts).set_index("tx_id")
    ex_df = pd.DataFrame(exons)
    gene_rows = []
    for gid, grp in tx_df.groupby("gene_id", sort=False):
        gene_rows.append(
            {
                "gene_id": gid,
                "chrom": grp["chrom"].iloc[0],
                "start": int(grp["start"].min()),
                "end": int(grp["end"].max()),
                "strand": grp["strand"].iloc[0],
                "biotype": "",
                "name": gid,
            }
        )
    genes_df = pd.DataFrame(gene_rows).set_index("gene_id")
    if junctions is None:
        j_rows = []
        for tx_id, grp in ex_df.groupby("tx_id", sort=False):
            sub = grp.sort_values("start")
            s = sub["start"].astype(int).tolist()
            e = sub["end"].astype(int).tolist()
            ch = str(tx_df.loc[tx_id, "chrom"])
            st = str(tx_df.loc[tx_id, "strand"])
            for i in range(len(s) - 1):
                d, a = e[i] + 1, s[i + 1] - 1
                j_rows.append(
                    {
                        "jid": f"{ch}:{d}-{a}:{st}",
                        "chrom": ch, "start": d, "end": a, "strand": st,
                        "motif": "GT-AG", "canonical": True, "novel": False,
                        "gene_id": tx_df.loc[tx_id, "gene_id"],
                        "gene_ids_all": [tx_df.loc[tx_id, "gene_id"]],
                        "donor_site": d, "acceptor_site": a,
                    }
                )
        junc_df = (
            pd.DataFrame(j_rows).drop_duplicates(subset="jid").set_index("jid")
            if j_rows
            else pd.DataFrame(
                columns=[
                    "chrom", "start", "end", "strand", "motif", "canonical",
                    "novel", "gene_id", "gene_ids_all", "donor_site", "acceptor_site",
                ]
            )
        )
    else:
        junc_df = junctions
    return TranscriptCatalog(
        genes=genes_df,
        transcripts=tx_df,
        exons=ex_df,
        junctions=junc_df,
        tx2junctions=sp.csr_matrix((len(tx_df), len(junc_df)), dtype=bool),
        cds=pd.DataFrame(cds) if cds is not None else None,
    )


def _write_fa(tmp_path, chrom_seq: str, name: str = "chr1"):
    pysam = pytest.importorskip("pysam")
    p = tmp_path / f"{name}.fa"
    p.write_text(f">{name}\n{chrom_seq}\n")
    pysam.faidx(str(p))
    return p


# ---------------------------------------------------------------------------
# 1. _fasta helpers
# ---------------------------------------------------------------------------


def test_fasta_iupac_and_slice_1b():
    assert reverse_complement("ACGTURYSWKMBDHVN") == "NBDHVKMWSRYAACGT"
    assert slice_1b("ACGTACGT", 1, 4) == "ACGT"
    assert slice_1b("ACGTACGT", 0, 4) is None
    assert slice_1b("ACGTACGT", 5, 9) is None


# ---------------------------------------------------------------------------
# 2. SQANTI3 parity & edge cases
# ---------------------------------------------------------------------------


def test_sqanti_ism_extended_utr_closest_ref_and_categories(tmp_path):
    ref = _mini_catalog(
        transcripts=[
            {"tx_id": "R1_SHORT", "gene_id": "G1", "chrom": "chr1", "start": 100, "end": 1000, "strand": "+", "biotype": "", "length": 300, "novel": False},
            {"tx_id": "R1_LONG", "gene_id": "G1", "chrom": "chr1", "start": 40, "end": 1000, "strand": "+", "biotype": "", "length": 360, "novel": False},
            {"tx_id": "R2", "gene_id": "G2", "chrom": "chr1", "start": 2000, "end": 3000, "strand": "+", "biotype": "", "length": 300, "novel": False},
            {"tx_id": "R_MONO", "gene_id": "G_MONO", "chrom": "chr1", "start": 5000, "end": 6000, "strand": "+", "biotype": "", "length": 1001, "novel": False},
            {"tx_id": "R_BIG_INT", "gene_id": "G3", "chrom": "chr2", "start": 100, "end": 4000, "strand": "+", "biotype": "", "length": 200, "novel": False},
        ],
        exons=[
            {"tx_id": "R1_SHORT", "exon_number": 1, "start": 100, "end": 200},
            {"tx_id": "R1_SHORT", "exon_number": 2, "start": 500, "end": 600},
            {"tx_id": "R1_SHORT", "exon_number": 3, "start": 900, "end": 1000},
            {"tx_id": "R1_LONG", "exon_number": 1, "start": 40, "end": 200},
            {"tx_id": "R1_LONG", "exon_number": 2, "start": 500, "end": 600},
            {"tx_id": "R1_LONG", "exon_number": 3, "start": 900, "end": 1000},
            {"tx_id": "R2", "exon_number": 1, "start": 2000, "end": 2100},
            {"tx_id": "R2", "exon_number": 2, "start": 2500, "end": 2600},
            {"tx_id": "R2", "exon_number": 3, "start": 2900, "end": 3000},
            {"tx_id": "R_MONO", "exon_number": 1, "start": 5000, "end": 6000},
            {"tx_id": "R_BIG_INT", "exon_number": 1, "start": 100, "end": 200},
            {"tx_id": "R_BIG_INT", "exon_number": 2, "start": 3900, "end": 4000},
        ],
    )
    # Custom non-standard junction IDs and nullable boolean with NA.
    custom_j = pd.DataFrame(
        [
            {"jid": "J_G1_1", "chrom": "chr1", "start": 201, "end": 499, "strand": "+", "motif": "GT-AG", "canonical": True, "novel": False, "gene_id": "G1", "gene_ids_all": ["G1"], "donor_site": 201, "acceptor_site": 499},
            {"jid": "J_BRIDGE", "chrom": "chr1", "start": 601, "end": 2049, "strand": "+", "motif": "GT-AG", "canonical": pd.NA, "novel": True, "gene_id": "G1", "gene_ids_all": ["G1"], "donor_site": 601, "acceptor_site": 2049},
            {"jid": "J_G2_1", "chrom": "chr1", "start": 2101, "end": 2499, "strand": "+", "motif": "GT-AG", "canonical": True, "novel": False, "gene_id": "G2", "gene_ids_all": ["G2"], "donor_site": 2101, "acceptor_site": 2499},
            {"jid": "J_G3_INT", "chrom": "chr2", "start": 1101, "end": 1499, "strand": "+", "motif": "GT-AG", "canonical": True, "novel": True, "gene_id": "G3", "gene_ids_all": ["G3"], "donor_site": 1101, "acceptor_site": 1499},
            {"jid": "J_MONO_OV", "chrom": "chr1", "start": 5201, "end": 5499, "strand": "+", "motif": "GT-AG", "canonical": True, "novel": True, "gene_id": "G_MONO", "gene_ids_all": ["G_MONO"], "donor_site": 5201, "acceptor_site": 5499},
        ]
    ).set_index("jid")
    custom_j["canonical"] = custom_j["canonical"].astype("boolean")

    query = _mini_catalog(
        transcripts=[
            # Extended 5' UTR ISM: tx_start=35 < R1_LONG(40) < R1_SHORT(100); must still be ISM & pick R1_LONG!
            {"tx_id": "Q_ISM_EXT", "gene_id": "QG1", "chrom": "chr1", "start": 35, "end": 600, "strand": "+", "biotype": "", "length": 266, "novel": True},
            # Spliced fusion with inter-gene bridge junction (len(hits)==0 for bridge!)
            {"tx_id": "Q_SPLICED_FUSION", "gene_id": "QG2", "chrom": "chr1", "start": 100, "end": 2600, "strand": "+", "biotype": "", "length": 400, "novel": True},
            # Multi-exon transcript strictly inside G3's intron -> GenicIntron (multi-exon), NOT NNC!
            {"tx_id": "Q_MULTI_INTRON", "gene_id": "QG3", "chrom": "chr2", "start": 1000, "end": 1600, "strand": "+", "biotype": "", "length": 200, "novel": True},
            # Multi-exon transcript overlapping mono-exon R_MONO -> Genic (multi-exon), NOT NNC!
            {"tx_id": "Q_MULTI_MONO", "gene_id": "QG4", "chrom": "chr1", "start": 5100, "end": 5600, "strand": "+", "biotype": "", "length": 200, "novel": True},
            # Mono-exon transcript inside opposite-strand intron of G3 -> GenicIntron (mono-exon), NOT Antisense!
            {"tx_id": "Q_OPP_INTRON_MONO", "gene_id": "QG5", "chrom": "chr2", "start": 1000, "end": 1500, "strand": "-", "biotype": "", "length": 501, "novel": True},
            # Unstranded mono-exon for FASTA NA check
            {"tx_id": "Q_UNSTRANDED", "gene_id": "QG6", "chrom": "chr1", "start": 7000, "end": 7200, "strand": ".", "biotype": "", "length": 201, "novel": True},
        ],
        exons=[
            {"tx_id": "Q_ISM_EXT", "exon_number": 1, "start": 35, "end": 200},
            {"tx_id": "Q_ISM_EXT", "exon_number": 2, "start": 500, "end": 600},
            {"tx_id": "Q_SPLICED_FUSION", "exon_number": 1, "start": 100, "end": 200},
            {"tx_id": "Q_SPLICED_FUSION", "exon_number": 2, "start": 500, "end": 600},
            {"tx_id": "Q_SPLICED_FUSION", "exon_number": 3, "start": 2050, "end": 2100},
            {"tx_id": "Q_SPLICED_FUSION", "exon_number": 4, "start": 2500, "end": 2600},
            {"tx_id": "Q_MULTI_INTRON", "exon_number": 1, "start": 1000, "end": 1100},
            {"tx_id": "Q_MULTI_INTRON", "exon_number": 2, "start": 1500, "end": 1600},
            {"tx_id": "Q_MULTI_MONO", "exon_number": 1, "start": 5100, "end": 5200},
            {"tx_id": "Q_MULTI_MONO", "exon_number": 2, "start": 5500, "end": 5600},
            {"tx_id": "Q_OPP_INTRON_MONO", "exon_number": 1, "start": 1000, "end": 1500},
            {"tx_id": "Q_UNSTRANDED", "exon_number": 1, "start": 7000, "end": 7200},
        ],
        junctions=custom_j,
    )
    # Fix exon 3 start to 2100 -> intron is (601, 2099), matches J_BRIDGE!
    fa_path = tmp_path / "ref.fa"
    pysam = pytest.importorskip("pysam")
    fa_path.write_text(">chr1\n" + "C" * 8000 + "\n>chr2\n" + "G" * 5000 + "\n")
    pysam.faidx(str(fa_path))

    df = tl.classify_sqanti(query, ref, fasta=fa_path, write=False)
    assert df.loc["Q_ISM_EXT", "sqanti_category"] == "ISM"
    assert df.loc["Q_ISM_EXT", "sqanti_subcategory"] == "5prime_fragment"
    assert df.loc["Q_ISM_EXT", "reference_tx_id"] == "R1_LONG"
    assert bool(df.loc["Q_ISM_EXT", "all_canonical_junctions"]) is True  # matched custom jid J_G1_1!

    assert df.loc["Q_SPLICED_FUSION", "sqanti_category"] == "Fusion"
    assert df.loc["Q_SPLICED_FUSION", "reference_tx_id"] == "G1,G2"
    assert bool(df.loc["Q_SPLICED_FUSION", "all_canonical_junctions"]) is False  # J_BRIDGE canonical is NA

    assert (df.loc["Q_MULTI_INTRON", "sqanti_category"], df.loc["Q_MULTI_INTRON", "sqanti_subcategory"]) == ("GenicIntron", "multi-exon")
    assert (df.loc["Q_MULTI_MONO", "sqanti_category"], df.loc["Q_MULTI_MONO", "sqanti_subcategory"]) == ("Genic", "multi-exon")
    assert (df.loc["Q_OPP_INTRON_MONO", "sqanti_category"], df.loc["Q_OPP_INTRON_MONO", "sqanti_subcategory"]) == ("GenicIntron", "mono-exon")
    assert pd.isna(df.loc["Q_UNSTRANDED", "RTS_stage"])
    assert pd.isna(df.loc["Q_UNSTRANDED", "intra_priming_flag"])


# ---------------------------------------------------------------------------
# 3. SpliceAI exonic boundary offset & site deduplication
# ---------------------------------------------------------------------------


def test_spliceai_centers_on_exonic_boundary_and_deduplicates(tmp_path, monkeypatch):
    from sclr.tl import junction_motif as jm

    chrom = ["A"] * 20_000
    # + strand intron [7001, 8999]: exonic donor = 7000 ('C'), intronic GT = 7001..7002;
    # intronic AG = 8998..8999, exonic acceptor = 9000 ('T').
    chrom[6999] = "C"
    chrom[7000] = "G"
    chrom[7001] = "T"
    chrom[8997] = "A"
    chrom[8998] = "G"
    chrom[8999] = "T"

    # - strand intron [12001, 13999]:
    # exonic donor = 14000 (RC='C' -> genomic 'G'), intronic GT = RC(13998..13999) = genomic 'AC'
    chrom[13999] = "G"
    chrom[13998] = "C"
    chrom[13997] = "A"
    # exonic acceptor = 12000 (RC='T' -> genomic 'A'), intronic AG = RC(12001..12002) = genomic 'CT'
    chrom[11999] = "A"
    chrom[12000] = "C"
    chrom[12001] = "T"
    fa = _write_fa(tmp_path, "".join(chrom))

    # Two + junctions share donor 7001 (should be deduplicated into 1 model call for donor!)
    juncs = pd.DataFrame(
        [
            {"chrom": "chr1", "start": 7001, "end": 8999, "strand": "+", "motif": "GT-AG", "canonical": True, "novel": False, "gene_id": "G1", "gene_ids_all": ["G1"], "donor_site": 7001, "acceptor_site": 8999},
            {"chrom": "chr1", "start": 7001, "end": 9500, "strand": "+", "motif": "GT-AG", "canonical": True, "novel": False, "gene_id": "G1", "gene_ids_all": ["G1"], "donor_site": 7001, "acceptor_site": 9500},
            {"chrom": "chr1", "start": 12001, "end": 13999, "strand": "-", "motif": "GT-AG", "canonical": True, "novel": False, "gene_id": "G2", "gene_ids_all": ["G2"], "donor_site": 13999, "acceptor_site": 12001},
        ],
        index=pd.Index(["J1", "J2", "J3"], name="junction_id"),
    )
    cat = _mini_catalog(
        transcripts=[{"tx_id": "T1", "gene_id": "G1", "chrom": "chr1", "start": 6900, "end": 9600, "strand": "+"}],
        exons=[{"tx_id": "T1", "exon_number": 1, "start": 6900, "end": 7000}, {"tx_id": "T1", "exon_number": 2, "start": 9000, "end": 9600}],
        junctions=juncs,
    )

    seen_windows = []

    class FakeModel:
        def predict_on_batch(self, x):
            # Channel 2 (donor) = 0.99 iff center=C and +1,+2 = G,T;
            # Channel 1 (acceptor) = 0.88 iff center=T and -2,-1 = A,G.
            out = np.zeros((x.shape[0], 1, 3), dtype=np.float32)
            for b in range(x.shape[0]):
                seen_windows.append(x[b, 4998:5003].copy())
                c = np.argmax(x[b, 5000])  # A=0, C=1, G=2, T=3
                p1, p2 = np.argmax(x[b, 5001]), np.argmax(x[b, 5002])
                m2, m1 = np.argmax(x[b, 4998]), np.argmax(x[b, 4999])
                if c == 1 and p1 == 2 and p2 == 3:
                    out[b, 0, 2] = 0.99
                if c == 3 and m2 == 0 and m1 == 2:
                    out[b, 0, 1] = 0.88
            return out

    monkeypatch.setattr(jm, "_import_spliceai_models", lambda n: [FakeModel()])
    try:
        df = tl.score_motifs(cat, fa, method="spliceai", write=False, spliceai_n_jobs_models=1)
    finally:
        jm._warn_spliceai_license.cache_clear()
    # 5 unique sites (donor 7000 shared by J1/J2, acc 9000, acc 9501, donor 14000, acc 12000), not 6!
    assert len(seen_windows) == 5
    assert df.loc["J1", "spliceai_donor"] == pytest.approx(0.99)
    assert df.loc["J2", "spliceai_donor"] == pytest.approx(0.99)
    assert df.loc["J1", "spliceai_acceptor"] == pytest.approx(0.88)
    assert df.loc["J3", "spliceai_donor"] == pytest.approx(0.99)
    assert df.loc["J3", "spliceai_acceptor"] == pytest.approx(0.88)

    with pytest.raises(ValueError, match="spliceai_n_jobs_models"):
        tl.score_motifs(cat, fa, method="spliceai", spliceai_n_jobs_models=0)
    with pytest.raises(ValueError, match="spliceai_batch_size"):
        tl.score_motifs(cat, fa, method="spliceai", spliceai_batch_size=0)


# ---------------------------------------------------------------------------
# 4. FLAIR productivity NST (Non-Stop, including splice-split stop on +/-)
# ---------------------------------------------------------------------------


def test_productivity_flair_nonstop_and_split_stop(tmp_path):
    chrom = ["A"] * 600
    # TX_NON_ATG_PRO (+): exon1 [10, 40], CDS [10, 30] starting with CTG (non-ATG!) followed by TAA at 31..33 -> PRO!
    chrom[9:12] = list("CTG")
    chrom[30:33] = list("TAA")
    # TX_NONSTOP_TRUNC (+): exon1 [100, 120], CDS [100, 120] -> 0 bases left after CDS -> NST!
    # TX_NONSTOP_CODON (+): exon1 [150, 180], CDS [150, 170] followed by AAA -> NST!
    # TX_SPLIT_PLUS (+): exon1 [200, 210], exon2 [250, 270], CDS ends at 209 -> stop = [210] + [250, 251] = T + GA = TGA -> PRO!
    chrom[209] = "T"
    chrom[249] = "G"
    chrom[250] = "A"
    # TX_SPLIT_MINUS (-): exon1 [300, 320], exon2 [400, 420], CDS ends (3' mRNA = genomic min) at 401 ->
    # stop = RC(400) + RC(319..320) = RC('A')='T' + RC('TC')='GA' = TGA -> PRO!
    chrom[399] = "A"  # RC = T
    chrom[319] = "C"  # genomic 320, RC = G
    chrom[318] = "T"  # genomic 319, RC = A -> RC(319..320) = GA -> stop = TGA!
    fa = _write_fa(tmp_path, "".join(chrom))

    cat = _mini_catalog(
        transcripts=[
            {"tx_id": "TX_NON_ATG_PRO", "gene_id": "G1", "chrom": "chr1", "start": 10, "end": 40, "strand": "+"},
            {"tx_id": "TX_NONSTOP_TRUNC", "gene_id": "G2", "chrom": "chr1", "start": 100, "end": 120, "strand": "+"},
            {"tx_id": "TX_NONSTOP_CODON", "gene_id": "G3", "chrom": "chr1", "start": 150, "end": 180, "strand": "+"},
            {"tx_id": "TX_SPLIT_PLUS", "gene_id": "G4", "chrom": "chr1", "start": 200, "end": 270, "strand": "+"},
            {"tx_id": "TX_SPLIT_MINUS", "gene_id": "G5", "chrom": "chr1", "start": 300, "end": 420, "strand": "-"},
        ],
        exons=[
            {"tx_id": "TX_NON_ATG_PRO", "exon_number": 1, "start": 10, "end": 40},
            {"tx_id": "TX_NONSTOP_TRUNC", "exon_number": 1, "start": 100, "end": 120},
            {"tx_id": "TX_NONSTOP_CODON", "exon_number": 1, "start": 150, "end": 180},
            {"tx_id": "TX_SPLIT_PLUS", "exon_number": 1, "start": 200, "end": 210},
            {"tx_id": "TX_SPLIT_PLUS", "exon_number": 2, "start": 250, "end": 270},
            {"tx_id": "TX_SPLIT_MINUS", "exon_number": 1, "start": 300, "end": 320},
            {"tx_id": "TX_SPLIT_MINUS", "exon_number": 2, "start": 400, "end": 420},
        ],
        cds=[
            {"tx_id": "TX_NON_ATG_PRO", "start": 10, "end": 30},
            {"tx_id": "TX_NONSTOP_TRUNC", "start": 100, "end": 120},
            {"tx_id": "TX_NONSTOP_CODON", "start": 150, "end": 170},
            {"tx_id": "TX_SPLIT_PLUS", "start": 200, "end": 209},
            {"tx_id": "TX_SPLIT_MINUS", "start": 401, "end": 420},
        ],
    )
    res = tl.predict_productivity(cat, fasta=fa, write=False)
    assert res["TX_NON_ATG_PRO"] == "PRO"
    assert res["TX_NONSTOP_TRUNC"] == "NST"
    assert res["TX_NONSTOP_CODON"] == "NST"
    assert res["TX_SPLIT_PLUS"] == "PRO"
    assert res["TX_SPLIT_MINUS"] == "PRO"


# ---------------------------------------------------------------------------
# 5. _stats/_usage duplicate genes + rbp_association safe_copy & chunking
# ---------------------------------------------------------------------------


def test_dominant_fraction_and_rbp_association_dedup_and_safe_copy():
    cells = [f"c{i}" for i in range(24)]
    rng = np.random.default_rng(1)
    tx_x = sp.csr_matrix(
        np.column_stack([
            rng.integers(1, 10, size=24),
            rng.integers(1, 10, size=24),
            rng.integers(1, 10, size=24),
            rng.integers(1, 10, size=24),
        ]).astype(np.float32)
    )
    tx_ad = AnnData(
        X=tx_x,
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame({"gene_id": ["G1", "G1", "G2", "G2"]}, index=["t1", "t2", "t3", "t4"]),
    )
    groups = {"G1": np.array([0, 1]), "G2": np.array([2, 3])}
    _, df_unique = dominant_fraction(tx_ad, counts_layer=None, gene_groups=groups, genes=["G1", "G2"])
    _, df_dup = dominant_fraction(tx_ad, counts_layer=None, gene_groups=groups, genes=["G1", "G1", "G2"])
    assert list(df_dup.columns) == ["G1", "G2"]
    pd.testing.assert_frame_equal(df_dup, df_unique)

    # rbp_association without mod["gene"] (using gene_sr) + safe_copy with int64 obsm
    sr_ad = AnnData(
        X=sp.csr_matrix(rng.poisson(5, size=(24, 2)).astype(np.float32)),
        obs=pd.DataFrame({"grp": ["A"] * 12 + ["B"] * 12}, index=cells),
        var=pd.DataFrame(index=["RBFOX1", "PTBP1"]),
    )
    ld = _add_mudata_hazards(LongData({"gene_sr": sr_ad, "transcript": tx_ad}))
    out = tl.rbp_association(
        ld,
        target="feature",
        target_features=pd.Index(["G1", "G1", "G2"]),
        expression_modality="gene_sr",
        rbp_list=["RBFOX1", "PTBP1"],
        groupby="grp",
        min_cells_per_group=6,
        copy=True,
    )
    assert out is not None
    assert "rbp_association" in out.uns
    assert "rbp_association" not in ld.uns
    assert set(out.uns["rbp_association"]["tables"]["per_target_rbp"]["target_id"]) == {"G1", "G2"}

    with pytest.raises(ValueError, match="bare string"):
        tl.rbp_association(ld, target="feature", target_features="G1", expression_modality="gene_sr", rbp_list=["RBFOX1"])


# ---------------------------------------------------------------------------
# 6. WNN: spectral edge cases, sparse obsm, safe_copy
# ---------------------------------------------------------------------------


def test_wnn_spectral_small_disconnected_sparse_obsm_and_safe_copy():
    # Small graph n=3, n_components=1 (previously crashed eigsh!)
    g3 = sp.csr_matrix(np.array([[1.0, 0.8, 0.1], [0.8, 1.0, 0.1], [0.1, 0.1, 1.0]], dtype=np.float64))
    emb3 = _spectral_embedding(g3, n_components=1, random_state=0)
    assert emb3.shape == (3, 1)
    assert np.isfinite(emb3).all()

    # Disconnected 2-component graph: D^{-1/2} recovery yields piecewise-constant Fiedler vector
    b1 = np.ones((6, 6)) - np.eye(6)
    b2 = np.ones((6, 6)) - np.eye(6)
    g_disc = sp.block_diag([b1, b2], format="csr")
    emb_d = _spectral_embedding(g_disc, n_components=2, random_state=0)
    assert np.allclose(emb_d[:6, 0], emb_d[0, 0], atol=1e-5)
    assert np.allclose(emb_d[6:, 0], emb_d[6, 0], atol=1e-5)
    assert abs(emb_d[0, 0] - emb_d[6, 0]) > 1e-2

    # Sparse obsm + safe_copy with int64 obsm/sparse obsp
    rng = np.random.default_rng(0)
    cells = [f"c{i}" for i in range(30)]
    g_ad = AnnData(X=sp.csr_matrix(rng.poisson(3, (30, 8)).astype(np.float32)), obs=pd.DataFrame(index=cells))
    s_ad = AnnData(X=sp.csr_matrix(rng.poisson(3, (30, 8)).astype(np.float32)), obs=pd.DataFrame(index=cells))
    g_ad.obsm["X_pca"] = sp.csr_matrix(rng.normal(size=(30, 6)).astype(np.float32))
    s_ad.obsm["X_pca"] = rng.normal(size=(30, 6)).astype(np.float32)
    ld = _add_mudata_hazards(LongData({"gene": g_ad, "gene_sr": s_ad}))
    out = tl.wnn(
        ld, modalities=["gene", "gene_sr"], n_components=4,
        n_neighbors=5, n_neighbors_inner=12, n_neighbors_bw=5, copy=True,
    )
    assert out is not None
    assert out.obsm["wnn"].shape == (30, 4)
    assert "wnn" not in ld.obsm

    with pytest.raises(ValueError, match="not a string"):
        tl.wnn(ld, modalities="gene")
    with pytest.raises(ValueError, match="collides"):
        tl.wnn(ld, modalities=["gene", "gene_sr"], key_added="gene")


# ---------------------------------------------------------------------------
# 7. joint_embedding: sparse LinearOperator parity, MOFA shared var_names, alignment
# ---------------------------------------------------------------------------


def test_joint_embedding_sparse_parity_alignment_and_mofa_shared_var_names():
    import scanpy as sc

    rng = np.random.default_rng(7)
    n_cells = 50
    cells = [f"c{i}" for i in range(n_cells)]
    shared_genes = [f"GENE_{i}" for i in range(15)]

    Z = rng.normal(size=(n_cells, 3))
    Xg = np.maximum(0.0, Z @ rng.normal(size=(15, 3)).T + 2.0).astype(np.float32)
    Xs = np.maximum(0.0, Z @ rng.normal(size=(15, 3)).T + 2.0).astype(np.float32)
    # Introduce a zero-variance column in sparse matrix
    Xg[:, 0] = 0.0

    ld = _add_mudata_hazards(
        LongData(
            {
                "gene": AnnData(X=sp.csr_matrix(Xg), obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=shared_genes)),
                "gene_sr": AnnData(X=sp.csr_matrix(Xs), obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=shared_genes)),
            }
        )
    )
    out = tl.joint_embedding(ld, modalities=["gene", "gene_sr"], method="concat_pca", n_components=5, copy=True)
    assert out is not None
    assert "X_joint" not in ld.obsm
    # Must not alias obsm between ldata and mod["gene"]
    assert out.obsm["X_joint"] is not out.mod["gene"].obsm["X_joint"]

    # Compare LinearOperator + svds against exact dense z-score + sc.tl.pca (up to column sign)
    def _ref_z(A):
        mu = A.mean(axis=0)
        sd = A.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        return ((A - mu) / sd).astype(np.float32)

    ref_pca = np.asarray(sc.tl.pca(np.hstack([_ref_z(Xg), _ref_z(Xs)]), n_comps=5), dtype=np.float32)
    got_pca = out.obsm["X_joint"]
    for col in range(5):
        diff_pos = np.max(np.abs(got_pca[:, col] - ref_pca[:, col]))
        diff_neg = np.max(np.abs(got_pca[:, col] + ref_pca[:, col]))
        assert min(diff_pos, diff_neg) < 5e-4

    # Misaligned modality fails fast without mutating
    perm = np.arange(n_cells)[::-1]
    dict.__setitem__(ld.mod, "gene_sr", ld.mod["gene_sr"][perm].copy())
    with pytest.raises(ValueError, match="obs_names does not match"):
        tl.joint_embedding(ld, modalities=["gene", "gene_sr"], method="concat_pca", n_components=4)

    # MOFA with identical var_names across gene and gene_sr must succeed (no AssertionError!)
    pytest.importorskip("mofapy2")
    dict.__setitem__(ld.mod, "gene_sr", ld.mod["gene_sr"][perm].copy())  # restore order
    tl.joint_embedding(ld, modalities=["gene", "gene_sr"], method="mofa", n_components=4)
    assert ld.obsm["X_joint"].shape[0] == n_cells


# ---------------------------------------------------------------------------
# 8. velocity & cluster_by_splicing fail-fast + edge cases
# ---------------------------------------------------------------------------


def test_velocity_fail_fast_no_mutation_and_custom_vkey():
    pytest.importorskip("scvelo")
    import scanpy as sc

    rng = np.random.default_rng(11)
    n_cells, n_genes = 60, 20
    cells = [f"c{i}" for i in range(n_cells)]
    spliced = sp.csr_matrix(rng.poisson(15, (n_cells, n_genes)).astype(np.float32))
    unspliced = sp.csr_matrix(rng.poisson(5, (n_cells, n_genes)).astype(np.float32))
    g_ad = AnnData(
        X=spliced.copy(),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(index=[f"G{i}" for i in range(n_genes)]),
        layers={"spliced": spliced.copy(), "unspliced": unspliced.copy()},
    )
    sc.pp.normalize_total(g_ad, target_sum=1e4)
    sc.pp.log1p(g_ad)
    sc.tl.pca(g_ad, n_comps=8)
    sc.pp.neighbors(g_ad, n_neighbors=10)
    ld = _add_mudata_hazards(LongData({"gene": g_ad}))

    # Invalid mode must NOT mutate layers ("Ms"/"Mu") or normalize spliced/unspliced!
    with pytest.raises(ValueError, match=r"[Mm]ode"):
        tl.gene_velocity(ld, mode="bogus", n_neighbors=10, n_pcs=8)
    assert "Ms" not in ld.mod["gene"].layers
    assert "Mu" not in ld.mod["gene"].layers

    # NaN in layer fails fast
    ld_nan = sclr.pp._mudata_utils.safe_copy(ld)
    bad = ld_nan.mod["gene"].layers["unspliced"].toarray()
    bad[0, 0] = np.nan
    ld_nan.mod["gene"].layers["unspliced"] = bad
    with pytest.raises(ValueError, match="non-finite"):
        tl.gene_velocity(ld_nan, n_neighbors=10, n_pcs=8)

    # Custom vkey forwarded to velocity_graph without silently running default 'velocity'
    out = tl.gene_velocity(ld, mode="steady_state", n_neighbors=10, n_pcs=8, vkey="vel_alt", copy=True)
    assert out is not None
    assert "vel_alt" in out.mod["gene"].layers
    assert "vel_alt_graph" in out.mod["gene"].uns
    assert "velocity" not in out.mod["gene"].layers


def test_cluster_by_splicing_fail_fast_sparse_and_1d():
    cells = [f"c{i}" for i in range(12)]
    psi = np.column_stack([np.linspace(0.0, 1.0, 12)]).astype(np.float32)
    ev = AnnData(
        X=sp.csr_matrix(psi),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(index=["e0"]),
        layers={"psi_imputed": sp.csr_matrix(psi)},
    )
    ld = _add_mudata_hazards(LongData({"event": ev}))

    # Invalid cluster must NOT write X_splicing_pca!
    with pytest.raises(ValueError, match="cluster"):
        tl.cluster_by_splicing(ld, cluster="bogus", k=2, indicator_layer=None)
    assert "X_splicing_pca" not in ld.mod["event"].obsm

    # 1-feature sparse input + n_pca=1 + safe_copy must succeed!
    out = tl.cluster_by_splicing(
        ld, cluster="kmeans", k=2, n_pca=1, indicator_layer=None, copy=True,
    )
    assert out is not None
    assert out.mod["event"].obsm["X_splicing_pca"].shape == (12, 1)
    assert "splicing_cluster" not in ld.mod["event"].obs.columns


# ---------------------------------------------------------------------------
# 9. allelic.py & igh.py critical bug regressions
# ---------------------------------------------------------------------------


def test_allelic_missing_molecule_block_no_cross_cell_leak_and_guards(tmp_path):
    # Cell 0 has 10 ref / 0 alt on SNP0 (block=0), 0 on SNP1 (block=NaN).
    # Cell 1 has 0 on SNP0 (block=0), 10 alt / 0 ref on SNP1 (block=NaN).
    # Previously pd.factorize assigned -1 to SNP1, making cell 1's key = 1*1 + (-1) = 0 = cell 0's key!
    cells = ["ref0", "ref1", "tum0", "tum1"]
    ref_m = sp.csr_matrix(np.array([[10, 10], [10, 10], [10, 0], [0, 0]], dtype=np.int32))
    alt_m = sp.csr_matrix(np.array([[10, 10], [10, 10], [0, 0], [0, 10]], dtype=np.int32))
    var = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "pos": [100, 200],
            "arm": ["1p", pd.NA],
            "molecule_block": pd.Series(["b0", pd.NA], dtype=pd.StringDtype()),
        },
        index=["s0", "s1"],
    )
    obs = pd.DataFrame({"grp": ["ref", "ref", "tum", "tum"]}, index=cells)
    al = AnnData(X=(ref_m + alt_m).copy(), obs=obs.copy(), var=var, layers={"ref": ref_m, "alt": alt_m})
    ld = _add_mudata_hazards(LongData({"allele": al}))
    ld.obs["grp"] = obs["grp"]

    regs = pd.DataFrame([{"region_id": "R1", "chrom": "chr1", "start": 1, "end": 500, "phase_group": "tum"}])
    out = tl.score_allelic_regions(
        ld, reference_group="ref", groupby="grp", regions=regs,
        leave_one_cell_out=False, use_molecule_blocks=True, copy=True,
    )
    assert out is not None
    # tum0 has 10 molecules, tum1 has 10 molecules (NO leak from tum1 into tum0!)
    n_df = out.mod["allele"].obsm["region_n"]
    assert int(n_df.loc["tum0", "R1"]) == 10
    assert int(n_df.loc["tum1", "R1"]) == 10

    # Duplicate region IDs in region_sets must not double-count LLR; non-bool profile raises ValueError
    out_dedup = tl.assign_allelic_clones(out, region_sets={"E1": ["R1", "R1"]}, copy=True)
    out_single = tl.assign_allelic_clones(out, region_sets={"E1": ["R1"]}, copy=True)
    pd.testing.assert_frame_equal(
        out_dedup.mod["allele"].uns["allelic_clones"]["tables"]["events"],
        out_single.mod["allele"].uns["allelic_clones"]["tables"]["events"],
    )
    with pytest.raises(ValueError, match="must be a bool"):
        tl.assign_allelic_clones(out, region_sets={"E1": ["R1"]}, profiles={"C": {"E1": "absent"}})

    # Empty segment_allelic_imbalance tables must have typed dtypes & round-trip cleanly
    out_seg = tl.segment_allelic_imbalance(ld, groupby="grp", reference_group="ref", copy=True)
    for tname, tbl in out_seg.mod["allele"].uns["allelic_imbalance"]["tables"].items():
        for col in tbl.columns:
            assert tbl[col].dtype != object, f"{tname}.{col} has object dtype when empty"
    # Remove injected mudata 0.3.10 int64 obsm hazard before read_h5lr/read_zarr round-trip check
    del out_seg.obsm["int_coords"]
    h5 = tmp_path / "al_empty.h5lr"
    zr = tmp_path / "al_empty.zarr"
    write_h5lr(h5, out_seg)
    write_zarr(zr, out_seg)
    assert len(read_h5lr(h5).mod["allele"].uns["allelic_imbalance"]["tables"]["regions"]) == 0
    assert len(read_zarr(zr).mod["allele"].uns["allelic_imbalance"]["tables"]["regions"]) == 0


def test_igh_na_group_missing_donor_discordant_vdj_and_v_only_rethreshold():
    obs = pd.DataFrame(
        {
            "cell_type": pd.array(["Plasma", pd.NA, "T"], dtype=pd.StringDtype()),
            "vdj_clone": pd.array(["CL1", pd.NA, "CL_T"], dtype=pd.StringDtype()),
            "donor": pd.array(["D1", "D1", "D1"], dtype=pd.StringDtype()),
        },
        index=pd.Index(["p1", "na_cell", "t_disc"]),
    )
    # Container WITHOUT mod["gene"] to verify container-level groupby works cleanly!
    tx_ad = AnnData(X=sp.csr_matrix(np.ones((3, 1), dtype=np.float32)), obs=obs.copy(), var=pd.DataFrame(index=["T1"]))
    ld = _add_mudata_hazards(LongData({"transcript": tx_ad}))
    for col in obs.columns:
        ld.obs[col] = obs[col]

    # p1: Plasma, concordant CL1, IgG (5 mol)
    # na_cell: NA group, CL1, IgA (5 mol) -> NOT in rescue_groups=["Plasma"]!
    # t_disc: T cell, VDJ=CL_T but ambient CL1 IgA (5 mol) -> concordant=False -> MUST NOT trigger class switch!
    cc = pd.DataFrame(
        [
            ("p1", "IGHG1", "IgG", "secreted", "CL1", 5),
            ("na_cell", "IGHA1", "IgA", "secreted", "CL1", 5),
            ("t_disc", "IGHA1", "IgA", "secreted", "CL1", 5),
        ],
        columns=["cell", "isotype", "ig_class", "form", "matched_clone", "n_molecules"],
    )
    # Also test V-only molecule dropped when min_match_score rises
    mols = pd.DataFrame(
        [
            ("p1", "u1", "IGHG1", "IgG", "secreted", "CL1", 95.0, np.nan),
            ("p1", "u2", "IGHG1", "IgG", "secreted", "CL1", 95.0, np.nan),
            ("p1", "u3", "IGHG1", "IgG", "secreted", "CL1", 95.0, np.nan),
            ("p1", "u4", pd.NA, pd.NA, pd.NA, "CL1", 80.0, np.nan),  # V-only with low score
        ],
        columns=["cell", "umi", "isotype", "ig_class", "form", "best_clone", "best_score", "second_best_score"],
    )
    ld.uns["igh"] = {
        "params": {"donor_col": "donor"},
        "tables": {"cell_counts": cc, "molecules": mols},
        "summary": {},
    }

    out = tl.call_igh_clones(
        ld, clone_col="vdj_clone", groupby="cell_type", rescue_groups=["Plasma"], copy=True,
    )
    assert out is not None
    calls = out.uns["igh_clones"]["tables"]["cell_calls"].set_index("cell")
    clones = out.uns["igh_clones"]["tables"]["clones"]
    sw = out.uns["igh_clones"]["tables"]["class_switching"]

    assert pd.isna(calls.at["na_cell", "group"])  # NOT "nan" or "<NA>"!
    assert bool(calls.at["t_disc", "concordant"]) is False
    # Discordant T cell must NOT contaminate CL1 or trigger false class switching!
    assert len(sw) == 0
    assert "donor" in clones.columns
    assert int(clones.iloc[0]["n_cells_lr"]) == 1

    # Re-thresholding at 90.0 drops the unmatched V-only molecule u4 (n_molecules=3, not 4)
    out_m = tl.call_igh_clones(ld, min_match_score=90.0, copy=True)
    calls_m = out_m.uns["igh_clones"]["tables"]["cell_calls"].set_index("cell")
    assert int(calls_m.at["p1", "n_molecules"]) == 3

    # Missing donor_col fails fast instead of silently merging patients
    del ld.obs["donor"]
    with pytest.raises(ValueError, match="donor_col"):
        tl.call_igh_clones(ld)
