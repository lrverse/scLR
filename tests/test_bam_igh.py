"""Tests for sclr.bam.profile_igh_from_bam."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog, read_h5lr, read_zarr, write_h5lr, write_zarr

import sclr
from tests._fixtures.bam import write_bam


def _revcomp(seq: str) -> str:
    return seq[::-1].translate(str.maketrans("ACGT", "TGCA"))


def _make_human_igh_catalog() -> TranscriptCatalog:
    """Synthetic minus-strand human IGH locus: IGHM (internal_donor), IGHG1 (internal_donor), IGHD (single), plus IGHV1-2."""
    genes = pd.DataFrame(
        {
            "name": ["IGHG1", "IGHM", "IGHD", "IGHV1-2"],
            "chrom": ["chr14"] * 4,
            "start": [1001, 4001, 7001, 12001],
            "end": [3000, 6000, 8000, 12500],
            "strand": ["-"] * 4,
        },
        index=pd.Index(["G_IGHG1", "G_IGHM", "G_IGHD", "G_IGHV"], name="gene_id"),
    )
    transcripts = pd.DataFrame(
        {
            "gene_id": ["G_IGHG1", "G_IGHG1", "G_IGHG1", "G_IGHM", "G_IGHM", "G_IGHD", "G_IGHV"],
            "chrom": ["chr14"] * 7,
            "start": [1801, 1001, 1001, 4801, 4001, 7001, 12001],
            "end": [3000, 3000, 3000, 6000, 6000, 8000, 12500],
            "strand": ["-"] * 7,
            # Mark a novel decoy transcript to ensure ~novel selects GENCODE reference transcripts
            "novel": [False, False, True, False, False, False, False],
        },
        index=pd.Index(["T_G1_sec", "T_G1_mem", "T_G1_nov", "T_M_sec", "T_M_mem", "T_D_only", "T_V"], name="tx_id"),
    )
    # Minus strand:
    # IGHG1: CH1 [2601,3000], CH3-sec [1801,2300] (sec_3p=1801), CH3-mem [2001,2300] (donor=2001), M1 [1301,1500], M2 [1001,1200]
    # IGHM:  CH1 [5601,6000], CH4-sec [4801,5300] (sec_3p=4801), CH4-mem [5001,5300] (donor=5001), M1 [4201,4500]
    # IGHD:  single transcript [7001,8000]
    exons = pd.DataFrame(
        {
            "tx_id": [
                "T_G1_sec", "T_G1_sec",
                "T_G1_mem", "T_G1_mem", "T_G1_mem", "T_G1_mem",
                "T_G1_nov", "T_G1_nov",
                "T_M_sec", "T_M_sec",
                "T_M_mem", "T_M_mem", "T_M_mem",
                "T_D_only", "T_V",
            ],
            "chrom": ["chr14"] * 15,
            "start": [
                2601, 1801,
                2601, 2001, 1301, 1001,
                2601, 1801,
                5601, 4801,
                5601, 5001, 4201,
                7001, 12001,
            ],
            "end": [
                3000, 2300,
                3000, 2300, 1500, 1200,
                3000, 2300,
                6000, 5300,
                6000, 5300, 4500,
                8000, 12500,
            ],
            "strand": ["-"] * 15,
        }
    )
    junctions = pd.DataFrame(
        {"chrom": pd.Series(dtype=str), "start": pd.Series(dtype=int), "end": pd.Series(dtype=int), "strand": pd.Series(dtype=str)},
        index=pd.Index([], name="junction_id"),
    )
    return TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons, junctions=junctions,
        tx2junctions=sp.csr_matrix((7, 0), dtype=bool),
    )


def _make_mouse_igh_catalog() -> TranscriptCatalog:
    """Synthetic mouse Ighg2c (internal_donor) + Ighd (separate_exon) on chr12 minus strand."""
    genes = pd.DataFrame(
        {
            "name": ["Ighg2c", "Ighd"],
            "chrom": ["chr12", "chr12"],
            "start": [1001, 5001],
            "end": [3000, 7500],
            "strand": ["-", "-"],
        },
        index=pd.Index(["M_G2C", "M_D"], name="gene_id"),
    )
    transcripts = pd.DataFrame(
        {
            "gene_id": ["M_G2C", "M_G2C", "M_D", "M_D"],
            "chrom": ["chr12"] * 4,
            "start": [1801, 1001, 6001, 5001],
            "end": [3000, 3000, 7500, 7500],
            "strand": ["-"] * 4,
            "novel": [False] * 4,
        },
        index=pd.Index(["TM_G2C_sec", "TM_G2C_mem", "TM_D_sec", "TM_D_mem"], name="tx_id"),
    )
    # Mouse Ighd: shared C exons [7001,7500]; sec uses dedicated downstream exon [6001,6200];
    # mem skips [6001,6200] completely and splices into M exons [5401,5600] & [5001,5200].
    exons = pd.DataFrame(
        {
            "tx_id": [
                "TM_G2C_sec", "TM_G2C_sec",
                "TM_G2C_mem", "TM_G2C_mem", "TM_G2C_mem",
                "TM_D_sec", "TM_D_sec",
                "TM_D_mem", "TM_D_mem", "TM_D_mem",
            ],
            "chrom": ["chr12"] * 10,
            "start": [2601, 1801, 2601, 2001, 1201, 7001, 6001, 7001, 5401, 5001],
            "end": [3000, 2300, 3000, 2300, 1500, 7500, 6200, 7500, 5600, 5200],
            "strand": ["-"] * 10,
        }
    )
    junctions = pd.DataFrame(
        {"chrom": pd.Series(dtype=str), "start": pd.Series(dtype=int), "end": pd.Series(dtype=int), "strand": pd.Series(dtype=str)},
        index=pd.Index([], name="junction_id"),
    )
    return TranscriptCatalog(
        genes=genes, transcripts=transcripts, exons=exons, junctions=junctions,
        tx2junctions=sp.csr_matrix((4, 0), dtype=bool),
    )


def _make_ldata(tmp_path, catalog, reads, *, ref_name="chr14", obs_df=None) -> LongData:
    if obs_df is None:
        obs_df = pd.DataFrame(
            {"sample_name": ["S1", "S1"], "raw_barcode": ["BC1", "BC2"], "donor": ["D1", "D2"]},
            index=pd.Index(["c1", "c2"]),
        )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((len(obs_df), 1), dtype=np.float32)),
        obs=obs_df.copy(),
        var=pd.DataFrame(index=pd.Index(["G1"])),
    )
    ld = LongData({"gene": gene_ad}, catalog=catalog)
    for col in obs_df.columns:
        ld.obs[col] = obs_df[col]
    bam = write_bam(tmp_path / "igh.bam", reads, ref_name=ref_name, ref_len=20000)
    ld.add_bam(str(bam), sample_name="S1")
    return ld


def test_profile_igh_human_models_cdr3_bottom_k_and_io(tmp_path):
    pytest.importorskip("rapidfuzz")
    needle_c1 = "ACGTACGTCTAGCTGACTAGCTGATCGA"  # 28 bp CDR3 needle
    needle_d2 = "TTTTGGGGCCCCAAAATTTTGGGGCCCC"  # Donor 2 clone needle
    # On minus strand, 5' of transcript is the RIGHT end of the read -> revcomp(seq)[:window] starts with needle!
    def _seq_with_5p(total_len: int, needle: str) -> str:
        five_p = needle + "A" * (total_len - len(needle))
        return _revcomp(five_p)

    reads = []
    # c1 (D1): 8 secreted IGHG1 UMIs carrying needle_c1 (verify exact count=8 even when max_cdr3=4!)
    for k in range(8):
        # Secreted IGHG1: CH3-sec [1801,2300] (500M at 1800) + 300N + CH1 [2601,2900] (300M) -> qlen=800
        reads.append(
            {
                "name": f"g1_sec_{k}",
                "ref_start_0based": 1800,
                "cigar": "500M300N300M",
                "seq": _seq_with_5p(800, needle_c1),
                "cb": "BC1",
                "ub": f"US{k}",
                "is_reverse": True,
            }
        )
    # c1 (D1): 2 membrane IGHM UMIs carrying needle_c1
    for k in range(2):
        # M1 [4201,4500] (300M at 4200) + 500N + CH4-mem [5001,5300] (300M) -> qlen=600
        reads.append(
            {
                "name": f"m_mem_{k}",
                "ref_start_0based": 4200,
                "cigar": "300M500N300M",
                "seq": _seq_with_5p(600, needle_c1),
                "cb": "BC1",
                "ub": f"UM{k}",
                "is_reverse": True,
            }
        )
    # c2 (D2): 1 IGHD single-transcript UMI -> undetermined form; carries needle_c1 (wrong donor!) -> MUST NOT match D1 clone!
    reads.append(
        {
            "name": "d_only",
            "ref_start_0based": 7000,
            "cigar": "400M",
            "seq": _seq_with_5p(400, needle_c1),
            "cb": "BC2",
            "ub": "UD1",
            "is_reverse": True,
        }
    )

    ld = _make_ldata(tmp_path, _make_human_igh_catalog(), reads)
    vdj = pd.DataFrame(
        {
            "clone_id": ["C1", "C1_dup", "C2"],
            "needle_nt": [needle_c1, needle_c1, needle_d2],
            "donor": ["D1", "D1", "D2"],
        }
    )

    cc = sclr.bam.profile_igh_from_bam(
        ld, vdj_clones=vdj, donor_col="donor", max_cdr3_molecules_per_cell=4, store_molecules=True,
    )
    models = ld.uns["igh"]["tables"]["models"].set_index("isotype")
    assert models.at["IGHG1", "architecture"] == "internal_donor"
    assert models.at["IGHM", "architecture"] == "internal_donor"
    assert models.at["IGHD", "architecture"] == "single"

    cells = ld.uns["igh"]["tables"]["cells"].set_index("cell")
    # Exact un-subsampled constant counts for c1: 8 secreted + 2 membrane = 10 molecules!
    assert cells.at["c1", "n_molecules"] == 10
    assert cells.at["c1", "n_secreted"] == 8
    assert cells.at["c1", "n_membrane"] == 2
    # Deterministic bottom-k sketch capped CDR3 scoring at 4 molecules on c1!
    assert cells.at["c1", "n_cdr3_scored"] == 4
    assert cells.at["c1", "n_cdr3_matched"] == 4
    # c2 (D2) carries D1's needle -> donor scoping ensures 0 false matches, IGHD form is undetermined!
    assert cells.at["c2", "n_molecules"] == 1
    assert cells.at["c2", "n_undetermined"] == 1
    assert cells.at["c2", "n_cdr3_matched"] == 0
    assert int(cc["n_molecules"].sum()) == 11

    # Round-trip h5lr + zarr
    h5 = tmp_path / "igh.h5lr"
    zr = tmp_path / "igh.zarr"
    write_h5lr(h5, ld)
    write_zarr(zr, ld)
    for loaded in (read_h5lr(h5), read_zarr(zr)):
        assert len(loaded.uns["igh"]["tables"]["cell_counts"]) == len(cc)


def test_profile_igh_mouse_separate_exon_and_rapidfuzz_extra(tmp_path, monkeypatch):
    # Mouse Ighd separate-exon architecture + Ighg2c internal_donor
    reads = [
        # Ighd secreted: [6001,6200] (200M at 6000) + 800N + [7001,7200] (200M)
        {"name": "md_sec", "ref_start_0based": 6000, "cigar": "200M800N200M", "cb": "BC1", "ub": "U1", "is_reverse": True},
        # Ighd membrane: [5401,5600] (200M at 5400) + 1400N + [7001,7200] (200M)
        {"name": "md_mem", "ref_start_0based": 5400, "cigar": "200M1400N200M", "cb": "BC1", "ub": "U2", "is_reverse": True},
        # Ighg2c membrane: [1201,1500] (300M at 1200) + 500N + [2001,2300] (300M)
        {"name": "mg_mem", "ref_start_0based": 1200, "cigar": "300M500N300M", "cb": "BC2", "ub": "U3", "is_reverse": True},
    ]
    ld = _make_ldata(tmp_path, _make_mouse_igh_catalog(), reads, ref_name="chr12")
    # Standalone mode works even if rapidfuzz is unavailable!
    monkeypatch.setitem(sys.modules, "rapidfuzz", None)
    cc = sclr.bam.profile_igh_from_bam(ld)
    models = ld.uns["igh"]["tables"]["models"].set_index("isotype")
    assert models.at["Ighd", "architecture"] == "separate_exon"
    assert models.at["Ighg2c", "architecture"] == "internal_donor"

    by_cell = cc.set_index(["cell", "isotype", "form"])["n_molecules"]
    assert by_cell[("c1", "Ighd", "secreted")] == 1
    assert by_cell[("c1", "Ighd", "membrane")] == 1
    assert by_cell[("c2", "Ighg2c", "membrane")] == 1

    # Passing vdj_clones without rapidfuzz raises ImportError naming sclr-python[immune]
    vdj = pd.DataFrame({"clone_id": ["C1"], "needle_nt": ["ACGTACGTACGTACGT"]})
    with pytest.raises(ImportError, match=r"sclr-python\[immune\]"):
        sclr.bam.profile_igh_from_bam(ld, vdj_clones=vdj)


def test_profile_igh_from_gtf_catalog(tmp_path):
    """``profile_igh_from_bam`` works cleanly on a ``TranscriptCatalog.from_gtf`` catalog (no ``novel`` column)."""
    gtf = tmp_path / "igh.gtf"
    gtf.write_text(
        'chr14\ttest\tgene\t4001\t6000\t.\t-\t.\tgene_id "G_IGHM"; gene_name "IGHM";\n'
        'chr14\ttest\ttranscript\t4801\t6000\t.\t-\t.\tgene_id "G_IGHM"; transcript_id "T_M_sec";\n'
        'chr14\ttest\texon\t5601\t6000\t.\t-\t.\tgene_id "G_IGHM"; transcript_id "T_M_sec";\n'
        'chr14\ttest\texon\t4801\t5300\t.\t-\t.\tgene_id "G_IGHM"; transcript_id "T_M_sec";\n'
        'chr14\ttest\ttranscript\t4001\t6000\t.\t-\t.\tgene_id "G_IGHM"; transcript_id "T_M_mem";\n'
        'chr14\ttest\texon\t5601\t6000\t.\t-\t.\tgene_id "G_IGHM"; transcript_id "T_M_mem";\n'
        'chr14\ttest\texon\t5001\t5300\t.\t-\t.\tgene_id "G_IGHM"; transcript_id "T_M_mem";\n'
        'chr14\ttest\texon\t4201\t4500\t.\t-\t.\tgene_id "G_IGHM"; transcript_id "T_M_mem";\n'
    )
    cat = TranscriptCatalog.from_gtf(gtf)
    assert "novel" not in cat.transcripts.columns

    reads = [
        # IGHM secreted: [4801, 5300] (500M at 4800) + 300N + [5601, 6000] (400M)
        {"name": "m_sec", "ref_start_0based": 4800, "cigar": "500M300N400M", "cb": "BC1", "ub": "U1", "is_reverse": True},
        # IGHM membrane: [4201, 4500] (300M at 4200) + 500N + [5001, 5300] (300M) + 300N + [5601, 6000] (400M)
        {"name": "m_mem", "ref_start_0based": 4200, "cigar": "300M500N300M300N400M", "cb": "BC2", "ub": "U2", "is_reverse": True},
    ]
    ld = _make_ldata(tmp_path, cat, reads, ref_name="chr14")
    cc = sclr.bam.profile_igh_from_bam(ld)
    models = ld.uns["igh"]["tables"]["models"].set_index("isotype")
    assert models.at["IGHM", "architecture"] == "internal_donor"
    by_cell = cc.set_index(["cell", "isotype", "form"])["n_molecules"]
    assert by_cell[("c1", "IGHM", "secreted")] == 1
    assert by_cell[("c2", "IGHM", "membrane")] == 1
