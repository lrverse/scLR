"""Tests for sclr.tl.allelic (HMM segmentation, LOCO EM scoring, clone assignment, cis-splicing)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, read_h5lr, read_zarr, write_h5lr, write_zarr

import sclr


def _make_synthetic_allele_ldata(seed: int = 7) -> LongData:
    """Synthetic multi-group LOH + allelic-gain container with unsorted SNPs and multi-SNP molecule blocks.

    Groups (240 cells total):
      - imm_a (40), imm_b (40): diploid reference (50/50 across chr1 & chr2)
      - tum_A (80): chr1 trunk LOH (alt lost, p_lost=0.02); chr2 balanced (0.50)
      - tum_B (80): chr1 trunk LOH (same haplotype lost, p_lost=0.02); chr2 gain/imbalance (p_lost=0.25)
    """
    rng = np.random.default_rng(seed)
    groups = ["imm_a"] * 40 + ["imm_b"] * 40 + ["tum_A"] * 80 + ["tum_B"] * 80
    n_cells = len(groups)
    cell_names = [f"c{i}" for i in range(n_cells)]

    # 30 SNPs on chr1 (15 pairs of co-molecule linked SNPs -> 15 molecule blocks)
    # 30 SNPs on chr2 (30 independent blocks)
    chroms = ["chr1"] * 30 + ["chr2"] * 30
    positions = [100_000 + i * 10_000 for i in range(30)] + [100_000 + i * 10_000 for i in range(30)]
    arms = ["1p"] * 30 + ["2q"] * 30
    mol_blocks = [i // 2 for i in range(30)] + [15 + i for i in range(30)]
    n_snps = 60

    ref = np.zeros((n_cells, n_snps), dtype=np.int32)
    alt = np.zeros((n_cells, n_snps), dtype=np.int32)

    for ci, grp in enumerate(groups):
        # chr1: simulate 15 independent molecules (2 linked SNPs per block share exact allele!)
        p_alt_c1 = 0.50 if grp.startswith("imm") else 0.02
        for b in range(15):
            n_mol = int(rng.poisson(1.4))
            if n_mol == 0:
                continue
            a_mol = int(rng.binomial(n_mol, p_alt_c1))
            r_mol = n_mol - a_mol
            ref[ci, 2 * b] = r_mol
            alt[ci, 2 * b] = a_mol
            ref[ci, 2 * b + 1] = r_mol
            alt[ci, 2 * b + 1] = a_mol

        # chr2: 30 independent SNPs
        p_alt_c2 = 0.25 if grp == "tum_B" else 0.50
        for s in range(30, 60):
            n_mol = int(rng.poisson(1.2))
            if n_mol == 0:
                continue
            a_mol = int(rng.binomial(n_mol, p_alt_c2))
            ref[ci, s] = n_mol - a_mol
            alt[ci, s] = a_mol

    # Deliberately scramble SNP order to test sorting!
    perm = rng.permutation(n_snps)
    ref = ref[:, perm]
    alt = alt[:, perm]
    var = pd.DataFrame(
        {
            "chrom": [chroms[i] for i in perm],
            "pos": [positions[i] for i in perm],
            "ref": ["A"] * n_snps,
            "alt": ["G"] * n_snps,
            "kind": ["snv"] * n_snps,
            "arm": [arms[i] for i in perm],
            "molecule_block": np.asarray([mol_blocks[i] for i in perm], dtype=np.int32),
        },
        index=pd.Index([f"{chroms[i]}:{positions[i]}:A>G" for i in perm]),
    )

    obs = pd.DataFrame(
        {"group": groups, "sample_name": ["S1"] * n_cells, "raw_barcode": [f"BC{i}" for i in range(n_cells)]},
        index=pd.Index(cell_names),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((n_cells, 2), dtype=np.float32)),
        obs=obs.copy(),
        var=pd.DataFrame(index=pd.Index(["G1", "G2"])),
    )
    allele_ad = AnnData(
        X=sp.csr_matrix(ref + alt, dtype=np.int32),
        obs=obs.copy(),
        var=var,
        layers={
            "ref": sp.csr_matrix(ref, dtype=np.int32),
            "alt": sp.csr_matrix(alt, dtype=np.int32),
            "other": sp.csr_matrix((n_cells, n_snps), dtype=np.int32),
        },
    )
    ld = LongData({"gene": gene_ad, "allele": allele_ad})
    for col in obs.columns:
        ld.obs[col] = obs[col]
    return ld


def test_full_allelic_loh_pipeline_calibration_clones_and_io(tmp_path):
    ld = _make_synthetic_allele_ldata()

    # 1. Segment with multi-group diploid reference ["imm_a", "imm_b"]
    sclr.tl.segment_allelic_imbalance(
        ld,
        groupby="group",
        reference_group=["imm_a", "imm_b"],
        target_groups=["tum_A", "tum_B"],
    )
    imb = ld.mod["allele"].uns["allelic_imbalance"]
    regs = imb["tables"]["regions"]
    conc = imb["tables"]["haplotype_concordance"]
    assert len(regs) == 2

    chr1_reg = regs.loc[regs["chrom"] == "chr1"].iloc[0]
    chr2_reg = regs.loc[regs["chrom"] == "chr2"].iloc[0]
    assert chr1_reg["imbalanced_groups"] == "tum_A;tum_B"
    assert chr1_reg["loh_groups"] == "tum_A;tum_B"
    assert chr2_reg["imbalanced_groups"] == "tum_B"
    assert chr2_reg["state_tum_A"] == "balanced"
    assert chr2_reg["state_tum_B"] == "imbalanced"
    # Shared chr1 haplotype lost in both tum_A and tum_B -> 100% concordance on arm 1p
    assert len(conc) == 1
    assert conc.iloc[0]["unit"] == "1p"
    assert conc.iloc[0]["concordance"] == pytest.approx(1.0)
    assert conc.iloc[0]["p_value"] < 1e-6

    # 2. Score regions with vs without molecule_block calibration
    sclr.tl.score_allelic_regions(
        ld, reference_group=["imm_a", "imm_b"], fit_groups=["tum_A", "tum_B"], use_molecule_blocks=True,
    )
    em = ld.mod["allele"].uns["allelic_regions"]["tables"]["region_em"].set_index("region_id")
    r1_id, r2_id = str(chr1_reg["region_id"]), str(chr2_reg["region_id"])
    # LOH region fits p1 ~ 0.02 while allelic-gain region fits p1 ~ 0.25!
    assert em.at[r1_id, "p1"] < 0.08
    assert 0.15 < em.at[r2_id, "p1"] < 0.35
    assert em.at[r1_id, "n_blocks"] == 15
    assert em.at[r1_id, "prevalence_phase_group"] > 0.90

    # Verify molecule_block prevents 2x LLR inflation on chr1 linked SNP pairs!
    llr_blk = ld.mod["allele"].obsm["region_llr"][r1_id].to_numpy()
    n_blk = ld.mod["allele"].obsm["region_n"][r1_id].to_numpy()
    ld_naive = sclr.tl.score_allelic_regions(
        ld, reference_group=["imm_a", "imm_b"], fit_groups=["tum_A", "tum_B"],
        use_molecule_blocks=False, copy=True,
    )
    n_naive = ld_naive.mod["allele"].obsm["region_n"][r1_id].to_numpy()
    assert int(n_naive.sum()) == 2 * int(n_blk.sum())
    # Absolute LLR magnitude under naive SNP summing is ~2x inflated vs block-calibrated!
    assert float(np.abs(ld_naive.mod["allele"].obsm["region_llr"][r1_id]).mean()) > 1.7 * float(np.abs(llr_blk).mean())

    # 3. Assign clones with partial-predicate wildcard profiles and specificity priority
    sclr.tl.assign_allelic_clones(
        ld,
        region_sets={"trunk": [r1_id], "branch_B": [r2_id]},
        profiles={
            "no_trunk": {"trunk": False},
            "clone_B": {"trunk": True, "branch_B": True},
            "clone_A": {"trunk": True, "branch_B": False},
            "trunk_only": {"trunk": True},
        },
        min_molecules=3,
    )
    clones = ld.mod["allele"].uns["allelic_clones"]["tables"]["clones"].set_index("cell")
    imm_calls = clones.loc[ld.obs["group"].str.startswith("imm"), "clone"]
    tuma_calls = clones.loc[ld.obs["group"] == "tum_A", "clone"]
    tumb_calls = clones.loc[ld.obs["group"] == "tum_B", "clone"]
    assert (imm_calls == "no_trunk").mean() > 0.95
    assert (tuma_calls == "clone_A").mean() >= 0.70
    assert (tuma_calls == "clone_B").mean() < 0.05
    assert tuma_calls.isin(["clone_A", "trunk_only"]).mean() > 0.95
    assert (tumb_calls == "clone_B").mean() > 0.70

    # 4. Verify h5lr and zarr round-trip + sclr.concat outer-join alignment of obsm DataFrames
    h5 = tmp_path / "loh.h5lr"
    zr = tmp_path / "loh.zarr"
    write_h5lr(h5, ld)
    write_zarr(zr, ld)
    for loaded in (read_h5lr(h5), read_zarr(zr)):
        assert list(loaded.mod["allele"].obsm["region_llr"].columns) == [r1_id, r2_id]
        assert len(loaded.mod["allele"].uns["allelic_clones"]["tables"]["clones"]) == ld.n_obs

    ld_other = _make_synthetic_allele_ldata(seed=99)
    ld_other.obs["sample_name"] = "S2"
    ld_other.mod["gene"].obs["sample_name"] = "S2"
    ld_other.mod["allele"].obs["sample_name"] = "S2"
    # Give ld_other a distinct region_id column to verify concat outer-join alignment
    ld_other.mod["allele"].obsm["region_llr"] = pd.DataFrame(
        {"chr9:1-100": np.ones(ld_other.n_obs, dtype=np.float32)}, index=ld_other.obs_names,
    )
    merged = sclr.concat([ld, ld_other])
    assert list(merged.mod["allele"].obsm["region_llr"].columns) == [r1_id, r2_id, "chr9:1-100"]


def test_segment_uniform_schema_for_k1_and_k3():
    ld = _make_synthetic_allele_ldata()
    # K=1 target group
    ld1 = sclr.tl.segment_allelic_imbalance(
        ld, groupby="group", reference_group="imm_a", target_groups=["tum_B"], copy=True,
    )
    r1 = ld1.mod["allele"].uns["allelic_imbalance"]["tables"]["regions"]
    assert "pattern" in r1.columns
    assert set(r1["chrom"]) == {"chr1", "chr2"}

    # K=3 target groups (same schema!)
    ld3 = sclr.tl.segment_allelic_imbalance(
        ld, groupby="group", reference_group="imm_a", target_groups=["imm_b", "tum_A", "tum_B"], copy=True,
    )
    r3 = ld3.mod["allele"].uns["allelic_imbalance"]["tables"]["regions"]
    assert list(r3.columns[:10]) == list(r1.columns[:10])


def test_predict_cis_splicing_without_allele_modality(tmp_path):
    # Container with ONLY gene modality + allelic_junction_counts payload (no mod["allele"] needed!)
    n_cells = 60
    groups = ["imm"] * 20 + ["clone_LOH"] * 20 + ["other_donor"] * 20
    obs = pd.DataFrame({"group": groups}, index=pd.Index([f"c{i}" for i in range(n_cells)]))
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((n_cells, 2), dtype=np.float32)),
        obs=obs.copy(),
        var=pd.DataFrame(index=pd.Index(["G1", "G2"])),
    )
    ld = LongData({"gene": gene_ad})
    ld.obs["group"] = obs["group"]

    # Plant 2 genes with opposite cis effects; clone_LOH loses ref on G1 (retains alt) and loses alt on G2 (retains ref).
    rows = []
    for i, cell in enumerate(obs.index):
        grp = groups[i]
        if grp == "imm":
            # G1: alt=0.90 inc, ref=0.10 inc (balanced 10 alt + 10 ref per cell)
            rows.append(("P1", cell, 1, 9, 9, 1))
            # G2: alt=0.15 inc, ref=0.85 inc
            rows.append(("P2", cell, 8, 2, 1, 9))
        elif grp == "clone_LOH":
            # G1: LOH retaining alt (10 alt, 0 ref) -> observed share ~0.90 matches cis prediction!
            rows.append(("P1", cell, 0, 0, 9, 1))
            # G2: LOH retaining ref (0 alt, 10 ref) -> observed share ~0.80 matches cis prediction!
            rows.append(("P2", cell, 8, 2, 0, 0))
        else:
            # other_donor should be excluded when target_groups=["clone_LOH"]
            rows.append(("P1", cell, 5, 5, 5, 5))
    counts_df = pd.DataFrame(rows, columns=["pair_id", "cell", "ref_inc", "ref_exc", "alt_inc", "alt_exc"])
    pairs_df = pd.DataFrame(
        {
            "pair_id": ["P1", "P2"],
            "gene_id": ["G1", "G2"],
            "chrom": ["chr1", "chr2"],
            "pos": [100, 200],
            "junction": ["201-250", "301-350"],
        }
    )
    ld.uns["allelic_junction_counts"] = {
        "params": {},
        "tables": {"cell_counts": counts_df, "pairs": pairs_df},
        "summary": {},
    }

    sclr.tl.predict_cis_splicing(
        ld, groupby="group", reference_group="imm", target_groups=["clone_LOH"],
    )
    payload = ld.uns["cis_splicing"]
    res = payload["tables"]["results"]
    assert list(res["group"].unique()) == ["clone_LOH"]
    assert set(res["allelic_state"]) == {"loh"}
    assert payload["summary"]["r2_loh"] > 0.99
    assert np.all(np.abs(res["trans_z"]) < 0.5)

    # Round-trip h5lr + zarr
    h5 = tmp_path / "cis.h5lr"
    zr = tmp_path / "cis.zarr"
    write_h5lr(h5, ld)
    write_zarr(zr, ld)
    for loaded in (read_h5lr(h5), read_zarr(zr)):
        assert loaded.uns["cis_splicing"]["summary"]["r2_loh"] > 0.99


def test_tl_allelic_fail_fast_prerequisites():
    obs = pd.DataFrame({"group": ["A", "B"]}, index=pd.Index(["c1", "c2"]))
    gene_ad = AnnData(X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)), obs=obs.copy(), var=pd.DataFrame(index=["G1"]))
    ld = LongData({"gene": gene_ad})
    ld.obs["group"] = obs["group"]

    with pytest.raises(ValueError, match="allele"):
        sclr.tl.segment_allelic_imbalance(ld, groupby="group", reference_group="A")

    with pytest.raises(ValueError, match=r"sclr\.bam\.count_allelic_junctions"):
        sclr.tl.predict_cis_splicing(ld, groupby="group", reference_group="A")

    # Add allele modality missing var["chrom"/"pos"]
    bad_ad = AnnData(
        X=sp.csr_matrix(np.ones((2, 2), dtype=np.int32)),
        obs=obs.copy(),
        var=pd.DataFrame(index=["v1", "v2"]),
        layers={"ref": sp.csr_matrix(np.ones((2, 2), dtype=np.int32)), "alt": sp.csr_matrix(np.ones((2, 2), dtype=np.int32))},
    )
    ld.mod["allele"] = bad_ad
    with pytest.raises(ValueError, match=r"sclr\.bam\.recover_alleles_from_bam"):
        sclr.tl.segment_allelic_imbalance(ld, groupby="group", reference_group="A")

    # Add chrom/pos, then test score_allelic_regions and assign_allelic_clones missing upstream payloads
    ld.mod["allele"].var["chrom"] = "chr1"
    ld.mod["allele"].var["pos"] = [10, 20]
    with pytest.raises(ValueError, match=r"sclr\.tl\.segment_allelic_imbalance"):
        sclr.tl.score_allelic_regions(ld, reference_group="A", groupby="group")
    with pytest.raises(ValueError, match=r"sclr\.tl\.score_allelic_regions"):
        sclr.tl.assign_allelic_clones(ld, region_sets={"ev": ["r1"]})


def test_segment_bridges_single_snp_interruption():
    ld = _make_synthetic_allele_ldata()
    # Flip one interior chr1 SNP in tum_A/tum_B to balanced 50/50 so HMM sees a brief interruption
    # and force p_switch high enough that the single SNP drops to state 0.5 -> tests bridge_gap=2 on len-1 gap.
    ad = ld.mod["allele"]
    c1_idx = np.flatnonzero(ad.var["chrom"].astype(str).to_numpy() == "chr1")
    mid = c1_idx[np.argsort(ad.var["pos"].to_numpy()[c1_idx])[len(c1_idx) // 2]]
    ref = ad.layers["ref"].toarray()
    alt = ad.layers["alt"].toarray()
    tum_mask = ld.obs["group"].isin(["tum_A", "tum_B"]).to_numpy()
    ref[tum_mask, mid] = 20
    alt[tum_mask, mid] = 20
    ad.layers["ref"] = sp.csr_matrix(ref, dtype=np.int32)
    ad.layers["alt"] = sp.csr_matrix(alt, dtype=np.int32)
    ad.X = sp.csr_matrix(ref + alt, dtype=np.int32)

    sclr.tl.segment_allelic_imbalance(
        ld,
        groupby="group",
        reference_group=["imm_a", "imm_b"],
        target_groups=["tum_A", "tum_B"],
        p_switch=0.4,
        bridge_gap=2,
    )
    regs = ld.mod["allele"].uns["allelic_imbalance"]["tables"]["regions"]
    chr1_regs = regs[regs["chrom"] == "chr1"]
    assert len(chr1_regs) == 1
    assert int(chr1_regs.iloc[0]["n_snps"]) == 30


def test_segment_preserves_arm_when_one_target_group_is_sparse():
    """A sparse target subcluster must not erase a shared LOH arm covered by larger target groups."""
    n_snps = 20
    # 10 cells ref, 10 cells T1 (dense), 10 cells T2 (dense), 10 cells T3 (sparse: only 4 SNPs covered!)
    groups = ["ref"] * 10 + ["T1"] * 10 + ["T2"] * 10 + ["T3"] * 10
    n_cells = len(groups)
    ref_m = np.zeros((n_cells, n_snps), dtype=np.int32)
    alt_m = np.zeros((n_cells, n_snps), dtype=np.int32)
    # Balanced diploid ref on all 20 SNPs
    ref_m[:10, :] = 3
    alt_m[:10, :] = 3
    # T1 & T2: complete LOH across all 20 SNPs
    alt_m[10:30, :] = 4
    # T3: complete LOH, but only 4 of the 20 SNPs have >=4 total molecules (spread across the arm)
    for j in (0, 6, 13, 19):
        alt_m[30:40, j] = 2  # 20 total mols at 4 SNPs, 0 at the other 16!

    obs = pd.DataFrame({"grp": groups}, index=pd.Index([f"cell_{i}" for i in range(n_cells)]))
    var = pd.DataFrame(
        {"chrom": ["chr18"] * n_snps, "pos": np.arange(1, n_snps + 1) * 100_000, "ref": ["A"] * n_snps, "alt": ["G"] * n_snps},
        index=pd.Index([f"v{i}" for i in range(n_snps)]),
    )
    al = AnnData(
        X=sp.csr_matrix(ref_m + alt_m),
        layers={"ref": sp.csr_matrix(ref_m), "alt": sp.csr_matrix(alt_m), "other": sp.csr_matrix((n_cells, n_snps), dtype=np.int32)},
        obs=obs.copy(),
        var=var,
    )
    ld = LongData({"gene": AnnData(X=sp.csr_matrix(np.ones((n_cells, 1), dtype=np.float32)), obs=obs.copy(), var=pd.DataFrame(index=["G1"])), "allele": al})
    ld.obs["grp"] = obs["grp"]

    sclr.tl.segment_allelic_imbalance(ld, groupby="grp", reference_group="ref", target_groups=["T1", "T2", "T3"], min_region_snps=8)
    regs = ld.mod["allele"].uns["allelic_imbalance"]["tables"]["regions"]
    assert len(regs) == 1
    assert int(regs.iloc[0]["n_snps"]) == n_snps
    assert regs.iloc[0]["state_T1"] == "loh"
    assert regs.iloc[0]["state_T2"] == "loh"
    assert regs.iloc[0]["state_T3"] == "loh"
