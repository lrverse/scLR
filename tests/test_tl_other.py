"""Tests for ``tl.dsplice``, ``tl.switch``, ``tl.markers``, ``tl.joint_embedding``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from sclr import LongData, TranscriptCatalog, pp, tl

_SE_GTF = """\
chr1\tt\ttranscript\t100\t1000\t.\t+\t.\tgene_id "G1"; transcript_id "TX_A";
chr1\tt\texon\t100\t200\t.\t+\t.\tgene_id "G1"; transcript_id "TX_A"; exon_number "1";
chr1\tt\texon\t400\t500\t.\t+\t.\tgene_id "G1"; transcript_id "TX_A"; exon_number "2";
chr1\tt\texon\t800\t1000\t.\t+\t.\tgene_id "G1"; transcript_id "TX_A"; exon_number "3";
chr1\tt\ttranscript\t100\t1000\t.\t+\t.\tgene_id "G1"; transcript_id "TX_B";
chr1\tt\texon\t100\t200\t.\t+\t.\tgene_id "G1"; transcript_id "TX_B"; exon_number "1";
chr1\tt\texon\t800\t1000\t.\t+\t.\tgene_id "G1"; transcript_id "TX_B"; exon_number "2";
"""


def _attach_synthetic_junctions(ld: LongData) -> None:
    """Cells × junctions = tx_X @ catalog.tx2junctions (every read spans its chain)."""
    import mudata

    tx_X = sp.csr_matrix(ld.mod["transcript"].X)
    JC = sp.csr_matrix(tx_X @ ld.catalog.tx2junctions.astype(np.float32))
    jc_ad = AnnData(
        X=JC,
        obs=pd.DataFrame(index=ld.mod["transcript"].obs_names.copy()),
        var=ld.catalog.junctions.copy(),
    )
    with mudata.set_options(pull_on_update=False):
        ld.mod["junction"] = jc_ad
        ld.update()


@pytest.fixture
def ldata_event(tmp_path):
    """LongData with junction + event modalities and 2 clusters."""
    gtf = tmp_path / "se.gtf"
    gtf.write_text(_SE_GTF)
    cat = TranscriptCatalog.from_gtf(gtf)
    cat.detect_events()

    rng = np.random.default_rng(7)
    n_cells = 30
    cells = [f"c_{i}" for i in range(n_cells)]
    cluster = ["A"] * 15 + ["B"] * 15
    X = np.zeros((n_cells, 2), dtype=np.float32)
    X[:15, 0] = rng.poisson(40, 15)
    X[:15, 1] = rng.poisson(4, 15)
    X[15:, 0] = rng.poisson(4, 15)
    X[15:, 1] = rng.poisson(40, 15)

    obs = pd.DataFrame({"cluster": cluster}, index=cells)
    gene_ad = AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, 1), dtype=np.float32)),
        obs=obs.copy(), var=pd.DataFrame(index=["G1"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(X), obs=obs.copy(),
        var=pd.DataFrame({"gene_id": ["G1", "G1"]}, index=list(cat.transcripts.index)),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad}, catalog=cat)
    _attach_synthetic_junctions(ld)
    pp.compute_psi(ld, min_total=0)
    return ld


class TestDsplice:
    @pytest.mark.parametrize("method", ["t_test", "wilcoxon", "beta_binomial"])
    def test_methods_write_results(self, ldata_event, method):
        tl.dsplice(
            ldata_event, groupby="cluster", method=method,
            min_coverage=0, min_cells_per_group=3,
        )
        res = ldata_event.mod["event"].uns["dsplice"]["tables"]["results"]
        assert len(res) >= 1
        assert "statistic" in res.columns
        assert (res["p_value"] < 0.05).any()

    def test_event_types_filter_yields_empty_without_ri(self, ldata_event):
        tl.dsplice(
            ldata_event, groupby="cluster", event_types=["RI"],
            min_coverage=0, min_cells_per_group=3,
        )
        assert len(ldata_event.mod["event"].uns["dsplice"]["tables"]["results"]) == 0

    def test_unmeasured_count_covers_selected_types_only(self, ldata_event):
        tl.dsplice(
            ldata_event, groupby="cluster", event_types=["SE"],
            min_coverage=0, min_cells_per_group=3,
        )
        assert ldata_event.mod["event"].uns["dsplice"]["summary"]["n_events_unmeasured"] == 0

    def test_no_event_modality_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ValueError, match="modality 'event' not present"):
            tl.dsplice(ld, groupby="cluster")


class TestSwitch:
    def test_categorical(self, ldata_event):
        pp.normalize_proportion(ldata_event)
        tl.switch(
            ldata_event, along="cluster",
            ref_state="A", alt_state="B", min_delta_pi=0.1,
        )
        res = ldata_event.mod["gene"].uns["switch"]["tables"]["results"]
        assert "G1" in res.index.get_level_values("gene_id")
        assert bool(res.iloc[0]["is_switched"])

    def test_numeric_along_raises_pointing_to_traj_switch(self, ldata_event):
        pp.normalize_proportion(ldata_event)
        ldata_event.mod["gene"].obs["pt"] = np.linspace(0, 1, ldata_event.n_obs)
        with pytest.raises(ValueError, match="traj_switch"):
            tl.switch(ldata_event, along="pt", min_delta_pi=0.1)

    def test_missing_along_raises(self, ldata_event):
        pp.normalize_proportion(ldata_event)
        with pytest.raises(KeyError, match="not_a_col"):
            tl.switch(ldata_event, along="not_a_col")


class TestMarkers:
    def test_transcript_markers(self, ldata_event):
        tl.markers(ldata_event, groupby="cluster", modality="transcript")
        assert "markers" in ldata_event.mod["transcript"].uns

    def test_missing_groupby_raises(self, ldata_event):
        with pytest.raises(KeyError, match="not_a_col"):
            tl.markers(ldata_event, groupby="not_a_col", modality="transcript")


class TestJointEmbedding:
    def test_concat_pca(self, ldata_event):
        tl.joint_embedding(
            ldata_event, modalities=("gene", "transcript"),
            method="concat_pca", n_components=5,
        )
        assert "X_joint" in ldata_event.obsm
        assert ldata_event.obsm["X_joint"].shape[1] <= 5

    def test_missing_modality_raises(self, ldata_event):
        with pytest.raises(ValueError, match="modality 'transcript_imputed' not present"):
            tl.joint_embedding(
                ldata_event, modalities=("gene", "transcript_imputed"),
                method="concat_pca",
            )

    def test_mofa_without_mofapy2_raises_pointing_at_extras(self, ldata_event):
        try:
            import mofapy2  # noqa: F401
        except ImportError:
            pass
        else:
            pytest.skip("mofapy2 is installed; the ImportError path cannot fire.")
        with pytest.raises(ImportError, match=r"sclr\[mofa\]"):
            tl.joint_embedding(
                ldata_event, modalities=("gene", "transcript"), method="mofa",
            )
