"""Tests for ``tl.dsplice``, ``tl.intron_retention``, ``tl.switch``,
``tl.markers``, ``tl.joint_embedding``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

import sclr.pp as pp
import sclr.tl as tl
from sclr import LongData, TranscriptCatalog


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
    """Build cells × junctions from ``tx_X @ catalog.tx2junctions`` and
    attach directly. For the SE fixture (no novel transcripts, every read
    fully spans its transcript's intron chain) this matches a sicelore-
    native or BAM-derived matrix.
    """
    import mudata

    tx_X = ld.mod["transcript"].X if sp.issparse(ld.mod["transcript"].X) else sp.csr_matrix(ld.mod["transcript"].X)
    tx2j = ld.catalog.tx2junctions.astype(np.float32)
    JC = sp.csr_matrix(tx_X @ tx2j)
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
    """LongData with junction + event modalities + 2 clusters."""
    gtf = tmp_path / "se.gtf"
    gtf.write_text(_SE_GTF)
    cat = TranscriptCatalog.from_gtf(gtf)
    cat.detect_events()

    rng = np.random.default_rng(7)
    n_cells = 30
    cells = [f"c_{i}" for i in range(n_cells)]
    tx_ids = list(cat.transcripts.index)
    cluster = ["A"] * 15 + ["B"] * 15

    # tx counts — A leans on TX_A, B leans on TX_B
    X = np.zeros((n_cells, 2), dtype=np.float32)
    for i in range(15):
        X[i, 0] = rng.poisson(40)
        X[i, 1] = rng.poisson(4)
    for i in range(15, 30):
        X[i, 0] = rng.poisson(4)
        X[i, 1] = rng.poisson(40)

    gene_X = sp.csr_matrix(np.zeros((n_cells, 1), dtype=np.float32))
    gene_ad = AnnData(
        X=gene_X,
        obs=pd.DataFrame({"cluster": cluster}, index=cells),
        var=pd.DataFrame(index=["G1"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"cluster": cluster}, index=cells),
        var=pd.DataFrame({"gene_id": ["G1", "G1"]}, index=tx_ids),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad}, catalog=cat)
    _attach_synthetic_junctions(ld)
    pp.compute_psi(ld, min_total=0)
    return ld


# ===========================================================================
# dsplice
# ===========================================================================


class TestDsplice:
    def test_t_test_method(self, ldata_event):
        tl.dsplice(
            ldata_event, groupby="cluster", method="t_test",
            min_coverage=0, min_cells_per_group=3,
        )
        res = ldata_event.mod["event"].uns["dsplice"]["tables"]["results"]
        assert len(res) >= 1

    def test_wilcoxon_method(self, ldata_event):
        tl.dsplice(
            ldata_event, groupby="cluster", method="wilcoxon",
            min_coverage=0, min_cells_per_group=3,
        )
        res = ldata_event.mod["event"].uns["dsplice"]["tables"]["results"]
        assert "statistic" in res.columns

    def test_beta_binomial_method(self, ldata_event):
        tl.dsplice(
            ldata_event, groupby="cluster", method="beta_binomial",
            min_coverage=0, min_cells_per_group=3,
        )
        res = ldata_event.mod["event"].uns["dsplice"]["tables"]["results"]
        assert len(res) >= 1

    def test_payload_has_no_tx_derived_flag(self, ldata_event):
        tl.dsplice(
            ldata_event, groupby="cluster", method="t_test",
            min_coverage=0, min_cells_per_group=3,
        )
        params = ldata_event.mod["event"].uns["dsplice"]["params"]
        assert "tx_derived_warning" not in params

    def test_no_event_modality_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ValueError):
            tl.dsplice(ld, groupby="cluster")


# ===========================================================================
# intron_retention (RI-filtered dsplice; the SE-only fixture yields 0)
# ===========================================================================


class TestIntronRetention:
    def test_runs_with_no_ri_events(self, ldata_event):
        # SE fixture has no RI events — function should still produce a
        # result table (empty).
        tl.intron_retention(
            ldata_event, groupby="cluster",
            min_coverage=0, min_cells_per_group=3,
        )
        res = ldata_event.mod["event"].uns["intron_retention"]["tables"]["results"]
        # 0 events passed the RI filter
        assert len(res) == 0


# ===========================================================================
# switch
# ===========================================================================


class TestSwitch:
    def test_categorical(self, ldata_event):
        pp.normalize_proportion(ldata_event)
        tl.switch(
            ldata_event, along="cluster",
            ref_state="A", alt_state="B", min_delta_pi=0.1,
        )
        res = ldata_event.mod["gene"].uns["switch"]["tables"]["results"]
        # G1 should appear (strong switch between A and B)
        assert "G1" in res.index

    def test_numeric_along_raises_pointing_to_traj_switch(self, ldata_event):
        # tl.switch is categorical-only since v0.2; numeric along must be
        # rejected with a hint pointing at tl.traj_switch.
        pp.normalize_proportion(ldata_event)
        ldata_event.mod["gene"].obs["pt"] = np.linspace(0, 1, ldata_event.n_obs)
        with pytest.raises(ValueError, match="traj_switch"):
            tl.switch(ldata_event, along="pt", min_delta_pi=0.1)

    def test_n_bins_kwarg_removed(self, ldata_event):
        # n_bins was the qcut bin count for the numeric path. It's gone
        # along with that path; passing it should now be a TypeError.
        pp.normalize_proportion(ldata_event)
        with pytest.raises(TypeError):
            tl.switch(
                ldata_event, along="cluster",
                ref_state="A", alt_state="B",
                n_bins=5,  # type: ignore[call-arg]
            )

    def test_missing_along_raises(self, ldata_event):
        pp.normalize_proportion(ldata_event)
        with pytest.raises(ValueError, match="along"):
            tl.switch(ldata_event, along="not_a_col")


# ===========================================================================
# markers
# ===========================================================================


class TestMarkers:
    def test_transcript_markers(self, ldata_event):
        tl.markers(ldata_event, groupby="cluster", modality="transcript")
        assert "markers" in ldata_event.mod["transcript"].uns

    def test_missing_groupby_raises(self, ldata_event):
        with pytest.raises(ValueError, match="groupby"):
            tl.markers(ldata_event, groupby="not_a_col", modality="transcript")


# ===========================================================================
# joint_embedding
# ===========================================================================


class TestJointEmbedding:
    def test_concat_pca(self, ldata_event):
        tl.joint_embedding(
            ldata_event, modalities=("gene", "transcript"),
            method="concat_pca", n_components=5,
        )
        assert "X_joint" in ldata_event.obsm
        assert ldata_event.obsm["X_joint"].shape[1] <= 5

    def test_missing_modality_raises(self, ldata_event):
        with pytest.raises(ValueError):
            tl.joint_embedding(
                ldata_event, modalities=("gene", "transcript_imputed"),
                method="concat_pca",
            )

    def test_mofa_without_mofapy2_raises_pointing_at_extras(
        self, ldata_event,
    ):
        """When mofapy2 is not installed, ``method='mofa'`` must raise
        a clear ImportError pointing at the ``[mofa]`` extras (not a
        cryptic ModuleNotFoundError). The happy-path behaviour is
        covered exhaustively in ``tests/test_joint_embedding_mofa.py``,
        which auto-skips when mofapy2 is absent."""
        try:
            import mofapy2  # noqa: F401
        except ImportError:
            pass
        else:
            pytest.skip(
                "mofapy2 is installed; the ImportError path cannot fire."
            )
        with pytest.raises(ImportError, match=r"sclr\[mofa\]"):
            tl.joint_embedding(
                ldata_event, modalities=("gene", "transcript"),
                method="mofa",
            )
