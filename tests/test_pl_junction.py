"""Tests for ``pl.sashimi``, ``pl.junction_arc``, ``pl.psi_matrix``."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sclr import LongData, TranscriptCatalog, pl, pp

# Reuse the same SE-yielding GTF as test_pp_psi.py
_SE_GTF = """\
chr1\tt\ttranscript\t100\t1000\t.\t+\t.\tgene_id "G1"; transcript_id "TX_A";
chr1\tt\texon\t100\t200\t.\t+\t.\tgene_id "G1"; transcript_id "TX_A"; exon_number "1";
chr1\tt\texon\t400\t500\t.\t+\t.\tgene_id "G1"; transcript_id "TX_A"; exon_number "2";
chr1\tt\texon\t800\t1000\t.\t+\t.\tgene_id "G1"; transcript_id "TX_A"; exon_number "3";
chr1\tt\ttranscript\t100\t1000\t.\t+\t.\tgene_id "G1"; transcript_id "TX_B";
chr1\tt\texon\t100\t200\t.\t+\t.\tgene_id "G1"; transcript_id "TX_B"; exon_number "1";
chr1\tt\texon\t800\t1000\t.\t+\t.\tgene_id "G1"; transcript_id "TX_B"; exon_number "2";
"""


@pytest.fixture
def ldata_with_junction(tmp_path):
    """Synthetic LongData with junction modality + event modality.

    Junction matrix is built from ``tx_counts @ catalog.tx2junctions``
    and attached directly (stands in for sicelore-native or
    :func:`sclr.bam.derive_junction_matrix`-built output).
    """
    import mudata
    import pandas as pd
    import scipy.sparse as sp
    from anndata import AnnData


    gtf = tmp_path / "se.gtf"
    gtf.write_text(_SE_GTF)
    cat = TranscriptCatalog.from_gtf(gtf)
    cat.detect_events()

    n_cells = 20
    cell_names = [f"c_{i}" for i in range(n_cells)]
    tx_ids = list(cat.transcripts.index)
    gene_ad = AnnData(
        X=sp.csr_matrix(np.random.default_rng(0).poisson(5, size=(n_cells, 1)).astype(np.float32)),
        obs=pd.DataFrame(index=cell_names),
        var=pd.DataFrame(index=["G1"]),
    )
    tx_X = sp.csr_matrix(np.random.default_rng(1).poisson(8, size=(n_cells, len(tx_ids))).astype(np.float32))
    tx_ad = AnnData(
        X=tx_X,
        obs=pd.DataFrame(index=cell_names),
        var=pd.DataFrame({"gene_id": ["G1"] * len(tx_ids)}, index=tx_ids),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad}, catalog=cat)
    ld.mod["gene"].obs["cluster"] = ["A"] * (n_cells // 2) + ["B"] * (n_cells - n_cells // 2)

    JC = sp.csr_matrix(tx_X @ cat.tx2junctions.astype(np.float32))
    jc_ad = AnnData(
        X=JC,
        obs=pd.DataFrame(index=cell_names),
        var=cat.junctions.copy(),
    )
    with mudata.set_options(pull_on_update=False):
        ld.mod["junction"] = jc_ad
        ld.update()

    pp.compute_psi(ld, min_total=0)
    return ld


# ===========================================================================
# sashimi
# ===========================================================================


class TestSashimi:
    def test_returns_ggplot(self, ldata_with_junction):
        from ggplot2_py.plot import GGPlot, ggplot_build
        p = pl.sashimi(
            ldata_with_junction, gene="G1", groupby="cluster",
            min_junction_reads=0,
        )
        assert isinstance(p, GGPlot)
        built = ggplot_build(p)  # junction arc layer builds
        assert any((d is not None and not d.empty) for d in built.data)

    def test_arc_layer_present(self, ldata_with_junction):
        # arcs only; the gene model is composed by pl.browser
        from ggplot2_py.plot import ggplot_build
        p = pl.sashimi(
            ldata_with_junction, gene="G1", groupby="cluster",
            min_junction_reads=0,
        )
        built = ggplot_build(p)
        assert len(built.data) >= 1

    def test_arcs_span_the_intron_half_open(self, ldata_with_junction):
        import pandas as pd

        from sclr.pl.junction import _junction_df

        cat = ldata_with_junction.catalog
        counts = pd.DataFrame(
            np.ones((1, cat.junctions.shape[0])), index=["A"], columns=cat.junctions.index,
        )
        df = _junction_df(cat, counts, min_junction_reads=0)
        junctions = cat.junctions.loc[df["junction"]]
        assert (df["xstart"].to_numpy() == junctions["start"].to_numpy()).all()
        assert (df["xend"].to_numpy() == junctions["end"].to_numpy() + 1).all()

    def test_no_junctions_for_gene_raises(self, ldata_with_junction):
        # filter at unreachable threshold so nothing passes
        with pytest.raises(ValueError, match="read support"):
            pl.sashimi(
                ldata_with_junction, gene="G1", groupby="cluster",
                min_junction_reads=10**9,
            )

    def test_no_junction_modality_raises(self, gene_adata, tx_adata, minimal_catalog):
        ld = LongData(
            {"gene": gene_adata, "transcript": tx_adata}, catalog=minimal_catalog
        )
        with pytest.raises(ValueError, match="modality 'junction' not present"):
            pl.sashimi(ld, gene="ENSG00000000", groupby="cluster")


# ===========================================================================
# junction_arc
# ===========================================================================


class TestJunctionArc:
    def test_returns_ggplot(self, ldata_with_junction):
        from ggplot2_py.plot import GGPlot, ggplot_build
        p = pl.junction_arc(
            ldata_with_junction, region="chr1:100-1000",
            groupby="cluster", min_junction_reads=0,
        )
        assert isinstance(p, GGPlot)
        ggplot_build(p)

    def test_malformed_region_raises(self, ldata_with_junction):
        with pytest.raises(ValueError, match="region"):
            pl.junction_arc(
                ldata_with_junction, region="not-a-region",
                groupby="cluster",
            )

    def test_region_with_no_junctions_raises(self, ldata_with_junction):
        with pytest.raises(ValueError, match="no junctions in region"):
            pl.junction_arc(
                ldata_with_junction, region="chrZ:1-100",
                groupby="cluster",
            )


# ===========================================================================
# psi_matrix
# ===========================================================================


class TestPsiMatrix:
    def test_returns_axes_per_cell(self, ldata_with_junction):
        ax = pl.psi_matrix(
            ldata_with_junction, event_type=None, n_top=10, show=False,
        )
        assert ax is not None
        plt.close(ax.figure)

    def test_grouped_mean(self, ldata_with_junction):
        ax = pl.psi_matrix(
            ldata_with_junction, event_type=None, groupby="cluster",
            n_top=10, show=False,
        )
        # n_groups = 2 → 2 rows in heatmap
        assert ax is not None
        plt.close(ax.figure)

    def test_grouped_events_by_groups_orientation(self, ldata_with_junction):
        ax = pl.psi_matrix(
            ldata_with_junction, event_type=None, groupby="cluster",
            orientation="events_by_groups", n_top=10, show=False,
        )
        assert [t.get_text() for t in ax.get_xticklabels()] == ["A", "B"]
        assert len(ax.get_yticklabels()) >= 1
        plt.close(ax.figure)

    def test_invalid_n_top_raises(self, ldata_with_junction):
        with pytest.raises(ValueError, match="n_top"):
            pl.psi_matrix(ldata_with_junction, n_top=0, show=False)

    def test_no_event_modality_raises(self, gene_adata, tx_adata):
        ld = LongData({"gene": gene_adata, "transcript": tx_adata})
        with pytest.raises(ValueError, match="modality 'event' not present"):
            pl.psi_matrix(ld, show=False)

    def test_unknown_event_type_raises(self, ldata_with_junction):
        with pytest.raises(ValueError, match="no events of type"):
            pl.psi_matrix(ldata_with_junction, event_type="MX", show=False)
