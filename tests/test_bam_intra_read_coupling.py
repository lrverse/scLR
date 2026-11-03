"""Tests for ``sclr.bam.intra_read_coupling`` and ``sclr.pl.intra_read_coupling_heatmap``.

Approach
--------
Build a tiny synthetic catalog with **one gene G** carrying **3
cassette exons** between constitutive ones, which yields **3 SE events**
(an SE needs a transcript splicing its two flanking exons together, so
the cassettes are not adjacent).

  Gene layout (1-based GTF inclusive):
    exon 0 :  100 - 199
    exon 1 :  300 - 399   (cassette A → event A)
    exon 2 :  500 - 599
    exon 3 :  700 - 799   (cassette B → event B)
    exon 4 :  900 - 999
    exon 5 : 1100 - 1199  (cassette C → event C)
    exon 6 : 1300 - 1399

  Four transcripts, every event observable on every molecule:

    tx_111  includes A, B, C
    tx_000  skips    A, B, C
    tx_110  includes A, B; skips C
    tx_001  skips A, B; includes C

Then we synthesize **N long reads per molecule pattern** with the
appropriate CIGAR-N intron set, write a sorted indexed BAM, and call
:func:`sclr.bam.intra_read_coupling`. The expected coupling pattern is
known:

  - A ↔ B strongly correlated  (positive phi)
    because tx_111 + tx_110 + tx_000 dominate and they all have
    A=B (only tx_001 disagrees, which is the negative test set).
  - A ↔ C  uncorrelated (mixed pattern across tx_001 / tx_110)
  - B ↔ C  uncorrelated (same)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

pytest.importorskip("pysam")

from sclr import LongData, TranscriptCatalog, bam
from tests._fixtures.bam import write_bam

# ---------------------------------------------------------------------------
# Synthetic catalog
# ---------------------------------------------------------------------------

CELLS = ["cell_0001-1", "cell_0002-1", "cell_0003-1"]
RAW_BCS = ["cell_0001", "cell_0002", "cell_0003"]
EXON_COORDS = [(100, 199), (300, 399), (500, 599), (700, 799), (900, 999), (1100, 1199), (1300, 1399)]
# inclusion bits of cassettes A, B, C
TX_PATTERNS = {
    "TX_111": [0, 1, 2, 3, 4, 5, 6],
    "TX_110": [0, 1, 2, 3, 4, 6],
    "TX_001": [0, 2, 4, 5, 6],
    "TX_000": [0, 2, 4, 6],
}


def _make_se_catalog() -> TranscriptCatalog:
    """Catalog with 5 exons → 4 cassette transcripts → 3 SE events."""
    genes = pd.DataFrame(
        {
            "chrom": ["chr1"],
            "start": [100],
            "end": [1399],
            "strand": ["+"],
            "biotype": ["protein_coding"],
            "name": ["G"],
        },
        index=pd.Index(["G"], name="gene_id"),
    )
    tx_patterns, exon_coords = TX_PATTERNS, EXON_COORDS
    tx_rows = []
    exon_rows = []
    for tid, indices in tx_patterns.items():
        first_s = exon_coords[indices[0]][0]
        last_e = exon_coords[indices[-1]][1]
        length = sum(e - s + 1 for s, e in (exon_coords[i] for i in indices))
        tx_rows.append({
            "gene_id": "G",
            "chrom": "chr1",
            "start": first_s,
            "end": last_e,
            "strand": "+",
            "length": length,
            "biotype": "protein_coding",
        })
        for k, ei in enumerate(indices):
            s, e = exon_coords[ei]
            exon_rows.append({
                "tx_id": tid,
                "exon_number": k + 1,
                "chrom": "chr1",
                "start": s,
                "end": e,
                "strand": "+",
            })
    transcripts = pd.DataFrame(tx_rows, index=pd.Index(list(tx_patterns), name="tx_id"))
    exons = pd.DataFrame(exon_rows)

    # Build all junctions across all transcripts (intron-inclusive 1-based).
    j_rows: dict[tuple[str, int, int, str], int] = {}
    tx2j_rows = []
    for tid, indices in tx_patterns.items():
        for k in range(len(indices) - 1):
            up_end = exon_coords[indices[k]][1]
            dn_start = exon_coords[indices[k + 1]][0]
            intron_start = up_end + 1
            intron_end = dn_start - 1
            key = ("chr1", intron_start, intron_end, "+")
            if key not in j_rows:
                j_rows[key] = len(j_rows)
            tx2j_rows.append((tid, key))
    j_keys = sorted(j_rows.keys(), key=lambda k: (k[1], k[2]))
    j_index = [f"chr1:{s}-{e}:+" for c, s, e, st in j_keys]
    junctions = pd.DataFrame(
        {
            "chrom": ["chr1"] * len(j_keys),
            "start": [s for c, s, e, st in j_keys],
            "end": [e for c, s, e, st in j_keys],
            "strand": ["+"] * len(j_keys),
            "motif": ["GT-AG"] * len(j_keys),
            "canonical": [True] * len(j_keys),
            "novel": [False] * len(j_keys),
            "gene_id": ["G"] * len(j_keys),
            "gene_ids_all": [["G"]] * len(j_keys),
            "donor_site": [s for c, s, e, st in j_keys],
            "acceptor_site": [e for c, s, e, st in j_keys],
        },
        index=pd.Index(j_index, name="junction_id"),
    )

    tx_ids = list(tx_patterns)
    key_to_jix = {key: i for i, key in enumerate(j_keys)}
    rows = []
    cols = []
    data = []
    for tid, key in tx2j_rows:
        rows.append(tx_ids.index(tid))
        cols.append(key_to_jix[key])
        data.append(True)
    tx2junctions = sp.csr_matrix(
        (data, (rows, cols)),
        shape=(len(tx_ids), len(j_keys)),
        dtype=bool,
    )

    cat = TranscriptCatalog(
        genes=genes,
        transcripts=transcripts,
        exons=exons,
        junctions=junctions,
        tx2junctions=tx2junctions,
    )
    cat.detect_events()
    return cat


# ---------------------------------------------------------------------------
# Synthetic BAM
# ---------------------------------------------------------------------------


def _cigar_for_intron_chain(exon_indices, exon_coords):
    """Build a CIGAR string and reference_start for a transcript spanning the given exons.

    Each exon contributes an M op of its full length;
    each intron between consecutive exons contributes an N op.

    Returns (ref_start_0based, cigar_string).
    """
    ref_start_0b = exon_coords[exon_indices[0]][0] - 1
    parts = []
    prev_end = None
    for _i, idx in enumerate(exon_indices):
        s, e = exon_coords[idx]
        if prev_end is not None:
            intron = s - prev_end - 1
            parts.append(f"{intron}N")
        parts.append(f"{e - s + 1}M")
        prev_end = e
    return ref_start_0b, "".join(parts)


@pytest.fixture
def coupling_bam(tmp_path):
    """Synthesize reads from 4 transcript patterns and write an indexed BAM.

    Read counts are chosen so:
      - A ↔ B: strong positive coupling (most molecules co-include or co-skip)
      - A ↔ C: ~independent
      - B ↔ C: ~independent
    """
    reads = []
    umi_counter = 0
    for tid, indices in TX_PATTERNS.items():
        ref_start_0b, cigar = _cigar_for_intron_chain(indices, EXON_COORDS)
        for i in range(60):
            cb_raw = RAW_BCS[i % 3]
            ub = f"UMI{umi_counter:06d}"
            umi_counter += 1
            reads.append({
                "name": f"{tid}_r{i:03d}",
                "ref_start_0based": ref_start_0b,
                "cigar": cigar,
                "cb": cb_raw,  # raw form (no -1)
                "ub": ub,
            })
    return write_bam(tmp_path / "coupling.bam", reads)


@pytest.fixture
def ldata_for_coupling(coupling_bam):
    cat = _make_se_catalog()
    obs = pd.DataFrame(index=CELLS)
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((3, 1), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=["G"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones((3, 4), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(
            {"gene_id": ["G", "G", "G", "G"]},
            index=["TX_111", "TX_110", "TX_001", "TX_000"],
        ),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad}, catalog=cat)
    ld.obs["raw_barcode"] = RAW_BCS
    ld.add_bam(str(coupling_bam), sample_name="sample1")
    return ld


# ===========================================================================
# bam.intra_read_coupling — contract
# ===========================================================================


class TestIntraReadCoupling:

    def test_runs_and_writes_payload(self, ldata_for_coupling, coupling_bam):
        df = bam.intra_read_coupling(
            ldata_for_coupling,
            min_reads_per_pair=10,
        )
        assert isinstance(df, pd.DataFrame)
        assert len(df) >= 1
        assert "intra_read_coupling" in ldata_for_coupling.uns
        payload = ldata_for_coupling.uns["intra_read_coupling"]
        assert "results" in payload["tables"]
        # 3 SE events → 3 pairs
        assert payload["summary"]["n_genes_tested"] == 1

    def test_required_columns(self, ldata_for_coupling, coupling_bam):
        df = bam.intra_read_coupling(
            ldata_for_coupling,
            min_reads_per_pair=10, compute_mi=True,
        )
        for col in (
            "n_observed", "n_11", "n_10", "n_01", "n_00",
            "odds_ratio", "log_odds_ratio", "phi",
            "mutual_information", "p_value", "p_adj",
            "event_i_type", "event_j_type",
        ):
            assert col in df.columns, f"missing {col}"

    def test_strong_coupling_pair_has_high_phi(
        self, ldata_for_coupling, coupling_bam,
    ):
        """Event pair A↔B has phi close to +1.

        It is co-included in TX_111/TX_110 and co-excluded in TX_001/TX_000.
        """
        df = bam.intra_read_coupling(
            ldata_for_coupling,
            min_reads_per_pair=10,
        )
        # Pick the pair with the largest |phi|
        phis = df["phi"].abs()
        top_pair = phis.idxmax()
        assert phis.loc[top_pair] >= 0.7, (
            f"strongest pair phi={phis.loc[top_pair]:.3f}, expected ≥ 0.7"
        )

    def test_bh_fdr_applied(self, ldata_for_coupling, coupling_bam):
        df = bam.intra_read_coupling(
            ldata_for_coupling,
            min_reads_per_pair=10,
        )
        assert df["p_adj"].between(0, 1).all()
        # BH-adjusted p_adj must be >= raw p_value entry-wise
        assert (df["p_adj"] >= df["p_value"] - 1e-9).all()

    def test_event_types_filter(self, ldata_for_coupling, coupling_bam):
        df = bam.intra_read_coupling(
            ldata_for_coupling,
            min_reads_per_pair=10, event_types=["SE"],
        )
        assert (df["event_i_type"] == "SE").all()
        assert (df["event_j_type"] == "SE").all()

    def test_events_with_identical_junctions_enter_once(self, ldata_for_coupling, coupling_bam):
        ev = ldata_for_coupling.catalog.events
        twin = ev.iloc[[0]].rename(index=lambda i: f"{i}_twin")
        ldata_for_coupling.catalog.events = pd.concat([ev, twin])
        df = bam.intra_read_coupling(ldata_for_coupling, min_reads_per_pair=10)
        tested = set(df.index.get_level_values("event_i")) | set(df.index.get_level_values("event_j"))
        assert tested == set(ev.index)

    def test_genes_filter(self, ldata_for_coupling, coupling_bam):
        df = bam.intra_read_coupling(
            ldata_for_coupling,
            min_reads_per_pair=10, genes=["G"],
        )
        gene_ids = set(df.index.get_level_values("gene_id"))
        assert gene_ids == {"G"}

    def test_no_catalog_raises(self, ldata_for_coupling, coupling_bam):
        ldata_for_coupling.catalog = None
        with pytest.raises(ValueError, match="no catalog"):
            bam.intra_read_coupling(
                ldata_for_coupling,
            )

    def test_no_events_raises(self, ldata_for_coupling, coupling_bam):
        ldata_for_coupling.catalog.events = None
        with pytest.raises(ValueError, match="no events"):
            bam.intra_read_coupling(
                ldata_for_coupling,
            )

    def test_min_events_per_gene_below_2_raises(
        self, ldata_for_coupling, coupling_bam,
    ):
        with pytest.raises(ValueError, match="min_events_per_gene"):
            bam.intra_read_coupling(
                ldata_for_coupling,
                min_events_per_gene=1,
            )

    def test_unknown_gene_filter_raises(
        self, ldata_for_coupling, coupling_bam,
    ):
        with pytest.raises(ValueError, match="not in the catalog"):
            bam.intra_read_coupling(
                ldata_for_coupling,
                genes=["NONEXISTENT_GENE"],
            )

    def test_requested_gene_with_too_few_events_is_skipped(self, ldata_for_coupling, coupling_bam):
        df = bam.intra_read_coupling(ldata_for_coupling, genes=["G"], min_events_per_gene=4,
                                     min_reads_per_pair=10)
        assert df.empty

    def test_chi2_method(self, ldata_for_coupling, coupling_bam):
        df = bam.intra_read_coupling(
            ldata_for_coupling,
            min_reads_per_pair=10, method="chi2",
        )
        # chi² is undefined for degenerate 2×2 tables (zero margin) —
        # those entries are NaN by design. Just check that at least one
        # finite p was produced and that all finite ones are in [0, 1].
        finite = df["p_value"].dropna()
        assert len(finite) >= 1, "no finite chi² p-values produced"
        assert finite.between(0, 1).all()

    def test_write_false_does_not_attach(
        self, ldata_for_coupling, coupling_bam,
    ):
        # Ensure the key isn't there beforehand.
        ldata_for_coupling.uns.pop("intra_read_coupling", None)
        df = bam.intra_read_coupling(
            ldata_for_coupling,
            min_reads_per_pair=10, write=False,
        )
        assert "intra_read_coupling" not in ldata_for_coupling.uns
        assert len(df) >= 1


# ===========================================================================
# pl.intra_read_coupling_heatmap
# ===========================================================================


class TestHeatmap:

    def _run(self, ldata):
        bam.intra_read_coupling(
            ldata, min_reads_per_pair=10,
        )
        return ldata

    def test_returns_axes(self, ldata_for_coupling, coupling_bam):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from sclr.pl import intra_read_coupling_heatmap

        ld = self._run(ldata_for_coupling)
        ax = intra_read_coupling_heatmap(ld, "G", show=False)
        assert ax is not None
        # 3 events → 3x3 imshow; assert image exists
        assert any(getattr(a, "get_array", lambda: None)() is not None
                   for a in ax.get_images())
        plt.close(ax.figure)

    def test_unknown_gene_raises(self, ldata_for_coupling, coupling_bam):
        from sclr.pl import intra_read_coupling_heatmap
        self._run(ldata_for_coupling)
        with pytest.raises(ValueError, match="not in results"):
            intra_read_coupling_heatmap(
                ldata_for_coupling, "BOGUS_GENE", show=False,
            )

    def test_no_payload_raises(self, ldata_for_coupling):
        from sclr.pl import intra_read_coupling_heatmap
        # Payload never written
        ldata_for_coupling.uns.pop("intra_read_coupling", None)
        with pytest.raises(ValueError, match="not found"):
            intra_read_coupling_heatmap(
                ldata_for_coupling, "G", show=False,
            )

    def test_log_or_value(self, ldata_for_coupling, coupling_bam):
        import matplotlib

        from sclr.pl import intra_read_coupling_heatmap
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self._run(ldata_for_coupling)
        ax = intra_read_coupling_heatmap(
            ldata_for_coupling, "G", value="log_or", show=False,
        )
        assert ax is not None
        plt.close(ax.figure)

    def test_mi_value(self, ldata_for_coupling, coupling_bam):
        import matplotlib

        from sclr.pl import intra_read_coupling_heatmap
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self._run(ldata_for_coupling)
        ax = intra_read_coupling_heatmap(
            ldata_for_coupling, "G", value="mi", show=False,
        )
        assert ax is not None
        plt.close(ax.figure)

    def test_raster_renders(self, ldata_for_coupling, coupling_bam):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from sclr.pl import intra_read_coupling_heatmap
        self._run(ldata_for_coupling)
        fig = intra_read_coupling_heatmap(
            ldata_for_coupling, "G",
            show_read_raster=True,
            show=False,
        )
        from matplotlib.figure import Figure
        assert isinstance(fig, Figure)
        # Two stacked panels: heatmap + raster
        assert len(fig.axes) >= 2
        plt.close(fig)


# ===========================================================================
# The within-cell null — coupling beyond cell composition
# ===========================================================================


WITHIN_COLS = ("n_cells_multi", "n_molecules_multi", "phi_within_cell",
               "p_value_within_cell", "p_adj_within_cell")


@pytest.fixture
def composition_bam(tmp_path):
    """Write a BAM where cell 1 holds only TX_111 molecules and cell 2 only TX_000.

    Every event pair is perfectly coupled over the pooled molecules, and
    nothing can move under a within-cell shuffle.
    """
    reads = []
    umi = 0
    for tid, cb_raw in (("TX_111", RAW_BCS[0]), ("TX_000", RAW_BCS[1])):
        ref_start_0b, cigar = _cigar_for_intron_chain(TX_PATTERNS[tid], EXON_COORDS)
        for i in range(40):
            reads.append({"name": f"{tid}_r{i:03d}", "ref_start_0based": ref_start_0b,
                                    "cigar": cigar, "cb": cb_raw, "ub": f"UMI{umi:06d}"})
            umi += 1
    return write_bam(tmp_path / "composition.bam", reads)


@pytest.fixture
def ldata_composition(composition_bam):
    cat = _make_se_catalog()
    obs = pd.DataFrame(index=CELLS)
    gene_ad = AnnData(X=sp.csr_matrix(np.ones((3, 1), dtype=np.float32)), obs=obs,
                      var=pd.DataFrame(index=["G"]))
    tx_ad = AnnData(X=sp.csr_matrix(np.ones((3, 4), dtype=np.float32)), obs=obs,
                    var=pd.DataFrame({"gene_id": ["G"] * 4},
                                     index=["TX_111", "TX_110", "TX_001", "TX_000"]))
    ld = LongData({"gene": gene_ad, "transcript": tx_ad}, catalog=cat)
    ld.obs["raw_barcode"] = RAW_BCS
    ld.add_bam(str(composition_bam), sample_name="sample1")
    return ld


class TestWithinCellNull:
    def test_columns_and_a_real_coupling_survives(self, ldata_for_coupling, coupling_bam):
        df = bam.intra_read_coupling(ldata_for_coupling, min_reads_per_pair=10,
                                     null="within_cell", n_permutations=199)
        for col in WITHIN_COLS:
            assert col in df.columns, f"missing {col}"
        ok = df["p_value_within_cell"].notna()
        assert ok.any()
        assert df.loc[ok, "p_value_within_cell"].between(0, 1).all()
        assert df.loc[ok, "p_adj_within_cell"].between(0, 1).all()
        # reads were dealt to the three cells round-robin, so every cell
        # holds every pattern: the A-B coupling is within-cell coupling
        top = df["phi"].abs().idxmax()
        assert df.loc[top, "n_cells_multi"] == 3
        assert df.loc[top, "p_value_within_cell"] < 0.05
        params = ldata_for_coupling.uns["intra_read_coupling"]["params"]
        assert params["null"] == "within_cell"
        assert params["n_permutations"] == 199

    def test_composition_coupling_is_not_called(self, ldata_composition, composition_bam):
        df = bam.intra_read_coupling(ldata_composition, min_reads_per_pair=10,
                                     null="within_cell", n_permutations=199)
        # with two patterns only, most implied events have an empty margin
        # (phi undefined); every pair that is defined is perfectly coupled
        defined = df[df["phi"].notna()]
        assert len(defined) >= 1
        # pooled: perfect coupling, tiny Fisher p
        assert (defined["phi"].abs() == 1.0).all()
        assert (defined["p_adj"] < 1e-6).all()
        # within cells nothing can move: the permutation null is the observation
        assert (defined["p_value_within_cell"] == 1.0).all()
        assert (defined["n_cells_multi"] == 2).all()

    def test_pooled_default_adds_no_columns(self, ldata_for_coupling, coupling_bam):
        df = bam.intra_read_coupling(ldata_for_coupling, min_reads_per_pair=10)
        assert not any(c in df.columns for c in WITHIN_COLS)

    def test_bad_null_raises(self, ldata_for_coupling, coupling_bam):
        with pytest.raises(ValueError, match="null="):
            bam.intra_read_coupling(ldata_for_coupling, null="per_cell")

    def test_collect_matrix_returns_cells(self, ldata_for_coupling, coupling_bam):
        bam.intra_read_coupling(ldata_for_coupling, min_reads_per_pair=10)
        payload = ldata_for_coupling.uns["intra_read_coupling"]
        events = list(ldata_for_coupling.catalog.events.index)
        m, _ids, cells = bam.collect_read_event_matrix(
            ldata=ldata_for_coupling, gene_id="G", events=events,
            sample_col="sample_name", payload_params=payload["params"], return_cells=True,
        )
        assert m.shape[0] == len(cells)
        assert set(cells) <= set(CELLS)
        m2, _ids2 = bam.collect_read_event_matrix(
            ldata=ldata_for_coupling, gene_id="G", events=events,
            sample_col="sample_name", payload_params=payload["params"],
        )
        assert m2.shape == m.shape
