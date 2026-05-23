"""Tests for ``sclr.bam.intra_read_coupling`` and the matching
``sclr.pl.intra_read_coupling_heatmap`` plot.

Approach
--------
Build a tiny synthetic catalog with **one gene G** carrying **3
cassette exons**, which yields **3 SE events**.

  Gene layout (1-based GTF inclusive):
    exon 0 :  100 - 199
    exon 1 :  300 - 399   (cassette A → event A)
    exon 2 :  500 - 599   (cassette B → event B)
    exon 3 :  700 - 799   (cassette C → event C)
    exon 4 :  900 - 999

  Four transcripts encoding all 8 inclusion / exclusion combinations
  (we use only the 4 we need to make every event observable):

    tx_111  includes A, B, C  → all 3 cassettes in
    tx_000  skips    A, B, C  → all 3 cassettes out
    tx_110  includes A, B; skips C
    tx_001  skips A, B; includes C
    (and so on as needed)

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

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

pysam = pytest.importorskip("pysam")  # noqa: E402

from sclr import LongData, TranscriptCatalog, bam  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic catalog
# ---------------------------------------------------------------------------

REF_NAME = "chr1"
REF_LEN = 2000
CELLS = ["cell_0001-1", "cell_0002-1", "cell_0003-1"]
RAW_BCS = ["cell_0001", "cell_0002", "cell_0003"]


def _make_se_catalog() -> TranscriptCatalog:
    """Catalog with 5 exons → 4 cassette transcripts → 3 SE events."""
    genes = pd.DataFrame(
        {
            "chrom": ["chr1"],
            "start": [100],
            "end": [999],
            "strand": ["+"],
            "biotype": ["protein_coding"],
            "name": ["G"],
        },
        index=pd.Index(["G"], name="gene_id"),
    )
    # Four transcripts. Inclusion bits IxJxK encode (cassette A, B, C).
    tx_patterns = {
        "TX_111": [0, 1, 2, 3, 4],  # all exons
        "TX_110": [0, 1, 2, 4],     # skip C
        "TX_001": [0, 3, 4],        # skip A, B
        "TX_000": [0, 4],           # skip all 3 cassettes
    }
    exon_coords = [
        (100, 199),  # 0
        (300, 399),  # 1 (cassette A)
        (500, 599),  # 2 (cassette B)
        (700, 799),  # 3 (cassette C)
        (900, 999),  # 4
    ]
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
            "gene_ids_all": ["G"] * len(j_keys),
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


def _make_header():
    return {"HD": {"VN": "1.6", "SO": "coordinate"},
            "SQ": [{"SN": REF_NAME, "LN": REF_LEN}]}


def _make_read(name, ref_start_0based, cigar, cb, ub, *, mapq=40):
    a = pysam.AlignedSegment()
    a.query_name = name
    # Reference span from CIGAR — pysam needs SEQ length to match the
    # M/X/= consumption sum. We don't care about base identities, just
    # block structure.
    n_query = _query_len_from_cigar(cigar)
    a.query_sequence = "A" * n_query
    a.flag = 0
    a.reference_id = 0
    a.reference_start = ref_start_0based
    a.mapping_quality = mapq
    a.cigarstring = cigar
    a.query_qualities = pysam.qualitystring_to_array("I" * n_query)
    a.set_tag("CB", cb)
    a.set_tag("UB", ub)
    return a


def _query_len_from_cigar(cigar: str) -> int:
    """Sum of M/I/S/=/X length tokens (everything that consumes query)."""
    consume = set("MIS=X")
    total = 0
    num = ""
    for ch in cigar:
        if ch.isdigit():
            num += ch
        else:
            length = int(num)
            num = ""
            if ch in consume:
                total += length
    return total


def _cigar_for_intron_chain(exon_indices, exon_coords):
    """Build a CIGAR string and reference_start for a transcript that
    spans the given exon indices.

    Each exon contributes an M op of its full length;
    each intron between consecutive exons contributes an N op.

    Returns (ref_start_0based, cigar_string).
    """
    ref_start_0b = exon_coords[exon_indices[0]][0] - 1
    parts = []
    prev_end = None
    for i, idx in enumerate(exon_indices):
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
    exon_coords = [(100, 199), (300, 399), (500, 599), (700, 799), (900, 999)]
    patterns = {
        "TX_111": ([0, 1, 2, 3, 4], 60),
        "TX_110": ([0, 1, 2, 4],    60),
        "TX_001": ([0, 3, 4],       60),
        "TX_000": ([0, 4],          60),
    }
    reads = []
    umi_counter = 0
    for tid, (indices, n) in patterns.items():
        ref_start_0b, cigar = _cigar_for_intron_chain(indices, exon_coords)
        for i in range(n):
            cb = CELLS[i % 3]
            cb_raw = RAW_BCS[i % 3]
            ub = f"UMI{umi_counter:06d}"
            umi_counter += 1
            reads.append(_make_read(
                name=f"{tid}_r{i:03d}",
                ref_start_0based=ref_start_0b,
                cigar=cigar,
                cb=cb_raw,  # raw form (no -1)
                ub=ub,
            ))
    reads.sort(key=lambda r: r.reference_start)
    bam_path = tmp_path / "coupling.bam"
    with pysam.AlignmentFile(str(bam_path), "wb", header=_make_header()) as bf:
        for r in reads:
            bf.write(r)
    sorted_path = tmp_path / "coupling.sorted.bam"
    pysam.sort("-o", str(sorted_path), str(bam_path))
    pysam.index(str(sorted_path))
    return sorted_path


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
    return ld


# ===========================================================================
# bam.intra_read_coupling — contract
# ===========================================================================


class TestIntraReadCoupling:

    def test_runs_and_writes_payload(self, ldata_for_coupling, coupling_bam):
        df = bam.intra_read_coupling(
            ldata_for_coupling, str(coupling_bam),
            min_reads_per_pair=10,
        )
        assert isinstance(df, pd.DataFrame)
        assert len(df) >= 1
        assert "intra_read_coupling" in ldata_for_coupling.uns
        payload = ldata_for_coupling.uns["intra_read_coupling"]
        assert payload["schema_version"] == "1.0"
        assert "results" in payload
        # 3 SE events → 3 pairs
        assert payload["summary"]["n_genes_tested"] == 1

    def test_required_columns(self, ldata_for_coupling, coupling_bam):
        df = bam.intra_read_coupling(
            ldata_for_coupling, str(coupling_bam),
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
        """Event pair A↔B (co-included in TX_111/TX_110, co-excluded in
        TX_001/TX_000) should have phi close to +1."""
        df = bam.intra_read_coupling(
            ldata_for_coupling, str(coupling_bam),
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
            ldata_for_coupling, str(coupling_bam),
            min_reads_per_pair=10,
        )
        assert df["p_adj"].between(0, 1).all()
        # BH-adjusted p_adj must be >= raw p_value entry-wise
        assert (df["p_adj"] >= df["p_value"] - 1e-9).all()

    def test_event_types_filter(self, ldata_for_coupling, coupling_bam):
        df = bam.intra_read_coupling(
            ldata_for_coupling, str(coupling_bam),
            min_reads_per_pair=10, event_types=["SE"],
        )
        assert (df["event_i_type"] == "SE").all()
        assert (df["event_j_type"] == "SE").all()

    def test_genes_filter(self, ldata_for_coupling, coupling_bam):
        df = bam.intra_read_coupling(
            ldata_for_coupling, str(coupling_bam),
            min_reads_per_pair=10, genes=["G"],
        )
        gene_ids = set(df.index.get_level_values("gene_id"))
        assert gene_ids == {"G"}

    def test_no_catalog_raises(self, ldata_for_coupling, coupling_bam):
        from sclr._exceptions import CatalogError
        del ldata_for_coupling.uns["catalog"]
        with pytest.raises(CatalogError, match="no catalog"):
            bam.intra_read_coupling(
                ldata_for_coupling, str(coupling_bam),
            )

    def test_no_events_raises(self, ldata_for_coupling, coupling_bam):
        from sclr._exceptions import CatalogError
        ldata_for_coupling.catalog.events = None
        with pytest.raises(CatalogError, match="no events"):
            bam.intra_read_coupling(
                ldata_for_coupling, str(coupling_bam),
            )

    def test_min_events_per_gene_below_2_raises(
        self, ldata_for_coupling, coupling_bam,
    ):
        from sclr._exceptions import ValidationError
        with pytest.raises(ValidationError, match="min_events_per_gene"):
            bam.intra_read_coupling(
                ldata_for_coupling, str(coupling_bam),
                min_events_per_gene=1,
            )

    def test_unknown_gene_filter_raises(
        self, ldata_for_coupling, coupling_bam,
    ):
        from sclr._exceptions import ValidationError
        with pytest.raises(ValidationError, match="not in the\n.*catalog|< 2 events"):
            bam.intra_read_coupling(
                ldata_for_coupling, str(coupling_bam),
                genes=["NONEXISTENT_GENE"],
            )

    def test_chi2_method(self, ldata_for_coupling, coupling_bam):
        df = bam.intra_read_coupling(
            ldata_for_coupling, str(coupling_bam),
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
            ldata_for_coupling, str(coupling_bam),
            min_reads_per_pair=10, write=False,
        )
        assert "intra_read_coupling" not in ldata_for_coupling.uns
        assert len(df) >= 1


# ===========================================================================
# pl.intra_read_coupling_heatmap
# ===========================================================================


class TestHeatmap:

    def _run(self, ldata, bam_path):
        bam.intra_read_coupling(
            ldata, str(bam_path), min_reads_per_pair=10,
        )
        return ldata

    def test_returns_axes(self, ldata_for_coupling, coupling_bam):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from sclr.pl import intra_read_coupling_heatmap

        ld = self._run(ldata_for_coupling, coupling_bam)
        ax = intra_read_coupling_heatmap(ld, "G", show=False)
        assert ax is not None
        # 3 events → 3x3 imshow; assert image exists
        assert any(getattr(a, "get_array", lambda: None)() is not None
                   for a in ax.get_images())
        plt.close(ax.figure)

    def test_unknown_gene_raises(self, ldata_for_coupling, coupling_bam):
        from sclr._exceptions import ValidationError
        from sclr.pl import intra_read_coupling_heatmap
        self._run(ldata_for_coupling, coupling_bam)
        with pytest.raises(ValidationError, match="not in results"):
            intra_read_coupling_heatmap(
                ldata_for_coupling, "BOGUS_GENE", show=False,
            )

    def test_no_payload_raises(self, ldata_for_coupling):
        from sclr._exceptions import ValidationError
        from sclr.pl import intra_read_coupling_heatmap
        # Payload never written
        ldata_for_coupling.uns.pop("intra_read_coupling", None)
        with pytest.raises(ValidationError, match="not found"):
            intra_read_coupling_heatmap(
                ldata_for_coupling, "G", show=False,
            )

    def test_log_or_value(self, ldata_for_coupling, coupling_bam):
        from sclr.pl import intra_read_coupling_heatmap
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self._run(ldata_for_coupling, coupling_bam)
        ax = intra_read_coupling_heatmap(
            ldata_for_coupling, "G", value="log_or", show=False,
        )
        assert ax is not None
        plt.close(ax.figure)

    def test_mi_value(self, ldata_for_coupling, coupling_bam):
        from sclr.pl import intra_read_coupling_heatmap
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self._run(ldata_for_coupling, coupling_bam)
        ax = intra_read_coupling_heatmap(
            ldata_for_coupling, "G", value="mi", show=False,
        )
        assert ax is not None
        plt.close(ax.figure)

    def test_raster_without_bam_raises(
        self, ldata_for_coupling, coupling_bam,
    ):
        from sclr._exceptions import ValidationError
        from sclr.pl import intra_read_coupling_heatmap
        self._run(ldata_for_coupling, coupling_bam)
        with pytest.raises(ValidationError, match="requires bam_paths"):
            intra_read_coupling_heatmap(
                ldata_for_coupling, "G",
                show_read_raster=True, show=False,
            )

    def test_raster_renders(self, ldata_for_coupling, coupling_bam):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sclr.pl import intra_read_coupling_heatmap
        self._run(ldata_for_coupling, coupling_bam)
        fig = intra_read_coupling_heatmap(
            ldata_for_coupling, "G",
            show_read_raster=True, bam_paths=str(coupling_bam),
            show=False,
        )
        from matplotlib.figure import Figure
        assert isinstance(fig, Figure)
        # Two stacked panels: heatmap + raster
        assert len(fig.axes) >= 2
        plt.close(fig)
