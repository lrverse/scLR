"""End-to-end BAM-recovery tests using a tiny synthetic indexed BAM.

Approach
--------
We build a 1 kb fake reference with two genes:

  - ``GENE+`` on chr1:101..400  (+ strand)
  - ``GENE-`` on chr1:601..900  (- strand)

We synthesize:

  - 3 cells (``cell_0001/2/3``, 10x suffix ``-1``).
  - For the **editing** test: per-cell A/G mixes at chr1:300 (+ strand,
    so A is unedited, G is edited). Some reads carry a deletion to
    exercise the deletion-or-skip metric.
  - For the **APA** test: reads whose 3' end aligns to one of two
    polyA sites at chr1:400 and chr1:401 (within window).
  - For the **junction** test: spliced reads on the + gene with a
    100 bp CIGAR-N intron.

The BAM is written with explicit CB+UB tags so the same fixture
exercises both the strict 10x tag convention and the strip-regex
plumbing.

Skips entirely if ``pysam`` is absent — we test through the lens of
the public ``sclr.bam.*`` surface.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

pysam = pytest.importorskip("pysam")  # noqa: E402

from sclr import LongData, bam  # noqa: E402


# ---------------------------------------------------------------------------
# Reference + cell fixtures
# ---------------------------------------------------------------------------

REF_NAME = "chr1"
REF_LEN = 2000
CELLS = ["cell_0001-1", "cell_0002-1", "cell_0003-1"]
RAW_BCS = ["cell_0001", "cell_0002", "cell_0003"]


@pytest.fixture
def cell_names_3():
    return list(CELLS)


@pytest.fixture
def ldata3(cell_names_3):
    """Minimal LongData with 3 cells and one each gene/transcript."""
    obs = pd.DataFrame(index=cell_names_3)
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((3, 1), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=["GENE_A"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones((3, 1), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=["ENST_A"]),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad})
    ld.obs["raw_barcode"] = RAW_BCS
    return ld


# ---------------------------------------------------------------------------
# Helpers to write tiny indexed BAMs
# ---------------------------------------------------------------------------


def _make_header(ref_name=REF_NAME):
    return {
        "HD": {"VN": "1.6", "SO": "coordinate"},
        "SQ": [{"SN": ref_name, "LN": REF_LEN}],
    }


def _write_bam(path, reads_data, *, ref_name=REF_NAME):
    """Write reads to a coordinate-sorted, indexed BAM.

    Each item in ``reads_data`` is a kwargs dict for
    ``_make_read``. Reads are sorted by ``reference_start`` before
    writing.
    """
    header = _make_header(ref_name)
    reads = [_make_read(**rd) for rd in reads_data]
    reads.sort(key=lambda r: r.reference_start)
    with pysam.AlignmentFile(str(path), "wb", header=header) as bf:
        for r in reads:
            bf.write(r)
    pysam.sort("-o", str(path) + ".sorted.bam", str(path))
    pysam.index(str(path) + ".sorted.bam")
    # Replace original with sorted version (caller passes ``.sorted.bam`` path).
    from pathlib import Path
    sorted_path = Path(str(path) + ".sorted.bam")
    return sorted_path


def _make_read(
    *,
    name,
    seq,
    ref_start_0based,
    cigar,
    cb,
    ub,
    is_reverse=False,
    mapq=40,
):
    """Construct a single :class:`pysam.AlignedSegment`."""
    a = pysam.AlignedSegment()
    a.query_name = name
    a.query_sequence = seq
    a.flag = 16 if is_reverse else 0
    a.reference_id = 0
    a.reference_start = ref_start_0based
    a.mapping_quality = mapq
    a.cigarstring = cigar
    a.query_qualities = pysam.qualitystring_to_array("I" * len(seq))
    a.set_tag("CB", cb)
    a.set_tag("UB", ub)
    return a


# ---------------------------------------------------------------------------
# editing recovery
# ---------------------------------------------------------------------------


@pytest.fixture
def editing_bam(tmp_path):
    """Reads spanning an editing site at chr1:300 (1-based)."""
    # Site is at 1-based position 300 → ref0 = 299. We place reads with
    # length 50 starting at 280, so the site is at query index 19.
    # Per cell / UMI, we set the base at index 19 to A (unedited) or G
    # (edited) to drive the majority vote.
    def seq_with_base(base, length=50, pos_in_query=19):
        s = ["A"] * length
        s[pos_in_query] = base
        return "".join(s)

    reads = []
    # cell_0001 / U1: 2 reads with A, 1 read with G → unedited wins.
    reads += [
        dict(name=f"r{i}", seq=seq_with_base("A"), ref_start_0based=280,
             cigar="50M", cb="cell_0001", ub="U1")
        for i in range(2)
    ]
    reads.append(
        dict(name="r2", seq=seq_with_base("G"), ref_start_0based=280,
             cigar="50M", cb="cell_0001", ub="U1")
    )
    # cell_0001 / U2: a single read with G → edited.
    reads.append(
        dict(name="r3", seq=seq_with_base("G"), ref_start_0based=280,
             cigar="50M", cb="cell_0001", ub="U2")
    )
    # cell_0002 / U3: 3 reads with G → edited wins.
    reads += [
        dict(name=f"q{i}", seq=seq_with_base("G"), ref_start_0based=280,
             cigar="50M", cb="cell_0002", ub="U3")
        for i in range(3)
    ]
    # cell_0003 / U4: tie A/G → ambiguous (no count).
    reads += [
        dict(name="t0", seq=seq_with_base("A"), ref_start_0based=280,
             cigar="50M", cb="cell_0003", ub="U4"),
        dict(name="t1", seq=seq_with_base("G"), ref_start_0based=280,
             cigar="50M", cb="cell_0003", ub="U4"),
    ]
    # Read with a deletion at the site (CIGAR: 19M 1D 30M). Should be
    # counted toward RN but contribute no base.
    reads.append(
        dict(name="del0", seq="A" * 49, ref_start_0based=280,
             cigar="19M1D30M", cb="cell_0002", ub="U5")
    )

    path = tmp_path / "editing.bam"
    return _write_bam(path, reads)


def test_recover_editing_basic_majority_vote(ldata3, editing_bam):
    ldata3.add_bam(str(editing_bam), sample_name="sample1")
    sites = pd.DataFrame(
        {"chrom": ["chr1"], "pos": [300], "strand": ["+"]},
        index=["chr1:300:+:A>G"],
    )
    adata = bam.recover_editing_from_bam(
        ldata3, sites, write=True
    )
    # Schema
    assert "edited" in adata.layers
    assert "unedited" in adata.layers
    assert adata.X.dtype == np.float32
    # cell_0001: U1 → unedited (A), U2 → edited (G)  →  ratio = 1/2 = 0.5
    # cell_0002: U3 → edited (G); U5 has a deletion (RN=1, no vote) →
    #            edited count = 1, unedited = 0, ratio = 1.0
    # cell_0003: U4 ambiguous → no counts → NaN
    cells = list(adata.obs_names)
    assert cells == CELLS
    i1, i2, i3 = (cells.index(c) for c in CELLS)
    ed = np.asarray(adata.layers["edited"].todense(), dtype=np.int32).ravel()
    un = np.asarray(adata.layers["unedited"].todense(), dtype=np.int32).ravel()
    assert un[i1] == 1
    assert ed[i1] == 1
    assert un[i2] == 0
    assert ed[i2] == 1
    assert un[i3] == 0
    assert ed[i3] == 0
    # Ratio matrix
    ratio = np.asarray(adata.X, dtype=np.float32).ravel()
    assert ratio[i1] == pytest.approx(0.5)
    assert ratio[i2] == pytest.approx(1.0)
    assert np.isnan(ratio[i3])  # ambiguous UMI yields zero coverage → NaN


def test_recover_editing_attaches_to_modality(ldata3, editing_bam):
    ldata3.add_bam(str(editing_bam), sample_name="sample1")
    sites = pd.DataFrame(
        {"chrom": ["chr1"], "pos": [300], "strand": ["+"]},
        index=["chr1:300:+:A>G"],
    )
    bam.recover_editing_from_bam(ldata3, sites)
    assert ("editing" in ldata3.mod)
    assert ldata3.mod["editing"].n_obs == 3
    assert ldata3.mod["editing"].n_vars == 1
    # var contract
    for col in ("chrom", "pos", "strand", "ref_base", "alt_base", "gene_id",
                "transcript_ids", "region", "coverage_min"):
        assert col in ldata3.mod["editing"].var.columns


def test_recover_editing_min_coverage_threshold(ldata3, editing_bam):
    ldata3.add_bam(str(editing_bam), sample_name="sample1")
    sites = pd.DataFrame(
        {"chrom": ["chr1"], "pos": [300], "strand": ["+"]},
        index=["chr1:300:+:A>G"],
    )
    # min_coverage=10 forces all three cells to NaN (none has 10 molecules).
    ad = bam.recover_editing_from_bam(
        ldata3, sites, min_coverage=10, write=False
    )
    assert np.isnan(np.asarray(ad.X)).all()


def test_recover_editing_strand_minus(ldata3, tmp_path):
    """- strand: T == unedited (mirrors A on + strand), C == edited."""
    def seq_with_base(base, length=50, pos_in_query=19):
        s = ["T"] * length
        s[pos_in_query] = base
        return "".join(s)

    reads = []
    # cell_0001 / U1: 3 reads with T → unedited wins.
    reads += [
        dict(name=f"r{i}", seq=seq_with_base("T"), ref_start_0based=280,
             cigar="50M", cb="cell_0001", ub="U1")
        for i in range(3)
    ]
    path = _write_bam(tmp_path / "ed_minus.bam", reads)
    ldata3.add_bam(str(path), sample_name="sample1")
    sites = pd.DataFrame(
        {"chrom": ["chr1"], "pos": [300], "strand": ["-"]},
        index=["chr1:300:-:A>G"],
    )
    ad = bam.recover_editing_from_bam(ldata3, sites, write=False)
    un = np.asarray(ad.layers["unedited"].todense()).ravel()
    ed = np.asarray(ad.layers["edited"].todense()).ravel()
    assert un[0] == 1  # cell_0001 voted unedited
    assert ed[0] == 0
    assert un[1] == ed[1] == 0
    assert un[2] == ed[2] == 0


def test_recover_editing_chrom_map_mismatch_yields_nan(ldata3, editing_bam):
    """A site on an unmapped contig yields no coverage → NaN — does NOT raise."""
    ldata3.add_bam(str(editing_bam), sample_name="sample1")
    sites = pd.DataFrame(
        {"chrom": ["chrUn_foo"], "pos": [300], "strand": ["+"]},
        index=["chrUn_foo:300:+:A>G"],
    )
    ad = bam.recover_editing_from_bam(ldata3, sites, write=False)
    assert np.isnan(np.asarray(ad.X)).all()


def test_recover_editing_bad_strand_raises(ldata3, editing_bam):
    ldata3.add_bam(str(editing_bam), sample_name="sample1")
    sites = pd.DataFrame(
        {"chrom": ["chr1"], "pos": [300], "strand": ["?"]},
        index=["chr1:300:?:A>G"],
    )
    with pytest.raises(ValueError, match="unparseable strand"):
        bam.recover_editing_from_bam(ldata3, sites)


def test_recover_editing_multiple_bams_sum(ldata3, tmp_path):
    """Per-flowcell BAMs (different cells, different samples) accumulate
    into the same output AnnData."""
    def seq_with_base(base, length=50, pos_in_query=19):
        s = ["A"] * length
        s[pos_in_query] = base
        return "".join(s)

    # Two BAMs: BAM 1 carries reads for cell_0001 (sample fc1);
    # BAM 2 carries reads for cell_0002 (sample fc2). Each emits 1
    # G-vote in its respective cell → ed[0]==ed[1]==1.
    r1 = [dict(name="r0", seq=seq_with_base("G"), ref_start_0based=280,
               cigar="50M", cb="cell_0001", ub="U_FC1")]
    r2 = [dict(name="r0", seq=seq_with_base("G"), ref_start_0based=280,
               cigar="50M", cb="cell_0002", ub="U_FC2")]
    p1 = _write_bam(tmp_path / "fc1.bam", r1)
    p2 = _write_bam(tmp_path / "fc2.bam", r2)

    # Tag cell_0003 with fc1 too so every cell has a sample (its BAM
    # carries no reads at the site, so it produces no counts either way).
    ldata3.add_bam(str(p1), sample_name="fc1", cells=[CELLS[0], CELLS[2]])
    ldata3.add_bam(str(p2), sample_name="fc2", cells=[CELLS[1]])

    sites = pd.DataFrame(
        {"chrom": ["chr1"], "pos": [300], "strand": ["+"]},
        index=["chr1:300:+:A>G"],
    )
    ad = bam.recover_editing_from_bam(
        ldata3, sites, write=False
    )
    ed = np.asarray(ad.layers["edited"].todense()).ravel()
    assert ed[0] == 1  # cell_0001 got 1 molecule vote (from fc1)
    assert ed[1] == 1  # cell_0002 got 1 molecule vote (from fc2)


# ---------------------------------------------------------------------------
# APA recovery
# ---------------------------------------------------------------------------


@pytest.fixture
def apa_bam(tmp_path):
    """Reads on the + strand whose 3' end lies near polyA sites at chr1:400 and 1:500."""
    # site_A: chr1:400 (+ strand). Reads with reference_end == 400 (i.e.
    # ref_start=350, CIGAR 50M → reference_end=400, three_prime=399).
    # site_B: chr1:500 (+ strand). Reads with reference_end == 500.
    reads = []
    # cell_0001 / U1: 2 reads → site_A; 1 read site_A different UMI.
    reads += [
        dict(name=f"a{i}", seq="A" * 50, ref_start_0based=350,
             cigar="50M", cb="cell_0001", ub="U1")
        for i in range(2)
    ]
    reads.append(
        dict(name="a2", seq="A" * 50, ref_start_0based=350,
             cigar="50M", cb="cell_0001", ub="U2")
    )
    # cell_0002: 3 reads → site_B (single UMI).
    reads += [
        dict(name=f"b{i}", seq="A" * 50, ref_start_0based=450,
             cigar="50M", cb="cell_0002", ub="U3")
        for i in range(3)
    ]
    # cell_0003: read whose end falls in BETWEEN sites (well outside window).
    reads.append(
        dict(name="c0", seq="A" * 50, ref_start_0based=250,
             cigar="50M", cb="cell_0003", ub="U4")
    )
    return _write_bam(tmp_path / "apa.bam", reads)


def test_recover_apa_basic(ldata3, apa_bam):
    ldata3.add_bam(str(apa_bam), sample_name="sample1")
    sites = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "polya_position": [400, 500],
            "strand": ["+", "+"],
            "gene_id": ["GENE_A", "GENE_A"],
        },
        index=["chr1:400:+", "chr1:500:+"],
    )
    ad = bam.recover_apa_from_bam(ldata3, sites, write=True)
    assert ("apa" in ldata3.mod)
    counts = np.asarray(ad.X.todense(), dtype=np.int32)
    cells = list(ad.obs_names)
    i1, i2, i3 = (cells.index(c) for c in CELLS)
    # cell_0001: 2 UMIs vote site_A → counts[0, site_A] = 2; site_B = 0
    assert counts[i1, 0] == 2
    assert counts[i1, 1] == 0
    # cell_0002: 1 UMI votes site_B → counts[1, site_B] = 1
    assert counts[i2, 0] == 0
    assert counts[i2, 1] == 1
    # cell_0003: out-of-window read → no count anywhere
    assert counts[i3, 0] == 0
    assert counts[i3, 1] == 0
    # Proportion layer: per-gene normalization (only one gene here → site_A
    # alone gets prop=1.0 for cell_0001; site_B gets prop=1.0 for cell_0002).
    prop = np.asarray(ad.layers["proportion"].todense(), dtype=np.float32)
    assert prop[i1, 0] == pytest.approx(1.0)
    assert prop[i2, 1] == pytest.approx(1.0)


def test_recover_apa_var_schema(ldata3, apa_bam):
    ldata3.add_bam(str(apa_bam), sample_name="sample1")
    sites = pd.DataFrame(
        {"chrom": ["chr1"], "polya_position": [400], "strand": ["+"]},
        index=["chr1:400:+"],
    )
    ad = bam.recover_apa_from_bam(ldata3, sites, write=False)
    for col in ("gene_id", "chrom", "polya_position", "strand", "utr_length", "ip_motif"):
        assert col in ad.var.columns


# ---------------------------------------------------------------------------
# junction derivation
# ---------------------------------------------------------------------------


@pytest.fixture
def junction_bam(tmp_path):
    """Spliced reads on chr1: intron at 250-350 (50M 100N 50M)."""
    reads = []
    # cell_0001 / U1: two reads spanning the same junction → 1 molecule vote.
    reads += [
        dict(name=f"j{i}", seq="A" * 100, ref_start_0based=200,
             cigar="50M100N50M", cb="cell_0001", ub="U1")
        for i in range(2)
    ]
    # cell_0002 / U2: one read spanning the same junction.
    reads.append(
        dict(name="j2", seq="A" * 100, ref_start_0based=200,
             cigar="50M100N50M", cb="cell_0002", ub="U2")
    )
    return _write_bam(tmp_path / "junc.bam", reads)


def test_derive_junction_matrix_discovers(ldata3, junction_bam):
    ldata3.add_bam(str(junction_bam), sample_name="sample1")
    ad = bam.derive_junction_matrix(ldata3, write=True)
    assert ("junction" in ldata3.mod)
    assert ad.n_obs == 3
    assert ad.n_vars == 1
    counts = np.asarray(ad.X.todense(), dtype=np.int32).ravel()
    cells = list(ad.obs_names)
    i1, i2, i3 = (cells.index(c) for c in CELLS)
    assert counts[i1] == 1  # 1 molecule (2 reads collapsed)
    assert counts[i2] == 1
    assert counts[i3] == 0
    # var schema
    for col in ("chrom", "start", "end", "strand"):
        assert col in ad.var.columns
    assert ad.var["chrom"].iloc[0] == "chr1"
    # 50M100N50M from 0-based 200: intron bases 250..349 → 1-based inclusive 251..350
    assert int(ad.var["start"].iloc[0]) == 251
    assert int(ad.var["end"].iloc[0]) == 350
    assert ad.var_names[0] == "chr1:251-350:+"


@pytest.fixture
def junction_bam_bare_contig(tmp_path):
    """One spliced read on a BAM whose contig is ``1`` rather than ``chr1``."""
    reads = [dict(name="j0", seq="A" * 100, ref_start_0based=200,
                  cigar="50M100N50M", cb="cell_0001", ub="U1")]
    return _write_bam(tmp_path / "junc_bare.bam", reads, ref_name="1")


def test_derive_junction_matrix_supplied_set_follows_its_chrom_names(
    ldata3, junction_bam_bare_contig,
):
    ldata3.add_bam(str(junction_bam_bare_contig), sample_name="sample1")
    jc = pd.DataFrame(
        {"chrom": ["chr1"], "start": [251], "end": [350], "strand": ["+"]},
        index=["chr1:251-350:+"],
    )
    ad = bam.derive_junction_matrix(ldata3, junctions=jc, write=False)
    assert list(ad.var_names) == ["chr1:251-350:+"]
    assert int(ad.X.sum()) == 1


def test_derive_junction_matrix_catalog_table_round_trips_to_h5lr(
    ldata3, junction_bam, tmp_path,
):
    from lrdata import read_h5lr, write_h5lr

    ldata3.add_bam(str(junction_bam), sample_name="sample1")
    jc = pd.DataFrame(
        {"chrom": ["chr1"], "start": [251], "end": [350], "strand": ["+"],
         "gene_id": ["GENE_A"], "gene_ids_all": [["GENE_A", "GENE_B"]]},
        index=["chr1:251-350:+"],
    )
    ad = bam.derive_junction_matrix(ldata3, junctions=jc, write=True)
    assert "gene_ids_all" not in ad.var.columns   # list-valued: catalog-only
    assert ad.var.loc["chr1:251-350:+", "gene_id"] == "GENE_A"
    write_h5lr(tmp_path / "jc.h5lr", ldata3)
    back = read_h5lr(tmp_path / "jc.h5lr")
    assert list(back.mod["junction"].var_names) == ["chr1:251-350:+"]


@pytest.fixture
def straddling_molecule_bam(tmp_path):
    """One molecule (cell_0001 / U1) whose two reads share the intron
    1101-1200 but start on either side of position 1000."""
    reads = [
        dict(name="a", seq="A" * 950, ref_start_0based=200,
             cigar="900M100N50M", cb="cell_0001", ub="U1"),
        dict(name="b", seq="A" * 100, ref_start_0based=1050,
             cigar="50M100N50M", cb="cell_0001", ub="U1"),
        dict(name="c", seq="A" * 100, ref_start_0based=1050,
             cigar="50M100N50M", cb="cell_0002", ub="U2"),
    ]
    return _write_bam(tmp_path / "straddle.bam", reads)


def test_derive_junction_matrix_parallel_windows_vote_once_per_molecule(
    ldata3, straddling_molecule_bam, monkeypatch,
):
    from sclr.bam import junction as jmod

    monkeypatch.setattr(jmod, "_WINDOW_BP", 1000)  # reads a and b fall in different windows
    ldata3.add_bam(str(straddling_molecule_bam), sample_name="sample1")
    ad = bam.derive_junction_matrix(ldata3, n_jobs=2, write=False)
    assert list(ad.var_names) == ["chr1:1101-1200:+"]
    counts = np.asarray(ad.X.todense()).ravel()
    cells = list(ad.obs_names)
    assert counts[cells.index("cell_0001-1")] == 1
    assert counts[cells.index("cell_0002-1")] == 1
    assert ad.uns["recover_metrics"]["reads_used"] == 3


def test_derive_junction_matrix_min_reads_per_umi_counts_reads_per_molecule(
    ldata3, straddling_molecule_bam,
):
    ldata3.add_bam(str(straddling_molecule_bam), sample_name="sample1")
    ad = bam.derive_junction_matrix(ldata3, min_reads_per_umi=2, write=False)
    counts = np.asarray(ad.X.todense()).ravel()
    cells = list(ad.obs_names)
    assert counts[cells.index("cell_0001-1")] == 1  # two reads
    assert counts[cells.index("cell_0002-1")] == 0  # one read
    assert ad.uns["recover_metrics"]["umi_below_min_reads"] == 1


def test_derive_junction_matrix_supplied_set_unmatched_chroms_raise(
    ldata3, junction_bam_bare_contig,
):
    ldata3.add_bam(str(junction_bam_bare_contig), sample_name="sample1")
    jc = pd.DataFrame(
        {"chrom": ["chrZ"], "start": [251], "end": [350], "strand": ["+"]},
        index=["chrZ:251-350:+"],
    )
    with pytest.raises(ValueError, match="none of the junction chromosomes"):
        bam.derive_junction_matrix(ldata3, junctions=jc, write=False)


def test_derive_junction_matrix_discovery_follows_catalog_chrom_names(
    ldata3, junction_bam_bare_contig, minimal_catalog,
):
    ldata3.catalog = minimal_catalog  # its genes sit on "chr1"
    ldata3.add_bam(str(junction_bam_bare_contig), sample_name="sample1")
    ad = bam.derive_junction_matrix(ldata3, write=False)
    assert list(ad.var_names) == ["chr1:251-350:+"]
    assert str(ad.var["chrom"].iloc[0]) == "chr1"


def test_derive_junction_matrix_with_supplied_set(ldata3, junction_bam):
    ldata3.add_bam(str(junction_bam), sample_name="sample1")
    # Only count one of two junctions when caller supplies the set.
    jc = pd.DataFrame(
        {"chrom": ["chr1", "chr1"], "start": [251, 9000], "end": [350, 9100], "strand": ["+", "+"]},
        index=["chr1:251-350:+", "chr1:9000-9100:+"],
    )
    ad = bam.derive_junction_matrix(ldata3, junctions=jc, write=False)
    assert ad.n_vars == 2
    counts = np.asarray(ad.X.todense(), dtype=np.int32)
    cells = list(ad.obs_names)
    i1 = cells.index(CELLS[0])
    assert counts[i1, 0] == 1  # observed
    assert counts[i1, 1] == 0  # not in BAM


# ---------------------------------------------------------------------------
# Multi-sample containers whose samples recycle the same barcodes
# ---------------------------------------------------------------------------


@pytest.fixture
def ldata_recycled():
    """Two cells from two samples sharing one raw barcode.

    The 10x / Visium barcode whitelist is per-assay, not per-sample, so two
    sections concatenated with :func:`sclr.concat` routinely carry the same
    ``raw_barcode`` for different physical cells — ``obs[sample_col]`` +
    ``ldata.bams`` are what disambiguate them.
    """
    cells = ["cell_0001-S1", "cell_0001-S2"]
    obs = pd.DataFrame(index=cells)
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=["GENE_A"]),
    )
    tx_ad = AnnData(
        X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
        obs=obs.copy(),
        var=pd.DataFrame(index=["ENST_A"]),
    )
    ld = LongData({"gene": gene_ad, "transcript": tx_ad})
    ld.obs["raw_barcode"] = ["cell_0001", "cell_0001"]
    return ld


def _two_sample_bams(tmp_path, *, reads_s1, reads_s2):
    p1 = _write_bam(tmp_path / "s1.bam", reads_s1)
    p2 = _write_bam(tmp_path / "s2.bam", reads_s2)
    return p1, p2


def test_bam_context_builds_per_path_maps(ldata_recycled, tmp_path):
    """Same barcode, two BAMs → two scoped maps, no global collision."""
    p1, p2 = _two_sample_bams(
        tmp_path,
        reads_s1=[dict(name="r0", seq="A" * 50, ref_start_0based=100,
                       cigar="50M", cb="cell_0001", ub="U1")],
        reads_s2=[dict(name="r0", seq="A" * 50, ref_start_0based=100,
                       cigar="50M", cb="cell_0001", ub="U1")],
    )
    ldata_recycled.add_bam(str(p1), sample_name="S1", cells=["cell_0001-S1"])
    ldata_recycled.add_bam(str(p2), sample_name="S2", cells=["cell_0001-S2"])
    ctx = bam.resolve_bam_context(ldata_recycled)
    assert ctx.bc_map_for(str(p1)) == {"cell_0001": "cell_0001-S1"}
    assert ctx.bc_map_for(str(p2)) == {"cell_0001": "cell_0001-S2"}
    with pytest.raises(ValueError, match="not one of this"):
        ctx.bc_map_for("/nonexistent.bam")


def test_recycled_barcodes_junction_counts_land_per_sample(ldata_recycled, tmp_path):
    """S1's BAM has 1 molecule over the junction, S2's has 2 — each sample's
    reads must be matched only against its own cells, never the other's."""
    junc = dict(seq="A" * 100, ref_start_0based=200, cigar="50M100N50M",
                cb="cell_0001")
    p1, p2 = _two_sample_bams(
        tmp_path,
        reads_s1=[dict(name="a0", ub="U1", **junc)],
        reads_s2=[dict(name="b0", ub="U1", **junc),
                  dict(name="b1", ub="U2", **junc)],
    )
    ldata_recycled.add_bam(str(p1), sample_name="S1", cells=["cell_0001-S1"])
    ldata_recycled.add_bam(str(p2), sample_name="S2", cells=["cell_0001-S2"])

    ad = bam.derive_junction_matrix(ldata_recycled, n_jobs=1, write=False)
    assert ad.n_vars == 1 and ad.var_names[0] == "chr1:251-350:+"
    counts = np.asarray(ad.X.todense(), dtype=np.int32).ravel()
    cells = list(ad.obs_names)
    assert counts[cells.index("cell_0001-S1")] == 1
    assert counts[cells.index("cell_0001-S2")] == 2


def test_recycled_barcodes_editing_counts_land_per_sample(ldata_recycled, tmp_path):
    """Same shape for the pileup path: per-sample edited-molecule counts."""
    def seq_with_base(base, length=50, pos_in_query=19):
        s = ["A"] * length
        s[pos_in_query] = base
        return "".join(s)

    g = dict(seq=seq_with_base("G"), ref_start_0based=280, cigar="50M",
             cb="cell_0001")
    p1, p2 = _two_sample_bams(
        tmp_path,
        reads_s1=[dict(name="a0", ub="U1", **g)],
        reads_s2=[dict(name="b0", ub="U1", **g),
                  dict(name="b1", ub="U2", **g)],
    )
    ldata_recycled.add_bam(str(p1), sample_name="S1", cells=["cell_0001-S1"])
    ldata_recycled.add_bam(str(p2), sample_name="S2", cells=["cell_0001-S2"])

    sites = pd.DataFrame(
        {"chrom": ["chr1"], "pos": [300], "strand": ["+"]},
        index=["chr1:300:+:A>G"],
    )
    ad = bam.recover_editing_from_bam(ldata_recycled, sites, write=False)
    ed = np.asarray(ad.layers["edited"].todense(), dtype=np.int32).ravel()
    cells = list(ad.obs_names)
    assert ed[cells.index("cell_0001-S1")] == 1
    assert ed[cells.index("cell_0001-S2")] == 2


def test_same_bam_barcode_collision_still_raises(tmp_path):
    """Two cells sharing a raw barcode *within one BAM's scope* really are
    ambiguous — the guard moved from global to per-path, it did not vanish."""
    cells = ["dupA", "dupB"]
    obs = pd.DataFrame(index=cells)
    gene_ad = AnnData(
        X=sp.csr_matrix(np.ones((2, 1), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=["GENE_A"]),
    )
    ld = LongData({"gene": gene_ad})
    ld.obs["raw_barcode"] = ["cell_0001", "cell_0001"]
    p = _write_bam(tmp_path / "one.bam", [
        dict(name="r0", seq="A" * 50, ref_start_0based=100,
             cigar="50M", cb="cell_0001", ub="U1"),
    ])
    ld.add_bam(str(p), sample_name="S1")  # both cells → one BAM
    with pytest.raises(ValueError, match="ambiguous"):
        bam.resolve_bam_context(ld)
