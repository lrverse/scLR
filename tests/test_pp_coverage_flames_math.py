"""Check coverage sampling and BAM-derived depth against hand-calculated answers."""

from __future__ import annotations

import numpy as np
import pytest

from sclr.pp import coverage_profile
from sclr.pp.coverage_profile import _bin_positions
from tests._fixtures.bam import write_bam
from tests._fixtures.builders import make_catalog, make_ldata


@pytest.mark.parametrize(
    ("length", "n_bins", "expected"),
    [
        pytest.param(1000, 3, [0, 499, 999], id="half-tie-rounds-down-before-index-shift"),
        pytest.param(6, 3, [0, 3, 5], id="half-tie-rounds-up-before-index-shift"),
        pytest.param(7, 7, [0, 1, 2, 3, 4, 5, 6], id="one-sample-per-base"),
        pytest.param(3, 10, [0, 0, 0, 1, 1, 1, 1, 2, 2, 2], id="more-samples-than-bases"),
        pytest.param(1, 4, [0, 0, 0, 0], id="single-base-transcript"),
    ],
)
def test_sampling_grid(length, n_bins, expected):
    # Fixed answers for round(seq(1, L, length.out=n)) - 1; do not
    # reproduce the production NumPy expression as the reference.
    np.testing.assert_array_equal(_bin_positions(length, n_bins), expected)


@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize(
    ("n_bins", "positions"),
    [
        pytest.param(8, [0, 1, 2, 3, 4, 5, 6, 7], id="each-base"),
        pytest.param(15, [0, 1, 1, 1, 2, 3, 3, 3, 4, 5, 5, 5, 6, 7, 7], id="oversampling"),
    ],
)
def test_bam_depth_is_per_molecule_on_the_transcript_axis(tmp_path, strand, n_bins, positions):
    """Pin exon clipping, strand, cell/UMI deduplication and the denominator."""
    catalog = make_catalog({"G1_0": [(101, 104), (201, 204)]}, strand=strand)
    ld = make_ldata(2, {"G1": 1}, catalog=catalog)
    ld.obs["raw_barcode"] = ["cell_a", "cell_b"]
    # Two full molecules in different cells share a UMI and must both count.
    # One partial molecule covers mRNA bases 2..6; its duplicate must not count.
    # An intronic alignment contributes neither depth nor a molecule.
    specs = [
        ("full_a", 100, "4M96N4M", "cell_a", "shared"),
        ("full_b", 100, "4M96N4M", "cell_b", "shared"),
        ("partial", 101, "3M96N2M", "cell_a", "partial"),
        ("duplicate", 101, "3M96N2M", "cell_a", "partial"),
        ("intronic", 150, "3M", "cell_a", "intronic"),
    ]
    reads = [
        {"name": name, "ref_start_0based": start, "cigar": cigar,
         "cb": cb, "ub": ub, "is_reverse": strand == "-"}
        for name, start, cigar, cb, ub in specs
    ]
    bam = write_bam(tmp_path / "coverage.bam", reads)
    ld.add_bam(str(bam), sample_name="sample")

    result = coverage_profile(ld, n_bins=n_bins, min_counts=3)

    # Numerators on the genomic-order exon bases are [2,3,3,3,3,3,2,2].
    # The denominator is three distinct exonic molecules, not five alignments,
    # two UMIs, or the unrelated transcript counts in ld.mod['transcript'].
    expected = np.array([2, 3, 3, 3, 3, 3, 2, 2], dtype=float) / 3
    if strand == "-":
        expected = expected[::-1]
    assert result["tx_id"].tolist() == ["G1_0"] * n_bins
    np.testing.assert_array_equal(result["bin"], np.arange(n_bins))
    np.testing.assert_allclose(result["depth"], expected[positions], rtol=1e-7)
    # Duplicates and intron-only reads must not make this threshold pass.
    with pytest.raises(ValueError, match="no transcript reached min_counts=4"):
        coverage_profile(ld, n_bins=n_bins, min_counts=4)
