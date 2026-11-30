"""Tests for ``TranscriptCatalog.build_splice_graph`` on a skipped-exon gene."""

from __future__ import annotations

import pytest

from tests._fixtures.builders import make_catalog


@pytest.fixture
def se_catalog():
    """One gene: a three-exon transcript and one that skips the middle exon."""
    return make_catalog({
        "G1_0": [(100, 200), (500, 600), (900, 1000)],
        "G1_1": [(100, 200), (900, 1000)],
    })


class TestSpliceGraph:
    def test_skipped_exon_is_one_se_bubble(self, se_catalog):
        sg = se_catalog.build_splice_graph("G1")
        [bubble] = sg.bubbles.itertuples()
        assert (bubble.type, bubble.ascode) == ("SE", "0,1-2^")
        assert sg.sites.loc[[bubble.source, bubble.sink], "pos"].tolist() == [200, 900]
        assert bubble.transcripts == [["G1_1"], ["G1_0"]]
        assert bubble.paths == [[], [bubble.source + 1, bubble.source + 2]]

    def test_unknown_gene_raises(self, se_catalog):
        with pytest.raises(KeyError, match="NOPE"):
            se_catalog.build_splice_graph("NOPE")
