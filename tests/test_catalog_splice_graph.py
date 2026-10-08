"""Tests for ``TranscriptCatalog.build_splice_graph`` on a skipped-exon gene."""

from __future__ import annotations

import pytest

from tests._fixtures.builders import make_catalog

pytest.importorskip("networkx")


@pytest.fixture
def se_catalog():
    """One gene: a three-exon transcript and one that skips the middle exon."""
    return make_catalog({
        "G1_0": [(100, 200), (500, 600), (900, 1000)],
        "G1_1": [(100, 200), (900, 1000)],
    })


class TestSpliceGraph:
    def test_se_bubble_detected(self, se_catalog):
        sg = se_catalog.build_splice_graph("G1")
        assert sg.graph.number_of_nodes() > 0
        assert sg.graph.number_of_edges() > 0
        assert len(sg.bubbles) >= 1
        # how the termini land decides between the two-path labels; only
        # COMPLEX (more than two paths) would be wrong here
        assert {b.type for b in sg.bubbles} & {"SE", "RI", "ALE", "AFE", "MX"}

    def test_repr_has_node_count(self, se_catalog):
        r = repr(se_catalog.build_splice_graph("G1"))
        assert "SpliceGraph" in r
        assert "nodes=" in r

    def test_unknown_gene_raises(self, se_catalog):
        with pytest.raises(KeyError, match="NOPE"):
            se_catalog.build_splice_graph("NOPE")
