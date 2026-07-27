"""Tests for the helpers shared across several ``sclr.pl`` modules.

``spring_layout`` backs three network panels and ``select_pair`` backs
three volcano panels. Each used to be copy-pasted per module, so a
change to one copy was invisible to the others; now that there is one
copy, these are the tests that guard it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sclr.pl._utils import spring_layout
from sclr.pl._volcano import select_pair, validate_columns


def _edges(pairs: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(pairs, columns=["feature1", "feature2"])


class TestSpringLayout:
    def test_empty_nodes(self):
        assert spring_layout([], _edges([])) == {}

    def test_one_coordinate_per_node_in_unit_box(self):
        nodes = [f"g{i}" for i in range(8)]
        pos = spring_layout(nodes, _edges([("g0", "g1"), ("g2", "g3")]))
        assert set(pos) == set(nodes)
        xy = np.array(list(pos.values()))
        assert xy.shape == (8, 2)
        assert np.isfinite(xy).all()
        assert np.abs(xy).max() <= 1.0 + 1e-9

    def test_deterministic_for_a_seed(self):
        nodes = [f"g{i}" for i in range(6)]
        e = _edges([("g0", "g1"), ("g1", "g2")])
        assert spring_layout(nodes, e, seed=7) == spring_layout(nodes, e, seed=7)
        assert spring_layout(nodes, e, seed=7) != spring_layout(nodes, e, seed=8)

    def test_edges_pull_connected_nodes_together(self):
        """The attraction term must actually do something.

        Two triangles, one connected pair between them and nothing else:
        the connected pair ends up closer than an arbitrary cross pair.
        Without the attraction term the layout is repulsion-only and this
        does not hold.
        """
        nodes = ["a1", "a2", "a3", "b1", "b2", "b3"]
        e = _edges([("a1", "a2"), ("a2", "a3"), ("a3", "a1"),
                    ("b1", "b2"), ("b2", "b3"), ("b3", "b1")])
        pos = spring_layout(nodes, e, seed=0)

        def dist(u, v):
            return float(np.hypot(pos[u][0] - pos[v][0], pos[u][1] - pos[v][1]))

        within = np.mean([dist("a1", "a2"), dist("a2", "a3"), dist("a3", "a1")])
        across = np.mean([dist(a, b) for a in ("a1", "a2", "a3")
                          for b in ("b1", "b2", "b3")])
        assert within < across

    def test_repulsion_spreads_unconnected_nodes(self):
        """With no edges, repulsion is the only force in play.

        ``n_iter=0`` returns the centred random initialisation with no
        force applied, so comparing against it isolates what the loop
        contributed and needs no tuned threshold.
        """
        nodes = [f"g{i}" for i in range(5)]
        no_edges = _edges([])

        def closest(pos):
            xy = np.array([pos[n] for n in nodes])
            d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).T)
            return d[~np.eye(len(nodes), dtype=bool)].min()

        for seed in range(5):
            start = spring_layout(nodes, no_edges, n_iter=0, seed=seed)
            end = spring_layout(nodes, no_edges, seed=seed)
            assert closest(end) > closest(start)

    def test_edges_naming_unknown_nodes_are_ignored(self):
        nodes = ["g0", "g1"]
        both = spring_layout(nodes, _edges([("g0", "g1")]), seed=3)
        plus = spring_layout(
            nodes, _edges([("g0", "g1"), ("g0", "ghost"), ("x", "y")]), seed=3
        )
        assert both == plus


@pytest.fixture
def pair_table() -> pd.DataFrame:
    rows = [
        (g, a, b, eff, p)
        for a, b in (("A", "B"), ("A", "C"))
        for g, eff, p in (("gene1", 0.5, 0.01), ("gene2", -0.3, 0.20))
    ]
    df = pd.DataFrame(
        rows, columns=["gene_id", "group_a", "group_b", "effect", "pvalue"]
    )
    return df.set_index(["gene_id", "group_a", "group_b"])


class TestSelectPair:
    def test_auto_detects_the_only_pair(self, pair_table):
        one = pair_table.xs(("A", "B"), level=("group_a", "group_b"),
                            drop_level=False)
        sub, ga, gb = select_pair(one, None, None, caller="t")
        assert (ga, gb) == ("A", "B")
        assert list(sub.index) == ["gene1", "gene2"]

    def test_ambiguous_pair_raises(self, pair_table):
        with pytest.raises(ValueError, match="multiple group pairs"):
            select_pair(pair_table, None, None, caller="t")

    def test_half_specified_pair_raises(self, pair_table):
        with pytest.raises(ValueError, match="BOTH group_a and group_b"):
            select_pair(pair_table, "A", None, caller="t")

    def test_unknown_pair_raises(self, pair_table):
        with pytest.raises(ValueError, match="not in results"):
            select_pair(pair_table, "A", "Z", caller="t")

    def test_missing_group_levels_raise(self, pair_table):
        with pytest.raises(ValueError, match="must have levels"):
            select_pair(pair_table.reset_index(drop=True), "A", "B", caller="t")

    def test_caller_name_is_in_the_message(self, pair_table):
        with pytest.raises(ValueError, match="pl.something:"):
            select_pair(pair_table, None, None, caller="pl.something")

    def test_extra_index_levels_are_dropped_when_enumerating(self, pair_table):
        """A feature level other than ``gene_id`` must not defeat lookup.

        Pairs are enumerated by dropping every non-group level, so the
        feature level can be named anything the producing tool likes.
        """
        renamed = pair_table.rename_axis(
            index={"gene_id": "site_id"}
        ).xs(("A", "B"), level=("group_a", "group_b"), drop_level=False)
        sub, ga, gb = select_pair(renamed, None, None, caller="t")
        assert (ga, gb) == ("A", "B")
        assert sub.index.name == "site_id"


class TestValidateColumns:
    def test_passes_when_both_present(self, pair_table):
        validate_columns(pair_table, "pvalue", "effect", caller="t")

    def test_names_every_missing_column(self, pair_table):
        with pytest.raises(ValueError, match=r"\['padj', 'lfc'\]"):
            validate_columns(pair_table, "padj", "lfc", caller="t")

    def test_message_lists_what_is_available(self, pair_table):
        with pytest.raises(ValueError, match="effect"):
            validate_columns(pair_table, "padj", "effect", caller="t")
