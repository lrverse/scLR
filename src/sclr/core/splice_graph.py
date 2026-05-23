"""Per-gene splice graph + bubble detection.

Builds a classical splicing-graph representation (Heber et al. 2002,
"Splicing graphs and EST assembly problem", Bioinformatics 18) and
walks paths between (source, sink) pairs to enumerate alternative-
splicing bubbles, classifying each by the local geometry of its two
canonical paths. DESIGN §2.2 / §5.

For a gene, build a directed graph where:

  - **Nodes** are splice sites (donor and acceptor positions, plus
    transcript start sites (TSS) and polyadenylation sites (PAS)
    represented as terminal sentinels).
  - **Edges** connect consecutive sites traversed by a transcript:
    an **exon** edge (same transcript, two adjacent sites on an
    exonic block) or a **intron** edge (the splice from a donor to an
    acceptor).

A **bubble** is a (source, sink) pair that has ≥2 distinct paths
between them through the graph. Each bubble represents a local
alternative-splicing event. We classify the bubble by the local
geometry of its two paths:

  - ``SE``  — skipped exon (one path has a middle exon, the other doesn't)
  - ``A5SS`` / ``A3SS`` — alternative 5'/3' splice site
  - ``MX``  — mutually-exclusive exons
  - ``RI``  — retained intron
  - ``ALE`` — alternative last exon (terminal divergence)
  - ``AFE`` — alternative first exon (initial divergence)
  - ``COMPLEX`` — three-or-more-path bubble; not one of the above

This complements ``catalog.detect_events`` (SUPPA2 per-event records)
by giving callers the full graph object, useful for traversal queries
("which isoforms include both donor X and acceptor Y?").

Returns a :class:`SpliceGraph` dataclass holding the
:class:`networkx.DiGraph` and the list of detected bubbles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Literal, Optional

import networkx as nx
import pandas as pd

from sclr._exceptions import ValidationError


BubbleType = Literal["SE", "A5SS", "A3SS", "MX", "RI", "ALE", "AFE", "COMPLEX"]


@dataclass
class Bubble:
    """One alternative-splicing bubble within a gene."""

    source: tuple[str, int]   # ("site"|"TSS"|"PAS", position)
    sink: tuple[str, int]
    paths: list[list[tuple[str, int]]]   # ≥2 distinct paths source→sink
    type: BubbleType
    # Transcripts traversing each path, in path order.
    path_transcripts: list[list[str]] = field(default_factory=list)


@dataclass
class SpliceGraph:
    """Per-gene splice graph + the bubbles found in it."""

    gene_id: str
    graph: nx.DiGraph
    bubbles: list[Bubble]

    def __repr__(self) -> str:
        return (
            f"<SpliceGraph gene={self.gene_id!r} "
            f"nodes={self.graph.number_of_nodes()} "
            f"edges={self.graph.number_of_edges()} "
            f"bubbles={len(self.bubbles)}>"
        )


def build_splice_graph(
    catalog,
    gene_id: str,
    *,
    include_termini: bool = True,
    max_paths_per_bubble: int = 8,
) -> SpliceGraph:
    """Build a per-gene splice graph and detect bubbles.

    Parameters
    ----------
    catalog
        :class:`~sclr.core.catalog.TranscriptCatalog`.
    gene_id
        Gene to analyze (must be in ``catalog.genes.index``).
    include_termini
        When True (default), TSS and PAS nodes are added as ``("TSS",
        pos)`` / ``("PAS", pos)`` so AFE / ALE bubbles can be detected.
        Set False to ignore terminal divergence.
    max_paths_per_bubble
        Cap path-enumeration per (source, sink) pair to keep
        worst-case ALE/AFE bubbles from exploding. Bubbles whose true
        path count exceeds this are reported as ``COMPLEX``.

    Returns
    -------
    SpliceGraph

    Raises
    ------
    ValidationError
        ``gene_id`` not in catalog, or the gene has no exons.
    """
    if gene_id not in catalog.genes.index:
        raise ValidationError(
            f"build_splice_graph: gene_id={gene_id!r} not in catalog.genes."
        )
    tx_ids = list(
        catalog.transcripts.index[catalog.transcripts["gene_id"] == gene_id]
    )
    if not tx_ids:
        raise ValidationError(
            f"build_splice_graph: gene_id={gene_id!r} has no transcripts."
        )
    exons = catalog.exons[catalog.exons["tx_id"].isin(tx_ids)].copy()
    if exons.empty:
        raise ValidationError(
            f"build_splice_graph: gene_id={gene_id!r} has no exons in catalog.exons."
        )
    strand = str(exons.iloc[0]["strand"])
    if strand not in ("+", "-"):
        raise ValidationError(
            f"build_splice_graph: gene_id={gene_id!r} has unparseable strand {strand!r}."
        )

    g = nx.DiGraph()
    # Track which transcripts traverse each edge for path → tx mapping later.
    edge_tx: dict[tuple, set[str]] = {}

    for tx_id in tx_ids:
        tx_exons = exons[exons["tx_id"] == tx_id].sort_values("start")
        if tx_exons.empty:
            continue
        starts = tx_exons["start"].astype(int).tolist()
        ends = tx_exons["end"].astype(int).tolist()
        # mRNA traversal order: + strand = genomic order; - strand = reverse.
        order = list(range(len(starts)))
        if strand == "-":
            order = list(reversed(order))

        path_nodes: list[tuple[str, int]] = []
        if include_termini:
            # TSS = 5' end (first exon's outer edge).
            tss_pos = (starts[order[0]] if strand == "+" else ends[order[0]])
            path_nodes.append(("TSS", int(tss_pos)))

        for k, i in enumerate(order):
            # Add the exon's two splice-site nodes (donor + acceptor of
            # this exon's two ends; only "internal" boundaries for the
            # first/last exon).
            # On + strand: acceptor = exon.start, donor = exon.end.
            # On - strand: acceptor = exon.end, donor = exon.start.
            acceptor_pos = starts[i] if strand == "+" else ends[i]
            donor_pos = ends[i] if strand == "+" else starts[i]
            # Skip the acceptor of the first exon (TSS subsumes it) /
            # donor of the last (PAS subsumes it) when termini are on.
            is_first = (k == 0)
            is_last = (k == len(order) - 1)
            if not (is_first and include_termini):
                path_nodes.append(("site", int(acceptor_pos)))
            path_nodes.append(("site", int(donor_pos)) if not (is_last and include_termini) else ("PAS", int(donor_pos)))

        for j in range(len(path_nodes) - 1):
            n0 = path_nodes[j]
            n1 = path_nodes[j + 1]
            g.add_edge(n0, n1)
            edge_tx.setdefault((n0, n1), set()).add(tx_id)

    # Compute bubbles. A bubble = (s, t) such that g has ≥2 simple paths
    # s → t and there's NO simple intermediate node v that all s→t paths
    # pass through (i.e. v is not a dominator).
    bubbles = _find_bubbles(
        g, edge_tx=edge_tx, max_paths_per_bubble=max_paths_per_bubble,
        strand=strand,
    )
    return SpliceGraph(gene_id=str(gene_id), graph=g, bubbles=bubbles)


# ---------------------------------------------------------------------------
# Bubble detection
# ---------------------------------------------------------------------------


def _find_bubbles(
    g: nx.DiGraph,
    *,
    edge_tx: dict[tuple, set[str]],
    max_paths_per_bubble: int,
    strand: str,
) -> list[Bubble]:
    """Enumerate (s, t) pairs with ≥2 distinct simple paths and classify them.

    Approach: pairwise enumeration limited to nodes with out-degree ≥2
    as sources and in-degree ≥2 as sinks. We pick only the MINIMAL
    bubbles — i.e. the source/sink with the shortest divergence span —
    by sweeping in topological order.
    """
    out: list[Bubble] = []
    sources = [n for n in g.nodes() if g.out_degree(n) >= 2]
    sinks = [n for n in g.nodes() if g.in_degree(n) >= 2]
    if not sources or not sinks:
        return out
    if not nx.is_directed_acyclic_graph(g):
        # Splice graphs derived from a single gene's exon order are
        # always acyclic; a cycle would indicate corrupted input. We
        # refuse to enumerate paths on a cyclic graph rather than hang.
        raise ValidationError(
            "splice graph has a cycle — input transcripts may have "
            "overlapping / nested exons that violate the canonical "
            "5'→3' traversal. Inspect catalog.exons for the gene."
        )
    topo = {n: i for i, n in enumerate(nx.topological_sort(g))}

    for s in sources:
        s_idx = topo[s]
        downstream_sinks = sorted(
            (t for t in sinks if topo[t] > s_idx),
            key=lambda t: topo[t],
        )
        for t in downstream_sinks:
            try:
                paths = list(_simple_paths_capped(g, s, t, max_paths_per_bubble))
            except nx.NetworkXNoPath:
                continue
            if len(paths) < 2:
                continue
            # Filter to the MINIMAL bubble: skip if some path passes
            # through another candidate sink between s and t (means a
            # smaller bubble exists with the inner node as sink).
            inner_sinks_passed = False
            for p in paths:
                for v in p[1:-1]:
                    if v in sinks and topo[v] < topo[t] and topo[v] > s_idx:
                        inner_sinks_passed = True
                        break
                if inner_sinks_passed:
                    break
            if inner_sinks_passed:
                continue
            bubble_type = _classify_bubble(
                source=s, sink=t, paths=paths, strand=strand,
            )
            path_txs = _paths_to_transcripts(paths, edge_tx)
            out.append(Bubble(
                source=s, sink=t, paths=paths,
                type=bubble_type, path_transcripts=path_txs,
            ))
    return out


def _simple_paths_capped(g, s, t, max_paths):
    """Yield simple paths from s to t, bounded by max_paths."""
    count = 0
    for p in nx.all_simple_paths(g, s, t):
        yield p
        count += 1
        if count >= max_paths:
            return


def _paths_to_transcripts(paths, edge_tx) -> list[list[str]]:
    """Per-path: set of transcripts that traverse EVERY edge in the path."""
    out: list[list[str]] = []
    for p in paths:
        if len(p) < 2:
            out.append([])
            continue
        edges = [(p[i], p[i + 1]) for i in range(len(p) - 1)]
        tx_sets = [edge_tx.get(e, set()) for e in edges]
        if not tx_sets:
            out.append([])
            continue
        inter = set.intersection(*tx_sets) if all(tx_sets) else set()
        out.append(sorted(inter))
    return out


def _classify_bubble(
    *,
    source: tuple[str, int],
    sink: tuple[str, int],
    paths: list[list[tuple[str, int]]],
    strand: str,
) -> BubbleType:
    """Pick a bubble-type label from the geometry of the paths.

    Rules:
      - >2 paths → COMPLEX
      - Terminal endpoints (TSS / PAS) → AFE / ALE
      - Both intermediate paths skip 0 vs N exon segments → SE / RI / A5SS / A3SS / MX
        depending on relative positions and counts of "site" nodes.
    """
    if len(paths) > 2:
        return "COMPLEX"
    p1, p2 = paths[0], paths[1]
    src_kind = source[0]
    sink_kind = sink[0]
    if src_kind == "TSS":
        return "AFE"
    if sink_kind == "PAS":
        return "ALE"
    n_inner_1 = len(p1) - 2
    n_inner_2 = len(p2) - 2
    inner_kinds_1 = [n[0] for n in p1[1:-1]]
    inner_kinds_2 = [n[0] for n in p2[1:-1]]
    # RI: one path has zero inner nodes (intron retained as one big
    # exon); the other has site nodes.
    if n_inner_1 == 0 and n_inner_2 > 0:
        return "RI"
    if n_inner_2 == 0 and n_inner_1 > 0:
        return "RI"
    # SE: one path has 0 sites between source/sink, the other has 2
    # sites (acceptor + donor of the skipped exon). With our node
    # layout (every exon contributes 2 "site" nodes), SE shows up as
    # one path with 0 inner "site"s and the other with 2 inner "site"s
    # — but we collapsed to "donor/acceptor only" so it's 0 vs 2.
    # (In practice this hits when termini overlap; we've already
    # handled n_inner==0 above.)
    if {n_inner_1, n_inner_2} == {0, 2}:
        # The path-with-zero-inner shortcuts past the middle exon.
        return "SE"
    # MX: both paths have 2 inner site nodes (mutually-exclusive middle exons).
    if n_inner_1 == 2 and n_inner_2 == 2:
        return "MX"
    # A5SS / A3SS: paths differ at the immediate child of source
    # (alternative donor → A5SS) or immediate parent of sink
    # (alternative acceptor → A3SS).
    if p1[1] != p2[1] and p1[-2] == p2[-2]:
        # First step diverges → alternative donor.
        return "A5SS" if strand == "+" else "A3SS"
    if p1[1] == p2[1] and p1[-2] != p2[-2]:
        return "A3SS" if strand == "+" else "A5SS"
    return "COMPLEX"
