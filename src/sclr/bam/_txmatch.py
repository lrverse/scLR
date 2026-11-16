"""Which catalog transcripts a long read is compatible with, and what it retains on each.

The single rule shared by :func:`~sclr.bam.classify_nascent_mature` and
:func:`~sclr.bam.assign_reads_to_transcripts`. A transcript is a
*candidate* for a read when every intron the read splices is one of its
introns and the read lies on one of its exons (it overlaps the
transcript's span and is not inside one of its introns). On a candidate
the read *retains* every intron of it that the read spans without
splicing, and every intron of it that one of the read's ends enters by at
least ``min_intron_entry`` bases. A transcript whose reach (below) covers
fewer than half as many of the read's aligned bases as the best-covering
candidate's does is not a candidate either: a small gene or a fragment
under a long read is not where the read comes from.

A candidate is judged on its own introns only. When a read runs past a
candidate's annotated start or end into another candidate's intron, the
other candidate's retained intron is not charged to it: annotated ends are
often short of the molecules' real ones (an unannotated start or polyA
site past the annotated end puts hundreds of reads of one gene there), so
that bases-beyond-the-end reading is ambiguous, not evidence of retention.
Instead, an end of the read is *open* on a candidate when it runs past the
candidate's *reach* — its span widened by :data:`TX_END_TOLERANCE` bases at
both ends, because real starts and ends spread by tens of bases around the
annotated ones (SQANTI3 and LRGASP match ends within 50 bp) — into bases
another candidate covers. Candidates rank by ``(n_retained, n_open)``: the
reading that leaves the fewest introns retained, then the one that covers
the read.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

__all__: list[str] = []

Intron = tuple[int, int]

#: Read bases past a transcript's annotated start or end that still count as
#: the transcript's own (transcription start / end heterogeneity).
TX_END_TOLERANCE = 50


@dataclass(frozen=True, slots=True)
class TxModel:
    """One transcript: its introns (1-based inclusive) and span; ``order`` is its catalog position."""

    tx_id: str
    gene_id: str
    introns: frozenset[Intron]
    start: int
    end: int
    order: int


@dataclass(frozen=True, slots=True)
class Candidate:
    """A transcript compatible with a read and what the read shows on it.

    ``judged`` is False when the read splices, spans and enters no intron
    of it — a purely exonic reading that says nothing about splicing.
    """

    model: TxModel
    retained: frozenset[Intron]
    judged: bool
    open_left: bool
    open_right: bool

    @property
    def n_open(self) -> int:
        return int(self.open_left) + int(self.open_right)

    @property
    def key(self) -> tuple[int, int]:
        """``(n_retained, n_open)``; smaller is a better explanation of the read."""
        return len(self.retained), self.n_open


class TxModels:
    """Each gene's transcripts as :class:`TxModel` s in catalog order, built on first use.

    Catalog introns shorter than ``min_intron_size`` are dropped: the
    aligner never opens such a gap (two exon records a few bases apart),
    so it would read as retained on every molecule that crosses it.
    ``tx_ids`` keeps only those transcripts; a gene left with none is not
    a key. ``gene_id in models``, ``iter(models)`` and ``models[gene_id]``
    behave as for a mapping.
    """

    def __init__(self, catalog, *, min_intron_size: int, tx_ids: Iterable[str] | None = None) -> None:
        junc = catalog.junctions
        # a catalog without junctions has an empty table (lrdata then writes no columns)
        self._j_start = junc["start"].astype(int).to_numpy() if len(junc) else np.zeros(0, dtype=int)
        self._j_end = junc["end"].astype(int).to_numpy() if len(junc) else np.zeros(0, dtype=int)
        self._j_ok = (self._j_end - self._j_start + 1) >= min_intron_size
        self._tx2j = catalog.tx2junctions.tocsr()
        tx = catalog.transcripts
        self._tx_id = tx.index.astype(str).to_numpy()
        self._start = tx["start"].astype(int).to_numpy()
        self._end = tx["end"].astype(int).to_numpy()
        rows = np.arange(len(tx))
        if tx_ids is not None:
            keep = {str(t) for t in tx_ids}
            rows = rows[np.fromiter((t in keep for t in self._tx_id), dtype=bool, count=len(self._tx_id))]
        gene_of = tx["gene_id"].astype(str).to_numpy()[rows]
        order = np.argsort(gene_of, kind="stable")              # catalog order within a gene
        genes, first = np.unique(gene_of[order], return_index=True)
        self._rows: dict[str, np.ndarray] = (
            dict(zip(genes.tolist(), np.split(rows[order], first[1:]), strict=True)) if len(rows) else {}
        )
        self._built: dict[str, list[TxModel]] = {}

    def __contains__(self, gene_id: object) -> bool:
        return gene_id in self._rows

    def __iter__(self):
        return iter(self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, gene_id: str) -> list[TxModel]:
        models = self._built.get(gene_id)
        if models is None:
            models = []
            for i in self._rows[gene_id]:
                cols = self._tx2j.indices[self._tx2j.indptr[i]:self._tx2j.indptr[i + 1]]
                cols = cols[self._j_ok[cols]]
                introns = frozenset(zip(self._j_start[cols].tolist(), self._j_end[cols].tolist(), strict=True))
                models.append(TxModel(str(self._tx_id[i]), gene_id, introns, int(self._start[i]), int(self._end[i]),
                                      int(i)))
            self._built[gene_id] = models
        return models


class LocusIndex:
    """Gene loci (1-based inclusive) by chromosome, to find the genes an interval overlaps.

    ``genes`` is indexed by gene id with ``chrom`` / ``start`` / ``end`` and
    ``strand``.
    """

    def __init__(self, genes) -> None:
        chrom = genes["chrom"].astype(str).to_numpy()
        start = genes["start"].astype(int).to_numpy()
        end = genes["end"].astype(int).to_numpy()
        strand = genes["strand"].astype(str).to_numpy()
        ids = genes.index.astype(str).to_numpy()
        self._by_chrom: dict[str, tuple[np.ndarray, ...]] = {}
        for c in np.unique(chrom):
            idx = np.flatnonzero(chrom == c)
            idx = idx[np.argsort(start[idx], kind="stable")]
            self._by_chrom[c] = (ids[idx], start[idx], end[idx], strand[idx])

    def overlapping(self, chrom: str, lo: int, hi: int, *, strand: str | None = None) -> list[tuple[str, int, int]]:
        """``(gene_id, start, end)`` of the genes whose locus overlaps ``[lo, hi]``, on ``strand`` when given."""
        entry = self._by_chrom.get(chrom)
        if entry is None:
            return []
        ids, start, end, strands = entry
        k = int(np.searchsorted(start, hi, side="right"))       # loci starting after hi cannot overlap
        hit = np.flatnonzero(end[:k] >= lo)
        if strand is not None:
            hit = hit[strands[hit] == strand]
        return [(str(ids[i]), int(start[i]), int(end[i])) for i in hit]


def candidate_pool(
    gene_id: str, rs: int, re: int, *, models: TxModels, loci: LocusIndex, chrom: str, strand: str | None,
) -> list[TxModel]:
    """Return the transcripts a read on ``[rs, re]`` in ``gene_id``'s walk is weighed against.

    The gene's own, then those of every other gene whose locus overlaps the
    read (on ``strand`` when given) — the same set whichever of those genes
    walks the read.
    """
    own = models[gene_id]
    rivals = [m for g, _s, _e in loci.overlapping(chrom, rs, re, strand=strand) if g != gene_id for m in models[g]]
    return own + rivals if rivals else own


def evaluate_read(
    r_set: frozenset[Intron],
    rs: int,
    re: int,
    models: Sequence[TxModel],
    *,
    min_intron_entry: int,
) -> tuple[str, list[Candidate]]:
    """Find the candidates of one read among ``models``.

    Parameters
    ----------
    r_set
        Introns the read splices (1-based inclusive).
    rs, re
        First and last aligned reference base, 1-based.
    models
        The transcripts the read may come from.
    min_intron_entry
        Read bases inside an intron that count as entering it; fewer are
        alignment slop.

    Returns
    -------
    (status, candidates)
        ``status`` is ``"ok"`` with at least one candidate, or, with none,
        ``"novel_junction"`` (a spliced intron no model has),
        ``"novel_combination"`` (every intron is annotated but no model has
        them all), ``"intronic"`` (inside an intron of a model whose introns
        contain the read's, and on no exon of any such model) or
        ``"outside"`` (such models exist, but none spans the read's bases).
    """
    found: list[tuple[TxModel, frozenset[Intron], frozenset[Intron]]] = []
    compatible = inside_intron = False
    for m in models:
        if not r_set <= m.introns:
            continue
        compatible = True
        if re < m.start or rs > m.end:
            continue
        if any(s <= rs and re <= e for s, e in m.introns):
            inside_intron = True
            continue
        spanned = frozenset(iv for iv in m.introns if rs <= iv[0] and iv[1] <= re)
        entered = frozenset(
            (s, e) for s, e in m.introns
            if (s < rs <= e and e - rs + 1 >= min_intron_entry) or (s <= re < e and re - s + 1 >= min_intron_entry)
        )
        found.append((m, spanned - r_set, entered))
    if not found:
        if compatible:
            return ("intronic" if inside_intron else "outside"), []
        known = frozenset().union(*(m.introns for m in models))
        return ("novel_combination" if r_set <= known else "novel_junction"), []
    # a transcript covering less than half as many of the read's bases as the
    # best-covering one is not its source (a small gene or a fragment under a long read)
    blocks = _aligned_blocks(r_set, rs, re)
    cover = [_bases_within(blocks, m.start - TX_END_TOLERANCE, m.end + TX_END_TOLERANCE) for m, _sp, _en in found]
    floor = max(cover) / 2
    found = [f for f, c in zip(found, cover, strict=True) if c >= floor]
    lo = min(m.start for m, _sp, _en in found)
    hi = max(m.end for m, _sp, _en in found)
    out = []
    for m, spanned_retained, entered in found:
        reach_lo, reach_hi = m.start - TX_END_TOLERANCE, m.end + TX_END_TOLERANCE
        retained = spanned_retained | entered
        out.append(Candidate(
            model=m, retained=retained,
            judged=bool(r_set or retained),
            open_left=max(rs, lo) < reach_lo,
            open_right=min(re, hi) > reach_hi,
        ))
    return "ok", out


def _aligned_blocks(r_set: frozenset[Intron], rs: int, re: int) -> list[Intron]:
    """Return the read's aligned stretches between its spliced introns, 1-based inclusive."""
    blocks, left = [], rs
    for s, e in sorted(r_set):
        blocks.append((left, s - 1))
        left = e + 1
    blocks.append((left, re))
    return blocks


def _bases_within(blocks: list[Intron], lo: int, hi: int) -> int:
    """Count the bases of ``blocks`` inside ``[lo, hi]``."""
    return sum(max(0, min(b, hi) - max(a, lo) + 1) for a, b in blocks)


def best_candidates(candidates: Sequence[Candidate]) -> list[Candidate]:
    """Return the candidates holding the best ``key``, best tie-break first: most annotated introns, then catalog order."""
    top = min(c.key for c in candidates)
    return sorted((c for c in candidates if c.key == top), key=lambda c: (-len(c.model.introns), c.model.order))
