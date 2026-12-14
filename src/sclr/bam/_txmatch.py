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

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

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
    introns_sorted: tuple[Intron, ...] = field(default=(), repr=False, compare=False)
    i_starts: tuple[int, ...] = field(default=(), repr=False, compare=False)
    i_ends: tuple[int, ...] = field(default=(), repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.introns and not self.introns_sorted:
            ordered = tuple(sorted(self.introns))
            object.__setattr__(self, "introns_sorted", ordered)
            object.__setattr__(self, "i_starts", tuple(s for s, _ in ordered))
            object.__setattr__(self, "i_ends", tuple(e for _, e in ordered))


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
        tx2j = catalog.tx2junctions.tocsr().copy()
        tx2j.eliminate_zeros()
        self._tx2j = tx2j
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
                ordered = tuple(sorted(zip(self._j_start[cols].tolist(), self._j_end[cols].tolist(), strict=True)))
                models.append(TxModel(
                    str(self._tx_id[i]),
                    gene_id,
                    frozenset(ordered),
                    int(self._start[i]),
                    int(self._end[i]),
                    int(i),
                    introns_sorted=ordered,
                    i_starts=tuple(s for s, _ in ordered),
                    i_ends=tuple(e for _, e in ordered),
                ))
            self._built[gene_id] = models
        return models


class LocusIndex:
    """Gene loci (1-based inclusive) by chromosome, to find the genes an interval overlaps.

    ``genes`` is indexed by gene id with ``chrom`` / ``start`` / ``end`` and
    optional ``strand``.
    """

    def __init__(self, genes) -> None:
        chrom = genes["chrom"].astype(str).to_numpy()
        start = genes["start"].astype(int).to_numpy()
        end = genes["end"].astype(int).to_numpy()
        strand = genes["strand"].astype(str).to_numpy() if "strand" in genes.columns else None
        ids = genes.index.astype(str).to_numpy()
        self._by_chrom: dict[str, tuple[list[str], list[int], list[int], list[int], list[str] | None]] = {}
        for c in np.unique(chrom):
            idx = np.flatnonzero(chrom == c)
            idx = idx[np.argsort(start[idx], kind="stable")]
            ends_c = end[idx].tolist()
            pmax: list[int] = []
            cur = -1
            for e in ends_c:
                cur = max(cur, e)
                pmax.append(cur)
            self._by_chrom[str(c)] = (
                ids[idx].tolist(),
                start[idx].tolist(),
                ends_c,
                pmax,
                strand[idx].tolist() if strand is not None else None,
            )

    def overlapping(self, chrom: str, lo: int, hi: int, *, strand: str | None = None) -> list[tuple[str, int, int]]:
        """``(gene_id, start, end)`` of the genes whose locus overlaps ``[lo, hi]``, on ``strand`` when given."""
        entry = self._by_chrom.get(chrom)
        if entry is None:
            return []
        ids, starts, ends, pmax, strands = entry
        k = bisect_right(starts, hi)                # loci starting after hi cannot overlap
        j = bisect_left(pmax, lo, 0, k)             # earlier loci have max(end) < lo
        out: list[tuple[str, int, int]] = []
        if strand is None or strands is None:
            for i in range(j, k):
                if ends[i] >= lo:
                    out.append((ids[i], starts[i], ends[i]))
        else:
            for i in range(j, k):
                if ends[i] >= lo and strands[i] == strand:
                    out.append((ids[i], starts[i], ends[i]))
        return out


def candidate_pool(
    gene_id: str, rs: int, re: int, *, models: TxModels, loci: LocusIndex, chrom: str, strand: str | None,
) -> list[TxModel]:
    """Return the transcripts a read on ``[rs, re]`` in ``gene_id``'s walk is weighed against.

    The gene's own, then those of every other gene whose locus overlaps the
    read (on ``strand`` when given) — the same set whichever of those genes
    walks the read.
    """
    own = models[gene_id]
    rivals = [
        m
        for g, _s, _e in loci.overlapping(chrom, rs, re, strand=strand)
        if g != gene_id and g in models
        for m in models[g]
    ]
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
    if not models:
        return ("novel_junction" if r_set else "outside"), []
    found: list[tuple[TxModel, frozenset[Intron]]] = []
    compatible = inside_intron = False
    unspliced = not r_set
    for m in models:
        if not unspliced and not r_set <= m.introns:
            continue
        compatible = True
        if re < m.start or rs > m.end:
            continue
        introns_s = m.introns_sorted
        if not introns_s:
            found.append((m, frozenset()))
            continue
        lo = bisect_left(m.i_ends, rs)
        hi = bisect_right(m.i_starts, re)
        if lo >= hi:
            found.append((m, frozenset()))
            continue
        retained_list: list[Intron] = []
        in_intron = False
        for idx in range(lo, hi):
            iv = introns_s[idx]
            s, e = iv
            if unspliced and s <= rs and re <= e:
                in_intron = True
                break
            if iv in r_set:
                continue
            if (rs < s and e < re) or (s <= rs <= e and e - rs + 1 >= min_intron_entry) or (s <= re <= e and re - s + 1 >= min_intron_entry):
                retained_list.append(iv)
        if in_intron:
            inside_intron = True
            continue
        found.append((m, frozenset(retained_list)))
    if not found:
        if compatible:
            return ("intronic" if inside_intron else "outside"), []
        known = frozenset().union(*(m.introns for m in models))
        return ("novel_combination" if r_set <= known else "novel_junction"), []
    # a transcript covering less than half as many of the read's bases as the
    # best-covering one is not its source (a small gene or a fragment under a long read)
    blocks = _read_spans_1based(r_set, rs, re)
    cover = [_bases_within(blocks, m.start - TX_END_TOLERANCE, m.end + TX_END_TOLERANCE) for m, _ret in found]
    floor = max(cover) / 2
    found = [f for f, c in zip(found, cover, strict=True) if c >= floor]
    lo_m = min(m.start for m, _ret in found)
    hi_m = max(m.end for m, _ret in found)
    out = []
    for m, retained in found:
        reach_lo, reach_hi = m.start - TX_END_TOLERANCE, m.end + TX_END_TOLERANCE
        out.append(Candidate(
            model=m, retained=retained,
            judged=bool(r_set or retained),
            open_left=max(rs, lo_m) < reach_lo,
            open_right=min(re, hi_m) > reach_hi,
        ))
    return "ok", out


def _read_spans_1based(r_set: frozenset[Intron], rs: int, re: int) -> list[Intron]:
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
