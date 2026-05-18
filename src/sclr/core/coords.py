"""Piecewise-linear genomic → display coordinate mapping with intron compression.

DESIGN §2.2 / §9.1. Every transcript-axis plot (``pl.tracks``,
``pl.coverage``, ``pl.sashimi``, ``pl.junction_arc``, ``pl.read_stack``)
needs a shared mapper that compresses intronic spans — without it,
plotting a gene of >50 kb leaves the exons as sub-pixel slivers.

The mapper is built from a sequence of ``(start, end, kind)`` spans
where ``kind ∈ {"exon", "intron"}``. The "exonic union" approach
(union of all transcripts' exons in the gene) gives a stable display
even when transcripts have different exon boundaries — junctions of
one isoform may fall *inside* an exon of another. The intron spans
that survive are the parts truly *no* transcript exons.

Layout
------
- Genomic axis: ``[gene_start, gene_end]`` inclusive, 1-based-friendly
  (we accept 0- or 1-based as long as the caller is consistent).
- Display axis: starts at 0.0, monotonically increases. Each span
  contributes its compressed length: exons by ``exon_scale`` (default
  1.0), introns by ``intron_scale`` (default 0.15). Introns below
  ``intron_min`` (default 20 bp) are NOT compressed — preserving the
  full length keeps short introns recognizable.
- ``collapse_introns=False`` disables compression entirely
  (identity map).
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from typing import Iterable, Literal, Sequence

import numpy as np
import pandas as pd

from sclr._exceptions import ValidationError


Kind = Literal["exon", "intron"]


@dataclass(slots=True)
class GenomicSpan:
    """One piece of the piecewise mapping."""

    genomic_start: int   # inclusive
    genomic_end: int     # exclusive
    kind: Kind
    display_start: float
    display_end: float

    @property
    def genomic_length(self) -> int:
        return self.genomic_end - self.genomic_start

    @property
    def display_length(self) -> float:
        return self.display_end - self.display_start


class GenomicMapper:
    """Map genomic ↔ display coordinates with optional intron compression.

    Parameters
    ----------
    spans
        Ordered list of ``(genomic_start, genomic_end, kind)`` triples.
        ``genomic_start`` is inclusive, ``genomic_end`` is exclusive (half-
        open intervals, BED convention). Spans must be in strict
        increasing order and must not overlap. The first span must
        start at the gene's leftmost genomic coordinate; the last span
        must end at the rightmost.
    intron_scale
        Multiplier applied to intron length when computing display
        length. ``0.15`` = compress to 15% of original (default).
    intron_min
        Introns shorter than this (in genomic bp) are NOT compressed.
        Default 20 — sub-20bp introns are noise / short intron retention
        events and should stay visible.
    exon_scale
        Multiplier applied to exon length. Default 1.0; ``"none"``
        is an alias for 1.0.
    collapse_introns
        When False, disables compression entirely (identity map). The
        ``intron_scale`` and ``intron_min`` settings are ignored.

    Raises
    ------
    ValidationError
        Spans are not strictly ordered, overlap, or contain a
        non-positive length.
    """

    def __init__(
        self,
        spans: Sequence[tuple[int, int, Kind]],
        *,
        intron_scale: float = 0.15,
        intron_min: int = 20,
        exon_scale: float | Literal["none"] = 1.0,
        collapse_introns: bool = True,
    ) -> None:
        if not spans:
            raise ValidationError(
                "GenomicMapper: spans is empty. Pass at least one "
                "(start, end, kind) triple."
            )
        if exon_scale == "none":
            exon_scale_f = 1.0
        else:
            exon_scale_f = float(exon_scale)
        if exon_scale_f <= 0:
            raise ValidationError(
                f"GenomicMapper: exon_scale must be > 0 (got {exon_scale!r})."
            )
        if intron_scale < 0:
            raise ValidationError(
                f"GenomicMapper: intron_scale must be ≥ 0 (got {intron_scale!r})."
            )
        if intron_min < 0:
            raise ValidationError(
                f"GenomicMapper: intron_min must be ≥ 0 (got {intron_min!r})."
            )

        self._intron_scale = intron_scale
        self._intron_min = intron_min
        self._exon_scale = exon_scale_f
        self._collapse_introns = collapse_introns

        compiled: list[GenomicSpan] = []
        cursor = 0.0
        prev_end: int | None = None
        for i, (gs, ge, kind) in enumerate(spans):
            if ge <= gs:
                raise ValidationError(
                    f"GenomicMapper: span #{i} has non-positive length "
                    f"({gs!r}, {ge!r}); end must be > start."
                )
            if kind not in ("exon", "intron"):
                raise ValidationError(
                    f"GenomicMapper: span #{i} kind={kind!r}; "
                    f"expected 'exon' or 'intron'."
                )
            if prev_end is not None and gs < prev_end:
                raise ValidationError(
                    f"GenomicMapper: span #{i} starts at {gs} but the "
                    f"previous span ended at {prev_end}. Spans must be "
                    f"strictly ordered without overlap."
                )
            length = ge - gs
            if kind == "exon":
                disp_len = length * self._exon_scale
            else:
                if not self._collapse_introns or length < self._intron_min:
                    disp_len = float(length)
                else:
                    disp_len = length * self._intron_scale
            compiled.append(
                GenomicSpan(
                    genomic_start=int(gs),
                    genomic_end=int(ge),
                    kind=kind,
                    display_start=cursor,
                    display_end=cursor + disp_len,
                )
            )
            cursor += disp_len
            prev_end = ge

        self._spans: tuple[GenomicSpan, ...] = tuple(compiled)
        # Precompute lookup arrays for vectorized to_display / to_genomic.
        self._g_starts = np.asarray([s.genomic_start for s in compiled], dtype=np.int64)
        self._g_ends = np.asarray([s.genomic_end for s in compiled], dtype=np.int64)
        self._d_starts = np.asarray([s.display_start for s in compiled], dtype=np.float64)
        self._d_ends = np.asarray([s.display_end for s in compiled], dtype=np.float64)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def spans(self) -> tuple[GenomicSpan, ...]:
        """All compiled spans (read-only)."""
        return self._spans

    @property
    def display_extent(self) -> tuple[float, float]:
        """``(min, max)`` of the display axis. Always ``(0.0, total_display_len)``."""
        return (0.0, float(self._d_ends[-1]))

    @property
    def genomic_extent(self) -> tuple[int, int]:
        """``(genomic_start, genomic_end)`` (inclusive start, exclusive end)."""
        return (int(self._g_starts[0]), int(self._g_ends[-1]))

    @property
    def intron_scale(self) -> float:
        return self._intron_scale

    @property
    def exon_scale(self) -> float:
        return self._exon_scale

    # ------------------------------------------------------------------
    # Coordinate transforms
    # ------------------------------------------------------------------

    def to_display(self, pos: int | float) -> float:
        """Map a single genomic position to its display coordinate.

        Positions outside the mapper's extent are clamped to the nearest
        boundary — this matters for read-end positions that overshoot
        the gene by a few bases.
        """
        return float(self.to_display_array(np.asarray([pos], dtype=np.float64))[0])

    def to_display_array(self, positions: np.ndarray) -> np.ndarray:
        """Vectorized genomic → display.

        For each position, find the containing span via binary search
        and linearly interpolate within it.
        """
        pos = np.asarray(positions, dtype=np.float64)
        lo = float(self._g_starts[0])
        hi = float(self._g_ends[-1])
        pos_clamped = np.clip(pos, lo, hi)
        # bisect_right on genomic START gives the rightmost span whose
        # start ≤ pos. We then check end; if pos > end, the position
        # lies on the boundary between consecutive spans (== prev_end ==
        # next_start). In that case, we report the span boundary directly.
        idx = np.searchsorted(self._g_starts, pos_clamped, side="right") - 1
        idx = np.clip(idx, 0, len(self._g_starts) - 1)
        g_start = self._g_starts[idx]
        g_end = self._g_ends[idx]
        d_start = self._d_starts[idx]
        d_end = self._d_ends[idx]
        # Linear interp; safeguard against zero-length spans (shouldn't
        # happen given _validate, but defensive).
        gl = (g_end - g_start).astype(np.float64)
        gl[gl == 0] = 1.0
        frac = (pos_clamped - g_start) / gl
        return d_start + frac * (d_end - d_start)

    def to_genomic(self, display: float) -> float:
        """Map a single display coordinate back to genomic.

        Inverse of :meth:`to_display`. Positions outside the display
        extent clamp to ``genomic_extent``.
        """
        return float(self.to_genomic_array(np.asarray([display], dtype=np.float64))[0])

    def to_genomic_array(self, display: np.ndarray) -> np.ndarray:
        """Vectorized display → genomic."""
        d = np.asarray(display, dtype=np.float64)
        d_min = self._d_starts[0]
        d_max = self._d_ends[-1]
        d_clamped = np.clip(d, d_min, d_max)
        idx = np.searchsorted(self._d_starts, d_clamped, side="right") - 1
        idx = np.clip(idx, 0, len(self._d_starts) - 1)
        d_start = self._d_starts[idx]
        d_end = self._d_ends[idx]
        g_start = self._g_starts[idx].astype(np.float64)
        g_end = self._g_ends[idx].astype(np.float64)
        dl = d_end - d_start
        dl[dl == 0] = 1.0
        frac = (d_clamped - d_start) / dl
        return g_start + frac * (g_end - g_start)

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_intervals(
        cls,
        exons: Iterable[tuple[int, int]],
        *,
        intron_scale: float = 0.15,
        intron_min: int = 20,
        exon_scale: float | Literal["none"] = 1.0,
        collapse_introns: bool = True,
    ) -> "GenomicMapper":
        """Build a mapper from a list of EXON intervals.

        Intronic spans are filled in automatically between adjacent
        merged exons. Overlapping or adjacent exons are merged into a
        single span. The first / last exon determine the gene bounds —
        the caller must include the leftmost and rightmost transcript
        exons.

        Parameters
        ----------
        exons
            Iterable of ``(start, end)`` tuples (half-open, BED-style).
            Order does not matter; we sort + merge.
        """
        merged = _merge_intervals(list(exons))
        if not merged:
            raise ValidationError(
                "GenomicMapper.from_intervals: no exons supplied."
            )
        spans: list[tuple[int, int, Kind]] = []
        prev_end: int | None = None
        for gs, ge in merged:
            if prev_end is not None and gs > prev_end:
                spans.append((prev_end, gs, "intron"))
            spans.append((gs, ge, "exon"))
            prev_end = ge
        return cls(
            spans,
            intron_scale=intron_scale,
            intron_min=intron_min,
            exon_scale=exon_scale,
            collapse_introns=collapse_introns,
        )

    @classmethod
    def from_gene(
        cls,
        catalog: "object",
        gene_id: str,
        *,
        intron_scale: float = 0.15,
        intron_min: int = 20,
        exon_scale: float | Literal["none"] = 1.0,
        collapse_introns: bool = True,
        pad: int = 0,
    ) -> "GenomicMapper":
        """Build a mapper from a gene's exon union in a :class:`TranscriptCatalog`.

        The exon union across all transcripts of the gene gives the
        most stable display: junctions of one isoform fall *inside*
        another's exon (alternative splice sites), which is the common
        pattern we want to visualize.

        Parameters
        ----------
        catalog
            A :class:`~sclr.core.catalog.TranscriptCatalog`.
        gene_id
            Index value into ``catalog.genes``.
        pad
            Extend the gene bounds by this many bp on each side. Useful
            for read-stack plots where reads can overshoot annotated
            TSS / polyA. Default 0.
        intron_scale, intron_min, exon_scale, collapse_introns
            See :class:`GenomicMapper`.
        """
        if gene_id not in catalog.genes.index:
            raise ValidationError(
                f"GenomicMapper.from_gene: gene_id={gene_id!r} not in catalog."
            )
        tx_for_gene = catalog.transcripts[catalog.transcripts["gene_id"] == gene_id]
        if tx_for_gene.empty:
            raise ValidationError(
                f"GenomicMapper.from_gene: gene_id={gene_id!r} has no "
                f"transcripts in catalog."
            )
        tx_ids = set(tx_for_gene.index)
        exons_subset = catalog.exons[catalog.exons["tx_id"].isin(tx_ids)]
        if exons_subset.empty:
            raise ValidationError(
                f"GenomicMapper.from_gene: gene_id={gene_id!r} has no "
                f"exons in catalog.exons."
            )
        intervals = list(
            zip(exons_subset["start"].astype(int).to_numpy(),
                exons_subset["end"].astype(int).to_numpy() + 1)
        )
        # If the gene-level table has wider bounds (e.g. promoter / 3'UTR
        # extending past the unioned exons), respect them via `pad`-able
        # placeholder exons. We add pad to the outermost exons.
        if pad > 0:
            mapper_pad = pad
            # Sort first so we know the leftmost / rightmost segments.
            merged = _merge_intervals(intervals)
            first_start, first_end = merged[0]
            last_start, last_end = merged[-1]
            merged[0] = (max(0, first_start - mapper_pad), first_end)
            merged[-1] = (last_start, last_end + mapper_pad)
            intervals = merged
        return cls.from_intervals(
            intervals,
            intron_scale=intron_scale,
            intron_min=intron_min,
            exon_scale=exon_scale,
            collapse_introns=collapse_introns,
        )

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def tick_positions(self, n: int = 5) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(display_positions, genomic_labels)`` for ``n`` evenly
        spaced ticks across the display axis. Useful for matplotlib
        ``set_xticks`` / ``set_xticklabels``.
        """
        d_min, d_max = self.display_extent
        disp = np.linspace(d_min, d_max, n)
        gen = self.to_genomic_array(disp)
        return disp, np.round(gen).astype(np.int64)

    def __repr__(self) -> str:
        n_exon = sum(1 for s in self._spans if s.kind == "exon")
        n_intron = sum(1 for s in self._spans if s.kind == "intron")
        g0, g1 = self.genomic_extent
        d0, d1 = self.display_extent
        return (
            f"<GenomicMapper genomic={g0}-{g1} ({g1-g0:,} bp) → "
            f"display=0-{d1:.0f} ({n_exon} exons, {n_intron} introns, "
            f"intron_scale={self._intron_scale})>"
        )


# ---------------------------------------------------------------------------
# Interval merging utility (private)
# ---------------------------------------------------------------------------


def _merge_intervals(
    intervals: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Sort and merge overlapping/adjacent half-open intervals."""
    if not intervals:
        return []
    sorted_iv = sorted((int(a), int(b)) for a, b in intervals if b > a)
    merged: list[tuple[int, int]] = [sorted_iv[0]]
    for s, e in sorted_iv[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged
