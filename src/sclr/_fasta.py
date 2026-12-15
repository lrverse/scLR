"""FASTA helpers shared by the ``fasta=`` tools."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

__all__ = ["open_fasta", "require_contigs", "reverse_complement", "slice_1b"]

_COMPLEMENT = str.maketrans(
    "ACGTURYSWKMBDHVNacgturyswkmbdhvn",
    "TGCAAYRSWMKVHDBNtgcaayrswmkvhdbn",
)


def reverse_complement(seq: str) -> str:
    """Reverse complement of a nucleotide string (case and IUPAC codes preserved)."""
    return seq.translate(_COMPLEMENT)[::-1]


def open_fasta(fasta: str | Path):
    """Open an indexed FASTA via ``pysam.FastaFile`` (raising clearly if pysam is absent)."""
    from sclr.bam import require_pysam

    return require_pysam().FastaFile(str(fasta))


def slice_1b(chrom_seq: str, start_1b: int, end_1b: int) -> str | None:
    """Return the 1-based inclusive slice ``[start_1b, end_1b]`` or ``None`` if out of bounds."""
    if start_1b < 1 or end_1b < start_1b or end_1b > len(chrom_seq):
        return None
    return chrom_seq[start_1b - 1 : end_1b]


def require_contigs(fa, needed: Iterable[str], path) -> None:
    """Raise unless the open :class:`pysam.FastaFile` ``fa`` holds every contig in ``needed``.

    One up-front check instead of a ``KeyError`` per fetch; the message
    lists what the FASTA does hold so a ``chr1`` / ``1`` mismatch is visible.
    """
    have = set(fa.references)
    missing = sorted(set(needed) - have)
    if missing:
        msg = (
            f"{len(missing)} chromosome(s) of the catalog are absent from the FASTA {str(path)!r} "
            f"(e.g. {missing[:5]}); it holds {len(have)} sequence(s), e.g. {sorted(have)[:5]}. "
            "The FASTA and the annotation must use the same chromosome naming."
        )
        raise ValueError(msg)
