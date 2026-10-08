"""FASTA contig pre-flight shared by the ``fasta=`` tools."""

from __future__ import annotations

from collections.abc import Iterable

__all__ = ["require_contigs", "reverse_complement"]

_COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def reverse_complement(seq: str) -> str:
    """Reverse complement of a nucleotide string (case preserved)."""
    return seq.translate(_COMPLEMENT)[::-1]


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
