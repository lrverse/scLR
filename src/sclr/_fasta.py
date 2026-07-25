"""FASTA pre-flight checks shared by the FASTA-augmented ``tl`` tools.

Lives outside the individual tools because a chromosome-naming mismatch
between the annotation and the genome is the most common way a
``fasta=`` run goes wrong, and every caller should report it the same
way.
"""

from __future__ import annotations

from typing import Iterable


__all__ = ["require_contigs"]


def require_contigs(fa, needed: Iterable[str], path, caller: str) -> None:
    """Raise unless ``fa`` holds every contig in ``needed``.

    Parameters
    ----------
    fa
        An open :class:`pysam.FastaFile`.
    needed
        Contig names the caller is about to fetch from.
    path
        The FASTA path, quoted back in the error message.
    caller
        Public function name to prefix the error with (``"tl.x"``).

    Notes
    -----
    pysam raises ``KeyError`` per fetch for an unknown contig, which is
    easy to swallow one record at a time — and swallowing it turns a
    naming mismatch into a plausible-looking biological result rather
    than an error. Checking up front collapses that into one failure.
    The message reports what the FASTA *does* hold, so ``chr1`` vs ``1``
    is visible without going and grepping the file.
    """
    have = set(fa.references)
    missing = sorted(set(needed) - have)
    if not missing:
        return
    raise ValueError(
        f"{caller}: {len(missing)} chromosome(s) referenced by the catalog "
        f"are absent from the FASTA {str(path)!r} (e.g. {missing[:5]}); the "
        f"FASTA holds {len(have)} sequence(s), e.g. {sorted(have)[:5]}. The "
        "FASTA and the annotation must use the same chromosome naming "
        "(e.g. both 'chr1' or both '1')."
    )
