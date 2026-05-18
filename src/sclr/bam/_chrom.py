"""Chromosome-name normalization across UCSC / Ensembl conventions.

scLR catalogs (built from GENCODE/Ensembl GTF) usually carry UCSC-style
chromosome names (``chr1``, ``chrM``). Long-read BAMs from sicelore on
top of Ensembl reference carry Ensembl-style names (``1``, ``MT``).
:func:`build_chrom_map` produces a per-input mapping
``{user_chrom -> bam_chrom}`` so callers don't have to special-case.

The map is built eagerly from the BAM's ``references`` tuple and the
distinct chrom strings the caller provides — no probing, no guessing
per-read.

Rules (applied in this order; first match wins):
  1. exact match
  2. strip leading ``chr``
  3. add leading ``chr``
  4. ``chrM`` ↔ ``MT`` (and ``chrMT`` ↔ ``chrM`` symmetry)
  5. unmapped — entry is ``None``; caller MUST handle that explicitly
     (we do not raise here because dropping intergenic / spike-in
     contigs is a legitimate workflow).

This intentionally does *not* try fancy aliases (``GL000001.1`` vs
``chrUn_gl000001``); on a real reference mismatch we want the caller to
see "this site has no BAM contig" rather than a silent half-match.
"""

from __future__ import annotations

from typing import Iterable


def build_chrom_map(
    bam_references: Iterable[str],
    user_chroms: Iterable[str],
) -> dict[str, str | None]:
    """Build ``{user_chrom -> bam_chrom_or_None}`` for every distinct input chrom.

    Parameters
    ----------
    bam_references
        The BAM's ``AlignmentFile.references`` tuple (or equivalent).
    user_chroms
        Distinct chromosome strings as they appear in the caller's data
        (e.g. editing-site ``var['chrom']`` or polyA-site ``var['chrom']``).

    Returns
    -------
    dict
        Maps every input chrom to the matching BAM contig name, or
        ``None`` if no rule matched. Callers should warn / drop entries
        with a ``None`` target — never substitute silently.
    """
    bam_set = set(bam_references)
    out: dict[str, str | None] = {}
    for ch in user_chroms:
        if ch in bam_set:
            out[ch] = ch
        elif ch.startswith("chr") and ch[3:] in bam_set:
            out[ch] = ch[3:]
        elif not ch.startswith("chr") and ("chr" + ch) in bam_set:
            out[ch] = "chr" + ch
        elif ch in ("chrM", "M") and "MT" in bam_set:
            out[ch] = "MT"
        elif ch in ("chrMT", "MT") and "chrM" in bam_set:
            out[ch] = "chrM"
        else:
            out[ch] = None
    return out
