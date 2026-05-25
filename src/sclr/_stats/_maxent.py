"""Inline MaxEntScan splice-site scoring.

Port of Yeo & Burge (2004) "Maximum entropy modeling of short sequence
motifs with applications to RNA splicing signals" (*J Comput Biol*
11(2-3):377-94). Adapted from the MIT-licensed Python port at
`kepbod/maxentpy <https://github.com/kepbod/maxentpy>`_; the
constants and score-matrix files are the originals from Yeo &
Burge's supplementary tables. See ``sclr/resources/maxent/NOTICE``
for full attribution.

The algorithm
-------------
The "5' splice site" (donor) model takes a 9-nt window straddling
the exon/intron boundary (3 exon nt + 6 intron nt; positions 3-4
must be ``"GT"`` for the canonical donor dinucleotide). The "3'
splice site" (acceptor) model takes a 23-nt window (20 intron nt +
3 exon nt; positions 18-19 must be ``"AG"`` for the canonical
acceptor dinucleotide). Both models multiply a hand-tuned dinucleotide
"key" probability ratio by a position-aware "rest-of-window" lookup
trained from the GENCODE splice-site library.

The output is ``log2(score) = log2(key · rest)`` — positive values
indicate a more-than-background-likely splice site (typical canonical
sites score 8-12); negative values indicate sub-background (typically
alignment artefacts or weak cryptic sites).

Public surface
--------------
- :func:`score5` / :func:`score3`: scalar scoring of a single
  9-nt or 23-nt sequence.
- :func:`score5_batch` / :func:`score3_batch`: numpy-vectorised
  scoring of an iterable of sequences (used by
  :func:`sclr.core.junction_motif.score_motifs`).
- :func:`get_matrix5` / :func:`get_matrix3`: cached matrix accessors
  (loaded lazily from ``sclr.resources.maxent``).

Non-ACGT bases (typically ``N`` from soft-masked / unresolved
regions of the reference FASTA) cause the score to be ``NaN`` —
the score is genuinely undefined for unknown bases. Length
mismatches are programmer errors and raise
:class:`~sclr._exceptions.ValidationError` immediately.
"""

from __future__ import annotations

import math
from importlib.resources import files
from typing import Iterable, Optional

import numpy as np

from sclr._exceptions import ValidationError


__all__ = [
    "score5",
    "score3",
    "score5_batch",
    "score3_batch",
    "get_matrix5",
    "get_matrix3",
]


# ---------------------------------------------------------------------------
# Hand-tuned dinucleotide priors from Yeo & Burge §2.2 / §2.4
# (these *aren't* hyperparameters scLR tunes — they're the original
#  paper's calibration constants; do not change without re-deriving)
# ---------------------------------------------------------------------------

_BGD_5: dict[str, float] = {"A": 0.27, "C": 0.23, "G": 0.23, "T": 0.27}
_CONS1_5: dict[str, float] = {"A": 0.0040, "C": 0.0032, "G": 0.9896, "T": 0.0032}
_CONS2_5: dict[str, float] = {"A": 0.0034, "C": 0.0039, "G": 0.0042, "T": 0.9884}

_BGD_3: dict[str, float] = {"A": 0.27, "C": 0.23, "G": 0.23, "T": 0.27}
_CONS1_3: dict[str, float] = {"A": 0.9903, "C": 0.0032, "G": 0.0034, "T": 0.0030}
_CONS2_3: dict[str, float] = {"A": 0.0027, "C": 0.0037, "G": 0.9905, "T": 0.0030}

_LOG2: float = math.log(2.0)

# Score3's "rest-of-window" is a product of nine sub-matrix lookups
# (5 multiplied, 4 divided) at the following overlapping k-mer windows
# of the 21-nt "rest" string. The window definitions are from the
# original Perl ``score3.pl``; do NOT change without re-validating.
_SCORE3_WINDOWS: tuple[tuple[int, int], ...] = (
    (0,  7),   # matrix 0 — 7-mer
    (7,  14),  # matrix 1 — 7-mer
    (14, 21),  # matrix 2 — 7-mer
    (4,  11),  # matrix 3 — 7-mer
    (11, 18),  # matrix 4 — 7-mer
    (4,  7),   # matrix 5 — 3-mer
    (7,  11),  # matrix 6 — 4-mer
    (11, 14),  # matrix 7 — 3-mer
    (14, 18),  # matrix 8 — 4-mer
)


# ---------------------------------------------------------------------------
# Lazy-cached matrix loading
# ---------------------------------------------------------------------------


_MATRIX5_CACHE: Optional[dict[str, float]] = None
_MATRIX3_CACHE: Optional[dict[int, dict[int, float]]] = None


def _resource_path(filename: str):
    """Locate the matrix file in the packaged resources tree."""
    return files("sclr.resources.maxent").joinpath(filename)


def _load_matrix5() -> dict[str, float]:
    """Read ``score5_matrix.txt`` into ``{7mer_str: ratio}``.

    Validates that all 4**7 dense entries are present; truncation of
    the packaged resource raises :class:`ValidationError`.
    """
    matrix: dict[str, float] = {}
    with _resource_path("score5_matrix.txt").open("r") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 2:
                continue
            matrix[parts[0]] = float(parts[1])
    if len(matrix) != 4 ** 7:
        raise ValidationError(
            f"_load_matrix5: score5_matrix.txt has {len(matrix)} 7-mer "
            f"entries; expected {4 ** 7}. The packaged resource may be "
            "truncated."
        )
    return matrix


def _load_matrix3() -> dict[int, dict[int, float]]:
    """Read ``score3_matrix.txt`` into ``{sub_matrix_idx: {kmer_hash: ratio}}``.

    Loads the 9 sub-matrices declared by :data:`_SCORE3_WINDOWS` and
    validates the dense cardinality of each (5 × 4**7, then 4**3 /
    4**4 / 4**3 / 4**4).
    """
    matrix: dict[int, dict[int, float]] = {i: {} for i in range(9)}
    with _resource_path("score3_matrix.txt").open("r") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 3:
                continue
            n, m, s = parts
            matrix[int(n)][int(m)] = float(s)
    expected_sizes = (
        4 ** 7, 4 ** 7, 4 ** 7, 4 ** 7, 4 ** 7,  # 5 × 7-mer
        4 ** 3, 4 ** 4, 4 ** 3, 4 ** 4,           # 4 small k-mers
    )
    for i, expected in enumerate(expected_sizes):
        if len(matrix[i]) != expected:
            raise ValidationError(
                f"_load_matrix3: sub-matrix {i} has {len(matrix[i])} "
                f"entries; expected {expected}. The packaged resource "
                "may be truncated."
            )
    return matrix


def get_matrix5() -> dict[str, float]:
    """Load (or return cached) score5 7-mer matrix."""
    global _MATRIX5_CACHE
    if _MATRIX5_CACHE is None:
        _MATRIX5_CACHE = _load_matrix5()
    return _MATRIX5_CACHE


def get_matrix3() -> dict[int, dict[int, float]]:
    """Load (or return cached) score3 9-sub-matrix bundle."""
    global _MATRIX3_CACHE
    if _MATRIX3_CACHE is None:
        _MATRIX3_CACHE = _load_matrix3()
    return _MATRIX3_CACHE


# ---------------------------------------------------------------------------
# Sequence → integer hash (base-4 with A=0/C=1/G=2/T=3)
# ---------------------------------------------------------------------------


_BASE_TO_INT: dict[str, int] = {"A": 0, "C": 1, "G": 2, "T": 3}


def _hashseq(seq: str) -> Optional[int]:
    """Base-4 hash of an A/C/G/T string. Returns None on any non-ACGT base."""
    h = 0
    for c in seq:
        v = _BASE_TO_INT.get(c)
        if v is None:
            return None
        h = (h << 2) | v   # equivalent to h * 4 + v, but faster
    return h


# ---------------------------------------------------------------------------
# Scalar scoring
# ---------------------------------------------------------------------------


def score5(seq: str, *, matrix: Optional[dict[str, float]] = None) -> float:
    """Score a single 9-nt 5' splice site window.

    Parameters
    ----------
    seq
        9-character string: 3 exon nt + 6 intron nt. Case-insensitive.
        Positions 3-4 are the donor dinucleotide (canonical GT). Non-
        ACGT bases (e.g. ``N``) cause the score to be ``NaN``.
    matrix
        Pre-loaded matrix from :func:`get_matrix5` for hot loops.
        ``None`` (default) uses the module-level cache.

    Returns
    -------
    float
        ``log2(key · rest)``. Canonical strong donors score 8-12;
        cryptic / weak sites score 0-5; below-background sites
        return negative values. ``NaN`` for unscoreable input
        (any non-ACGT base in either the donor dinucleotide or the
        7-nt "rest" lookup).

    Raises
    ------
    ValidationError
        ``len(seq) != 9`` — programmer error; upstream sequence
        extraction must guarantee the canonical window length.
    """
    if len(seq) != 9:
        raise ValidationError(
            f"score5: sequence length must be 9 (got {len(seq)})"
        )
    seq_u = seq.upper()
    base0, base1 = seq_u[3], seq_u[4]
    if base0 not in _BASE_TO_INT or base1 not in _BASE_TO_INT:
        return float("nan")
    key_score = (
        _CONS1_5[base0] * _CONS2_5[base1]
        / (_BGD_5[base0] * _BGD_5[base1])
    )
    rest = seq_u[:3] + seq_u[5:]   # 7-mer
    if matrix is None:
        matrix = get_matrix5()
    rest_score = matrix.get(rest)
    if rest_score is None:
        # rest contains a non-ACGT base
        return float("nan")
    return math.log(key_score * rest_score) / _LOG2


def score3(
    seq: str,
    *,
    matrix: Optional[dict[int, dict[int, float]]] = None,
) -> float:
    """Score a single 23-nt 3' splice site window.

    Parameters
    ----------
    seq
        23-character string: 20 intron nt + 3 exon nt. Case-insensitive.
        Positions 18-19 are the acceptor dinucleotide (canonical AG).
        Non-ACGT bases cause the score to be ``NaN``.
    matrix
        Pre-loaded matrix bundle from :func:`get_matrix3` for hot
        loops. ``None`` (default) uses the module-level cache.

    Returns
    -------
    float
        ``log2(key · rest)`` with ``rest`` aggregating nine overlapping
        sub-matrix lookups per Yeo & Burge §2.4. Canonical strong
        acceptors score 8-12. ``NaN`` for unscoreable input (any
        non-ACGT base in the acceptor dinucleotide or the 21-nt "rest").

    Raises
    ------
    ValidationError
        ``len(seq) != 23`` — programmer error; upstream sequence
        extraction must guarantee the canonical window length.
    """
    if len(seq) != 23:
        raise ValidationError(
            f"score3: sequence length must be 23 (got {len(seq)})"
        )
    seq_u = seq.upper()
    base0, base1 = seq_u[18], seq_u[19]
    if base0 not in _BASE_TO_INT or base1 not in _BASE_TO_INT:
        return float("nan")
    key_score = (
        _CONS1_3[base0] * _CONS2_3[base1]
        / (_BGD_3[base0] * _BGD_3[base1])
    )
    rest = seq_u[:18] + seq_u[20:]   # 21 nt

    if matrix is None:
        matrix = get_matrix3()

    rest_score = 1.0
    for i, (start, end) in enumerate(_SCORE3_WINDOWS):
        h = _hashseq(rest[start:end])
        if h is None:
            return float("nan")
        # ``_load_matrix3`` validates dense cardinality at import time,
        # so every ACGT-derived hash MUST be in ``matrix[i]`` — if it
        # isn't, the packaged resource is corrupt and we want a loud
        # ``KeyError`` (not a silent NaN that masks the bug).
        v = matrix[i][h]
        if i < 5:
            rest_score *= v
        else:
            rest_score /= v
    return math.log(key_score * rest_score) / _LOG2


# ---------------------------------------------------------------------------
# Vectorised batch scoring (preferred path for per-junction scans)
# ---------------------------------------------------------------------------


def score5_batch(sequences: Iterable[str]) -> np.ndarray:
    """Score many 9-nt windows; ``NaN`` for any invalid sequence.

    Equivalent to ``np.array([score5(s) for s in sequences])`` but
    pulls the matrix once and uses a slim inner loop.

    Parameters
    ----------
    sequences
        Iterable of 9-nt strings. Each is validated; length mismatches
        raise :class:`ValidationError` (this is a programmer error
        — sequence extraction upstream should guarantee the length).

    Returns
    -------
    numpy.ndarray
        ``float64`` array of scores, same length / order as input.
    """
    matrix = get_matrix5()
    seqs = list(sequences)
    out = np.full(len(seqs), np.nan, dtype=np.float64)
    for i, seq in enumerate(seqs):
        if len(seq) != 9:
            raise ValidationError(
                f"score5_batch[{i}]: sequence length must be 9 "
                f"(got {len(seq)} for {seq!r})"
            )
        seq_u = seq.upper()
        b0, b1 = seq_u[3], seq_u[4]
        if b0 not in _BASE_TO_INT or b1 not in _BASE_TO_INT:
            continue
        key_score = (
            _CONS1_5[b0] * _CONS2_5[b1]
            / (_BGD_5[b0] * _BGD_5[b1])
        )
        rest = seq_u[:3] + seq_u[5:]
        rest_score = matrix.get(rest)
        if rest_score is None:
            continue
        out[i] = math.log(key_score * rest_score) / _LOG2
    return out


def score3_batch(sequences: Iterable[str]) -> np.ndarray:
    """Score many 23-nt windows; ``NaN`` for any invalid sequence.

    Equivalent to ``np.array([score3(s) for s in sequences])`` but
    pulls the matrix once and uses a slim inner loop.

    Parameters
    ----------
    sequences
        Iterable of 23-nt strings. Each is validated; length
        mismatches raise :class:`ValidationError` (programmer error
        — sequence extraction upstream should guarantee the length).

    Returns
    -------
    numpy.ndarray
        ``float64`` array of scores, same length / order as input.
        Entries are ``NaN`` where the input contains any non-ACGT
        base in either the acceptor dinucleotide or the 21-nt "rest".

    Raises
    ------
    ValidationError
        Any sequence has ``len(seq) != 23``.
    """
    matrix = get_matrix3()
    seqs = list(sequences)
    out = np.full(len(seqs), np.nan, dtype=np.float64)
    for i, seq in enumerate(seqs):
        if len(seq) != 23:
            raise ValidationError(
                f"score3_batch[{i}]: sequence length must be 23 "
                f"(got {len(seq)} for {seq!r})"
            )
        seq_u = seq.upper()
        b0, b1 = seq_u[18], seq_u[19]
        if b0 not in _BASE_TO_INT or b1 not in _BASE_TO_INT:
            continue
        key_score = (
            _CONS1_3[b0] * _CONS2_3[b1]
            / (_BGD_3[b0] * _BGD_3[b1])
        )
        rest = seq_u[:18] + seq_u[20:]
        rest_score = 1.0
        ok = True
        for j, (start, end) in enumerate(_SCORE3_WINDOWS):
            h = _hashseq(rest[start:end])
            if h is None:
                ok = False
                break
            # See note in ``score3``: dense-matrix validation at load
            # time guarantees every ACGT-hash key exists; we want a
            # loud ``KeyError`` if it doesn't (resource corruption).
            v = matrix[j][h]
            if j < 5:
                rest_score *= v
            else:
                rest_score /= v
        if ok:
            out[i] = math.log(key_score * rest_score) / _LOG2
    return out
