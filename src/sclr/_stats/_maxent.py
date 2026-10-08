"""MaxEntScan 5' / 3' splice-site scoring (Yeo & Burge 2004).

Adapted from the MIT-licensed port at kepbod/maxentpy; the constants
and score matrices are the originals from Yeo & Burge's supplementary
tables (see ``sclr/resources/maxent/NOTICE``). A donor window is 9 nt
(3 exon + 6 intron, ``GT`` at positions 3-4); an acceptor window is 23
nt (20 intron + 3 exon, ``AG`` at positions 18-19). Scores are
``log2(key · rest)``; non-ACGT bases give NaN and a wrong window length
raises.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from functools import cache
from importlib.resources import files

import numpy as np

__all__ = [
    "get_matrix3",
    "get_matrix5",
    "score3",
    "score3_batch",
    "score5",
    "score5_batch",
]


# Dinucleotide priors from Yeo & Burge §2.2 / §2.4.

_BGD_5: dict[str, float] = {"A": 0.27, "C": 0.23, "G": 0.23, "T": 0.27}
_CONS1_5: dict[str, float] = {"A": 0.0040, "C": 0.0032, "G": 0.9896, "T": 0.0032}
_CONS2_5: dict[str, float] = {"A": 0.0034, "C": 0.0039, "G": 0.0042, "T": 0.9884}

_BGD_3: dict[str, float] = {"A": 0.27, "C": 0.23, "G": 0.23, "T": 0.27}
_CONS1_3: dict[str, float] = {"A": 0.9903, "C": 0.0032, "G": 0.0034, "T": 0.0030}
_CONS2_3: dict[str, float] = {"A": 0.0027, "C": 0.0037, "G": 0.9905, "T": 0.0030}

_LOG2: float = math.log(2.0)

# The score3 "rest" term multiplies five and divides by four sub-matrix
# lookups at these k-mer windows of the 21-nt rest string (score3.pl).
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




def _resource_path(filename: str):
    """Locate the matrix file in the packaged resources tree."""
    return files("sclr.resources.maxent").joinpath(filename)


def _load_matrix5() -> dict[str, float]:
    """Read ``score5_matrix.txt`` into ``{7mer_str: ratio}``.

    Validates that all 4**7 dense entries are present; truncation of
    the packaged resource raises :class:`ValueError`.
    """
    matrix: dict[str, float] = {}
    with _resource_path("score5_matrix.txt").open("r") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 2:
                continue
            matrix[parts[0]] = float(parts[1])
    if len(matrix) != 4 ** 7:
        msg = f"score5_matrix.txt has {len(matrix)} 7-mer entries; expected {4 ** 7}"
        raise ValueError(msg)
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
            msg = f"score3_matrix.txt sub-matrix {i} has {len(matrix[i])} entries; expected {expected}"
            raise ValueError(msg)
    return matrix


@cache
def get_matrix5() -> dict[str, float]:
    """Return the score5 7-mer matrix, loaded once."""
    return _load_matrix5()


@cache
def get_matrix3() -> dict[int, dict[int, float]]:
    """Return the score3 bundle of nine sub-matrices, loaded once."""
    return _load_matrix3()


_BASE_TO_INT: dict[str, int] = {"A": 0, "C": 1, "G": 2, "T": 3}


def _hashseq(seq: str) -> int | None:
    """Base-4 hash of an A/C/G/T string. Returns None on any non-ACGT base."""
    h = 0
    for c in seq:
        v = _BASE_TO_INT.get(c)
        if v is None:
            return None
        h = (h << 2) | v
    return h


def score5(seq: str, *, matrix: dict[str, float] | None = None) -> float:
    """``log2(key · rest)`` of a 9-nt donor window; ``matrix`` is a pre-loaded :func:`get_matrix5`."""
    if len(seq) != 9:
        msg = f"sequence length must be 9 (got {len(seq)})"
        raise ValueError(msg)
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
    matrix: dict[int, dict[int, float]] | None = None,
) -> float:
    """``log2(key · rest)`` of a 23-nt acceptor window; ``matrix`` is a pre-loaded :func:`get_matrix3`."""
    if len(seq) != 23:
        msg = f"sequence length must be 23 (got {len(seq)})"
        raise ValueError(msg)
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
        # every ACGT hash is present (dense cardinality is validated on load)
        v = matrix[i][h]
        if i < 5:
            rest_score *= v
        else:
            rest_score /= v
    return math.log(key_score * rest_score) / _LOG2


def score5_batch(sequences: Iterable[str]) -> np.ndarray:
    """:func:`score5` over an iterable of 9-nt windows; ``NaN`` where unscoreable."""
    matrix = get_matrix5()
    return np.array([score5(s, matrix=matrix) for s in sequences], dtype=np.float64)


def score3_batch(sequences: Iterable[str]) -> np.ndarray:
    """:func:`score3` over an iterable of 23-nt windows; ``NaN`` where unscoreable."""
    matrix = get_matrix3()
    return np.array([score3(s, matrix=matrix) for s in sequences], dtype=np.float64)
