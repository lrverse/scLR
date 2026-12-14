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
_BGD: dict[str, float] = {"A": 0.27, "C": 0.23, "G": 0.23, "T": 0.27}
_CONS1_5: dict[str, float] = {"A": 0.0040, "C": 0.0032, "G": 0.9896, "T": 0.0032}
_CONS2_5: dict[str, float] = {"A": 0.0034, "C": 0.0039, "G": 0.0042, "T": 0.9884}
_CONS1_3: dict[str, float] = {"A": 0.9903, "C": 0.0032, "G": 0.0034, "T": 0.0030}
_CONS2_3: dict[str, float] = {"A": 0.0027, "C": 0.0037, "G": 0.9905, "T": 0.0030}

# The score3 "rest" term multiplies five and divides by four sub-matrix
# lookups at these k-mer windows of the 21-nt rest string (score3.pl).
_SCORE3_WINDOWS: tuple[tuple[int, int], ...] = (
    (0, 7),    # matrix 0 — 7-mer
    (7, 14),   # matrix 1 — 7-mer
    (14, 21),  # matrix 2 — 7-mer
    (4, 11),   # matrix 3 — 7-mer
    (11, 18),  # matrix 4 — 7-mer
    (4, 7),    # matrix 5 — 3-mer
    (7, 11),   # matrix 6 — 4-mer
    (11, 14),  # matrix 7 — 3-mer
    (14, 18),  # matrix 8 — 4-mer
)

_SCORE3_SHIFTS_MASKS: tuple[tuple[int, int], ...] = tuple(
    (2 * (21 - end), (1 << (2 * (end - start))) - 1) for start, end in _SCORE3_WINDOWS
)

_BASE_TO_INT: dict[str, int] = {"A": 0, "C": 1, "G": 2, "T": 3}

_BYTE_LUT = np.full(256, 255, dtype=np.uint8)
for _ch, _code in (("A", 0), ("a", 0), ("C", 1), ("c", 1), ("G", 2), ("g", 2), ("T", 3), ("t", 3)):
    _BYTE_LUT[ord(_ch)] = _code

_BASES = ("A", "C", "G", "T")
_LOG2_KEY5 = np.array(
    [
        math.log2(_CONS1_5[b0] * _CONS2_5[b1] / (_BGD[b0] * _BGD[b1]))
        for b0 in _BASES
        for b1 in _BASES
    ],
    dtype=np.float64,
)
_LOG2_KEY3 = np.array(
    [
        math.log2(_CONS1_3[b0] * _CONS2_3[b1] / (_BGD[b0] * _BGD[b1]))
        for b0 in _BASES
        for b1 in _BASES
    ],
    dtype=np.float64,
)


def _hashseq(seq: str) -> int | None:
    """Base-4 hash of an uppercase A/C/G/T string. Returns None on any non-ACGT base."""
    h = 0
    for c in seq:
        v = _BASE_TO_INT.get(c)
        if v is None:
            return None
        h = (h << 2) | v
    return h


@cache
def get_matrix5() -> dict[str, float]:
    """Return the score5 7-mer matrix ``{7mer_str: ratio}``, loaded and validated once."""
    matrix: dict[str, float] = {}
    with files("sclr.resources.maxent").joinpath("score5_matrix.txt").open("r") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 2:
                continue
            matrix[parts[0]] = float(parts[1])
    if len(matrix) != 4 ** 7:
        msg = f"score5_matrix.txt has {len(matrix)} 7-mer entries; expected {4 ** 7}"
        raise ValueError(msg)
    return matrix


@cache
def get_matrix3() -> dict[int, dict[int, float]]:
    """Return the score3 bundle of nine sub-matrices, loaded and validated once."""
    matrix: dict[int, dict[int, float]] = {i: {} for i in range(9)}
    with files("sclr.resources.maxent").joinpath("score3_matrix.txt").open("r") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 3:
                continue
            n, m, s = parts
            matrix[int(n)][int(m)] = float(s)
    expected_sizes = (
        4 ** 7, 4 ** 7, 4 ** 7, 4 ** 7, 4 ** 7,
        4 ** 3, 4 ** 4, 4 ** 3, 4 ** 4,
    )
    for i, expected in enumerate(expected_sizes):
        if len(matrix[i]) != expected:
            msg = f"score3_matrix.txt sub-matrix {i} has {len(matrix[i])} entries; expected {expected}"
            raise ValueError(msg)
    return matrix


@cache
def _get_log2_lut5() -> np.ndarray:
    """Compact 1-D ``log2(ratio)`` LUT indexed by 14-bit base-4 hash of the 7-mer rest."""
    mat = get_matrix5()
    lut = np.empty(4 ** 7, dtype=np.float64)
    for kmer, val in mat.items():
        h = _hashseq(kmer)
        if h is not None:
            lut[h] = math.log2(val)
    return lut


@cache
def _get_log2_lut3() -> tuple[np.ndarray, ...]:
    """Nine 1-D ``±log2(ratio)`` LUTs for score3 (sub-matrices 5..8 pre-negated for pure addition)."""
    mat = get_matrix3()
    expected_sizes = (
        4 ** 7, 4 ** 7, 4 ** 7, 4 ** 7, 4 ** 7,
        4 ** 3, 4 ** 4, 4 ** 3, 4 ** 4,
    )
    luts: list[np.ndarray] = []
    for i, size in enumerate(expected_sizes):
        arr = np.empty(size, dtype=np.float64)
        sign = 1.0 if i < 5 else -1.0
        for h, val in mat[i].items():
            arr[h] = sign * math.log2(val)
        luts.append(arr)
    return tuple(luts)


def score5(seq: str, *, matrix: dict[str, float] | None = None) -> float:
    """``log2(key · rest)`` of a 9-nt donor window; ``matrix`` is an optional :func:`get_matrix5`."""
    if len(seq) != 9:
        msg = f"sequence length must be 9 (got {len(seq)})"
        raise ValueError(msg)
    seq_u = seq.upper()
    b0 = _BASE_TO_INT.get(seq_u[3])
    b1 = _BASE_TO_INT.get(seq_u[4])
    if b0 is None or b1 is None:
        return float("nan")
    rest = seq_u[:3] + seq_u[5:]
    if matrix is None:
        h = _hashseq(rest)
        if h is None:
            return float("nan")
        return float(_LOG2_KEY5[(b0 << 2) | b1] + _get_log2_lut5()[h])
    rest_score = matrix.get(rest)
    if rest_score is None:
        return float("nan")
    return float(_LOG2_KEY5[(b0 << 2) | b1] + math.log2(rest_score))


def score3(
    seq: str,
    *,
    matrix: dict[int, dict[int, float]] | None = None,
) -> float:
    """``log2(key · rest)`` of a 23-nt acceptor window; ``matrix`` is an optional :func:`get_matrix3`."""
    if len(seq) != 23:
        msg = f"sequence length must be 23 (got {len(seq)})"
        raise ValueError(msg)
    seq_u = seq.upper()
    b0 = _BASE_TO_INT.get(seq_u[18])
    b1 = _BASE_TO_INT.get(seq_u[19])
    if b0 is None or b1 is None:
        return float("nan")
    rest = seq_u[:18] + seq_u[20:]
    h_full = _hashseq(rest)
    if h_full is None:
        return float("nan")
    key_log2 = float(_LOG2_KEY3[(b0 << 2) | b1])
    if matrix is None:
        luts = _get_log2_lut3()
        total = key_log2
        for i, (shift, mask) in enumerate(_SCORE3_SHIFTS_MASKS):
            total += float(luts[i][(h_full >> shift) & mask])
        return total
    rest_score = 1.0
    for i, (shift, mask) in enumerate(_SCORE3_SHIFTS_MASKS):
        v = matrix[i][(h_full >> shift) & mask]
        if i < 5:
            rest_score *= v
        else:
            rest_score /= v
    return float(key_log2 + math.log2(rest_score))


def _encode_batch(sequences: Iterable[str], expected_len: int) -> tuple[np.ndarray, int]:
    """Validate fixed length and map an iterable of DNA strings to ``(n, expected_len)`` 0..3 / 255 codes."""
    seq_list = list(sequences)
    n = len(seq_list)
    if n == 0:
        return np.empty((0, expected_len), dtype=np.uint8), 0
    for s in seq_list:
        if len(s) != expected_len:
            msg = f"sequence length must be {expected_len} (got {len(s)})"
            raise ValueError(msg)
    raw = b"".join(s.encode("ascii", errors="replace") for s in seq_list)
    codes = _BYTE_LUT[np.frombuffer(raw, dtype=np.uint8).reshape(n, expected_len)]
    return codes, n


def score5_batch(sequences: Iterable[str]) -> np.ndarray:
    """Vectorized :func:`score5` over an iterable of 9-nt windows; ``NaN`` where unscoreable."""
    codes, n = _encode_batch(sequences, 9)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    out = np.full(n, np.nan, dtype=np.float64)
    valid = (codes < 4).all(axis=1)
    if not valid.any():
        return out
    c = codes[valid].astype(np.int64)
    key_idx = (c[:, 3] << 2) | c[:, 4]
    h = (
        (c[:, 0] << 12) | (c[:, 1] << 10) | (c[:, 2] << 8)
        | (c[:, 5] << 6) | (c[:, 6] << 4) | (c[:, 7] << 2) | c[:, 8]
    )
    out[valid] = _LOG2_KEY5[key_idx] + _get_log2_lut5()[h]
    return out


def score3_batch(sequences: Iterable[str]) -> np.ndarray:
    """Vectorized :func:`score3` over an iterable of 23-nt windows; ``NaN`` where unscoreable."""
    codes, n = _encode_batch(sequences, 23)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    out = np.full(n, np.nan, dtype=np.float64)
    valid = (codes < 4).all(axis=1)
    if not valid.any():
        return out
    c = codes[valid].astype(np.int64)
    key_idx = (c[:, 18] << 2) | c[:, 19]
    rest = np.concatenate([c[:, :18], c[:, 20:]], axis=1)  # (m, 21)
    shifts = np.arange(40, -1, -2, dtype=np.int64)
    h_full = np.bitwise_or.reduce(rest << shifts, axis=1)
    luts = _get_log2_lut3()
    acc = _LOG2_KEY3[key_idx].copy()
    for i, (shift, mask) in enumerate(_SCORE3_SHIFTS_MASKS):
        acc += luts[i][(h_full >> shift) & mask]
    out[valid] = acc
    return out
