"""Splice-site motif strength for every junction of a catalog.

``method="maxent"`` scores the 9-nt donor and 23-nt acceptor windows
with MaxEntScan (Yeo & Burge 2004; :mod:`sclr._stats._maxent`).
``method="spliceai"`` runs the SpliceAI ensemble (Jaganathan et al.
2019) on a 10 kb window around each exonic splice-site boundary; it
needs the ``[spliceai]`` extra and its model weights are licensed
CC BY-NC 4.0.
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from functools import cache
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from sclr._fasta import open_fasta, reverse_complement, slice_1b
from sclr._stats._maxent import score3_batch, score5_batch

__all__ = ["score_motifs"]


MotifMethod = Literal["maxent", "spliceai"]


def score_motifs(
    catalog,
    fasta: str | Path,
    *,
    method: MotifMethod = "maxent",
    write: bool = True,
    spliceai_batch_size: int = 16,
    spliceai_n_jobs_models: int = 5,
) -> pd.DataFrame:
    """Score donor and acceptor motif strength for every catalog junction.

    Parameters
    ----------
    catalog
        :class:`~lrdata.TranscriptCatalog` whose ``junctions`` table
        holds ``chrom`` / ``start`` / ``end`` / ``strand`` (intron
        bounds, 1-based inclusive).
    fasta
        Indexed genome FASTA; chromosome names must match the catalog.
    method
        ``"maxent"`` or ``"spliceai"``.
    write
        Write the score columns onto ``catalog.junctions``.
    spliceai_batch_size
        Windows per Keras ``predict_on_batch`` call (must be >= 1).
    spliceai_n_jobs_models
        How many of the five SpliceAI ensemble members to average (1-5).

    Returns
    -------
    DataFrame indexed like ``catalog.junctions`` with ``maxent_5p`` /
    ``maxent_3p`` (log2 odds) or ``spliceai_donor`` / ``spliceai_acceptor``
    (probabilities). NaN marks sites that could not be scored; one
    ``UserWarning`` summarises the causes (chromosome absent from the
    FASTA, window off the chromosome edge, strand neither ``+`` nor
    ``-``, and for ``maxent``, non-ACGT bases; SpliceAI encodes non-ACGT
    bases as all-zero one-hot vectors matching upstream SpliceAI).
    """
    if method == "maxent":
        return _score_maxent(catalog, fasta, write=write)
    if method == "spliceai":
        if not (1 <= int(spliceai_n_jobs_models) <= 5):
            msg = f"spliceai_n_jobs_models must be in 1..5, got {spliceai_n_jobs_models}"
            raise ValueError(msg)
        if int(spliceai_batch_size) < 1:
            msg = f"spliceai_batch_size must be >= 1, got {spliceai_batch_size}"
            raise ValueError(msg)
        return _score_spliceai(
            catalog, fasta, write=write,
            batch_size=int(spliceai_batch_size),
            n_models=int(spliceai_n_jobs_models),
        )
    msg = f"method={method!r}; expected 'maxent' or 'spliceai'"
    raise ValueError(msg)


# ---------------------------------------------------------------------------
# Sequence extraction & warning helpers
# ---------------------------------------------------------------------------

# Sentinels for a window that could not be retrieved: right length, score NaN.
_NO_SEQ_5P = "N" * 9
_NO_SEQ_3P = "N" * 23


def _warn_unscored(method: str, **counts: int) -> None:
    labels = {
        "chrom_missing": "splice site(s) on a chromosome absent from the FASTA (chrom-naming mismatch?)",
        "edge_truncated": "window(s) truncated by a chromosome edge",
        "bad_strand": "junction(s) with strand neither '+' nor '-'",
        "ambiguous": "window(s) containing non-ACGT bases",
    }
    parts = [f"{n} {labels[k]}" for k, n in counts.items() if n > 0]
    if parts:
        warnings.warn(
            f"score_motifs(method={method!r}): {'; '.join(parts)}; those scores are NaN.",
            UserWarning,
            stacklevel=3,
        )


# ---------------------------------------------------------------------------
# MaxEntScan (chromosome-batched slicing)
# ---------------------------------------------------------------------------


def _score_maxent(catalog, fasta, *, write: bool) -> pd.DataFrame:
    jc = catalog.junctions
    n = len(jc)
    chroms = jc["chrom"].astype(str).to_numpy()
    starts = jc["start"].to_numpy(dtype=np.int64, copy=False)
    ends = jc["end"].to_numpy(dtype=np.int64, copy=False)
    strands = jc["strand"].astype(str).to_numpy()

    seqs_5p = [_NO_SEQ_5P] * n
    seqs_3p = [_NO_SEQ_3P] * n
    retrieved_5p = np.zeros(n, dtype=bool)
    retrieved_3p = np.zeros(n, dtype=bool)
    n_chrom_missing = n_edge_truncated = n_bad_strand = 0

    rows_by_chrom: dict[str, list[int]] = defaultdict(list)
    for i in range(n):
        if strands[i] in ("+", "-"):
            rows_by_chrom[chroms[i]].append(i)
        else:
            n_bad_strand += 1

    with open_fasta(fasta) as fa:
        chrom_set = set(fa.references)
        for chrom, idxs in rows_by_chrom.items():
            if chrom not in chrom_set:
                n_chrom_missing += 2 * len(idxs)
                continue
            chrom_seq = fa.fetch(chrom)
            for i in idxs:
                intron_s = int(starts[i])
                intron_e = int(ends[i])
                # Donor window: 3 exonic + 6 intronic nt; acceptor: 20 intronic
                # + 3 exonic, both in mRNA orientation.
                if strands[i] == "+":
                    s5 = slice_1b(chrom_seq, intron_s - 3, intron_s + 5)
                    s3 = slice_1b(chrom_seq, intron_e - 19, intron_e + 3)
                else:
                    raw5 = slice_1b(chrom_seq, intron_e - 5, intron_e + 3)
                    raw3 = slice_1b(chrom_seq, intron_s - 3, intron_s + 19)
                    s5 = None if raw5 is None else reverse_complement(raw5)
                    s3 = None if raw3 is None else reverse_complement(raw3)

                if s5 is None:
                    n_edge_truncated += 1
                else:
                    seqs_5p[i] = s5
                    retrieved_5p[i] = True
                if s3 is None:
                    n_edge_truncated += 1
                else:
                    seqs_3p[i] = s3
                    retrieved_3p[i] = True

    scores_5p = score5_batch(seqs_5p)
    scores_3p = score3_batch(seqs_3p)
    n_ambiguous = int(
        (np.isnan(scores_5p) & retrieved_5p).sum()
        + (np.isnan(scores_3p) & retrieved_3p).sum()
    )
    _warn_unscored(
        "maxent", chrom_missing=n_chrom_missing, edge_truncated=n_edge_truncated,
        bad_strand=n_bad_strand, ambiguous=n_ambiguous,
    )

    out = pd.DataFrame({"maxent_5p": scores_5p, "maxent_3p": scores_3p}, index=jc.index)
    if write:
        jc["maxent_5p"] = scores_5p
        jc["maxent_3p"] = scores_3p
    return out


# ---------------------------------------------------------------------------
# SpliceAI (chromosome-batched & deduplicated across shared splice sites)
# ---------------------------------------------------------------------------


@cache
def _warn_spliceai_license() -> None:
    warnings.warn(
        "score_motifs(method='spliceai'): SpliceAI's model weights are "
        "licensed CC BY-NC 4.0 (non-commercial); see "
        "https://github.com/Illumina/SpliceAI.",
        UserWarning,
        stacklevel=3,
    )


@cache
def _load_spliceai_model(index: int):
    try:
        from importlib.resources import files

        from keras.models import load_model
        model_dir = files("spliceai").joinpath("models")
    except ImportError as exc:
        msg = (
            "score_motifs(method='spliceai') needs the spliceai, keras and "
            "tensorflow packages: pip install sclr-python[spliceai]"
        )
        raise ImportError(msg) from exc
    return load_model(str(model_dir.joinpath(f"spliceai{index}.h5")))


def _import_spliceai_models(n_models: int) -> list:
    return [_load_spliceai_model(i) for i in range(1, n_models + 1)]


_ONE_HOT_TABLE = np.asarray(
    [[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    dtype=np.float32,
)
_BYTE_TO_CODE = np.zeros(256, dtype=np.uint8)
_BYTE_TO_CODE[np.frombuffer(b"ACGTacgt", dtype=np.uint8)] = [1, 2, 3, 4, 1, 2, 3, 4]


def _one_hot_encode(seq: str) -> np.ndarray:
    """``(len(seq), 4)`` one-hot; any non-ACGT byte is an all-zero row."""
    codes = _BYTE_TO_CODE[np.frombuffer(seq.encode("latin-1"), dtype=np.uint8)]
    return _ONE_HOT_TABLE[codes]


_SPLICEAI_WINDOW_HALF = 5000
_SPLICEAI_ACCEPTOR_CHANNEL = 1
_SPLICEAI_DONOR_CHANNEL = 2


def _score_spliceai(
    catalog, fasta, *, write: bool, batch_size: int, n_models: int,
) -> pd.DataFrame:
    """Score every junction's donor and acceptor with the SpliceAI ensemble.

    SpliceAI predicts donor and acceptor probabilities at the **exonic**
    boundary bases (``intron_start - 1`` and ``intron_end + 1`` on ``+``
    strand; ``intron_end + 1`` and ``intron_start - 1`` on ``-`` strand).
    Unique ``(chrom, strand, site_pos)`` windows are deduplicated before
    inference and consumed ``batch_size`` at a time so memory is bounded
    by one ``batch_size x 10001 x 4`` buffer.
    """
    _warn_spliceai_license()
    models = _import_spliceai_models(n_models)

    jc = catalog.junctions
    n = len(jc)
    chroms = jc["chrom"].astype(str).to_numpy()
    starts = jc["start"].to_numpy(dtype=np.int64, copy=False)
    ends = jc["end"].to_numpy(dtype=np.int64, copy=False)
    strands = jc["strand"].astype(str).to_numpy()

    donor_scores = np.full(n, np.nan, dtype=np.float64)
    acceptor_scores = np.full(n, np.nan, dtype=np.float64)
    n_chrom_missing = n_edge_truncated = n_bad_strand = 0

    # Map unique (chrom, strand, site_pos_1b) -> (donor_row_idxs, acceptor_row_idxs).
    sites_by_chrom: dict[str, dict[tuple[str, int], tuple[list[int], list[int]]]] = defaultdict(dict)
    for i in range(n):
        s = strands[i]
        if s == "+":
            donor_pos_1b, acceptor_pos_1b = int(starts[i]) - 1, int(ends[i]) + 1
        elif s == "-":
            donor_pos_1b, acceptor_pos_1b = int(ends[i]) + 1, int(starts[i]) - 1
        else:
            n_bad_strand += 1
            continue
        chrom_map = sites_by_chrom[chroms[i]]
        d_entry = chrom_map.get((s, donor_pos_1b))
        if d_entry is None:
            d_entry = ([], [])
            chrom_map[(s, donor_pos_1b)] = d_entry
        d_entry[0].append(i)
        a_entry = chrom_map.get((s, acceptor_pos_1b))
        if a_entry is None:
            a_entry = ([], [])
            chrom_map[(s, acceptor_pos_1b)] = a_entry
        a_entry[1].append(i)

    batch_targets: list[tuple[list[int], list[int]]] = []
    batch_tensors: list[np.ndarray] = []

    def flush() -> None:
        if not batch_targets:
            return
        preds = _spliceai_ensemble_mean(models, np.stack(batch_tensors, axis=0))
        for k, (d_rows, a_rows) in enumerate(batch_targets):
            if d_rows:
                donor_scores[d_rows] = preds[k, _SPLICEAI_DONOR_CHANNEL]
            if a_rows:
                acceptor_scores[a_rows] = preds[k, _SPLICEAI_ACCEPTOR_CHANNEL]
        batch_targets.clear()
        batch_tensors.clear()

    with open_fasta(fasta) as fa:
        chrom_set = set(fa.references)
        for chrom, site_map in sites_by_chrom.items():
            if chrom not in chrom_set:
                n_chrom_missing += sum(len(d) + len(a) for d, a in site_map.values())
                continue
            chrom_seq = fa.fetch(chrom)
            for (s, site_pos), (d_rows, a_rows) in site_map.items():
                seq = slice_1b(
                    chrom_seq,
                    site_pos - _SPLICEAI_WINDOW_HALF,
                    site_pos + _SPLICEAI_WINDOW_HALF,
                )
                if seq is None:
                    n_edge_truncated += len(d_rows) + len(a_rows)
                    continue
                x = _one_hot_encode(seq)
                if s == "-":
                    x = x[::-1, ::-1]
                batch_targets.append((d_rows, a_rows))
                batch_tensors.append(x)
                if len(batch_targets) >= batch_size:
                    flush()

    flush()
    _warn_unscored(
        "spliceai", chrom_missing=n_chrom_missing,
        edge_truncated=n_edge_truncated, bad_strand=n_bad_strand,
    )

    out = pd.DataFrame(
        {"spliceai_donor": donor_scores, "spliceai_acceptor": acceptor_scores},
        index=jc.index,
    )
    if write:
        jc["spliceai_donor"] = donor_scores
        jc["spliceai_acceptor"] = acceptor_scores
    return out


def _spliceai_ensemble_mean(models: list, x: np.ndarray) -> np.ndarray:
    """Average center-position probabilities ``(batch, 3)`` over the SpliceAI ensemble.

    ``x`` is ``(batch, 10001, 4)``.
    """
    total = np.zeros((x.shape[0], 3), dtype=np.float64)
    for model in models:
        pred = np.asarray(model.predict_on_batch(x), dtype=np.float64)
        total += pred[:, 0, :]
    return total / len(models)
