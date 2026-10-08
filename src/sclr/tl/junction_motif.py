"""Splice-site motif strength for every junction of a catalog.

``method="maxent"`` scores the 9-nt donor and 23-nt acceptor windows
with MaxEntScan (Yeo & Burge 2004; :mod:`sclr._stats._maxent`).
``method="spliceai"`` runs the SpliceAI ensemble (Jaganathan et al.
2019) on a 10 kb window around each site; it needs the ``[spliceai]``
extra and its model weights are licensed CC BY-NC 4.0.
"""

from __future__ import annotations

import warnings
from functools import cache
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from sclr._fasta import reverse_complement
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
        Windows per Keras ``predict`` call.
    spliceai_n_jobs_models
        How many of the five SpliceAI ensemble members to average (1-5).

    Returns
    -------
    DataFrame indexed like ``catalog.junctions`` with ``maxent_5p`` /
    ``maxent_3p`` (log2 odds) or ``spliceai_donor`` / ``spliceai_acceptor``
    (probabilities). NaN marks sites that could not be scored; one
    ``UserWarning`` summarises the causes (chromosome absent from the
    FASTA, window off the chromosome edge, strand neither ``+`` nor
    ``-``, non-ACGT bases).
    """
    if method == "maxent":
        return _score_maxent(catalog, fasta, write=write)
    if method == "spliceai":
        return _score_spliceai(
            catalog, fasta, write=write,
            batch_size=spliceai_batch_size,
            n_models=spliceai_n_jobs_models,
        )
    msg = f"method={method!r}; expected 'maxent' or 'spliceai'"
    raise ValueError(msg)


# ---------------------------------------------------------------------------
# Sequence extraction
# ---------------------------------------------------------------------------

# Sentinels for a window that could not be retrieved: right length, score NaN.
_NO_SEQ_5P = "N" * 9
_NO_SEQ_3P = "N" * 23


def _open_fasta(fasta: str | Path):
    from sclr.bam import require_pysam

    return require_pysam().FastaFile(str(fasta))


def _fetch_window(
    fa, chrom: str, start_1b: int, end_1b: int, chrom_set: set,
) -> str | None:
    """Fetch the genomic sequence of ``[start_1b, end_1b]`` (1-based inclusive).

    ``None`` when the chromosome is absent or the window leaves the chromosome.
    """
    if chrom not in chrom_set or start_1b < 1:
        return None
    seq = fa.fetch(chrom, start_1b - 1, end_1b)
    if len(seq) != end_1b - start_1b + 1:
        return None
    return seq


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
# MaxEntScan
# ---------------------------------------------------------------------------


def _score_maxent(catalog, fasta, *, write: bool) -> pd.DataFrame:
    jc = catalog.junctions
    chroms = jc["chrom"].astype(str).to_numpy()
    starts = jc["start"].astype(int).to_numpy()
    ends = jc["end"].astype(int).to_numpy()
    strands = jc["strand"].astype(str).to_numpy()

    seqs_5p: list[str] = []
    seqs_3p: list[str] = []
    retrieved_5p: list[bool] = []
    retrieved_3p: list[bool] = []
    n_chrom_missing = n_edge_truncated = n_bad_strand = 0

    with _open_fasta(fasta) as fa:
        chrom_set = set(fa.references)
        for chrom, intron_s, intron_e, s in zip(chroms, starts, ends, strands, strict=False):
            # Donor window: 3 exonic + 6 intronic nt; acceptor: 20 intronic
            # + 3 exonic, both in mRNA orientation.
            if s == "+":
                s5 = _fetch_window(fa, chrom, intron_s - 3, intron_s + 5, chrom_set)
                s3 = _fetch_window(fa, chrom, intron_e - 19, intron_e + 3, chrom_set)
            elif s == "-":
                raw5 = _fetch_window(fa, chrom, intron_e - 5, intron_e + 3, chrom_set)
                raw3 = _fetch_window(fa, chrom, intron_s - 3, intron_s + 19, chrom_set)
                s5 = None if raw5 is None else reverse_complement(raw5)
                s3 = None if raw3 is None else reverse_complement(raw3)
            else:
                n_bad_strand += 1
                s5 = s3 = None

            n_unfetched = (s5 is None) + (s3 is None)
            if n_unfetched and s in ("+", "-"):
                if chrom in chrom_set:
                    n_edge_truncated += n_unfetched
                else:
                    n_chrom_missing += n_unfetched
            seqs_5p.append(_NO_SEQ_5P if s5 is None else s5)
            seqs_3p.append(_NO_SEQ_3P if s3 is None else s3)
            retrieved_5p.append(s5 is not None)
            retrieved_3p.append(s3 is not None)

    scores_5p = score5_batch(seqs_5p)
    scores_3p = score3_batch(seqs_3p)
    n_ambiguous = int(
        (np.isnan(scores_5p) & np.asarray(retrieved_5p, dtype=bool)).sum()
        + (np.isnan(scores_3p) & np.asarray(retrieved_3p, dtype=bool)).sum()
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
# SpliceAI
# ---------------------------------------------------------------------------


@cache
def _warn_spliceai_license() -> None:
    warnings.warn(
        "score_motifs(method='spliceai'): SpliceAI's model weights are "
        "licensed CC BY-NC 4.0 (non-commercial); see "
        "https://github.com/Illumina/SpliceAI.",
        UserWarning,
        stacklevel=4,
    )


def _import_spliceai_models(n_models: int):
    try:
        from importlib.resources import files

        from keras.models import load_model
        model_dir = files("spliceai").joinpath("models")
    except ImportError as exc:
        msg = (
            "score_motifs(method='spliceai') needs the spliceai, keras and "
            "tensorflow packages: pip install sclr[spliceai]"
        )
        raise ImportError(msg) from exc
    return [
        load_model(str(model_dir.joinpath(f"spliceai{i}.h5")))
        for i in range(1, n_models + 1)
    ]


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
_SPLICEAI_DONOR_CHANNEL = 2
_SPLICEAI_ACCEPTOR_CHANNEL = 1


def _score_spliceai(
    catalog, fasta, *, write: bool, batch_size: int, n_models: int,
) -> pd.DataFrame:
    """Score every junction's donor and acceptor with the SpliceAI ensemble.

    One-hot windows are consumed ``batch_size`` at a time, so memory is
    bounded by two ``batch_size x 10001 x 4`` buffers.
    """
    _warn_spliceai_license()
    models = _import_spliceai_models(n_models)

    jc = catalog.junctions
    chroms = jc["chrom"].astype(str).to_numpy()
    starts = jc["start"].astype(int).to_numpy()
    ends = jc["end"].astype(int).to_numpy()
    strands = jc["strand"].astype(str).to_numpy()

    n = len(jc)
    donor_scores = np.full(n, np.nan, dtype=np.float64)
    acceptor_scores = np.full(n, np.nan, dtype=np.float64)
    n_chrom_missing = n_edge_truncated = n_bad_strand = 0

    def flush(rows: list[int], tensors: list[np.ndarray],
              channel: int, out: np.ndarray) -> None:
        if not rows:
            return
        out[rows] = _spliceai_ensemble_mean(
            models, np.stack(tensors, axis=0), channel=channel,
        )
        rows.clear()
        tensors.clear()

    donor_rows: list[int] = []
    donor_x: list[np.ndarray] = []
    acceptor_rows: list[int] = []
    acceptor_x: list[np.ndarray] = []

    with _open_fasta(fasta) as fa:
        chrom_set = set(fa.references)
        for i in range(n):
            chrom = chroms[i]
            s = strands[i]
            if s == "+":
                donor_pos_1b, acceptor_pos_1b = starts[i], ends[i]
            elif s == "-":
                donor_pos_1b, acceptor_pos_1b = ends[i], starts[i]
            else:
                n_bad_strand += 1
                continue

            for site_pos, rows, tensors in (
                (donor_pos_1b, donor_rows, donor_x),
                (acceptor_pos_1b, acceptor_rows, acceptor_x),
            ):
                seq = _fetch_window(
                    fa, chrom,
                    site_pos - _SPLICEAI_WINDOW_HALF,
                    site_pos + _SPLICEAI_WINDOW_HALF,
                    chrom_set,
                )
                if seq is None:
                    if chrom in chrom_set:
                        n_edge_truncated += 1
                    else:
                        n_chrom_missing += 1
                    continue
                x = _one_hot_encode(seq)
                if s == "-":
                    x = x[::-1, ::-1]
                rows.append(i)
                tensors.append(x)

            if len(donor_rows) >= batch_size:
                flush(donor_rows, donor_x, _SPLICEAI_DONOR_CHANNEL, donor_scores)
            if len(acceptor_rows) >= batch_size:
                flush(acceptor_rows, acceptor_x,
                      _SPLICEAI_ACCEPTOR_CHANNEL, acceptor_scores)

    flush(donor_rows, donor_x, _SPLICEAI_DONOR_CHANNEL, donor_scores)
    flush(acceptor_rows, acceptor_x, _SPLICEAI_ACCEPTOR_CHANNEL, acceptor_scores)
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


def _spliceai_ensemble_mean(
    models: list, x: np.ndarray, *, channel: int,
) -> np.ndarray:
    """Average the ``channel`` probability at the centre position over the ensemble.

    ``x`` is ``(batch, 10001, 4)``.
    """
    total = np.zeros(x.shape[0], dtype=np.float64)
    for model in models:
        total += model.predict(x, verbose=0)[:, 0, channel]
    return total / len(models)
