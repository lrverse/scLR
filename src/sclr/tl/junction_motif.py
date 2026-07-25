"""Per-junction splice-site motif scoring.

Annotates ``catalog.junctions`` with motif-strength scores for the
donor (5' splice site) and acceptor (3' splice site) of each
junction. Two scoring back-ends, selected via ``method=``:

- ``"maxent"`` (default, **always available**) — MaxEntScan
  (Yeo & Burge 2004), reimplemented inline in
  :mod:`sclr._stats._maxent`. Fast (microseconds per junction),
  zero ML dependencies, MIT-license compatible.

- ``"spliceai"`` (optional, ``pip install sclr[spliceai]``) —
  SpliceAI (Jaganathan *Cell* 2019, Illumina). State-of-the-art
  CNN with 10 kb of sequence context. Substantially more accurate
  for non-canonical / cryptic sites, but heavier (Keras +
  TensorFlow + ~350 MB model weights) and **subject to a non-
  commercial model license** — see the warning emitted on first
  use.

Output columns
--------------
Writes to ``catalog.junctions`` (in place when ``write=True``):

- ``maxent_5p`` / ``maxent_3p`` — log2 scores, typical canonical
  range 8-12, weak / cryptic 0-5, artefacts < 0. NaN where the
  flanking sequence falls off the chromosome or contains
  non-ACGT bases.
- ``spliceai_donor`` / ``spliceai_acceptor`` — per-position
  probabilities in [0, 1]. Strong sites score near 1.0. NaN where
  the 10 kb window can't be assembled (chromosome edge).

Every NaN is attributable: each cause (chrom-naming mismatch,
chromosome edge, unresolved strand, ambiguous ``N``/IUPAC bases in an
otherwise-retrievable window) is counted per splice site and reported
in its own :class:`UserWarning`, so "not computed" is never confusable
with "computed and weak".

The two methods can coexist on the same ``catalog.junctions``
(scLR writes only the columns the requested ``method`` controls)
— users can compare scores from both for novel-junction triage.

Sequence extraction
-------------------
For an annotated intron at genomic coords ``[intron_start,
intron_end]`` (1-based inclusive) on strand ``s``:

- **5' splice site (donor)** window for MaxEntScan is 9 nt
  (3 exon + 6 intron *in mRNA orientation*).
  + strand: genomic ``[intron_start − 3, intron_start + 5]``.
  − strand: reverse-complement of genomic
  ``[intron_end − 5, intron_end + 3]``.

- **3' splice site (acceptor)** window is 23 nt
  (20 intron + 3 exon, mRNA orientation).
  + strand: genomic ``[intron_end − 19, intron_end + 3]``.
  − strand: reverse-complement of genomic
  ``[intron_start − 3, intron_start + 19]``.

SpliceAI uses a 10 001-nt window centred on the donor / acceptor
position with the same strand-aware reverse-complement convention.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd

from sclr._stats._maxent import score3_batch, score5_batch


__all__ = ["score_motifs"]


MotifMethod = Literal["maxent", "spliceai"]


# ---------------------------------------------------------------------------
# Public dispatcher
# ---------------------------------------------------------------------------


def score_motifs(
    catalog,
    fasta: "str | Path",
    *,
    method: MotifMethod = "maxent",
    write: bool = True,
    spliceai_batch_size: int = 16,
    spliceai_n_jobs_models: int = 5,
) -> pd.DataFrame:
    """Score donor + acceptor motif strength for every junction in the catalog.

    Parameters
    ----------
    catalog
        :class:`~lrdata.TranscriptCatalog` with a populated
        ``junctions`` table (each row is an annotated intron with
        columns ``chrom``, ``start``, ``end``, ``strand``).
    fasta
        Path to a reference FASTA. Indexed automatically by
        :class:`pysam.FastaFile` (or a sibling ``.fai`` if present).
        **Chromosome names must match** ``catalog.junctions['chrom']``
        — for hg38 / mm10 etc. the convention is typically ``chr1`` /
        ``chr2`` / …; chrom-mismatch surfaces as NaN scores and a
        warning.
    method
        ``"maxent"`` (default) or ``"spliceai"``. See module
        docstring for trade-offs. Selecting ``"spliceai"`` emits a
        ``UserWarning`` about its non-commercial model license on
        first call.
    write
        When True (default), the new score columns are written to
        ``catalog.junctions`` in place. The returned DataFrame is the
        per-junction score table either way.
    spliceai_batch_size
        Number of (junction × position) inputs per Keras predict call.
        Default 16 fits comfortably in 16 GB GPU VRAM; raise to 64-128
        on a larger card. Ignored when ``method="maxent"``.
    spliceai_n_jobs_models
        Number of the 5 ensemble models to run per batch (1-5).
        Default 5 = full ensemble (most accurate). Set to 1 for a
        ~5x speedup at a small accuracy cost. Ignored when
        ``method="maxent"``.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``catalog.junctions.index`` (junction_id). Columns
        are ``maxent_5p`` / ``maxent_3p`` for ``method="maxent"`` and
        ``spliceai_donor`` / ``spliceai_acceptor`` for
        ``method="spliceai"`` — the same columns written onto
        ``catalog.junctions`` when ``write=True``.

    Raises
    ------
    ValueError
        ``catalog.junctions`` is empty or missing required columns
        (``chrom``, ``start``, ``end``, ``strand``); ``method`` is
        neither ``"maxent"`` nor ``"spliceai"``;
        ``spliceai_n_jobs_models`` not in ``1..5`` or
        ``spliceai_batch_size < 1`` (SpliceAI branch only).
    FileNotFoundError
        FASTA path doesn't exist.
    ImportError
        ``method="spliceai"`` requested but the ``[spliceai]`` extra is
        not installed. Never silently falls back to MaxEntScan.

    Warns
    -----
    UserWarning
        One warning per NaN cause, each carrying the number of affected
        **splice sites** (two per junction):

        - chromosome not present in the FASTA (chrom-naming mismatch);
        - flanking window truncated by the chromosome edge;
        - strand neither ``'+'`` nor ``'-'`` (counted per junction —
          both of its sites are NaN);
        - window retrieved but containing non-ACGT bases.

        Plus, on the first ``method="spliceai"`` call per process, a
        notice about SpliceAI's CC BY-NC 4.0 (non-commercial)
        model-weight license.
    """
    _validate_catalog(catalog)
    if method == "maxent":
        return _score_maxent(catalog, fasta, write=write)
    if method == "spliceai":
        return _score_spliceai(
            catalog, fasta, write=write,
            batch_size=spliceai_batch_size,
            n_models=spliceai_n_jobs_models,
        )
    raise ValueError(
        f"score_motifs: method={method!r}; expected 'maxent' or 'spliceai'."
    )


# ---------------------------------------------------------------------------
# Catalog validation + sequence extraction
# ---------------------------------------------------------------------------


def _validate_catalog(catalog) -> None:
    """Raise :class:`ValueError` if ``catalog.junctions`` is unusable.

    The junctions table must be non-empty and carry the four columns
    needed for sequence extraction: ``chrom``, ``start``, ``end``,
    ``strand``.
    """
    jc = catalog.junctions
    if jc is None or jc.empty:
        raise ValueError(
            "score_motifs: catalog.junctions is empty — nothing to score."
        )
    required = ("chrom", "start", "end", "strand")
    missing = [c for c in required if c not in jc.columns]
    if missing:
        raise ValueError(
            f"score_motifs: catalog.junctions missing columns {missing!r}."
        )


_COMPLEMENT_TABLE = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")

# Sentinels handed to score5_batch / score3_batch for a window we could
# not retrieve. They carry the right length (so the batch scorers'
# length check still guards genuine programmer errors) and score NaN.
_NO_SEQ_5P = "N" * 9
_NO_SEQ_3P = "N" * 23


def _revcomp(seq: str) -> str:
    """Reverse-complement an ACGTN string (preserves case for N/n)."""
    return seq.translate(_COMPLEMENT_TABLE)[::-1]


def _open_fasta(fasta: "str | Path"):
    """Open the FASTA file with pysam, surfacing a clear error if missing."""
    import pysam
    p = Path(fasta)
    if not p.exists():
        raise FileNotFoundError(
            f"score_motifs: fasta path not found: {p}"
        )
    return pysam.FastaFile(str(p))


def _fetch_window(
    fa, chrom: str, start_1b: int, end_1b: int,
    chrom_set: set,
) -> Optional[str]:
    """Fetch genomic ``[start_1b, end_1b]`` inclusive; None on chrom-miss or edge.

    Returns ``None`` (caller must NaN-out the score) when the chrom
    isn't in the FASTA OR the window falls off the chromosome.
    """
    if chrom not in chrom_set:
        return None
    expected_len = end_1b - start_1b + 1
    # pysam.fetch: (chrom, start_0b, end_0b_exclusive); negative start
    # → silently truncated to 0, so length-check is the failsafe.
    start_0b = start_1b - 1
    if start_0b < 0:
        return None
    seq = fa.fetch(chrom, start_0b, end_1b)
    if len(seq) != expected_len:
        return None
    return seq


# ---------------------------------------------------------------------------
# MaxEntScan branch
# ---------------------------------------------------------------------------


def _score_maxent(catalog, fasta, *, write: bool) -> pd.DataFrame:
    """MaxEntScan branch of :func:`score_motifs`.

    Extracts the 9-nt donor + 23-nt acceptor flanking windows for
    every junction, calls :func:`score5_batch` / :func:`score3_batch`,
    and writes the ``maxent_5p`` / ``maxent_3p`` columns onto
    ``catalog.junctions`` when ``write=True``.

    Both windows of a junction are accounted for independently: the
    diagnostics below count **splice sites**, so an acceptor that fell
    off the chromosome edge is reported even when its donor scored
    fine.
    """
    jc = catalog.junctions
    chroms = jc["chrom"].astype(str).to_numpy()
    starts = jc["start"].astype(int).to_numpy()
    ends = jc["end"].astype(int).to_numpy()
    strands = jc["strand"].astype(str).to_numpy()

    seqs_5p: list[str] = []
    seqs_3p: list[str] = []
    retrieved_5p: list[bool] = []
    retrieved_3p: list[bool] = []
    n_chrom_missing = 0
    n_edge_truncated = 0
    n_bad_strand = 0

    with _open_fasta(fasta) as fa:
        chrom_set = set(fa.references)
        for chrom, intron_s, intron_e, s in zip(chroms, starts, ends, strands):
            if s == "+":
                s5 = _fetch_window(fa, chrom, intron_s - 3, intron_s + 5, chrom_set)
                s3 = _fetch_window(fa, chrom, intron_e - 19, intron_e + 3, chrom_set)
            elif s == "-":
                raw5 = _fetch_window(fa, chrom, intron_e - 5, intron_e + 3, chrom_set)
                raw3 = _fetch_window(fa, chrom, intron_s - 3, intron_s + 19, chrom_set)
                s5 = None if raw5 is None else _revcomp(raw5)
                s3 = None if raw3 is None else _revcomp(raw3)
            else:
                # MaxEntScan is strand-specific, so both scores are
                # genuinely undefined for '.' / unresolved strand.
                n_bad_strand += 1
                seqs_5p.append(_NO_SEQ_5P)
                seqs_3p.append(_NO_SEQ_3P)
                retrieved_5p.append(False)
                retrieved_3p.append(False)
                continue

            n_unfetched = (s5 is None) + (s3 is None)
            if n_unfetched:
                if chrom in chrom_set:
                    n_edge_truncated += n_unfetched
                else:
                    n_chrom_missing += n_unfetched
            seqs_5p.append(_NO_SEQ_5P if s5 is None else s5)
            seqs_3p.append(_NO_SEQ_3P if s3 is None else s3)
            retrieved_5p.append(s5 is not None)
            retrieved_3p.append(s3 is not None)

    # Unfetchable windows were sentinel-filled with N, which the batch
    # scorers already turn into NaN.
    scores_5p = score5_batch(seqs_5p)
    scores_3p = score3_batch(seqs_3p)

    n_ambiguous = int(
        (np.isnan(scores_5p) & np.asarray(retrieved_5p)).sum()
        + (np.isnan(scores_3p) & np.asarray(retrieved_3p)).sum()
    )

    if n_chrom_missing > 0:
        warnings.warn(
            f"score_motifs(method='maxent'): {n_chrom_missing} splice site(s) "
            "are on a chrom not present in the FASTA — likely a chrom-naming "
            f"mismatch (e.g. 'chr1' vs '1'). FASTA chroms (first 5): "
            f"{sorted(chrom_set)[:5]!r}. Affected scores are NaN.",
            UserWarning,
            stacklevel=3,
        )
    if n_edge_truncated > 0:
        warnings.warn(
            f"score_motifs(method='maxent'): {n_edge_truncated} splice site(s) "
            "had their flanking window truncated by the chromosome edge; "
            "those scores are NaN.",
            UserWarning,
            stacklevel=3,
        )
    if n_bad_strand > 0:
        warnings.warn(
            f"score_motifs(method='maxent'): {n_bad_strand} junction(s) "
            "had a strand that is neither '+' nor '-' (commonly '.' from "
            "GTFs with unresolved strand). MaxEntScan is strand-specific; "
            "both of their scores are NaN.",
            UserWarning,
            stacklevel=3,
        )
    if n_ambiguous > 0:
        warnings.warn(
            f"score_motifs(method='maxent'): {n_ambiguous} splice site(s) had "
            "a retrievable window containing non-ACGT bases (N / IUPAC "
            "ambiguity codes in the reference); MaxEntScan is undefined "
            "there, so those scores are NaN — they are not weak sites.",
            UserWarning,
            stacklevel=3,
        )

    out = pd.DataFrame(
        {"maxent_5p": scores_5p, "maxent_3p": scores_3p},
        index=jc.index,
    )
    if write:
        jc["maxent_5p"] = scores_5p
        jc["maxent_3p"] = scores_3p
    return out


# ---------------------------------------------------------------------------
# SpliceAI branch
# ---------------------------------------------------------------------------


_SPLICEAI_LICENSE_WARNED = False


def _warn_spliceai_license() -> None:
    """Emit the SpliceAI CC BY-NC 4.0 license notice once per process."""
    global _SPLICEAI_LICENSE_WARNED
    if _SPLICEAI_LICENSE_WARNED:
        return
    _SPLICEAI_LICENSE_WARNED = True
    warnings.warn(
        "score_motifs(method='spliceai'): SpliceAI's pretrained model "
        "weights are licensed under CC BY-NC 4.0 (NON-COMMERCIAL). The "
        "SpliceAI source code is also under PolyForm Strict 1.0.0. By "
        "running this scoring pass you are bound by those terms — see "
        "https://github.com/Illumina/SpliceAI for details. scLR ships no "
        "SpliceAI assets; it merely dispatches to the user-installed "
        "package.",
        UserWarning,
        stacklevel=4,
    )


def _import_spliceai_models(n_models: int):
    """Load the first ``n_models`` of SpliceAI's 5 ensemble weight files.

    Only the requested members are read off disk — each is ~70 MB, so
    ``spliceai_n_jobs_models=1`` should not pay for five.
    """
    try:
        from importlib.resources import files
        from keras.models import load_model
        model_dir = files("spliceai").joinpath("models")
    except ImportError as exc:
        raise ImportError(
            "score_motifs(method='spliceai') requires the optional "
            "spliceai stack. Install via `pip install sclr[spliceai]` "
            "(pulls spliceai, keras, tensorflow)."
        ) from exc
    return [
        load_model(str(model_dir.joinpath(f"spliceai{i}.h5")))
        for i in range(1, n_models + 1)
    ]


_ONE_HOT_TABLE = np.asarray(
    [
        [0, 0, 0, 0],   # N (and any non-ACGT)
        [1, 0, 0, 0],   # A
        [0, 1, 0, 0],   # C
        [0, 0, 1, 0],   # G
        [0, 0, 0, 1],   # T
    ],
    dtype=np.float32,
)

_BYTE_TO_CODE = np.zeros(256, dtype=np.uint8)
_BYTE_TO_CODE[np.frombuffer(b"ACGTacgt", dtype=np.uint8)] = [1, 2, 3, 4, 1, 2, 3, 4]


def _one_hot_encode(seq: str) -> np.ndarray:
    """A/C/G/T → (len(seq), 4) float32 one-hot; every other byte → zero row.

    Case-insensitive (soft-masked reference sequence is accepted), and
    ``N`` / IUPAC ambiguity codes map to the all-zero row exactly as
    SpliceAI's own encoder does.
    """
    codes = _BYTE_TO_CODE[np.frombuffer(seq.encode("latin-1"), dtype=np.uint8)]
    return _ONE_HOT_TABLE[codes]


_SPLICEAI_WINDOW_HALF = 5000
_SPLICEAI_DONOR_CHANNEL = 2
_SPLICEAI_ACCEPTOR_CHANNEL = 1


def _score_spliceai(
    catalog, fasta, *, write: bool, batch_size: int, n_models: int,
) -> pd.DataFrame:
    """SpliceAI branch of :func:`score_motifs`.

    Builds the 10001-nt window around each donor + acceptor site,
    runs the ``n_models`` SpliceAI ensemble members, averages their
    per-position probabilities, and writes ``spliceai_donor`` /
    ``spliceai_acceptor`` onto ``catalog.junctions`` when
    ``write=True``. Emits NaN with the same diagnostic warnings as
    the MaxEntScan branch.

    One-hot windows are buffered and consumed ``batch_size`` at a time,
    so peak memory is bounded by the two ``batch_size × 10001 × 4``
    float32 buffers (donor + acceptor) instead of the whole catalog —
    at 160 kB per site a genome-wide junction table would otherwise need
    tens of GB before the first ``predict`` call. Sites with no
    retrievable window are never submitted to the network at all; they
    are simply left NaN.
    """
    if not (1 <= n_models <= 5):
        raise ValueError(
            f"score_motifs: spliceai_n_jobs_models={n_models} must be 1-5."
        )
    if batch_size < 1:
        raise ValueError(
            f"score_motifs: spliceai_batch_size={batch_size} must be ≥ 1."
        )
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
    n_chrom_missing = 0
    n_edge_truncated = 0
    n_bad_strand = 0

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
            # In mRNA orientation:
            #   + strand: donor pos = intron_start; acceptor pos = intron_end
            #   - strand: donor pos = intron_end;   acceptor pos = intron_start
            if s == "+":
                donor_pos_1b, acceptor_pos_1b = starts[i], ends[i]
            elif s == "-":
                donor_pos_1b, acceptor_pos_1b = ends[i], starts[i]
            else:
                # SpliceAI is strand-specific — both scores stay NaN.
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
                    # SpliceAI's reverse-complement convention: flip the
                    # position axis and the ACGT channel axis together.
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

    if n_chrom_missing > 0:
        warnings.warn(
            f"score_motifs(method='spliceai'): {n_chrom_missing} splice "
            "site(s) are on a chrom not present in the FASTA — likely a "
            "chrom-naming mismatch. Affected scores are NaN.",
            UserWarning,
            stacklevel=3,
        )
    if n_edge_truncated > 0:
        warnings.warn(
            f"score_motifs(method='spliceai'): {n_edge_truncated} splice "
            "site(s) hit the chromosome edge (10 kb window truncated); "
            "those scores are NaN.",
            UserWarning,
            stacklevel=3,
        )
    if n_bad_strand > 0:
        warnings.warn(
            f"score_motifs(method='spliceai'): {n_bad_strand} junction(s) "
            "had a strand that is neither '+' nor '-' (commonly '.' from "
            "GTFs with unresolved strand). SpliceAI is strand-specific; "
            "both of their scores are NaN.",
            UserWarning,
            stacklevel=3,
        )

    out = pd.DataFrame(
        {
            "spliceai_donor": donor_scores,
            "spliceai_acceptor": acceptor_scores,
        },
        index=jc.index,
    )
    if write:
        jc["spliceai_donor"] = donor_scores
        jc["spliceai_acceptor"] = acceptor_scores
    return out


def _spliceai_ensemble_mean(
    models: list, x: np.ndarray, *, channel: int,
) -> np.ndarray:
    """Mean per-site probability over the ensemble for one batch.

    ``x`` is ``(batch, 10001, 4)``; each model returns ``(batch, 1, 3)``
    — one position, three channels (neither / acceptor / donor).
    ``channel`` selects which probability to read.
    """
    total = np.zeros(x.shape[0], dtype=np.float64)
    for model in models:
        total += model.predict(x, verbose=0)[:, 0, channel]
    return total / len(models)
