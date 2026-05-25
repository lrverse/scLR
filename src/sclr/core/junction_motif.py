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

from sclr._exceptions import CatalogError, ValidationError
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
        :class:`~sclr.core.catalog.TranscriptCatalog` with a populated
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
        Indexed by ``catalog.junctions.index`` (junction_id), with the
        score columns appropriate to the chosen method.

    Raises
    ------
    CatalogError
        ``catalog.junctions`` is empty or missing required columns
        (``chrom``, ``start``, ``end``, ``strand``).
    ImportError
        ``method="spliceai"`` requested but ``spliceai`` not installed.
    FileNotFoundError
        FASTA path doesn't exist.
    ValidationError
        ``method`` is neither ``"maxent"`` nor ``"spliceai"``;
        ``spliceai_n_jobs_models`` not in ``1..5`` or
        ``spliceai_batch_size < 1`` (SpliceAI branch only).

    Warns
    -----
    UserWarning
        - One or more junctions have a chromosome not present in the
          FASTA (chrom-naming mismatch) — affected scores are NaN.
        - One or more junction windows fell off the chromosome edge —
          affected scores are NaN.
        - On the first call with ``method="spliceai"`` per process,
          a notice about SpliceAI's CC BY-NC 4.0 (non-commercial)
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
    raise ValidationError(
        f"score_motifs: method={method!r}; expected 'maxent' or 'spliceai'."
    )


# ---------------------------------------------------------------------------
# Catalog validation + sequence extraction
# ---------------------------------------------------------------------------


def _validate_catalog(catalog) -> None:
    """Raise :class:`CatalogError` if ``catalog.junctions`` is unusable.

    The junctions table must be non-empty and carry the four columns
    needed for sequence extraction: ``chrom``, ``start``, ``end``,
    ``strand``.
    """
    jc = catalog.junctions
    if jc is None or jc.empty:
        raise CatalogError(
            "score_motifs: catalog.junctions is empty — nothing to score."
        )
    required = ("chrom", "start", "end", "strand")
    missing = [c for c in required if c not in jc.columns]
    if missing:
        raise CatalogError(
            f"score_motifs: catalog.junctions missing columns {missing!r}."
        )


_COMPLEMENT_TABLE = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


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
    ``catalog.junctions`` when ``write=True``. Per-junction NaN where
    the chrom is missing, the chromosome edge truncates the window,
    or the strand is neither ``'+'`` nor ``'-'``; each surfaces its
    own :class:`UserWarning`.
    """
    jc = catalog.junctions
    fa = _open_fasta(fasta)
    chrom_set = set(fa.references)

    chroms = jc["chrom"].astype(str).to_numpy()
    starts = jc["start"].astype(int).to_numpy()
    ends = jc["end"].astype(int).to_numpy()
    strands = jc["strand"].astype(str).to_numpy()

    n = len(jc)
    seqs_5p: list[str] = []
    seqs_3p: list[str] = []
    valid_5p = np.zeros(n, dtype=bool)
    valid_3p = np.zeros(n, dtype=bool)
    n_chrom_missing = 0
    n_edge_truncated = 0
    n_bad_strand = 0

    for i in range(n):
        chrom = chroms[i]
        s = strands[i]
        intron_s = starts[i]
        intron_e = ends[i]
        bad_strand = False

        if s == "+":
            s5 = _fetch_window(fa, chrom, intron_s - 3, intron_s + 5, chrom_set)
            s3 = _fetch_window(fa, chrom, intron_e - 19, intron_e + 3, chrom_set)
        elif s == "-":
            raw5 = _fetch_window(fa, chrom, intron_e - 5, intron_e + 3, chrom_set)
            raw3 = _fetch_window(fa, chrom, intron_s - 3, intron_s + 19, chrom_set)
            s5 = _revcomp(raw5) if raw5 is not None else None
            s3 = _revcomp(raw3) if raw3 is not None else None
        else:
            # Strand neither '+' nor '-' (commonly '.' from GTFs with
            # unresolved strand). MaxEntScan is strand-specific, so
            # the score is genuinely undefined here — emit NaN and
            # report the count via the bad-strand warning below.
            s5 = None
            s3 = None
            bad_strand = True
            n_bad_strand += 1

        if s5 is None:
            seqs_5p.append("N" * 9)
            if not bad_strand:
                if chrom not in chrom_set:
                    n_chrom_missing += 1
                else:
                    n_edge_truncated += 1
        else:
            seqs_5p.append(s5)
            valid_5p[i] = True
        if s3 is None:
            seqs_3p.append("N" * 23)
        else:
            seqs_3p.append(s3)
            valid_3p[i] = True

    scores_5p = score5_batch(seqs_5p)
    scores_3p = score3_batch(seqs_3p)
    # Sequences we sentinel-filled with N already produce NaN via the
    # batch's invalid-base path; valid_* tracking is for diagnostics
    # only, not for masking.

    out = pd.DataFrame(
        {"maxent_5p": scores_5p, "maxent_3p": scores_3p},
        index=jc.index,
    )

    if n_chrom_missing > 0:
        warnings.warn(
            f"score_motifs(method='maxent'): {n_chrom_missing} junction(s) "
            "had a chrom not present in the FASTA — likely a chrom-naming "
            f"mismatch (e.g. 'chr1' vs '1'). FASTA chroms (first 5): "
            f"{sorted(chrom_set)[:5]!r}. Affected scores are NaN.",
            UserWarning,
            stacklevel=2,
        )
    if n_edge_truncated > 0:
        warnings.warn(
            f"score_motifs(method='maxent'): {n_edge_truncated} junction(s) "
            "had their flanking window truncated by the chromosome edge; "
            "those scores are NaN.",
            UserWarning,
            stacklevel=2,
        )
    if n_bad_strand > 0:
        warnings.warn(
            f"score_motifs(method='maxent'): {n_bad_strand} junction(s) "
            "had a strand that is neither '+' nor '-' (commonly '.' from "
            "GTFs with unresolved strand). MaxEntScan is strand-specific; "
            "those scores are NaN.",
            UserWarning,
            stacklevel=2,
        )

    if write:
        jc["maxent_5p"] = out["maxent_5p"].to_numpy()
        jc["maxent_3p"] = out["maxent_3p"].to_numpy()
    fa.close()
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
        stacklevel=3,
    )


def _import_spliceai_models():
    """Import keras + load SpliceAI's 5 ensemble model files."""
    try:
        from pkg_resources import resource_filename
        from keras.models import load_model
    except ImportError as exc:
        raise ImportError(
            "score_motifs(method='spliceai') requires the optional "
            "spliceai stack. Install via `pip install sclr[spliceai]` "
            "(pulls spliceai, keras, tensorflow)."
        ) from exc
    paths = [
        resource_filename("spliceai", f"models/spliceai{i}.h5")
        for i in range(1, 6)
    ]
    models = [load_model(p) for p in paths]
    return models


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


def _one_hot_encode(seq: str) -> np.ndarray:
    """A/C/G/T → (len(seq), 4) float32 one-hot. N (and any other byte) → zero row.

    Matches SpliceAI's mapping exactly (utils.py:67-78 in the source).
    """
    s = seq.upper()
    # Convert to int8 codes 0..4 using the same trick as SpliceAI's source.
    arr = (
        s.replace("A", "\x01").replace("C", "\x02")
         .replace("G", "\x03").replace("T", "\x04")
         .encode("latin-1")
    )
    codes = np.frombuffer(arr, dtype=np.int8) % 5
    return _ONE_HOT_TABLE[codes]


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
    """
    if not (1 <= n_models <= 5):
        raise ValidationError(
            f"score_motifs: spliceai_n_jobs_models={n_models} must be 1-5."
        )
    if batch_size < 1:
        raise ValidationError(
            f"score_motifs: spliceai_batch_size={batch_size} must be ≥ 1."
        )
    _warn_spliceai_license()
    models = _import_spliceai_models()[:n_models]
    fa = _open_fasta(fasta)
    chrom_set = set(fa.references)

    jc = catalog.junctions
    chroms = jc["chrom"].astype(str).to_numpy()
    starts = jc["start"].astype(int).to_numpy()
    ends = jc["end"].astype(int).to_numpy()
    strands = jc["strand"].astype(str).to_numpy()

    n = len(jc)
    # SpliceAI's window: 10001 nt centred on the position. The model
    # output for that input length is (1, 3) — one position, three
    # channels (neither / acceptor / donor).
    window_half = 5000

    # Build per-junction input tensors for donor + acceptor sites.
    donor_inputs: list[np.ndarray] = []
    acceptor_inputs: list[np.ndarray] = []
    donor_valid = np.zeros(n, dtype=bool)
    acceptor_valid = np.zeros(n, dtype=bool)
    n_chrom_missing = 0
    n_edge_truncated = 0
    n_bad_strand = 0

    for i in range(n):
        chrom = chroms[i]
        s = strands[i]
        # In mRNA orientation:
        #   + strand: donor pos = intron_start; acceptor pos = intron_end
        #   - strand: donor pos = intron_end;   acceptor pos = intron_start
        if s == "+":
            donor_pos_1b = starts[i]
            acceptor_pos_1b = ends[i]
        elif s == "-":
            donor_pos_1b = ends[i]
            acceptor_pos_1b = starts[i]
        else:
            # Strand neither '+' nor '-' — SpliceAI is strand-specific;
            # emit zero tensors that will be masked to NaN below, and
            # report the count via the bad-strand warning.
            donor_inputs.append(np.zeros((10001, 4), dtype=np.float32))
            acceptor_inputs.append(np.zeros((10001, 4), dtype=np.float32))
            n_bad_strand += 1
            continue

        # Build the 10001-nt window for each site.
        for site_pos, store, valid_arr in (
            (donor_pos_1b, donor_inputs, donor_valid),
            (acceptor_pos_1b, acceptor_inputs, acceptor_valid),
        ):
            seq = _fetch_window(
                fa, chrom,
                site_pos - window_half, site_pos + window_half,
                chrom_set,
            )
            if seq is None:
                store.append(np.zeros((10001, 4), dtype=np.float32))
                if chrom not in chrom_set:
                    n_chrom_missing += 1
                else:
                    n_edge_truncated += 1
                continue
            x = _one_hot_encode(seq)
            if s == "-":
                # Reverse-complement via the SpliceAI convention:
                # flip position axis AND channel axis simultaneously.
                # ACGT → TGCA = channel order [3, 2, 1, 0].
                x = x[::-1, ::-1]
            store.append(x.astype(np.float32, copy=False))
            valid_arr[i] = True

    donor_arr = np.stack(donor_inputs, axis=0) if donor_inputs else (
        np.zeros((0, 10001, 4), dtype=np.float32)
    )
    acceptor_arr = np.stack(acceptor_inputs, axis=0)

    donor_scores = _spliceai_batched_inference(
        models, donor_arr, channel=2, batch_size=batch_size,
    )
    acceptor_scores = _spliceai_batched_inference(
        models, acceptor_arr, channel=1, batch_size=batch_size,
    )
    donor_scores[~donor_valid] = np.nan
    acceptor_scores[~acceptor_valid] = np.nan

    out = pd.DataFrame(
        {
            "spliceai_donor": donor_scores,
            "spliceai_acceptor": acceptor_scores,
        },
        index=jc.index,
    )

    if n_chrom_missing > 0:
        warnings.warn(
            f"score_motifs(method='spliceai'): {n_chrom_missing} "
            "junction-site(s) had a chrom not present in the FASTA — "
            "likely a chrom-naming mismatch. Affected scores are NaN.",
            UserWarning,
            stacklevel=2,
        )
    if n_edge_truncated > 0:
        warnings.warn(
            f"score_motifs(method='spliceai'): {n_edge_truncated} "
            "junction-site(s) hit the chromosome edge (10 kb window "
            "truncated); those scores are NaN.",
            UserWarning,
            stacklevel=2,
        )
    if n_bad_strand > 0:
        warnings.warn(
            f"score_motifs(method='spliceai'): {n_bad_strand} junction(s) "
            "had a strand that is neither '+' nor '-' (commonly '.' from "
            "GTFs with unresolved strand). SpliceAI is strand-specific; "
            "those scores are NaN.",
            UserWarning,
            stacklevel=2,
        )

    if write:
        jc["spliceai_donor"] = out["spliceai_donor"].to_numpy()
        jc["spliceai_acceptor"] = out["spliceai_acceptor"].to_numpy()
    fa.close()
    return out


def _spliceai_batched_inference(
    models: list, x_all: np.ndarray, *, channel: int, batch_size: int,
) -> np.ndarray:
    """Run x_all (n × 10001 × 4) through the ensemble; return per-row score.

    Averages model outputs across the ensemble (per SpliceAI's standard
    inference protocol). ``channel`` selects which probability column
    to read (1 = acceptor, 2 = donor).
    """
    n = x_all.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    summed = np.zeros(n, dtype=np.float64)
    for model in models:
        # Batch over the n axis to keep memory bounded.
        per_model = np.empty(n, dtype=np.float64)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            y = model.predict(x_all[start:end], verbose=0)
            # y shape: (batch, 1, 3) for input length 10001.
            per_model[start:end] = y[:, 0, channel]
        summed += per_model
    return summed / len(models)
