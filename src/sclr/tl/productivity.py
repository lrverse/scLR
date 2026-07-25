"""FLAIR-style productivity classification.

Faithful Python port of FLAIR's ``checkPTC`` algorithm
(``github.com/BrooksLabUCSC/flair`` ``src/flair/predictProductivity.py``).
Per-transcript labels:

  PRO  — productive: stop codon is in the last exon, OR in the
         second-to-last exon with the stop ≤ ``ptc_window_nt`` nt
         upstream of the next junction.
  PTC  — premature termination codon (NMD-targeted): stop codon is
         in the second-to-last exon and > ``ptc_window_nt`` nt
         upstream of the next junction, OR the stop is in any
         earlier exon (third-to-last or further upstream).
  NST  — no start codon: emitted only when ``fasta=`` is supplied
         AND the transcript's spliced sequence at the annotated
         CDS start position does not begin with ATG.
  NGO  — no go: no CDS rows for this transcript in the catalog
         (e.g. lincRNA / pseudogene).

The exon-walk rule above matches FLAIR's `checkPTC` exactly,
including the "always-PTC for 3rd-to-last-or-earlier" cutoff that
falls out of the loop's ``num < len(exonSizes) - 2`` short-circuit.

Stop-codon offset
-----------------
GTF CDS records by convention end at the LAST CODING BASE — they
do not include the 3 nt of the stop codon. FLAIR's `orfEndPos`,
in contrast, is the mRNA position immediately AFTER the stop. To
reproduce FLAIR's semantics from GTF-derived CDS records, we
locate the last coding base in mRNA coordinates then add +4
(+1 past the last base, +3 for the stop codon).

Modes
-----

1. **catalog-only** (no FASTA) — uses GTF CDS records. Emits
   ``{PRO, PTC, NGO}`` (never ``NST``).
2. **fasta-augmented** — ``fasta=<path>`` upgrades to ATG-checked
   classification: emits ``NST`` when the annotated CDS start is
   not an ATG on the spliced mRNA sequence.

NMD-exception lists and fusion-aware overrides (FLAIR's
``nmdexcep`` and the ``allExons[-2][3] != allExons[-1][3]`` branch)
are deliberately out of scope here.

Why ``ptc_window_nt = 55``?
    NMD's "50 nt boundary rule": stop codons more than ~50 nt
    upstream of the next downstream EJ trigger NMD via the EJC
    pathway. FLAIR uses 55; we follow.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from itertools import repeat
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd

from sclr._fasta import require_contigs


Productivity = Literal["PRO", "PTC", "NST", "NGO"]
_VALID_LABELS: tuple[Productivity, ...] = get_args(Productivity)

#: Per-transcript interval columns: either a DataFrame slice or the
#: ``{"start": ndarray, "end": ndarray}`` mapping :func:`_interval_groups`
#: produces. Both are indexed the same way, so the coordinate helpers
#: below accept either.
Intervals = Mapping[str, "np.ndarray | pd.Series"]


def predict_productivity(
    catalog,
    *,
    ptc_window_nt: int = 55,
    fasta: str | Path | None = None,
    write: bool = True,
) -> pd.Series:
    """Classify every transcript in ``catalog`` as PRO / PTC / NST / NGO.

    Parameters
    ----------
    catalog
        :class:`~lrdata.TranscriptCatalog`. Must have
        non-empty ``exons``; ``cds`` is required for any tx to be
        labeled PRO/PTC (no CDS → NGO).
    ptc_window_nt
        Stop codons farther than this many nucleotides upstream of
        the last exon-exon junction are PTC (NMD target). Default
        55 matches FLAIR; the literature also cites 50 / 55 / 60.
    fasta
        Optional reference FASTA path (indexed, ``.fai`` alongside).
        When supplied, NST is emitted for transcripts whose spliced
        mRNA sequence does not start with ATG at the CDS start.
        Without FASTA, NST is never emitted.
    write
        When True (default), writes ``catalog.transcripts['productivity']``
        (Categorical over ``{"PRO", "PTC", "NST", "NGO"}``) and
        ``catalog.transcripts['nmd']`` (bool, ``productivity == 'PTC'``),
        overwriting both if present.

    Returns
    -------
    pandas.Series
        Indexed by ``tx_id``, dtype Categorical with categories
        ``{"PRO", "PTC", "NST", "NGO"}``.

    Raises
    ------
    ValueError
        ``ptc_window_nt`` < 0; ``catalog.exons`` is empty or misses a
        transcript; a transcript's CDS boundary falls outside its own
        exons; or ``fasta`` was supplied and the catalog needs a
        chromosome the FASTA does not have. All per-transcript errors
        name the offending ``tx_id``.
    ImportError
        ``fasta`` was supplied but ``pysam`` is not installed.
    """
    if ptc_window_nt < 0:
        raise ValueError(
            f"predict_productivity: ptc_window_nt must be ≥ 0 "
            f"(got {ptc_window_nt!r})."
        )

    tx_df = catalog.transcripts
    if catalog.exons.empty:
        raise ValueError(
            "predict_productivity: catalog.exons is empty; cannot compute "
            "stop-codon position relative to junctions."
        )

    exons_by_tx = _interval_groups(catalog.exons)
    cds_by_tx = _interval_groups(catalog.cds)

    tx_ids = tx_df.index.astype(str).tolist()
    strands = tx_df["strand"].astype(str).tolist()
    chroms = _transcript_chroms(tx_df) if fasta is not None else repeat("")

    with _open_fasta(fasta) as fasta_handle:
        if fasta_handle is not None:
            require_contigs(
                fasta_handle, set(chroms), fasta, "predict_productivity"
            )
        labels = [
            _classify_one(
                tx_id=tx_id,
                strand=strand,
                exons=_require_exons(exons_by_tx, tx_id),
                cds=cds_by_tx.get(tx_id),
                fasta=fasta_handle,
                chrom=chrom,
                ptc_window_nt=ptc_window_nt,
            )
            for tx_id, strand, chrom in zip(tx_ids, strands, chroms)
        ]

    series = pd.Series(
        pd.Categorical(labels, categories=list(_VALID_LABELS)),
        index=tx_df.index,
        name="productivity",
    )

    if write:
        catalog.transcripts = catalog.transcripts.copy()
        catalog.transcripts["productivity"] = series.values
        catalog.transcripts["nmd"] = series.values == "PTC"
    return series


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _interval_groups(df: pd.DataFrame | None) -> dict[str, Intervals]:
    """``tx_id -> {"start": ndarray, "end": ndarray}``, sorted by start.

    One vectorised pass over the whole table; per-transcript slices are
    views, so no intermediate DataFrames are materialised.
    """
    if df is None or df.empty:
        return {}
    codes, tx_ids = pd.factorize(df["tx_id"].astype(str), sort=False)
    starts = df["start"].to_numpy(dtype=np.int64)
    ends = df["end"].to_numpy(dtype=np.int64)

    order = np.lexsort((starts, codes))
    codes, starts, ends = codes[order], starts[order], ends[order]
    edges = np.concatenate(
        ([0], np.flatnonzero(codes[:-1] != codes[1:]) + 1, [len(codes)])
    ).tolist()

    return {
        str(tx_ids[codes[a]]): {"start": starts[a:b], "end": ends[a:b]}
        for a, b in zip(edges, edges[1:])
    }


def _open_fasta(path: str | Path | None):
    """Context manager yielding a pysam ``FastaFile``, or ``None`` when
    *path* is ``None``. pysam is imported at call time so ``import sclr``
    stays free of the ``[bam]`` extra."""
    if path is None:
        return nullcontext()
    from sclr.bam._pysam import require_pysam

    return require_pysam().FastaFile(str(path))


def _require_exons(exons_by_tx: dict[str, Intervals], tx_id: str) -> Intervals:
    exons = exons_by_tx.get(tx_id)
    if exons is None:
        raise ValueError(
            f"predict_productivity: transcript {tx_id!r} has no exon rows in "
            f"catalog.exons."
        )
    return exons


def _transcript_chroms(tx_df: pd.DataFrame) -> list[str]:
    if "chrom" not in tx_df.columns:
        raise ValueError(
            "predict_productivity: fasta= requires a 'chrom' column on "
            "catalog.transcripts to locate each transcript's sequence, but "
            "the table has none."
        )
    return tx_df["chrom"].astype(str).tolist()


def _classify_one(
    *,
    tx_id: str,
    strand: str,
    exons: Intervals,
    cds: Intervals | None,
    fasta,
    chrom: str,
    ptc_window_nt: int,
) -> str:
    """Classify a single transcript via FLAIR's exon-walk PTC rule."""
    if cds is None:
        return "NGO"

    if len(exons["start"]) == 1:
        # FLAIR's checkPTC short-circuits to PRO on its first iteration
        # (``num == n - 1``). Mirroring that here also sidesteps the
        # no-3'-UTR case where the stop crosses the transcript boundary.
        label = "PRO"
    else:
        orf_end_mrna = _orf_end_mrna_position(
            strand=strand, exons=exons, cds=cds,
        )
        if orf_end_mrna is None:
            raise ValueError(
                f"predict_productivity: transcript {tx_id!r} has its 3'-most "
                f"CDS base at {chrom or 'position'} "
                f"{_cds_termini(strand, cds)[1]}, which lies in an intron of "
                f"that same transcript; catalog.cds and catalog.exons "
                f"disagree, so the stop codon cannot be placed on the mRNA."
            )
        label = _flair_ptc_rule(
            orf_end_pos=orf_end_mrna,
            exon_sizes=_mrna_exon_sizes(strand=strand, exons=exons),
            ptc_window_nt=ptc_window_nt,
        )

    if fasta is None:
        return label

    cds_start_genomic = _cds_termini(strand, cds)[0]
    cds_start_mrna = _genomic_to_mrna(
        strand=strand, exons=exons, genomic_pos=cds_start_genomic,
    )
    if cds_start_mrna is None:
        raise ValueError(
            f"predict_productivity: transcript {tx_id!r} has its 5'-most CDS "
            f"base at {chrom}:{cds_start_genomic}, which lies in an intron of "
            f"that same transcript; catalog.cds and catalog.exons disagree, "
            f"so the start codon cannot be read off the mRNA."
        )
    mrna_seq = _splice_mrna_sequence(
        fasta=fasta, chrom=chrom, strand=strand, exons=exons,
    )
    if mrna_seq[cds_start_mrna : cds_start_mrna + 3].upper() != "ATG":
        return "NST"
    return label


def _flair_ptc_rule(
    *, orf_end_pos: int, exon_sizes: list[int], ptc_window_nt: int,
) -> str:
    """FLAIR's `checkPTC` exon-walk decision (faithful port).

    ``orf_end_pos`` is the mRNA position immediately after the stop
    codon (matches FLAIR's ``orfEndPos``). ``exon_sizes`` is the
    list of exon lengths in mRNA order (5' → 3'). Returns
    ``"PRO"`` or ``"PTC"``.
    """
    n = len(exon_sizes)
    cumulative = 0
    for num, e_size in enumerate(exon_sizes):
        cumulative += int(e_size)
        # Stop codon in the final exon → never PTC (no downstream EJC).
        if num == n - 1:
            return "PRO"
        if orf_end_pos < cumulative:
            # FLAIR: PTC iff the stop is > window nt from the next junction,
            # or there are ≥ 2 exons downstream (``num < n - 2``).
            if cumulative - orf_end_pos > ptc_window_nt or num < n - 2:
                return "PTC"
            return "PRO"
    # The stop codon sits past the transcript end; FLAIR leaves ``ptc``
    # unset in that case, which resolves to productive.
    return "PRO"


def _cds_termini(strand: str, cds: Intervals) -> tuple[int, int]:
    """``(5'-most, 3'-most)`` CDS genomic coordinate in mRNA orientation."""
    if strand == "+":
        return int(np.min(cds["start"])), int(np.max(cds["end"]))
    if strand == "-":
        return int(np.max(cds["end"])), int(np.min(cds["start"]))
    raise ValueError(f"strand={strand!r}; expected '+' or '-'.")


def _orf_end_mrna_position(
    *,
    strand: str,
    exons: Intervals,
    cds: Intervals,
) -> int | None:
    """mRNA position immediately AFTER the stop codon, or ``None`` when
    the 3'-most CDS base is not inside any exon of this transcript.

    The +3 stop-codon shift must happen in mRNA space, NOT genomic
    space — when the stop codon crosses an exon-exon junction (CDS
    ends at an internal exon's last base) the shift in genomic
    coordinates lands in the intron and would map to ``None``. By
    locating the last coding base on mRNA first and then adding 4
    (1 past the last coding base + 3 for the stop codon length), we
    get the correct mRNA position regardless of whether the stop is
    same-exon or crosses a junction.
    """
    last_coding_mrna = _genomic_to_mrna(
        strand=strand, exons=exons, genomic_pos=_cds_termini(strand, cds)[1],
    )
    if last_coding_mrna is None:
        return None
    return last_coding_mrna + 4


def _mrna_exon_sizes(*, strand: str, exons: Intervals) -> list[int]:
    """Exon sizes in mRNA order (5' → 3'). On - strand the genomic
    order is reversed."""
    starts = np.asarray(exons["start"], dtype=np.int64)
    ends = np.asarray(exons["end"], dtype=np.int64)
    sizes = ends - starts + 1
    if strand == "+":
        return sizes.tolist()
    if strand == "-":
        return sizes[::-1].tolist()
    raise ValueError(
        f"_mrna_exon_sizes: strand={strand!r}; expected '+' or '-'."
    )


def _genomic_to_mrna(
    *,
    strand: str,
    exons: Intervals,
    genomic_pos: int,
) -> int | None:
    """Convert a 1-based genomic coordinate to a 0-based mRNA coordinate.

    Returns ``None`` if the position falls in an intron (no aligned mRNA
    base — the caller's ``cds`` and ``exons`` tables disagree).
    """
    starts = np.asarray(exons["start"], dtype=np.int64)
    ends = np.asarray(exons["end"], dtype=np.int64)
    lengths = ends - starts + 1
    if strand == "+":
        hit = np.flatnonzero((starts <= genomic_pos) & (genomic_pos <= ends))
        if hit.size == 0:
            return None
        i = int(hit[0])
        return int(lengths[:i].sum() + genomic_pos - starts[i])
    if strand == "-":
        # Walk exons in reverse genomic order — that is the mRNA order,
        # and within an exon mRNA counts down from its genomic end.
        hit = np.flatnonzero((starts <= genomic_pos) & (genomic_pos <= ends))
        if hit.size == 0:
            return None
        i = int(hit[-1])
        return int(lengths[i + 1:].sum() + ends[i] - genomic_pos)
    raise ValueError(
        f"_genomic_to_mrna: strand={strand!r}; expected '+' or '-'."
    )


def _splice_mrna_sequence(
    *,
    fasta,
    chrom: str,
    strand: str,
    exons: Intervals,
) -> str:
    """Splice the mRNA sequence from a FASTA + exon coords.

    Genomic coords are 1-based inclusive (GTF convention); pysam's
    ``fetch(start, end)`` is 0-based half-open, so ``start - 1`` /
    ``end`` are passed. The chromosome is validated by the caller, so a
    fetch failure here is a genuine fault and propagates.
    """
    starts = np.asarray(exons["start"], dtype=np.int64).tolist()
    ends = np.asarray(exons["end"], dtype=np.int64).tolist()
    parts = [fasta.fetch(chrom, s - 1, e) for s, e in zip(starts, ends)]
    if strand == "+":
        return "".join(parts)
    if strand == "-":
        return "".join(_reverse_complement(p) for p in reversed(parts))
    raise ValueError(
        f"_splice_mrna_sequence: strand={strand!r}; expected '+' or '-'."
    )


_RC_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _reverse_complement(seq: str) -> str:
    return seq.translate(_RC_TABLE)[::-1]
