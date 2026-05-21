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
The simpler "distance from stop to last junction > window" heuristic
that earlier scLR releases shipped was a near-approximation that
diverged on transcripts with small downstream exons; this module
no longer uses that shortcut.

Stop-codon offset
-----------------
GTF CDS records by convention end at the LAST CODING BASE — they
do not include the 3 nt of the stop codon. FLAIR's `orfEndPos`,
in contrast, is the mRNA position immediately AFTER the stop. To
reproduce FLAIR's semantics from GTF-derived CDS records, we
shift the CDS end by 3 nt in the 3' direction before converting
to mRNA coordinates.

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

from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import pandas as pd

from sclr._exceptions import ValidationError


Productivity = Literal["PRO", "PTC", "NST", "NGO"]
_VALID_LABELS = ("PRO", "PTC", "NST", "NGO")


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
        :class:`~sclr.core.catalog.TranscriptCatalog`. Must have
        non-empty ``exons``; ``cds`` is required for any tx to be
        labeled PRO/PTC (no CDS → NGO).
    ptc_window_nt
        Stop codons farther than this many nucleotides upstream of
        the last exon-exon junction are PTC (NMD target). Default
        55 matches FLAIR; the literature also cites 50 / 55 / 60.
    fasta
        Optional reference FASTA path. When supplied, NST is
        emitted for transcripts whose spliced mRNA sequence does
        not contain an ATG at the CDS start. Without FASTA, NST is
        never emitted.
    write
        When True (default), writes the result back to
        ``catalog.transcripts['productivity']`` as a pandas
        Categorical AND also reuses any existing ``catalog.transcripts['nmd']``
        column as a boolean shorthand (``nmd = productivity == 'PTC'``).

    Returns
    -------
    pandas.Series
        Indexed by ``tx_id``, dtype Categorical with categories
        ``{"PRO", "PTC", "NST", "NGO"}``.

    Raises
    ------
    ValidationError
        ``ptc_window_nt`` < 0, or ``fasta`` is supplied but pysam
        is missing. Cell-level edge cases (a tx with no exons) raise
        with the offending ``tx_id``.
    """
    if ptc_window_nt < 0:
        raise ValidationError(
            f"predict_productivity: ptc_window_nt must be ≥ 0 "
            f"(got {ptc_window_nt!r})."
        )

    tx_df = catalog.transcripts
    exons_df = catalog.exons
    cds_df = catalog.cds

    if exons_df.empty:
        raise ValidationError(
            "predict_productivity: catalog.exons is empty; cannot compute "
            "stop-codon position relative to junctions."
        )

    # Group exons by tx_id once for fast per-tx lookup.
    exons_by_tx = _group_sorted(
        exons_df, key_col="tx_id", sort_col="start"
    )
    cds_by_tx = (
        _group_sorted(cds_df, key_col="tx_id", sort_col="start")
        if cds_df is not None and not cds_df.empty
        else {}
    )

    fasta_handle = _open_fasta(fasta) if fasta is not None else None
    try:
        labels: list[str] = []
        for tx_id in tx_df.index.astype(str):
            tx_row = tx_df.loc[tx_id]
            ex_rows = exons_by_tx.get(tx_id)
            if ex_rows is None or len(ex_rows) == 0:
                raise ValidationError(
                    f"predict_productivity: transcript {tx_id!r} has no "
                    f"exon rows in catalog.exons."
                )
            cds_rows = cds_by_tx.get(tx_id)
            label = _classify_one(
                tx_id=tx_id,
                strand=str(tx_row["strand"]),
                exons=ex_rows,
                cds=cds_rows,
                fasta=fasta_handle,
                chrom=str(tx_row.get("chrom", "")),
                ptc_window_nt=ptc_window_nt,
            )
            labels.append(label)
    finally:
        if fasta_handle is not None:
            fasta_handle.close()

    series = pd.Series(
        pd.Categorical(labels, categories=list(_VALID_LABELS)),
        index=tx_df.index,
        name="productivity",
    )

    if write:
        catalog.transcripts = catalog.transcripts.copy()
        catalog.transcripts["productivity"] = series.values
        # `nmd` boolean shorthand — overwrite if already present, since
        # we are now the authority.
        catalog.transcripts["nmd"] = series.values == "PTC"
    return series


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _group_sorted(
    df: pd.DataFrame, *, key_col: str, sort_col: str
) -> dict[str, pd.DataFrame]:
    """Group ``df`` by ``key_col`` and pre-sort each subframe by ``sort_col``."""
    if df is None or df.empty:
        return {}
    by_key = {
        str(k): v.sort_values(sort_col, kind="stable")
        for k, v in df.groupby(key_col, sort=False)
    }
    return by_key


def _classify_one(
    *,
    tx_id: str,
    strand: str,
    exons: pd.DataFrame,
    cds: pd.DataFrame | None,
    fasta,
    chrom: str,
    ptc_window_nt: int,
) -> str:
    """Classify a single transcript via FLAIR's exon-walk PTC rule."""
    if cds is None or cds.empty:
        return "NGO"

    # Single-exon transcripts: FLAIR's checkPTC short-circuits to PRO
    # on the very first iteration (``num == n - 1``). Mirror that here
    # without computing positions, which would otherwise have to deal
    # with the no-3'-UTR edge case where the stop crosses the
    # transcript boundary.
    if len(exons) == 1:
        label = "PRO"
    else:
        # ``orf_end_mrna``: mRNA position immediately AFTER the stop
        # codon. GTF CDS records exclude the stop codon's 3 nt, so we
        # shift the 3'-most CDS base by +3 in mRNA orientation. This
        # reproduces FLAIR's ``orfEndPos = len(fiveUTR) + i + 3``.
        orf_end_mrna = _orf_end_mrna_position(
            strand=strand, exons=exons, cds=cds,
        )
        if orf_end_mrna is None:
            return "NGO"
        exon_sizes = _mrna_exon_sizes(strand=strand, exons=exons)
        label = _flair_ptc_rule(
            orf_end_pos=orf_end_mrna, exon_sizes=exon_sizes,
            ptc_window_nt=ptc_window_nt,
        )

    if fasta is not None:
        try:
            mrna_seq = _splice_mrna_sequence(
                fasta=fasta, chrom=chrom, strand=strand, exons=exons,
            )
        except (KeyError, ValueError):
            return label
        cds_start_mrna = _cds_start_mrna_position(
            strand=strand, exons=exons, cds=cds,
        )
        if cds_start_mrna is None:
            return label
        if cds_start_mrna + 3 > len(mrna_seq):
            return "NST"
        codon = mrna_seq[cds_start_mrna : cds_start_mrna + 3].upper()
        if codon != "ATG":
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
    if len(exon_sizes) == 0:
        return "PRO"
    n = len(exon_sizes)
    cumulative = 0
    for num, e_size in enumerate(exon_sizes):
        cumulative += int(e_size)
        # Stop codon in the final exon → never PTC (no downstream EJC).
        if num == n - 1:
            return "PRO"
        if orf_end_pos < cumulative:
            dist_to_junc = cumulative - orf_end_pos
            # FLAIR: PTC iff dist_to_junc > window OR there are ≥ 2 exons
            # downstream of this one (num < n - 2 means num ≤ n-3, i.e.
            # this is 3rd-to-last or earlier).
            if dist_to_junc > ptc_window_nt or num < n - 2:
                return "PTC"
            return "PRO"
    # Loop exited without finding the exon containing the stop — the
    # stop codon sits past the transcript end. Treat as PRO (the same
    # outer dispatch path that handles single-exon transcripts).
    return "PRO"


def _orf_end_mrna_position(
    *,
    strand: str,
    exons: pd.DataFrame,
    cds: pd.DataFrame,
) -> int | None:
    """mRNA position immediately AFTER the stop codon.

    The +3 stop-codon shift must happen in mRNA space, NOT genomic
    space — when the stop codon crosses an exon-exon junction (CDS
    ends at an internal exon's last base) the shift in genomic
    coordinates lands in the intron and would map to ``None``. By
    locating the last coding base on mRNA first and then adding 4
    (1 past the last coding base + 3 for the stop codon length), we
    get the correct mRNA position regardless of whether the stop is
    same-exon or crosses a junction.
    """
    if strand == "+":
        last_coding_genomic = int(cds["end"].max())
    elif strand == "-":
        last_coding_genomic = int(cds["start"].min())
    else:
        raise ValidationError(
            f"_orf_end_mrna_position: strand={strand!r}; expected '+' or '-'."
        )
    last_coding_mrna = _genomic_to_mrna(
        strand=strand, exons=exons, genomic_pos=last_coding_genomic,
    )
    if last_coding_mrna is None:
        return None
    return last_coding_mrna + 4


def _mrna_exon_sizes(*, strand: str, exons: pd.DataFrame) -> list[int]:
    """Exon sizes in mRNA order (5' → 3'). On - strand the genomic
    order is reversed."""
    starts = exons["start"].astype(int).to_numpy()
    ends = exons["end"].astype(int).to_numpy()
    sizes = (ends - starts + 1).astype(int)
    if strand == "+":
        return sizes.tolist()
    if strand == "-":
        return sizes[::-1].tolist()
    raise ValidationError(
        f"_mrna_exon_sizes: strand={strand!r}; expected '+' or '-'."
    )


def _cds_start_mrna_position(
    *,
    strand: str,
    exons: pd.DataFrame,
    cds: pd.DataFrame,
) -> int | None:
    """Compute the 5'-most CDS position in mRNA coordinates."""
    if strand == "+":
        start_genomic = int(cds["start"].min())
    elif strand == "-":
        start_genomic = int(cds["end"].max())
    else:
        raise ValidationError(
            f"_cds_start_mrna_position: strand={strand!r}; expected '+' or '-'."
        )
    return _genomic_to_mrna(strand=strand, exons=exons, genomic_pos=start_genomic)


def _genomic_to_mrna(
    *,
    strand: str,
    exons: pd.DataFrame,
    genomic_pos: int,
) -> int | None:
    """Convert a 1-based genomic coordinate to a 0-based mRNA coordinate.

    Returns ``None`` if the position falls in an intron (no aligned mRNA
    base — caller's annotation is corrupt or off-by-one).
    """
    starts = exons["start"].astype(int).to_numpy()
    ends = exons["end"].astype(int).to_numpy()
    n = len(starts)
    if strand == "+":
        cum = 0
        for i in range(n):
            s, e = starts[i], ends[i]
            if s <= genomic_pos <= e:
                return cum + (genomic_pos - s)
            cum += (e - s + 1)
        return None
    elif strand == "-":
        # Walk exons in reverse genomic order — that is the mRNA order.
        cum = 0
        for i in range(n - 1, -1, -1):
            s, e = starts[i], ends[i]
            if s <= genomic_pos <= e:
                # On - strand, mRNA position within this exon counts from
                # the exon's right edge (genomic end is mRNA-5').
                return cum + (e - genomic_pos)
            cum += (e - s + 1)
        return None
    else:
        raise ValidationError(
            f"_genomic_to_mrna: strand={strand!r}; expected '+' or '-'."
        )


def _open_fasta(path: str | Path):
    """Open a FASTA via pysam (call-time import per Principle 12)."""
    from sclr.bam._pysam import require_pysam

    pysam = require_pysam()
    return pysam.FastaFile(str(path))


def _splice_mrna_sequence(
    *,
    fasta,
    chrom: str,
    strand: str,
    exons: pd.DataFrame,
) -> str:
    """Splice the mRNA sequence from a FASTA + exon coords.

    Genomic coords are 1-based inclusive (GTF convention); pysam's
    ``fetch(start, end)`` is 0-based half-open, so ``start - 1`` /
    ``end`` are passed.
    """
    starts = exons["start"].astype(int).to_numpy()
    ends = exons["end"].astype(int).to_numpy()
    if strand == "+":
        order = np.arange(len(starts))
    elif strand == "-":
        order = np.arange(len(starts))[::-1]
    else:
        raise ValidationError(
            f"_splice_mrna_sequence: strand={strand!r}; expected '+' or '-'."
        )
    parts: list[str] = []
    for i in order:
        seq = fasta.fetch(chrom, int(starts[i]) - 1, int(ends[i]))
        if strand == "-":
            seq = _reverse_complement(seq)
        parts.append(seq)
    return "".join(parts)


_RC_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _reverse_complement(seq: str) -> str:
    return seq.translate(_RC_TABLE)[::-1]
