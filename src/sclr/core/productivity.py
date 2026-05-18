"""FLAIR-style productivity classification.

DESIGN §4.2 + §5. For each transcript, label its productive status:

  PRO  — productive: has a CDS, stop codon is NOT in the NMD-target
         window (>``ptc_window_nt`` bp upstream of the last
         exon-exon junction).
  PTC  — premature termination codon: CDS present, stop codon
         further than ``ptc_window_nt`` bp upstream of the last EJ
         → NMD-targeted.
  NST  — no start codon: ambiguous without reference FASTA; can be
         emitted only when ``fasta=`` is supplied AND the
         transcript's reading frame fails to start with ATG.
  NGO  — no go: no CDS rows in the catalog (e.g. lincRNA / pseudogene).

Implementation
--------------
The strict FLAIR algorithm needs a FASTA to do real ORF detection.
scLR offers two modes:

1. **catalog-only** (no FASTA) — uses the GTF's CDS records to
   compute the stop-codon position on mRNA coordinates. Emits
   only ``{PRO, PTC, NGO}`` (never ``NST``). This is the realistic
   default when scLR is downstream of a pipeline whose GTF
   already encodes CDS annotations (Ensembl/GENCODE, FLAMES with
   ``add_orf=TRUE``).

2. **fasta-augmented** — pass ``fasta=<path>`` to upgrade to true
   ORF detection. We use ``pysam.FastaFile`` (lazy import; same
   ``sclr[bam]`` extra). When the canonical first ATG is missing
   from the spliced transcript sequence, classify ``NST``.

Why ``ptc_window_nt = 55``?
    NMD's "50 nt boundary rule": stop codons more than ~50 nt
    upstream of the final exon-exon junction trigger NMD via the
    EJC pathway. FLAIR uses 55; we follow.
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
    """Classify a single transcript. See module docstring for semantics."""
    if cds is None or cds.empty:
        return "NGO"

    # Compute the stop-codon position in mRNA (exon-spliced) coordinates.
    # GTF CDS feature ends at the last coding base (it does NOT include
    # the stop codon's 3 nt). FLAIR's behavior: treat the CDS end as the
    # stop codon. The +3 nt offset doesn't change PTC classification at
    # the 55-nt window.
    stop_pos_mrna = _stop_codon_mrna_position(
        strand=strand, exons=exons, cds=cds
    )
    if stop_pos_mrna is None:
        # CDS is annotated but doesn't overlap any exon — corrupt GTF.
        # Tag as NGO rather than crash; the catalog is honest about it.
        return "NGO"

    # Find the position of the LAST exon-exon junction on the mRNA. With
    # a single exon, there is no EJ → automatic PRO (NMD requires an EJ
    # downstream of the stop).
    if len(exons) == 1:
        label = "PRO"
    else:
        last_ej_mrna = _last_ej_mrna_position(strand=strand, exons=exons)
        # PTC rule: stop codon is > ptc_window_nt nucleotides UPSTREAM of
        # the last EJ. On mRNA coordinates, "upstream" means smaller index
        # (5' end is mRNA position 0).
        if (last_ej_mrna - stop_pos_mrna) > ptc_window_nt:
            label = "PTC"
        else:
            label = "PRO"

    # FASTA-augmented NST detection.
    if fasta is not None:
        try:
            mrna_seq = _splice_mrna_sequence(
                fasta=fasta, chrom=chrom, strand=strand, exons=exons
            )
        except (KeyError, ValueError):
            # Chrom not in FASTA / coords past EOF → can't resolve NST.
            # Keep the catalog-only label.
            return label
        cds_start_mrna = _cds_start_mrna_position(
            strand=strand, exons=exons, cds=cds
        )
        if cds_start_mrna is None:
            return label
        # Read 3 nt at the CDS-start position on mRNA.
        if cds_start_mrna + 3 > len(mrna_seq):
            return "NST"
        codon = mrna_seq[cds_start_mrna : cds_start_mrna + 3].upper()
        if codon != "ATG":
            return "NST"
    return label


def _stop_codon_mrna_position(
    *,
    strand: str,
    exons: pd.DataFrame,
    cds: pd.DataFrame,
) -> int | None:
    """Compute the 3'-most CDS position in mRNA (spliced) coordinates.

    On + strand: the 3'-most CDS end = the rightmost genomic ``end``.
    On - strand: the 3'-most CDS end = the leftmost genomic ``start``.

    Returns ``None`` if the CDS position cannot be located in any exon
    (corrupt annotation).
    """
    if strand == "+":
        stop_genomic = int(cds["end"].max())
    elif strand == "-":
        stop_genomic = int(cds["start"].min())
    else:
        raise ValidationError(
            f"_stop_codon_mrna_position: strand={strand!r}; expected '+' or '-'."
        )
    return _genomic_to_mrna(strand=strand, exons=exons, genomic_pos=stop_genomic)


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


def _last_ej_mrna_position(*, strand: str, exons: pd.DataFrame) -> int:
    """Position (in mRNA coordinates) of the last exon-exon junction.

    On + strand mRNA, this is the cumulative length of exons #1 ..
    #(n-1). On - strand mRNA, the mRNA's 5' end is the rightmost genomic
    exon, so the last EJ is the cumulative length of exons #n .. #2
    (reversed) up to and including #2.
    """
    starts = exons["start"].astype(int).to_numpy()
    ends = exons["end"].astype(int).to_numpy()
    lengths = (ends - starts + 1)
    if strand == "+":
        # On + strand mRNA, the last EJ is after exon n-1 → sum of all
        # lengths except the LAST exon.
        return int(lengths[:-1].sum())
    elif strand == "-":
        # On - strand mRNA, exons are in reverse genomic order. The last
        # EJ in mRNA order is after the FIRST genomic exon (i.e. between
        # the leftmost two exons).
        return int(lengths[:0:-1].sum())  # = sum of lengths[n-1:0:-1]
    else:
        raise ValidationError(
            f"_last_ej_mrna_position: strand={strand!r}; expected '+' or '-'."
        )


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
