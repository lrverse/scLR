"""FLAIR productivity labels (PRO / PTC / NST / NGO) per transcript.

Port of ``checkPTC`` from ``github.com/BrooksLabUCSC/flair``
``predictProductivity.py``: a stop codon in the last exon, or within
``ptc_window_nt`` of the junction in the second-to-last exon, is
productive; any earlier stop is a premature termination codon.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd

from sclr._fasta import require_contigs, reverse_complement
from sclr.tl.sqanti import _interval_groups

Productivity = Literal["PRO", "PTC", "NST", "NGO"]
_VALID_LABELS: tuple[Productivity, ...] = get_args(Productivity)


def predict_productivity(
    catalog,
    *,
    ptc_window_nt: int = 55,
    fasta: str | Path | None = None,
    write: bool = True,
) -> pd.Series:
    """Label every transcript PRO / PTC / NST / NGO.

    GTF ``CDS`` records end at the last coding base, so the stop codon is
    placed 3 nt further along the spliced mRNA.

    Parameters
    ----------
    catalog
        :class:`~lrdata.TranscriptCatalog`; transcripts without ``cds``
        rows are NGO.
    ptc_window_nt
        A stop more than this many nt upstream of the last exon junction
        is PTC (NMD target). FLAIR uses 55.
    fasta
        Indexed genome FASTA. When given, a transcript whose CDS does not
        start with ATG on the spliced mRNA is NST.
    write
        Write ``catalog.transcripts["productivity"]`` (Categorical) and
        ``["nmd"]`` (``productivity == "PTC"``).

    Returns
    -------
    Categorical Series indexed by ``tx_id``.
    """
    exons = _interval_groups(catalog.exons)
    cds = _interval_groups(catalog.cds)
    tx = catalog.transcripts
    tx_ids = tx.index.astype(str)
    strands = tx["strand"].astype(str).to_numpy()
    chroms = tx["chrom"].astype(str).to_numpy() if fasta is not None else [""] * len(tx)

    if fasta is None:
        handle = nullcontext()
    else:
        from sclr.bam import require_pysam

        handle = require_pysam().FastaFile(str(fasta))
    with handle as fa:
        if fa is not None:
            require_contigs(fa, set(chroms), fasta)
        labels = [
            _classify_one(
                tx_id=tx_id, strand=strand, chrom=chrom,
                exons=exons[tx_id], cds=cds.get(tx_id),
                fa=fa, ptc_window_nt=ptc_window_nt,
            )
            for tx_id, strand, chrom in zip(tx_ids, strands, chroms, strict=False)
        ]

    series = pd.Series(
        pd.Categorical(labels, categories=list(_VALID_LABELS)),
        index=tx.index,
        name="productivity",
    )
    if write:
        catalog.annotate_transcripts(
            pd.DataFrame({"productivity": series, "nmd": series == "PTC"})
        )
    return series


def _classify_one(
    *,
    tx_id: str,
    strand: str,
    chrom: str,
    exons: tuple[np.ndarray, np.ndarray],
    cds: tuple[np.ndarray, np.ndarray] | None,
    fa,
    ptc_window_nt: int,
) -> str:
    if cds is None:
        return "NGO"
    exon_starts, exon_ends = exons
    cds_starts, cds_ends = cds
    cds_first, cds_last = (
        (cds_starts.min(), cds_ends.max()) if strand == "+"
        else (cds_ends.max(), cds_starts.min())
    )

    if len(exon_starts) == 1:
        label = "PRO"
    else:
        orf_end = _orf_end_mrna_position(
            strand=strand, exon_starts=exon_starts, exon_ends=exon_ends,
            cds_starts=cds_starts, cds_ends=cds_ends,
        )
        if orf_end is None:
            msg = (
                f"transcript {tx_id!r}: 3'-most CDS base {cds_last} is not "
                "inside any of its exons"
            )
            raise ValueError(msg)
        label = _flair_ptc_rule(
            orf_end_pos=orf_end,
            exon_sizes=_mrna_exon_sizes(strand, exon_starts, exon_ends),
            ptc_window_nt=ptc_window_nt,
        )

    if fa is None:
        return label
    cds_start_mrna = _genomic_to_mrna(strand, exon_starts, exon_ends, cds_first)
    if cds_start_mrna is None:
        msg = (
            f"transcript {tx_id!r}: 5'-most CDS base {cds_first} is not "
            "inside any of its exons"
        )
        raise ValueError(msg)
    parts = [
        fa.fetch(chrom, int(s) - 1, int(e))
        for s, e in zip(exon_starts, exon_ends, strict=False)
    ]
    mrna = (
        "".join(parts) if strand == "+"
        else "".join(reverse_complement(p) for p in reversed(parts))
    )
    if mrna[cds_start_mrna:cds_start_mrna + 3].upper() != "ATG":
        return "NST"
    return label


def _flair_ptc_rule(
    *, orf_end_pos: int, exon_sizes: list[int], ptc_window_nt: int,
) -> str:
    """Apply FLAIR's ``checkPTC`` rule to one ORF.

    ``orf_end_pos`` is the mRNA position just after the stop codon,
    ``exon_sizes`` the exon lengths in mRNA order.
    """
    n = len(exon_sizes)
    cumulative = 0
    for num, e_size in enumerate(exon_sizes):
        cumulative += int(e_size)
        if num == n - 1:
            return "PRO"
        if orf_end_pos < cumulative:
            if cumulative - orf_end_pos > ptc_window_nt or num < n - 2:
                return "PTC"
            return "PRO"
    return "PRO"


def _orf_end_mrna_position(
    *,
    strand: str,
    exon_starts: np.ndarray,
    exon_ends: np.ndarray,
    cds_starts: np.ndarray,
    cds_ends: np.ndarray,
) -> int | None:
    """Return the mRNA position just after the stop codon (last coding base + 1 + 3).

    ``None`` when the last coding base is not inside an exon.
    """
    cds_last = cds_ends.max() if strand == "+" else cds_starts.min()
    last_coding = _genomic_to_mrna(strand, exon_starts, exon_ends, cds_last)
    return None if last_coding is None else last_coding + 4


def _mrna_exon_sizes(strand: str, starts: np.ndarray, ends: np.ndarray) -> list[int]:
    sizes = np.asarray(ends, dtype=np.int64) - np.asarray(starts, dtype=np.int64) + 1
    return (sizes if strand == "+" else sizes[::-1]).tolist()


def _genomic_to_mrna(
    strand: str, starts: np.ndarray, ends: np.ndarray, genomic_pos: int,
) -> int | None:
    """Convert a 1-based genomic position to a 0-based mRNA coordinate.

    ``None`` when the position is intronic.
    """
    starts = np.asarray(starts, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    lengths = ends - starts + 1
    hit = np.flatnonzero((starts <= genomic_pos) & (genomic_pos <= ends))
    if hit.size == 0:
        return None
    if strand == "+":
        i = int(hit[0])
        return int(lengths[:i].sum() + genomic_pos - starts[i])
    i = int(hit[-1])
    return int(lengths[i + 1:].sum() + ends[i] - genomic_pos)
