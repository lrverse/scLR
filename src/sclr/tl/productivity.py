"""FLAIR productivity labels (PRO / PTC / NST / NGO) per transcript.

Port of ``checkPTC`` from ``github.com/BrooksLabUCSC/flair``
``predictProductivity.py``: a stop codon in the last exon, or within
``ptc_window_nt`` of the junction in the second-to-last exon, is
productive; any earlier stop is a premature termination codon.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd

from sclr._fasta import open_fasta, require_contigs, reverse_complement, slice_1b
from sclr.tl.sqanti import _interval_groups

Productivity = Literal["PRO", "PTC", "NST", "NGO"]
_VALID_LABELS: tuple[Productivity, ...] = get_args(Productivity)
_STOP_CODONS: frozenset[str] = frozenset({"TAA", "TAG", "TGA"})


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
        Indexed genome FASTA. When given, checks the 3 spliced mRNA bases
        immediately downstream of the CDS (FLAIR non-stop rule): if fewer
        than 3 bases remain or the triplet is not ``TAA`` / ``TAG`` /
        ``TGA``, the transcript is labelled ``NST`` (non-stop).
    write
        Write ``catalog.transcripts["productivity"]`` (Categorical) and
        ``["nmd"]`` (``productivity == "PTC"``).

    Returns
    -------
    Categorical Series indexed by ``tx_id``.
    """
    if ptc_window_nt < 0:
        msg = f"ptc_window_nt must be >= 0, got {ptc_window_nt}"
        raise ValueError(msg)

    exons = _interval_groups(catalog.exons)
    cds = _interval_groups(catalog.cds)
    tx = catalog.transcripts
    tx_ids = tx.index.astype(str).tolist()
    strands = tx["strand"].astype(str).to_numpy()
    chroms = tx["chrom"].astype(str).to_numpy() if fasta is not None else None

    labels = ["NGO"] * len(tx_ids)
    stop_checks_by_chrom: dict[str, list[tuple[int, str, np.ndarray, np.ndarray, int, int]]] = defaultdict(list)

    for idx, tx_id in enumerate(tx_ids):
        tx_cds = cds.get(tx_id)
        if tx_cds is None:
            continue
        tx_exons = exons.get(tx_id)
        if tx_exons is None:
            msg = f"transcript {tx_id!r} has CDS rows but no rows in catalog.exons."
            raise ValueError(msg)
        strand = str(strands[idx])
        if strand not in ("+", "-"):
            msg = f"transcript {tx_id!r}: coding transcript requires strand '+' or '-', got {strand!r}."
            raise ValueError(msg)

        exon_starts, exon_ends = tx_exons
        cds_starts, cds_ends = tx_cds
        cds_last = int(cds_ends.max()) if strand == "+" else int(cds_starts.min())
        hit = np.flatnonzero((exon_starts <= cds_last) & (cds_last <= exon_ends))
        if hit.size == 0:
            msg = (
                f"transcript {tx_id!r}: 3'-most CDS base {cds_last} is not "
                "inside any of its exons"
            )
            raise ValueError(msg)
        ei = int(hit[0]) if strand == "+" else int(hit[-1])

        if len(exon_starts) == 1:
            labels[idx] = "PRO"
        else:
            lengths = exon_ends - exon_starts + 1
            if strand == "+":
                last_coding = int(lengths[:ei].sum() + cds_last - exon_starts[ei])
                exon_sizes = lengths.tolist()
            else:
                last_coding = int(lengths[ei + 1 :].sum() + exon_ends[ei] - cds_last)
                exon_sizes = lengths[::-1].tolist()
            labels[idx] = _flair_ptc_rule(
                orf_end_pos=last_coding + 4,
                exon_sizes=exon_sizes,
                ptc_window_nt=ptc_window_nt,
            )

        if chroms is not None:
            stop_checks_by_chrom[str(chroms[idx])].append(
                (idx, strand, exon_starts, exon_ends, ei, cds_last)
            )

    if fasta is not None:
        with open_fasta(fasta) as fa:
            require_contigs(fa, set(chroms), fasta)
            for chrom, items in stop_checks_by_chrom.items():
                chrom_seq = fa.fetch(chrom).upper()
                for idx, strand, exon_starts, exon_ends, ei, cds_last in items:
                    stop_codon = _extract_stop_codon(
                        chrom_seq, strand, exon_starts, exon_ends, ei, cds_last,
                    )
                    if stop_codon not in _STOP_CODONS:
                        labels[idx] = "NST"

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


def _extract_stop_codon(
    chrom_seq: str,
    strand: str,
    exon_starts: np.ndarray,
    exon_ends: np.ndarray,
    ei: int,
    cds_last: int,
) -> str:
    """Extract the 3 spliced mRNA bases immediately downstream of ``cds_last``."""
    need = 3
    chunks: list[str] = []
    if strand == "+":
        s = cds_last + 1
        n_ex = len(exon_starts)
        for j in range(ei, n_ex):
            e = int(exon_ends[j])
            if s <= e:
                take = min(need, e - s + 1)
                seg = slice_1b(chrom_seq, s, s + take - 1)
                if seg is None:
                    return ""
                chunks.append(seg)
                need -= take
                if need == 0:
                    break
            if j + 1 < n_ex:
                s = int(exon_starts[j + 1])
    else:
        e = cds_last - 1
        for j in range(ei, -1, -1):
            s = int(exon_starts[j])
            if e >= s:
                take = min(need, e - s + 1)
                seg = slice_1b(chrom_seq, e - take + 1, e)
                if seg is None:
                    return ""
                chunks.append(reverse_complement(seg))
                need -= take
                if need == 0:
                    break
            if j - 1 >= 0:
                e = int(exon_ends[j - 1])
    return "".join(chunks)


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
