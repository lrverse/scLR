"""GTF / GFF parsing for :class:`TranscriptCatalog` construction.

This module is a pure-function layer: it consumes a GTF/GFF file and
returns the flat DataFrames + sparse mappings that
``TranscriptCatalog.__init__`` accepts.

Design decisions
----------------
- **Strict by default.** Malformed lines, missing required attributes, and
  pathological exon overlaps raise :class:`ValidationError`. We do not
  silently skip — the user's data has issues and they need to know.
- **One-pass streaming.** The file is read once, line-by-line. We do not
  hold the whole file in memory at once.
- **No fallback parser.** Either the format is the documented GTF 2.2 +
  Ensembl/GENCODE/FLAMES conventions, or it raises.
- **Junctions are derived from exons.** A junction is an intron between
  two adjacent exons in the same transcript; we deduplicate across
  transcripts by ``(chrom, start, end, strand)``.
- **Versioned IDs preserved verbatim.** The ``transcript_id`` from the GTF
  is kept as-is (e.g. ``ENST00000442987.3``). A version-stripped base is
  stored in ``transcripts.var['id_base']`` (computed during catalog build).
"""

from __future__ import annotations

import gzip
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterator, NamedTuple, TextIO

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sclr._exceptions import ValidationError

# ---------------------------------------------------------------------------
# Low-level parsing
# ---------------------------------------------------------------------------

# GTF 2.2 attribute syntax: key "value"; key "value"; ...
_ATTR_RE: re.Pattern[str] = re.compile(r'(\w+)\s+"([^"]*)"')

# Feature types we recognize. Anything else is silently ignored at the
# feature-dispatch level (e.g. start_codon, stop_codon, Selenocysteine).
_FEAT_GENE: frozenset[str] = frozenset({"gene"})
_FEAT_TX: frozenset[str] = frozenset({"transcript", "mRNA"})
_FEAT_EXON: frozenset[str] = frozenset({"exon"})
_FEAT_CDS: frozenset[str] = frozenset({"CDS"})
_FEAT_5UTR: frozenset[str] = frozenset({"five_prime_utr", "5UTR", "five_prime_UTR"})
_FEAT_3UTR: frozenset[str] = frozenset({"three_prime_utr", "3UTR", "three_prime_UTR"})


class _GTFRow(NamedTuple):
    chrom: str
    source: str
    feature: str
    start: int
    end: int
    score: str
    strand: str
    frame: str
    attrs: dict[str, str]
    raw: str  # for error messages


def _open_text(path: Path) -> TextIO:
    """Open a (possibly gzipped) text file. The caller closes."""
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return open(path, "rt")


def _parse_attributes(attr_str: str) -> dict[str, str]:
    """Parse the GTF attribute column into a dict.

    Multiple values for the same key are not preserved (last wins). Empty
    or whitespace-only attribute strings yield an empty dict.
    """
    return dict(_ATTR_RE.findall(attr_str))


def _iter_gtf(path: Path) -> Iterator[_GTFRow]:
    """Yield parsed rows from a GTF, skipping comment / empty lines.

    Raises
    ------
    ValidationError
        A non-comment line does not have exactly 9 tab-separated fields,
        or ``start``/``end`` are not integers.
    """
    with _open_text(path) as fh:
        for line_no, raw in enumerate(fh, start=1):
            if not raw.strip() or raw.startswith("#"):
                continue
            fields = raw.rstrip("\n").split("\t")
            if len(fields) != 9:
                raise ValidationError(
                    f"GTF parse error at {path}:{line_no}: expected 9 tab-"
                    f"separated fields, got {len(fields)}.\n"
                    f"  Line: {raw[:120]!r}"
                )
            try:
                start = int(fields[3])
                end = int(fields[4])
            except ValueError as e:
                raise ValidationError(
                    f"GTF parse error at {path}:{line_no}: "
                    f"non-integer coordinate.\n  Line: {raw[:120]!r}"
                ) from e
            yield _GTFRow(
                chrom=fields[0],
                source=fields[1],
                feature=fields[2],
                start=start,
                end=end,
                score=fields[5],
                strand=fields[6],
                frame=fields[7],
                attrs=_parse_attributes(fields[8]),
                raw=raw,
            )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_gtf(path: str | Path) -> dict[str, object]:
    """Parse a GTF/GFF into the table set required by :class:`TranscriptCatalog`.

    Parameters
    ----------
    path
        Path to a GTF/GFF, optionally gzipped (``.gz``).

    Returns
    -------
    dict
        Keys: ``genes``, ``transcripts``, ``exons``, ``cds``, ``utr``,
        ``junctions``, ``tx2junctions``. Each table is a
        :class:`pandas.DataFrame` (``cds`` and ``utr`` may be ``None`` if
        no rows of that type were present). ``tx2junctions`` is a boolean
        :class:`scipy.sparse.csr_matrix`.

    Raises
    ------
    FileNotFoundError
        The path does not exist.
    ValidationError
        The file is malformed, lacks required attributes, or contains
        pathological exon overlap.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"GTF not found: {path}")

    # accumulators — dict-of-dict for genes/tx (so we dedupe on ID), list of
    # dicts for the long-form tables.
    gene_rows: dict[str, dict[str, object]] = {}
    tx_rows: dict[str, dict[str, object]] = {}
    exon_rows: list[dict[str, object]] = []
    cds_rows: list[dict[str, object]] = []
    utr_rows: list[dict[str, object]] = []

    # exon_number is sometimes absent (FLAMES/bambu novel transcripts); we
    # fall back to a per-transcript running counter.
    exon_counter: dict[str, int] = defaultdict(int)

    for row in _iter_gtf(path):
        a = row.attrs

        if row.feature in _FEAT_GENE:
            gid = a.get("gene_id")
            if gid is None:
                raise ValidationError(
                    f"gene feature missing 'gene_id' attribute: {row.raw[:120]!r}"
                )
            # Keep the first occurrence; later "gene" rows for the same id
            # are duplicates (rare but seen in some GTFs).
            gene_rows.setdefault(
                gid,
                {
                    "chrom": row.chrom,
                    "start": row.start,
                    "end": row.end,
                    "strand": row.strand,
                    "biotype": a.get("gene_biotype", a.get("gene_type", "")),
                    "name": a.get("gene_name", ""),
                },
            )

        elif row.feature in _FEAT_TX:
            tid = a.get("transcript_id")
            gid = a.get("gene_id")
            if tid is None or gid is None:
                raise ValidationError(
                    f"transcript feature missing 'transcript_id' or "
                    f"'gene_id': {row.raw[:120]!r}"
                )
            tx_rows.setdefault(
                tid,
                {
                    "gene_id": gid,
                    "chrom": row.chrom,
                    "start": row.start,
                    "end": row.end,
                    "strand": row.strand,
                    "biotype": a.get(
                        "transcript_biotype", a.get("transcript_type", "")
                    ),
                    "length": row.end - row.start + 1,
                    "name": a.get("transcript_name", ""),
                    "novel": tid.startswith("BambuTx"),
                    "id_base": tid.split(".", 1)[0],
                    "support_level": a.get("transcript_support_level", ""),
                },
            )

        elif row.feature in _FEAT_EXON:
            tid = a.get("transcript_id")
            if tid is None:
                raise ValidationError(
                    f"exon feature missing 'transcript_id': {row.raw[:120]!r}"
                )
            exon_number = a.get("exon_number")
            if exon_number is None:
                exon_counter[tid] += 1
                exon_number_val = exon_counter[tid]
            else:
                exon_number_val = int(exon_number)
            exon_rows.append(
                {
                    "tx_id": tid,
                    "exon_number": exon_number_val,
                    "chrom": row.chrom,
                    "start": row.start,
                    "end": row.end,
                    "strand": row.strand,
                }
            )

        elif row.feature in _FEAT_CDS:
            tid = a.get("transcript_id")
            if tid is None:
                raise ValidationError(
                    f"CDS feature missing 'transcript_id': {row.raw[:120]!r}"
                )
            cds_rows.append(
                {
                    "tx_id": tid,
                    "chrom": row.chrom,
                    "start": row.start,
                    "end": row.end,
                    "strand": row.strand,
                    "frame": row.frame,
                }
            )

        elif row.feature in _FEAT_5UTR:
            tid = a.get("transcript_id")
            if tid is None:
                raise ValidationError(
                    f"5'UTR feature missing 'transcript_id': {row.raw[:120]!r}"
                )
            utr_rows.append(
                {
                    "tx_id": tid,
                    "side": "5p",
                    "chrom": row.chrom,
                    "start": row.start,
                    "end": row.end,
                }
            )

        elif row.feature in _FEAT_3UTR:
            tid = a.get("transcript_id")
            if tid is None:
                raise ValidationError(
                    f"3'UTR feature missing 'transcript_id': {row.raw[:120]!r}"
                )
            utr_rows.append(
                {
                    "tx_id": tid,
                    "side": "3p",
                    "chrom": row.chrom,
                    "start": row.start,
                    "end": row.end,
                }
            )
        # other feature types ignored

    if not tx_rows:
        raise ValidationError(f"GTF {path} contains no transcript rows.")
    if not exon_rows:
        raise ValidationError(f"GTF {path} contains no exon rows.")

    transcripts = pd.DataFrame.from_dict(tx_rows, orient="index")

    # Some GTFs (e.g. FLAMES filtered output) lack explicit "gene" rows.
    # Derive them from transcripts where missing.
    derived_genes_needed = set(transcripts["gene_id"]) - set(gene_rows)
    if derived_genes_needed:
        for gid, grp in transcripts.loc[
            transcripts["gene_id"].isin(derived_genes_needed)
        ].groupby("gene_id"):
            gene_rows[gid] = {
                "chrom": grp["chrom"].iloc[0],
                "start": int(grp["start"].min()),
                "end": int(grp["end"].max()),
                "strand": grp["strand"].iloc[0],
                "biotype": "",
                "name": "",
            }
    genes = pd.DataFrame.from_dict(gene_rows, orient="index")

    exons = pd.DataFrame(exon_rows)
    cds = pd.DataFrame(cds_rows) if cds_rows else None
    utr = pd.DataFrame(utr_rows) if utr_rows else None

    junctions, tx2junctions = _build_junctions(transcripts, exons)

    return {
        "genes": genes,
        "transcripts": transcripts,
        "exons": exons,
        "cds": cds,
        "utr": utr,
        "junctions": junctions,
        "tx2junctions": tx2junctions,
    }


# ---------------------------------------------------------------------------
# Junction derivation
# ---------------------------------------------------------------------------


def _build_junctions(
    transcripts: pd.DataFrame,
    exons: pd.DataFrame,
) -> tuple[pd.DataFrame, sp.csr_matrix]:
    """Derive a deduplicated junctions table and the tx → junctions sparse map.

    A junction is the intron between two adjacent exons of the same
    transcript. Junction IDs use 1-based inclusive intronic coordinates:
    ``chrom:intron_start-intron_end:strand``. Multiple transcripts using
    the same intronic coordinates collapse to the same junction.
    """
    tx_to_gene = dict(transcripts["gene_id"].items())
    # We can't use a defaultdict here because we want to detect dups.
    junction_rows: dict[str, dict[str, object]] = {}
    tx_to_junctions: dict[str, list[str]] = defaultdict(list)

    # Sort exons once: by tx_id, then by start. We iterate per-transcript
    # contiguous blocks.
    exons_sorted = exons.sort_values(
        ["tx_id", "start"], kind="stable"
    ).reset_index(drop=True)

    # Group indices per tx_id.
    tx_id_arr = exons_sorted["tx_id"].to_numpy()
    starts = exons_sorted["start"].to_numpy()
    ends = exons_sorted["end"].to_numpy()
    chroms = exons_sorted["chrom"].to_numpy()
    strands = exons_sorted["strand"].to_numpy()

    # Find contiguous runs for each tx_id.
    n = len(exons_sorted)
    if n == 0:
        return _empty_junctions(transcripts)

    # Indices where tx_id changes.
    run_starts: list[int] = [0]
    for i in range(1, n):
        if tx_id_arr[i] != tx_id_arr[i - 1]:
            run_starts.append(i)
    run_starts.append(n)

    for k in range(len(run_starts) - 1):
        i0 = run_starts[k]
        i1 = run_starts[k + 1]
        if i1 - i0 < 2:
            continue  # single-exon transcript: no junctions

        tid = tx_id_arr[i0]
        if tid not in tx_to_gene:
            # exon for a transcript we never saw as a "transcript" row.
            # This is a malformed GTF; raise.
            raise ValidationError(
                f"exon references unknown transcript_id {tid!r} "
                f"(no transcript feature row)."
            )
        gid = tx_to_gene[tid]
        chrom = chroms[i0]
        strand = strands[i0]

        for j in range(i0, i1 - 1):
            intron_start = ends[j] + 1
            intron_end = starts[j + 1] - 1
            if intron_end < intron_start:
                raise ValidationError(
                    f"transcript {tid!r} has overlapping or non-sorted "
                    f"adjacent exons (rows {j}, {j+1}); cannot form a "
                    f"valid junction (intron start {intron_start} > end "
                    f"{intron_end})."
                )
            jid = f"{chrom}:{intron_start}-{intron_end}:{strand}"
            if jid not in junction_rows:
                # Strand-aware donor/acceptor:
                # + strand: donor = intron_start (3' end of upstream exon + 1)
                #           acceptor = intron_end (5' end of downstream exon - 1)
                # - strand: donor is at intron_end, acceptor at intron_start
                if strand == "+":
                    donor, acceptor = intron_start, intron_end
                elif strand == "-":
                    donor, acceptor = intron_end, intron_start
                else:
                    donor, acceptor = intron_start, intron_end
                junction_rows[jid] = {
                    "chrom": chrom,
                    "start": int(intron_start),
                    "end": int(intron_end),
                    "strand": strand,
                    "motif": "unknown",  # needs FASTA to compute
                    "canonical": False,
                    "novel": False,
                    "gene_id": gid,
                    "gene_ids_all": gid,
                    "donor_site": int(donor),
                    "acceptor_site": int(acceptor),
                }
            else:
                existing = junction_rows[jid]["gene_ids_all"]
                if gid not in str(existing).split("|"):
                    junction_rows[jid]["gene_ids_all"] = f"{existing}|{gid}"
            tx_to_junctions[tid].append(jid)

    junctions = pd.DataFrame.from_dict(junction_rows, orient="index")

    # Build tx2junctions sparse boolean.
    tx_index = {t: i for i, t in enumerate(transcripts.index)}
    j_index = {j: i for i, j in enumerate(junctions.index)}

    rows: list[int] = []
    cols: list[int] = []
    for tid, jids in tx_to_junctions.items():
        ti = tx_index[tid]
        for jid in jids:
            rows.append(ti)
            cols.append(j_index[jid])
    data = np.ones(len(rows), dtype=bool)
    tx2junctions = sp.csr_matrix(
        (data, (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
        shape=(len(transcripts), len(junctions)),
        dtype=bool,
    )
    return junctions, tx2junctions


def _empty_junctions(
    transcripts: pd.DataFrame,
) -> tuple[pd.DataFrame, sp.csr_matrix]:
    """Return empty junctions table + zero-column sparse map.

    Used when the catalog contains only single-exon transcripts.
    """
    junctions = pd.DataFrame(
        columns=[
            "chrom",
            "start",
            "end",
            "strand",
            "motif",
            "canonical",
            "novel",
            "gene_id",
            "gene_ids_all",
            "donor_site",
            "acceptor_site",
        ]
    )
    tx2junctions = sp.csr_matrix((len(transcripts), 0), dtype=bool)
    return junctions, tx2junctions
