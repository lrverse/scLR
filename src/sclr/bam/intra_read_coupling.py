"""Within-molecule (intra-read) splicing-event coupling from a long-read BAM.

For each gene with ≥ 2 alternative-splicing events in
``ldata.catalog.events``, this analyzer walks the BAM and asks
**"on the same mRNA molecule, are event A and event B co-spliced?"**
—— a question short-read scRNA-seq cannot answer because a short
read cannot span multiple events of the same gene.

This is **complementary**, not identical, to
:func:`sclr.tl.coordinated_splicing` (cross-cell coupling):

  - ``tl.coordinated_splicing``  : across cells, do features co-vary?
                                   (population / regulatory coupling)
  - ``bam.intra_read_coupling`` : within a single molecule, are events
                                   co-spliced? (mechanistic / cis coupling)

The two CAN disagree — e.g. two events that are uncorrelated within
molecules but co-expressed across cells (because the same splicing
factor controls overall abundance) get a positive ``tl.coordinated_*``
score but a phi ≈ 0 from this function.

Algorithm
---------
1. Restrict to genes with ≥ ``min_events_per_gene`` events.
2. Walk the BAM(s) on each gene's locus. Per ``(cell, UMI)`` keep the
   first representative read (one molecule, one observation).
3. Each read yields a per-event status vector:

     - ``+1`` = inclusion (has ≥ 1 of the event's inclusion junctions
                in its CIGAR-N intron set; for RI: alignment covers the
                intronic range with no CIGAR-N gap inside)
     - ``0``  = exclusion (has the event's exclusion junction in its
                intron set)
     - ``-1`` = not observable (the read does not span the diagnostic
                region for this event)
     - ``-2`` = conflicting evidence (read has BOTH inclusion and
                exclusion junctions for the same event; rare, dropped
                from the per-pair test like an NA)

4. Per event pair (i, j) within a gene: take molecules where both
   events are observable (status ∈ {0, +1}), build a 2×2 contingency
   table, run Fisher's exact (or chi²) and compute the Matthews
   correlation (``phi``), log-odds-ratio, and (optionally) the
   mutual information.
5. BH-FDR across all tested pairs.

The output table sits at ``ldata.uns[key_added]`` (LongData-level uns
— the result combines BAM-level read evidence with the catalog,
neither of which is one of the seven modalities) with the addon
§2.7 payload contract.

Sicelore-2 BAMs
---------------
Sicelore-2 outputs use ``BC`` / ``U8`` tags rather than 10x's
``CB`` / ``UB``. Pass ``cb_tag="BC", ub_tag="U8"`` explicitly when
the BAM was produced by sicelore-2 ``umifound.bam`` step.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Literal, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact

from sclr._stats._testing import bh_fdr
from sclr.bam._resolve import resolve_bam_context
from sclr.bam._bc import build_bam_bc_to_cell_from_obs
from sclr.bam._resolve import resolve_bam_slices
from sclr.bam._io import open_bam
from sclr.bam._pysam import require_pysam
from sclr.bam._blocks import aligned_blocks
from sclr.bam.junction import _iter_introns
from lrdata import LongData


__all__ = ["intra_read_coupling"]


# Per-event status codes (int8) — packed into a single matrix for speed.
_STATUS_NA = np.int8(-1)
_STATUS_CONFLICT = np.int8(-2)
_STATUS_EXCL = np.int8(0)
_STATUS_INCL = np.int8(1)


def intra_read_coupling(
    ldata: LongData,
    *,
    sample_col: str = "sample_name",
    genes: Optional[Sequence[str]] = None,
    event_types: Optional[Sequence[str]] = None,
    min_events_per_gene: int = 2,
    min_reads_per_pair: int = 20,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    min_intron_size: int = 30,
    method: Literal["fisher", "chi2"] = "fisher",
    compute_mi: bool = True,
    key_added: str = "intra_read_coupling",
    write: bool = True,
) -> pd.DataFrame:
    """Walk the BAM and quantify within-molecule event coupling per gene.

    Parameters
    ----------
    sample_col
        Column in ``ldata.obs`` naming which BAM each cell came from.
        Resolved against ``ldata.bams``; the default suits a
        single-sample container.
    ldata
        :class:`LongData` with a :class:`TranscriptCatalog` whose
        ``events`` table is populated (call
        :meth:`TranscriptCatalog.detect_events` first).
    genes
        Optional subset of gene IDs to test. ``None`` (default) tests
        every gene with ≥ ``min_events_per_gene`` events.
    event_types
        Optional event-type filter (e.g. ``["SE", "A5SS", "A3SS"]``).
        ``None`` keeps all seven SUPPA2 types.
    min_events_per_gene
        Skip genes with fewer than this many events after filtering.
        Default 2 (a pair needs ≥ 2 events).
    min_reads_per_pair
        Drop event-pair tests with fewer than this many co-observable
        molecules (both events status ∈ {0, +1}). Default 20.
    cb_tag, ub_tag
        BAM tags for cell barcode and UMI. 10x default ``CB`` / ``UB``;
        sicelore-2 uses ``BC`` / ``U8``.
    min_mapq
        Skip reads below this MAPQ.
    min_intron_size
        CIGAR-N segments below this length are not treated as introns
        (matches :func:`sclr.bam.derive_junction_matrix`).
    method
        Significance test on the 2×2 contingency table.
        ``"fisher"`` (default) — Fisher's exact (small-n safe).
        ``"chi2"`` — Pearson χ²  (faster when most pairs have large n).
    compute_mi
        When True, also compute the mutual information
        (NaN-safe, in bits) per pair.
    key_added
        Where the result lands: ``ldata.uns[key_added]``.
    write
        When True (default), attach the payload to ``ldata.uns``;
        always returns the DataFrame.

    Returns
    -------
    pandas.DataFrame
        Long-form, indexed by ``(gene_id, event_i, event_j)`` with columns
        ``n_observed``, ``n_11``, ``n_10``, ``n_01``, ``n_00``,
        ``odds_ratio``, ``log_odds_ratio``, ``phi``,
        ``mutual_information`` (when ``compute_mi=True``), ``p_value``,
        ``p_adj``, ``event_i_type``, ``event_j_type``. ``event_i`` <
        ``event_j`` lexicographically so each pair appears once.

    Raises
    ------
    ValueError
        No catalog attached, or catalog has no events table.
    ValueError
        ``min_events_per_gene`` < 2, ``min_reads_per_pair`` < 1, or
        unsupported ``method``.
    """
    if min_events_per_gene < 2:
        raise ValueError(
            f"intra_read_coupling: min_events_per_gene={min_events_per_gene}; "
            "must be ≥ 2 (need at least 2 events per gene to form a pair)."
        )
    if min_reads_per_pair < 1:
        raise ValueError(
            f"intra_read_coupling: min_reads_per_pair={min_reads_per_pair}; "
            "must be ≥ 1."
        )
    if method not in {"fisher", "chi2"}:
        raise ValueError(
            f"intra_read_coupling: method={method!r}; "
            f"expected 'fisher' or 'chi2'."
        )

    require_pysam()
    if not (ldata.catalog is not None):
        raise ValueError(
            "intra_read_coupling: ldata has no catalog. Build one with "
            "`TranscriptCatalog.from_gtf(...)` and assign to `ldata.catalog`."
        )
    cat = ldata.catalog
    if cat.events is None or len(cat.events) == 0:
        raise ValueError(
            "intra_read_coupling: catalog has no events. Call "
            "`ldata.catalog.detect_events()` first."
        )

    # 1. Per-gene event tables --------------------------------------------
    events_df = cat.events.copy()
    if event_types is not None:
        ev_set = set(event_types)
        events_df = events_df[events_df["event_type"].isin(ev_set)]
    events_by_gene: dict[str, pd.DataFrame] = {
        str(g): sub for g, sub in events_df.groupby("gene_id")
        if len(sub) >= min_events_per_gene
    }
    if genes is not None:
        wanted = {str(g) for g in genes}
        events_by_gene = {
            g: sub for g, sub in events_by_gene.items() if g in wanted
        }
        missing = wanted - set(events_by_gene)
        if missing:
            # Loud: user asked for genes that don't qualify; surface that.
            sample = sorted(missing)[:3]
            raise ValueError(
                f"intra_read_coupling: {len(missing)} requested gene(s) "
                f"have < {min_events_per_gene} events or are not in the "
                f"catalog (e.g. {sample!r})."
            )

    if not events_by_gene:
        empty = _empty_results_df(compute_mi=compute_mi)
        if write:
            _write_payload(
                ldata, empty, key_added, params=_make_params(
                    genes=genes, event_types=event_types,
                    min_events_per_gene=min_events_per_gene,
                    min_reads_per_pair=min_reads_per_pair,
                    cb_tag=cb_tag, ub_tag=ub_tag,
                    min_mapq=min_mapq, min_intron_size=min_intron_size,
                    method=method, compute_mi=compute_mi,
                ),
                n_genes_tested=0, n_pairs_tested=0,
            )
        return empty

    # 2. Catalog junction coord lookup ------------------------------------
    # Per (chrom, start_1b, end_1b) → catalog junction_id (string)
    # (We rely on the catalog's canonical 1-based-intronic-inclusive
    # convention — not user-supplied junction modality var_names — so
    # this layer never depends on whether the user ran
    # `derive_junction_matrix` first.)
    jct = cat.junctions
    coord_to_jid: dict[tuple[str, int, int], str] = {
        (str(c), int(s), int(e)): str(jid)
        for jid, c, s, e in zip(
            jct.index.astype(str), jct["chrom"], jct["start"], jct["end"],
        )
    }

    # 3. Walk BAM(s) ------------------------------------------------------
    ctx = resolve_bam_context(ldata, sample_col=sample_col)

    # Per-gene aggregation: list of per-molecule event-status vectors
    # (np.int8 arrays of length len(events_sub)).
    per_gene_status: dict[str, list[np.ndarray]] = defaultdict(list)
    metrics: dict[str, int] = defaultdict(int)

    for bam_path in ctx.paths:
        with open_bam(bam_path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            chrom_user_set = {
                str(cat.genes.loc[g, "chrom"]) for g in events_by_gene
            }
            chrom_map = bh.chrom_map(chrom_user_set)
            _walk_one_bam(
                bh=bh,
                events_by_gene=events_by_gene,
                catalog_genes=cat.genes,
                coord_to_jid=coord_to_jid,
                chrom_map=chrom_map,
                bam_bc_to_cell=ctx.bam_bc_to_cell,
                min_mapq=min_mapq,
                min_intron_size=min_intron_size,
                per_gene_status=per_gene_status,
                metrics=metrics,
            )

    # 4. Per-pair tests ---------------------------------------------------
    rows: list[dict] = []
    for gene_id, events_sub in events_by_gene.items():
        statuses = per_gene_status.get(gene_id, [])
        if not statuses:
            continue
        # (n_molecules, n_events) int8 matrix
        M = np.vstack(statuses) if statuses else np.zeros(
            (0, len(events_sub)), dtype=np.int8
        )
        n_events = M.shape[1]
        event_ids = list(events_sub.index.astype(str))
        event_types_arr = list(events_sub["event_type"].astype(str))
        for i in range(n_events - 1):
            col_i = M[:, i]
            for j in range(i + 1, n_events):
                col_j = M[:, j]
                # Observable on BOTH: status ∈ {0, 1} for both
                mask = ((col_i == _STATUS_INCL) | (col_i == _STATUS_EXCL)) & \
                       ((col_j == _STATUS_INCL) | (col_j == _STATUS_EXCL))
                if mask.sum() < min_reads_per_pair:
                    continue
                a = col_i[mask] == _STATUS_INCL
                b = col_j[mask] == _STATUS_INCL
                n_11 = int(np.sum(a & b))
                n_10 = int(np.sum(a & ~b))
                n_01 = int(np.sum(~a & b))
                n_00 = int(np.sum(~a & ~b))
                n_total = n_11 + n_10 + n_01 + n_00
                stats = _pair_stats(
                    n_11=n_11, n_10=n_10, n_01=n_01, n_00=n_00,
                    method=method, compute_mi=compute_mi,
                )
                row = {
                    "gene_id": gene_id,
                    "event_i": event_ids[i],
                    "event_j": event_ids[j],
                    "event_i_type": event_types_arr[i],
                    "event_j_type": event_types_arr[j],
                    "n_observed": n_total,
                    "n_11": n_11, "n_10": n_10,
                    "n_01": n_01, "n_00": n_00,
                    **stats,
                }
                rows.append(row)

    if rows:
        df = pd.DataFrame(rows)
        df["p_adj"] = bh_fdr(df["p_value"].to_numpy())
        df = df.set_index(["gene_id", "event_i", "event_j"])
        col_order = [
            "event_i_type", "event_j_type",
            "n_observed", "n_11", "n_10", "n_01", "n_00",
            "odds_ratio", "log_odds_ratio", "phi",
        ]
        if compute_mi:
            col_order.append("mutual_information")
        col_order.extend(["p_value", "p_adj"])
        df = df[col_order]
    else:
        df = _empty_results_df(compute_mi=compute_mi)

    n_genes_tested = int(len({g for g, _, _ in df.index})) if len(df) else 0
    n_pairs_tested = int(len(df))

    if write:
        _write_payload(
            ldata, df, key_added,
            params=_make_params(
                genes=genes, event_types=event_types,
                min_events_per_gene=min_events_per_gene,
                min_reads_per_pair=min_reads_per_pair,
                cb_tag=cb_tag, ub_tag=ub_tag,
                min_mapq=min_mapq, min_intron_size=min_intron_size,
                method=method, compute_mi=compute_mi,
            ),
            n_genes_tested=n_genes_tested,
            n_pairs_tested=n_pairs_tested,
            metrics=dict(metrics),
        )

    return df


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _walk_one_bam(
    *,
    bh,
    events_by_gene: dict[str, pd.DataFrame],
    catalog_genes: pd.DataFrame,
    coord_to_jid: dict[tuple[str, int, int], str],
    chrom_map: dict[str, "str | None"],
    bam_bc_to_cell: dict[str, str],
    min_mapq: int,
    min_intron_size: int,
    per_gene_status: dict[str, list[np.ndarray]],
    metrics: dict[str, int],
) -> None:
    """For each gene, fetch reads on its locus and emit per-molecule
    event-status vectors into ``per_gene_status[gene_id]``."""
    af = bh.af
    cb_tag = bh.cb_tag
    ub_tag = bh.ub_tag

    for gene_id, events_sub in events_by_gene.items():
        gene_row = catalog_genes.loc[gene_id]
        chrom_user = str(gene_row["chrom"])
        bam_chrom = chrom_map.get(chrom_user)
        if bam_chrom is None:
            metrics[f"gene_chrom_unmapped:{chrom_user}"] += 1
            continue

        gene_start_1b = int(gene_row["start"])
        gene_end_1b = int(gene_row["end"])
        # GTF 1-based inclusive → pysam 0-based half-open
        fetch_start = max(0, gene_start_1b - 1)
        fetch_end = gene_end_1b

        # Per-event diagnostics (computed once per gene)
        event_specs = _build_event_specs(events_sub, chrom_user, coord_to_jid)

        seen_umi: set[tuple[str, str]] = set()
        for read in af.fetch(bam_chrom, fetch_start, fetch_end):
            if read.is_unmapped or read.is_secondary or read.is_supplementary:
                continue
            if read.mapping_quality < min_mapq:
                continue
            try:
                bc_raw = read.get_tag(cb_tag)
            except KeyError:
                continue
            cell = bam_bc_to_cell.get(bc_raw)
            if cell is None:
                continue
            try:
                umi = read.get_tag(ub_tag)
            except KeyError:
                umi = ""
            if umi:
                key = (cell, umi)
                if key in seen_umi:
                    metrics["reads_pcr_dup"] += 1
                    continue
                seen_umi.add(key)
            metrics["reads_kept"] += 1

            # Extract read's intron set (1-based intronic inclusive)
            read_introns_1b: set[tuple[int, int]] = set()
            for s_0b, e_0b_excl, _strand in _iter_introns(
                read, min_intron_size,
            ):
                # 0-based half-open → 1-based intronic inclusive
                read_introns_1b.add((s_0b + 1, e_0b_excl))

            # Read's aligned blocks (for the RI continuous-coverage test),
            # split on the same N threshold _iter_introns used above.
            blocks = aligned_blocks(read, min_intron_size=min_intron_size)

            # Score each event
            status_vec = np.full(len(event_specs), _STATUS_NA, dtype=np.int8)
            for k, spec in enumerate(event_specs):
                status_vec[k] = _score_event(spec, read_introns_1b, blocks)

            per_gene_status[gene_id].append(status_vec)


def _build_event_specs(
    events_sub: pd.DataFrame,
    chrom_user: str,
    coord_to_jid: dict[tuple[str, int, int], str],
) -> list[dict]:
    """Per-event diagnostic spec: intron-coord sets for inclusion / exclusion
    + (for RI) the intronic range to test continuous coverage."""
    # Reverse lookup: jid -> (chrom, start_1b, end_1b)
    jid_to_coord_local: dict[str, tuple[int, int]] = {}
    for (c, s, e), jid in coord_to_jid.items():
        if c == chrom_user:
            jid_to_coord_local[jid] = (s, e)

    specs: list[dict] = []
    for event_id, row in events_sub.iterrows():
        event_type = str(row["event_type"])
        incl_coords: set[tuple[int, int]] = set()
        excl_coords: set[tuple[int, int]] = set()
        for jid in row.get("inclusion_junctions", []) or []:
            coord = jid_to_coord_local.get(str(jid))
            if coord is not None:
                incl_coords.add(coord)
        for jid in row.get("exclusion_junctions", []) or []:
            coord = jid_to_coord_local.get(str(jid))
            if coord is not None:
                excl_coords.add(coord)

        ri_intron_range: "tuple[int, int] | None" = None
        if event_type == "RI":
            ri_intron_range = _parse_alt_region(
                str(row.get("alt_region", "")), str(event_id)
            )

        specs.append({
            "event_id": str(event_id),
            "type": event_type,
            "incl_coords": incl_coords,
            "excl_coords": excl_coords,
            "ri_intron_range": ri_intron_range,
        })
    return specs


_ALT_REGION = re.compile(r":(\d+)-(\d+)\s*$")


def _parse_alt_region(s: str, event_id: str) -> tuple[int, int]:
    """Parse an RI event's ``alt_region`` ('chrom:start-end') → 1-based bounds.

    Raises rather than returning a sentinel: without the retained-intron
    bounds every read scores as non-retained, and that reads as a real
    biological result ("this intron is never retained") instead of as the
    parse failure it is. ``detect_events`` always writes this field, so an
    unusable value means the events table is corrupt.
    """
    m = _ALT_REGION.search(s)
    if m is None:
        raise ValueError(
            f"intra_read_coupling: RI event {event_id!r} has an unusable "
            f"alt_region {s!r}; expected 'chrom:start-end'. Re-run "
            "catalog.detect_events() to rebuild the events table."
        )
    return int(m.group(1)), int(m.group(2))


def _score_event(
    spec: dict,
    read_introns_1b: set[tuple[int, int]],
    blocks: list[tuple[int, int]],
) -> "np.int8":
    """Per-event diagnosis for one molecule.

    Returns one of ``_STATUS_INCL`` / ``_STATUS_EXCL`` / ``_STATUS_NA``
    / ``_STATUS_CONFLICT``.
    """
    event_type = spec["type"]

    # RI: inclusion = read covers intron continuously; exclusion = read
    # has the intron-spanning junction.
    if event_type == "RI":
        excl_hit = bool(spec["excl_coords"] & read_introns_1b)
        a_1b, b_1b = spec["ri_intron_range"]
        # Retention needs one aligned block spanning the whole intron, i.e.
        # no CIGAR-N gap inside it. pysam blocks are 0-based half-open.
        range_a_0b = a_1b - 1
        range_b_0b = b_1b
        incl_hit = any(
            blk_start <= range_a_0b and blk_end >= range_b_0b
            for blk_start, blk_end in blocks
        )
        if incl_hit and excl_hit:
            return _STATUS_CONFLICT
        if incl_hit:
            return _STATUS_INCL
        if excl_hit:
            return _STATUS_EXCL
        return _STATUS_NA

    # SE / A5SS / A3SS / MX / AF / AL: inclusion vs exclusion is junction
    # presence vs presence — both sets are non-empty.
    has_incl = bool(spec["incl_coords"] & read_introns_1b)
    has_excl = bool(spec["excl_coords"] & read_introns_1b)
    if has_incl and has_excl:
        return _STATUS_CONFLICT
    if has_incl:
        return _STATUS_INCL
    if has_excl:
        return _STATUS_EXCL
    return _STATUS_NA


def _pair_stats(
    *,
    n_11: int, n_10: int, n_01: int, n_00: int,
    method: str,
    compute_mi: bool,
) -> dict:
    """Compute OR + phi + p-value + (optional) MI for a 2×2 table."""
    # Odds ratio (with Haldane–Anscombe 0.5 correction when any cell is 0)
    if min(n_11, n_10, n_01, n_00) == 0:
        a = n_11 + 0.5
        b = n_10 + 0.5
        c = n_01 + 0.5
        d = n_00 + 0.5
    else:
        a, b, c, d = n_11, n_10, n_01, n_00
    odds_ratio = (a * d) / (b * c) if (b * c) > 0 else float("inf")
    log_or = math.log(odds_ratio) if odds_ratio > 0 and math.isfinite(odds_ratio) else float("nan")

    # Matthews correlation (phi) — defined on raw counts, NaN if a margin is 0
    denom_sq = (
        (n_11 + n_10) * (n_01 + n_00) * (n_11 + n_01) * (n_10 + n_00)
    )
    if denom_sq <= 0:
        phi = float("nan")
    else:
        phi = (n_11 * n_00 - n_10 * n_01) / math.sqrt(denom_sq)

    # p-value
    table = [[n_11, n_10], [n_01, n_00]]
    if method == "fisher":
        # scipy's fisher_exact returns (odds_ratio, p_value); we already
        # computed our own OR (with Haldane–Anscombe correction) and
        # only want the p here.
        _, p = fisher_exact(table, alternative="two-sided")
    else:  # chi2
        # When a margin is 0, chi² is undefined.
        if min(n_11 + n_10, n_01 + n_00, n_11 + n_01, n_10 + n_00) == 0:
            p = float("nan")
        else:
            _, p, _, _ = chi2_contingency(table, correction=False)

    out = {
        "odds_ratio": float(odds_ratio),
        "log_odds_ratio": float(log_or),
        "phi": float(phi),
        "p_value": float(p),
    }
    if compute_mi:
        out["mutual_information"] = _mutual_information_bits(
            n_11=n_11, n_10=n_10, n_01=n_01, n_00=n_00,
        )
    return out


def _mutual_information_bits(
    *, n_11: int, n_10: int, n_01: int, n_00: int,
) -> float:
    """Mutual information of the 2×2 table in bits (log base 2).

    NaN-safe: a 0 cell contributes 0 (limit of x log x as x → 0).
    """
    n = n_11 + n_10 + n_01 + n_00
    if n == 0:
        return float("nan")
    p11 = n_11 / n
    p10 = n_10 / n
    p01 = n_01 / n
    p00 = n_00 / n
    px1 = (n_11 + n_10) / n
    px0 = (n_01 + n_00) / n
    py1 = (n_11 + n_01) / n
    py0 = (n_10 + n_00) / n

    mi = 0.0
    for p_joint, p_x, p_y in (
        (p11, px1, py1),
        (p10, px1, py0),
        (p01, px0, py1),
        (p00, px0, py0),
    ):
        if p_joint <= 0 or p_x <= 0 or p_y <= 0:
            continue
        mi += p_joint * math.log2(p_joint / (p_x * p_y))
    return float(mi)


def _empty_results_df(*, compute_mi: bool) -> pd.DataFrame:
    cols = [
        "event_i_type", "event_j_type",
        "n_observed", "n_11", "n_10", "n_01", "n_00",
        "odds_ratio", "log_odds_ratio", "phi",
    ]
    if compute_mi:
        cols.append("mutual_information")
    cols.extend(["p_value", "p_adj"])
    df = pd.DataFrame(columns=cols)
    df.index = pd.MultiIndex.from_tuples(
        [], names=["gene_id", "event_i", "event_j"],
    )
    return df


def _make_params(**kwargs) -> dict:
    """Build the payload params dict, stringifying paths for h5 portability."""
    return dict(kwargs)


def _write_payload(
    ldata: LongData,
    df: pd.DataFrame,
    key_added: str,
    *,
    params: dict,
    n_genes_tested: int,
    n_pairs_tested: int,
    metrics: Optional[dict] = None,
) -> None:
    """Write addon §2.7 payload directly on LongData.uns.

    Notes
    -----
    We cannot call :func:`sclr._resolvers.write_uns_payload` here because
    that helper writes onto an AnnData modality, and the intra-read
    coupling result is a LongData-level artefact (it depends on the
    catalog + raw BAM, not on any single modality). Mirror its shape
    by hand.
    """

    n_sig = (
        int((df["p_adj"] < 0.05).sum())
        if "p_adj" in df.columns and len(df) > 0 else 0
    )
    summary = {
        "n_genes_tested": int(n_genes_tested),
        "n_pairs_tested": int(n_pairs_tested),
        "n_sig_at_fdr_0_05": n_sig,
    }
    if metrics:
        summary["metrics"] = dict(metrics)

    payload = {
        "params": dict(params),
        "source_modality": "<catalog+bam>",
        "feature_axis": "event_pair",
        "tables": {"results": df},
        "results": df,  # top-level convenience handle (addon §2.7)
        "summary": summary,
    }
    ldata.uns[key_added] = payload


def collect_read_event_matrix(
    *,
    ldata: LongData,
    gene_id: str,
    events: list[str],
    sample_col: str,
    payload_params: dict,
) -> tuple[np.ndarray, list[str]]:
    """Per-molecule inclusion/exclusion vector for one gene's events.

    Walks the BAM(s) once over ``gene_id`` and scores every molecule
    against ``events`` with the same specs and filters
    :func:`intra_read_coupling` uses — it is the same measurement, kept
    here rather than in the plotting layer so the two cannot drift.
    :func:`sclr.pl.intra_read_coupling_heatmap` renders the result.

    Parameters
    ----------
    ldata
        Container with BAM provenance and a catalog whose ``events``
        table has been built — it raises if events are absent.
    gene_id
        Gene whose region is walked.
    events
        Event ids to score, and the column order of the result. Ids not
        in the catalog are dropped, so the returned ``event_ids`` may be
        shorter than what was asked for.
    sample_col
        Column in ``ldata.obs`` naming which BAM each cell came from,
        as in :func:`intra_read_coupling`.
    payload_params
        The ``params`` block of an :func:`intra_read_coupling` payload.
        Passing it is what keeps the heatmap's filters (``min_mapq``,
        ``min_intron_size``, the UMI tags) identical to the run that
        produced the coupling statistics.

    Returns
    -------
    (matrix, event_ids) : tuple
        ``matrix`` is ``(n_molecules, len(event_ids))`` encoded 1.0
        (inclusion), 0.0 (exclusion) or NaN (not observable, or the
        molecule supported both sides). ``event_ids`` gives the column
        order, matching the requested ``events``.
    """
    from sclr.bam.junction import _iter_introns

    cat = ldata.catalog
    if cat.events is None:
        raise ValueError(
            "intra_read_coupling_heatmap: catalog has no events table."
        )
    events_sub = cat.events.loc[cat.events.index.isin(events)]
    # Preserve the same event order as the heatmap (so columns match).
    events_sub = events_sub.reindex(events)

    coord_to_jid = {
        (str(c), int(s), int(e)): str(jid)
        for jid, c, s, e in zip(
            cat.junctions.index.astype(str),
            cat.junctions["chrom"], cat.junctions["start"], cat.junctions["end"],
        )
    }

    chrom_user = str(cat.genes.loc[gene_id, "chrom"])
    gene_start_1b = int(cat.genes.loc[gene_id, "start"])
    gene_end_1b = int(cat.genes.loc[gene_id, "end"])

    cb_tag = payload_params.get("cb_tag", "CB")
    ub_tag = payload_params.get("ub_tag", "UB")
    min_mapq = int(payload_params.get("min_mapq", 0))
    min_intron_size = int(payload_params.get("min_intron_size", 30))

    slices = resolve_bam_slices(ldata, sample_col=sample_col)
    rows: list[np.ndarray] = []
    for _slc in slices:
        bam_bc_to_cell = build_bam_bc_to_cell_from_obs(
            ldata.obs, cells=_slc.cells,
        )
        with open_bam(_slc.path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            bam_chrom = bh.chrom_map({chrom_user}).get(chrom_user)
            if bam_chrom is None:
                continue
            specs = _build_event_specs(events_sub, chrom_user, coord_to_jid)
            seen_umi: set[tuple[str, str]] = set()
            af = bh.af
            for read in af.fetch(
                bam_chrom, max(0, gene_start_1b - 1), gene_end_1b,
            ):
                if read.is_unmapped or read.is_secondary or read.is_supplementary:
                    continue
                if read.mapping_quality < min_mapq:
                    continue
                try:
                    bc_raw = read.get_tag(cb_tag)
                except KeyError:
                    continue
                cell = bam_bc_to_cell.get(bc_raw)
                if cell is None:
                    continue
                try:
                    umi = read.get_tag(ub_tag)
                except KeyError:
                    umi = ""
                if umi:
                    key = (cell, umi)
                    if key in seen_umi:
                        continue
                    seen_umi.add(key)

                read_introns_1b: set[tuple[int, int]] = set()
                for s_0b, e_0b_excl, _ in _iter_introns(read, min_intron_size):
                    read_introns_1b.add((s_0b + 1, e_0b_excl))
                blocks = aligned_blocks(read, min_intron_size=min_intron_size)

                vec = np.full(len(specs), np.nan, dtype=np.float64)
                for k, spec in enumerate(specs):
                    s = _score_event(spec, read_introns_1b, blocks)
                    if s == _STATUS_INCL:
                        vec[k] = 1.0
                    elif s == _STATUS_EXCL:
                        vec[k] = 0.0
                    # NA / CONFLICT → stays NaN
                if np.any(~np.isnan(vec)):
                    rows.append(vec)

    if not rows:
        return np.zeros((0, len(events)), dtype=np.float64), events
    return np.vstack(rows), events
