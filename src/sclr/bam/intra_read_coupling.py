"""Within-molecule coupling of splicing events from a long-read BAM.

For every pair of events of a gene, molecules observed on both sides fill a
2x2 inclusion table (Fisher or chi-square, phi, odds ratio, mutual
information; BH over pairs). ``null="within_cell"`` adds a permutation null
that shuffles one event's states among the molecules of the same cell, so
coupling that only reflects which cells make which isoform is not called.
Results land on ``ldata.uns[key_added]``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterator, Sequence
from functools import partial
from itertools import groupby
from operator import itemgetter
from typing import Literal

import numpy as np
import pandas as pd
from lrdata import LongData
from scipy.stats import chi2_contingency, fisher_exact

from sclr._resolvers import distinct_events
from sclr._stats._testing import bh_fdr
from sclr.bam._blocks import _iter_introns, aligned_blocks
from sclr.bam._io import check_read_strand, collapse_umis, iter_gene_reads
from sclr.bam._payload import write_pair_payload
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context

__all__ = ["intra_read_coupling"]

_STATUS_NA = np.int8(-1)
_STATUS_CONFLICT = np.int8(-2)
_STATUS_EXCL = np.int8(0)
_STATUS_INCL = np.int8(1)
_INDEX = ["gene_id", "event_i", "event_j"]
_WITHIN_COLS = ["n_cells_multi", "n_molecules_multi", "phi_within_cell", "p_value_within_cell", "p_adj_within_cell"]
# the payload params that define the per-molecule measurement
_MEASUREMENT_PARAMS = ("strand", "cb_tag", "ub_tag", "min_mapq", "min_intron_size")


def intra_read_coupling(  # noqa: PLR0913
    ldata: LongData,
    *,
    sample_col: str = "sample_name",
    genes: Sequence[str] | None = None,
    event_types: Sequence[str] | None = None,
    min_events_per_gene: int = 2,
    min_reads_per_pair: int = 20,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    min_intron_size: int = 30,
    method: Literal["fisher", "chi2"] = "fisher",
    compute_mi: bool = True,
    null: Literal["pooled", "within_cell"] = "pooled",
    n_permutations: int = 500,
    random_state: int | None = 0,
    strand: Literal["forward", "reverse"] | None = "forward",
    key_added: str = "intra_read_coupling",
    write: bool = True,
) -> pd.DataFrame:
    """Test every event pair of every gene for co-splicing on the same molecule.

    Events of a gene with the same inclusion and exclusion junctions are one
    measurement and enter once, as the first in catalog order.

    Parameters
    ----------
    ldata
        Container with BAM provenance and a catalog whose ``events`` table
        is built (:meth:`TranscriptCatalog.detect_events`).
    sample_col
        ``ldata.obs`` column naming the BAM each cell came from.
    genes
        Gene ids to test (default: every gene); an id not in the catalog
        raises.
    event_types
        Event types to keep (default: all).
    min_events_per_gene
        Genes with fewer events (one per junction set, after
        ``event_types``) are skipped.
    min_reads_per_pair
        Minimum molecules observed on both events of a pair.
    cb_tag, ub_tag, min_mapq
        BAM tags and MAPQ floor. Reads without a UMI are dropped, and one
        read per molecule enters: the one with the longest reference span.
    min_intron_size
        CIGAR-N skips shorter than this are not introns.
    method
        ``"fisher"`` (exact) or ``"chi2"`` on the 2x2 table.
    compute_mi
        Add the ``mutual_information`` column (bits).
    null
        ``"pooled"`` tests the pooled table only; ``"within_cell"`` adds
        ``phi_within_cell`` / ``p_value_within_cell`` / ``p_adj_within_cell``
        over the molecules of cells holding at least two co-observable
        molecules (``n_cells_multi``, ``n_molecules_multi``).
    n_permutations, random_state
        Draws and seed of the within-cell null.
    strand
        Orientation of the reads relative to their transcript: ``"forward"``
        keeps the reads aligned to the gene's strand (oriented long reads),
        ``"reverse"`` those on the opposite strand, ``None`` both
        (unoriented reads — an antisense gene's reads then read as
        including every retained intron they cover).
    key_added, write
        Write the payload to ``ldata.uns[key_added]``.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``(gene_id, event_i, event_j)`` with ``event_i_type``,
        ``event_j_type``, ``n_observed``, ``n_11``, ``n_10``, ``n_01``,
        ``n_00``, ``odds_ratio``, ``log_odds_ratio``, ``phi``,
        ``mutual_information``, ``p_value``, ``p_adj`` and the within-cell columns.
    """
    if min_events_per_gene < 2:
        msg = f"min_events_per_gene={min_events_per_gene}; must be >= 2"
        raise ValueError(msg)
    if min_reads_per_pair < 1:
        msg = f"min_reads_per_pair={min_reads_per_pair}; must be >= 1"
        raise ValueError(msg)
    if method not in ("fisher", "chi2"):
        msg = f"method={method!r}; expected 'fisher' or 'chi2'"
        raise ValueError(msg)
    if null not in ("pooled", "within_cell"):
        msg = f"null={null!r}; expected 'pooled' or 'within_cell'"
        raise ValueError(msg)
    if null == "within_cell" and n_permutations < 1:
        msg = f"n_permutations={n_permutations}; must be >= 1"
        raise ValueError(msg)
    check_read_strand(strand)
    require_pysam()
    events_by_gene = _events_by_gene(ldata.catalog, genes, event_types, min_events_per_gene)
    params = {
        "genes": genes, "event_types": event_types, "min_events_per_gene": min_events_per_gene,
        "min_reads_per_pair": min_reads_per_pair, "cb_tag": cb_tag, "ub_tag": ub_tag, "min_mapq": min_mapq,
        "min_intron_size": min_intron_size, "method": method, "compute_mi": compute_mi, "null": null,
        "n_permutations": n_permutations, "strand": strand,
    }

    rows: list[dict] = []
    metrics: dict[str, int] = defaultdict(int)
    if events_by_gene:
        ctx = resolve_bam_context(ldata, sample_col=sample_col)
        rng = np.random.default_rng(random_state)
        for gene_id, M, cells in _molecule_status(
            ctx, ldata.catalog, events_by_gene, strand=strand, cb_tag=cb_tag, ub_tag=ub_tag,
            min_mapq=min_mapq, min_intron_size=min_intron_size, metrics=metrics,
        ):
            events_sub = events_by_gene[gene_id]
            event_ids = list(events_sub.index.astype(str))
            types = list(events_sub["event_type"].astype(str))
            cell_codes = pd.factorize(np.asarray(cells, dtype=object))[0] if null == "within_cell" else None
            observable = (M == _STATUS_INCL) | (M == _STATUS_EXCL)
            for i in range(M.shape[1] - 1):
                for j in range(i + 1, M.shape[1]):
                    mask = observable[:, i] & observable[:, j]
                    if mask.sum() < min_reads_per_pair:
                        continue
                    a, b = M[mask, i] == _STATUS_INCL, M[mask, j] == _STATUS_INCL
                    n_11, n_10 = int(np.sum(a & b)), int(np.sum(a & ~b))
                    n_01, n_00 = int(np.sum(~a & b)), int(np.sum(~a & ~b))
                    stats = _pair_stats(n_11=n_11, n_10=n_10, n_01=n_01, n_00=n_00, method=method, compute_mi=compute_mi)
                    if null == "within_cell":
                        stats.update(_within_cell_null(
                            a=a, b=b, cells=cell_codes[mask], min_molecules=min_reads_per_pair,
                            n_permutations=n_permutations, rng=rng,
                        ))
                    rows.append({
                        "gene_id": gene_id, "event_i": event_ids[i], "event_j": event_ids[j],
                        "event_i_type": types[i], "event_j_type": types[j],
                        "n_observed": n_11 + n_10 + n_01 + n_00,
                        "n_11": n_11, "n_10": n_10, "n_01": n_01, "n_00": n_00, **stats,
                    })

    col_order = ["event_i_type", "event_j_type", "n_observed", "n_11", "n_10", "n_01", "n_00",
                 "odds_ratio", "log_odds_ratio", "phi", *(["mutual_information"] if compute_mi else []),
                 "p_value", "p_adj", *(_WITHIN_COLS if null == "within_cell" else [])]
    df = pd.DataFrame(rows)
    if rows:
        df["p_adj"] = bh_fdr(df["p_value"].to_numpy())
        if null == "within_cell":
            pw = df["p_value_within_cell"].to_numpy(dtype=float)
            adj = np.full(len(df), np.nan)
            ok = ~np.isnan(pw)
            if ok.any():
                adj[ok] = bh_fdr(pw[ok])
            df["p_adj_within_cell"] = adj
        df = df.set_index(_INDEX)
    else:
        df.index = pd.MultiIndex.from_tuples([], names=_INDEX)
    df = df.reindex(columns=col_order)

    if write:
        write_pair_payload(
            ldata, df, key_added, params=params,
            n_genes_tested=int(df.index.get_level_values("gene_id").nunique()),
            n_pairs_tested=len(df), metrics=dict(metrics),
        )
    return df


def collect_read_event_matrix(
    ldata: LongData,
    gene_id: str,
    events: Sequence[str],
    *,
    sample_col: str = "sample_name",
    payload_params: dict,
    return_cells: bool = False,
) -> tuple:
    """Per-molecule inclusion (1.0) / exclusion (0.0) / NaN matrix for one gene's events.

    The same measurement as :func:`intra_read_coupling`; molecules observable
    on no event are dropped.

    Parameters
    ----------
    ldata
        Container with BAM provenance and a catalog whose ``events`` table is built.
    gene_id
        The gene whose locus is walked.
    events
        Event ids forming the columns, in this order; an id absent from
        ``catalog.events`` raises.
    sample_col
        ``ldata.obs`` column naming the BAM each cell came from.
    payload_params
        ``params`` of an :func:`intra_read_coupling` payload; supplies the
        BAM tags, MAPQ floor, intron size floor and read strand, so the
        matrix is the measurement the test used. A missing key raises.
    return_cells
        Also return each row's cell.

    Returns
    -------
    (matrix, event_ids) or (matrix, event_ids, cells)
        ``cells`` (with ``return_cells``) gives each row's cell.
    """
    cat = ldata.catalog
    if cat is None:
        msg = "ldata has no catalog; assign TranscriptCatalog.from_gtf(...) to ldata.catalog"
        raise ValueError(msg)
    if cat.events is None:
        msg = "catalog has no events table; call ldata.catalog.detect_events() first"
        raise ValueError(msg)
    ids = [str(e) for e in events]
    unknown = [e for e in ids if e not in cat.events.index]
    if unknown:
        msg = f"{len(unknown)} event id(s) are not in catalog.events (e.g. {unknown[:3]!r})"
        raise ValueError(msg)
    p = payload_params
    missing = [k for k in _MEASUREMENT_PARAMS if k not in p]
    if missing:
        msg = f"payload_params lacks {missing!r}; pass the 'params' of an intra_read_coupling payload"
        raise ValueError(msg)
    found = list(_molecule_status(
        resolve_bam_context(ldata, sample_col=sample_col), cat, {gene_id: cat.events.loc[ids]},
        strand=p["strand"], cb_tag=p["cb_tag"], ub_tag=p["ub_tag"], min_mapq=int(p["min_mapq"]),
        min_intron_size=int(p["min_intron_size"]), metrics={},
    ))
    M, cells = (found[0][1], found[0][2]) if found else (np.zeros((0, len(ids)), dtype=np.int8), [])
    matrix = np.where(M == _STATUS_INCL, 1.0, np.where(M == _STATUS_EXCL, 0.0, np.nan))
    keep = ~np.all(np.isnan(matrix), axis=1)
    cells = [c for c, k in zip(cells, keep, strict=False) if k]
    return (matrix[keep], ids, cells) if return_cells else (matrix[keep], ids)


def _events_by_gene(catalog, genes, event_types, min_events_per_gene) -> dict[str, pd.DataFrame]:
    """``{gene_id: events}`` for the genes with enough events of the kept types."""
    if catalog is None:
        msg = "ldata has no catalog; assign TranscriptCatalog.from_gtf(...) to ldata.catalog"
        raise ValueError(msg)
    if catalog.events is None or len(catalog.events) == 0:
        msg = "catalog has no events; call ldata.catalog.detect_events() first"
        raise ValueError(msg)
    events = catalog.events
    if event_types is not None:
        events = events[events["event_type"].isin(set(event_types))]
    events = distinct_events(events)
    out = {str(g): sub for g, sub in events.groupby("gene_id") if len(sub) >= min_events_per_gene}
    if genes is not None:
        wanted = {str(g) for g in genes}
        unknown = wanted - set(catalog.genes.index.astype(str))
        if unknown:
            msg = f"{len(unknown)} requested gene(s) are not in the catalog (e.g. {sorted(unknown)[:3]!r})"
            raise ValueError(msg)
        out = {g: sub for g, sub in out.items() if g in wanted}
    return out


def _molecule_status(
    ctx, catalog, events_by_gene: dict[str, pd.DataFrame], *, strand,
    cb_tag: str, ub_tag: str, min_mapq: int, min_intron_size: int, metrics: dict[str, int],
) -> Iterator[tuple[str, np.ndarray, list[str]]]:
    """Yield, per gene with molecules, its ``(n_molecules, n_events)`` int8 status matrix and each molecule's cell."""
    junc = catalog.junctions
    jid_to_coord = dict(zip(junc.index.astype(str),
                            zip(junc["start"].astype(int).tolist(), junc["end"].astype(int).tolist(), strict=True),
                            strict=True))
    specs = {g: _build_event_specs(sub, jid_to_coord) for g, sub in events_by_gene.items()}
    reads = iter_gene_reads(ctx, catalog.genes.loc[list(events_by_gene)], strand=strand, cb_tag=cb_tag,
                            ub_tag=ub_tag, min_mapq=min_mapq, drop_no_umi=True, metrics=metrics)
    for gene_id, gene_reads in groupby(reads, key=itemgetter(0)):
        mols = collapse_umis(gene_reads, partial(_status_row, specs=specs[gene_id], min_intron_size=min_intron_size),
                             metrics=metrics)
        metrics["reads_kept"] = metrics.get("reads_kept", 0) + len(mols)
        yield gene_id, np.vstack([row for _c, _u, row in mols]), [cell for cell, _u, _row in mols]


def _status_row(read, *, specs: list[tuple], min_intron_size: int) -> np.ndarray:
    """One molecule's int8 status on each event of its gene."""
    introns = set(_iter_introns(read, min_intron_size))
    blocks = aligned_blocks(read, min_intron_size=min_intron_size)
    return np.array([_score_event(spec, introns, blocks) for spec in specs], dtype=np.int8)


def _within_cell_null(
    *,
    a: np.ndarray,
    b: np.ndarray,
    cells: np.ndarray,
    min_molecules: int,
    n_permutations: int,
    rng: np.random.Generator,
) -> dict:
    """Permutation null for one pair that shuffles ``b`` within cells.

    ``a`` / ``b`` are boolean inclusion states of the co-observable
    molecules and ``cells`` their integer cell codes. Molecules in cells
    holding a single co-observable molecule cannot move under the null
    and are dropped; phi is computed on the remainder, observed and under
    ``n_permutations`` within-cell shuffles of ``b``. The p-value is
    ``(1 + #{|phi_perm| >= |phi_obs|}) / (n_permutations + 1)``.
    """
    counts = np.bincount(cells)
    keep = counts[cells] >= 2
    n = int(keep.sum())
    out = {
        "n_cells_multi": int((counts >= 2).sum()),
        "n_molecules_multi": n,
        "phi_within_cell": float("nan"),
        "p_value_within_cell": float("nan"),
    }
    if n < min_molecules:
        return out
    order = np.argsort(cells[keep], kind="stable")
    a_s = a[keep][order]
    b_s = b[keep][order]
    c_s = cells[keep][order].astype(np.float64)

    def _phi(bb: np.ndarray) -> np.ndarray:
        # bb: (k, n) boolean; returns phi per row (NaN when a margin is 0)
        n11 = (a_s & bb).sum(axis=1)
        n10 = (a_s & ~bb).sum(axis=1)
        n01 = (~a_s & bb).sum(axis=1)
        n00 = (~a_s & ~bb).sum(axis=1)
        denom = (n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(denom > 0, (n11 * n00 - n10 * n01) / np.sqrt(denom.astype(float)), np.nan)

    phi_obs = float(_phi(b_s[None, :])[0])
    out["phi_within_cell"] = phi_obs
    if not np.isfinite(phi_obs):
        return out
    n_ge = 0
    chunk = max(1, min(n_permutations, 200_000 // max(n, 1)))
    done = 0
    while done < n_permutations:
        k = min(chunk, n_permutations - done)
        # a random key inside each cell's integer code keeps cells
        # contiguous under the sort and shuffles molecules within them
        keys = c_s[None, :] + rng.random((k, n))
        perm = np.argsort(keys, axis=1)
        phi_perm = _phi(b_s[perm])
        n_ge += int(np.sum(np.abs(phi_perm) >= abs(phi_obs) - 1e-12))
        done += k
    out["p_value_within_cell"] = (1 + n_ge) / (n_permutations + 1)
    return out


def _build_event_specs(events_sub: pd.DataFrame, jid_to_coord: dict[str, tuple[int, int]]) -> list[tuple]:
    """Per event: ``(type, inclusion coords, exclusion coords, RI intron range or None)``.

    An event naming a junction id the catalog does not hold raises: dropping
    it would quietly turn the event into a different measurement.
    """
    unknown = sorted({str(j) for js in (*events_sub["inclusion_junctions"], *events_sub["exclusion_junctions"])
                      for j in (js or []) if str(j) not in jid_to_coord})
    if unknown:
        msg = (f"{len(unknown)} junction id(s) named by catalog.events are not in catalog.junctions "
               f"(e.g. {unknown[:3]!r}); re-run catalog.detect_events()")
        raise ValueError(msg)
    specs = []
    for event_id, event_type, incl, excl in zip(
        events_sub.index, events_sub["event_type"].astype(str),
        events_sub["inclusion_junctions"], events_sub["exclusion_junctions"], strict=True,
    ):
        incl_coords = {jid_to_coord[str(j)] for j in (incl or [])}
        excl_coords = {jid_to_coord[str(j)] for j in (excl or [])}
        ri_range = None
        if event_type == "RI":
            ri_range = (int(events_sub.at[event_id, "alt_start"]), int(events_sub.at[event_id, "alt_end"]))
        specs.append((event_type, incl_coords, excl_coords, ri_range))
    return specs


def _score_event(spec: tuple, read_introns_1b: set[tuple[int, int]], blocks: list[tuple[int, int]]) -> np.int8:
    """Inclusion / exclusion / NA / conflict status of one molecule for one event."""
    event_type, incl_coords, excl_coords, ri_range = spec
    if event_type == "RI":
        # retention: one aligned block covers the whole intron (blocks are 0-based half-open)
        a_0b, b_0b = ri_range[0] - 1, ri_range[1]
        has_incl = any(bs <= a_0b and be >= b_0b for bs, be in blocks)
    else:
        has_incl = bool(incl_coords & read_introns_1b)
    has_excl = bool(excl_coords & read_introns_1b)
    if has_incl and has_excl:
        return _STATUS_CONFLICT
    if has_incl:
        return _STATUS_INCL
    if has_excl:
        return _STATUS_EXCL
    return _STATUS_NA


def _pair_stats(*, n_11: int, n_10: int, n_01: int, n_00: int, method: str, compute_mi: bool) -> dict:
    """Odds ratio (Haldane-Anscombe corrected when a cell is 0), phi, p-value and optional MI of a 2x2 table."""
    if min(n_11, n_10, n_01, n_00) == 0:
        a, b, c, d = n_11 + 0.5, n_10 + 0.5, n_01 + 0.5, n_00 + 0.5
    else:
        a, b, c, d = n_11, n_10, n_01, n_00
    odds_ratio = (a * d) / (b * c) if (b * c) > 0 else float("inf")
    log_or = math.log(odds_ratio) if odds_ratio > 0 and math.isfinite(odds_ratio) else float("nan")
    denom_sq = (n_11 + n_10) * (n_01 + n_00) * (n_11 + n_01) * (n_10 + n_00)
    phi = float("nan") if denom_sq <= 0 else (n_11 * n_00 - n_10 * n_01) / math.sqrt(denom_sq)
    table = [[n_11, n_10], [n_01, n_00]]
    if method == "fisher":
        _, p = fisher_exact(table, alternative="two-sided")
    elif min(n_11 + n_10, n_01 + n_00, n_11 + n_01, n_10 + n_00) == 0:
        p = float("nan")
    else:
        _, p, _, _ = chi2_contingency(table, correction=False)
    out = {"odds_ratio": float(odds_ratio), "log_odds_ratio": float(log_or), "phi": float(phi), "p_value": float(p)}
    if compute_mi:
        out["mutual_information"] = _mutual_information_bits(n_11=n_11, n_10=n_10, n_01=n_01, n_00=n_00)
    return out


def _mutual_information_bits(*, n_11: int, n_10: int, n_01: int, n_00: int) -> float:
    """Mutual information of the 2x2 table in bits; a 0 cell contributes 0."""
    n = n_11 + n_10 + n_01 + n_00
    if n == 0:
        return float("nan")
    p11, p10, p01, p00 = n_11 / n, n_10 / n, n_01 / n, n_00 / n
    px1, px0, py1, py0 = (n_11 + n_10) / n, (n_01 + n_00) / n, (n_11 + n_01) / n, (n_10 + n_00) / n
    mi = 0.0
    for p_joint, p_x, p_y in ((p11, px1, py1), (p10, px1, py0), (p01, px0, py1), (p00, px0, py0)):
        if p_joint > 0 and p_x > 0 and p_y > 0:
            mi += p_joint * math.log2(p_joint / (p_x * p_y))
    return float(mi)
