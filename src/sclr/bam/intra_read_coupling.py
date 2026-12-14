"""Within-molecule coupling of splicing events from a long-read BAM.

For every non-overlapping pair of events of a gene, molecules observed on both
sides fill a 2x2 inclusion table (Fisher or chi-square, phi, odds ratio, mutual
information; BH over pairs). ``null="within_cell"`` adds a centered exact
Hypergeometric permutation null within cells, so coupling driven purely by
between-cell composition is not called while opposing within-cell coupling is
still detected. Results land on ``ldata.uns[key_added]``.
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
from sclr.bam._resolve import resolve_bam_context, resolve_gene_ids

__all__ = ["collect_read_event_matrix", "intra_read_coupling"]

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
    """Test every non-overlapping event pair of every gene for co-splicing on the same molecule.

    Events of a gene with the same inclusion and exclusion junctions are one
    measurement and enter once, as the first in catalog order. Event pairs that
    share a splice junction are skipped as mechanically tautological.

    Parameters
    ----------
    ldata
        Container with BAM provenance and a catalog whose ``events`` table
        is built (:meth:`TranscriptCatalog.detect_events`).
    sample_col
        ``ldata.obs`` column naming the BAM each cell came from.
    genes
        Gene ids to test (default: every gene); an id not in the catalog raises.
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
        CIGAR-N skips shorter than this are not introns (and RI events shorter
        than this are skipped).
    method
        ``"fisher"`` (exact) or ``"chi2"`` on the 2x2 table. Monomorphic
        (zero-margin) tables yield NaN stats and are excluded from BH FDR.
    compute_mi
        Add the ``mutual_information`` column (bits).
    null
        ``"pooled"`` tests the pooled table only; ``"within_cell"`` adds
        ``phi_within_cell`` / ``p_value_within_cell`` / ``p_adj_within_cell``
        from an exact centered within-cell Hypergeometric null over cells
        holding at least two co-observable molecules.
    n_permutations, random_state
        Draws and seed of the within-cell null.
    strand
        Orientation of the reads relative to their transcript: ``"forward"``,
        ``"reverse"``, or ``None``.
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
    if min_intron_size < 1:
        msg = f"min_intron_size={min_intron_size}; must be >= 1"
        raise ValueError(msg)
    if min_mapq < 0:
        msg = f"min_mapq={min_mapq}; must be >= 0"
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
    events_by_gene = _events_by_gene(ldata.catalog, genes, event_types, min_events_per_gene, min_intron_size)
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
        for gene_id, M, cells, event_juncs in _molecule_status(
            ctx, ldata.catalog, events_by_gene, strand=strand, cb_tag=cb_tag, ub_tag=ub_tag,
            min_mapq=min_mapq, min_intron_size=min_intron_size, metrics=metrics,
        ):
            events_sub = events_by_gene[gene_id]
            event_ids = list(events_sub.index.astype(str))
            types = list(events_sub["event_type"].astype(str))
            cell_codes = pd.factorize(np.asarray(cells, dtype=object))[0] if null == "within_cell" else None

            # Vectorized BLAS 2x2 counts across all event pairs of the gene.
            I_mat = (M == _STATUS_INCL).astype(np.float64)
            E_mat = (M == _STATUS_EXCL).astype(np.float64)
            N11 = np.rint(I_mat.T @ I_mat).astype(np.int64)
            N10 = np.rint(I_mat.T @ E_mat).astype(np.int64)
            N01 = np.rint(E_mat.T @ I_mat).astype(np.int64)
            N00 = np.rint(E_mat.T @ E_mat).astype(np.int64)
            n_ev = M.shape[1]
            observable = (M == _STATUS_INCL) | (M == _STATUS_EXCL) if null == "within_cell" else None

            for i in range(n_ev - 1):
                ji = event_juncs[i]
                for j in range(i + 1, n_ev):
                    if ji and event_juncs[j] and (ji & event_juncs[j]):
                        continue
                    n_11, n_10 = int(N11[i, j]), int(N10[i, j])
                    n_01, n_00 = int(N01[i, j]), int(N00[i, j])
                    n_obs = n_11 + n_10 + n_01 + n_00
                    if n_obs < min_reads_per_pair:
                        continue
                    stats = _pair_stats(n_11=n_11, n_10=n_10, n_01=n_01, n_00=n_00, method=method, compute_mi=compute_mi)
                    if null == "within_cell":
                        assert observable is not None
                        assert cell_codes is not None
                        mask = observable[:, i] & observable[:, j]
                        stats.update(_within_cell_null(
                            a=M[mask, i] == _STATUS_INCL,
                            b=M[mask, j] == _STATUS_INCL,
                            cells=cell_codes[mask],
                            min_molecules=min_reads_per_pair,
                            n_permutations=n_permutations,
                            rng=rng,
                        ))
                    rows.append({
                        "gene_id": gene_id, "event_i": event_ids[i], "event_j": event_ids[j],
                        "event_i_type": types[i], "event_j_type": types[j],
                        "n_observed": n_obs,
                        "n_11": n_11, "n_10": n_10, "n_01": n_01, "n_00": n_00, **stats,
                    })

    col_order = ["event_i_type", "event_j_type", "n_observed", "n_11", "n_10", "n_01", "n_00",
                 "odds_ratio", "log_odds_ratio", "phi", *(["mutual_information"] if compute_mi else []),
                 "p_value", "p_adj", *(_WITHIN_COLS if null == "within_cell" else [])]
    df = pd.DataFrame(rows)
    if rows:
        df["p_adj"] = bh_fdr(df["p_value"].to_numpy(dtype=float))
        if null == "within_cell":
            df["p_adj_within_cell"] = bh_fdr(df["p_value_within_cell"].to_numpy(dtype=float))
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
    payload_params: dict,
    sample_col: str = "sample_name",
    return_cells: bool = False,
) -> tuple[np.ndarray, list[str]] | tuple[np.ndarray, list[str], list[str]]:
    """Per-molecule inclusion matrix for ``event_ids`` of ``gene_id`` (molecules x events: 1 / 0 / NaN).

    Reads are walked under the measurement parameters of ``payload_params``
    (``strand``, ``cb_tag``, ``ub_tag``, ``min_mapq``, ``min_intron_size``)
    so the molecules match the :func:`intra_read_coupling` run they came
    from; rows with no informative event are dropped.
    """
    require_pysam()
    cat = ldata.catalog
    if cat is None or cat.events is None:
        msg = "ldata.catalog.events is required; call ldata.catalog.detect_events() first"
        raise ValueError(msg)
    if str(gene_id) not in cat.genes.index:
        msg = f"gene_id={gene_id!r} not in catalog.genes"
        raise ValueError(msg)
    ids = [str(e) for e in events]
    unknown = [e for e in ids if e not in cat.events.index]
    if unknown:
        msg = f"{len(unknown)} event_id(s) not in catalog.events (e.g. {unknown[:3]!r})"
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
    cells = [c for c, k in zip(cells, keep, strict=True) if k]
    return (matrix[keep], ids, cells) if return_cells else (matrix[keep], ids)


def _events_by_gene(catalog, genes, event_types, min_events_per_gene, min_intron_size: int) -> dict[str, pd.DataFrame]:
    """``{gene_id: events}`` for the genes with enough valid events of the kept types."""
    if catalog is None:
        msg = "ldata has no catalog; assign TranscriptCatalog.from_gtf(...) to ldata.catalog"
        raise ValueError(msg)
    if catalog.events is None or len(catalog.events) == 0:
        msg = "catalog has no events; call ldata.catalog.detect_events() first"
        raise ValueError(msg)
    events = catalog.events
    if genes is not None:
        wanted = set(resolve_gene_ids(catalog, genes))
        events = events[events["gene_id"].astype(str).isin(wanted)]
    if event_types is not None:
        events = events[events["event_type"].isin(set(event_types))]
    # Drop RI events whose intron is shorter than min_intron_size (aligner never opens such N skips).
    is_ri = events["event_type"].astype(str) == "RI"
    if is_ri.any():
        ri_sub = events.loc[is_ri]
        if "alt_start" in ri_sub.columns and "alt_end" in ri_sub.columns:
            ri_len = ri_sub["alt_end"].astype(int) - ri_sub["alt_start"].astype(int) + 1
            short_ri = ri_len.index[ri_len < min_intron_size]
        else:
            junc = catalog.junctions
            j_len = (junc["end"].astype(int) - junc["start"].astype(int) + 1).to_dict()
            short_ri = pd.Index([
                eid
                for eid, ex_js in zip(ri_sub.index, ri_sub["exclusion_junctions"], strict=True)
                if ex_js and min(j_len.get(str(j), min_intron_size) for j in ex_js) < min_intron_size
            ])
        if len(short_ri):
            events = events.drop(index=short_ri)
    if events.empty:
        return {}
    events = distinct_events(events)
    return {str(g): sub for g, sub in events.groupby("gene_id") if len(sub) >= min_events_per_gene}


def _molecule_status(
    ctx, catalog, events_by_gene: dict[str, pd.DataFrame], *, strand,
    cb_tag: str, ub_tag: str, min_mapq: int, min_intron_size: int, metrics: dict[str, int],
) -> Iterator[tuple[str, np.ndarray, list[str], list[set[tuple[int, int]]]]]:
    """Yield, per gene with molecules, its ``(n_molecules, n_events)`` int8 status matrix, cells, and event junction sets."""
    junc = catalog.junctions
    jid_to_coord = dict(zip(junc.index.astype(str),
                            zip(junc["start"].astype(int).tolist(), junc["end"].astype(int).tolist(), strict=True),
                            strict=True))
    specs = {g: _build_event_specs(sub, jid_to_coord) for g, sub in events_by_gene.items()}
    has_ri = {g: any(sp[0] == "RI" for sp in sp_list) for g, sp_list in specs.items()}
    event_juncs = {g: [sp[1] | sp[2] for sp in sp_list] for g, sp_list in specs.items()}
    walk_genes = catalog.genes.loc[list(events_by_gene)].sort_values(["chrom", "start"], kind="mergesort")
    reads = iter_gene_reads(ctx, walk_genes, strand=strand, cb_tag=cb_tag,
                            ub_tag=ub_tag, min_mapq=min_mapq, drop_no_umi=True, metrics=metrics)
    for gene_id, gene_reads in groupby(reads, key=itemgetter(0)):
        mols = collapse_umis(
            gene_reads,
            partial(_status_row, specs=specs[gene_id], min_intron_size=min_intron_size, need_blocks=has_ri[gene_id]),
            metrics=metrics,
        )
        metrics["reads_kept"] = metrics.get("reads_kept", 0) + len(mols)
        yield gene_id, np.vstack([row for _c, _u, row in mols]), [cell for cell, _u, _row in mols], event_juncs[gene_id]


def _status_row(read, *, specs: list[tuple], min_intron_size: int, need_blocks: bool) -> np.ndarray:
    """One molecule's int8 status on each event of its gene."""
    introns = set(_iter_introns(read, min_intron_size))
    # Use min_intron_size=1 for RI blocks so short spliced N ops are never absorbed as retained introns.
    blocks = aligned_blocks(read, min_intron_size=1) if need_blocks else ()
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
    """Exact centered within-cell Hypergeometric null for one pair.

    Under within-cell shuffling of ``b`` holding each cell's margins
    ``(m_c, k_{a,c}, k_{b,c})`` fixed, ``N_{11,c} ~ Hypergeometric(k_{b,c}, m_c - k_{b,c}, k_{a,c})``
    independently per doubly-polymorphic cell, with exact null mean
    ``mu_0 = sum_c k_{a,c} * k_{b,c} / m_c``.
    The two-sided test compares ``|N11_perm - mu_0| >= |N11_obs - mu_0|`` and
    reports the centered within-cell excess ``phi_within_cell = (N11_obs - mu_0) / (sqrt(denom) / n)``.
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

    a_m = a[keep]
    b_m = b[keep]
    c_m = cells[keep]

    na = int(a_m.sum())
    nb = int(b_m.sum())
    denom_sq = na * (n - na) * nb * (n - nb)
    if denom_sq <= 0:
        return out

    n_codes = int(c_m.max()) + 1
    m_c = np.bincount(c_m, minlength=n_codes)
    ka_c = np.bincount(c_m, weights=a_m, minlength=n_codes).astype(np.int64)
    kb_c = np.bincount(c_m, weights=b_m, minlength=n_codes).astype(np.int64)

    multi = m_c >= 2
    mu_0 = float(np.sum((ka_c[multi] * kb_c[multi]) / m_c[multi]))
    n11_obs = float(np.sum(a_m & b_m))
    diff_obs = n11_obs - mu_0
    out["phi_within_cell"] = float(n * diff_obs / math.sqrt(denom_sq))

    poly = multi & (ka_c > 0) & (ka_c < m_c) & (kb_c > 0) & (kb_c < m_c)
    if not poly.any():
        # Every cell is monomorphic in A or B: N11_perm == mu_0 == N11_obs identically.
        out["p_value_within_cell"] = 1.0
        return out

    p_ngood = kb_c[poly]
    p_nbad = m_c[poly] - p_ngood
    p_nsamp = ka_c[poly]
    mu_poly = float(np.sum((p_nsamp * p_ngood) / m_c[poly]))
    n11_poly_obs = diff_obs + mu_poly
    abs_obs = abs(n11_poly_obs - mu_poly)

    n_poly = len(p_ngood)
    n_ge = 0
    chunk = max(1, min(n_permutations, 200_000 // max(n_poly, 1)))
    done = 0
    while done < n_permutations:
        k = min(chunk, n_permutations - done)
        draws = rng.hypergeometric(p_ngood, p_nbad, p_nsamp, size=(k, n_poly))
        n11_perm = draws.sum(axis=1)
        n_ge += int(np.sum(np.abs(n11_perm - mu_poly) >= abs_obs - 1e-12))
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
            if "alt_start" in events_sub.columns and "alt_end" in events_sub.columns:
                ri_range = (int(events_sub.at[event_id, "alt_start"]), int(events_sub.at[event_id, "alt_end"]))
            elif excl_coords:
                ri_range = next(iter(excl_coords))
            else:
                msg = f"RI event {event_id!r} lacks both alt_start/alt_end and exclusion_junctions"
                raise ValueError(msg)
        specs.append((event_type, incl_coords, excl_coords, ri_range))
    return specs


def _score_event(spec: tuple, read_introns_1b: set[tuple[int, int]], blocks: Sequence[tuple[int, int]]) -> np.int8:
    """Inclusion / exclusion / NA / conflict status of one molecule for one event."""
    event_type, incl_coords, excl_coords, ri_range = spec
    if event_type == "RI":
        # retention: one aligned block strictly spans the intron with flanking exon bases
        a_0b, b_0b = ri_range[0] - 1, ri_range[1]
        has_incl = any(bs < a_0b and be > b_0b for bs, be in blocks)
    else:
        # Require all junctions of an arm (prevents asymmetric 5'-truncation bias on SE/MX)
        has_incl = bool(incl_coords) and incl_coords <= read_introns_1b
    has_excl = bool(excl_coords) and excl_coords <= read_introns_1b
    if has_incl and has_excl:
        return _STATUS_CONFLICT
    if has_incl:
        return _STATUS_INCL
    if has_excl:
        return _STATUS_EXCL
    return _STATUS_NA


def _pair_stats(*, n_11: int, n_10: int, n_01: int, n_00: int, method: str, compute_mi: bool) -> dict:
    """Odds ratio (Haldane-Anscombe when a cell is 0 on non-degenerate tables), phi, p-value and optional MI."""
    denom_sq = (n_11 + n_10) * (n_01 + n_00) * (n_11 + n_01) * (n_10 + n_00)
    if denom_sq <= 0:
        out = {
            "odds_ratio": float("nan"),
            "log_odds_ratio": float("nan"),
            "phi": float("nan"),
            "p_value": float("nan"),
        }
    else:
        if min(n_11, n_10, n_01, n_00) == 0:
            a, b, c, d = n_11 + 0.5, n_10 + 0.5, n_01 + 0.5, n_00 + 0.5
        else:
            a, b, c, d = n_11, n_10, n_01, n_00
        odds_ratio = (a * d) / (b * c)
        log_or = math.log(odds_ratio)
        phi = (n_11 * n_00 - n_10 * n_01) / math.sqrt(denom_sq)
        table = [[n_11, n_10], [n_01, n_00]]
        if method == "fisher":
            _, p = fisher_exact(table, alternative="two-sided")
        else:
            _, p, _, _ = chi2_contingency(table, correction=False)
        out = {"odds_ratio": float(odds_ratio), "log_odds_ratio": float(log_or), "phi": float(phi), "p_value": float(p)}
    if compute_mi:
        out["mutual_information"] = _mutual_information_bits(n_11=n_11, n_10=n_10, n_01=n_01, n_00=n_00)
    return out


def _mutual_information_bits(*, n_11: int, n_10: int, n_01: int, n_00: int) -> float:
    """Mutual information I(A; B) in bits of a 2x2 table."""
    n = n_11 + n_10 + n_01 + n_00
    if n == 0:
        return float("nan")
    r1, r0 = n_11 + n_10, n_01 + n_00
    c1, c0 = n_11 + n_01, n_10 + n_00
    mi = 0.0
    for nij, ri, cj in ((n_11, r1, c1), (n_10, r1, c0), (n_01, r0, c1), (n_00, r0, c0)):
        if nij > 0:
            mi += (nij / n) * math.log2((nij * n) / (ri * cj))
    return max(0.0, mi)
