"""Shared variant normalization, locus resolution, and single-pass CIGAR allele calling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

from sclr.bam._pysam import require_pysam

VariantKind = Literal["snv", "mnv", "indel"]
_VALID_BASES = frozenset("ACGTN")
_ALLELE_STR = {0: "ref", 1: "alt", 2: "other"}


@dataclass(frozen=True, slots=True)
class NormalizedVariant:
    """One normalized, trimmed variant in 0-based half-open reference coordinates."""

    var_idx: int
    chrom: str
    start0: int
    end0: int
    ref: str
    alt: str
    kind: VariantKind
    is_del: bool = False
    indel_len: int = 0


def _is_symbolic(allele: str) -> bool:
    if not allele:
        return True
    return any(ch not in _VALID_BASES for ch in allele)


def normalize_allele(pos_1based: int, ref: str, alt: str) -> tuple[int, int, str, str, VariantKind, bool, int]:
    """Trim shared suffix/prefix and classify into ``snv``, ``mnv``, or ``indel``.

    Returns ``(start0, end0, ref_trimmed, alt_trimmed, kind, is_del, indel_len)``.
    """
    r = ref.upper()
    a = alt.upper()
    start0 = int(pos_1based) - 1
    if start0 < 0:
        msg = f"variant pos must be >= 1, got {pos_1based}"
        raise ValueError(msg)
    if r == a:
        msg = f"variant ref and alt are identical ({r!r}) at pos={pos_1based}"
        raise ValueError(msg)

    # Trim shared suffix, then shared prefix.
    while r and a and r[-1] == a[-1]:
        r = r[:-1]
        a = a[:-1]
    while r and a and r[0] == a[0]:
        r = r[1:]
        a = a[1:]
        start0 += 1

    if len(r) == 1 and len(a) == 1:
        return start0, start0 + 1, r, a, "snv", False, 0
    if len(r) == len(a) and len(r) > 1:
        return start0, start0 + len(r), r, a, "mnv", False, 0
    is_del = len(r) > len(a)
    indel_len = abs(len(r) - len(a))
    return start0, start0 + len(r), r, a, "indel", is_del, indel_len


def load_variants(
    variants: pd.DataFrame | str | Path,
) -> tuple[pd.DataFrame, list[NormalizedVariant], dict[str, int]]:
    """Load and normalize variants from a DataFrame or VCF/VCF.GZ file.

    Returns ``(var_df, normalized_list, metrics)``.
    """
    metrics: dict[str, int] = {"variants_skipped_symbolic": 0}
    if isinstance(variants, (str, Path)):
        path = Path(variants)
        if not path.exists():
            msg = f"variant file not found: {path}"
            raise FileNotFoundError(msg)
        pysam = require_pysam()
        rows: list[dict] = []
        with pysam.VariantFile(str(path)) as vf:
            for rec in vf:
                ref = str(rec.ref or "").upper()
                if _is_symbolic(ref):
                    metrics["variants_skipped_symbolic"] += len(rec.alts or ())
                    continue
                for alt_raw in rec.alts or ():
                    alt = str(alt_raw or "").upper()
                    if _is_symbolic(alt) or alt == ref:
                        metrics["variants_skipped_symbolic"] += 1
                        continue
                    rows.append({"chrom": str(rec.chrom), "pos": int(rec.pos), "ref": ref, "alt": alt})
        if not rows:
            msg = f"no callable variants found in {path}"
            raise ValueError(msg)
        df = pd.DataFrame(rows)
    elif isinstance(variants, pd.DataFrame):
        if variants.empty:
            msg = "`variants` is empty"
            raise ValueError(msg)
        missing = [c for c in ("chrom", "pos", "ref", "alt") if c not in variants.columns]
        if missing:
            msg = f"`variants` is missing required column(s) {missing!r}"
            raise ValueError(msg)
        df = variants.copy()
        df["chrom"] = df["chrom"].astype(str)
        df["pos"] = df["pos"].astype(int)
        df["ref"] = df["ref"].astype(str).str.upper()
        df["alt"] = df["alt"].astype(str).str.upper()
        bad_mask = df["ref"].map(_is_symbolic) | df["alt"].map(_is_symbolic)
        if bad_mask.any():
            metrics["variants_skipped_symbolic"] = int(bad_mask.sum())
            df = df.loc[~bad_mask].copy()
            if df.empty:
                msg = "`variants` has no non-symbolic alleles"
                raise ValueError(msg)
    else:
        msg = f"`variants` must be a pandas DataFrame or path to a VCF file, got {type(variants).__name__}"
        raise TypeError(msg)

    if not df.index.is_unique or df.index.dtype.kind in "iu":
        df.index = pd.Index(
            [
                f"{c}:{p}:{r}>{a}"
                for c, p, r, a in zip(df["chrom"], df["pos"], df["ref"], df["alt"], strict=False)
            ],
            name=None,
        )
        if not df.index.is_unique:
            msg = "duplicate (chrom, pos, ref, alt) rows in `variants`; deduplicate first"
            raise ValueError(msg)
    else:
        df.index = pd.Index(df.index.astype(str), name=None)

    normalized: list[NormalizedVariant] = []
    kinds: list[str] = []
    for i, (chrom, pos, ref, alt) in enumerate(
        zip(df["chrom"], df["pos"], df["ref"], df["alt"], strict=False)
    ):
        start0, end0, r_trim, a_trim, kind, is_del, indel_len = normalize_allele(int(pos), ref, alt)
        normalized.append(
            NormalizedVariant(
                var_idx=i,
                chrom=str(chrom),
                start0=start0,
                end0=end0,
                ref=r_trim,
                alt=a_trim,
                kind=kind,
                is_del=is_del,
                indel_len=indel_len,
            )
        )
        kinds.append(kind)
    df["kind"] = kinds
    return df, normalized, metrics


def parse_single_variant(variant: tuple[str, int, str, str]) -> NormalizedVariant:
    """Validate and normalize a single ``(chrom, pos_1based, ref, alt)`` tuple."""
    if not isinstance(variant, (tuple, list)) or len(variant) != 4:
        msg = f"`variant` must be a (chrom, pos, ref, alt) 4-tuple, got {variant!r}"
        raise ValueError(msg)
    chrom, pos, ref, alt = variant
    ref_s, alt_s = str(ref).upper(), str(alt).upper()
    if _is_symbolic(ref_s) or _is_symbolic(alt_s):
        msg = f"symbolic or non-ACGTN allele in variant={variant!r}"
        raise ValueError(msg)
    start0, end0, r_trim, a_trim, kind, is_del, indel_len = normalize_allele(int(pos), ref_s, alt_s)
    return NormalizedVariant(
        var_idx=0,
        chrom=str(chrom),
        start0=start0,
        end0=end0,
        ref=r_trim,
        alt=a_trim,
        kind=kind,
        is_del=is_del,
        indel_len=indel_len,
    )


def resolve_gene_locus(
    catalog,
    gene: str | tuple[str, int, int, str],
) -> tuple[str, str, int, int, str]:
    """Resolve ``gene`` (gene_id, unique ``catalog.genes['name']`` symbol, or 4-tuple) to ``(gene_id, chrom, start, end, strand)``."""
    if isinstance(gene, tuple):
        if len(gene) != 4:
            msg = f"locus tuple must be (chrom, start, end, strand), got {gene!r}"
            raise ValueError(msg)
        chrom, start, end, strand = gene
        start_i, end_i = int(start), int(end)
        strand_s = str(strand)
        if start_i < 1 or end_i < start_i:
            msg = f"invalid 1-based inclusive locus bounds start={start_i}, end={end_i}"
            raise ValueError(msg)
        if strand_s not in ("+", "-"):
            msg = f"locus strand must be '+' or '-', got {strand_s!r}"
            raise ValueError(msg)
        return f"{chrom}:{start_i}-{end_i}:{strand_s}", str(chrom), start_i, end_i, strand_s

    if catalog is None:
        msg = "ldata.catalog is required when `gene` is a gene id or symbol; attach a catalog or pass (chrom, start, end, strand)"
        raise ValueError(msg)
    genes = catalog.genes
    gene_s = str(gene)
    if gene_s in genes.index:
        row = genes.loc[gene_s]
        return gene_s, str(row["chrom"]), int(row["start"]), int(row["end"]), str(row["strand"])
    if "name" in genes.columns:
        hits = genes.index[genes["name"].astype(str) == gene_s]
        if len(hits) == 1:
            gid = str(hits[0])
            row = genes.loc[gid]
            return gid, str(row["chrom"]), int(row["start"]), int(row["end"]), str(row["strand"])
        if len(hits) > 1:
            msg = f"gene symbol {gene_s!r} matches {len(hits)} catalog genes ({list(hits[:3])!r}); pass the gene_id"
            raise ValueError(msg)
    msg = f"gene {gene_s!r} not found in ldata.catalog.genes"
    raise ValueError(msg)


def _call_snvs_fast(
    read,
    variants: list[NormalizedVariant],
) -> list[tuple[int, int]]:
    """Zero-allocation two-pointer CIGAR scan when every candidate variant is an SNV."""
    cigar = read.cigartuples
    seq = read.query_sequence
    if not cigar or seq is None:
        return []
    out: list[tuple[int, int]] = []
    n_var = len(variants)
    vi = 0
    rpos = read.reference_start
    qpos = 0
    while vi < n_var and variants[vi].start0 < rpos:
        vi += 1
    if vi >= n_var:
        return out

    for op, length in cigar:
        if op in (0, 7, 8):  # M, =, X
            r_end = rpos + length
            while vi < n_var and variants[vi].start0 < r_end:
                v = variants[vi]
                if v.start0 >= rpos:
                    base = seq[qpos + (v.start0 - rpos)].upper()
                    code = 0 if base == v.ref else (1 if base == v.alt else 2)
                    out.append((v.var_idx, code))
                vi += 1
            rpos = r_end
            qpos += length
            if vi >= n_var:
                break
        elif op in (1, 4):  # I, S
            qpos += length
        elif op in (2, 3):  # D, N
            r_end = rpos + length
            while vi < n_var and variants[vi].start0 < r_end:
                vi += 1
            rpos = r_end
            if vi >= n_var:
                break
    return out


def _eval_mnv(
    v: NormalizedVariant,
    seq: str,
    matches: list[tuple[int, int, int]],
    dels: list[tuple[int, int]],
    ins: list[tuple[int, int, int]],
    skips: list[tuple[int, int]],
) -> int | None:
    # Require full contiguous aligned coverage across [start0, end0) with no internal indels/skips.
    for s0, e0 in skips:
        if s0 < v.end0 and e0 > v.start0:
            return None
    for d0, dlen in dels:
        if d0 < v.end0 and d0 + dlen > v.start0:
            return None
    for ipos, _ilen, _iq in ins:
        if v.start0 < ipos < v.end0:
            return None
    chars: list[str] = []
    target = v.start0
    for rs, re_, qs in matches:
        if re_ <= target:
            continue
        if rs > target:
            return None
        take_end = min(re_, v.end0)
        offset = target - rs
        chars.append(seq[qs + offset : qs + offset + (take_end - target)])
        target = take_end
        if target >= v.end0:
            break
    if target < v.end0:
        return None
    obs = "".join(chars).upper()
    if obs == v.ref:
        return 0
    if obs == v.alt:
        return 1
    return 2


def _eval_indel(
    v: NormalizedVariant,
    read_start: int,
    read_end: int,
    seq: str,
    dels: list[tuple[int, int]],
    ins: list[tuple[int, int, int]],
    skips: list[tuple[int, int]],
    *,
    indel_pos_tol: int,
    indel_len_tol: int,
) -> int | None:
    span_lo = v.start0 - 1
    span_hi = max(v.end0, v.start0) + 1
    if read_start > span_lo or read_end < span_hi:
        return None
    for s0, e0 in skips:
        if s0 < span_hi and e0 > span_lo:
            return None

    win_lo = v.start0 - indel_pos_tol
    win_hi = v.start0 + indel_pos_tol
    exact = indel_pos_tol == 0 and indel_len_tol == 0

    if v.is_del:
        del_bp = 0
        exact_hit = False
        del_win_hi = v.end0 + indel_pos_tol
        for d0, dlen in dels:
            if d0 <= del_win_hi and d0 + dlen > win_lo:
                del_bp += dlen
                if d0 == v.start0 and dlen == v.indel_len:
                    exact_hit = True
        if exact:
            if exact_hit and del_bp == v.indel_len:
                return 1
            return 0 if del_bp == 0 else 2
        if del_bp > 0 and abs(del_bp - v.indel_len) <= indel_len_tol:
            return 1
        return 0 if del_bp == 0 else 2

    # Insertion
    ins_bp = 0
    exact_hit = False
    for ipos, ilen, iq in ins:
        if win_lo <= ipos <= win_hi:
            ins_bp += ilen
            if ipos == v.start0 and ilen == v.indel_len and seq[iq : iq + ilen].upper() == v.alt:
                exact_hit = True
    if exact:
        if exact_hit and ins_bp == v.indel_len:
            return 1
        return 0 if ins_bp == 0 else 2
    if ins_bp > 0 and abs(ins_bp - v.indel_len) <= indel_len_tol:
        return 1
    return 0 if ins_bp == 0 else 2


def call_variants_on_read(
    read,
    variants: list[NormalizedVariant],
    *,
    indel_pos_tol: int = 4,
    indel_len_tol: int = 1,
) -> list[tuple[int, int]]:
    """Call ``variants`` (sorted by ``start0``) on one alignment in a single CIGAR pass.

    Returns ``[(var_idx, code), ...]`` where ``code`` is ``0`` (ref),
    ``1`` (alt), or ``2`` (other). Uncovered or spliced-over sites are omitted.
    """
    if not variants:
        return []
    if all(v.kind == "snv" for v in variants):
        return _call_snvs_fast(read, variants)

    cigar = read.cigartuples
    seq = read.query_sequence
    if not cigar or seq is None:
        return []

    matches: list[tuple[int, int, int]] = []
    dels: list[tuple[int, int]] = []
    ins: list[tuple[int, int, int]] = []
    skips: list[tuple[int, int]] = []
    rpos = read.reference_start
    qpos = 0
    for op, length in cigar:
        if op in (0, 7, 8):
            matches.append((rpos, rpos + length, qpos))
            rpos += length
            qpos += length
        elif op == 1:
            ins.append((rpos, length, qpos))
            qpos += length
        elif op == 2:
            dels.append((rpos, length))
            rpos += length
        elif op == 3:
            skips.append((rpos, rpos + length))
            rpos += length
        elif op == 4:
            qpos += length

    read_start = read.reference_start
    read_end = read.reference_end
    out: list[tuple[int, int]] = []
    for v in variants:
        if v.kind == "snv":
            # Binary search / linear check on matched blocks
            for rs, re_, qs in matches:
                if rs <= v.start0 < re_:
                    base = seq[qs + (v.start0 - rs)].upper()
                    out.append((v.var_idx, 0 if base == v.ref else (1 if base == v.alt else 2)))
                    break
                if rs > v.start0:
                    break
        elif v.kind == "mnv":
            code = _eval_mnv(v, seq, matches, dels, ins, skips)
            if code is not None:
                out.append((v.var_idx, code))
        else:
            code = _eval_indel(
                v, read_start, read_end, seq, dels, ins, skips,
                indel_pos_tol=indel_pos_tol, indel_len_tol=indel_len_tol,
            )
            if code is not None:
                out.append((v.var_idx, code))
    return out


def allele_label(code: int | None) -> object:
    """Convert ``0/1/2/None`` to ``'ref'/'alt'/'other'/pd.NA``."""
    return pd.NA if code is None else _ALLELE_STR[code]
