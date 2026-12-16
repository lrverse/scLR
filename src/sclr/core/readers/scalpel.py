"""``sclr.read_scalpel``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog

from sclr._resolvers import gene_modality
from sclr.core._reader_utils import _check_unique_names, _find, _gz, _validate_matrix_values


def _resolve_file(path: Path, sample: str | None) -> Path:
    if path.is_file():
        return path
    if sample is not None:
        hit = _find(path, *_gz(f"{sample}_APADGE.txt"))
        if hit is None:
            msg = f"{sample}_APADGE.txt[.gz] not found under {path}"
            raise FileNotFoundError(msg)
        return hit
    candidates = sorted(
        p for p in path.glob("*_APADGE.txt*")
        if p.name.endswith(("_APADGE.txt", "_APADGE.txt.gz"))
    )
    if len(candidates) != 1:
        msg = f"found {len(candidates)} *_APADGE.txt[.gz] files under {path}; pass sample="
        raise (FileNotFoundError if not candidates else ValueError)(
            ("multiple APADGE files: " if candidates else "") + msg
        )
    return candidates[0]


def _gather_csr_rows(mat: sp.csr_matrix, pos: np.ndarray, n_out: int) -> sp.csr_matrix:
    """Reindex a CSR matrix to ``n_out`` rows without dtype promotion; ``pos < 0`` becomes zero."""
    mat = mat.tocsr()
    indptr = np.zeros(n_out + 1, dtype=np.int64)
    row_lens = np.where(pos >= 0, mat.indptr[np.maximum(pos, 0) + 1] - mat.indptr[np.maximum(pos, 0)], 0)
    np.cumsum(row_lens, out=indptr[1:])
    total_nnz = int(indptr[-1])
    indices = np.empty(total_nnz, dtype=mat.indices.dtype)
    data = np.empty(total_nnz, dtype=mat.data.dtype)
    for out_i, src_i in enumerate(pos):
        if src_i < 0:
            continue
        s0, s1 = int(mat.indptr[src_i]), int(mat.indptr[src_i + 1])
        d0, d1 = int(indptr[out_i]), int(indptr[out_i + 1])
        indices[d0:d1] = mat.indices[s0:s1]
        data[d0:d1] = mat.data[s0:s1]
    return sp.csr_matrix((data, indices, indptr), shape=(n_out, mat.shape[1]), dtype=mat.dtype)


def _reindex_apa_zero_rows(adata: AnnData, target_obs_names: list[str]) -> AnnData:
    """Align APA AnnData to ``target_obs_names`` with exact-dtype zero rows for missing cells."""
    _check_unique_names(adata.obs_names, axis="obs", source="SCALPEL APA")
    pos = adata.obs_names.get_indexer(target_obs_names)
    n_out = len(target_obs_names)
    return AnnData(
        X=_gather_csr_rows(adata.X, pos, n_out),
        obs=adata.obs.reindex(target_obs_names),
        var=adata.var.copy(),
        layers={k: _gather_csr_rows(v, pos, n_out) for k, v in adata.layers.items() if k is not None},
    )


def _resolve_catalog_tx_ids(
    gene_names: np.ndarray,
    tx_names: np.ndarray,
    catalog: TranscriptCatalog,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve SCALPEL ``(gene_name, transcript_name_or_id)`` against ``catalog``."""
    tx_index_set = set(catalog.transcripts.index.astype(str))
    tx_gene_map = catalog.transcripts["gene_id"].astype(str)

    # Unique gene_name -> gene_id lookup (only unambiguous symbols).
    unique_gene_map: dict[str, str] = {}
    if "name" in catalog.genes.columns:
        grouped = catalog.genes.index.astype(str).to_series().groupby(
            catalog.genes["name"].astype(str).to_numpy()
        ).agg(list)
        unique_gene_map = {str(name): str(ids[0]) for name, ids in grouped.items() if len(ids) == 1}

    # transcript_name -> list of tx_ids, plus (gene_id, transcript_name) -> tx_id.
    tx_by_name: dict[str, list[str]] = {}
    tx_by_gene_and_name: dict[tuple[str, str], str] = {}
    if "name" in catalog.transcripts.columns:
        for tid, gid, tname in zip(
            catalog.transcripts.index.astype(str),
            tx_gene_map,
            catalog.transcripts["name"].astype(str),
            strict=True,
        ):
            if not tname:
                continue
            tx_by_name.setdefault(tname, []).append(tid)
            tx_by_gene_and_name.setdefault((gid, tname), tid)

    resolved_tx = np.empty(len(tx_names), dtype=object)
    resolved_gene = np.empty(len(gene_names), dtype=object)
    for i, (gname, tname) in enumerate(zip(gene_names, tx_names, strict=True)):
        gname_s, tname_s = str(gname), str(tname)
        tid = ""
        if tname_s in tx_index_set:
            tid = tname_s
        else:
            gid_hint = unique_gene_map.get(gname_s, "")
            if gid_hint and (gid_hint, tname_s) in tx_by_gene_and_name:
                tid = tx_by_gene_and_name[(gid_hint, tname_s)]
            elif len(tx_by_name.get(tname_s, ())) == 1:
                tid = tx_by_name[tname_s][0]

        resolved_tx[i] = tid
        if tid:
            resolved_gene[i] = str(tx_gene_map.loc[tid])
        else:
            resolved_gene[i] = unique_gene_map.get(gname_s, gname_s)
    return resolved_tx, resolved_gene


def _compute_3p_utr_lengths(catalog: TranscriptCatalog, resolved_tx: np.ndarray) -> np.ndarray:
    """Vectorized 1-based inclusive 3' UTR lengths matching ``catalog.get_utr(tid, side='3p')``."""
    out = np.full(len(resolved_tx), np.nan, dtype=np.float64)
    needed = {t for t in resolved_tx if t}
    if not needed:
        return out

    if catalog.utr is not None and not catalog.utr.empty:
        utr = catalog.utr
        utr3 = utr[utr["side"] == "3p"] if "side" in utr.columns else utr
        utr3 = utr3[utr3["tx_id"].astype(str).isin(needed)]
        if not utr3.empty:
            spans = (utr3["end"].astype(np.int64) - utr3["start"].astype(np.int64) + 1).clip(lower=0)
            lengths = spans.groupby(utr3["tx_id"].astype(str)).sum()
            return lengths.reindex(resolved_tx).to_numpy(dtype=np.float64)
        return out

    if catalog.cds is None or catalog.cds.empty or catalog.exons.empty:
        return out

    cds = catalog.cds[catalog.cds["tx_id"].astype(str).isin(needed)]
    if cds.empty:
        return out
    cds_tx = cds["tx_id"].astype(str)
    cds_bounds = pd.DataFrame({
        "cds_start": cds["start"].astype(np.int64).groupby(cds_tx).min(),
        "cds_end": cds["end"].astype(np.int64).groupby(cds_tx).max(),
    })
    cds_bounds["strand"] = catalog.transcripts["strand"].reindex(cds_bounds.index).astype(str)

    ex = catalog.exons[catalog.exons["tx_id"].astype(str).isin(cds_bounds.index)].copy()
    if ex.empty:
        return out
    ex_tx = ex["tx_id"].astype(str)
    ex_start = ex["start"].astype(np.int64).to_numpy()
    ex_end = ex["end"].astype(np.int64).to_numpy()
    c_start = cds_bounds["cds_start"].reindex(ex_tx).to_numpy()
    c_end = cds_bounds["cds_end"].reindex(ex_tx).to_numpy()
    strand = cds_bounds["strand"].reindex(ex_tx).to_numpy()

    plus_len = np.maximum(0, ex_end - np.maximum(ex_start, c_end + 1) + 1)
    minus_len = np.maximum(0, np.minimum(ex_end, c_start - 1) - ex_start + 1)
    seg_len = np.where(strand == "+", plus_len, np.where(strand == "-", minus_len, 0))
    pos_mask = seg_len > 0
    if not pos_mask.any():
        return out
    lengths = pd.Series(seg_len[pos_mask]).groupby(ex_tx.to_numpy()[pos_mask]).sum()
    return lengths.reindex(resolved_tx).to_numpy(dtype=np.float64)


def read_scalpel(
    path: str | Path,
    *,
    sample: str | None = None,
    ldata: LongData | None = None,
    catalog: TranscriptCatalog | None = None,
    int_round: bool = True,
) -> AnnData:
    """Read a SCALPEL ``<sample>_APADGE.txt[.gz]`` into a cells × polyA-sites AnnData.

    Rows of the file are ``<gene_name>***<transcript_name>`` features and
    columns are cell barcodes. When ``catalog`` is omitted and ``ldata`` carries
    a catalog, ``ldata.catalog`` is used automatically; transcripts are matched
    by both ``catalog.transcripts.index`` (transcript IDs) and
    ``catalog.transcripts["name"]`` (GTF transcript names such as ``Myog-201``).

    Parameters
    ----------
    path
        The ``*_APADGE.txt[.gz]`` file or its directory.
    sample
        Sample prefix selecting ``<path>/<sample>_APADGE.txt[.gz]``.
    ldata
        When given, cells are aligned to ``ldata.mod["gene"]`` (missing
        cells get an exact-dtype zero row) and the result is attached as ``mod["apa"]``.
    catalog
        Fills ``gene_id``, ``transcript_id``, ``chrom``, ``strand``,
        ``polya_position`` and 1-based inclusive 3' ``utr_length`` in ``var``.
    int_round
        Round SCALPEL's fractional ``tr_prob × counts`` to ``int32``.

    Returns
    -------
    AnnData indexed by ``<gene_id>:<transcript_id>`` with the
    :data:`sclr.bam.apa.VAR_APA_COLS` ``var`` columns and ``counts`` /
    ``proportion`` layers (proportions are per cell within a gene).
    """
    from sclr._stats._usage import proportion_within_gene
    from sclr.bam.apa import VAR_APA_COLS

    src_file = _resolve_file(Path(path), sample)
    raw = pd.read_csv(src_file, sep="\t", index_col=0)
    if raw.empty:
        msg = f"{src_file}: SCALPEL APADGE table is empty"
        raise ValueError(msg)
    ids = pd.Series(raw.index.astype(str))
    has_sep = ids.str.contains("***", regex=False)
    if not has_sep.all():
        bad = ids[~has_sep]
        msg = (
            f"{len(bad)} row id(s) lack the '***' separator (e.g. {list(bad[:3])!r}); "
            "rows must be <gene>***<transcript>"
        )
        raise ValueError(msg)
    parts = ids.str.split(r"\*\*\*", n=1, expand=True)
    gene_names, tx_names = parts[0].to_numpy(), parts[1].to_numpy()

    values = raw.to_numpy(dtype=np.float64).T
    _validate_matrix_values(values, source=str(src_file))
    X = sp.csr_matrix(
        np.round(values).astype(np.int32) if int_round else values.astype(np.float32)
    )
    X.eliminate_zeros()

    cat = catalog if catalog is not None else (ldata.catalog if ldata is not None else None)
    var = pd.DataFrame({"gene_name": gene_names, "transcript_name": tx_names})
    if cat is not None:
        resolved_tx, resolved_gene = _resolve_catalog_tx_ids(gene_names, tx_names, cat)
        var["gene_id"] = resolved_gene.astype(str)
        var["transcript_id"] = np.where(resolved_tx != "", resolved_tx, tx_names).astype(str)
        tx_meta = cat.transcripts.reindex(resolved_tx)
        strand_arr = tx_meta["strand"].fillna("").astype(str).to_numpy()
        var["chrom"] = tx_meta["chrom"].fillna("").astype(str).to_numpy()
        var["strand"] = strand_arr
        var["polya_position"] = np.where(
            strand_arr == "+",
            tx_meta["end"].to_numpy(dtype=np.float64),
            np.where(strand_arr == "-", tx_meta["start"].to_numpy(dtype=np.float64), np.nan),
        )
        var["utr_length"] = _compute_3p_utr_lengths(cat, resolved_tx)
    else:
        var["gene_id"] = gene_names.astype(str)
        var["transcript_id"] = tx_names.astype(str)
        var["chrom"] = ""
        var["strand"] = ""
        var["polya_position"] = np.nan
        var["utr_length"] = np.nan

    var["ip_motif"] = False
    var["scalpel_id"] = ids.to_numpy()
    var.index = pd.Index([
        f"{g}:{t}" for g, t in zip(var["gene_id"], var["transcript_id"], strict=True)
    ])
    _check_unique_names(var.index, axis="var", source=str(src_file))
    var = var[
        [c for c in VAR_APA_COLS if c in var.columns]
        + [c for c in var.columns if c not in VAR_APA_COLS]
    ]

    obs_index = pd.Index(raw.columns.astype(str))
    _check_unique_names(obs_index, axis="obs", source=str(src_file))
    apa = AnnData(
        X=X,
        obs=pd.DataFrame(index=obs_index),
        var=var,
        layers={"counts": X.copy(), "proportion": proportion_within_gene(X, var["gene_id"].to_numpy())},
    )
    if ldata is None:
        return apa
    ref_cells = list(gene_modality(ldata).obs_names)
    if not set(apa.obs_names) & set(ref_cells):
        msg = (
            f"no overlap between the SCALPEL cells (n={apa.n_obs}) "
            f"and mod['gene'].obs_names (n={len(ref_cells)})"
        )
        raise ValueError(msg)
    full = _reindex_apa_zero_rows(apa, ref_cells)
    ldata.mod["apa"] = full
    return full
