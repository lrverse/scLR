"""Export a :class:`~lrdata.LongData` as a sparse bundle + runnable R loader for ``ScIsoX``."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from lrdata import LongData

from sclr._resolvers import (
    gene_modality,
    require_layer,
    resolve_counts_matrix,
    resolve_group_labels,
    resolve_tx_gene_mapping,
)

__all__ = ["scisox_bridge"]


def _check_unique(idx: pd.Index, *, label: str) -> None:
    if idx.has_duplicates:
        dups = list(pd.unique(idx[idx.duplicated()]))[:3]
        msg = f"{label} contains duplicate identifiers (e.g. {dups!r})"
        raise ValueError(msg)


def _coalesce_names(primary: pd.Series | None, fallback: pd.Series) -> np.ndarray:
    """Fill missing or empty strings in ``primary`` from ``fallback`` (Categorical-safe)."""
    fb = fallback.astype(str).to_numpy()
    if primary is None:
        return fb
    s = primary.astype(object)
    vals = s.where(s.notna(), "").astype(str).to_numpy()
    return np.where(vals != "", vals, fb)


def _prepare_matrix(
    ad,
    *,
    counts_layer: str | None,
    input_type: Literal["raw_counts", "normalised"],
    allow_fractional_counts: bool,
) -> sp.csr_matrix:
    """Return a validated sparse CSR numeric matrix without densifying."""
    if input_type == "raw_counts":
        return resolve_counts_matrix(
            ad, counts_layer, require_nonnegative_int=True,
            allow_fractional=allow_fractional_counts, sparse=True,
        )
    raw = require_layer(ad, counts_layer)
    mat = sp.csr_matrix(raw, dtype=np.float32) if sp.issparse(raw) else sp.csr_matrix(np.asarray(raw, dtype=np.float32))
    if mat.data.size:
        if not np.isfinite(mat.data).all():
            msg = f"counts_layer={counts_layer!r} contains NaN or Inf values"
            raise ValueError(msg)
        if float(mat.data.min()) < 0.0:
            msg = f"counts_layer={counts_layer!r} must be non-negative; got min={float(mat.data.min())}"
            raise ValueError(msg)
    return mat


def _write_mtx_gz(path: Path, mat_cells_by_feats: sp.csr_matrix) -> None:
    """Write ``(n_features × n_cells)`` sparse Matrix Market coordinate file (numeric, never pattern)."""
    coo = mat_cells_by_feats.T.tocoo()
    if coo.dtype.kind not in ("i", "u", "f"):
        coo = coo.astype(np.float32)
    with gzip.open(path, "wb") as fh:
        scipy.io.mmwrite(fh, coo)


def _write_lines_gz(path: Path, values: list[str]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(values) + "\n")


def scisox_bridge(
    ldata: LongData,
    out_dir: str | Path,
    *,
    prefix: str = "sclr_export",
    groupby: str | None = None,
    counts_layer: str | None = None,
    input_type: Literal["raw_counts", "normalised"] = "raw_counts",
    allow_fractional_counts: bool = False,
    obs_cols: list[str] | None = None,
    var_cols: list[str] | None = None,
    write_r_loader: bool = True,
) -> dict[str, Path]:
    """Export sparse gene & transcript count matrices and metadata for R's ``ScIsoX::create_scht``.

    Writes gzipped Matrix Market sparse matrices (``n_features × n_cells``,
    loaded directly into R as ``dgCMatrix`` with zero densification), the
    4-column ``transcript_info`` table required by ``ScIsoX::create_scht``
    (``transcript_id``, ``transcript_name``, ``gene_id``, ``gene_name``),
    ``cell_info`` with cell barcodes in column 1 (and ``cell_type`` from
    ``groupby``), and a self-locating R script running ``ScIsoX::create_scht``.

    Parameters
    ----------
    ldata
        Container holding ``mod["gene"]`` and ``mod["transcript"]`` over the same cells.
    out_dir
        Output directory, created only after all inputs validate.
    prefix
        Filename prefix for all exported files.
    groupby
        ``ldata.obs`` or ``mod["gene"].obs`` column exported as ``cell_info$cell_type``
        (required by ``ScIsoX::calculate_isoform_complexity_metrics``).
    counts_layer
        Layer holding counts on both ``gene`` and ``transcript``; ``None`` reads ``.X``.
    input_type
        Forwarded to ``ScIsoX::create_scht(..., input_type=...)``:
        ``"raw_counts"`` (default; validates non-negative integer counts) or
        ``"normalised"`` (non-negative TPM/FPKM; ScIsoX still applies ``log2(x + 1)``).
    allow_fractional_counts
        Accept fractional EM counts (e.g. oarfish) when ``input_type="raw_counts"``.
    obs_cols, var_cols
        Extra columns of ``mod["gene"].obs`` / ``mod["transcript"].var`` to include
        (default: all columns of ``mod["gene"].obs`` and ``mod["transcript"].var``).
    write_r_loader
        Also write ``<prefix>_load.R`` invoking ``ScIsoX::create_scht``.

    Returns
    -------
    dict[str, Path]
        ``{"gene_counts", "genes", "transcript_counts", "transcript_info", "cell_info"[, "loader"]: path}``.
    """
    if input_type not in ("raw_counts", "normalised"):
        msg = f"input_type={input_type!r}; expected 'raw_counts' or 'normalised'"
        raise ValueError(msg)

    gene = gene_modality(ldata)
    tx = ldata.require("transcript")
    _check_unique(gene.obs_names, label="mod['gene'].obs_names")
    _check_unique(tx.obs_names, label="mod['transcript'].obs_names")
    _check_unique(gene.var_names, label="mod['gene'].var_names")
    _check_unique(tx.var_names, label="mod['transcript'].var_names")

    if set(gene.obs_names) != set(tx.obs_names):
        msg = (
            f"mod['gene'] ({gene.n_obs} cells) and mod['transcript'] ({tx.n_obs} cells) "
            "have different cell sets; run sclr.pp.sync(ldata) first"
        )
        raise ValueError(msg)

    # Validate obs_cols / var_cols upfront before creating out_dir.
    obs_extra = gene.obs if obs_cols is None else gene.obs[obs_cols]
    var_extra = tx.var if var_cols is None else tx.var[var_cols]

    gene_X = _prepare_matrix(
        gene, counts_layer=counts_layer, input_type=input_type,
        allow_fractional_counts=allow_fractional_counts,
    )
    tx_X = _prepare_matrix(
        tx, counts_layer=counts_layer, input_type=input_type,
        allow_fractional_counts=allow_fractional_counts,
    )
    if not tx.obs_names.equals(gene.obs_names):
        order = tx.obs_names.get_indexer(gene.obs_names)
        tx_X = tx_X[order, :]

    # Build ScIsoX's required 4-column transcript_info aligned 1:1 with transcript_counts rows.
    tx_ids = pd.Series(tx.var_names.astype(str), index=tx.var_names)
    gene_ids = resolve_tx_gene_mapping(ldata).reindex(tx.var_names).astype(str)
    if (gene_ids == "").any() or gene_ids.isna().any():
        msg = "some transcripts lack a gene_id mapping needed for ScIsoX transcript_info"
        raise ValueError(msg)

    tx_name_src = (
        tx.var["transcript_name"] if "transcript_name" in tx.var.columns
        else (
            ldata.catalog.transcripts["name"].reindex(tx.var_names)
            if ldata.catalog is not None and "name" in ldata.catalog.transcripts.columns
            else None
        )
    )
    gene_name_src = (
        tx.var["gene_name"] if "gene_name" in tx.var.columns
        else (
            gene.var["gene_name"].reindex(gene_ids.to_numpy()).set_axis(tx.var_names)
            if "gene_name" in gene.var.columns
            else (
                ldata.catalog.genes["name"].reindex(gene_ids.to_numpy()).set_axis(tx.var_names)
                if ldata.catalog is not None and "name" in ldata.catalog.genes.columns
                else None
            )
        )
    )
    tx_info = pd.DataFrame({
        "transcript_id": tx_ids.to_numpy(),
        "transcript_name": _coalesce_names(tx_name_src, tx_ids),
        "gene_id": gene_ids.to_numpy(),
        "gene_name": _coalesce_names(gene_name_src, gene_ids),
    })
    gene_var_set = set(gene.var_names.astype(str))
    if not (set(tx_info["gene_id"]) & gene_var_set or set(tx_info["gene_name"]) & gene_var_set):
        msg = (
            "no transcript gene_id/gene_name matches mod['gene'].var_names; "
            "ScIsoX::create_scht requires shared gene identifiers across both matrices"
        )
        raise ValueError(msg)
    for col in var_extra.columns:
        if col not in tx_info.columns:
            tx_info[col] = var_extra[col].to_numpy()

    # Build cell_info: column 1 MUST be cell_id matching matrix colnames (never rownames).
    cell_info = pd.DataFrame({"cell_id": gene.obs_names.astype(str).to_numpy()})
    if groupby is not None:
        cell_info["cell_type"] = resolve_group_labels(ldata, groupby, modality="gene")
    for col in obs_extra.columns:
        if col not in cell_info.columns:
            cell_info[col] = obs_extra[col].to_numpy()
    has_cell_type = (groupby is not None) or ("cell_type" in cell_info.columns)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {
        "gene_counts": out_dir / f"{prefix}_gene_counts.mtx.gz",
        "genes": out_dir / f"{prefix}_genes.tsv.gz",
        "transcript_counts": out_dir / f"{prefix}_transcript_counts.mtx.gz",
        "transcript_info": out_dir / f"{prefix}_transcript_info.tsv.gz",
        "cell_info": out_dir / f"{prefix}_cell_info.tsv.gz",
    }
    _write_mtx_gz(paths["gene_counts"], gene_X)
    _write_lines_gz(paths["genes"], list(gene.var_names.astype(str)))
    _write_mtx_gz(paths["transcript_counts"], tx_X)
    tx_info.to_csv(paths["transcript_info"], sep="\t", index=False, compression="gzip")
    cell_info.to_csv(paths["cell_info"], sep="\t", index=False, compression="gzip")

    if write_r_loader:
        paths["loader"] = out_dir / f"{prefix}_load.R"
        paths["loader"].write_text(
            _R_LOADER.format(
                prefix=prefix,
                gene_counts=paths["gene_counts"].name,
                genes=paths["genes"].name,
                transcript_counts=paths["transcript_counts"].name,
                transcript_info=paths["transcript_info"].name,
                cell_info=paths["cell_info"].name,
                cell_info_arg="cell_info" if has_cell_type else "NULL",
                require_ct_arg="TRUE" if has_cell_type else "FALSE",
                input_type=input_type,
            ),
            encoding="utf-8",
        )
    return paths


_R_LOADER = """# Generated by sclr.ext.scisox_bridge; run with: Rscript {prefix}_load.R
library(Matrix)
library(ScIsoX)

args <- commandArgs(trailingOnly = FALSE)
file_arg <- sub("^--file=", "", args[grep("^--file=", args)])
data_dir <- if (length(file_arg) > 0L) dirname(normalizePath(file_arg[1L])) else "."

read_lines_gz <- function(path) {{
  con <- gzfile(path, open = "rt")
  on.exit(close(con), add = TRUE)
  readLines(con)
}}

gene_ids <- read_lines_gz(file.path(data_dir, "{genes}"))

transcript_info <- read.delim(
  gzfile(file.path(data_dir, "{transcript_info}")),
  check.names = FALSE,
  stringsAsFactors = FALSE
)
for (col in c("transcript_id", "transcript_name", "gene_id", "gene_name")) {{
  transcript_info[[col]] <- as.character(transcript_info[[col]])
}}
rownames(transcript_info) <- transcript_info$transcript_id

cell_info <- read.delim(
  gzfile(file.path(data_dir, "{cell_info}")),
  check.names = FALSE,
  stringsAsFactors = FALSE
)
cell_info[[1L]] <- as.character(cell_info[[1L]])
cell_ids <- cell_info[[1L]]

gene_counts <- methods::as(
  Matrix::readMM(gzfile(file.path(data_dir, "{gene_counts}"))),
  "CsparseMatrix"
)
dimnames(gene_counts) <- list(gene_ids, cell_ids)

transcript_counts <- methods::as(
  Matrix::readMM(gzfile(file.path(data_dir, "{transcript_counts}"))),
  "CsparseMatrix"
)
dimnames(transcript_counts) <- list(transcript_info$transcript_id, cell_ids)

# Optional: inspect QC recommendations before building the SCHT
# qc_rec <- ScIsoX::recommend_qc_parameters(gene_counts)

scht_obj <- ScIsoX::create_scht(
  gene_counts = gene_counts,
  transcript_counts = transcript_counts,
  transcript_info = transcript_info,
  cell_info = {cell_info_arg},
  require_cell_type = {require_ct_arg},
  input_type = "{input_type}"
)
saveRDS(scht_obj, file = file.path(data_dir, "{prefix}_scht.rds"))

# Calculate multidimensional isoform complexity metrics
# (requires cell_type / IntegratedSCHT; pass groupby= to sclr.ext.scisox_bridge):
# tc_results <- ScIsoX::calculate_isoform_complexity_metrics(scht_obj)
# saveRDS(tc_results, file = file.path(data_dir, "{prefix}_complexity.rds"))
message("Built ScIsoX SCHT for {prefix} (", ncol(gene_counts), " cells, ", nrow(transcript_counts), " transcripts).")
"""
