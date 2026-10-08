"""``sclr.read_scalpel``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog

from sclr._resolvers import gene_modality
from sclr.core._reader_utils import _reindex_with_zero_rows


def _resolve_file(path: Path, sample: str | None) -> Path:
    if path.is_file():
        return path
    if sample is not None:
        return path / f"{sample}_APADGE.txt"
    candidates = sorted(path.glob("*_APADGE.txt"))
    if len(candidates) != 1:
        msg = f"found {len(candidates)} *_APADGE.txt files under {path}; pass sample="
        raise (FileNotFoundError if not candidates else ValueError)(
            ("multiple APADGE files: " if candidates else "") + msg
        )
    return candidates[0]


def read_scalpel(
    path: str | Path,
    *,
    sample: str | None = None,
    ldata: LongData | None = None,
    catalog: TranscriptCatalog | None = None,
    int_round: bool = True,
) -> AnnData:
    """Read a SCALPEL ``<sample>_APADGE.txt`` into a cells × polyA-sites AnnData.

    Rows of the file are ``<gene_name>***<transcript_name>`` features and
    columns are cell barcodes.

    Parameters
    ----------
    path
        The ``*_APADGE.txt`` file or its directory.
    sample
        Sample prefix selecting ``<path>/<sample>_APADGE.txt``.
    ldata
        When given, cells are aligned to ``ldata.mod["gene"]`` (missing
        cells get a zero row) and the result is attached as ``mod["apa"]``.
    catalog
        Fills ``gene_id``, ``chrom``, ``strand``, ``polya_position`` and
        ``utr_length`` in ``var`` from the annotation.
    int_round
        Round SCALPEL's fractional ``tr_prob × counts`` to int32.

    Returns
    -------
    AnnData indexed by ``<gene>:<transcript>`` with the
    :data:`sclr.bam.apa.VAR_APA_COLS` ``var`` columns and ``counts`` /
    ``proportion`` layers (proportions are per cell within a gene).
    """
    from sclr.bam.apa import VAR_APA_COLS
    from sclr.pp.normalize import _proportion

    raw = pd.read_csv(_resolve_file(Path(path), sample), sep="\t", index_col=0)
    ids = pd.Series(raw.index.astype(str))
    if not ids.str.contains("***", regex=False).all():
        bad = ids[~ids.str.contains("***", regex=False)]
        msg = f"{len(bad)} row id(s) lack the '***' separator (e.g. {list(bad[:3])!r}); rows must be <gene>***<transcript>"
        raise ValueError(msg)
    parts = ids.str.split(r"\*\*\*", n=1, expand=True)
    gene_names, tx_names = parts[0].to_numpy(), parts[1].to_numpy()

    values = raw.to_numpy().T
    X = sp.csr_matrix(np.round(values).astype(np.int32) if int_round else values.astype(np.float32))

    var = pd.DataFrame({"gene_name": gene_names, "transcript_id": tx_names})
    var["gene_id"] = ""
    var["chrom"] = ""
    var["strand"] = ""
    var["polya_position"] = np.nan
    var["utr_length"] = np.nan
    if catalog is not None:
        if "name" in catalog.genes.columns:
            name_to_id = pd.Series(catalog.genes.index.astype(str), index=catalog.genes["name"].astype(str))
            name_to_id = name_to_id[~name_to_id.index.duplicated(keep="last")]
            var["gene_id"] = name_to_id.reindex(gene_names).fillna("").to_numpy()
        tx = catalog.transcripts.reindex(tx_names)
        var["chrom"] = tx["chrom"].fillna("").astype(str).to_numpy()
        var["strand"] = tx["strand"].fillna("").astype(str).to_numpy()
        var["polya_position"] = np.where(tx["strand"].to_numpy() == "+", tx["end"], tx["start"]).astype(np.float64)
        if catalog.utr is not None and not catalog.utr.empty:
            utr = catalog.utr
            side = next((c for c in ("side", "kind", "type") if c in utr.columns), None)
            if side is not None:
                utr = utr[utr[side].astype(str).str.contains("3", na=False)]
            spans = (utr["end"].astype(int) - utr["start"].astype(int)).clip(lower=0)
            var["utr_length"] = spans.groupby(utr["tx_id"].astype(str)).sum().reindex(tx_names).to_numpy()
    var["ip_motif"] = False
    var["scalpel_id"] = ids.to_numpy()
    var.index = pd.Index([f"{g or gn}:{t}" for g, gn, t in zip(var["gene_id"], gene_names, tx_names, strict=False)])
    var = var[[c for c in VAR_APA_COLS if c in var.columns] + [c for c in var.columns if c not in VAR_APA_COLS]]

    keys = var["gene_id"].where(var["gene_id"] != "", var["gene_name"])
    codes, _ = pd.factorize(keys.to_numpy())
    apa = AnnData(
        X=X, obs=pd.DataFrame(index=pd.Index(raw.columns.astype(str))), var=var,
        layers={"counts": X.copy(), "proportion": _proportion(X, codes)},
    )
    if ldata is None:
        return apa
    ref_cells = list(gene_modality(ldata).obs_names)
    if not set(apa.obs_names) & set(ref_cells):
        msg = f"no overlap between the SCALPEL cells (n={apa.n_obs}) and mod['gene'].obs_names (n={len(ref_cells)})"
        raise ValueError(msg)
    full = _reindex_with_zero_rows(apa, ref_cells)
    ldata.mod["apa"] = full
    return full
