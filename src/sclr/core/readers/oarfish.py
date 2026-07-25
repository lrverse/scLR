"""``sclr.read_*`` reader — oarfish."""

from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping
import numpy as np
from anndata import AnnData
from lrdata import TranscriptCatalog
from sclr.core._reader_utils import (
    _build_anndata,
    _orient_features_by_cells,
    _read_lines,
    _read_mtx,
)


def read_oarfish(
    path: str | Path,
    *,
    prefix: str = "oarfish",
    load_infreps: bool = True,
    catalog: "TranscriptCatalog | None" = None,
    bam_path: "str | Path | None" = None,
    sample_name: "str | None" = None,
    sample_col: str = "sample_name",
    sample_meta: "Mapping[str, Any] | None" = None,
) -> AnnData:
    """Load an oarfish single-cell quantification into a transcript AnnData.

    Quantification-only: returns an :class:`anndata.AnnData` (cells ×
    transcripts), NOT a :class:`LongData`. Feed the result into
    :func:`sclr.pp.refit_quantification` to merge with a
    detection-derived catalog (typically IsoQuant or FLAMES).

    Expected layout (under ``path``)::

        <prefix>.count.mtx[.gz]      # MTX: transcripts × cells (or transposed)
        <prefix>.barcodes.txt        # one barcode per line
        <prefix>.features.txt        # one transcript ID per line
        <prefix>.infreps.npz         # OPTIONAL inferential replicates
                                     # (n_reps, n_cells, n_tx); used by
                                     # weighted_avg refit mode

    Parameters
    ----------
    path
        oarfish output directory.
    prefix
        Filename prefix (default ``"oarfish"``; ``"oarfish.count.mtx"``
        etc.). Some pipelines emit different prefixes; override here.
    load_infreps
        When True, attach inferential replicates as
        ``adata.uns["infreps"]`` (a 3-D array). Silent when no
        ``.infreps.npz`` is found.
    catalog, bam_path
        Not accepted because this reader returns a bare
        :class:`anndata.AnnData`; catalog and BAM provenance belong on
        :class:`~lrdata.LongData`.
    sample_name, sample_col, sample_meta
        ``sample_name`` / ``sample_col`` are stamped onto ``obs`` so
        downstream concat can group by sample. ``sample_meta`` is
        stored under ``uns["sample_meta"]``.

    Returns
    -------
    AnnData
        ``X`` is sparse float32; ``var_names`` = transcript IDs;
        ``obs_names`` = cell barcodes. Optional ``uns["infreps"]``.
        ``var["oarfish_source"]`` records the matrix filename.

    Raises
    ------
    FileNotFoundError
        Required ``.count.mtx`` / ``.barcodes.txt`` / ``.features.txt``
        missing.
    """
    if catalog is not None:
        raise ValueError(
            "read_oarfish returns AnnData and cannot attach a "
            "TranscriptCatalog. Pass catalog= to a LongData-building reader "
            "or to the downstream refit step."
        )
    if bam_path is not None:
        raise ValueError(
            "read_oarfish returns AnnData and cannot store BAM provenance. "
            "Attach BAMs to LongData via the reader's bam_path= or "
            "LongData.add_bam(...)."
        )

    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"oarfish output dir not found: {path}")
    mtx = next(
        (path / f"{prefix}.count.mtx{ext}" for ext in ("", ".gz")
         if (path / f"{prefix}.count.mtx{ext}").exists()),
        None,
    )
    bc = next(
        (path / f"{prefix}.barcodes.txt{ext}" for ext in ("", ".gz")
         if (path / f"{prefix}.barcodes.txt{ext}").exists()),
        None,
    )
    feat = next(
        (path / f"{prefix}.features.txt{ext}" for ext in ("", ".gz")
         if (path / f"{prefix}.features.txt{ext}").exists()),
        None,
    )
    missing = [name for name, p in (
        ("count.mtx", mtx), ("barcodes.txt", bc), ("features.txt", feat)
    ) if p is None]
    if missing:
        raise FileNotFoundError(
            f"read_oarfish: missing {missing} under {path} (prefix={prefix!r})."
        )
    barcodes = _read_lines(bc)
    features = _read_lines(feat)
    raw = _read_mtx(mtx)
    feat_by_cell = _orient_features_by_cells(raw, len(features), len(barcodes))
    ad = _build_anndata(feat_by_cell, barcodes, features)
    ad.var["oarfish_source"] = mtx.name

    if load_infreps:
        npz = path / f"{prefix}.infreps.npz"
        if npz.exists():
            data = np.load(npz)
            arr = None
            if "infreps" in data.files:
                arr = data["infreps"]
            else:
                for key in data.files:
                    cand = data[key]
                    if cand.ndim == 3 and cand.shape[1:] == (len(barcodes), len(features)):
                        arr = cand
                        break
            if arr is not None:
                ad.uns["infreps"] = arr

    if sample_name is not None:
        ad.obs[sample_col] = sample_name
        ad.obs["raw_barcode"] = list(ad.obs_names)
    if sample_meta is not None:
        if sample_name is None:
            raise ValueError(
                "read_oarfish: sample_meta requires sample_name to be set."
            )
        ad.uns.setdefault("sample_meta", {})[sample_name] = dict(sample_meta)

    return ad
