"""``sclr.read_oarfish``."""

from __future__ import annotations

import json
from pathlib import Path

from anndata import AnnData

from sclr.core._reader_utils import _find_triplet, _gz


def _autodetect_prefix(path: Path) -> str:
    prefixes = sorted({
        p.name.removesuffix(".gz").removesuffix(".count.mtx")
        for p in path.glob("*.count.mtx*")
        if p.name.endswith((".count.mtx", ".count.mtx.gz"))
    })
    if not prefixes:
        msg = f"no *.count.mtx[.gz] files under {path}"
        raise FileNotFoundError(msg)
    if len(prefixes) > 1:
        msg = f"multiple oarfish prefixes under {path}: {prefixes!r}; pass prefix="
        raise ValueError(msg)
    return prefixes[0]


def read_oarfish(
    path: str | Path,
    *,
    prefix: str | None = None,
    sample_name: str | None = None,
    sample_col: str = "sample_name",
) -> AnnData:
    """Load an oarfish ``--single-cell`` quantification as a cells × transcripts AnnData.

    Expects ``<prefix>.count.mtx[.gz]`` (cells × transcripts orientation),
    ``<prefix>.barcodes.txt[.gz]`` and ``<prefix>.features.txt[.gz]`` under
    ``path``. If ``<prefix>.meta_info.json`` is present, it is loaded into
    ``uns["oarfish_meta_info"]``. Feed the result to
    :func:`sclr.pp.refit_quantification`.

    Parameters
    ----------
    path
        oarfish output directory.
    prefix
        Filename prefix; auto-detected when a single ``*.count.mtx[.gz]`` is present.
    sample_name, sample_col
        When given, stamped onto ``obs[sample_col]``.

    Returns
    -------
    AnnData with sparse ``float32`` ``X`` and ``obs["raw_barcode"]``.
    """
    path = Path(path)
    prefix = prefix or _autodetect_prefix(path)
    ad = _find_triplet(
        path,
        _gz(f"{prefix}.count.mtx"),
        _gz(f"{prefix}.barcodes.txt"),
        _gz(f"{prefix}.features.txt"),
        what="oarfish",
        orientation="cells_by_features",
    )
    ad.obs["raw_barcode"] = list(ad.obs_names)
    if sample_name is not None:
        ad.obs[sample_col] = sample_name
    meta_path = path / f"{prefix}.meta_info.json"
    if meta_path.is_file():
        ad.uns["oarfish_meta_info"] = json.loads(meta_path.read_text(encoding="utf-8"))
    return ad
