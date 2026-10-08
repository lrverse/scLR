"""``sclr.read_oarfish``."""

from __future__ import annotations

from pathlib import Path

from anndata import AnnData

from sclr.core._reader_utils import _find_triplet, _gz


def read_oarfish(
    path: str | Path,
    *,
    prefix: str = "oarfish",
    sample_name: str | None = None,
    sample_col: str = "sample_name",
) -> AnnData:
    """Load an oarfish single-cell quantification as a cells × transcripts AnnData.

    Expects ``<prefix>.count.mtx[.gz]``, ``<prefix>.barcodes.txt`` and
    ``<prefix>.features.txt`` under ``path``. Feed the result to
    :func:`sclr.pp.refit_quantification`.

    Parameters
    ----------
    path
        oarfish output directory.
    prefix
        Filename prefix.
    sample_name, sample_col
        When given, stamped onto ``obs[sample_col]`` (with ``obs["raw_barcode"]``).

    Returns
    -------
    AnnData with sparse float32 ``X``.
    """
    ad = _find_triplet(
        Path(path), _gz(f"{prefix}.count.mtx"), _gz(f"{prefix}.barcodes.txt"),
        _gz(f"{prefix}.features.txt"), what="oarfish",
    )
    if sample_name is not None:
        ad.obs[sample_col] = sample_name
        ad.obs["raw_barcode"] = list(ad.obs_names)
    return ad
