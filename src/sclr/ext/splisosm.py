"""SPLISOSM (Su et al.) spatial isoform tests through the optional ``splisosm`` package."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

__all__ = ["hsic_test"]

_KERNELS = {
    "hsic-ir": ("isoform_ratio", "test_isoform_ratio"),
    "hsic-ic": ("isoform_count", "test_isoform_count"),
    "hsic-gc": ("gene_count", "test_gene_count"),
}


def hsic_test(
    coords: np.ndarray,
    *,
    isoform_ratio: np.ndarray | None = None,
    isoform_count: np.ndarray | None = None,
    gene_count: np.ndarray | None = None,
    kernel: Literal["hsic-ir", "hsic-ic", "hsic-gc"] = "hsic-ir",
    bandwidth: float | None = None,
    use_fft: bool = True,
    random_state: int = 0,
) -> pd.DataFrame:
    """Run one SPLISOSM HSIC test and return its per-feature result table.

    Parameters
    ----------
    coords
        ``(n_cells, 2)`` spatial coordinates.
    isoform_ratio, isoform_count, gene_count
        The input the chosen kernel needs: ``(n_cells, n_genes, K)``
        ratios for ``"hsic-ir"``, ``(n_cells, n_transcripts)`` counts for
        ``"hsic-ic"``, ``(n_cells, n_genes)`` counts for ``"hsic-gc"``.
    kernel
        Which SPLISOSM test to run.
    bandwidth
        Kernel bandwidth (SPLISOSM's default when ``None``).
    use_fft
        Use ``SplisosmFFT`` rather than ``SplisosmNP``.
    random_state
        Seed for SPLISOSM.
    """
    if kernel not in _KERNELS:
        msg = f"kernel={kernel!r}; expected one of {tuple(_KERNELS)}"
        raise ValueError(msg)
    try:
        import splisosm
    except ImportError as exc:
        msg = "hsic_test requires the `splisosm` package (pip install sclr[spatial]); tl.spatial_isoform_test(method='moran') needs no extra"
        raise ImportError(msg) from exc
    name, test = _KERNELS[kernel]
    value = {"isoform_ratio": isoform_ratio, "isoform_count": isoform_count, "gene_count": gene_count}[name]
    if value is None:
        msg = f"{name} is required for kernel={kernel!r}"
        raise ValueError(msg)
    cls = splisosm.SplisosmFFT if use_fft else splisosm.SplisosmNP
    model = cls(coords=coords, bandwidth=bandwidth, random_state=random_state)
    return getattr(model, test)(value)
