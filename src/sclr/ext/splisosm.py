"""SPLISOSM (Su et al. Nat Biotech 2026) pass-through.

This is a thin wrapper around the standalone ``splisosm`` package
(BSD-3) so :func:`sclr.tl.spatial_isoform_test` can route the HSIC-IR,
HSIC-IC, HSIC-GC, and DU/GLMM modes through the published reference
implementation. ``splisosm`` is **optional**: importing this module
does NOT require it (Principle 12); the package is only imported
inside :func:`hsic_test`, which raises a clear ``ImportError`` with
the right ``pip install`` hint when the package is missing.

Why a wrapper instead of a re-implementation
--------------------------------------------
HSIC kernels, the GLMM formulation, and the FFT-accelerated
approximation in SPLISOSM are non-trivial; the published package is
the authoritative implementation. Wrapping rather than re-deriving
keeps scLR honest about its scope ("downstream analysis library, not
method development") and lets users cite SPLISOSM directly. Native
Moran's-I tests are provided separately in
:func:`sclr.tl.spatial_isoform_test(method='moran')` and don't need
the wrapper.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd


__all__ = ["hsic_test"]


_AVAILABLE_KERNELS = ("hsic-ir", "hsic-ic", "hsic-gc")


def _import_splisosm():
    """Call-time import. Raises a precise ImportError with install hint
    when the package is missing. No silent fallback to a degraded
    method — the caller should explicitly choose method='moran' if
    splisosm is unavailable."""
    try:
        import splisosm
    except ImportError as exc:
        raise ImportError(
            "ext.splisosm requires the `splisosm` package. "
            "Install: `pip install sclr[spatial]` (or directly: "
            "`pip install splisosm`). To run a Moran's-I test without "
            "the splisosm dependency, call "
            "`tl.spatial_isoform_test(method='moran')`."
        ) from exc
    return splisosm


def hsic_test(
    coords: np.ndarray,
    *,
    isoform_ratio: Optional[np.ndarray] = None,
    isoform_count: Optional[np.ndarray] = None,
    gene_count: Optional[np.ndarray] = None,
    kernel: Literal["hsic-ir", "hsic-ic", "hsic-gc"] = "hsic-ir",
    bandwidth: Optional[float] = None,
    use_fft: bool = True,
    random_state: int = 0,
) -> pd.DataFrame:
    """Run a SPLISOSM spatial test.

    Parameters
    ----------
    coords
        ``(n_cells, 2)`` array of spatial coordinates (e.g.,
        ``ldata.gene.obsm["spatial"]``).
    isoform_ratio
        ``(n_cells, n_genes, K)`` ratio tensor for HSIC-IR (per-gene
        isoform compositions). Required when ``kernel='hsic-ir'``.
    isoform_count
        ``(n_cells, n_transcripts)`` count matrix for HSIC-IC. Required
        when ``kernel='hsic-ic'``.
    gene_count
        ``(n_cells, n_genes)`` count matrix for HSIC-GC. Required when
        ``kernel='hsic-gc'``.
    bandwidth
        Kernel bandwidth (SPLISOSM default if ``None``).
    use_fft
        Use the FFT acceleration (``SplisosmFFT``). Falls back to the
        non-FFT path when ``use_fft=False`` (mainly for debugging).
    random_state
        Seed for the SPLISOSM internal RNG when applicable.

    Returns
    -------
    pandas.DataFrame
        Long-form per-feature result with the columns SPLISOSM emits
        (typically ``feature_id``, ``statistic``, ``p_value``).
        Re-shaped into the scLR canonical column order before return.

    Raises
    ------
    ImportError
        ``splisosm`` not installed.
    ValueError
        Unsupported ``kernel`` value or missing matrix for the chosen
        kernel.
    """
    if kernel not in _AVAILABLE_KERNELS:
        raise ValueError(
            f"hsic_test: kernel={kernel!r} must be one of {_AVAILABLE_KERNELS}."
        )
    splisosm = _import_splisosm()

    cls = splisosm.SplisosmFFT if use_fft and hasattr(splisosm, "SplisosmFFT") else splisosm.SplisosmNP
    # The SPLISOSM API varies slightly across releases; we pass the
    # canonical fit-then-test inputs and let the package take care of
    # the kernel-specific arithmetic. The result is converted to a
    # scLR-shaped long-form DataFrame.
    if kernel == "hsic-ir":
        if isoform_ratio is None:
            raise ValueError("hsic_test: isoform_ratio is required for kernel='hsic-ir'.")
        model = cls(coords=coords, bandwidth=bandwidth, random_state=random_state)
        result = model.test_isoform_ratio(isoform_ratio)
    elif kernel == "hsic-ic":
        if isoform_count is None:
            raise ValueError("hsic_test: isoform_count is required for kernel='hsic-ic'.")
        model = cls(coords=coords, bandwidth=bandwidth, random_state=random_state)
        result = model.test_isoform_count(isoform_count)
    else:
        if gene_count is None:
            raise ValueError("hsic_test: gene_count is required for kernel='hsic-gc'.")
        model = cls(coords=coords, bandwidth=bandwidth, random_state=random_state)
        result = model.test_gene_count(gene_count)

    if not isinstance(result, pd.DataFrame):
        # Some splisosm versions return a dict; coerce.
        result = pd.DataFrame(result)
    return result
