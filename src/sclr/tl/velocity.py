"""RNA velocity on the gene or transcript modality via scVelo (Bergen 2020)."""

from __future__ import annotations

from typing import Literal, get_args

import numpy as np
from lrdata import LongData

from sclr._scvelo import require_scvelo
from sclr.pp._mudata_utils import safe_copy, safe_update

__all__ = ["gene_velocity", "isoform_velocity"]


VelocityMode = Literal["steady_state", "deterministic", "stochastic", "dynamical"]
_VALID_MODES: tuple[str, ...] = get_args(VelocityMode)


def gene_velocity(
    ldata: LongData,
    *,
    mode: VelocityMode = "steady_state",
    n_neighbors: int = 30,
    use_rep: str | None = "X_pca",
    n_pcs: int | None = 30,
    copy: bool = False,
    **kwargs,
) -> LongData | None:
    """Gene-level RNA velocity.

    Note that :func:`scvelo.pp.moments` normalizes integer ``spliced`` /
    ``unspliced`` layers in place and materializes dense ``Ms`` / ``Mu``
    layers; on large datasets, filter to informative genes first.

    Parameters
    ----------
    ldata
        Container whose ``gene`` modality carries ``unspliced`` and
        ``spliced`` layers (from :func:`sclr.bam.classify_nascent_mature`).
    mode
        scVelo velocity mode; ``"dynamical"`` runs
        :func:`scvelo.tl.recover_dynamics` first.
    n_neighbors
        Neighbours for :func:`scvelo.pp.moments`.
    use_rep
        ``obsm`` key for the moments kNN; ``None`` lets scVelo build a PCA.
    n_pcs
        Components when scVelo builds that PCA.
    copy
        Return a modified copy instead of writing in place.
    **kwargs
        Forwarded to :func:`scvelo.tl.velocity` (a custom ``vkey`` is also
        forwarded to :func:`scvelo.tl.velocity_graph`).

    Returns
    -------
    scVelo writes ``layers["Ms"]`` / ``["Mu"]`` / ``["velocity"]``, the
    per-feature fit columns on ``var`` (``velocity_gamma``,
    ``velocity_genes``, ...) and ``uns["velocity_graph"]`` on
    ``mod["gene"]``. Returns the container when ``copy=True``.
    """
    return _velocity(
        ldata, "gene", mode=mode, n_neighbors=n_neighbors, use_rep=use_rep,
        n_pcs=n_pcs, copy=copy, **kwargs,
    )


def isoform_velocity(
    ldata: LongData,
    *,
    mode: VelocityMode = "steady_state",
    n_neighbors: int = 30,
    use_rep: str | None = "X_pca",
    n_pcs: int | None = 30,
    copy: bool = False,
    **kwargs,
) -> LongData | None:
    """Transcript-level RNA velocity.

    Note that :func:`scvelo.pp.moments` normalizes integer ``spliced`` /
    ``unspliced`` layers in place and materializes dense ``Ms`` / ``Mu``
    layers; on large long-read catalogs, subset to expressed/variable
    transcripts first to avoid dense OOM.

    Parameters
    ----------
    ldata
        Container whose ``transcript`` modality carries ``unspliced`` and
        ``spliced`` layers (from :func:`sclr.bam.classify_nascent_mature`).
    mode
        scVelo velocity mode; ``"dynamical"`` runs
        :func:`scvelo.tl.recover_dynamics` first.
    n_neighbors
        Neighbours for :func:`scvelo.pp.moments`.
    use_rep
        ``obsm`` key for the moments kNN; ``None`` lets scVelo build a PCA.
    n_pcs
        Components when scVelo builds that PCA.
    copy
        Return a modified copy instead of writing in place.
    **kwargs
        Forwarded to :func:`scvelo.tl.velocity` (a custom ``vkey`` is also
        forwarded to :func:`scvelo.tl.velocity_graph`).

    Returns
    -------
    scVelo writes ``layers["Ms"]`` / ``["Mu"]`` / ``["velocity"]``, the
    per-feature fit columns on ``var`` (``velocity_gamma``,
    ``velocity_genes``, ...) and ``uns["velocity_graph"]`` on
    ``mod["transcript"]``. Returns the container when ``copy=True``.
    """
    return _velocity(
        ldata, "transcript", mode=mode, n_neighbors=n_neighbors, use_rep=use_rep,
        n_pcs=n_pcs, copy=copy, **kwargs,
    )


def _velocity(
    ldata: LongData,
    modality: str,
    *,
    mode: str,
    n_neighbors: int,
    use_rep: str | None,
    n_pcs: int | None,
    copy: bool,
    **kwargs,
) -> LongData | None:
    if mode not in _VALID_MODES:
        msg = f"Invalid velocity mode={mode!r}; expected one of {_VALID_MODES!r}."
        raise ValueError(msg)
    scv = require_scvelo()
    src_ad = ldata.require(modality)
    if src_ad.n_obs < 2 or src_ad.n_vars < 1:
        msg = f"mod[{modality!r}] has shape {src_ad.shape}; need at least 2 cells and 1 feature."
        raise ValueError(msg)
    if int(n_neighbors) < 1 or int(n_neighbors) >= src_ad.n_obs:
        msg = f"n_neighbors must be in [1, {src_ad.n_obs - 1}], got {n_neighbors}."
        raise ValueError(msg)
    if use_rep not in (None, "X", "X_pca") and use_rep not in src_ad.obsm:
        have = sorted(map(str, src_ad.obsm.keys()))
        msg = f"mod[{modality!r}].obsm[{use_rep!r}] not found (have: {have})."
        raise ValueError(msg)

    # scVelo skips the moments with a warning when a layer is missing.
    for layer in ("unspliced", "spliced"):
        if layer not in src_ad.layers:
            msg = (
                f"mod[{modality!r}].layers[{layer!r}] is missing or empty; run "
                "sclr.bam.classify_nascent_mature first"
            )
            raise ValueError(msg)
        total = float(src_ad.layers[layer].sum())
        if not np.isfinite(total) or total <= 0.0:
            msg = (
                f"mod[{modality!r}].layers[{layer!r}] is missing, non-finite or empty; run "
                "sclr.bam.classify_nascent_mature first"
            )
            raise ValueError(msg)

    target_ld = safe_copy(ldata) if copy else ldata
    ad = target_ld.require(modality)
    n_vars_before = ad.n_vars
    vkey = kwargs.get("vkey", "velocity")

    scv.pp.moments(ad, n_neighbors=n_neighbors, use_rep=use_rep, n_pcs=n_pcs)
    if mode == "dynamical":
        scv.tl.recover_dynamics(ad)
    scv.tl.velocity(ad, mode=mode, **kwargs)
    scv.tl.velocity_graph(ad, vkey=vkey)
    if ad.n_vars != n_vars_before:
        safe_update(target_ld)
    return target_ld if copy else None
