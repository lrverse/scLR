"""RNA velocity wrappers — gene-level and isoform-level.

Two public functions, **identical algorithm** (a scVelo delegate),
**different feature axis**:

- :func:`gene_velocity` runs scVelo's kinetic model on
  ``ldata.mod["gene"]`` using ``mod['gene'].layers['unspliced' / 'spliced']``.
  Mirrors a standard scVelo workflow with long-read-derived u/s
  layers. Convenience over algorithmic novelty.

- :func:`isoform_velocity` does the same per-feature operation on
  ``ldata.mod["transcript"]`` — **per-transcript** velocity. This is the long-read
  niche: short reads simply cannot produce per-(cell, transcript)
  unspliced / spliced counts at honest resolution.

Both delegate to scVelo for the actual kinetic fitting and transition
graph construction; scLR's value-add lives upstream in
:func:`sclr.bam.classify_nascent_mature` (which produces the u/s
layers from long-read BAM) and downstream in :mod:`sclr.pl.velocity`
plots that surface isoform-aware views.

scVelo is **optional** — install via ``pip install sclr[velocity]``.
Without it, the entry points raise :class:`ImportError` with the
exact install hint.

Neither entry point filters or renormalizes the modality: scVelo's
``pp.filter_and_normalize`` subsets ``var`` and rewrites ``.X`` in
place, which would silently desynchronize the modality from the rest
of the :class:`~lrdata.LongData`. Do any filtering up front with
:mod:`sclr.pp` instead.

scVelo modes
------------
- ``"steady_state"`` (default): the classical velocity model — fits
  ``γ/β = u/s`` from extreme cells, computes ``v = β·u − γ·s``. Fast
  and stable; suitable for the typical exploratory pass.

- ``"deterministic"`` / ``"stochastic"``: refinements of the
  steady-state model; see :mod:`scvelo.tl.velocity`.

- ``"dynamical"``: full latent-time fit (Bergen 2020). Runs
  :func:`scvelo.tl.recover_dynamics` first (scVelo's dynamical
  velocity requires it), which is substantially slower — multi-minute
  per dataset — but estimates per-(cell, feature) latent time
  (``layers['fit_t']``) and resolves heterogeneous kinetics across
  cell states. **Recommended for the transcript-level path** because
  per-transcript steady-state breaks down more often than per-gene.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd
from anndata import AnnData

from sclr._resolvers import write_uns_payload
from lrdata import LongData


__all__ = ["gene_velocity", "isoform_velocity"]


VelocityMode = Literal["steady_state", "deterministic", "stochastic", "dynamical"]

_MODES = ("steady_state", "deterministic", "stochastic", "dynamical")

# scVelo var columns lifted into the payload's ``fits`` table when present.
# The ``fit_*`` block only exists after mode="dynamical".
_FIT_COLS = (
    "velocity_gamma", "velocity_r2", "velocity_qreg_ratio", "velocity_genes",
    "fit_alpha", "fit_beta", "fit_gamma", "fit_t_", "fit_scaling",
    "fit_std_u", "fit_std_s", "fit_likelihood", "fit_u0", "fit_s0",
    "fit_pval_steady", "fit_steady_u", "fit_steady_s", "fit_variance",
    "fit_r2",
)

# level -> (modality, public caller name, feature id column)
_LEVELS = {
    "gene": ("gene", "tl.gene_velocity", "gene_id"),
    "transcript": ("transcript", "tl.isoform_velocity", "tx_id"),
}


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def gene_velocity(
    ldata: LongData,
    *,
    mode: VelocityMode = "steady_state",
    n_neighbors: int = 30,
    min_shared_counts: int = 20,
    use_rep: Optional[str] = "X_pca",
    n_pcs: Optional[int] = 30,
    fit_offset: bool = False,
    fit_quantile: float = 0.05,
    diff_kinetics: bool = False,
    key_added: str = "gene_velocity",
    copy: bool = False,
) -> Optional[LongData]:
    """Gene-level RNA velocity via :mod:`scvelo`.

    Reads ``ldata.mod["gene"].layers['unspliced']`` and ``['spliced']`` (populated
    by :func:`sclr.bam.classify_nascent_mature` with
    ``aggregate_to_gene=True``), fits scVelo's kinetic model, writes
    per-(cell, gene) ``velocity`` layer back, and lifts the model
    summary into the canonical addon §2.7 payload at
    ``ldata.mod["gene"].uns[key_added]``.

    Parameters
    ----------
    ldata
        Container with a populated gene modality and the u/s layers.
    mode
        scVelo velocity mode. See module docstring; ``"dynamical"``
        adds latent-time inference at meaningful compute cost.
    n_neighbors
        Forwarded to :func:`scvelo.pp.moments`. Per-cell k-NN over
        the gene-level embedding for moment computation.
    min_shared_counts
        Forwarded to :func:`scvelo.tl.velocity`. **scVelo ≥ 0.3 no
        longer declares this argument**: it lands in that function's
        ``**kwargs``, which only ``mode="dynamical"`` consults, so in
        the steady-state family it has no effect. Pre-filter with
        :func:`sclr.pp.filter_genes` / :func:`sclr.pp.filter_transcripts`
        if you need genes dropped before fitting.
    use_rep
        Embedding key on ``ldata.mod["gene"].obsm`` to use for the moments
        k-NN. Default ``"X_pca"``; pass ``None`` to let scvelo build
        a fresh PCA from the spliced layer (slower for large data).
    n_pcs
        Forwarded to :func:`scvelo.pp.moments` when ``use_rep`` is
        ``None`` (or when use_rep doesn't exist and scvelo falls back
        to a fresh PCA).
    fit_offset
        Forwarded to :func:`scvelo.tl.velocity`.
    fit_quantile
        Tail fraction of extreme cells used for the γ regression, in
        ``(0, 0.5)``. Sent to scVelo as ``perc=[100·q, 100·(1−q)]``;
        the default ``0.05`` reproduces scVelo's own ``perc=[5, 95]``.
    diff_kinetics
        Forwarded to :func:`scvelo.tl.velocity` (allows per-cluster
        γ — only meaningful with ``mode="dynamical"`` typically).
    key_added
        Key written into ``ldata.mod["gene"].uns[key_added]``.
    copy
        Standard scLR semantics.

    Returns
    -------
    ``ldata`` (or a copy when ``copy=True``); ``None`` otherwise. The
    in-place mutations are:

    - ``ldata.mod["gene"].layers["velocity"]`` — per-(cell, gene) velocity
        estimate written by :func:`scvelo.tl.velocity`.
    - Moment layers ``Mu`` / ``Ms`` and the velocity graph in ``uns``,
        written by scVelo; with ``mode="dynamical"`` also the
        :func:`scvelo.tl.recover_dynamics` output (``layers['fit_t']``,
        ``layers['fit_tau']``, the ``fit_*`` var columns).
    - Per-gene ``var`` columns written by scVelo (``velocity_gamma``,
        ``velocity_r2``, ``velocity_genes``, …) — left in place for
        direct scVelo-compatible inspection.
    - ``ldata.mod["gene"].uns[key_added]`` — addon §2.7 payload with keys
        ``params`` (echo of the resolved knob set), ``summary``
        (``n_features_total``, ``n_features_kept``, ``n_cells``,
        ``mode``), and ``tables['fits']`` — a per-gene DataFrame indexed
        by ``gene_id`` carrying whichever of ``velocity_gamma`` /
        ``velocity_r2`` / ``velocity_qreg_ratio`` / ``velocity_genes`` /
        the ``fit_*`` block scVelo actually wrote. Missing columns are
        omitted rather than NaN-padded.

    Raises
    ------
    ImportError
        scVelo not installed — install via ``pip install sclr[velocity]``.
    ValueError
        ``mod['gene']`` missing required ``unspliced`` / ``spliced``
        layers; either layer sums to zero; ``mode`` not one of
        ``{"steady_state", "deterministic", "stochastic", "dynamical"}``;
        ``fit_quantile`` outside ``(0, 0.5)``.
    """
    if copy:
        ldata = ldata.copy()
    _run_velocity(
        ldata=ldata,
        level="gene",
        mode=mode,
        n_neighbors=n_neighbors,
        min_shared_counts=min_shared_counts,
        use_rep=use_rep,
        n_pcs=n_pcs,
        fit_offset=fit_offset,
        fit_quantile=fit_quantile,
        diff_kinetics=diff_kinetics,
        key_added=key_added,
    )
    return ldata if copy else None


def isoform_velocity(
    ldata: LongData,
    *,
    mode: VelocityMode = "steady_state",
    n_neighbors: int = 30,
    min_shared_counts: int = 20,
    use_rep: Optional[str] = "X_pca",
    n_pcs: Optional[int] = 30,
    fit_offset: bool = False,
    fit_quantile: float = 0.05,
    diff_kinetics: bool = False,
    key_added: str = "isoform_velocity",
    copy: bool = False,
) -> Optional[LongData]:
    """Transcript-level RNA velocity via :mod:`scvelo` — long-read niche.

    Reads ``ldata.mod["transcript"].layers['unspliced']`` and ``['spliced']``
    (populated by :func:`sclr.bam.classify_nascent_mature` directly,
    without ``aggregate_to_gene``), fits scVelo per-transcript, writes
    per-(cell, transcript) ``velocity`` layer, and lifts the model
    summary into the addon §2.7 payload at
    ``ldata.mod["transcript"].uns[key_added]``.

    Caveats specific to per-transcript velocity
    -------------------------------------------
    - **Sparser than gene-level**: each transcript has fewer cells with
      simultaneously non-zero u and s, so more transcripts fail
      scVelo's ``min_r2`` / likelihood gates and drop out of
      ``var['velocity_genes']``.
    - **Multi-intron splicing approximation**: scVelo's single-step
      ``β·u − γ·s`` model lumps multiple introns into one rate. This
      approximation applies at both gene and transcript level — it's
      not worse here, but it's not better either.
    - **Stable IR confound**: see
      :func:`sclr.bam.classify_nascent_mature` caveat — "unspliced"
      conflates transient pre-mRNA and biologically retained introns.
      Filter by stable-IR catalog downstream when interpreting.

    Parameters
    ----------
    ldata
        Container with a ``transcript`` modality carrying
        ``unspliced`` / ``spliced`` layers — from
        :func:`sclr.bam.classify_nascent_mature` with
        ``aggregate_to_gene=False``.
    mode
        scVelo velocity mode. ``"dynamical"`` is **recommended here**:
        per-transcript steady-state breaks down more often than
        per-gene, at the cost of a much slower fit.
    n_neighbors
        Neighbour count for :func:`scvelo.pp.moments`.
    min_shared_counts
        Forwarded to :func:`scvelo.tl.velocity`; only ``"dynamical"``
        consults it. Pre-filter with :func:`sclr.pp.filter_transcripts`
        if you need transcripts dropped before fitting.
    use_rep
        ``obsm`` key for the moments k-NN. ``None`` lets scVelo build a
        fresh PCA.
    n_pcs
        Component count when a fresh PCA is built.
    fit_offset, diff_kinetics
        Forwarded to :func:`scvelo.tl.velocity`.
    fit_quantile
        Tail fraction of extreme cells for the γ regression, in
        ``(0, 0.5)``; the default reproduces scVelo's ``perc=[5, 95]``.
    key_added
        Key under ``ldata.mod["transcript"].uns``.
    copy
        Standard scLR semantics.

    See Also
    --------
    gene_velocity : The same fit on the gene modality.

    Returns
    -------
    ``ldata`` (or a copy when ``copy=True``); ``None`` otherwise.
    Mutations mirror :func:`gene_velocity` exactly, but on
    ``ldata.mod["transcript"]``:

    - ``ldata.mod["transcript"].layers["velocity"]`` — per-(cell, transcript) velocity.
    - Per-transcript ``var`` columns written by scVelo.
    - ``ldata.mod["transcript"].uns[key_added]`` — addon §2.7 payload. The fits
        table is indexed by ``tx_id`` (transcript identifier) — see
        :func:`gene_velocity` for the full column list (identical, the
        only difference is the index name).

    Raises
    ------
    ImportError
        scVelo not installed — install via ``pip install sclr[velocity]``.
    ValueError
        ``mod['transcript']`` missing required ``unspliced`` /
        ``spliced`` layers; either layer sums to zero; ``mode``
        unknown; ``fit_quantile`` outside ``(0, 0.5)``.
    """
    if copy:
        ldata = ldata.copy()
    _run_velocity(
        ldata=ldata,
        level="transcript",
        mode=mode,
        n_neighbors=n_neighbors,
        min_shared_counts=min_shared_counts,
        use_rep=use_rep,
        n_pcs=n_pcs,
        fit_offset=fit_offset,
        fit_quantile=fit_quantile,
        diff_kinetics=diff_kinetics,
        key_added=key_added,
    )
    return ldata if copy else None


# ---------------------------------------------------------------------------
# Shared scVelo pipeline
# ---------------------------------------------------------------------------


def _run_velocity(
    *,
    ldata: LongData,
    level: str,
    mode: VelocityMode,
    n_neighbors: int,
    min_shared_counts: int,
    use_rep: Optional[str],
    n_pcs: Optional[int],
    fit_offset: bool,
    fit_quantile: float,
    diff_kinetics: bool,
    key_added: str,
) -> None:
    """Single source of truth for the scVelo pipeline at any level."""
    modality, caller, feature_id_col = _LEVELS[level]
    if mode not in _MODES:
        raise ValueError(
            f"{caller}: mode={mode!r}; expected one of {_MODES}."
        )
    if not (0.0 < fit_quantile < 0.5):
        raise ValueError(
            f"{caller}: fit_quantile={fit_quantile!r}; expected 0 < q < 0.5 "
            "(it is the tail fraction of extreme cells used for the γ fit)."
        )
    scv = _import_scvelo()
    if modality not in ldata.mod:
        raise ValueError(f"{caller} requires modality {modality!r}.")
    ad = ldata.mod[modality]
    _check_velocity_layers(ad, caller=caller)

    # scVelo mutates the AnnData in place, and our LongData's modality AnnData
    # is exactly the one we want mutated — that lands the velocity layer right
    # where users expect to read it. Nothing here subsets var, so the
    # AlignedModDict / MuData indices stay valid.
    scv.pp.moments(ad, n_neighbors=n_neighbors, use_rep=use_rep, n_pcs=n_pcs)
    if mode == "dynamical":
        scv.tl.recover_dynamics(ad)
    scv.tl.velocity(
        ad,
        mode=mode,
        min_shared_counts=min_shared_counts,
        fit_offset=fit_offset,
        perc=[100.0 * fit_quantile, 100.0 * (1.0 - fit_quantile)],
        diff_kinetics=diff_kinetics,
    )
    scv.tl.velocity_graph(ad)

    _lift_scvelo_payload(
        ad=ad,
        key_added=key_added,
        level=level,
        feature_id_col=feature_id_col,
        params={
            "mode": mode,
            "n_neighbors": n_neighbors,
            "min_shared_counts": min_shared_counts,
            "use_rep": use_rep,
            "n_pcs": n_pcs,
            "fit_offset": fit_offset,
            "fit_quantile": fit_quantile,
            "diff_kinetics": diff_kinetics,
        },
    )


def _import_scvelo():
    """Import scVelo, raise ImportError pointing at the extras group otherwise."""
    try:
        import scvelo as scv
    except ImportError as exc:
        raise ImportError(
            "tl.{gene,isoform}_velocity require scvelo. Install via "
            "`pip install sclr[velocity]` (pulls scvelo>=0.3)."
        ) from exc
    return scv


def _check_velocity_layers(ad: AnnData, *, caller: str) -> None:
    """Validate that u/s layers exist and are non-empty."""
    for layer in ("unspliced", "spliced"):
        if layer not in ad.layers:
            raise ValueError(
                f"{caller}: required layer {layer!r} not present. Run "
                "sclr.bam.classify_nascent_mature(ldata, ...) "
                "first — that populates both 'unspliced' and 'spliced'."
            )
    u_total = float(ad.layers["unspliced"].sum())
    s_total = float(ad.layers["spliced"].sum())
    if u_total <= 0 or s_total <= 0:
        raise ValueError(
            f"{caller}: layers['unspliced'].sum()={u_total:g}, "
            f"layers['spliced'].sum()={s_total:g}. At least one is "
            "empty — the BAM walk produced no usable molecules. Check "
            "that the BAM was correctly classified."
        )


def _lift_scvelo_payload(
    *,
    ad: AnnData,
    key_added: str,
    level: str,
    feature_id_col: str,
    params: dict,
) -> None:
    """Bundle scVelo's per-feature fits into the addon §2.7 payload.

    scVelo writes its coefficients as ``var`` columns (``velocity_gamma``,
    ``velocity_r2``, the ``velocity_genes`` "kept after fitting" mask, plus
    the ``fit_*`` block under ``mode="dynamical"``). Whichever of
    :data:`_FIT_COLS` are present get lifted into a tidy per-feature frame
    and surfaced via :func:`write_uns_payload`.
    """
    present = [c for c in _FIT_COLS if c in ad.var.columns]
    fits = ad.var[present].copy()
    fits.index = pd.Index(ad.var_names.astype(str), name=feature_id_col)

    write_uns_payload(
        ad,
        key_added,
        params=params,
        tables={"fits": fits},
        source_modality=level,
        feature_axis=level,
        summary={
            "n_features_total": int(ad.n_vars),
            "n_features_kept": (
                int(np.asarray(fits["velocity_genes"]).sum())
                if "velocity_genes" in fits.columns else None
            ),
            "n_cells": int(ad.n_obs),
            "mode": params["mode"],
        },
    )
