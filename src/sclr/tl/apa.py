"""Differential alternative polyadenylation ("apa") test.

DTU machinery applied to ``mod["apa"]`` polyA-site usage. The
mathematical model is identical to :func:`sclr.tl.dtu` (the within-
gene compositional shift across groups); the only difference is
that features are polyA-sites instead of transcripts, and the
per-gene grouping comes from ``apa.var["gene_id"]``.

Evidence:
  - SCALPEL [38] — "apa" characterization in single-cell long-read,
    EM-derived fractional counts. The DM-LRT path handles fractional
    counts correctly (Dirichlet-Multinomial is defined on
    non-negative reals via continuous parameter, and our MLE uses
    ``scipy.optimize`` which accepts floats).
  - scTaILoR-seq [40] — "apa" in the polyA-site usage analysis arm.

Methods
-------
``"chi2"``
    Pearson χ² on the (groups × polyA-sites) contingency table.
    Fast and the natural default for medium-to-large read totals.

``"dirichlet_multinomial"`` (alias ``"em"``)
    Dirichlet-Multinomial likelihood-ratio of "shared α across
    groups" vs "separate α per group". Principled for sparse "apa"
    matrices where many sites have few reads; handles fractional
    counts from SCALPEL's EM stage.

``"fisher"``
    Fisher's exact on the (groups × top-K polyA-sites) table — uses
    the same top-K + "other" collapsing as :func:`sclr.tl.die`. Best
    for very small totals; cost grows steeply with K and with the
    table total, and unlike ``tl.die(method="auto")`` there is no
    size-based escape hatch.

Shared kernel
-------------
``mod["tss"]`` / ``mod["tes"]`` carry exactly the same contract as
``mod["apa"]`` (count matrix + ``var["gene_id"]``), so
:func:`sclr.tl.alt_tss_test` / :func:`sclr.tl.alt_tes_test` are the
same binding against a different modality key. The driver they share
lives in :mod:`sclr.tl._composition`.
"""

from __future__ import annotations

from typing import Optional

from lrdata import LongData
from sclr.tl._composition import CompositionMethod, _composition_test


__all__ = ["apa_test"]


#: Retained as the documented name for apa_test's ``method``.
APATestMethod = CompositionMethod


def apa_test(
    ldata: LongData,
    groupby: str,
    *,
    method: APATestMethod = "chi2",
    reference: Optional[str] = None,
    layer: Optional[str] = None,
    min_reads: int = 10,
    min_sites_per_gene: int = 2,
    top_k_sites: int = 10,
    allow_fractional_counts: bool = False,
    key_added: str = "apa_test",
    copy: bool = False,
) -> Optional[LongData]:
    """Per-gene differential polyA-site usage between groups.

    Parameters
    ----------
    ldata
        Target :class:`LongData`. ``mod["apa"]`` is required; build
        it with :func:`sclr.read_scalpel` or
        :func:`sclr.bam.recover_apa_from_bam`.
    groupby
        Cell-group column, resolved by :func:`sclr._resolvers.resolve_obs_groups`
        (``ldata.obs`` → ``mod["apa"].obs`` → ``mod["gene"].obs``). Labels
        are compared as strings, so integer / categorical columns work.
    method
        ``"chi2"`` — χ² on (groups × sites) contingency. Default.
        ``"dirichlet_multinomial"`` or ``"em"`` — DM-LRT (handles
        SCALPEL EM-fractional counts and sparse / shallow regimes).
        ``"fisher"`` — Fisher exact on top-K sites + "other" column.
    reference
        If given, one-vs-rest with ``reference`` as ``group_a``.
        ``None`` → all unordered pairs.
    layer
        Layer on ``mod["apa"]`` to read counts from. ``None`` (default)
        reads ``.X``. Must hold non-negative whole counts; ``"proportion"``
        / ``"log1p"`` layers are rejected by the count gate. SCALPEL's
        fractional EM counts need ``allow_fractional_counts=True``.
    min_reads
        Minimum total counts at the gene IN EACH GROUP. Genes below
        threshold on either side are skipped for that comparison and
        counted in ``summary["n_skipped_untestable"]``.
    min_sites_per_gene
        Skip genes with fewer than this many registered polyA sites
        (the test on a single site is meaningless — that's just gene
        expression). Skips are counted in
        ``summary["n_skipped_min_sites"]``.
    top_k_sites
        Only used when ``method="fisher"``: cap the contingency table
        at top-K sites by pooled count, plus an "other" residual
        column (same convention as :func:`sclr.tl.die`).
    allow_fractional_counts
        Accept non-integer counts. Off by default: the integer check is
        what catches a layer that was normalised by mistake. Turn it on
        for SCALPEL / EM output, whose fractions come from splitting a
        read across sites — the Dirichlet-Multinomial likelihood is
        defined on non-negative reals and evaluates it exactly. Rejected
        with ``method="fisher"``, whose kernel rounds to whole reads.
    key_added
        Key under which results land: ``ldata.mod["apa"].uns[key_added]``.
    copy
        Standard semantics.

    Returns
    -------
    LongData or None
        ``ldata`` when ``copy=True``, else ``None``.

    Results
    -------
    ``ldata.mod["apa"].uns[key_added]`` is the canonical payload
    (``params`` / ``source_modality="apa"`` / ``feature_axis="gene"`` /
    ``tables`` / ``summary``) whose ``tables["results"]`` is a DataFrame
    indexed by ``(gene_id, group_a, group_b)`` with columns
    ``statistic``, ``p_value``, ``p_adj`` (BH within each pair),
    ``delta_pi``, ``top_site_id``, ``n_sites_tested``, ``n_reads_a``,
    ``n_reads_b``, ``test_used``.

    A (gene, pair) that fails a coverage filter, or whose contingency
    table is degenerate, is **absent** from the table rather than
    recorded as NaN — so "not in the table" never means "tested and not
    significant". ``summary`` carries the per-reason skip counts.
    """
    return _composition_test(
        ldata, groupby,
        modality="apa",
        caller="tl.apa_test",
        gene_id_hint=(
            "read_scalpel and bam.recover_apa_from_bam both populate it; "
            "if you attached an apa AnnData manually, ensure the column "
            "is present."
        ),
        method=method, reference=reference, layer=layer,
        min_reads=min_reads, min_sites_per_gene=min_sites_per_gene,
        top_k_sites=top_k_sites,
        allow_fractional_counts=allow_fractional_counts,
        key_added=key_added, copy=copy,
    )


# ---------------------------------------------------------------------------
# Shared kernel (also drives tl.alt_tss_test / tl.alt_tes_test)
# ---------------------------------------------------------------------------
