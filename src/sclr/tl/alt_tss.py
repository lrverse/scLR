"""Differential alternative "tss" / "tes" usage between cell groups.

DTU machinery applied to ``mod['tss']`` or ``mod['tes']``. The
mathematical model is identical to :func:`sclr.tl.apa_test` and
:func:`sclr.tl.dtu` — per-gene compositional shift across cell
groups. The only differences from APA are:

  - features are "tss" / "tes" peaks (not polyA sites);
  - the var column carrying genomic position is ``tss_position`` /
    ``tes_position`` rather than ``polya_position``;
  - the result payload key defaults to ``"alt_tss"`` / ``"alt_tes"``.

Both functions are thin modality bindings of
:func:`sclr.tl.apa._composition_test` — the same resolve-counts →
group-by-gene → per-pair χ² / DM-LRT / Fisher → BH-within-pair →
payload pipeline that backs :func:`sclr.tl.apa_test`.

Methods
-------
``"chi2"`` (default)
    Pearson χ² on the (groups × sites) contingency table.
``"dirichlet_multinomial"`` (alias ``"em"``)
    DM-LRT — principled for sparse modalities where most sites have
    few reads.
``"fisher"``
    Fisher's exact on top-K sites + an "other" residual column;
    best for very small read totals.
"""

from __future__ import annotations

from typing import Optional

from lrdata import LongData
from sclr.tl._composition import CompositionMethod, _composition_test


__all__ = ["alt_tss_test", "alt_tes_test"]


#: Retained as the documented name for these functions' ``method``.
AltEndMethod = CompositionMethod


_GENE_ID_HINT = (
    "Build the modality via lr.bam.recover_tss_tes_from_bam(...) (which "
    "always populates gene_id) or attach an AnnData with the column present."
)


def alt_tss_test(
    ldata: LongData,
    groupby: str,
    *,
    method: AltEndMethod = "chi2",
    reference: Optional[str] = None,
    layer: Optional[str] = None,
    min_reads: int = 10,
    min_sites_per_gene: int = 2,
    top_k_sites: int = 10,
    allow_fractional_counts: bool = False,
    key_added: str = "alt_tss",
    copy: bool = False,
) -> Optional[LongData]:
    """Per-gene differential alt-"tss" usage between cell groups.

    Reads ``mod['tss']``; raises if absent. Same compositional test as
    :func:`sclr.tl.apa_test`, on the TSS site matrix instead of polyA
    sites.

    Parameters
    ----------
    ldata
        Container with a ``tss`` modality carrying ``var['gene_id']``.
    groupby
        Cell-group column, resolved from ``ldata.obs`` →
        ``mod['tss'].obs`` → ``mod['gene'].obs``.
    method
        ``"chi2"`` (default) — χ² on the (groups × sites) table.
        ``"dirichlet_multinomial"`` / ``"em"`` — DM-LRT, for sparse or
        overdispersed data. ``"fisher"`` — exact test on top-K sites
        plus an "other" column.
    reference
        If given, one-vs-rest with ``reference`` as ``group_a``.
        ``None`` compares all unordered pairs.
    layer
        Layer on ``mod['tss']``; ``None`` reads ``.X``.
    min_reads
        Per-gene read floor **in each group**; genes below it are
        skipped for that pair and counted in ``summary``.
    min_sites_per_gene
        Skip genes with fewer registered sites than this — a one-site
        test is gene expression, not site choice.
    top_k_sites
        ``method="fisher"`` only: cap the table at the top-K sites by
        pooled count plus an "other" residual.
    allow_fractional_counts
        Accept non-integer counts, for EM output. Rejected together
        with ``method="fisher"``, whose kernel rounds to whole reads.
    key_added
        Key under ``ldata.mod["tss"].uns``.
    copy
        Standard semantics.

    Notes
    -----
    Result lives at ``ldata.mod["tss"].uns[key_added]`` as the canonical
    payload; ``tables["results"]`` is indexed by
    ``(gene_id, group_a, group_b)`` with columns ``statistic`` /
    ``p_value`` / ``p_adj`` / ``delta_pi`` / ``top_site_id`` /
    ``n_sites_tested`` / ``n_reads_a`` / ``n_reads_b`` / ``test_used``.
    Untestable (gene, pair) combinations are absent from the table and
    counted in ``summary``.
    """
    return _composition_test(
        ldata, groupby,
        modality="tss",
        caller="tl.alt_tss_test",
        gene_id_hint=_GENE_ID_HINT,
        method=method, reference=reference, layer=layer,
        min_reads=min_reads, min_sites_per_gene=min_sites_per_gene,
        top_k_sites=top_k_sites,
        allow_fractional_counts=allow_fractional_counts,
        key_added=key_added, copy=copy,
    )


def alt_tes_test(
    ldata: LongData,
    groupby: str,
    *,
    method: AltEndMethod = "chi2",
    reference: Optional[str] = None,
    layer: Optional[str] = None,
    min_reads: int = 10,
    min_sites_per_gene: int = 2,
    top_k_sites: int = 10,
    allow_fractional_counts: bool = False,
    key_added: str = "alt_tes",
    copy: bool = False,
) -> Optional[LongData]:
    """Per-gene differential alt-"tes" (alt-polyA-cleavage) usage between
    cell groups. Symmetric with :func:`alt_tss_test` on ``mod['tes']``.

    Result lives at ``ldata.mod["tes"].uns[key_added]`` with the same
    table schema as :func:`alt_tss_test`.

    Parameters
    ----------
    ldata
        Container with a ``tes`` modality carrying ``var['gene_id']``.
    groupby
        Cell-group column, resolved from ``ldata.obs`` →
        ``mod['tes'].obs`` → ``mod['gene'].obs``.
    method
        As :func:`alt_tss_test`: ``"chi2"``,
        ``"dirichlet_multinomial"`` / ``"em"``, or ``"fisher"``.
    reference
        If given, one-vs-rest with ``reference`` as ``group_a``.
    layer
        Layer on ``mod['tes']``; ``None`` reads ``.X``.
    min_reads, min_sites_per_gene, top_k_sites
        Coverage floors and the Fisher top-K cap, as in
        :func:`alt_tss_test`.
    allow_fractional_counts
        Accept non-integer counts; incompatible with ``method="fisher"``.
    key_added
        Key under ``ldata.mod["tes"].uns``.
    copy
        Standard semantics.
    """
    return _composition_test(
        ldata, groupby,
        modality="tes",
        caller="tl.alt_tes_test",
        gene_id_hint=_GENE_ID_HINT,
        method=method, reference=reference, layer=layer,
        min_reads=min_reads, min_sites_per_gene=min_sites_per_gene,
        top_k_sites=top_k_sites,
        allow_fractional_counts=allow_fractional_counts,
        key_added=key_added, copy=copy,
    )
