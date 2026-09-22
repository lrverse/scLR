"""Per-(cell, transcript) nascent / mature classification from long reads.

This module is the long-read **data foundation** for RNA velocity at
isoform resolution. It walks the BAM and, for every alignment, decides
whether the molecule is:

- **spliced** (mature) — every annotated intron of its best-matching
  transcript that the read **spans** has been excised
  (the CIGAR-N gap matches the catalog intron coordinates), OR
- **unspliced** (nascent-like) — at least one of those spanned introns
  is **retained** (the read aligns continuously through it, no CIGAR-N
  gap at that position).

Why a custom read → transcript scoring (not the Jaccard from
``bam.assign_reads_to_transcripts``)
---------------------------------------------------------------------
Jaccard scoring assumes the read's intron set roughly matches the
transcript's intron set. That works for **mature** reads — but
**nascent** reads have a CIGAR-N intron set that is a *strict subset*
of the transcript's, so their Jaccard is low and they'd be dropped as
"novel". Since the nascent reads are exactly what we want to count for
velocity, we use a **containment-based** scoring instead:

  - A read R is **compatible** with transcript T iff every intron R
    splices is present in T's annotated intron set
    (``r_set ⊆ T_introns``).
  - Among compatible Ts, pick the one the read leaves the **fewest
    retained** spanned introns on (``|T_spanned − r_set|``, the most
    mature explanation of the alignment); then the one whose spanned
    introns the read most exhaustively splices (``|r_set ∩ T_spanned|``);
    then the one with the most annotated introns.

This contract:

- Accepts fully-mature reads (Jaccard = 1) cleanly.
- Accepts partially-spliced reads (some introns retained) cleanly.
- Rejects reads whose CIGAR-N introns aren't all present in any
  annotated transcript — those are genuinely novel.
- Calls a read **mature whenever some compatible transcript explains it
  as fully spliced** (isoform-ambiguity parsimony). Where one isoform's
  intron lies inside another isoform's exon, a read aligned continuously
  through that region is a mature molecule of the second isoform *or* a
  nascent molecule of the first; the two are indistinguishable, and the
  mature reading is the one the annotation supports without an extra
  event. Ranking by "most annotated introns" would instead call every
  such read unspliced. Reads whose compatible transcripts disagree on
  retention are counted in ``n_reads_ambiguous_retention``. The rule
  also means that a transcript annotated *with* an intron retained
  (GENCODE ``retained_intron``) absorbs reads retaining that intron as
  mature — drop such transcripts from the modality before calling if
  intron retention itself is the signal of interest.

The two layer names — ``"unspliced"`` / ``"spliced"`` — are chosen to
match scVelo's expected schema verbatim, so the produced
:class:`~anndata.AnnData` can be handed to scVelo without any
rename / repackage step. See :func:`sclr.tl.isoform_velocity` /
:func:`sclr.tl.gene_velocity` for the wrapper that consumes these
layers.

Honest caveat — "retained" ≠ "transient pre-mRNA"
-------------------------------------------------
A long read that aligns continuously through an annotated intron has
**three possible biological origins**:

1. **Transient pre-mRNA** captured mid-transcription before splicing
   completed — this is exactly what scVelo's ``u`` represents.
2. **Stably retained intron** (regulated IR / detained intron) —
   the mRNA is mature but biologically carries the intron. scVelo's
   kinetic model treats this incorrectly as ``u``.
3. **Sequencing / alignment noise.**

The default classifier conflates (1) and (2). When the user provides
a list of biologically detained introns via the ``exclude_detained_introns``
argument, the classifier **subtracts** detained introns from the
retained set per read; a read becomes ``spliced`` (mature) iff every
remaining retained intron is detained. Source lists for the human /
mouse detained-intron catalogue: Boutz *Genes Dev* 2015 supplementary
tables; ENCODE detained-intron registries; GTEx IR atlas. Filtering
attenuates but does not eliminate the noise from category (3) — those
require alignment-quality filtering upstream.

What "spans" means
------------------
For a read R with alignment span ``[r_start, r_end]`` (1-based inclusive)
and a transcript T with annotated intron set ``I_T``:

- An intron ``(s, e) ∈ I_T`` is **spanned** iff ``r_start ≤ s`` AND
  ``e ≤ r_end`` — that is, the read covers both flanks of the intron.
- A read with **zero spanned introns** (e.g. covers a single exon
  only) cannot be classified and is **dropped** from this analysis.
- A read with ``≥ 1`` spanned intron is classified as **spliced** iff
  every spanned intron's exact (start, end) coordinate appears in the
  read's CIGAR-N set; otherwise **unspliced**.
- An intron that the read's alignment **enters without spanning** — the
  read starts or ends inside it, with at least ``_PARTIAL_INTRON_MIN_BP``
  aligned bases in the intron — is a retained intron of that transcript
  too: the molecule carries intronic sequence. A 3′-anchored read whose
  5′ end lies in an intron is the common case. Smaller overlaps are
  alignment slop at the read end and are ignored.

Per-(cell, UMI) majority vote
-----------------------------
Multiple reads can share a (cell, UMI) — PCR duplicates or
multi-pass re-sequencing. They represent the same molecule, so their
nascent/mature call **should** agree. When the per-(cell, UMI)
cluster has conflicting reads we take the **majority vote**, ties
broken toward ``mature`` (the conservative choice — under-counting
nascent is preferable to over-counting it).
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from sclr.bam._resolve import resolve_bam_context
from sclr.bam._io import iter_reads, open_bam
from sclr.bam._pysam import require_pysam
from sclr.bam.junction import _iter_introns
from sclr.bam.read_assignment import _build_per_gene_tx_intron_sets
from lrdata import LongData
from sclr._resolvers import gene_modality


__all__ = ["classify_nascent_mature"]

#: Aligned bases a read must have inside an intron it does not span for the
#: intron to count as retained under that transcript; smaller overlaps are
#: alignment slop at a read end.
_PARTIAL_INTRON_MIN_BP = 10


def classify_nascent_mature(
    ldata: LongData,
    sample_col: str = "sample_name",
    *,
    genes: Optional[Sequence[str]] = None,
    exclude_detained_introns: Optional[Union[str, Path, pd.DataFrame]] = None,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    min_intron_size: int = 30,
    min_reads_per_umi: int = 1,
    partial_intron_min_bp: int = _PARTIAL_INTRON_MIN_BP,
    aggregate_to_gene: bool = True,
    write: bool = True,
) -> tuple[AnnData, Optional[AnnData]]:
    """Walk BAM(s) and produce per-(cell, transcript) ``unspliced`` / ``spliced`` layers.

    Algorithm
    ---------
    1. Per gene G in the catalog: fetch reads overlapping G's locus.
    2. Per read R: derive its CIGAR-N intron set ``r_set`` and
       alignment span ``[r_start, r_end]``.
    3. **Containment-based best-match** to a transcript:
       - R is *compatible* with transcript T iff every intron in
         ``r_set`` appears in T's annotated intron set
         (``r_set ⊆ T_introns``) and R overlaps at least one exon of T.
         A read lying wholly inside an intron of every candidate carries
         no isoform evidence and is dropped
         (``n_reads_intronic_only``).
       - Among compatible Ts, pick the one R leaves the fewest
         retained spanned introns on (``|T_spanned − r_set|``); then the
         largest ``|r_set ∩ T_spanned|``; then the most annotated
         introns. A read some compatible T explains as fully spliced is
         mature (see the module docstring on isoform ambiguity).
       - Reads with **no compatible transcript** (novel introns) are
         dropped.
    4. Of T_R's annotated introns, take the subset **spanned** by R
       (``r_start ≤ s and e ≤ r_end``) and the subset R **enters**
       without spanning (an end of the alignment inside the intron, ≥
       ``partial_intron_min_bp`` aligned bases in it). If both are empty
       → discard (uninformative single-exon span). Otherwise: if every
       spanned intron is in ``r_set`` and no intron is entered →
       ``spliced``; else ``unspliced``.
    5. Per (cell, UMI, T_R): collect votes across all reads; emit
       one molecule with the majority class (ties → ``spliced``).
       Skip the (cell, UMI) cluster if it has fewer than
       ``min_reads_per_umi`` valid reads.
    6. Per (cell, T_R): sum molecules across UMIs → ``spliced`` and
       ``unspliced`` layers.

    Parameters
    ----------
    sample_col
        Column in ``ldata.obs`` naming which BAM each cell came from.
        Resolved against ``ldata.bams``; the default suits a
        single-sample container.
    ldata
        :class:`LongData` with a :class:`TranscriptCatalog` and a
        ``transcript`` modality. Cells come from
        ``ldata.mod["gene"].obs_names``. The transcript modality's
        ``var_names`` define the feature axis of the output layers —
        transcripts absent from the modality are skipped silently
        (they won't have a place in the output matrix).
    genes
        Optional subset of gene IDs from the catalog to process.
        ``None`` walks every gene in the catalog.
    exclude_detained_introns
        Biologically retained introns to **exclude from the nascent
        signal**. When a read's set of retained introns is fully
        covered by this set, the read is re-classified as ``spliced``
        — the retention is mature-state biology, not transient
        pre-mRNA. A read with mixed (detained + non-detained)
        retention stays ``unspliced`` (the non-detained intron is
        still un-processed). Accepted forms:

        - ``None`` (default) — no filter; all retention is counted as
          nascent (the v0.2 baseline).
        - ``str`` / :class:`~pathlib.Path` — path to a BED-like file
          (whitespace-separated, no header). Cols 1-3 read as
          ``chrom`` / ``start`` / ``end`` (BED-style: 0-based,
          half-open); any further cols are ignored.
        - :class:`~pandas.DataFrame` — must have columns ``chrom``,
          ``start``, ``end`` in the same BED-style coordinate system.

        Coordinates are converted internally to scLR's 1-based
        intronic-inclusive convention. Chrom names must match the
        catalog's chrom convention (e.g. both ``"chr1"`` or both
        ``"1"``); a 0-hit-count after filtering surfaces a
        ``UserWarning`` strongly suggesting a chrom-name mismatch.
    cb_tag, ub_tag
        SAM tags carrying the cell barcode and UMI. 10x default
        ``CB`` / ``UB``; sicelore-2 long-read uses ``BC`` / ``U8``.
    min_mapq
        Per-read MAPQ floor.
    min_intron_size
        CIGAR-N gaps smaller than this are not treated as introns
        (small indels). Matches the
        :func:`bam.assign_reads_to_transcripts` default.
    min_reads_per_umi
        Drop (cell, UMI) clusters with fewer than this many valid
        reads. The validity filter is the same one used by step 4
        (best-match passes, spans ≥ 1 of T_R's introns).
    partial_intron_min_bp
        Aligned bases a read must have inside an intron it enters without
        spanning for that intron to count as retained under the
        transcript. Default 10 — smaller overlaps are alignment slop at a
        read end. Raise it on noisy read ends; ``0`` disables the rule.
    aggregate_to_gene
        When True (default), **also** populate
        ``ldata.mod["gene"].layers['unspliced']`` and ``['spliced']`` by
        summing transcript-level counts per gene. This gives users a
        ready-to-go gene-level :func:`scvelo.tl.velocity` view.
    write
        When True (default), attach the resulting layers in place
        (and ``ldata.uns["nascent_mature_metrics"]``). The function
        always returns the populated AnnData(s) regardless.

    Returns
    -------
    tuple
        ``(tx_anndata, gene_anndata_or_none)`` — the transcript-level
        AnnData carrying the new layers; second element is the
        gene-level AnnData when ``aggregate_to_gene=True``, else
        ``None``.

    Raises
    ------
    ValueError
        ``ldata`` has no catalog (intron sets unavailable).
    ValueError
        Transcript modality not present (raised by
        :meth:`LongData.require`).
    ValueError
        ``genes`` references unknown IDs; ``min_reads_per_umi < 1``;
        BAM provenance is missing; ``aggregate_to_gene=True`` and the
        transcript modality lacks a ``var['gene_id']`` column;
        ``exclude_detained_introns`` failed parsing (see
        :func:`_parse_detained_introns`).
    FileNotFoundError
        ``exclude_detained_introns`` path does not exist.

    Warns
    -----
    UserWarning
        ``exclude_detained_introns`` was supplied with at least one
        entry, at least one read was classified, but zero detained
        introns ever matched a read's retained-intron set. Almost
        always a chrom-naming mismatch between the detained-intron
        source and the catalog (e.g. ``'chr1'`` vs ``'1'``).
    """
    require_pysam()
    if min_reads_per_umi < 1:
        raise ValueError(
            f"classify_nascent_mature: min_reads_per_umi="
            f"{min_reads_per_umi}; must be ≥ 1."
        )
    if not (ldata.catalog is not None):
        raise ValueError(
            "classify_nascent_mature: ldata has no catalog — needed for "
            "per-transcript intron sets. Attach via "
            "ldata.catalog = TranscriptCatalog.from_gtf(...)."
        )
    if "transcript" not in ldata.mod:

        raise ValueError("bam.classify_nascent_mature" + f" requires modality {'transcript'!r}.")

    cat = ldata.catalog
    tx_ad = ldata.mod["transcript"]
    tx_in_modality = set(tx_ad.var_names.astype(str))

    if genes is None:
        gene_list = [str(g) for g in cat.genes.index]
    else:
        gene_list = [str(g) for g in genes]
        unknown = [g for g in gene_list if g not in cat.genes.index]
        if unknown:
            raise ValueError(
                f"classify_nascent_mature: {len(unknown)} unknown gene_id(s) "
                f"(first: {unknown[:3]!r})."
            )

    gene_tx_introns = _build_per_gene_tx_intron_sets(cat, gene_list)
    # Restrict to transcripts that exist in the modality — others have
    # nowhere to go in the output matrix.
    for gene_id, tx_map in list(gene_tx_introns.items()):
        kept = {t: s for t, s in tx_map.items() if t in tx_in_modality}
        if kept:
            gene_tx_introns[gene_id] = kept
        else:
            gene_tx_introns.pop(gene_id)

    detained_by_chrom = _parse_detained_introns(exclude_detained_introns)

    ctx = resolve_bam_context(ldata, sample_col=sample_col)
    n_cells = ctx.n_cells
    tx_names = list(tx_ad.var_names.astype(str))
    tx_to_idx = {t: i for i, t in enumerate(tx_names)}
    n_tx = len(tx_names)

    # LIL is fast for incremental writes; convert to CSR at the end.
    unspliced = sp.lil_matrix((n_cells, n_tx), dtype=np.int32)
    spliced = sp.lil_matrix((n_cells, n_tx), dtype=np.int32)
    metrics: dict[str, int] = defaultdict(int)

    for bam_path in ctx.paths:
        with open_bam(bam_path, cb_tag=cb_tag, ub_tag=ub_tag) as bh:
            chrom_user_set = {
                str(cat.genes.loc[g, "chrom"]) for g in gene_tx_introns
            }
            chrom_map = bh.chrom_map(chrom_user_set)
            for gene_id, tx_intron_sets in gene_tx_introns.items():
                gene_row = cat.genes.loc[gene_id]
                chrom_user = str(gene_row["chrom"])
                bam_chrom = chrom_map.get(chrom_user)
                if bam_chrom is None:
                    metrics[f"gene_chrom_unmapped:{chrom_user}"] += 1
                    continue
                gene_start_1b = int(gene_row["start"])
                gene_end_1b = int(gene_row["end"])
                fetch_start = max(0, gene_start_1b - 1)
                fetch_end = gene_end_1b

                _walk_gene(
                    bh=bh,
                    bam_chrom=bam_chrom,
                    fetch_start=fetch_start, fetch_end=fetch_end,
                    tx_intron_sets=tx_intron_sets,
                    bam_bc_to_cell=ctx.bc_map_for(bam_path),
                    cell_to_idx=ctx.cell_to_idx,
                    tx_to_idx=tx_to_idx,
                    min_mapq=min_mapq,
                    min_intron_size=min_intron_size,
                    min_reads_per_umi=min_reads_per_umi,
                    detained_for_chrom=(
                        detained_by_chrom.get(chrom_user, frozenset())
                        if detained_by_chrom is not None else None
                    ),
                    unspliced=unspliced, spliced=spliced,
                    metrics=metrics,
                
                    partial_intron_min_bp=partial_intron_min_bp,)

    unspliced_csr = sp.csr_matrix(unspliced)
    spliced_csr = sp.csr_matrix(spliced)

    summary_metrics = {
        "n_reads_seen": int(metrics.get("reads_seen", 0)),
        "n_reads_no_cb": int(metrics.get("reads_no_cb", 0)),
        "n_reads_unknown_cell": int(metrics.get("reads_unknown_cell", 0)),
        "n_reads_low_mapq": int(metrics.get("reads_low_mapq", 0)),
        "n_reads_novel_introns": int(metrics.get("reads_novel_introns", 0)),
        "n_reads_no_spanned_intron": int(
            metrics.get("reads_no_spanned_intron", 0)
        ),
        "n_reads_intronic_only": int(metrics.get("reads_intronic_only", 0)),
        "n_reads_classified": int(metrics.get("reads_classified", 0)),
        "n_reads_ambiguous_retention": int(
            metrics.get("reads_ambiguous_retention", 0)
        ),
        "n_molecules_emitted": int(metrics.get("molecules_emitted", 0)),
        "n_molecules_spliced": int(metrics.get("molecules_spliced", 0)),
        "n_molecules_unspliced": int(metrics.get("molecules_unspliced", 0)),
        "n_molecules_below_min_reads": int(
            metrics.get("molecules_below_min_reads", 0)
        ),
        "n_reads_rescued_by_detained_filter": int(
            metrics.get("reads_rescued_by_detained_filter", 0)
        ),
        "n_detained_introns_provided": (
            sum(len(s) for s in detained_by_chrom.values())
            if detained_by_chrom is not None else 0
        ),
        "n_detained_intron_hits": int(
            metrics.get("detained_intron_hits", 0)
        ),
    }

    # If the user provided a filter but zero detained introns ever
    # matched a read's retained set, that's almost certainly a
    # chrom-naming mismatch — surface it loudly.
    if (
        detained_by_chrom is not None
        and summary_metrics["n_detained_introns_provided"] > 0
        and summary_metrics["n_detained_intron_hits"] == 0
        and summary_metrics["n_reads_classified"] > 0
    ):
        warnings.warn(
            "classify_nascent_mature: exclude_detained_introns was "
            f"provided ({summary_metrics['n_detained_introns_provided']} "
            "intron entries) but ZERO matches were observed against any "
            "read's retained-intron set. The most common cause is a "
            "chrom-naming mismatch between your detained-intron source "
            "and the catalog (e.g. 'chr1' vs '1'). Inspect "
            f"catalog.genes['chrom'] and align the source's chrom column.",
            UserWarning,
            stacklevel=2,
        )

    if write:
        tx_ad.layers["unspliced"] = unspliced_csr
        tx_ad.layers["spliced"] = spliced_csr
        ldata.uns["nascent_mature_metrics"] = summary_metrics
        out_tx = tx_ad
    else:
        # The populated AnnData is promised either way: leave the modality
        # untouched and hand back a copy carrying the new layers.
        out_tx = tx_ad.copy()
        out_tx.layers["unspliced"] = unspliced_csr
        out_tx.layers["spliced"] = spliced_csr
        out_tx.uns["nascent_mature_metrics"] = summary_metrics

    gene_ad = None
    if aggregate_to_gene:
        gene_ad = _aggregate_to_gene(
            ldata=ldata, tx_ad=tx_ad,
            unspliced_csr=unspliced_csr, spliced_csr=spliced_csr,
            write=write,
        )

    return out_tx, gene_ad


# ---------------------------------------------------------------------------
# Per-gene walk
# ---------------------------------------------------------------------------


def _walk_gene(
    *,
    bh, bam_chrom: str,
    fetch_start: int, fetch_end: int,
    tx_intron_sets: dict[str, frozenset[tuple[int, int]]],
    bam_bc_to_cell: dict[str, str],
    cell_to_idx: dict[str, int],
    tx_to_idx: dict[str, int],
    min_mapq: int,
    min_intron_size: int,
    min_reads_per_umi: int,
    detained_for_chrom: Optional[frozenset[tuple[int, int]]],
    unspliced: sp.lil_matrix,
    spliced: sp.lil_matrix,
    metrics: dict[str, int],
    partial_intron_min_bp: int = _PARTIAL_INTRON_MIN_BP,
) -> None:
    """Walk all reads on one gene; aggregate per (cell, UMI, tx_id).

    For each (cell, UMI, tx_id), we accumulate two ints:
    ``n_unspliced_votes`` and ``n_spliced_votes``; majority wins (ties
    go to spliced as the conservative call) and emits exactly one
    molecule per cluster.

    Mutates (in place):

    - ``unspliced[c_idx, tx_idx]`` / ``spliced[c_idx, tx_idx]`` —
      incremented by one per emitted molecule.
    - ``metrics`` — the :func:`iter_reads` filter tallies plus
      ``reads_novel_introns``, ``reads_intronic_only``,
      ``reads_no_spanned_intron``, ``reads_classified``,
      ``reads_rescued_by_detained_filter``,
      ``detained_intron_hits``, ``molecules_emitted``,
      ``molecules_spliced``, ``molecules_unspliced``,
      ``molecules_below_min_reads``.
    """
    # (cell_idx, umi, tx_idx) → [n_spliced_votes, n_unspliced_votes]
    cluster_votes: dict[tuple[int, str, int], list[int]] = {}

    # Gene-level pool of annotated introns: a read whose r_set has any
    # intron NOT in this pool is genuinely novel for this gene.
    gene_intron_pool: set[tuple[int, int]] = set()
    for s in tx_intron_sets.values():
        gene_intron_pool.update(s)

    for read, cell, umi in iter_reads(
        bh, region=(bam_chrom, fetch_start, fetch_end),
        bam_bc_to_cell=bam_bc_to_cell, min_mapq=min_mapq, metrics=metrics,
    ):
        c_idx = cell_to_idx[cell]
        r_set = {(s, e) for s, e, _ in _iter_introns(read, min_intron_size)}

        r_start_1b = read.reference_start + 1   # pysam: 0-based inclusive
        r_end_1b = read.reference_end           # pysam: 0-based exclusive
                                                #      → 1-based inclusive

        # Bucket genuine novelty separately from "no spanned intron"
        # — they're different diagnostic conditions:
        #   novel introns → user should question alignment quality / catalog
        #   no spanned intron → single-exon read; no isoform inference possible
        if not r_set.issubset(gene_intron_pool):
            metrics["reads_novel_introns"] += 1
            continue

        n_intronic_before = metrics["reads_intronic_only"]
        match = _best_containment_match(
            r_set=r_set,
            r_start_1b=r_start_1b, r_end_1b=r_end_1b,
            tx_intron_sets=tx_intron_sets,
            partial_intron_min_bp=partial_intron_min_bp,
            metrics=metrics,
        )
        if match is None:
            # Either wholly intronic (already counted by the matcher) or
            # non-novel but no transcript has any annotated intron within
            # the read's span — typically a single-exon / 3'-truncated
            # read on a multi-exon gene.
            if metrics["reads_intronic_only"] == n_intronic_before:
                metrics["reads_no_spanned_intron"] += 1
            continue
        best_tx, t_spanned, t_partial, ambiguous = match
        if ambiguous:
            # some compatible transcript explains R as fully spliced while
            # another would call it retained — mature wins (parsimony)
            metrics["reads_ambiguous_retention"] += 1
        retained = (t_spanned - r_set) | t_partial
        is_spliced = not retained
        # Detained-intron filter: a read is "mature with biological
        # retention" iff its only retained introns are in the detained
        # catalogue. Apply BEFORE flipping is_spliced so the metric
        # accurately reflects how many reads the filter rescued.
        if (
            not is_spliced
            and detained_for_chrom
            and retained.issubset(detained_for_chrom)
        ):
            is_spliced = True
            # Counted at the read level — a single UMI cluster can have
            # several reads whose votes were each flipped by the filter.
            # See ``n_reads_rescued_by_detained_filter`` in the summary.
            metrics["reads_rescued_by_detained_filter"] += 1
        # Per-gene metric of how many of the read's retained introns
        # were detained-catalogue hits — useful even when the rescue
        # didn't fire (mixed case).
        if detained_for_chrom:
            hits = len(retained & detained_for_chrom)
            metrics["detained_intron_hits"] += hits
        metrics["reads_classified"] += 1

        # Best-match tx must be in modality var_names: the caller
        # already restricted ``tx_intron_sets`` to transcripts in the
        # modality. A missing key here would mean the restriction was
        # bypassed — fail loud rather than silently drop the read.
        tx_idx = tx_to_idx[best_tx]
        key = (c_idx, umi, tx_idx)
        slot = cluster_votes.get(key)
        if slot is None:
            slot = [0, 0]
            cluster_votes[key] = slot
        if is_spliced:
            slot[0] += 1
        else:
            slot[1] += 1

    # Resolve clusters → one molecule per (cell, UMI, tx)
    for (c_idx, _umi, tx_idx), (n_spl, n_uns) in cluster_votes.items():
        total = n_spl + n_uns
        if total < min_reads_per_umi:
            metrics["molecules_below_min_reads"] += 1
            continue
        if n_spl >= n_uns:    # tie → spliced (conservative)
            spliced[c_idx, tx_idx] += 1
            metrics["molecules_spliced"] += 1
        else:
            unspliced[c_idx, tx_idx] += 1
            metrics["molecules_unspliced"] += 1
        metrics["molecules_emitted"] += 1


# ---------------------------------------------------------------------------
# Containment-based read → transcript scoring
# ---------------------------------------------------------------------------


def _best_containment_match(
    *,
    r_set: set[tuple[int, int]],
    r_start_1b: int,
    r_end_1b: int,
    tx_intron_sets: dict[str, frozenset[tuple[int, int]]],
    partial_intron_min_bp: int = _PARTIAL_INTRON_MIN_BP,
    metrics: Optional[dict[str, int]] = None,
) -> Optional[tuple[str, frozenset[tuple[int, int]], frozenset[tuple[int, int]], bool]]:
    """Pick the transcript R is "most-mature-with-respect-to", retention-aware.

    Algorithm (per the module docstring "Why a custom read → transcript
    scoring" section):

    1. For each candidate transcript T, compute:
         T_spanned    = introns of T within the read's [r_start, r_end]
         T_partial    = introns of T the alignment starts or ends inside
                        (≥ partial_intron_min_bp aligned bases in them)
       T is **compatible** iff every intron in ``r_set`` is in T's
       annotated intron set (the upstream caller has already excluded
       reads with introns absent from the gene-level pool), the
       alignment overlaps at least one exon of T (an alignment lying
       wholly inside one of T's introns carries no evidence about T's
       splicing — it may be a different transcript altogether), AND
       ``T_spanned ∪ T_partial`` is non-empty.
    2. Among compatible Ts, rank by:
         (a) fewer |T_spanned − r_set| + |T_partial|  (fewer retained
             introns — the most mature explanation of the alignment), then
         (b) more |r_set ∩ T_spanned|   (more spliced introns supported), then
         (c) more |T_introns|           (more-informative isoform structure).
    3. Caller derives retained / spliced from ``T_spanned`` minus / inter
       ``r_set``.

    ``metrics``, when given, receives ``reads_intronic_only`` += 1 for a
    read that lies wholly inside an intron of every transcript whose
    intron set contains its junctions and touches no exon of any of them
    (returned as ``None``). A read exonic in some candidate but spanning
    none of its introns is plain "no spanned intron", as before.

    Returns
    -------
    None
        No compatible transcript (uninformative read — no T has any
        annotated intron within the read's span, or the read touches no
        exon of any T).
    (tx_id, t_spanned, t_partial, ambiguous)
        Best-match transcript ID, its spanned intron set, the introns the
        alignment enters without spanning (both frozensets of (s, e)
        tuples, 1-based intronic inclusive) and whether the compatible
        transcripts disagreed on retention (the best leaves none retained
        while another compatible T would retain ≥ 1).
    """
    best: Optional[tuple[str, int, int, int, frozenset, frozenset]] = None
    max_retained = 0
    saw_intronic = False     # wholly inside an intron of some candidate T
    anchored = False         # overlaps an exon of some candidate T
    # Iterate transcripts deterministically (insertion order) so ties
    # break the same way across runs.
    for tx_id, t_introns in tx_intron_sets.items():
        # Per-T compatibility: every R intron must be one of T's introns.
        # (Upstream caller already verified r_set ⊆ gene_intron_pool
        # — i.e. no globally-novel introns — but a read may still be
        # incompatible with this specific T if its CIGAR-N introns
        # belong to a different transcript of the same gene.)
        if not r_set.issubset(t_introns):
            continue
        # No exonic anchor on T: the whole alignment sits inside one of
        # T's introns. Under T it would be "retained", but nothing ties
        # the read to T rather than to whatever else is transcribed there.
        if any(s <= r_start_1b and r_end_1b <= e for (s, e) in t_introns):
            saw_intronic = True
            continue
        anchored = True
        # T's introns that the read covers (both ends within span).
        t_spanned_set = frozenset(
            (s, e) for (s, e) in t_introns
            if r_start_1b <= s and e <= r_end_1b
        )
        # introns the alignment enters at one of its ends: aligned bases
        # inside the intron, so the molecule retains (part of) it
        t_partial_set = frozenset(
            (s, e) for (s, e) in t_introns
            if partial_intron_min_bp > 0 and (
                (s < r_start_1b <= e and e - r_start_1b + 1 >= partial_intron_min_bp)
                or (s <= r_end_1b < e and r_end_1b - s + 1 >= partial_intron_min_bp)
            )
        )
        if not t_spanned_set and not t_partial_set:
            continue
        n_spliced = len(r_set & t_spanned_set)
        n_retained = len(t_spanned_set) - n_spliced + len(t_partial_set)
        n_total_introns = len(t_introns)
        max_retained = max(max_retained, n_retained)
        cand = (tx_id, n_retained, n_spliced, n_total_introns, t_spanned_set, t_partial_set)
        if best is None:
            best = cand
            continue
        # Sort key: n_retained (fewer is better), then -n_spliced (more is
        # better), then -n_total_introns (more informative structure).
        if (cand[1] < best[1]) or (
            cand[1] == best[1] and (
                cand[2] > best[2] or (cand[2] == best[2] and cand[3] > best[3])
            )
        ):
            best = cand
    if best is None:
        if saw_intronic and not anchored and metrics is not None:
            metrics["reads_intronic_only"] += 1
        return None
    tx_id, n_retained_best, _n_spliced, _n_total, t_spanned, t_partial = best
    ambiguous = n_retained_best == 0 and max_retained > 0
    return tx_id, t_spanned, t_partial, ambiguous


# ---------------------------------------------------------------------------
# Optional gene-level aggregation
# ---------------------------------------------------------------------------


def _aggregate_to_gene(
    *,
    ldata: LongData,
    tx_ad: AnnData,
    unspliced_csr: sp.csr_matrix,
    spliced_csr: sp.csr_matrix,
    write: bool,
) -> AnnData:
    """Sum transcript-level (u, s) per gene → ``mod['gene'].layers``.

    The gene modality already exists (LongData enforces it); we
    overwrite the ``unspliced`` / ``spliced`` layer entries each call
    when ``write=True``. Gene mapping comes from ``tx_ad.var['gene_id']``.

    Raises
    ------
    ValueError
        ``tx_ad.var`` lacks a ``'gene_id'`` column.
    """
    if "gene_id" not in tx_ad.var.columns:
        raise ValueError(
            "classify_nascent_mature(aggregate_to_gene=True): transcript "
            "modality lacks var['gene_id']."
        )
    gene_ad = gene_modality(ldata)
    gene_index = list(gene_ad.var_names.astype(str))
    gene_to_pos = {g: i for i, g in enumerate(gene_index)}

    # Build a (n_tx, n_genes) sparse map matrix M[tx, gene] = 1 if
    # transcript belongs to gene; then ``gene_layer = tx_layer @ M``.
    tx_gene_ids = tx_ad.var["gene_id"].astype(str).to_numpy()
    rows: list[int] = []
    cols: list[int] = []
    for t_i, g in enumerate(tx_gene_ids):
        g_i = gene_to_pos.get(g)
        if g_i is None:
            continue
        rows.append(t_i)
        cols.append(g_i)
    if not rows:
        # No transcript-to-gene overlap — write empty gene layers.
        empty = sp.csr_matrix(
            (gene_ad.n_obs, gene_ad.n_vars), dtype=np.int32,
        )
        if write:
            gene_ad.layers["unspliced"] = empty
            gene_ad.layers["spliced"] = empty.copy()
        return gene_ad

    map_data = np.ones(len(rows), dtype=np.int32)
    tx_to_gene = sp.csr_matrix(
        (map_data, (rows, cols)),
        shape=(tx_ad.n_vars, gene_ad.n_vars),
        dtype=np.int32,
    )
    gene_unspliced = (unspliced_csr @ tx_to_gene).astype(np.int32)
    gene_spliced = (spliced_csr @ tx_to_gene).astype(np.int32)
    if write:
        gene_ad.layers["unspliced"] = sp.csr_matrix(gene_unspliced)
        gene_ad.layers["spliced"] = sp.csr_matrix(gene_spliced)
    return gene_ad


# ---------------------------------------------------------------------------
# Detained-intron loading
# ---------------------------------------------------------------------------


def _parse_detained_introns(
    source: Optional[Union[str, Path, pd.DataFrame]],
) -> Optional[dict[str, frozenset[tuple[int, int]]]]:
    """Normalize a detained-intron input into ``chrom -> frozenset[(s, e)]``.

    Accepts BED file paths and DataFrames in **BED-style 0-based
    half-open** coords; converts to scLR's 1-based intronic-inclusive
    convention (so intron tuples are comparable to those built from
    catalog junctions and from CIGAR-N). Returns ``None`` iff the
    input is ``None`` (no filter requested).

    Raises
    ------
    ValueError
        Input type unsupported; DataFrame missing required columns;
        coordinates non-numeric or non-positive in width;
        file empty.
    FileNotFoundError
        Path doesn't exist.
    """
    if source is None:
        return None
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(
                f"exclude_detained_introns: file not found: {path}"
            )
        df = pd.read_csv(
            path, sep="\t", header=None, comment="#",
            engine="c", dtype={0: str},
        )
        # Keep only the first 3 cols + an optional strand col 5
        # (which we currently ignore — match is by (s, e) tuple only).
        if df.shape[1] < 3:
            raise ValueError(
                f"exclude_detained_introns: BED file {path} has "
                f"{df.shape[1]} columns; need ≥ 3 (chrom, start, end)."
            )
        df = df.iloc[:, :3]
        df.columns = ["chrom", "start", "end"]
    elif isinstance(source, pd.DataFrame):
        df = source
        missing = [c for c in ("chrom", "start", "end") if c not in df.columns]
        if missing:
            raise ValueError(
                f"exclude_detained_introns: DataFrame missing columns "
                f"{missing!r}. Required: ['chrom', 'start', 'end'] in "
                "BED-style 0-based half-open coords."
            )
        df = df[["chrom", "start", "end"]].copy()
    else:
        raise ValueError(
            "exclude_detained_introns: expected None, a BED file path, "
            f"or a pandas DataFrame; got {type(source).__name__}."
        )

    if df.empty:
        raise ValueError(
            "exclude_detained_introns: source has zero entries."
        )

    # Coerce numerics and validate width > 0
    df["start"] = pd.to_numeric(df["start"], errors="raise").astype(int)
    df["end"] = pd.to_numeric(df["end"], errors="raise").astype(int)
    bad_width = (df["end"] <= df["start"]).sum()
    if bad_width:
        raise ValueError(
            f"exclude_detained_introns: {int(bad_width)} entries have "
            "end <= start (BED requires end > start)."
        )
    df["chrom"] = df["chrom"].astype(str)
    # Convert BED → 1-based intronic inclusive: (start + 1, end)
    df["s1"] = df["start"] + 1
    df["e1"] = df["end"]

    out: dict[str, set[tuple[int, int]]] = defaultdict(set)
    for chrom, s1, e1 in zip(df["chrom"], df["s1"], df["e1"]):
        out[chrom].add((int(s1), int(e1)))
    return {k: frozenset(v) for k, v in out.items()}


# ---------------------------------------------------------------------------
# Local utilities
# ---------------------------------------------------------------------------

