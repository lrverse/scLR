"""Per-(cell, transcript) unspliced / spliced molecule counts from long reads.

A transcript is a candidate for a read when it has every intron the read
splices, the read lies on one of its exons, and it lies under at least
half as many of the read's bases as the candidate under the most of them
(a small gene or a fragment under a long read is not its source). On a
candidate the read retains the introns of it that the read spans without
splicing and those one of its ends enters by at least
``min_intron_entry`` bases. The read
goes with the candidates that leave the fewest introns retained, then with
those that cover it: an end running more than 50 bases past a candidate's
annotated start or end (starts and ends spread by tens of bases) into
bases another candidate covers counts against that candidate. A read that
an overlapping gene explains as well or better is not counted for this
one.

The reads of one (cell, UMI) are one molecule, matched against the
transcripts compatible with every one of its reads. An intron is retained
on the molecule when more of its reads retain it than excise it (or an
intron overlapping it); a read that does not reach the intron casts no
vote. The molecule is ``unspliced`` when it retains an intron of its
transcript and ``spliced`` otherwise. Transcripts that tie go to the one
with the most annotated introns.

The ``*_unique`` layers hold the molecules that identify both their
transcript and their state: the best transcript is the only one at its
rank and covers the molecule (one running past its best transcript's
annotated end into another isoform may be either), and an unspliced
molecule has a read running through one of its retained introns without
excising it. A molecule unspliced only because read ends lie inside an
intron may as well end in an exon the catalog lacks (an unannotated
start, splice site or polyA site there); it counts in ``unspliced`` but
not in ``unspliced_unique``.
Compare isoforms on the ``*_unique`` layers: the tie-break hands every
5'-truncated read to one isoform, and unannotated exon ends would read as
an isoform's nascent RNA.
"""

from __future__ import annotations

from array import array
from collections import Counter, defaultdict
from collections.abc import Sequence
from itertools import groupby
from operator import itemgetter
from typing import Literal

import numpy as np
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData

from sclr._resolvers import gene_modality
from sclr.bam._blocks import _read_structure
from sclr.bam._io import check_read_strand, iter_gene_reads
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context, resolve_gene_ids
from sclr.bam._txmatch import (
    Candidate,
    LocusIndex,
    TxModel,
    TxModels,
    best_candidates,
    candidate_pool,
    evaluate_read,
)

__all__ = ["classify_nascent_mature"]

_LAYERS = ("unspliced", "spliced", "unspliced_unique", "spliced_unique")
_METRIC_KEYS = (
    "reads_wrong_strand", "reads_no_umi", "reads_novel_introns", "reads_novel_combination",
    "reads_intronic_only", "reads_outside_transcripts", "reads_no_spanned_intron", "reads_exonic_in_other_transcript",
    "reads_other_gene", "reads_multi_gene", "reads_classified", "reads_ambiguous_retention",
    "molecules_emitted", "molecules_spliced", "molecules_unspliced", "molecules_unspliced_end_only",
    "molecules_tx_unique", "molecules_below_min_reads", "molecules_conflicting",
)
_STATUS_METRIC = {
    "novel_junction": "reads_novel_introns", "novel_combination": "reads_novel_combination",
    "intronic": "reads_intronic_only", "outside": "reads_outside_transcripts",
}

# one classified read: its introns, first / last aligned base (1-based) and
# its candidates of the walked gene keyed by catalog position
_Read = tuple[frozenset, int, int, dict[int, Candidate]]


def classify_nascent_mature(  # noqa: PLR0913
    ldata: LongData,
    *,
    sample_col: str = "sample_name",
    genes: Sequence[str] | None = None,
    strand: Literal["forward", "reverse"] | None = "forward",
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    min_intron_size: int = 30,
    min_intron_entry: int = 20,
    min_reads_per_umi: int = 1,
    aggregate_to_gene: bool = True,
    write: bool = True,
) -> tuple[AnnData, AnnData | None]:
    """Write ``unspliced`` / ``spliced`` (+ ``*_unique``) layers on the transcript modality.

    Parameters
    ----------
    ldata
        Container with a catalog, a ``transcript`` modality (its
        ``var_names`` are the feature axis; other transcripts are skipped)
        and BAM provenance.
    sample_col
        ``ldata.obs`` column naming the BAM each cell came from.
    genes
        Catalog gene ids to walk (default: all). Reads are still weighed
        against every overlapping gene, so the result does not depend on
        how the genes are split across calls.
    strand
        Orientation of the reads relative to their transcript.
        ``"forward"`` keeps the reads aligned to the gene's strand (oriented
        long reads: sicelore, wf-single-cell, FLAMES, Iso-Seq),
        ``"reverse"`` those on the opposite strand, ``None`` both — for
        unoriented reads, where a gene and an antisense gene overlapping it
        compete for the same reads.
    cb_tag, ub_tag, min_mapq
        BAM tags and MAPQ floor. Reads without a UMI are dropped.
    min_intron_size
        CIGAR-N skips shorter than this are not introns, and catalog
        introns shorter than this are left out: an annotated gap the
        aligner never opens would read as retained on every molecule.
    min_intron_entry
        Aligned bases a read end needs inside an intron for the intron to
        count as entered; fewer are alignment slop.
    min_reads_per_umi
        Minimum classified reads per molecule.
    aggregate_to_gene
        Also sum the ``unspliced`` / ``spliced`` layers per gene.
    write
        Attach the layers in place (the gene sums on ``ldata.mod["gene"]``)
        and the metrics to ``ldata.uns["nascent_mature_metrics"]``;
        otherwise return copies carrying them, the metrics in the
        transcript copy's ``uns``.

    Returns
    -------
    tuple
        ``(transcript_adata, gene_adata_or_None)``.

    Notes
    -----
    The ``n_reads_*`` metrics count read traversals: a read overlapping two
    gene loci is walked, and counted, once in each. ``reads_novel_introns``
    splice an intron no transcript of the competing genes has (transcripts
    outside the modality count as absent); ``reads_novel_combination``
    splice annotated introns no single transcript has together;
    ``reads_intronic_only`` lie inside an intron of a compatible transcript
    and on no exon of one; ``reads_outside_transcripts`` lie outside every
    compatible transcript (in the gene's locus but beyond those of its
    transcripts the modality holds); ``reads_no_spanned_intron`` are purely
    exonic on every candidate;
    ``reads_exonic_in_other_transcript`` retain an intron on their best
    informative reading but are purely exonic on a better one;
    ``reads_other_gene`` / ``reads_multi_gene`` are explained better /
    as well by an overlapping gene. ``molecules_unspliced_end_only`` are
    the unspliced molecules none of whose retained introns a read runs
    through unexcised: the call rests on read ends inside introns, and they
    stay out of ``unspliced_unique``. ``molecules_tx_unique`` counts the molecules of
    the ``*_unique`` layers. ``molecules_conflicting`` have reads
    compatible with no common transcript and are not emitted.
    """
    require_pysam()
    check_read_strand(strand)
    for name, value in (("min_reads_per_umi", min_reads_per_umi), ("min_intron_size", min_intron_size),
                        ("min_intron_entry", min_intron_entry)):
        if value < 1:
            msg = f"{name}={value}; must be >= 1"
            raise ValueError(msg)
    if ldata.catalog is None:
        msg = "ldata has no catalog; assign TranscriptCatalog.from_gtf(...) to ldata.catalog"
        raise ValueError(msg)
    tx_ad = ldata.require("transcript")
    if aggregate_to_gene:
        if "gene_id" not in tx_ad.var.columns:
            msg = "aggregate_to_gene=True needs var['gene_id'] on the transcript modality"
            raise ValueError(msg)
        gene_modality(ldata)
    cat = ldata.catalog
    tx_names = list(tx_ad.var_names.astype(str))
    tx_to_idx = {t: i for i, t in enumerate(tx_names)}
    walk_list = resolve_gene_ids(cat, genes)
    # Full-catalog models keep filtered isoforms and overlapping nested genes in rival competition.
    models = TxModels(cat, min_intron_size=min_intron_size)
    cat_tx = cat.transcripts
    cat_tx_ids = cat_tx.index.astype(str)
    in_mod = cat_tx_ids.isin(tx_to_idx)
    if tx_names and not in_mod.any():
        msg = (
            "none of ldata.mod['transcript'].var_names match ldata.catalog.transcripts.index "
            f"(e.g. {tx_names[:3]!r} vs {cat_tx_ids[:3].tolist()!r})"
        )
        raise ValueError(msg)
    mod_genes = set(cat_tx.loc[in_mod, "gene_id"].astype(str))
    walk = [g for g in walk_list if g in mod_genes and g in models]
    walk_genes = cat.genes.loc[walk].sort_values(["chrom", "start"], kind="mergesort")
    loci = LocusIndex(cat.genes.loc[list(models)])
    chrom_of = cat.genes["chrom"].astype(str)
    strand_of = cat.genes["strand"].astype(str)

    ctx = resolve_bam_context(ldata, sample_col=sample_col)
    counted = {k: (array("i"), array("i")) for k in _LAYERS}     # (rows, cols) of every counted molecule
    metrics: dict[str, int] = defaultdict(int)
    reads = iter_gene_reads(
        ctx, walk_genes, strand=strand, cb_tag=cb_tag, ub_tag=ub_tag, min_mapq=min_mapq,
        drop_no_umi=True, metrics=metrics,
    )
    for gene_id, gene_reads in groupby(reads, key=itemgetter(0)):
        molecules = _gene_molecules(
            gene_id, gene_reads, models=models, loci=loci, chrom=chrom_of[gene_id],
            rival_strand=None if strand is None else strand_of[gene_id],
            min_intron_size=min_intron_size, min_intron_entry=min_intron_entry, metrics=metrics,
        )
        for (cell, _umi), mol in molecules.items():
            _emit_molecule(mol, row=ctx.cell_to_idx[cell], tx_to_idx=tx_to_idx,
                           min_reads_per_umi=min_reads_per_umi, counted=counted, metrics=metrics)

    shape = (ctx.n_cells, len(tx_names))
    csr = {k: sp.csr_matrix((np.ones(len(rows), dtype=np.int32),
                             (np.asarray(rows, dtype=np.intc), np.asarray(cols, dtype=np.intc))), shape=shape)
           for k, (rows, cols) in counted.items()}            # duplicate (row, col) entries are summed
    summary = {f"n_{k}": int(metrics.get(k, 0)) for k in _METRIC_KEYS}
    out_tx = tx_ad if write else tx_ad.copy()
    for k, v in csr.items():
        out_tx.layers[k] = v
    if write:
        ldata.uns["nascent_mature_metrics"] = summary
    else:
        out_tx.uns["nascent_mature_metrics"] = summary
    gene_ad = _aggregate_to_gene(ldata, tx_ad, csr["unspliced"], csr["spliced"], write=write) if aggregate_to_gene else None
    return out_tx, gene_ad


def _gene_molecules(
    gene_id: str,
    reads,
    *,
    models: TxModels,
    loci: LocusIndex,
    chrom: str,
    rival_strand: str | None,
    min_intron_size: int,
    min_intron_entry: int,
    metrics: dict[str, int],
) -> dict[tuple[str, str], list[_Read]]:
    """``{(cell, umi): [read, ...]}`` for the reads of one gene's locus that this gene explains best.

    Each read is weighed against the transcripts of every gene whose locus
    it overlaps (on ``rival_strand`` when given, the strand whose reads such
    a gene keeps). Those genes' walks see the read as well, against the same
    genes, so every walk reaches the same verdict on it. The verdict rests
    on the read's introns and first and last base only, so it is reached
    once per such structure and shared by the reads that have it.
    """
    verdicts: dict[tuple[frozenset, int, int], tuple[tuple[str, ...], _Read | None]] = {}
    molecules: dict[tuple[str, str], list[_Read]] = defaultdict(list)
    for _gene, read, cell, umi in reads:
        structure = _read_structure(read, min_intron_size)
        verdict = verdicts.get(structure)
        if verdict is None:
            verdict = verdicts[structure] = _read_verdict(
                gene_id, *structure, models=models, loci=loci, chrom=chrom, rival_strand=rival_strand,
                min_intron_entry=min_intron_entry,
            )
        tallies, entry = verdict
        for name in tallies:
            metrics[name] += 1
        if entry is not None:
            molecules[(cell, umi)].append(entry)
    return molecules


def _read_verdict(
    gene_id: str,
    r_set: frozenset,
    rs: int,
    re: int,
    *,
    models: TxModels,
    loci: LocusIndex,
    chrom: str,
    rival_strand: str | None,
    min_intron_entry: int,
) -> tuple[tuple[str, ...], _Read | None]:
    """Return the metrics a read of this structure counts under and the read as its molecule holds it (``None``: not here)."""
    pool = candidate_pool(gene_id, rs, re, models=models, loci=loci, chrom=chrom, strand=rival_strand)
    status, cands = evaluate_read(r_set, rs, re, pool, min_intron_entry=min_intron_entry)
    if status != "ok":
        return (_STATUS_METRIC[status],), None
    best = best_candidates(cands)
    if not best[0].judged:
        return ("reads_exonic_in_other_transcript" if any(c.judged for c in cands) else "reads_no_spanned_intron",), None
    best_genes = {c.model.gene_id for c in best}
    if len(best_genes) > 1:
        return ("reads_multi_gene",), None
    if gene_id not in best_genes:
        return ("reads_other_gene",), None
    mine = {c.model.order: c for c in cands if c.model.gene_id == gene_id}
    if not best[0].retained and any(c.retained for c in mine.values()):
        return ("reads_classified", "reads_ambiguous_retention"), (r_set, rs, re, mine)
    return ("reads_classified",), (r_set, rs, re, mine)


def _emit_molecule(
    reads: list[_Read],
    *,
    row: int,
    tx_to_idx: dict[str, int],
    min_reads_per_umi: int,
    counted: dict[str, tuple[array, array]],
    metrics: dict[str, int],
) -> None:
    """Count one (cell, UMI) in the layers of the transcript :func:`_molecule_call` names.

    It enters the ``*_unique`` layers when that transcript is its sole best
    and, if it is unspliced, a read of it runs through a retained intron
    without excising it.
    """
    if len(reads) < min_reads_per_umi:
        metrics["molecules_below_min_reads"] += 1
        return
    call = _molecule_call(reads)
    if call is None:
        metrics["molecules_conflicting"] += 1
        return
    model, retained, unique = call
    col = tx_to_idx.get(model.tx_id)
    if col is None:
        metrics["molecules_tx_not_in_modality"] += 1
        return
    kind = "unspliced" if retained else "spliced"
    _count(counted[kind], row, col)
    metrics[f"molecules_{kind}"] += 1
    metrics["molecules_emitted"] += 1
    # a read strictly spanning the intron (with flanking exon bases) without excising it
    end_only = bool(retained) and not any(rs < s and e < re and (s, e) not in r_set
                                          for s, e in retained for r_set, rs, re, _c in reads)
    if end_only:
        metrics["molecules_unspliced_end_only"] += 1
    if unique and not end_only:
        _count(counted[f"{kind}_unique"], row, col)
        metrics["molecules_tx_unique"] += 1


def _count(counted: tuple[array, array], row: int, col: int) -> None:
    counted[0].append(row)
    counted[1].append(col)


def _molecule_call(reads: list[_Read]) -> tuple[TxModel, frozenset, bool] | None:
    """``(transcript, retained introns, sole best)`` of one molecule; ``None`` when its reads share no transcript.

    The candidates are the transcripts every read is compatible with; on
    each, the retained introns come from the reads' votes and an end is open
    when any read's is. They rank by ``(n_retained, n_open)``, ties going to
    the most annotated introns, then catalog order. The call is the sole
    best only when no other candidate shares its rank and its ends are not
    open: a molecule running past the annotated end of its best explanation
    into another candidate's bases may as well be that one, retaining.
    """
    common = set(reads[0][3]).intersection(*(r[3] for r in reads[1:]))
    if not common:
        return None
    scored = []
    for t in common:
        cands = [r[3][t] for r in reads]
        retained = _molecule_retained(reads, cands)
        n_open = int(any(c.open_left for c in cands)) + int(any(c.open_right for c in cands))
        model = cands[0].model
        scored.append(((len(retained), n_open), -len(model.introns), model.order, model, retained))
    scored.sort(key=itemgetter(0, 1, 2))
    key, _n, _o, model, retained = scored[0]
    return model, retained, key[1] == 0 and (len(scored) == 1 or scored[1][0] != key)


def _molecule_retained(reads: list[_Read], cands: list[Candidate]) -> frozenset:
    """Introns more of the molecule's reads retain than excise (themselves or an overlapping intron)."""
    if len(reads) == 1:
        return cands[0].retained
    votes = Counter(iv for c in cands for iv in c.retained)
    return frozenset(
        iv for iv, n in votes.items()
        if n > sum(1 for r_set, _rs, _re, _c in reads if iv in r_set)
    )


def _aggregate_to_gene(
    ldata: LongData, tx_ad: AnnData, unspliced: sp.csr_matrix, spliced: sp.csr_matrix, *, write: bool,
) -> AnnData:
    """Sum the transcript layers per ``var["gene_id"]`` onto the gene modality, in place when ``write``, else on a copy."""
    if "gene_id" not in tx_ad.var.columns:
        msg = "aggregate_to_gene=True needs var['gene_id'] on the transcript modality"
        raise ValueError(msg)
    gene_ad = gene_modality(ldata) if write else gene_modality(ldata).copy()
    pos = gene_ad.var_names.get_indexer(tx_ad.var["gene_id"].astype(str))
    ok = pos >= 0
    if tx_ad.n_vars > 0 and not ok.any():
        msg = "none of mod['transcript'].var['gene_id'] match mod['gene'].var_names"
        raise ValueError(msg)
    tx_to_gene = sp.csr_matrix(
        (np.ones(int(ok.sum()), dtype=np.int32), (np.flatnonzero(ok), pos[ok])),
        shape=(tx_ad.n_vars, gene_ad.n_vars), dtype=np.int32,
    )
    gene_ad.layers["unspliced"] = sp.csr_matrix((unspliced @ tx_to_gene).astype(np.int32))
    gene_ad.layers["spliced"] = sp.csr_matrix((spliced @ tx_to_gene).astype(np.int32))
    return gene_ad
