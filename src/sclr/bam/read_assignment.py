"""Per-read transcript identity by Jaccard between the read's and each transcript's intron set."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import pandas as pd
from lrdata import LongData

from sclr._resolvers import write_uns_payload
from sclr.bam._blocks import _iter_introns
from sclr.bam._io import iter_gene_reads
from sclr.bam._pysam import require_pysam
from sclr.bam._resolve import resolve_bam_context, resolve_gene_ids

__all__ = ["assign_reads_to_transcripts"]

_COLUMNS = (
    "read_id", "cell", "umi", "gene_id", "tx_id", "match_score", "n_catalog_introns",
    "n_read_introns", "n_matched", "is_ambiguous", "is_novel",
)


def assign_reads_to_transcripts(  # noqa: PLR0913
    ldata: LongData,
    *,
    sample_col: str = "sample_name",
    genes: Sequence[str] | None = None,
    min_match_score: float = 0.5,
    cb_tag: str = "CB",
    ub_tag: str = "UB",
    min_mapq: int = 0,
    min_intron_size: int = 30,
    dedupe_umi: bool = True,
    write: bool = False,
    key_added: str = "read_tx_assignment",
) -> pd.DataFrame:
    """Assign each read on a gene's locus to the catalog transcript with the highest intron Jaccard.

    Parameters
    ----------
    ldata
        Container with a catalog and BAM provenance.
    sample_col
        ``ldata.obs`` column naming the BAM each cell came from.
    genes
        Catalog gene ids to walk (default: all).
    min_match_score
        Reads whose best Jaccard is below this are ``is_novel`` with an
        empty ``tx_id``; so are reads with an intron absent from the gene.
    cb_tag, ub_tag, min_mapq
        BAM tags and MAPQ floor.
    min_intron_size
        CIGAR-N skips shorter than this are not introns.
    dedupe_umi
        Keep only the first read of each (gene, cell, UMI).
    write, key_added
        Write the table to ``ldata.uns[key_added]`` (off by default: one row per read).

    Returns
    -------
    pandas.DataFrame
        One row per read: ``read_id``, ``cell``, ``umi``, ``gene_id``,
        ``tx_id``, ``match_score`` (Jaccard), ``n_catalog_introns``,
        ``n_read_introns``, ``n_matched``, ``is_ambiguous`` (several
        transcripts tie for the best Jaccard), ``is_novel``. Single-exon
        reads match single-exon transcripts at Jaccard 1.
    """
    if not (0.0 <= min_match_score <= 1.0):
        msg = f"min_match_score={min_match_score!r}; must be in [0, 1]"
        raise ValueError(msg)
    require_pysam()
    if ldata.catalog is None:
        msg = "ldata has no catalog; assign TranscriptCatalog.from_gtf(...) to ldata.catalog"
        raise ValueError(msg)
    cat = ldata.catalog
    gene_tx_introns = _build_per_gene_tx_intron_sets(cat, resolve_gene_ids(cat, genes))

    rows: list[dict] = []
    if gene_tx_introns:
        ctx = resolve_bam_context(ldata, sample_col=sample_col)
        pools = {g: frozenset().union(*m.values()) for g, m in gene_tx_introns.items()}
        for gene_id, read, cell, umi in iter_gene_reads(
            ctx, cat.genes.loc[list(gene_tx_introns)], cb_tag=cb_tag, ub_tag=ub_tag,
            min_mapq=min_mapq, dedupe_umi=dedupe_umi,
        ):
            tx_sets = gene_tx_introns[gene_id]
            r_set = set(_iter_introns(read, min_intron_size))
            best_tx, best_jaccard, n_overlap, n_ties = _best_match(r_set, tx_sets)
            is_novel = best_jaccard < min_match_score or not r_set <= pools[gene_id]
            rows.append({
                "read_id": read.query_name, "cell": cell, "umi": umi, "gene_id": gene_id,
                "tx_id": "" if is_novel else best_tx,
                "match_score": best_jaccard,
                "n_catalog_introns": len(tx_sets[best_tx]) if best_tx else 0,
                "n_read_introns": len(r_set), "n_matched": n_overlap,
                "is_ambiguous": best_jaccard > 0.0 and n_ties >= 2,
                "is_novel": is_novel,
            })
    df = pd.DataFrame(rows, columns=list(_COLUMNS))
    if write:
        params = {"genes": genes, "min_match_score": min_match_score, "cb_tag": cb_tag, "ub_tag": ub_tag,
                      "min_mapq": min_mapq, "min_intron_size": min_intron_size, "dedupe_umi": dedupe_umi}
        write_uns_payload(ldata, key_added, params=params, tables={"results": df},
                          summary={"n_reads_assigned": len(df)})
    return df


def _build_per_gene_tx_intron_sets(
    catalog, gene_list: list[str],
) -> dict[str, dict[str, frozenset[tuple[int, int]]]]:
    """``{gene_id: {tx_id: frozenset of (start, end)}}`` intron coordinates, 1-based inclusive."""
    junc = catalog.junctions
    coords = list(zip(junc["start"].astype(int).tolist(), junc["end"].astype(int).tolist(), strict=False))
    tx2j = catalog.tx2junctions.tocsr()
    target = set(gene_list)
    out: dict[str, dict[str, frozenset[tuple[int, int]]]] = defaultdict(dict)
    tx_gene = catalog.transcripts["gene_id"].astype(str).to_numpy()
    for i, (tx_id, gene_id) in enumerate(zip(catalog.transcripts.index.astype(str), tx_gene, strict=False)):
        if gene_id in target:
            cols = tx2j.indices[tx2j.indptr[i]:tx2j.indptr[i + 1]]
            out[gene_id][tx_id] = frozenset(coords[c] for c in cols)
    return dict(out)


def _best_match(
    r_set: set[tuple[int, int]],
    tx_intron_sets: dict[str, frozenset[tuple[int, int]]],
) -> tuple[str, float, int, int]:
    """``(best_tx, best_jaccard, n_overlap, n_ties)``; two empty sets have Jaccard 1, the first best wins."""
    best_tx, best_jaccard, best_overlap = "", -1.0, 0
    scores: list[float] = []
    for tx_id, t_set in tx_intron_sets.items():
        union = len(r_set | t_set)
        overlap = len(r_set & t_set)
        jaccard = 1.0 if union == 0 else overlap / union
        scores.append(jaccard)
        if jaccard > best_jaccard:
            best_tx, best_jaccard, best_overlap = tx_id, jaccard, overlap
    best_jaccard = max(best_jaccard, 0.0)
    n_ties = sum(abs(j - best_jaccard) < 1e-9 for j in scores)
    return best_tx, float(best_jaccard), int(best_overlap), n_ties
