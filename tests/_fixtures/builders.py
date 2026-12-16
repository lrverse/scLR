"""Small deterministic ``LongData`` / ``TranscriptCatalog`` factories.

``make_ldata`` builds Poisson-count ``gene`` + ``transcript`` modalities
from a ``{gene: n_transcripts}`` mapping; ``make_catalog`` builds a
catalog from exon lists through ``TranscriptCatalog.from_gtf``, so
junctions and ``tx2junctions`` are always consistent with the exons.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog

__all__ = ["attach_synthetic_junctions", "make_catalog", "make_ldata", "make_se_catalog"]


def make_catalog(
    exons: Mapping[str, Sequence[tuple[int, int]]],
    *,
    gene_of: Mapping[str, str] | None = None,
    chrom: str = "chr1",
    strand: str | Mapping[str, str] = "+",
) -> TranscriptCatalog:
    """Build a catalog from ``{tx_id: [(start, end), ...]}`` (1-based inclusive).

    Parameters
    ----------
    exons
        Exon intervals per transcript.
    gene_of
        ``tx_id -> gene_id``. Default: everything before the last ``_`` of
        the transcript id (``G1_0`` -> ``G1``), which matches the ids
        :func:`make_ldata` generates.
    strand
        One strand for all transcripts, or a per-transcript mapping.
    """
    rows = []
    gene_bounds: dict[str, list[int]] = {}
    for tx_id, tx_ivals in exons.items():
        gene = gene_of[tx_id] if gene_of else tx_id.rsplit("_", 1)[0]
        st = strand[tx_id] if isinstance(strand, Mapping) else strand
        ivals = sorted(tx_ivals)
        lo, hi = ivals[0][0], ivals[-1][1]
        b = gene_bounds.setdefault(gene, [lo, hi, st])
        b[0], b[1] = min(b[0], lo), max(b[1], hi)
        attrs = f'gene_id "{gene}"; transcript_id "{tx_id}";'
        rows.append(f"{chrom}\tt\ttranscript\t{lo}\t{hi}\t.\t{st}\t.\t{attrs}\n")
        for k, (s, e) in enumerate(ivals, 1):
            rows.append(
                f"{chrom}\tt\texon\t{s}\t{e}\t.\t{st}\t.\t{attrs} exon_number \"{k}\";\n"
            )
    gene_rows = [
        f'{chrom}\tt\tgene\t{lo}\t{hi}\t.\t{st}\t.\tgene_id "{g}";\n'
        for g, (lo, hi, st) in gene_bounds.items()
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "catalog.gtf"
        path.write_text("".join(gene_rows + rows))
        return TranscriptCatalog.from_gtf(path)


def make_ldata(
    n_cells: int,
    tx_per_gene: Mapping[str, int],
    *,
    obs: pd.DataFrame | Mapping[str, Sequence] | None = None,
    catalog: TranscriptCatalog | None = None,
    seed: int = 0,
    mean_count: float = 3.0,
) -> LongData:
    """Poisson-count ``LongData`` with ``gene`` and ``transcript`` modalities.

    Transcript ids are ``f"{gene}_{k}"``; ``transcript.var["gene_id"]`` is
    set and the gene matrix is the per-gene sum. ``obs`` (if given) is
    written to every modality; cells are ``cell_0000`` ...
    """
    rng = np.random.default_rng(seed)
    cells = [f"cell_{i:04d}" for i in range(n_cells)]
    genes = list(tx_per_gene)
    tx_ids = [f"{g}_{k}" for g in genes for k in range(tx_per_gene[g])]
    gene_ids = [g for g in genes for _ in range(tx_per_gene[g])]

    tx_X = rng.poisson(mean_count, size=(n_cells, len(tx_ids))).astype(np.float32)
    sel = sp.csr_matrix(
        (np.ones(len(tx_ids), dtype=np.float32),
         (np.arange(len(tx_ids)), pd.Index(genes).get_indexer(gene_ids))),
        shape=(len(tx_ids), len(genes)),
    )
    gene_X = tx_X @ sel.toarray()

    obs_df = pd.DataFrame(obs if obs is not None else {}, index=cells)
    tx_ad = AnnData(
        X=sp.csr_matrix(tx_X), obs=obs_df.copy(),
        var=pd.DataFrame({"gene_id": gene_ids}, index=tx_ids),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(gene_X), obs=obs_df.copy(),
        var=pd.DataFrame(index=genes),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad}, catalog=catalog)


def make_se_catalog(*, detect_events: bool = True) -> TranscriptCatalog:
    """Two-isoform gene ``G1`` (``TX_A`` 3 exons, ``TX_B`` skips exon 2) yielding one SE event."""
    cat = make_catalog(
        {
            "TX_A": [(100, 200), (400, 500), (800, 1000)],
            "TX_B": [(100, 200), (800, 1000)],
        },
        gene_of={"TX_A": "G1", "TX_B": "G1"},
    )
    if detect_events:
        cat.detect_events()
    return cat


def attach_synthetic_junctions(ld: LongData) -> None:
    """Attach ``mod['junction']`` from ``tx_X @ catalog.tx2junctions``."""
    import mudata

    tx_X = ld.mod["transcript"].X
    if not sp.issparse(tx_X):
        tx_X = sp.csr_matrix(tx_X)
    jc = sp.csr_matrix(tx_X @ ld.catalog.tx2junctions.astype(np.float32))
    jc_ad = AnnData(
        X=jc,
        obs=pd.DataFrame(index=ld.mod["transcript"].obs_names.copy()),
        var=ld.catalog.junctions.copy(),
    )
    import contextlib
    cm = mudata.set_options(pull_on_update=False) if hasattr(mudata, "set_options") else contextlib.nullcontext()
    with cm:
        ld.mod["junction"] = jc_ad
        ld.update()
