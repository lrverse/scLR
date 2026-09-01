"""Shared pytest fixtures for the scLR test suite.

Fixtures build small, deterministic AnnData objects that cover the modality
shapes used by ``LongData``. Cell barcodes are identical across modalities
by construction; tests that need misalignment mutate inside the test body.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

N_CELLS = 50
N_GENES = 100
N_TX = 200
N_JC = 80
N_EVENTS = 30


def _cell_names(n: int = N_CELLS) -> list[str]:
    return [f"cell_{i:04d}" for i in range(n)]


def replace_results(payload: dict, df: pd.DataFrame, table: str = "results") -> None:
    """Swap a table in a ``uns`` payload through both handles at once.

    ``write_uns_payload`` stores one object under ``payload["tables"][name]``
    and mirrors the same reference at ``payload[name]``. Rebinding only the
    mirror leaves the canonical entry stale, and readers go through
    ``read_uns_payload``, which prefers ``tables``. Tests that swap a
    result table must therefore set both, exactly as the writer does.
    """
    payload["tables"][table] = df
    payload[table] = df


@pytest.fixture
def cell_names() -> list[str]:
    return _cell_names()


@pytest.fixture
def gene_adata(cell_names) -> AnnData:
    rng = np.random.default_rng(42)
    X = sp.csr_matrix(rng.poisson(2, size=(N_CELLS, N_GENES)).astype(np.float32))
    var = pd.DataFrame(
        {
            "gene_name": [f"GENE_{i}" for i in range(N_GENES)],
            "biotype": "protein_coding",
            "chrom": rng.choice(["chr1", "chr2", "chr3"], N_GENES),
        },
        index=[f"ENSG{i:08d}" for i in range(N_GENES)],
    )
    return AnnData(X=X, obs=pd.DataFrame(index=cell_names), var=var)


@pytest.fixture
def tx_adata(cell_names, gene_adata) -> AnnData:
    rng = np.random.default_rng(43)
    X = sp.csr_matrix(rng.poisson(1, size=(N_CELLS, N_TX)).astype(np.float32))
    var = pd.DataFrame(
        {
            "gene_id": rng.choice(list(gene_adata.var_names), N_TX),
            "biotype": "protein_coding",
            "length": rng.integers(500, 5000, N_TX),
        },
        index=[f"ENST{i:08d}" for i in range(N_TX)],
    )
    return AnnData(X=X, obs=pd.DataFrame(index=cell_names), var=var)


@pytest.fixture
def jc_adata(cell_names) -> AnnData:
    rng = np.random.default_rng(44)
    X = sp.csr_matrix(
        rng.poisson(0.5, size=(N_CELLS, N_JC)).astype(np.float32)
    )
    var = pd.DataFrame(
        {
            "chrom": rng.choice(["chr1", "chr2", "chr3"], N_JC),
            "start": rng.integers(1000, 10000, N_JC),
            "end": rng.integers(11000, 20000, N_JC),
            "strand": rng.choice(["+", "-"], N_JC),
            "motif": "GT-AG",
            "canonical": True,
            "novel": False,
        },
        index=[f"chr1:{i * 100}-{i * 100 + 1000}:+" for i in range(N_JC)],
    )
    return AnnData(X=X, obs=pd.DataFrame(index=cell_names), var=var)


@pytest.fixture
def event_adata(cell_names) -> AnnData:
    """An event modality with dense float32 ψ matrix containing NaN."""
    rng = np.random.default_rng(45)
    psi = rng.uniform(0, 1, size=(N_CELLS, N_EVENTS)).astype(np.float32)
    # mark ~30% as NaN to mimic under-coverage
    mask = rng.random((N_CELLS, N_EVENTS)) < 0.3
    psi[mask] = np.nan
    var = pd.DataFrame(
        {
            "event_type": rng.choice(["SE", "A5SS", "A3SS", "RI"], N_EVENTS),
            "gene_id": [f"ENSG{i:08d}" for i in rng.integers(0, N_GENES, N_EVENTS)],
        },
        index=[
            f"ENSG{i:08d};SE:chr1:{i*100}-{i*100+100}:{i*200}-{i*200+100}:+"
            for i in range(N_EVENTS)
        ],
    )
    layers = {
        "inclusion": sp.csr_matrix(
            rng.poisson(3, size=(N_CELLS, N_EVENTS)).astype(np.float32)
        ),
        "exclusion": sp.csr_matrix(
            rng.poisson(3, size=(N_CELLS, N_EVENTS)).astype(np.float32)
        ),
    }
    return AnnData(
        X=psi,
        obs=pd.DataFrame(index=cell_names),
        var=var,
        layers=layers,
    )


@pytest.fixture
def minimal_catalog(gene_adata, tx_adata, jc_adata):
    """A small but valid TranscriptCatalog wired to the gene/tx/jc fixtures."""
    from sclr import TranscriptCatalog

    genes = pd.DataFrame(
        {
            "chrom": list(gene_adata.var["chrom"]),
            "start": 1000,
            "end": 5000,
            "strand": "+",
            "biotype": "protein_coding",
            "name": list(gene_adata.var["gene_name"]),
        },
        index=gene_adata.var_names,
    )
    transcripts = pd.DataFrame(
        {
            "gene_id": list(tx_adata.var["gene_id"]),
            "chrom": "chr1",
            "start": 1000,
            "end": 5000,
            "strand": "+",
            "length": list(tx_adata.var["length"]),
            "biotype": "protein_coding",
        },
        index=tx_adata.var_names,
    )
    exons = pd.DataFrame(
        {
            "tx_id": list(tx_adata.var_names) * 2,
            "exon_number": [1] * N_TX + [2] * N_TX,
            "chrom": "chr1",
            "start": [1000] * N_TX + [3000] * N_TX,
            "end": [2000] * N_TX + [4000] * N_TX,
        }
    )
    junctions = pd.DataFrame(
        {
            "chrom": list(jc_adata.var["chrom"]),
            "start": list(jc_adata.var["start"]),
            "end": list(jc_adata.var["end"]),
            "strand": list(jc_adata.var["strand"]),
            "motif": "GT-AG",
            "canonical": True,
            "novel": False,
            "gene_id": [transcripts["gene_id"].iloc[i % len(transcripts)] for i in range(N_JC)],
            "gene_ids_all": [[transcripts["gene_id"].iloc[i % len(transcripts)]] for i in range(N_JC)],
            "donor_site": list(jc_adata.var["start"]),
            "acceptor_site": list(jc_adata.var["end"]),
        },
        index=jc_adata.var_names,
    )

    rng = np.random.default_rng(0)
    tx2junctions = sp.csr_matrix(
        (rng.random((N_TX, N_JC)) < 0.05).astype(bool)
    )

    return TranscriptCatalog(
        genes=genes,
        transcripts=transcripts,
        exons=exons,
        junctions=junctions,
        tx2junctions=tx2junctions,
    )

@pytest.fixture
def ldata_with_qc(gene_adata, tx_adata, jc_adata, event_adata, minimal_catalog):
    from sclr import LongData
    rng = __import__('numpy').random.default_rng(99)
    import numpy as np
    gene_adata.obs['cluster'] = rng.choice(['Astrocytes','Neurons','Oligodendrocytes'], len(gene_adata))
    for ad in (tx_adata, jc_adata, event_adata):
        ad.obs['cluster'] = gene_adata.obs['cluster']
    ld = LongData({'gene': gene_adata, 'transcript': tx_adata, 'junction': jc_adata, 'event': event_adata}, catalog=minimal_catalog)
    obs = ld.mod['gene'].obs
    obs['n_genes'] = rng.integers(500, 4000, len(ld)).astype(np.int64)
    obs['total_counts_gene'] = rng.integers(1000, 20000, len(ld)).astype(np.float64)
    obs['pct_mito'] = rng.uniform(0, 25, len(ld)).astype(np.float64)
    obs['n_transcripts'] = rng.integers(200, 2500, len(ld)).astype(np.int64)
    obs['total_counts_transcript'] = rng.integers(500, 10000, len(ld)).astype(np.float64)
    return ld

