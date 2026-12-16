"""Shared pytest fixtures for the scLR test suite.

Small deterministic ``AnnData`` fixtures for the modality shapes a
``LongData`` holds (cell barcodes identical across modalities), plus one
session-scoped ``LongData`` with the whole variability / coordination
line already run (``coordination_ldata``; ``coordination_ld`` is a
per-test copy of it). Builders for new tests live
in ``tests/_fixtures`` (``make_ldata``, ``make_catalog``, ``write_bam``).
"""

from __future__ import annotations

import sys

import matplotlib
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

matplotlib.use("Agg")

N_CELLS = 50
N_GENES = 100
N_TX = 200
N_JC = 80
N_EVENTS = 30


def _cell_names(n: int = N_CELLS) -> list[str]:
    return [f"cell_{i:04d}" for i in range(n)]


def replace_results(payload: dict, df: pd.DataFrame, table: str = "results") -> None:
    """Swap a table in a ``uns`` payload (``payload["tables"][name]``)."""
    payload["tables"][table] = df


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
    """Build an event modality with a dense float32 ψ matrix containing NaN."""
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
    """Build a small but valid TranscriptCatalog wired to the gene/tx/jc fixtures."""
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


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    if "matplotlib.pyplot" in sys.modules:
        sys.modules["matplotlib.pyplot"].close("all")


COORD_N_PERMS = 300


@pytest.fixture(scope="session")
def coordination_ldata():
    """320 cells × 25 genes with the variability / coordination line run once.

    Seed 42 with elevated coordinated fraction plants a strong enough signal
    that ``coordinated_splicing`` yields non-empty edges, modules and
    module_activity. Tests must not mutate it; copy what you change.
    """
    import sclr
    from tests._fixtures.synthetic_longdata import make_synthetic_longdata

    ld = make_synthetic_longdata(
        n_cells=320, n_genes=25,
        frac_deterministic=0.24, frac_stochastic=0.36, frac_coordinated=0.40,
        coordination_strength=0.9, seed=42,
    )
    sclr.pp.normalize_proportion(ld, modality="transcript")
    sclr.pp.normalize_total(ld, modality="gene_sr")
    sclr.pp.log1p(ld, modality="gene_sr")
    sclr.pp.isoform_state(ld)
    sclr.tl.dtu(ld, groupby="cell_type", method="chi2")
    sclr.tl.die(ld, groupby="cell_type", top_k_isoforms=3)
    sclr.tl.switch(ld, along="cell_type")
    sclr.tl.splicing_variability(ld, groupby="cell_type")
    pytest.importorskip("igraph")
    pytest.importorskip("leidenalg")
    sclr.tl.coordinated_splicing(
        ld, groupby="cell_type", n_perms=COORD_N_PERMS, detect_modules=True,
        random_state=0,
    )
    sclr.tl.differential_variability(
        ld, condition="condition", group_a="A", group_b="B",
        n_perms=40, random_state=0,
    )
    sclr.tl.differential_coordination(
        ld, condition="condition", group_a="A", group_b="B",
        sub_groupby="cell_type", n_perms=100, random_state=0,
        detect_modules=True,
    )
    sclr.tl.rbp_association(
        ld, target="feature",
        target_features=["Gene20", "Gene21", "Gene22", "Gene23"],
        expression_modality="gene_sr", expression_layer=None,
        rbp_list=["RBP0", "RBP1", "RBP2", "RBP3"], groupby="cell_type",
    )
    return ld


@pytest.fixture
def coordination_ld(coordination_ldata):
    """Return a private copy of ``coordination_ldata`` for tests that write to it."""
    return coordination_ldata.copy()
