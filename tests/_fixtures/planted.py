"""``LongData`` builders with planted signal for one specific tool each.

``coexpression_longdata`` plants three isoform modules for
``tl.isoform_coexpression``; ``utr3_longdata`` plants a proximal/distal
polyA shift for the ``pp.utr3_*`` / ``tl.differential_utr3_length`` line;
``event_longdata`` plants a shared latent behind four events for
``tl.coordinated_features(on="event")`` and ``pp.knn_impute_psi``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from lrdata import LongData, TranscriptCatalog

__all__ = ["coexpression_longdata", "event_longdata", "utr3_longdata"]


def coexpression_longdata(n_cells: int = 120, seed: int = 42) -> LongData:
    """Build three modules of three two-isoform genes driven by a shared latent variable.

    The third gene of each module is anti-correlated with the other two;
    five single-isoform noise genes are added.
    """
    rng = np.random.default_rng(seed)
    latents = [rng.normal(0, 1, n_cells) for _ in range(3)]
    module_gene_ids = [
        ("G_MOD1_A", "G_MOD1_B", "G_MOD1_C"),
        ("G_MOD2_D", "G_MOD2_E", "G_MOD2_F"),
        ("G_MOD3_G", "G_MOD3_H", "G_MOD3_I"),
    ]
    tx_ids: list[str] = []
    gene_ids: list[str] = []
    cols: list[np.ndarray] = []
    for gene_trio, z in zip(module_gene_ids, latents, strict=False):
        noise = [rng.normal(0, 0.3, n_cells) for _ in range(3)]
        for gene_id, slope, eps in zip(gene_trio, (1.2, 0.9, -1.1), noise, strict=False):
            p_sig = 1.0 / (1.0 + np.exp(-(slope * z + eps)))
            total = np.maximum(rng.poisson(20, n_cells), 3)
            sig = rng.binomial(total, np.clip(p_sig, 0.05, 0.95))
            tx_ids += [f"{gene_id}_sig", f"{gene_id}_bg"]
            gene_ids += [gene_id, gene_id]
            cols += [sig.reshape(-1, 1), (total - sig).reshape(-1, 1)]
    for i in range(5):
        tx_ids.append(f"G_NOISE_{i}_tx")
        gene_ids.append(f"G_NOISE_{i}")
        cols.append(rng.poisson(15, n_cells).reshape(-1, 1))

    X = np.hstack(cols).astype(np.float32)
    cells = [f"cell_{i:04d}" for i in range(n_cells)]
    genes = sorted(set(gene_ids))
    sel = np.zeros((len(tx_ids), len(genes)), dtype=np.float32)
    sel[np.arange(len(tx_ids)), pd.Index(genes).get_indexer(gene_ids)] = 1.0
    tx_ad = AnnData(
        X=sp.csr_matrix(X), obs=pd.DataFrame(index=cells),
        var=pd.DataFrame({"gene_id": gene_ids}, index=tx_ids),
    )
    gene_ad = AnnData(
        X=sp.csr_matrix(X @ sel), obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(index=genes),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad})


def utr3_longdata(n_cells: int = 80, seed: int = 42) -> LongData:
    """Build two genes, one with a planted 3' UTR length shift between groups.

    gene_A (+): tx_A1 ends at 2000, tx_A2 at 2400; group A favours the
    distal tx_A2, group B the proximal tx_A1. gene_B (-) has two isoforms
    sharing one 3' end (no UTR signal).
    """
    rng = np.random.default_rng(seed)
    genes = pd.DataFrame({
        "chrom": ["chr1", "chr1"], "start": [1000, 3000], "end": [2500, 5000],
        "strand": ["+", "-"], "biotype": "protein_coding",
        "name": ["gene_A", "gene_B"],
    }, index=pd.Index(["gene_A", "gene_B"], name="gene_id"))
    tx_names = ["tx_A1", "tx_A2", "tx_B1", "tx_B2"]
    txs = pd.DataFrame({
        "gene_id": ["gene_A", "gene_A", "gene_B", "gene_B"],
        "chrom": "chr1", "start": [1000, 1000, 3000, 3000],
        "end": [2000, 2400, 4000, 4500], "strand": ["+", "+", "-", "-"],
        "biotype": "protein_coding", "length": [1000, 1400, 1000, 1500],
        "name": tx_names, "novel": False, "id_base": tx_names,
        "support_level": "",
    }, index=pd.Index(tx_names, name="tx_id"))
    exons = pd.DataFrame(
        {"chrom": [], "start": [], "end": [], "strand": [], "exon_number": []},
        index=pd.Index([], name="exon_id"),
    )
    junctions = pd.DataFrame(
        {"chrom": [], "start": [], "end": [], "strand": []},
        index=pd.Index([], name="junction_id"),
    )
    cat = TranscriptCatalog(
        genes=genes, transcripts=txs, exons=exons, junctions=junctions,
        tx2junctions=sp.csr_matrix((4, 0), dtype=bool),
    )

    n_half = n_cells // 2
    groups = ["A"] * n_half + ["B"] * (n_cells - n_half)
    counts = np.zeros((n_cells, 4), dtype=np.float32)
    for i in range(n_half):
        # group A row i, then group B row i (draw order matters for the seed)
        counts[i, 0:2] = rng.multinomial(rng.poisson(30), rng.dirichlet([1.0, 5.0]))
        counts[i, 2:4] = rng.multinomial(rng.poisson(25), rng.dirichlet([1.0, 4.0]))
        counts[n_half + i, 0:2] = rng.multinomial(rng.poisson(30), rng.dirichlet([5.0, 1.0]))
        counts[n_half + i, 2:4] = rng.multinomial(rng.poisson(25), rng.dirichlet([4.0, 1.0]))

    cells = [f"cell_{i:04d}" for i in range(n_cells)]
    obs = pd.DataFrame({"group": groups}, index=cells)
    tx_ad = AnnData(
        X=sp.csr_matrix(counts), obs=obs.copy(),
        var=pd.DataFrame({"gene_id": ["gene_A", "gene_A", "gene_B", "gene_B"]},
                         index=tx_names),
    )
    gene_X = np.column_stack([counts[:, 0] + counts[:, 1], counts[:, 2] + counts[:, 3]])
    gene_ad = AnnData(
        X=sp.csr_matrix(gene_X), obs=obs.copy(),
        var=pd.DataFrame(index=["gene_A", "gene_B"]),
    )
    return LongData({"gene": gene_ad, "transcript": tx_ad}, catalog=cat)


def event_longdata(
    *, n_cells: int = 200, n_genes: int = 8, n_events: int = 30,
    n_tx: int = 24, seed: int = 0, inject_coordination: bool = True,
) -> LongData:
    """``gene`` + ``transcript`` + ``event`` modalities with ~10 % NaN psi.

    With ``inject_coordination`` the first four events follow one shared
    latent variable (events 0 and 2 positively, 1 and 3 negatively); the
    event ``obs`` carries a two-level ``cluster`` column.
    """
    rng = np.random.default_rng(seed)
    cells = [f"cell_{i:04d}" for i in range(n_cells)]
    gene = AnnData(
        X=sp.csr_matrix(rng.poisson(2, size=(n_cells, n_genes)).astype(np.float32)),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(
            {"gene_name": [f"G{i}" for i in range(n_genes)]},
            index=[f"ENSG{i:08d}" for i in range(n_genes)],
        ),
    )
    tx = AnnData(
        X=sp.csr_matrix(rng.poisson(1, size=(n_cells, n_tx)).astype(np.float32)),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(
            {"gene_id": [gene.var_names[i % n_genes] for i in range(n_tx)]},
            index=[f"t{i}" for i in range(n_tx)],
        ),
    )
    psi = rng.uniform(0, 1, size=(n_cells, n_events)).astype(np.float32)
    if inject_coordination:
        latent = rng.normal(0, 1, n_cells)
        for k, sign in enumerate((1, -1, 1, -1)):
            psi[:, k] = np.clip(
                0.5 + sign * 0.4 * latent + 0.05 * rng.normal(0, 1, n_cells), 0, 1,
            )
    psi[rng.random(psi.shape) < 0.1] = np.nan
    event = AnnData(
        X=psi,
        obs=pd.DataFrame({"cluster": rng.choice(["A", "B"], n_cells)}, index=cells),
        var=pd.DataFrame(
            {"event_type": ["SE"] * n_events,
             "gene_id": [gene.var_names[i % n_genes] for i in range(n_events)]},
            index=[f"ev{i}" for i in range(n_events)],
        ),
    )
    return LongData({"gene": gene, "transcript": tx, "event": event})
