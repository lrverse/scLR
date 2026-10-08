"""Tests for ``sclr.tl.cluster_by_splicing`` recovering planted programs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from sklearn.metrics import adjusted_rand_score

import sclr
from sclr import LongData


class TestClusterBySplicing:
    def test_recovers_two_programs(self):
        # two splicing programs: events 0-9 high in A / low in B, events
        # 10-19 the reverse, 15 % of psi unmeasured
        rng = np.random.default_rng(0)
        n_cells = 80
        psi = rng.uniform(0.3, 0.7, size=(n_cells, 30)).astype(np.float32)
        psi[:40, :10] = np.clip(0.85 + 0.05 * rng.normal(0, 1, (40, 10)), 0, 1)
        psi[40:, :10] = np.clip(0.15 + 0.05 * rng.normal(0, 1, (40, 10)), 0, 1)
        psi[:40, 10:20] = np.clip(0.15 + 0.05 * rng.normal(0, 1, (40, 10)), 0, 1)
        psi[40:, 10:20] = np.clip(0.85 + 0.05 * rng.normal(0, 1, (40, 10)), 0, 1)
        mask = rng.random(psi.shape) < 0.15
        psi[mask] = np.nan
        true_prog = np.array(["A"] * 40 + ["B"] * 40)
        cells = [f"cell_{i:04d}" for i in range(n_cells)]
        gene = AnnData(
            X=sp.csr_matrix(rng.poisson(2, size=(n_cells, 4)).astype(np.float32)),
            obs=pd.DataFrame({"true_prog": true_prog}, index=cells),
            var=pd.DataFrame(
                {"gene_name": [f"G{i}" for i in range(4)]},
                index=[f"ENSG{i:08d}" for i in range(4)],
            ),
        )
        tx = AnnData(
            X=sp.csr_matrix(rng.poisson(1, size=(n_cells, 8)).astype(np.float32)),
            obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(
                {"gene_id": [gene.var_names[0]] * 8},
                index=[f"t{i}" for i in range(8)],
            ),
        )
        event = AnnData(
            X=psi, obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(
                {"event_type": ["SE"] * 30, "gene_id": [gene.var_names[0]] * 30},
                index=[f"ev{i}" for i in range(30)],
            ),
        )
        ld = LongData({"gene": gene, "transcript": tx, "event": event})
        sclr.pp.knn_impute_psi(ld, on="event", random_state=0)
        sclr.tl.cluster_by_splicing(ld, on="event", cluster="spectral", k=2, random_state=0)
        ari = adjusted_rand_score(
            true_prog, ld.mod["event"].obs["splicing_cluster"].astype(str).to_numpy(),
        )
        assert ari > 0.5
