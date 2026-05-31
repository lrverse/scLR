"""Per-cell isoform-usage Shannon entropy.

For each cell ``c`` and gene ``g`` with ≥ 2 transcripts and at least
one read::

    p_t   =  count[c, t]  /  Σ_t' count[c, t']     for each tx t ∈ g
    H[c, g]  =  − Σ_t  p_t · log_base(p_t)         (Shannon entropy)

The base defaults to 2 (entropy in bits). A maximally-polyfunctional
cell (uniform over ``K`` transcripts) has ``H = log_base(K)``; a cell
that uses exactly one transcript has ``H = 0``. ``NaN`` when the
per-cell per-gene total is zero (= gene not detected in that cell).

The result lands on the **gene** modality (one column per gene, one
row per cell):

  - ``ldata.mod['gene'].layers["isoform_entropy"]``  — cells × genes dense
    ``float32`` matrix (NaN for un-expressed (cell, gene) pairs).
  - ``ldata.mod['gene'].obs["isoform_entropy_mean"]`` — per-cell mean
    entropy across genes with ≥ 2 detected isoforms in that cell.

When ``groupby`` is set, a per-cluster comparison + Mann-Whitney U
test is run on the per-(cell, gene) entropies and the result lands at
``ldata.mod['gene'].uns[key_added]`` as the standard addon §2.7 payload.

Why long-read shines here
-------------------------
Per-cell isoform proportions are directly observable from long reads
(one molecule → one transcript). Short-read scRNA-seq must invoke EM
quantification (Salmon / RSEM) to estimate them, which folds in
inferential uncertainty that propagates into the entropy estimate.
The long-read entropy is therefore a cleaner cell-state readout —
high entropy cells are genuinely polyfunctional, not just badly
quantified.
"""

from __future__ import annotations

from typing import Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import mannwhitneyu

from sclr._resolvers import resolve_group_pairs, write_uns_payload
from sclr._stats._fdr import bh_fdr
from lrdata import LongData


__all__ = ["isoform_diversity"]


def isoform_diversity(
    ldata: LongData,
    *,
    layer: Optional[str] = None,
    base: float = 2.0,
    min_tx_per_gene: int = 2,
    min_total_per_cell_gene: int = 1,
    groupby: Optional[str] = None,
    reference: Optional[str] = None,
    contrasts: Union[
        Literal["pairwise", "one_vs_rest"], Sequence[tuple[str, str]]
    ] = "pairwise",
    layer_added: str = "isoform_entropy",
    obs_col_added: str = "isoform_entropy_mean",
    key_added: str = "isoform_diversity",
    write_results_uns: bool = True,
    copy: bool = False,
) -> Optional[LongData]:
    """Per-(cell, gene) Shannon entropy of isoform usage.

    Parameters
    ----------
    ldata
        :class:`LongData` with the transcript modality and a
        ``var['gene_id']`` column mapping transcripts to genes.
    layer
        Transcript-modality layer to read counts from. ``None``
        (default) uses ``.X``. Pass ``layer="counts"`` to be explicit
        on a modality that may also carry normalised layers.
    base
        Logarithm base for the entropy. Default 2.0 → bits;
        use ``base=np.e`` for nats.
    min_tx_per_gene
        Skip genes with fewer than this many transcripts in the
        transcript modality. Default 2 — entropy is degenerate for
        single-transcript genes (always 0).
    min_total_per_cell_gene
        Per-(cell, gene) read total below which the entry is NaN
        (the gene is not detected in that cell).
    groupby
        Optional column on ``ldata.mod['gene'].obs``. When provided, a
        per-pair Mann-Whitney U test on the per-(cell, gene) entropy
        distribution between groups is run, and the result is
        written at ``ldata.mod['gene'].uns[key_added]`` (addon §2.7).
    reference, contrasts
        Forwarded to :func:`sclr._resolvers.resolve_group_pairs`.
    layer_added
        Output layer name on the gene modality.
    obs_col_added
        Per-cell summary column on ``ldata.mod['gene'].obs`` — the cell's
        mean entropy across genes with ≥ ``min_tx_per_gene``
        detected isoforms.
    key_added
        ``ldata.mod['gene'].uns`` key when ``groupby`` is set.
    write_results_uns
        When ``groupby`` is set: whether to write the differential
        payload (set False to skip the uns write but keep the layer
        + obs column). Default True.
    copy
        Standard semantics.

    Returns
    -------
    None or :class:`LongData`
        When ``copy=False`` (default), mutates ``ldata`` in place;
        otherwise returns the copy.

    Raises
    ------
    ValueError
        ``base`` ≤ 0 / equal to 1; thresholds non-positive;
        ``min_tx_per_gene`` < 2; missing ``var['gene_id']``;
        ``groupby`` not in ``ldata.mod['gene'].obs``.
    """
    if copy:
        ldata = ldata.copy()
    if base <= 0.0 or base == 1.0:
        raise ValueError(
            f"isoform_diversity: base={base!r}; must be > 0 and != 1."
        )
    if min_tx_per_gene < 2:
        raise ValueError(
            f"isoform_diversity: min_tx_per_gene={min_tx_per_gene}; "
            "must be ≥ 2 (entropy is identically 0 for a 1-iso gene)."
        )
    if min_total_per_cell_gene < 1:
        raise ValueError(
            f"isoform_diversity: min_total_per_cell_gene="
            f"{min_total_per_cell_gene}; must be ≥ 1."
        )

    if "transcript" not in ldata.mod:


        raise ValueError("tl.isoform_diversity" + f" requires modality {'transcript'!r}.")
    tx = ldata.mod['transcript']
    gene = ldata.mod['gene']
    if "gene_id" not in tx.var.columns:
        raise ValueError(
            "isoform_diversity: mod['transcript'].var has no 'gene_id' "
            "column — required to group transcripts into genes."
        )
    if groupby is not None and groupby not in gene.obs.columns:
        raise ValueError(
            f"isoform_diversity: groupby={groupby!r} not in "
            "ldata.mod['gene'].obs.columns."
        )

    # -----------------------------------------------------------------
    # Pull counts.
    # -----------------------------------------------------------------
    if layer is None:
        X = tx.X
    else:
        if layer not in tx.layers:
            raise ValueError(
                f"isoform_diversity: layer {layer!r} not in "
                f"mod['transcript'].layers (have: {list(tx.layers)!r})."
            )
        X = tx.layers[layer]
    X_dense = X.toarray() if sp.issparse(X) else np.asarray(X)
    X_dense = X_dense.astype(np.float64, copy=False)

    # -----------------------------------------------------------------
    # Per-gene index → list of transcript column indices in mod['transcript'].
    # -----------------------------------------------------------------
    gene_ids = tx.var["gene_id"].astype(str).to_numpy()
    gene_to_cols: dict[str, np.ndarray] = {}
    for i, g in enumerate(gene_ids):
        if not g:
            continue
        gene_to_cols.setdefault(g, []).append(i)
    gene_to_cols = {
        g: np.asarray(v, dtype=np.int64)
        for g, v in gene_to_cols.items()
        if len(v) >= min_tx_per_gene
    }

    # Output entropy matrix on the "gene" modality: rows = cells (matches
    # gene.obs), cols = genes in gene.var (NaN for genes without an
    # entropy estimate — including single-iso genes).
    n_cells, _ = gene.shape
    n_genes_total = gene.n_vars
    gene_var_idx = {str(g): i for i, g in enumerate(gene.var_names)}
    entropy_layer = np.full(
        (n_cells, n_genes_total), np.nan, dtype=np.float32,
    )

    log_b = math_log_base(base)

    # -----------------------------------------------------------------
    # Per-gene entropy computation.
    # -----------------------------------------------------------------
    for gene_id, cols in gene_to_cols.items():
        g_idx = gene_var_idx.get(gene_id)
        if g_idx is None:
            # Gene present in transcript modality but absent from gene
            # modality — drop honestly; the user can join later.
            continue
        sub = X_dense[:, cols]
        totals = sub.sum(axis=1)
        # Cells with total ≥ threshold are testable.
        valid = totals >= min_total_per_cell_gene
        if not valid.any():
            continue
        sub_v = sub[valid]
        totals_v = totals[valid]
        # Avoid divide-by-zero (impossible after valid mask, but guard).
        with np.errstate(invalid="ignore", divide="ignore"):
            p = sub_v / totals_v[:, None]
            # 0 * log(0) := 0 limit. Substitute 0 explicitly.
            p_log_p = np.where(p > 0, p * np.log(p), 0.0)
            entropy_v = -p_log_p.sum(axis=1) / log_b
        entropy_layer[valid, g_idx] = entropy_v.astype(np.float32)

    # -----------------------------------------------------------------
    # Write outputs.
    # -----------------------------------------------------------------
    gene.layers[layer_added] = entropy_layer
    # Per-cell mean across genes with a finite entropy.
    with np.errstate(invalid="ignore"):
        per_cell_mean = np.nanmean(entropy_layer, axis=1)
    gene.obs[obs_col_added] = per_cell_mean.astype(np.float32)

    # -----------------------------------------------------------------
    # Per-cluster differential test (optional).
    # -----------------------------------------------------------------
    if groupby is None or not write_results_uns:
        return ldata if copy else None

    groups = gene.obs[groupby].astype(str).to_numpy()
    group_labels = sorted(pd.unique(groups).tolist())
    if len(group_labels) < 2:
        raise ValueError(
            f"isoform_diversity: need ≥ 2 groups in obs[{groupby!r}]; "
            f"got {group_labels!r}."
        )
    pairs = resolve_group_pairs(
        group_labels, reference=reference, contrasts=contrasts,
    )

    rows: list[dict] = []
    for g_a, g_b in pairs:
        mask_a = (groups == g_a)
        mask_b = (groups == g_b)
        if not mask_a.any() or not mask_b.any():
            continue
        for gene_id, cols in gene_to_cols.items():
            g_idx = gene_var_idx.get(gene_id)
            if g_idx is None:
                continue
            ent = entropy_layer[:, g_idx]
            a = ent[mask_a]
            b = ent[mask_b]
            a = a[np.isfinite(a)]
            b = b[np.isfinite(b)]
            if a.size < 2 or b.size < 2:
                continue
            try:
                res = mannwhitneyu(a, b, alternative="two-sided")
            except ValueError:
                # All identical values within group; test is undefined.
                continue
            rows.append({
                "gene_id": gene_id,
                "group_a": g_a, "group_b": g_b,
                "mean_entropy_a": float(np.mean(a)),
                "mean_entropy_b": float(np.mean(b)),
                "delta_entropy": float(np.mean(b) - np.mean(a)),
                "U_statistic": float(res.statistic),
                "p_value": float(res.pvalue),
                "n_a": int(a.size), "n_b": int(b.size),
            })

    if rows:
        df = pd.DataFrame(rows)
        df["p_adj"] = bh_fdr(df["p_value"].to_numpy())
        df = df.set_index(["gene_id", "group_a", "group_b"])[[
            "mean_entropy_a", "mean_entropy_b", "delta_entropy",
            "U_statistic", "p_value", "p_adj", "n_a", "n_b",
        ]]
    else:
        df = pd.DataFrame(columns=[
            "mean_entropy_a", "mean_entropy_b", "delta_entropy",
            "U_statistic", "p_value", "p_adj", "n_a", "n_b",
        ])
        df.index = pd.MultiIndex.from_tuples(
            [], names=["gene_id", "group_a", "group_b"],
        )

    write_uns_payload(
        gene,
        key_added,
        params={
            "layer": layer,
            "base": float(base),
            "min_tx_per_gene": int(min_tx_per_gene),
            "min_total_per_cell_gene": int(min_total_per_cell_gene),
            "groupby": groupby,
            "reference": reference,
            "contrasts": (contrasts if isinstance(contrasts, str)
                          else "<custom_pair_list>"),
            "layer_added": layer_added,
            "obs_col_added": obs_col_added,
        },
        tables={"results": df},
        source_modality="transcript",
        feature_axis="gene",
        summary={
            "n_genes_tested": int(
                df.reset_index()["gene_id"].nunique()
            ) if len(df) else 0,
            "n_pairs_tested": int(len(df)),
            "n_sig_at_fdr_0_05": int(
                (df["p_adj"] < 0.05).sum()
            ) if len(df) else 0,
        },
    )
    return ldata if copy else None


def math_log_base(base: float) -> float:
    """The natural-log divisor that converts ln to log_base. Pulled
    out as a stub so callers can swap a logarithm helper later."""
    import math
    return math.log(base)
