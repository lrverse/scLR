"""Private statistical kernels for scLR.

This subpackage hosts the reusable statistical primitives — likelihood
models, permutation nulls, network construction, BH-FDR — used by
multiple public ``tl.*`` and ``pp.*`` functions. **Nothing here is part
of the public API.** Users call ``sclr.tl.*`` / ``sclr.pp.*``; the
public functions call into this package.

Modules
-------
_models
    Over-dispersed count-composition likelihoods. Dirichlet-Multinomial
    (log-likelihoods, Minka fixed-point fit on a log-likelihood plateau,
    LRT against Multinomial, pooled-vs-split LRT) and Beta-Binomial
    (per-transcript fit, pooled-vs-split LRT).
_association
    ``corr_matrix_nan_aware`` — the shared pairwise-complete Spearman /
    Pearson kernel — plus its long-form wrapper, per-group Spearman,
    Fisher-Z combination, and the RBP-target association layer.
_testing
    Contingency-table pooling and the seeded Fisher / χ² dispatch;
    cluster-aware permutation nulls with a Clopper-Pearson upper bound;
    Benjamini-Hochberg with an optional mask.
_usage
    Per-cell and per-gene isoform-usage summaries: dominant transcript,
    dominant-fraction matrix, isoform entropy, Jensen-Shannon
    divergence², switching indicator, and the per-gene coverage cascade
    that gates coordination and variability analyses.
_network
    Candidate selection, pair-set scoring, network construction,
    symmetric pair set for differential coordination, edge
    classification, Leiden community detection (call-time optional
    dependency), module summarization, Jaccard overlap.
_spatial
    KNN spatial weights and NaN-tolerant Moran's I with a permutation
    p-value. HSIC kernels are routed through :mod:`sclr.ext.splisosm`.
_wnn
    Weighted Nearest Neighbors across k ≥ 2 modalities.
_maxent
    MaxEntScan 5'/3' splice-site scoring.
"""
