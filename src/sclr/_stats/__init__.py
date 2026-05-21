"""Private statistical kernels for scLR.

This subpackage hosts all reusable statistical primitives — DM/BB fits,
permutation nulls, network construction, BH-FDR — used by multiple
public ``tl.*`` and ``pp.*`` functions. **Nothing here is part of the
public API.** Users call ``sclr.tl.*`` / ``sclr.pp.*``; the public
functions call into this package.

Modules
-------
_fdr
    Benjamini-Hochberg adjusted p-values; supports a `mask=` argument so
    callers can restrict BH to a subset of converged tests.
_dm
    Dirichlet-Multinomial: log-likelihoods, Minka fixed-point fit
    (log-likelihood plateau convergence), LRT against Multinomial and
    pooled-vs-split LRT.
_beta_binomial
    Per-transcript beta-binomial fit and pooled-vs-split LRT primitive
    (shared by ``tl.dtu(method='beta_binomial')`` and event tools).
_correlation
    NaN-aware pairwise Spearman across feature matrix columns;
    per-group Spearman; Fisher-Z combination across groups.
_permutation
    Cluster-aware Multinomial permutation null for coordination tests;
    Clopper-Pearson upper-bounded permutation p-value; generic label-
    permutation null for differential tests.
_contingency
    Top-K + 'other' pooling; Fisher / chi-square dispatch.
_topology
    Dominant transcript per gene, dominant-fraction matrix, isoform
    entropy, Jensen-Shannon divergence², switching indicator.
_coverage
    Per-gene coordination filter gate (multi-step coverage cascade).
_network
    Candidate selection, pair-set scoring, network construction,
    symmetric pair set for differential coordination, edge classification,
    Leiden community detection (call-time optional dependency),
    module summarization, Jaccard overlap.
_rbp
    Per-(target, RBP) Spearman correlation aggregated across clusters or
    contrasted between conditions.
"""
