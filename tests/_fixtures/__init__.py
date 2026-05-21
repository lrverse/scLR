"""Test-only fixtures for scLR.

These helpers are NOT part of the scLR public API. Anything here is
test-internal — used by unit, integration, and parity tests.

Modules
-------
synthetic_isoform
    Three-class (deterministic / stochastic / coordinated) Dirichlet-
    Multinomial isoform simulator with known ground truth.
synthetic_longdata
    Wraps the synthetic isoform AnnData into a :class:`~sclr.LongData`
    with proper ``gene`` / ``transcript`` modalities, ``var['gene_id']``,
    and a ``condition`` column for differential tests.
"""
