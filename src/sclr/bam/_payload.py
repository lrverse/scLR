"""Container-level result payloads for the BAM pair analyses.

``intra_read_coupling`` and ``splicing_order`` both test *pairs* of
features within a gene, and both depend on the catalog plus the raw BAM
rather than on any single modality — so their results land on
``LongData.uns`` rather than a modality's ``uns``, and both report the
same three summary counts. This is the one place that shape is written.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from lrdata import LongData
from sclr._resolvers import write_uns_payload


def write_pair_payload(
    ldata: LongData,
    df: pd.DataFrame,
    key_added: str,
    *,
    params: dict,
    feature_axis: str,
    n_genes_tested: int,
    n_pairs_tested: int,
    metrics: Optional[dict] = None,
) -> None:
    """Write a pair-test result to ``ldata.uns[key_added]``.

    Parameters
    ----------
    ldata, key_added
        Where the payload lands. Container-level, so read it back with
        :func:`sclr._resolvers.read_uns_payload` and ``modality=None``.
    df
        Result table, indexed by ``gene_id`` plus the two feature levels.
    params
        Call parameters, recorded verbatim under ``payload["params"]``.
    feature_axis
        What a row is — ``"event_pair"`` or ``"intron_pair"``.
    n_genes_tested, n_pairs_tested
        Counts for ``payload["summary"]``; testable pairs are a small
        fraction of the pairs seen, so both are worth recording.
    metrics
        Optional extra summary entries (timings, read counts).
    """
    n_sig = (
        int((df["p_adj"] < 0.05).sum())
        if "p_adj" in df.columns and len(df) > 0
        else 0
    )
    summary = {
        "n_genes_tested": int(n_genes_tested),
        "n_pairs_tested": int(n_pairs_tested),
        "n_sig_at_fdr_0_05": n_sig,
    }
    if metrics:
        summary["metrics"] = dict(metrics)
    write_uns_payload(
        ldata,
        key_added,
        params=params,
        tables={"results": df},
        source_modality="<catalog+bam>",
        feature_axis=feature_axis,
        summary=summary,
    )
