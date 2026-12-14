"""Container-level result payload shared by the two pair analyses."""

from __future__ import annotations

import pandas as pd
from lrdata import LongData

from sclr._resolvers import write_uns_payload


def write_pair_payload(
    ldata: LongData,
    df: pd.DataFrame,
    key_added: str,
    *,
    params: dict,
    n_genes_tested: int,
    n_pairs_tested: int,
    metrics: dict | None = None,
) -> None:
    """Write a pair-test table to ``ldata.uns[key_added]`` with its three summary counts.

    ``summary`` carries ``n_genes_tested``, ``n_pairs_tested`` and
    ``n_sig_at_fdr_0_05`` (plus ``metrics`` when given).
    """
    n_sig = int((df["p_adj"] < 0.05).sum()) if "p_adj" in df.columns and len(df) else 0
    summary = {
        "n_genes_tested": int(n_genes_tested),
        "n_pairs_tested": int(n_pairs_tested),
        "n_sig_at_fdr_0_05": n_sig,
    }
    if metrics is not None:
        summary["metrics"] = dict(metrics)
    write_uns_payload(ldata, key_added, params=params, tables={"results": df}, summary=summary)
