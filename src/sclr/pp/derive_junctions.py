"""Derive an approximate cell × junction matrix from transcript counts.

Only sicelore (among the supported readers) emits a native cell ×
junction matrix; this function reconstructs an approximate one from
transcript-level quantification for the others:

    JC[c, J] = sum_t  tx_counts[c, t] * tx2junctions[t, J]

A read of transcript T contributes here to EVERY junction of T, not
only the junctions the read physically spans. This inflates totals
(~ avg junctions-per-tx), smears coverage heterogeneity (3'-bias is
invisible), cannot find novel junctions, and breaks beta-binomial /
Dirichlet-Multinomial assumptions on the resulting matrix.

The output is tagged ``var["derivation_method"] = "tx_derived"`` and a
``UserWarning`` is emitted; :func:`pp.compute_psi` checks the tag and
emits its own ``RuntimeWarning``.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

import mudata

from sclr._constants import JUNCTION, TRANSCRIPT
from sclr._exceptions import CatalogError, ValidationError
from sclr.core.longdata import LongData


def derive_junctions_from_transcripts(
    ldata: LongData,
    *,
    copy: bool = False,
) -> Optional[LongData]:
    """Build ``mod['junction']`` from transcript counts × catalog.tx2junctions.

    Parameters
    ----------
    ldata
        Must have ``mod['transcript']`` and a :class:`TranscriptCatalog`.
        ``mod['junction']`` is overwritten if it already exists (a
        :class:`UserWarning` is emitted in that case).
    copy
        Standard semantics. ``False`` (default) mutates in place;
        ``True`` returns a new :class:`LongData`.

    Raises
    ------
    ModalityMissingError
        Transcript modality not present.
    CatalogError
        No catalog attached.
    ValidationError
        Some transcripts in ``mod['transcript']`` are not in
        ``catalog.transcripts`` (cannot resolve their junctions).
    """
    if copy:
        ldata = ldata.copy()

    ldata.require(TRANSCRIPT, _caller="pp.derive_junctions_from_transcripts")
    if not ldata.has_catalog:
        raise CatalogError(
            "pp.derive_junctions_from_transcripts requires ldata.catalog "
            "(needs catalog.tx2junctions to map transcripts → junctions)."
        )

    cat = ldata.catalog
    tx_ad = ldata.tx

    cat_idx = cat.transcripts.index.get_indexer(tx_ad.var_names)
    unknown = (cat_idx == -1)
    if unknown.any():
        sample = list(tx_ad.var_names[unknown][:3])
        raise ValidationError(
            f"derive_junctions_from_transcripts: {int(unknown.sum())} transcript(s) "
            f"in mod['transcript'] are not in catalog.transcripts (e.g. "
            f"{sample}); cannot resolve their junctions."
        )

    tx2j = cat.tx2junctions[cat_idx]

    # JC = tx_counts @ tx2junctions  (cells × junctions)
    X_tx = tx_ad.X if sp.issparse(tx_ad.X) else sp.csr_matrix(tx_ad.X)
    JC = sp.csr_matrix(X_tx @ tx2j.astype(np.float32)).astype(np.float32)

    # Keep ALL catalog junctions (not just those used here): they may
    # still be referenced by event definitions consumed downstream by
    # pp.compute_psi. Unused columns are simply all-zero.
    jc_var = cat.junctions.copy()
    jc_var["derivation_method"] = "tx_derived"

    if "junction" in ldata.mod:
        warnings.warn(
            "pp.derive_junctions_from_transcripts: replacing existing "
            "junction modality.",
            UserWarning,
            stacklevel=2,
        )

    jc_ad = AnnData(
        X=JC,
        obs=pd.DataFrame(index=tx_ad.obs_names.copy()),
        var=jc_var,
    )

    with mudata.set_options(pull_on_update=False):
        ldata.mod[JUNCTION] = jc_ad
        ldata.update()

    warnings.warn(
        "pp.derive_junctions_from_transcripts: junction counts derived from "
        "transcript counts × catalog.tx2junctions are an APPROXIMATION — "
        "a transcript read is counted once per containing junction, ignoring "
        "actual read-level junction-spanning evidence and 3'-bias coverage "
        "heterogeneity. The new modality carries "
        "var['derivation_method'] = 'tx_derived'; downstream tools warn or "
        "refuse based on this tag.",
        UserWarning,
        stacklevel=2,
    )

    return ldata if copy else None
