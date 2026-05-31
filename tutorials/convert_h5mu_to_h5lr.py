"""One-time converter from legacy scLR ``.h5mu`` to lrdata ``.h5lr``.

The pre-1.0 scLR wrote ``LongData`` to ``.h5mu`` and serialised the
``TranscriptCatalog`` under ``uns/catalog/`` with a private h5py
column-typed-dataset format. The 1.0 release moved IO to ``.h5lr``
where the catalog lives in a top-level ``/catalog`` group written by
``anndata.io.write_elem``. The on-disk shapes are not compatible.

This script reads a legacy ``.h5mu``, reconstructs the
``TranscriptCatalog`` from the old format, optionally derives the
``obs["raw_barcode"]`` column (now required by every
``sclr.bam.*`` function), and writes a fresh ``.h5lr``.

Usage::

    python tutorials/convert_h5mu_to_h5lr.py \\
        path/to/legacy.h5mu \\
        path/to/new.h5lr \\
        --raw-barcode-strip '-\\d+$'   # for 10x-suffixed obs_names
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import h5py
import mudata
import numpy as np
import pandas as pd
import scipy.sparse as sp

import sclr
from lrdata import LongData, TranscriptCatalog


def _decode(value):
    return value.decode() if isinstance(value, bytes) else value


def _read_column(group: h5py.Group, name: str):
    ds = group[name]
    arr = ds[...]
    hint = ds.attrs.get("dtype")
    if isinstance(hint, bytes):
        hint = hint.decode()
    if hint == "list_str":
        out = []
        for s in arr:
            sv = _decode(s)
            out.append(json.loads(sv) if sv else [])
        return out
    if hint == "bool":
        return arr.astype(bool)
    if hint == "int":
        return np.asarray(arr, dtype=np.int64)
    if hint == "float":
        return np.asarray(arr, dtype=np.float64)
    return [_decode(s) for s in arr]


def _read_df(group: h5py.Group) -> pd.DataFrame:
    index = _read_column(group, "_index")
    idx_name = group["_index"].attrs.get("name")
    if isinstance(idx_name, bytes):
        idx_name = idx_name.decode()
    cols_attr = group.attrs.get("columns")
    if cols_attr is not None:
        cols = [_decode(c) for c in cols_attr]
    else:
        cols = [k for k in group.keys() if k != "_index"]
    data = {col: _read_column(group, col) for col in cols}
    return pd.DataFrame(data, index=pd.Index(index, name=idx_name))


def _read_csr(group: h5py.Group) -> sp.csr_matrix:
    data = group["data"][...]
    indices = group["indices"][...]
    indptr = group["indptr"][...]
    shape = tuple(int(x) for x in group.attrs["shape"])
    return sp.csr_matrix((data, indices, indptr), shape=shape)


def read_legacy_catalog(h5mu_path: Path) -> TranscriptCatalog:
    """Reconstruct the catalog from the legacy ``/uns/catalog/`` layout."""
    with h5py.File(h5mu_path, "r") as f:
        if "uns/catalog" not in f:
            raise ValueError(
                f"{h5mu_path}: /uns/catalog group not found; the file was "
                f"not written by the legacy scLR catalog serializer."
            )
        grp = f["uns/catalog"]
        genes = _read_df(grp["genes"])
        transcripts = _read_df(grp["transcripts"])
        exons = _read_df(grp["exons"]).reset_index(drop=True)
        junctions = _read_df(grp["junctions"])
        cds = _read_df(grp["cds"]).reset_index(drop=True) if "cds" in grp else None
        utr = _read_df(grp["utr"]).reset_index(drop=True) if "utr" in grp else None
        events = _read_df(grp["events"]) if "events" in grp else None
        tx2j = _read_csr(grp["tx2junctions"])
    return TranscriptCatalog(
        genes=genes,
        transcripts=transcripts,
        exons=exons,
        junctions=junctions,
        tx2junctions=tx2j,
        cds=cds,
        utr=utr,
        events=events,
    )


def convert(
    h5mu_path: Path,
    h5lr_path: Path,
    *,
    raw_barcode_strip: str | None = None,
) -> None:
    catalog = read_legacy_catalog(h5mu_path)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r"Element .* was written without encoding metadata",
        )
        mdata = mudata.read_h5mu(str(h5mu_path))
    if "catalog" in mdata.uns:
        del mdata.uns["catalog"]

    ld = LongData(mdata, catalog=catalog)

    if raw_barcode_strip is not None:
        regex = re.compile(raw_barcode_strip)
        ld.obs["raw_barcode"] = [regex.sub("", str(n)) for n in ld.obs_names]

    sclr.write_h5lr(str(h5lr_path), ld)
    print(
        f"wrote {h5lr_path} "
        f"({h5lr_path.stat().st_size / 1e6:.1f} MB) "
        f"with catalog={'present' if ld.catalog is not None else 'absent'} "
        f"raw_barcode={'populated' if 'raw_barcode' in ld.obs.columns else 'absent'}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input_h5mu", type=Path)
    ap.add_argument("output_h5lr", type=Path)
    ap.add_argument(
        "--raw-barcode-strip",
        default=None,
        help=(
            "Optional regex applied to each obs_name to derive "
            "obs['raw_barcode'] (the canonical column read by sclr.bam.*). "
            r"Pass '-\\d+$' for 10x-suffixed obs_names; omit for BAMs whose "
            "barcode tag matches obs_names verbatim."
        ),
    )
    args = ap.parse_args()
    convert(
        args.input_h5mu,
        args.output_h5lr,
        raw_barcode_strip=args.raw_barcode_strip,
    )


if __name__ == "__main__":
    main()
