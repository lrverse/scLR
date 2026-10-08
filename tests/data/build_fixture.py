"""Build the real-data fixture from FLAMES Day 55 tutorial output.

This script uses the production ``sclr.read_flames`` reader (no duplicated
loading logic) to subset a FLAMESv2 output directory to 50 cells × 5000
genes × 1000 transcripts, and writes:

  - ``flames_day55_mini.h5lr``   ~2.5 MB
  - ``flames_day55_mini.gtf.gz``  GTF subset (~100 KB) covering the
                                  selected 1000 transcripts (plus sibling
                                  transcripts of the same genes), used by
                                  catalog / events integration tests.

The input FLAMES output directory is **not** in the repo. Provide it via
either a CLI flag or an environment variable — there is no hard-coded
fallback path::

    python tests/data/build_fixture.py --flames-out /path/to/FLAMES_out
    # or
    SCLR_FLAMES_DAY55=/path/to/FLAMES_out python tests/data/build_fixture.py
"""

from __future__ import annotations

import argparse
import gzip
import os
import re
from pathlib import Path

import numpy as np

import sclr

OUT_DIR = Path(__file__).parent
OUT_H5LR = OUT_DIR / "flames_day55_mini.h5lr"
OUT_GTF = OUT_DIR / "flames_day55_mini.gtf.gz"

N_CELLS = 50
N_TX_TOP = 1000
N_GENE_TOP = 5000


def _resolve_flames_out(cli_path: str | None) -> Path:
    """Resolve the FLAMES output directory.

    Priority: ``--flames-out`` CLI > ``SCLR_FLAMES_DAY55`` env var. No
    machine-specific fallback — better to error loudly than to silently
    rebuild the fixture from the wrong source.
    """
    if cli_path:
        source = ("--flames-out", cli_path)
    else:
        env = os.environ.get("SCLR_FLAMES_DAY55")
        if not env:
            msg = (
                "FLAMES Day 55 path not provided. Pass --flames-out PATH or "
                "set SCLR_FLAMES_DAY55=PATH. The directory must contain a "
                "FLAMESv2 output: gene_count.csv.gz, oarfish.count.mtx.gz, "
                "oarfish.barcodes.txt, oarfish.features.txt, "
                "isoform_annotated.gtf.gz."
            )
            raise SystemExit(
                msg
            )
        source = ("SCLR_FLAMES_DAY55", env)
    p = Path(source[1])
    if not p.is_dir():
        msg = f"FLAMES_out directory not found at {p} (from {source[0]})."
        raise SystemExit(
            msg
        )
    return p


def _subset_gtf(
    source: Path, dest: Path, keep_tx_ids: set[str], keep_gene_ids: set[str]
) -> None:
    """Write a GTF subset keeping only lines for ``keep_tx_ids`` / ``keep_gene_ids``.

    Strategy: gene-feature rows keyed on ``gene_id`` in ``keep_gene_ids``;
    everything else keyed on ``transcript_id`` in ``keep_tx_ids``.
    """
    gid_re = re.compile(r'gene_id "([^"]+)"')
    tid_re = re.compile(r'transcript_id "([^"]+)"')
    n_in = n_out = 0
    with gzip.open(source, "rt") as src, gzip.open(dest, "wt") as dst:
        for line in src:
            n_in += 1
            if line.startswith("#"):
                dst.write(line)
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9:
                continue
            feat = fields[2]
            attr = fields[8]
            if feat == "gene":
                m = gid_re.search(attr)
                if m and m.group(1) in keep_gene_ids:
                    dst.write(line)
                    n_out += 1
            else:
                m = tid_re.search(attr)
                if m and m.group(1) in keep_tx_ids:
                    dst.write(line)
                    n_out += 1
    print(f"  GTF subset: {n_in} input lines → {n_out} output lines")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Build the FLAMES Day 55 mini fixture for the scLR test suite "
            "from a real FLAMESv2 output directory."
        ),
    )
    ap.add_argument(
        "--flames-out",
        default=None,
        help=(
            "Path to a FLAMESv2 output directory. If omitted, falls back to "
            "the SCLR_FLAMES_DAY55 environment variable; if that is also "
            "unset, the script errors out."
        ),
    )
    args = ap.parse_args(argv)
    flames_out = _resolve_flames_out(args.flames_out)
    source_gtf = flames_out / "isoform_annotated.gtf.gz"

    print(f"reading {flames_out} via sclr.read_flames")
    ld_full = sclr.read_flames(flames_out)
    print(f"  loaded: {ld_full.n_obs} cells, "
          f"gene={ld_full.mod['gene'].n_vars}, transcript={ld_full.mod['transcript'].n_vars}")

    # --- subset cells -------------------------------------------------
    cells = list(ld_full.mod['gene'].obs_names[:N_CELLS])
    print(f"  selected cells: {len(cells)}")

    # --- subset transcripts: top-N by total expression -----------------
    tx_sums = np.asarray(ld_full.mod['transcript'].X.sum(axis=0)).ravel()
    top_tx_idx = np.argsort(tx_sums)[::-1][:N_TX_TOP]
    top_tx_idx = np.sort(top_tx_idx)
    selected_tx = list(ld_full.mod['transcript'].var_names[top_tx_idx])
    print(f"  selected transcripts: {len(selected_tx)} (top by expression)")

    # --- subset genes: top-N by expression ----------------------------
    gene_sums = np.asarray(ld_full.mod['gene'].X.sum(axis=0)).ravel()
    top_gene_idx = np.argsort(gene_sums)[::-1][:N_GENE_TOP]
    top_gene_idx = np.sort(top_gene_idx)
    selected_genes = list(ld_full.mod['gene'].var_names[top_gene_idx])
    print(f"  selected genes: {len(selected_genes)} (top by expression)")

    # --- assemble mini LongData ---------------------------------------
    # We slice the AnnData objects directly and reassemble — no manual
    # X-matrix construction.
    gene_ad = ld_full.mod['gene'][cells, selected_genes].copy()
    tx_ad = ld_full.mod['transcript'][cells, selected_tx].copy()

    # Pull gene_id mapping for transcripts from the GTF directly.
    # We use a quick parse here because the full-fixture LongData has no
    # catalog yet (sclr.read_flames default is build_catalog=False).
    cat_full = sclr.TranscriptCatalog.from_gtf(source_gtf)
    tx_ad.var["gene_id"] = (
        cat_full.transcripts.loc[selected_tx, "gene_id"].to_numpy()
    )
    selected_tx_genes = set(tx_ad.var["gene_id"])

    # Use sclr LongData with the subsetted modalities.
    ld_mini = sclr.LongData({"gene": gene_ad, "transcript": tx_ad})
    print(repr(ld_mini))

    # --- write h5lr ---------------------------------------------------
    if OUT_H5LR.exists():
        OUT_H5LR.unlink()
    sclr.write_h5lr(str(OUT_H5LR), ld_mini)
    print(f"wrote {OUT_H5LR} ({OUT_H5LR.stat().st_size / 1024:.1f} KB)")

    # --- write subsetted GTF ------------------------------------------
    # Keep both the explicit selected_tx and any other transcripts of the
    # transcript-modality genes (so the catalog has enough alternatives
    # to detect events on these genes).
    keep_tx_ids = set(selected_tx)
    # Also include sibling transcripts of the same genes, so detect_events
    # has alternative isoforms to compare against.
    sibling_tx = cat_full.transcripts.index[
        cat_full.transcripts["gene_id"].isin(selected_tx_genes)
    ]
    keep_tx_ids.update(sibling_tx)
    keep_gene_ids = selected_tx_genes

    if OUT_GTF.exists():
        OUT_GTF.unlink()
    _subset_gtf(source_gtf, OUT_GTF, keep_tx_ids, keep_gene_ids)
    print(f"wrote {OUT_GTF} ({OUT_GTF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
