"""Smoke-verify tutorials by executing the cheap cells and parsing the
heavy ones. The full BAM walks are skipped (10+ min each on a 70 GB
BAM); we exercise enough to confirm the new API is wired up correctly
end-to-end.
"""

from __future__ import annotations

import ast
import json
import sys
import time
import traceback
from pathlib import Path

import nbformat

NB_DIR = Path(__file__).parent

# Per-notebook lists of cell-INDEXES that should be skipped from real
# execution (still parsed for syntax). These are the heavy BAM walkers
# whose runtime would dwarf a smoke test.
SKIP_EXEC = {
    "BAM_tutorial.ipynb": {
        12,   # pl.coverage    — full BAM walk
        14,   # pl.read_stack  — full BAM walk
        24,   # intra_read_coupling — heavy
        25,   # heatmap that depends on #24
        27,   # pl.browser — heavy
        30,   # assign_reads_to_transcripts — heavy
        31,   # depends on #30
        33,   # splicing_order — heavy
        34,   # depends on #33
    },
    "CBS2_tutorial.ipynb": {
        # WNN (#69) iterates muon over every modality; we skip it
        # here for runtime budget. Downstream cells use the
        # concat_pca embedding (#68) which IS executed.
        69,
    },
}


def smoke(notebook_name: str) -> tuple[int, int, int]:
    """Returns (executed_ok, parse_ok_only, failed)."""
    nb = nbformat.read(NB_DIR / notebook_name, as_version=4)
    ns: dict = {}
    executed_ok = parse_ok_only = failed = 0

    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        src = "".join(cell.source) if isinstance(cell.source, list) else cell.source
        try:
            ast.parse(src)
        except SyntaxError as e:
            failed += 1
            print(f"  cell #{idx}: SYNTAX ERROR — {e}")
            continue

        if idx in SKIP_EXEC.get(notebook_name, set()):
            parse_ok_only += 1
            print(f"  cell #{idx}: parse-only (skip exec — heavy BAM walk)")
            continue

        t0 = time.time()
        try:
            exec(src, ns)
            dt = time.time() - t0
            executed_ok += 1
            tag = "" if dt < 5 else f" ({dt:.1f}s)"
            print(f"  cell #{idx}: ok{tag}")
        except Exception:
            failed += 1
            print(f"  cell #{idx}: FAILED ({time.time()-t0:.1f}s)")
            traceback.print_exc(limit=6, file=sys.stdout)
            # Stop on first failure inside a notebook — later cells
            # likely depend on this one's output and would cascade.
            return executed_ok, parse_ok_only, failed
    return executed_ok, parse_ok_only, failed


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    total_ok = total_skip = total_fail = 0
    for nb_name in ("BAM_tutorial.ipynb", "CBS2_tutorial.ipynb"):
        if only is not None and nb_name != only:
            continue
        print(f"\n=== {nb_name} ===")
        ok, skip, fail = smoke(nb_name)
        total_ok += ok
        total_skip += skip
        total_fail += fail
        print(f"--- {nb_name}: executed={ok} parsed-only={skip} failed={fail} ---")
    print(f"\nTOTAL: executed={total_ok} parse-only={total_skip} failed={total_fail}")
    sys.exit(1 if total_fail else 0)


if __name__ == "__main__":
    main()
