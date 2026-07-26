"""Auto-generate the API-reference pages by walking the ``sclr`` source tree.

Run at build time by ``mkdocs-gen-files``. For every public module under
``src/sclr`` it emits a virtual ``reference/<...>.md`` holding a single
mkdocstrings ``:::`` directive, plus a ``reference/SUMMARY.md`` that
``mkdocs-literate-nav`` turns into the nav tree.

Objects are documented once, at their definition site. ``__init__`` files
are skipped even though they are where ``sclr`` re-exports its public
names: documenting both would give every function two anchors and make
cross-references ambiguous. The curated entry points live on the home
page instead.

Private modules are skipped wholesale — ``_resolvers``, ``_stats``,
``_fasta``, ``_version`` and the per-subpackage helpers (``pp/_utils``,
``pl/_browser_helpers``, ``core/_reader_utils``, …). They are
implementation, and several are documented at length in ``CLAUDE.md``
for maintainers rather than for users.
"""

from __future__ import annotations

from pathlib import Path

import mkdocs_gen_files

SRC = Path(__file__).resolve().parent.parent / "src"

#: Reachable on disk but not part of the API. ``sclr.datasets`` is a
#: placeholder that ``sclr.__init__._SUBPACKAGES`` does not expose, so it
#: would otherwise render as an empty reference page.
SKIP_TOP_LEVEL = {"datasets"}

nav = mkdocs_gen_files.Nav()

for path in sorted(SRC.rglob("*.py")):
    module_path = path.relative_to(SRC).with_suffix("")
    parts = list(module_path.parts)

    # Hidden dirs / Jupyter checkpoints.
    if any(p.startswith(".") for p in parts):
        continue
    if parts[-1] in ("__init__", "__main__"):
        continue
    # Private modules and private subpackages.
    if any(p.startswith("_") for p in parts):
        continue
    # parts[0] is always "sclr"; the subpackage is parts[1].
    if len(parts) > 1 and parts[1] in SKIP_TOP_LEVEL:
        continue

    identifier = ".".join(parts)
    doc_path = Path("reference", *parts).with_suffix(".md")
    nav[tuple(parts)] = Path(*parts).with_suffix(".md").as_posix()

    with mkdocs_gen_files.open(doc_path, "w") as fd:
        fd.write(f"::: {identifier}\n")

    mkdocs_gen_files.set_edit_path(doc_path, path.relative_to(SRC.parent))

with mkdocs_gen_files.open("reference/SUMMARY.md", "w") as summary:
    summary.writelines(nav.build_literate_nav())
