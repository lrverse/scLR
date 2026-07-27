"""The ``show=`` contract, enforced across every ``sclr.pl`` export.

Two plotting backends live in ``pl`` and they need different things:

* the matplotlib exports hand back an artifact owned by ``pyplot``'s
  global figure registry, so something must decide when that figure is
  flushed — that is what ``show=`` is for. Once flushed it is also
  *closed*, so the artifact must not be handed back as well.
* the ggtracks exports return a ``ggplot``, a plain value with no global
  registry behind it. It renders itself once as a cell result and there
  is nothing for ``show=`` to do, so those signatures do not carry one.

The split is easy to erode one function at a time, which is how the
package previously ended up with 35 exports defaulting ``show=True`` and
16 defaulting ``False``. These tests fail the moment it starts again.
"""

from __future__ import annotations

import inspect

import matplotlib
import pytest

matplotlib.use("Agg")

import sclr.pl as pl  # noqa: E402 — after the backend is pinned

GRAMMAR = {
    "browser", "coverage", "editing_track", "gene_body_coverage", "sashimi",
    "junction_arc", "protein_domains", "read_stack", "splicing_order_arrows",
    "tracks", "tss_arch",
}


def _exports():
    return {n: getattr(pl, n) for n in pl.__all__}


class TestSignatureContract:
    def test_every_matplotlib_export_defaults_show_true(self):
        offenders = {
            n: inspect.signature(f).parameters["show"].default
            for n, f in _exports().items()
            if "show" in inspect.signature(f).parameters
            and inspect.signature(f).parameters["show"].default is not True
        }
        assert not offenders

    def test_no_grammar_export_takes_show(self):
        offenders = [
            n for n in GRAMMAR
            if "show" in inspect.signature(getattr(pl, n)).parameters
        ]
        assert not offenders

    def test_grammar_set_matches_what_returns_a_ggplot(self):
        """Membership is declared here, so it must match the signatures.

        Anything without ``show=`` is a grammar plot and vice versa; a new
        export lands in exactly one camp and this is where that is stated.
        """
        without_show = {
            n for n, f in _exports().items()
            if "show" not in inspect.signature(f).parameters
        }
        assert without_show == GRAMMAR | {"umap"}

    def test_show_is_keyword_only(self):
        positional = [
            n for n, f in _exports().items()
            if (p := inspect.signature(f).parameters.get("show")) is not None
            and p.kind is not inspect.Parameter.KEYWORD_ONLY
        ]
        assert not positional

    @pytest.mark.parametrize("name", sorted(GRAMMAR))
    def test_grammar_exports_still_take_save(self, name):
        """Dropping ``show=`` must not have taken ``save=`` with it."""
        assert "save" in inspect.signature(getattr(pl, name)).parameters


class TestDocumentedContract:
    def test_matplotlib_returns_sections_admit_none(self):
        missing = []
        for n, f in _exports().items():
            if "show" not in inspect.signature(f).parameters:
                continue
            doc = inspect.getdoc(f) or ""
            head = doc.partition("Returns\n-------\n")[2].partition("\n")[0]
            if not head.endswith("or None") or "``show=True``" not in doc:
                missing.append(n)
        assert not missing

    def test_grammar_docs_do_not_promise_a_show(self):
        offenders = [
            n for n in GRAMMAR
            if "show=" in (inspect.getdoc(getattr(pl, n)) or "").replace(
                "There is no ``show=``", ""
            )
        ]
        assert not offenders


class TestReturnBehaviour:
    """One representative from each finaliser, exercised both ways."""

    def test_ax_finaliser_returns_none_when_shown(self, ldata_with_qc):
        assert pl.qc_scatter(ldata_with_qc, show=True) is None

    def test_ax_finaliser_returns_axes_when_not_shown(self, ldata_with_qc):
        ax = pl.qc_scatter(ldata_with_qc, show=False)
        assert isinstance(ax, matplotlib.axes.Axes)

    def test_fig_finaliser_returns_none_when_shown(self, ldata_with_qc):
        assert pl.qc_violin(ldata_with_qc, show=True) is None

    def test_fig_finaliser_returns_axes_list_when_not_shown(self, ldata_with_qc):
        axes = pl.qc_violin(ldata_with_qc, show=False)
        assert axes and all(isinstance(a, matplotlib.axes.Axes) for a in axes)

    def test_save_still_runs_on_the_show_path(self, ldata_with_qc, tmp_path):
        """``show=True`` returning ``None`` must not skip ``save=``."""
        out = tmp_path / "qc.png"
        assert pl.qc_scatter(ldata_with_qc, show=True, save=out) is None
        assert out.exists() and out.stat().st_size > 0
