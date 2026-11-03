"""Tests for the breadth classes of ``sclr.tl.splicing_variability``."""

from __future__ import annotations

import pandas as pd

from sclr.tl.splicing_variability import _classify


def _per(rows):
    return pd.DataFrame(rows, columns=["feature_id", "group", "rho", "converged", "significant"])


def test_classes_follow_the_breadth_of_significance():
    per = _per([
        ("G_one", "A", 0.4, True, True),
        ("G_one_of_two", "A", 0.4, True, True), ("G_one_of_two", "B", 0.0, True, False),
        ("G_half", "A", 0.05, True, True), ("G_half", "B", 0.1, True, True),
        ("G_half", "C", 0.0, True, False), ("G_half", "D", 0.0, True, False),
        ("G_third", "A", 0.3, True, True), ("G_third", "B", 0.0, True, False), ("G_third", "C", 0.0, True, False),
        ("G_none", "A", 0.0, True, False), ("G_none", "B", 0.0, True, False),
        ("G_unfit", "A", 0.2, False, False),
    ])
    cl = _classify(per, ["G_one", "G_one_of_two", "G_half", "G_third", "G_none", "G_unfit", "G_untested"])
    assert cl["classification"].astype(str).to_dict() == {
        "G_one": "overdispersed_contextual",
        "G_one_of_two": "overdispersed_contextual",
        "G_half": "overdispersed_global",
        "G_third": "overdispersed_contextual",
        "G_none": "sampling_like",
        "G_unfit": "untestable",
        "G_untested": "untestable",
    }
