"""Tests for ``sclr.tl.coordinated_features`` on the event modality."""

from __future__ import annotations

import sclr
from tests._fixtures.planted import event_longdata


class TestCoordinatedFeaturesEventMode:
    def test_event_mode_recovers_coordinated_pairs(self):
        ld = event_longdata(n_cells=200, n_events=30, seed=0)
        sclr.tl.coordinated_features(
            ld, on="event", method="spearman",
            groupby="cluster",
            n_perms=200, min_shared_cells=20, random_state=0,
            detect_modules=False,
        )
        scores = ld.mod["event"].uns["coordinated_splicing"]["tables"]["scores"]
        top = scores.copy()
        top["abs_z"] = top["z_score"].abs()
        top = top.sort_values("abs_z", ascending=False).head(6)
        # the planted pairs among events 0-3 should dominate the |z| ranking
        planted = {("ev0", "ev1"), ("ev2", "ev3"), ("ev0", "ev2"),
                   ("ev0", "ev3"), ("ev1", "ev2"), ("ev1", "ev3")}
        seen = {tuple(sorted([a, b])) for a, b in zip(top["feature1"], top["feature2"], strict=False)}
        assert len(seen & planted) >= 3

    def test_event_payload_lives_on_event_modality(self):
        ld = event_longdata(n_cells=120, n_events=12, seed=0)
        sclr.tl.coordinated_features(
            ld, on="event", method="pearson",
            n_perms=100, random_state=0,
            detect_modules=False,
        )
        p = ld.mod["event"].uns["coordinated_splicing"]
        assert set(p) == {"params", "tables", "summary"}
        assert p["params"]["on"] == "event"
        assert "scores" in p["tables"]
