"""Tests for ``sclr.pp.mirror_obsm``."""

from __future__ import annotations

import numpy as np

from sclr import pp
from tests._fixtures.builders import make_ldata


def _ld_with_spatial(n_cells: int = 5, seed: int = 0):
    """Spatial coordinates on ``gene``, mirrored onto every modality."""
    ld = make_ldata(n_cells, {"G1": 2, "G2": 1, "G3": 1}, seed=seed)
    ld.mod["gene"].obsm["spatial"] = np.random.default_rng(seed).uniform(0, 100, (n_cells, 2))
    pp.mirror_obsm(ld, "spatial")
    return ld


class TestMirrorObsm:
    def test_copies_key_onto_other_modalities(self):
        ld = _ld_with_spatial()
        del ld.mod["transcript"].obsm["spatial"]
        pp.mirror_obsm(ld)
        np.testing.assert_array_equal(
            ld.mod["transcript"].obsm["spatial"], ld.mod["gene"].obsm["spatial"],
        )

    def test_noop_when_key_absent(self):
        ld = _ld_with_spatial()
        del ld.mod["gene"].obsm["spatial"]
        pp.mirror_obsm(ld, key="spatial")
        assert "spatial" not in ld.mod["gene"].obsm
