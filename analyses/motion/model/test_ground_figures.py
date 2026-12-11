"""The numbers the model-paper figures show: surrogate curves and ablation shifts agree with the frozen JSON (RESUME.md)."""

import numpy as np
import pytest

from analyses.motion.model import ground_figures as gf
from analyses.motion.model import numbers as nb

pytestmark = pytest.mark.skipif(not (gf.FREEZE / "targets_ground.json").exists(), reason="frozen outputs not found")


def test_surrogate_high_mountains_falls_below_half_only_on_real_tracks():
    d = gf.load("surrogate")["terrains"]["HM"]
    j = d["real"]["lags"].index(9350)
    assert d["real"]["alpha"][j] < 0.5 < d["surrogate"]["alpha"][j]
    assert d["real"]["alpha"][j] == pytest.approx(nb.macros()["AlphaFlightNineThreeFiveZeroHM"], abs=0.001)  # the real-track curve of the all-flights surrogate run is the motion alpha*


def test_ablation_homing_removal_lifts_alpha_by_the_shift_in_resume():
    runs = gf.load("targets_ground")["runs"]
    M, unit, band = gf.ablation_matrix(runs, "HM")
    i = [k for k, _ in gf.INGR].index("g_loo_home")
    shift = runs["g_loo_home"]["rows"]["AlphaFlightNineThreeFiveZeroHM"]["measure"] - runs["g4"]["rows"]["AlphaFlightNineThreeFiveZeroHM"]["measure"]
    assert shift == pytest.approx(0.27, abs=0.01) and band[0]
    assert M[i, 0] == pytest.approx(shift / unit[0])
    assert np.isnan(M[:, gf.ABL.index(("RetraceOneDiffAll", "retrace"))]).all()  # no data macro for HM
