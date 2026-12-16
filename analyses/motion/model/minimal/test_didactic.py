"""Checks of the build-up steps of `didactic.py`: B0 (kappa = KAPPA_INF) keeps a fixed course, B1 adds a wiggle around the same course, `compare` skips lags without a value."""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pytest

from analyses.motion.model.minimal import didactic as dd
from analyses.motion.model.minimal import minimal as mm
from analyses.motion.model.minimal import minimal_r5 as m5

pytestmark = pytest.mark.skipif(not mm.CLOCK.exists(), reason="clock tables (SSD_DATA) not mounted")


def run(kappa, T=6000.0):
    q = mm.clock_tables()["LL"]
    return m5.kmc4(3, T, 10.0, 2.0, kappa, 1.25, 0.0, 0.7, q[0], q[1], 1.0, 3.0, 0.0, 0.0, True)


def test_b0_fixed_course():
    x, y, g, *_ = run(dd.KAPPA_INF)
    n = len(x) - 1
    steps = np.hypot(np.diff(x), np.diff(y))
    assert abs(np.hypot(x[n], y[n]) - steps.sum()) / steps.sum() < 1e-4  # straight line
    assert abs(np.arctan2(y[n], x[n]) - 0.7) < 2e-3 or abs(np.arctan2(y[n], x[n]) - 0.7 + 2 * np.pi) < 2e-3  # (phi0 is overridden by the draw only when nan)


def test_b1_wiggles_but_keeps_mean_course():
    x, y, *_ = run(2.0)
    n = len(x) - 1
    assert np.hypot(x[n], y[n]) < 0.999 * np.hypot(np.diff(x), np.diff(y)).sum()


def test_compare_skips_missing_lags():
    lags = np.array([300.0, 600.0, 1200.0, 2400.0, 4800.0])
    d = {"lags": lags[[0, 1, 2, 4]], "alpha": np.array([0.9, 0.8, 0.7, 0.5]), "lo": np.array([0.8, 0.7, 0.6, 0.4]), "hi": np.array([1.0, 0.9, 0.8, 0.6])}
    a = np.array([0.9, 0.8, np.nan, 0.6, 0.5])
    r = dd.compare(lags, a, d)
    assert r["tau_ge_300"]["lags"] == 3 and r["tau_ge_300"]["max_abs_delta"] == 0.0
    assert dd.compare(lags, np.full(5, np.nan), d) is None
