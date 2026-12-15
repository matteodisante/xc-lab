"""Tests of returned_rescaled: alpha*(tau / t_return) of synthetic tracks, and the checks of its JSON (skipped when it is not written)."""

import json

import numpy as np
import pytest

from analyses.motion.paper import returned_rescaled as rr


def alpha_of_track(t, x, y, t_ret, n_flights=3):
    """alpha*(f) and f of identical flights through the code of the script (flights with the same track, weight 1), on the f where the track is long enough."""
    m = rr.flight_msd(t, x, y, 0.0, t_ret)
    keep = int(np.isfinite(m).sum())
    msd = np.tile(m[:keep], (n_flights, 1))
    a, _ = rr.alpha_curves(msd, np.ones((1, n_flights)))
    return rr.F[:keep], a[0], m[:keep]


def test_straight_line_is_ballistic():
    t = np.arange(0, 7201.0)
    f, a, m = alpha_of_track(t, 5.0 * t, 0 * t, t_ret=3600.0)
    assert np.allclose(m, (5.0 * f * 3600.0) ** 2, rtol=1e-6)  # MSD = (v lag)^2 exactly
    assert np.allclose(a, 1.0, atol=1e-6)


def test_out_and_back_walk_turns_negative_after_f_1():
    t = np.arange(0, 7201.0)
    x = 5.0 * np.minimum(t, 7200.0 - t)  # out for t_ret = 3600 s, straight back home
    f, a, m = alpha_of_track(t, x, 0 * t, t_ret=3600.0)
    assert f[-1] >= 1.9  # the track is 2 t_return long: f up to 2
    assert a[f < 0.06].min() > 0.9  # ballistic at small f
    assert a[f >= 1.3].max() < 0.0  # the MSD falls once the lag is past the turn home
    assert m[np.argmin(np.abs(f - 2))] < m[np.argmin(np.abs(f - 1))] / 3  # and is far below its value at f = 1


def test_a_flight_contributes_only_where_its_track_is_long_enough():
    t = np.arange(0, 3601.0)  # track of 1 t_return only
    m = rr.flight_msd(t, 5.0 * t, 0 * t, 0.0, 3600.0)
    assert np.isfinite(m[rr.F <= 1.0 + 1e-9]).all()
    assert np.isnan(m[rr.F > 1.0 + 1e-9]).all()


def test_origins_start_at_departure():
    t = np.arange(0, 7201.0)
    x = np.where(t < 1000, 1e6, 5.0 * (t - 1000.0))  # a wild take-off phase before the departure at t = 1000 s
    m = rr.flight_msd(t, x, 0 * t, 1000.0, 3000.0)
    k = np.flatnonzero(rr.F * 3000.0 >= 300)[0]
    assert np.isclose(m[k], (5.0 * rr.F[k] * 3000.0) ** 2, rtol=1e-6)


@pytest.fixture(scope="module")
def result():
    if not rr.OUT.exists():
        pytest.skip("returned_rescaled.json not written")
    return json.loads(rr.OUT.read_text())


def test_json_curves(result):
    assert result["params"]["n_boot"] == 1000 and result["params"]["level"] == 0.95
    for t, r in result["terrains"].items():
        f, n = np.array(r["f"]), np.array(r["flights_at_f"])
        assert (np.diff(f) > 0).all() and (np.diff(n) <= 0).all() and n.min() >= 100
        v, (lo, hi) = np.array(r["alpha"]["value"]), np.array(r["alpha"]["band"])
        assert len(f) == len(v) == len(lo) == len(hi)
        assert ((lo <= v + 1e-9) & (v <= hi + 1e-9)).mean() > 0.9  # the band holds the point estimate (the percentile band of a skewed draw can miss it a little)
        assert r["flights"] == n[0] or r["flights"] >= n[0]
