"""Tests of the per-flight features of the extra motion analyses on routes whose answers are known."""

import numpy as np
import pytest

from analyses.motion.paper import extra_features as ef


def straight(L=60e3, v=10.0, step=500.0):
    s = np.arange(0, L + 1, step)
    return s, s.copy(), np.zeros_like(s), s / v


def test_straight_route_first_passage_and_range():
    s, x, y, t = straight()
    f = ef.flight_features(s, x, y, t)
    assert f["dmax_m"] == pytest.approx(60e3)
    assert f["T_10km"] == pytest.approx(1000.0)  # 10 km at 10 m/s
    assert f["T_50km"] == pytest.approx(5000.0)
    assert np.isnan(f["T_100km"])
    assert f["D_t3600"] == pytest.approx(36e3, rel=0.02)
    assert f["D_s10"] == pytest.approx(10e3, rel=0.01)
    # gyration radius of a segment of length l is l / sqrt(12)
    assert f["R_s10"] == pytest.approx(ef.DS_M * np.sqrt((41**2 - 1) / 12))  # 41 samples of 250 m: the discrete value
    assert f["R_s10"] == pytest.approx(10e3 / np.sqrt(12), rel=0.03)
    assert f["R_t3600"] == pytest.approx(36e3 / np.sqrt(12), rel=0.03)
    assert np.isnan(f["D_s70"]) and np.isnan(f["D_t7200"])
    assert f["cn_10"] == pytest.approx(f["cc_10"])  # C = 1 on a straight line


def test_out_and_back_has_negative_memory_and_returns_to_start():
    s, x, y, t = straight(L=40e3)
    x2 = np.r_[x, x[-2::-1]]
    y2 = np.zeros_like(x2)
    s2 = np.r_[0.0, np.cumsum(np.abs(np.diff(x2)))]
    t2 = s2 / 10.0
    f = ef.flight_features(s2, x2, y2, t2)
    assert f["D_s70"] == pytest.approx(10e3, rel=0.02)  # 70 km = 40 out + 30 back
    assert f["dmax_m"] == pytest.approx(40e3)
    # at u = 30 km: pairs of tangents: both on the same leg (+1) or one on each leg (-1)
    assert -1 <= f["cn_30"] / f["cc_30"] < 0.5
    assert f["cn_2"] / f["cc_2"] > 0.9


def test_short_flight_gives_nan_beyond_its_length():
    s, x, y, t = straight(L=4e3)
    f = ef.flight_features(s, x, y, t)
    assert np.isnan(f["T_5km"]) and np.isnan(f["D_s5"]) and f["cc_10"] == 0
    assert f["cc_2"] > 0 and f["cc_5"] == 0


def test_time_hold_and_circle():
    # a glider that circles at the take-off for an hour, then flies away: the displacement at 1800 s is 0
    t = np.r_[0.0, 4000.0, 4050.0, 4100.0]
    x = np.r_[0.0, 600.0, 1100.0, 1600.0]
    y = np.zeros(4)
    s = np.r_[0.0, np.cumsum(np.abs(np.diff(x)))]
    f = ef.flight_features(s, x, y, t)
    assert f["D_t1800"] == 0.0
    assert f["R_t1800"] == 0.0
