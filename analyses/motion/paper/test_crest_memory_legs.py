"""Tests of crest_memory_legs.py: synthetic routes with a known answer, and a check of the JSON when it exists."""

import json
from pathlib import Path

import numpy as np
import pytest

from analyses.motion.paper import crest_memory_legs as cm

JSON = Path(__file__).parent / "out" / "crest_memory_legs.json"
KS = np.array([10, 100, 300, 900])  # lags in 10 m steps


def straight(n=2000):
    return np.column_stack([np.arange(n) * 10.0, np.zeros(n)])


def reversal(half=1000):
    """East for `half` steps, then straight back west (a 180 degree reversal at point index half)."""
    x = np.r_[np.arange(half + 1) * 10.0, (half - np.arange(1, half + 1)) * 10.0]
    return np.column_stack([x, np.zeros(len(x))])


def test_straight_leg_has_memory_one_at_every_lag():
    assert np.allclose(cm.lag_cos(straight(), KS), 1.0)


def test_reversal_uncut_is_negative_where_a_lag_spans_it():
    r = reversal()
    c = cm.lag_cos(r, KS)
    assert c[0] > 0.97 and c[1] > 0.8  # short lags barely meet the reversal
    assert c[3] < 0  # 9 km: 900 of the 1100 pairs straddle it


def test_reversal_cut_at_the_turn_gives_one_for_every_lag():
    r = reversal()
    legs = cm.legs_cos(r, [1000], KS)
    assert len(legs) == 2
    for L, c in legs:
        assert L == pytest.approx((1000 - cm.MARGIN_PTS) * 10.0)
        assert np.allclose(c[np.isfinite(c)], 1.0)
    assert np.isfinite(legs[0][1]).all()  # 9 km lag still fits in a 9.5 km leg


def test_margin_and_ends():
    # no cut: the whole route; one cut: way out ends 500 m before the turn, the last leg starts 500 m after it, no margin at the route ends
    assert cm.leg_bounds(2001, []) == [(0, 2000)]
    assert cm.leg_bounds(2001, [1000]) == [(0, 950), (1050, 2000)]
    assert cm.leg_bounds(2001, [1000], margin=0) == [(0, 1000), (1000, 2000)]
    # two turn-backs closer than the margins leave no leg between them
    assert cm.leg_bounds(2001, [1000, 1060]) == [(0, 950), (1110, 2000)]
    # a turn-back within the margin of the start leaves no way out
    assert cm.leg_bounds(2001, [30]) == [(80, 2000)]


def test_turnbacks_located_by_position_in_order():
    # out 10 km east and back along the same line: the turn at the east end is found once, at point 1000
    r = reversal()
    cuts, d = cm.locate_turnbacks(r, np.array([[10000.0 + 100.0, 50.0]]))
    assert cuts == [1000] and d[0] < 200
    # a turn-back far from the route is not in the piece
    assert cm.locate_turnbacks(r, np.array([[5000.0, 5000.0]])) == ([], [])
    # out to x = 5000, back to 0, out again: the turns are at points 500 and 1000; two turn-backs in order are taken at their own pass
    x = np.r_[np.arange(0, 501) * 10.0, 5000.0 - np.arange(1, 501) * 10.0, np.arange(1, 501) * 10.0]
    r2 = np.column_stack([x, np.zeros(len(x))])
    cuts, _ = cm.locate_turnbacks(r2, np.array([[5000.0, 0.0], [0.0, 0.0]]))
    assert cuts == [500, 1000]


def test_lag_entry_needs_pairs():
    short = straight(30)  # 29 tangents
    c = cm.lag_cos(short, KS)
    assert np.isfinite(c[0]) and np.isnan(c[1:]).all()


@pytest.mark.skipif(not JSON.exists(), reason="run the json stage first")
def test_json_open_check_and_curve():
    d = json.loads(JSON.read_text())
    for u, v in d["open_check"]["at"].items():
        assert abs(v["diff"]) < cm.CHECK_TOL, (u, v)
    v = np.array(d["returned_legs"]["value"])
    n = np.array(d["legs_n"])
    ok = n >= cm.MIN_LEGS
    assert (v[ok] > -1).all() and (v[ok] <= 1).all()
    assert d["returned_legs"]["value"][0] > 0.9  # at 100 m a leg is almost straight


def u_turn(L=20000.0, R=600.0):
    """East for L, a semicircle of radius R to the left, west for L on the line y = 2 R (10 m steps, the turn is a smooth U, as a real one)."""
    n = int(L / 10)
    th = np.linspace(-np.pi / 2, np.pi / 2, int(np.pi * R / 10))[1:-1]
    x = np.r_[np.arange(n + 1) * 10.0, L + R * np.cos(th), L - np.arange(n + 1) * 10.0]
    y = np.r_[np.zeros(n + 1), R + R * np.sin(th), np.full(n + 1, 2 * R)]
    return np.column_stack([x, y]), n + len(th) // 2


def test_crest_path_cut_at_its_turn_back():
    r, apex = u_turn()
    cuts = cm.path_cuts(r)
    assert len(cuts) == 1 and abs(cuts[0] - apex) <= 60  # the detector puts the turn at the largest angle, near the middle of the U
    parent, L, cos, ncut = cm.crest_rows([r, straight(4000)], KS, cut=True)
    assert list(parent) == [0, 0, 1] and list(ncut) == [1, 0]
    assert cos[0, 0] > 0.97 and cos[1, 0] > 0.97 and cos[2, -1] == pytest.approx(1.0)  # at 100 m the legs are straight; the straight path stays 1 at 9 km
    # uncut: one row per path, the 9 km lag straddles the U
    parent, L, cos, ncut = cm.crest_rows([r, straight(4000)], KS, cut=False)
    assert list(parent) == [0, 1] and cos[0, -1] < 0.9
