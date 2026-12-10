"""Tests of the relief80 turn-back study: detector-independent estimators on synthetic routes, and the numbers of the JSONs against the cache (skipped without the disk)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analyses.motion.model import noturn_memory as nm
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import relief80_legs as rl
from analyses.motion.unified import relief80_outcome as ro
from analyses.motion.unified import turnbacks as tbm

OUT = rc.OUT
HAVE_DISK = rc.CACHE.exists() and (rc.CACHE / "flights.parquet").exists()
need_disk = pytest.mark.skipif(not HAVE_DISK, reason="relief80 cache not mounted")


def route(legs, step=500.0):
    """Polyline of straight legs [(heading_deg, length_m), ...] at a point every `step` m."""
    pts = [(0.0, 0.0)]
    for h, L in legs:
        n = int(round(L / step))
        d = np.array([np.cos(np.deg2rad(h)), np.sin(np.deg2rad(h))]) * step
        for _ in range(n):
            pts.append(tuple(np.array(pts[-1]) + d))
    p = np.array(pts)
    return tbm.arc(p[:, 0], p[:, 1]), p[:, 0], p[:, 1]


# --- outcome classification -------------------------------------------------------------------------------------------------------------------

def test_out_and_back_is_one_return():
    cs, x, y = route([(0, 20000), (180, 20000)])
    ts, ang, _ = tbm.turnbacks(x, y)
    assert len(ts) == 1
    o = ro.outcomes(cs, x, y, ts)
    assert o[0, 0] == 0 and o[0, 1] == 0  # no resume
    assert o[0, 3] < o[0, 2]  # back closer to the take-off: a return


def test_side_track_is_a_detour_pair():
    cs, x, y = route([(0, 15000), (180, 8000), (0, 15000)])
    ts, ang, _ = tbm.turnbacks(x, y)
    assert len(ts) == 2
    o = ro.outcomes(cs, x, y, ts)
    assert o[0, 1] == 1 and o[0, 0] == 0  # the next turn-back restores the heading: resume (pair), not strict
    assert o[1, 1] == 0 and o[1, 3] > o[1, 2]  # the second one moves away from the take-off: neither resume nor return


def test_resume_strict_inside_the_leg():
    # reversal of 130 deg, then the route turns smoothly back to its old heading (no second sharp reversal)
    cs, x, y = route([(0, 15000), (130, 8000), (60, 4000), (10, 20000)])
    ts, ang, _ = tbm.turnbacks(x, y, thr_deg=120)
    assert len(ts) == 1
    assert ro.outcomes(cs, x, y, ts)[0, 0] == 1


# --- estimators ------------------------------------------------------------------------------------------------------------------------------

def test_axial_dot_is_cos_double_angle():
    th = np.array([0.3, 1.1, 2.9])
    T = np.column_stack([np.cos(th), np.sin(th)])
    A = rl.axial(T)
    assert np.allclose(A @ A.T, np.cos(2 * (th[:, None] - th[None, :])))


def test_flight_weighted_identity_and_no_turnback_limit():
    cs, x, y = route([(0, 30000), (170, 30000), (20, 30000)])
    ts, ang, _ = tbm.turnbacks(x, y)
    v = rl.flight_vector(cs, x, y, ts, ang)
    g = lambda n: v[rl.FEATURES[n][0]:rl.FEATURES[n][1]].reshape(rl.FEATURES[n][2])
    P, SC, FN, A, F = g("cache_P"), g("cache_SC"), g("cache_FN"), g("cache_A"), g("cache_F")
    ok = F > 0
    assert np.allclose(P.sum(0)[ok], 1.0)  # every pair has some n
    assert np.allclose((P * SC).sum(0)[ok], A[ok])  # C of the flight = sum_n p_n C_n (own means)
    cs0, x0, y0 = route([(0, 60000)])
    v0 = rl.flight_vector(cs0, x0, y0, [], [])
    P0 = v0[rl.FEATURES["cache_P"][0]:rl.FEATURES["cache_P"][1]].reshape(rl.FEATURES["cache_P"][2])
    assert np.allclose(P0[0][P0[0] > 0], 1.0) and P0[1:].sum() == 0  # no turn-back: all pairs in class 0


def test_rejoin_keeps_steps_and_straight_without_turnbacks():
    cs, x, y = route([(0, 20000), (90, 10000), (200, 20000)])
    rng = np.random.default_rng(1)
    nx, ny = rl.rejoin_random_sign(x, y, [], rng)
    assert np.allclose(nx, x) and np.allclose(ny, y)
    ts, _, _ = tbm.turnbacks(x, y)
    nx, ny = rl.rejoin_random_sign(x, y, ts, rng)
    assert len(nx) == len(x)
    assert np.allclose(np.hypot(np.diff(nx), np.diff(ny)), np.hypot(np.diff(x), np.diff(y)))  # step lengths kept


def test_two_way_weights_average_one_and_bootstrap_band(monkeypatch):
    monkeypatch.setattr(rc.fz, "FACTORS", ("pilot", "day"))  # the synthetic table has no flight_id: the take-off site factor of the freeze default is tested in test_freeze.py
    n = 2000
    t = pd.DataFrame({"pilot": np.arange(n) % 300, "date": ["d%d" % (i % 50) for i in range(n)]})
    tw = rc.TwoWay(t, n_boot=400, seed=3)
    m = np.mean([tw.w(b).mean() for b in range(400)])
    assert abs(m - 1.0) < 0.05
    c = np.random.default_rng(0).poisson(2.0, n).astype(float)
    L = np.full(n, 1e5)
    r, lo, hi = rc.boot_rate(c, L, np.ones(n, bool), tw)
    assert lo < r < hi and abs(r - 2.0) < 0.15


# --- JSON numbers against the cache ------------------------------------------------------------------------------------------------------------

@need_disk
def test_rates_match_cache():
    R = json.load(open(OUT / "rates.json"))
    fl = pd.read_parquet(rc.CACHE / "flights.parquet")
    fl = fl[fl["L_c"] > 0]
    for name, sel in (("all", np.ones(len(fl), bool)), ("lowland", (fl["profile_80"] == "lowland").to_numpy()),
                      ("high mountains/closed", ((fl["profile_80"] == "high mountains") & fl["closed"]).to_numpy())):
        d = fl[sel]
        assert R["rate"][name]["n_flights"] == len(d)
        assert R["rate"][name]["per_100km"] == pytest.approx(1e5 * d["n_tb"].sum() / d["L_c"].sum(), rel=1e-9)
        lo, hi = R["rate"][name]["band90"]
        assert lo < R["rate"][name]["per_100km"] < hi
    n3 = sum(R["rate"][t]["n_flights"] for t in rc.TERRAINS)
    assert n3 == R["rate"]["all"]["n_flights"]
    # the grid column W = 3 km, thr = 120 deg is the main rate
    assert R["grid"]["all"]["3000/120"] == pytest.approx(R["rate"]["all"]["per_100km"], rel=1e-9)


@need_disk
def test_outcome_shares_and_rates_consistent():
    O = json.load(open(OUT / "outcome.json"))
    R = json.load(open(OUT / "rates.json"))
    for name, v in O["groups"].items():
        s = v["share_resume"]["value"] + v["share_return"]["value"] + v["share_other"]["value"]
        assert s == pytest.approx(1.0, abs=1e-9)
        assert v["rate_tb"]["value"] == pytest.approx(R["rate"][name]["per_100km"], rel=1e-9)  # same flights, same lengths
        assert v["rate_resume"]["value"] + v["rate_return"]["value"] + v["rate_other"]["value"] == pytest.approx(v["rate_tb"]["value"], rel=1e-9)
        assert v["rate_resume_strict"]["value"] <= v["rate_resume"]["value"] + 1e-12


@need_disk
def test_legs_json_internal_consistency():
    Lg = json.load(open(OUT / "legs.json"))["groups"]
    R = json.load(open(OUT / "rates.json"))
    for name in ("lowland", "low mountains", "high mountains"):
        g = Lg[name]
        assert g["n_flights"] <= R["rate"][name]["n_flights"] and g["n_flights"] > 0.97 * R["rate"][name]["n_flights"]
        d = g["decomp_flight"]
        for km in ("10", "30"):
            a, b = d["at_km"]["C_pred"][km]["value"], d["at_km"]["C_all"][km]["value"]
            assert d["pred_minus_C_at_km"][km]["value"] == pytest.approx(a - b, abs=1e-6)
            lo, hi = d["at_km"]["C_all"][km]["band"]
            assert lo <= b <= hi or abs(b - 0.5 * (lo + hi)) < 0.05
        # sum_n p_n at one lag is 1
        k = 5
        tot = sum(d["curves"][c]["value"][k] for c in ("p_0", "p_1", "p_2", "p_3p"))
        assert tot == pytest.approx(1.0, abs=1e-6)
        # C_0 with legs at the lags both estimators share has the same order of magnitude (pairs vs whole stretches)
        assert abs(d["at_km"]["C_0"]["10"]["value"] - g["legs"]["C_at_km"]["10"]["value"]) < 0.2


@need_disk
def test_legs_agree_with_old_run_on_the_alps():
    """The new Alps C(u) (open and closed, flight-weighted) stays in the range of the old open-flight number at 3 km (route C = 0.58-0.8)."""
    Lg = json.load(open(OUT / "legs.json"))["groups"]
    c3 = Lg["high mountains/alps"]["decomp_flight"]["at_km"]["C_all"]["3"]["value"]
    assert 0.4 < c3 < 0.9


@need_disk
def test_numbers_file_matches_sources():
    N = json.load(open(rc.PAPER / "out" / "relief80_turns.json"))
    R = json.load(open(OUT / "rates.json"))
    O = json.load(open(OUT / "outcome.json"))
    assert N["rates"]["all"]["per_100km"] == R["rate"]["all"]["per_100km"]
    assert N["populations"]["n_flights"]["all"] == R["n_flights"]["all"] == 126798
    for g in ("lowland", "high mountains/pyrenees"):
        assert N["outcome"][g]["share_return"]["value"] == O["groups"][g]["share_return"]["value"]
    # events table: one row per turn-back, outcomes exhaustive, rates agree with the rates json
    ev = pd.read_parquet(rc.CACHE.parent / "turnbacks_events.parquet")
    assert len(ev) == R["rate"]["all"]["n_turnbacks"]
    assert set(ev["outcome"]) <= {"resume", "return", "other"}
    assert (ev["t_since_start_s"] >= 0).all() and ((ev["u_over_L"] >= 0) & (ev["u_over_L"] <= 1)).all()
    assert (ev["abs_angle_deg"] >= 119.9).all()
    sh = (ev["outcome"] == "return").mean()
    assert sh == pytest.approx(O["groups"]["all"]["share_return"]["value"], abs=1e-9)


@need_disk
def test_null_and_axial_numbers_sane():
    Nn = json.load(open(OUT / "null_compare.json"))["groups"]
    hm = Nn["high mountains"]
    assert hm["null"]["n_turnbacks"] < hm["real"]["n_turnbacks"]  # random signs: about half of the joints reverse
    d = hm["at_km"]["C_1"]["30"]
    assert d["diff"]["value"] == pytest.approx(d["real"]["value"] - d["null"]["value"], abs=1e-9)
    Lg = json.load(open(OUT / "legs.json"))["groups"]["high mountains"]
    assert -1 <= Lg["axial_route"]["C_at_km"]["10"]["value"] <= 1
    # axial memory is at least the squared-heading memory bound: C_2 >= 2 C^2 - 1
    c, c2 = Lg["decomp_flight"]["at_km"]["C_all"]["10"]["value"], Lg["axial_route"]["C_at_km"]["10"]["value"]
    assert c2 >= 2 * c * c - 1 - 0.05
