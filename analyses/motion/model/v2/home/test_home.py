"""Tests of the turn-home hazard (home.py): the person-period construction, the solar hour, the bins, the Poisson fit on synthetic data with correlated covariates, the JSON."""

import json
from pathlib import Path

import numpy as np
import pytest

from analyses.motion.model.v2.home import home as H

OUT = H.HERE / "out" / "step0" / "step0_home.json"


def test_solar_hour():
    utc0 = 1590998400.0  # 2020-06-02 08:00:00 UTC
    assert H.solar_hour(utc0, 0, 15.0) == pytest.approx(9.0)
    assert H.solar_hour(utc0, 3600, -15.0) == pytest.approx(8.0)
    assert H.solar_hour(utc0 + 15 * 3600, 0, 30.0) == pytest.approx(1.0)  # 23:00 UTC at 30 deg east wraps to 01:00


def test_person_period_exposure_and_event():
    t_dep, t_stop = 1000.0, 1000.0 + 1900.0
    ct = np.array([0.0, 1000.0, 2000.0, 3000.0])
    cx = np.array([0.0, 3000.0, 6000.0, 9000.0])  # 3 m/s east
    cy = np.zeros(4)
    pp = H.person_period(t_dep, t_stop, ct, cx, cy, 0.0, 0.0)
    assert pp["exposure"].sum() == pytest.approx(1900.0)  # the at-risk time
    assert pp["exposure"].tolist() == [600, 600, 600, 100]
    assert pp["tau"].tolist() == [0, 600, 1200, 1800]
    assert pp["d"] == pytest.approx([3000, 4800, 6600, 8400])
    cols, e, evh, evl = H.flight_cells(t_dep, t_stop, 1, 0, ct, cx, cy, 0.0, 0.0)
    assert e.sum() == pytest.approx(1900.0) and evh.sum() == 1 and evl.sum() == 0  # one event, in the last interval
    assert H.fine_col(pp["hour"][-1:], pp["tau"][-1:], pp["d"][-1:])[0] == cols[np.argmax(evh)]


def test_fine_col_decodes():
    col = H.fine_col(np.array([13.2]), np.array([5000.0]), np.array([12e3]))[0]
    a = np.array([col])
    assert (a // (H.NT * H.ND), (a // H.ND) % H.NT, a % H.ND) == (13, 2, 2)
    assert H.fine_col(np.array([13.0]), np.array([1e6]), np.array([5e5]))[0] % H.ND == H.ND - 1  # beyond 100 km


def test_merge_ends():
    ev = np.array([0, 2, 10, 20, 50, 40, 5, 1, 0.0])
    ex = np.array([0, 5, 10, 20, 50, 40, 5, 2, 0.0])
    m, n = H.merge_ends(ev, ex, min_ev=30)
    assert m.tolist() == [0, 0, 0, 0, 1, 2, 2, 2, 2] and n == 3  # the low end reaches 30 events at index 3, the high end at index 5
    m2, n2 = H.merge_ends(ev, ex, min_ev=0)
    assert n2 > 3


def _simulate(n=8000, seed=1):
    """Flights with a hour of departure, a ground speed, constant true hazard ratios per hour (>= 15 h: 2, < 12 h: 0.5), tau (>= 3 h: 0.6) and d (>= 20 km: 1.6); hour, tau and d
    are correlated (hour = departure + tau, d = speed * tau)."""
    rng = np.random.default_rng(seed)
    ev, ex = np.zeros(H.NCOL), np.zeros(H.NCOL)
    for _ in range(n):
        t_dep, v = rng.uniform(9, 14) * 3600, rng.uniform(5, 20) / 3.6  # solar hour of the departure in s (utc0 = 0, lon0 = 0), m/s
        ct = np.array([0.0, 1e5])
        pp = H.person_period(0.0, 7 * 3600.0, ct, np.array([0.0, v * 1e5]), np.zeros(2), t_dep, 0.0)  # clock: utc0 = t_dep, route starts at the departure
        rate = 0.2 * np.where(pp["hour"] >= 15, 2.0, np.where(pp["hour"] < 12, 0.5, 1.0)) * np.where(pp["tau"] >= 3 * 3600, 0.6, 1.0) * np.where(pp["d"] >= 20e3, 1.6, 1.0)
        hit = rng.random(len(rate)) < 1 - np.exp(-rate * STEP_H)
        stop = int(np.argmax(hit)) + 1 if hit.any() else len(rate)
        col = H.fine_col(pp["hour"][:stop], pp["tau"][:stop], pp["d"][:stop])
        np.add.at(ex, col, H.STEP)
        if hit.any():
            ev[col[-1]] += 1
    return ev, ex


STEP_H = H.STEP / 3600


def test_poisson_recovers_hazard_ratios():
    ev, ex = _simulate()
    e_f, x_f = H.fine_marginals(ev, ex)
    bn = H.Binning(e_f, x_f)
    fit = H.joint_fit(bn, ev, ex)
    hr = lambda f, fine: float(np.exp(fit["coef"][f][bn.map[f][fine]]))
    for fine, true in ((11, 0.5), (12, 1.0), (13, 1.0), (14, 1.0), (16, 2.0)):  # fine hour bins 11-12 ... 16-17
        assert hr("hour", fine) == pytest.approx(true, rel=0.2), ("hour", fine)
    for fine, true in ((2, 1.0), (4, 1.0), (8, 0.6)):  # tau 1-1.5, 2-2.5, 4-4.5 h
        assert hr("tau", fine) == pytest.approx(true, rel=0.2), ("tau", fine)
    for fine, true in ((2, 1.0), (4, 1.6), (6, 1.6)):  # d 10-15, 20-25, 30-35 km (the 15-20 bin is 1.0)
        assert hr("d", fine) == pytest.approx(true, rel=0.2), ("d", fine)
    drop, only = H.deviance_shares(fit)
    assert all(v > 0.02 for v in drop.values())  # each of the three factors matters in the simulation
    # the unique part of a factor is not larger than the part it carries alone plus slack, and all are in [0, 1]
    assert all(0 <= v <= 1.05 for v in list(drop.values()) + list(only.values()))


def test_weighted_corr():
    a = np.arange(10.0)
    assert H.weighted_corr(a, 2 * a + 1, np.ones(10)) == pytest.approx(1.0)
    assert H.weighted_corr(a, -a, np.ones(10)) == pytest.approx(-1.0)


@pytest.mark.skipif(not OUT.exists() or not H.CACHE.exists(), reason="run the summary stage first / disk not mounted")
def test_json_keys_and_ranges():
    r = json.loads(OUT.read_text())
    assert {"counts", "terrain", "split_declared", "hist_turn_hour", "params"} <= set(r)
    for code in ("LL", "LM", "HM"):
        t = r["terrain"][code]
        assert t["counts"] if "counts" in t else True
        for f in ("hour", "tau", "d"):
            nb = len(t["bins"][f]["labels"])
            hr, (lo, hi) = t["joint"]["hr"][f]["value"], t["joint"]["hr"][f]["band"]
            assert len(hr) == len(lo) == len(hi) == nb
            ref = t["joint"]["hr"][f]["ref_bin"]
            assert hr[ref] == pytest.approx(1.0)
            assert all(a is None or a > 0 for a in hr)
            assert 0 <= t["joint"]["drop_one_share"][f]["value"] <= 1.05
        assert all(-1 <= v["value"] <= 1 for v in t["corr"].values())
        # the events of the hazard curves add up to the events of the cell
        assert sum(t["oned_home"]["hour"]["events"]) == pytest.approx(t["events_home"])
        assert sum(t["oned_home"]["hour"]["exposure_h"]) == pytest.approx(t["exposure_h"])
    c = r["counts"]
    assert c["all"]["kept"] + c["all"]["no_departure"] + c["all"]["no_clock"] + c["all"]["no_outward_part"] == c["all"]["flights"]
    assert c["all"]["events_home"] == sum(c[k]["events_home"] for k in ("LL", "LM", "HM"))
