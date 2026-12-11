"""Tests of the operator null (`surrogate_model.py`): the operator on synthetic tracks with known answers, and the frozen numbers against the macros of story/model/model_numbers_opnull.tex."""

import json
import os
import re

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pytest

from analyses.motion.model import estimate as es
from analyses.motion.model import surrogate as su
from analyses.motion.model import surrogate_model as sm_

FROZEN = sm_.OUT / "surrogate_model_null.json"
if not FROZEN.exists():
    FROZEN = sm_.SHARED / "surrogate_model_null.json"
need_frozen = pytest.mark.skipif(not FROZEN.exists(), reason="frozen surrogate_model_null.json not built")


def out_and_back(km=40.0, v=10.0):
    n = int(km * 1e3 / v)
    x = np.r_[np.arange(n), n - np.arange(n)] * v
    return x.astype(float), np.zeros(2 * n), np.ones(2 * n, bool)


def donors():
    return [np.c_[np.linspace(0, 60e3, 121), np.zeros(121)]]


def test_opening_rho_is_one_for_a_straight_track_and_small_for_an_out_and_back():
    x = np.arange(4000, dtype=float) * 10
    assert sm_.opening_rho(x, np.zeros(4000), 3999) == pytest.approx(1.0)
    x, y, _ = out_and_back()
    assert sm_.opening_rho(x, y, len(x) - 1) < 0.05


def test_an_open_flight_is_left_as_it_is_and_a_non_open_one_is_replaced_after_its_farthest_point():
    x, y, g = out_and_back()
    rng = np.random.default_rng(1)
    xy = np.c_[x, y]
    far = int(np.argmax(x))
    new = su.replace_after(xy, g, far, donors()[0:1], rng)
    assert np.allclose(new[:far + 1], xy[:far + 1]) and len(new) == len(xy)
    assert np.hypot(*new[-1]) > 1.2 * x.max()  # the way home continues outward
    real, sur = sm_.flight_sets(x, y, g, 300.0, False, donors(), 7)
    assert all(s is real for s in sur)  # an open flight keeps its real piece
    real, sur = sm_.flight_sets(x, y, g, 300.0, True, donors(), 7)
    assert not np.allclose(sur[0][1], real[1]) and sur[0][0].tolist() == real[0].tolist()  # same lags, other sums
    j = np.flatnonzero(real[0] > 0)[-1]  # the longest lag the track reaches
    assert sur[0][1][0, j] > real[1][0, j]  # the long-lag increments grow without the way home
    assert len(sur) == sm_.N_SEEDS


def test_flight_without_piece_after_the_departure_gives_none():
    x, y, g = out_and_back(km=0.2)
    assert sm_.flight_sets(x, y, g, 1e6, True, donors(), 1) is None


@need_frozen
def test_before_is_the_headline_alpha_of_the_run_and_the_lift_is_after_minus_before():
    res = json.loads(FROZEN.read_text())
    for name, run in res["runs"].items():
        for code, t in run["terrains"].items():
            assert t["lift"]["value"] == pytest.approx(t["after"]["alpha_9350"] - t["before"]["alpha_9350"])
            assert t["after"]["alpha_9350"] == pytest.approx(t["after"]["seed_values"][0])
            lo, hi = t["after"]["seed_range"]
            assert lo <= t["after"]["alpha_9350"] <= hi
            if run.get("headline_check"):
                assert t["before"]["alpha_9350"] == pytest.approx(run["headline_check"][code], abs=2e-3), (name, code)  # the tracks are those of the frozen run


@need_frozen
def test_macros_of_the_operator_null_are_the_frozen_json_values():
    res = json.loads(FROZEN.read_text())
    written = {m: (v, s) for m, v, s in re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}\s*%\s*(\S+)", sm_.TEX.read_text())}
    rows = sm_.tex_lines(res)
    assert len(rows) == 2 * 3 * (2 * 3 + 3 + 1) and len(written) == len(rows)
    for name, val, src in rows:
        assert written[name] == (val, src), name
        assert re.fullmatch(r"surrogate_model_null\.json:[\w/]+", src)
    for name, run in res["runs"].items():  # a few values read back from the JSON by hand
        w = {"home": "Home", "nohome": "NoHome"}[name]
        for code, t in run["terrains"].items():
            assert float(written[f"MGOpNull{w}BeforeAlpha{code}"][0]) == pytest.approx(t["before"]["alpha_9350"], abs=5e-4)
            assert float(written[f"MGOpNull{w}AfterAlpha{code}Lo"][0]) == pytest.approx(t["after"]["band"][0], abs=5e-4)
            assert float(written[f"MGOpNull{w}AfterAlpha{code}Hi"][0]) == pytest.approx(t["after"]["band"][1], abs=5e-4)
    assert set(es.TERR) == {"LL", "LM", "HM"}
