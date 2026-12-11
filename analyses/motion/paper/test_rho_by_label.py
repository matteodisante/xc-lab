"""Tests of rho_by_label.py: the shares on a toy table, and (when the frozen JSON exists) its agreement with relief80dep_opening.json and the macros."""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion.paper import rho_by_label as rl
from analyses.motion.unified import relief80_common as rc

TOY_RHO = np.array([0.0, 0.1, 0.2, 0.5, 0.8, 0.9, 1.0, 0.05])
TOY_CLOSED = np.array([True, True, True, True, False, False, False, False])


def test_hist_shares_sum_to_one_and_include_one():
    h = rl.hist_shares([0.0, 0.04, 0.5, 1.0])
    assert len(h) == 20 and abs(sum(h) - 1) < 1e-12
    assert h[0] == 0.5  # 0.0 and 0.04 share the first bin
    assert h[-1] == 0.25 and h[10] == 0.25  # 1.0 in the last bin, 0.5 in bin [0.5, 0.55)
    assert sum(rl.hist_shares([])) == 0


def test_shares_thresholds():
    # closed flights: rho 0, 0.1, 0.2, 0.5 -> not returned (rho >= 0.2): 2 of 4
    assert rl.not_returned_share(TOY_RHO, TOY_CLOSED) == 0.5
    # open flights: rho 0.8, 0.9, 1.0, 0.05 -> not open (rho <= 0.8): 2 of 4
    assert rl.not_open_share(TOY_RHO, TOY_CLOSED) == 0.5


def test_weighted_share():
    w = np.array([1, 1, 3, 3, 1, 1, 1, 1], float)
    assert rl.not_returned_share(TOY_RHO, TOY_CLOSED, w) == pytest.approx(6 / 8)


def test_boot_band_contains_value():
    rng = np.random.default_rng(1)
    n = 400
    d = pd.DataFrame({"rho": rng.random(n), "closed": rng.random(n) < 0.5, "pilot": rng.integers(0, 20, n).astype(str), "date": rng.integers(0, 30, n).astype(str)})
    tw = rc.TwoWay(d, n_boot=100, seed=3)
    v, lo, hi = rl.boot_share(rl.not_returned_share, d, tw)
    assert lo <= v <= hi and 0 < lo and hi < 1


MACROS = {"lowland": (19, 2), "low mountains": (41, 20), "high mountains": (39, 49)}  # \CfdClosedNotRet*, \CfdOpenNotOpen* of story/motion/motion_numbers.tex


def test_frozen_json_matches_opening_json_and_macros():
    if not rl.OUT.exists():
        pytest.skip("run rho_by_label first")
    R = json.loads(rl.OUT.read_text())
    O = json.loads((rl.OUT.parent / "relief80dep_opening.json").read_text())
    assert R["params"]["n_boot"] == 1000 and R["params"]["level"] == 0.95
    for t, (nr, no) in MACROS.items():
        r = R["terrains"][t]
        ct = O["counts"]["crosstab_cfd"][t]
        assert r["closed_not_returned"]["value"] == pytest.approx(1 - ct["agreement"]["returned_given_closed_label"], abs=2e-3)
        assert r["open_not_open"]["value"] == pytest.approx(1 - ct["agreement"]["open_given_open_label"], abs=2e-3)
        assert round(100 * r["closed_not_returned"]["value"]) == nr and round(100 * r["open_not_open"]["value"]) == no
        for k in ("closed", "open"):
            assert sum(r[f"hist_{k}"]) == pytest.approx(1.0)
        for v in ("closed_not_returned", "open_not_open"):
            lo, hi = r[v]["band"]
            assert lo <= r[v]["value"] <= hi
