"""Tests of calibrate_c.py: the pieces on toy inputs, and the stored calibrations against a fresh evaluation (skipped when the disks or the calibration files are not there).

    MOTION_POPULATION=relief80 common/memguard.sh 3 python -m pytest analyses/motion/model/test_calibrate_c.py
"""

import json
import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pytest

from analyses.motion.model import calibrate_c as cc
from analyses.motion.model import icrw_open as io
from analyses.motion.model import simulate as sm

FILE = io.OUT / "calibration_c_{}.json"
needs = pytest.mark.skipif(not FILE.with_name("calibration_c_LL.json").exists() or not io.cache_dir().exists() or not (io.OUT / "diag_air.json").exists(), reason="calibration or its disks are not there")


def test_params_vector_and_sparse_class_copy():
    cc.G["P0"] = {"P": np.arange(16, dtype=float)}
    cc.G["sparse"] = [3]
    theta = np.log([2.0, 500.0, 1e6, 0.5, 1.5, 1e4, 2e4, 3e4, 4e4])
    P, lw = cc.params(theta)
    assert len(P) == 21 and P[sm.KAPPA] == pytest.approx(2.0) and P[sm.EPS] == pytest.approx(0.5) and P[sm.HAZ] == pytest.approx(1.5)
    assert P[sm.JUMP_RESET] == 1.0 and P[sm.JUMP_MIN_S] == 60.0 and P[sm.T_H] == -1.0
    assert np.allclose(lw, [1e4, 2e4, 3e4, 3e4])  # the sparse class takes the neighbour
    cc.G["sparse"] = []
    assert np.allclose(cc.params(theta)[1], [1e4, 2e4, 3e4, 4e4])


def test_residuals_are_in_units_of_the_tolerance():
    cc.G["targets"] = {"C0": np.array([0.8, 0.7, 0.5]), "mean_cos": -0.85, "glide_cos": np.array([0.1, 0.2, 0.3, 0.4]), "rate": 2.0}
    m = {"C0": np.array([0.82, 0.7, 0.46]), "mean_cos": -0.85, "glide_cos": np.array([0.1, 0.23, 0.3, 0.4]), "rate": 2.2}
    r = cc.residuals(m)
    assert r == pytest.approx([1.0, 0.0, -2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0])
    m["rate"] = np.nan
    assert cc.residuals(m)[-1] == 1e3


def test_wind_class_bounds_and_start_values_are_inside():
    assert len(cc.LO) == len(cc.HI) == cc.NP == 9 and np.all(cc.LO < cc.HI)
    assert np.exp(cc.HI[3]) == pytest.approx(1.0)  # eps scale upper bound (calibration.json hits it too)


@needs
@pytest.mark.parametrize("code", io.TERR)
def test_stored_inputs_and_a_fresh_evaluation(code):
    saved = json.loads(FILE.with_name(f"calibration_c_{code}.json").read_text())
    for rung in ("C1", "C2"):
        r = saved[rung]
        cc.setup(code, rung)
        p = r["params"]
        theta = np.array([np.log(p["kappa"]), np.log(p["ell_d_m"]), np.log(p["ell_phi_m"]), np.log(p["eps_scale_rad"]), np.log(p["haz"])] + [np.log(v) for v in p["l_w_m"]])
        m = cc.measure(theta)
        i = r["inputs"]
        assert np.allclose(m["C0"], i["C0_at_km"]["model"], atol=1e-9) and m["mean_cos"] == pytest.approx(i["mean_cos_turnback"]["model"], abs=1e-9)
        assert np.allclose(m["glide_cos"], i["glide_cos_downwind"]["model"], atol=1e-9) and m["rate"] == pytest.approx(i["air_turnback_rate_per_100km"]["model"], rel=1e-9)
        t = cc.targets(code)
        assert np.allclose(t["C0"], i["C0_at_km"]["target"]) and t["rate"] == i["air_turnback_rate_per_100km"]["target"]
        # the flags of tolerance follow the residuals
        res = cc.residuals(m)
        assert r["within_tolerance"]["rate"] == bool(abs(res[8]) < 1) and r["within_tolerance"]["C0"] == [bool(abs(a) < 1) for a in res[:3]]
