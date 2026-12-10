"""Tests of the first-passage figure by opening class (first_passage_rho.py): the first-passage times on a toy route, then out/relief80_fpt_rho.json against a recomputation from the per-flight times."""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion.paper import extra_features as ef
from analyses.motion.paper import first_passage_rho as fp

HAVE = fp.OUT.exists() and fp.TIMES.exists() and fp.opening.TABLE.exists()
needs_data = pytest.mark.skipif(not HAVE, reason="first_passage_rho outputs or SSD_DATA missing")


def test_route_times_on_a_straight_route():
    t = np.arange(0.0, 1000.0, 10.0)  # 10 s per point
    x = t * 5.0  # 5 m/s, so r km is reached at 200 r s (to the next coarse point)
    T = fp.route_times(t, x, np.zeros_like(x), r_km=(1, 3, 10))
    assert T[:2] == [200.0, 600.0] and np.isnan(T[2])  # 10 km would take 2000 s: the route ends at 990 s


def test_route_times_a_flight_that_comes_home_never_passes_its_dmax():
    t = np.arange(0.0, 200.0, 10.0)
    x = np.r_[np.linspace(0, 6000, 10), np.linspace(6000, 0, 10)]
    T = fp.route_times(t, x, np.zeros_like(x), r_km=(3, 6, 7))
    assert T[0] > 0 and T[1] == t[9] and np.isnan(T[2])


@needs_data
def test_times_agree_with_the_features_table():
    T = pd.read_parquet(fp.TIMES)
    f = pd.read_parquet(ef.FEATURES)
    assert (T["flight_id"].to_numpy() == f["flight_id"].to_numpy()).all()
    for r in set(fp.R_KM) & set(ef.R_KM):
        a, b = T[f"T_{r}km"].to_numpy(), f[f"T_{r}km"].to_numpy()
        assert np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[~np.isnan(a)], b[~np.isnan(b)])
    # T grows with r, and a flight that reaches r reached every smaller radius first
    X = T[[f"T_{r}km" for r in fp.R_KM]].to_numpy()
    for j in range(1, X.shape[1]):
        assert (np.isnan(X[:, j]) | (X[:, j] >= X[:, j - 1])).all() and (~np.isnan(X[:, j]) <= ~np.isnan(X[:, j - 1])).all()


@needs_data
def test_json_matches_a_recomputation():
    J = json.loads(fp.OUT.read_text())
    fl = fp.load_table()
    for name, m in fp.cells(fl).items():
        cell = J["cells"][name]
        assert cell["flights"] == int(m.sum())
        prev = 1.0
        for r in fp.R_KM:
            T = fl.loc[m, f"T_{r}km"].to_numpy()
            ok = np.isfinite(T)
            p = cell["plateau"][str(r)]
            assert cell["n_reach"][str(r)] == int(ok.sum())
            assert p["value"] == pytest.approx(ok.mean())  # point estimate: every flight weighs 1
            assert p["value"] <= prev + 1e-12  # the plateau falls with r
            if ok.sum() >= fp.MIN_REACH:
                assert p["band"][0] <= p["value"] + 1e-9 and p["value"] <= p["band"][1] + 1e-9
            prev = p["value"]
            if ok.any():
                # weighted median of equal weights: the lower middle value
                med = np.sort(T[ok])[min(int(np.ceil(0.5 * ok.sum())) - 1, ok.sum() - 1)]
                assert cell["median_s"][str(r)]["value"] == pytest.approx(med)
    # the classes are those of opening.py, the cells do not overlap and leave the in-between flights out
    n = {c: int((fl["opening_class"] == c).sum()) for c in ("open", "returned")}
    assert sum(J["cells"][f"{t}/{c}"]["flights"] for t in fp.TERRAINS for c in ("open",)) == n["open"]
    assert sum(J["cells"][f"{t}/{c}"]["flights"] for t in fp.TERRAINS for c in ("returned",)) == n["returned"]


@needs_data
def test_quoted_numbers():
    J = json.loads(fp.OUT.read_text())["cells"]
    for t in fp.TERRAINS:
        # a flight that comes home reaches a given r less often than an open one, from 10 km on in the mountains and everywhere at 50 km
        assert J[f"{t}/returned"]["plateau"]["50"]["value"] < J[f"{t}/open"]["plateau"]["50"]["value"]
    f50 = [J[f"{t}/open"]["plateau"]["50"]["value"] for t in fp.TERRAINS]
    assert f50[0] > f50[1] > f50[2]  # lowland > low mountains > high mountains, open flights at 50 km
    assert f50 == pytest.approx([0.44, 0.22, 0.19], abs=0.01)  # the outline quotes 0.43, 0.20, 0.17 on the CFD label
    assert [J[f"{t}/open"]["median_s"]["50"]["value"] / 3600 for t in fp.TERRAINS] == pytest.approx([2.1, 2.5, 2.9], abs=0.05)
