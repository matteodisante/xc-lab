"""Tests of relief80dep_crests.py: functions on synthetic inputs, and the numbers of out/freeze/relief80dep_crests.json that the paper quotes (share within 250 m, real and null; C(u) of
the routes and of the crest paths at 3 and 10 km) recomputed from the cache with plain code. The data tests skip when the SSD or the JSON is missing.

    MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km uv run pytest analyses/motion/paper/test_crests_freeze.py
"""

import json
import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pytest
from scipy.spatial import cKDTree

from analyses.motion.decomposition import selection

if selection.DEP != "dep3km":
    pytest.skip("needs MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km", allow_module_level=True)

from analyses.motion.crests import crest_geometry as cg  # noqa: E402
from analyses.motion.paper import relief80dep_crests as rcr  # noqa: E402

JSON = rcr.PAPER_JSON
HAVE = JSON.exists() and rcr.CACHE.exists() and (rcr.CACHE / "counts.json").exists()
needs_data = pytest.mark.skipif(not HAVE, reason="SSD_DATA or out/freeze/relief80dep_crests.json missing")


# ------------------------------------------------------------------------------------------------ synthetic
def test_route_row_counts_points_within_and_followed():
    line = np.column_stack([np.arange(0, 20001, 10.0), np.zeros(2001)])
    tr = cKDTree(line)
    near = np.column_stack([np.arange(0, 10001, 10.0), np.full(1001, 200.0)])  # 200 m from the line
    row = rcr.route_row(tr, near)
    n = row[0]
    assert n == len(near[::rcr.SUB])
    i250, i100 = rcr.DELTAS_M.index(250.0), rcr.DELTAS_M.index(100.0)
    assert row[1 + 2 * i250] == n and row[2 + 2 * i250] == n  # within 250 m: every probed point, one follow
    assert row[1 + 2 * i100] == 0 and row[2 + 2 * i100] == 0


def test_route_row_bridges_short_gaps_only():
    line = np.column_stack([np.arange(0, 20001, 10.0), np.zeros(2001)])
    tr = cKDTree(line)
    y = np.zeros(2001)
    y[500:520] = 600.0  # a gap of 200 m (20 points of 10 m) off the line: not bridged under nw.BRIDGE_M = 200 (gap >= bridge)
    y[1000:1015] = 600.0  # 150 m: bridged
    route = np.column_stack([line[:, 0], y])
    row = rcr.route_row(tr, route)
    i = rcr.DELTAS_M.index(250.0)
    within, followed = row[1 + 2 * i], row[2 + 2 * i]
    assert followed - within == 15 * 10 / rcr.PROBE_M  # only the 150 m gap is bridged (3 probed points)


def test_interp_rows_is_linear_in_log_lag():
    s = np.array([1000.0, 10000.0])
    C = np.array([[1.0, 0.0], [0.5, 0.5]])
    out = rcr.interp_rows(C, s, 3162.2776601683795)  # the middle of the two lags in log
    assert np.allclose(out, [0.5, 0.5])


def test_scalar_takes_the_band_of_the_draws():
    x = np.r_[5.0, np.arange(1001.0)]
    q = rcr.scalar(x)
    assert q["value"] == 5.0 and q["band"] == [pytest.approx(np.percentile(np.arange(1001.0), rcr.fz.PCT[0])), pytest.approx(np.percentile(np.arange(1001.0), rcr.fz.PCT[1]))]


def test_keep_lags_stops_at_the_first_lag_with_too_few_pieces():
    assert rcr.keep_lags(np.array([500, 300, 120, 99, 400])) == 3
    assert rcr.keep_lags(np.array([500, 300])) == 2


# ------------------------------------------------------------------------------------------------ the numbers of the paper
@pytest.fixture(scope="module")
def J():
    return json.loads(JSON.read_text())


@pytest.fixture(scope="module")
def cache():
    return rcr.load_cache()[0]


@needs_data
def test_json_is_the_freeze_run(J):
    assert J["params"]["n_boot"] == 1000 and J["params"]["band_percent"] == 95


@needs_data
def test_quotes_are_ordered_and_the_null_is_lower(J):
    for name in ("all", "open"):
        a = J["share"][name]["at_250"]
        for k in ("within_real", "within_null", "within_diff"):
            assert a[k]["band"][0] <= a[k]["value"] <= a[k]["band"][1]
        assert a["within_real"]["value"] > a["within_null"]["value"]
        assert a["within_diff"]["value"] == pytest.approx(a["within_real"]["value"] - a["within_null"]["value"], abs=1e-9)
        for u, q in J["memory"][name]["at"].items():
            assert q["route"]["band"][0] <= q["route"]["value"] <= q["route"]["band"][1]
            assert q["paths"]["band"][0] <= q["paths"]["value"] <= q["paths"]["band"][1]
            assert q["diff"]["value"] == pytest.approx(q["route"]["value"] - q["paths"]["value"], abs=1e-9)


@needs_data
def test_share_at_250_from_the_cache(J, cache):
    m = cache["has_null"]
    i = rcr.DELTAS_M.index(250.0)
    real = cache["real"][m][:, 1 + 2 * i].sum() / cache["real"][m][:, 0].sum()
    null = cache["null"][m][:, :, 1 + 2 * i].sum() / cache["null"][m][:, :, 0].sum()
    a = J["share"]["all"]["at_250"]
    assert a["within_real"]["value"] == pytest.approx(real, abs=1e-9)
    assert a["within_null"]["value"] == pytest.approx(null, abs=1e-9)


@needs_data
@pytest.mark.parametrize("u", (3000.0, 10000.0))
def test_route_memory_from_the_cache(J, cache, u):
    """C(u) of the routes at u: the mean over the pieces with L >= u / 0.8 of their own mean of t_i . t_(i+k), here at the lags of the grid on either side of u, interpolated in log u."""
    ks, s = rcr.lag_grid()
    j = int(np.searchsorted(s, u)) - 1
    vals = []
    for q in (j, j + 1):
        ok = (cache["L"] >= s[q] / cg.SUPPORT) & np.isfinite(cache["cos"][:, q])
        vals.append(cache["cos"][ok, q].astype(float).mean())
    w = (np.log(u) - np.log(s[j])) / (np.log(s[j + 1]) - np.log(s[j]))
    want = (1 - w) * vals[0] + w * vals[1]
    assert J["memory"]["all"]["at"][f"{u:g}"]["route"]["value"] == pytest.approx(want, abs=2e-4)


@needs_data
@pytest.mark.parametrize("u", (3000.0, 10000.0))
def test_path_memory_from_the_crest_paths(J, u):
    """C(u) of the crest paths: the mean over the paths of at least u / 0.8 of their own mean of t_i . t_(i+k) at k = u / 10 m, from the raw paths (the grid lag nearest to u)."""
    paths, length, _ = rcr.crest_paths()
    ks, s = rcr.lag_grid()
    j = int(np.argmin(np.abs(np.log(s / u))))
    k = int(ks[j])
    vals = []
    for p, L in zip(paths, length):
        if L < s[j] / cg.SUPPORT or len(p) <= k + 1:
            continue
        t = np.diff(p, axis=0)
        t /= np.hypot(t[:, 0], t[:, 1])[:, None]
        vals.append(np.einsum("ij,ij->", t[:-k], t[k:]) / (len(t) - k))
    mem = J["memory"]["all"]
    grid = np.array(mem["u_m"])
    assert grid[np.argmin(np.abs(grid - s[j]))] == pytest.approx(s[j])
    assert mem["paths"]["value"][int(np.argmin(np.abs(grid - s[j])))] == pytest.approx(np.mean(vals), abs=1e-4)
    at = mem["at"][f"{u:g}"]["paths"]["value"]
    assert abs(at - np.mean(vals)) < 0.03  # the quote at u is the interpolation between the two grid lags around u


@needs_data
def test_counts_are_consistent(J):
    c = J["counts"]
    assert c["hm_in_mask"] <= c["hm_flights"] <= c["hm_selected"]
    assert c["flights"] <= c["pieces"] and c["open"]["flights"] < c["flights"]
    assert sum(c["by_range"].values()) == c["flights"]
