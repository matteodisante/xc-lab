"""Tests of crest_alignment.py: the |cos| of a route against a crest line on synthetic cases, the statistics from the weighted sums, and (when the cache exists) the cache and the JSON.

The JSON is a lab run (90% band); run with XC_FREEZE=0 so that it is read from paper/out/ (under the freeze conftest the test looks in paper/out/freeze/ and skips)."""

import json

import numpy as np
import pytest
from scipy.spatial import cKDTree

from analyses.motion.paper import crest_alignment as ca


def straight_crest(length=20000.0, step=50.0, angle=0.0):
    """A straight crest through the origin at `angle` rad: (KD-tree, tangent) as crest_set.Crests gives them."""
    t = np.arange(-length / 2, length / 2, step)
    u = np.array([np.cos(angle), np.sin(angle)])
    return cKDTree(np.outer(t, u)), np.tile(u, (len(t), 1)).astype(np.float32)


def line(direction, n=1000, offset=(0.0, 0.0), h=10.0):
    u = np.array([np.cos(direction), np.sin(direction)])
    return np.outer((np.arange(n) - n / 2) * h, u) + offset


def test_route_along_crest_is_one():
    tree, tan = straight_crest()
    row = ca.route_row(tree, tan, line(0.0, offset=(0.0, 100.0)))
    assert row[1] > 100 and row[1] == row[0]  # all probes are within 250 m
    assert row[2] / row[1] == pytest.approx(1.0, abs=1e-6)
    assert row[3] == row[1]  # all above 0.9
    assert row[4 + ca.N_COS - 1] == row[1] and row[4 + ca.N_COS] == row[1]  # last cos bin, first angle bin


def test_route_across_crest_is_zero():
    tree, tan = straight_crest()
    row = ca.route_row(tree, tan, line(np.pi / 2))  # crosses the crest line at the origin
    assert 0 < row[1] < row[0]  # only the probes close to the crossing are near: 2 x 250 m of 50 m steps
    assert row[1] == pytest.approx(10, abs=1)
    assert row[2] / row[1] < 1e-6
    assert row[3] == 0


def test_far_route_has_no_near_points():
    tree, tan = straight_crest()
    row = ca.route_row(tree, tan, line(0.0, offset=(0.0, 400.0)))
    assert row[0] > 100 and row[1] == 0 and row[2] == 0


def test_random_directions_give_two_over_pi():
    tree, tan = straight_crest()  # crest along x: the offsets (x along it, y across it) put the probes within 100 m of it
    rng = np.random.default_rng(1)
    # short routes (one probe) placed within 100 m of the crest at a random direction: near points whose direction does not depend on the crest. (Long routes cross a band
    # of 250 m with a length 1 / sin(angle): shallow crossings have more near points, so the mean |cos| of the near points of isotropic routes is above 2 / pi; the null measures it.)
    rows = np.array([ca.route_row(tree, tan, line(a, n=30, offset=(rng.uniform(-3000, 3000), rng.uniform(-100, 100)))) for a in rng.random(4000) * np.pi])
    assert rows[:, 2].sum() / rows[:, 1].sum() == pytest.approx(2 / np.pi, abs=0.015)
    assert rows[:, 4:4 + ca.N_COS].sum() == rows[:, 1].sum() and rows[:, 4 + ca.N_COS:].sum() == rows[:, 1].sum()
    # isotropic: the share of |cos| > 0.9 is acos(0.9) / (pi / 2)
    assert rows[:, 3].sum() / rows[:, 1].sum() == pytest.approx(np.arccos(0.9) / (np.pi / 2), abs=0.015)


def test_chord_direction_of_a_zigzag():
    """A route zigzagging by +-45 deg around the crest direction with a short period: its 250 m chord points along the crest, |cos| ~ 1."""
    tree, tan = straight_crest()
    n = 600
    x = np.arange(n) * 7.07
    y = 50.0 * np.abs(((x / 50.0) % 2) - 1)  # triangle wave of period 100 m, slope +-1, amplitude 50 m
    row = ca.route_row(tree, tan, np.column_stack([x - x.mean(), y]), h=10.0)
    assert row[1] > 0 and row[2] / row[1] > 0.99


def test_short_route_gives_zero_row():
    tree, tan = straight_crest()
    assert ca.route_row(tree, tan, line(0.0, n=20)).sum() == 0


def test_stats_from_sums():
    real = np.zeros((2, ca.COLS))
    null = np.zeros((2, ca.COLS))
    real[:, 0], real[:, 1], real[:, 2], real[:, 3] = 100, 40, 36, 30
    null[:, 0], null[:, 1], null[:, 2], null[:, 3] = 200, 50, 30, 10
    real[:, 4 + ca.N_COS - 1], null[:, 4 + 0] = 40, 50
    st = ca.stats_from_sums(real, null)
    assert st["mean_abs_cos"]["real"][0] == pytest.approx(0.9)
    assert st["mean_abs_cos"]["null"][0] == pytest.approx(0.6)
    assert st["mean_abs_cos"]["diff"][0] == pytest.approx(0.3)
    assert st["share_gt09"]["real"][0] == pytest.approx(0.75) and st["share_gt09"]["null"][0] == pytest.approx(0.2)
    assert st["share_within_250"]["real"][0] == pytest.approx(0.4) and st["share_within_250"]["null"][0] == pytest.approx(0.25)
    assert st["hist_cos"]["real"][0, -1] == pytest.approx(1.0) and st["hist_cos"]["null"][0, 0] == pytest.approx(1.0)


needs_cache = pytest.mark.skipif(not (ca.CACHE / "PARAMETERS.md").exists(), reason="cache not built (or disk not mounted)")


@needs_cache
def test_cache_is_consistent():
    d = ca.load_cache()
    x = d["real"]
    assert (x[:, 1] <= x[:, 0]).all() and (x[:, 3] <= x[:, 1]).all()
    assert np.allclose(x[:, 4:4 + ca.N_COS].sum(1), x[:, 1]) and np.allclose(x[:, 4 + ca.N_COS:].sum(1), x[:, 1])
    assert (x[:, 2] <= x[:, 1] + 1e-9).all()
    n = d["null"]
    assert (n[:, :, 1] <= n[:, :, 0]).all() and (n[:, :, 3] <= n[:, :, 1]).all()
    assert set(np.unique(d["range"])) <= {"alps", "pyrenees"}


@needs_cache
def test_json_quotes_the_cache():
    if not ca.OUT.exists():
        pytest.skip("JSON not made")
    res = json.loads(ca.OUT.read_text())
    d = ca.load_cache()
    r = d["real"][d["has_null"]].sum(0)
    a = res["all"]["pooled"]
    assert a["n_near_real"] == int(r[1]) and a["n_probe_real"] == int(r[0])
    assert a["mean_abs_cos"]["real"]["value"] == pytest.approx(r[2] / r[1])
    assert a["share_gt09"]["real"]["value"] == pytest.approx(r[3] / r[1])
    for s in ca.SETS:
        for q in ("mean_abs_cos", "share_gt09", "share_within_250"):
            b = res[s]["pooled"][q]
            assert b["diff"]["value"] == pytest.approx(b["real"]["value"] - b["null"]["value"])
        assert sum(res[s]["pooled"]["hist_cos"]["real"]["value"]) == pytest.approx(1.0)
    assert res["isotropic_mean_abs_cos"] == pytest.approx(2 / np.pi)
