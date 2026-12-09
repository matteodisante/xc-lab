"""Tests of comeback.py / run_comeback.py: synthetic routes with a known answer, and a sanity check of the JSON."""

import json
from pathlib import Path

import numpy as np
import pytest

from analyses.motion.paper import comeback as cb

JSON = Path(__file__).parent / "out" / "relief80_comeback.json"


def out_and_back(offset=0.0, L=50e3):
    """Straight route east for L, then straight back west, shifted north by `offset` m on the way back; polyline points every 500 m."""
    n = int(L / 500)
    x = np.r_[np.arange(n + 1) * 500.0, L - np.arange(1, n + 1) * 500.0]
    y = np.r_[np.zeros(n + 1), np.full(n, offset)]
    cs = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    return cs, x, y, L  # the turn is at arc L (the offset step is ignored: it is at the turn)


def test_exact_retrace_has_index_one_and_reversed_headings():
    cs, x, y, s = out_and_back(0.0)
    r = cb.retrace_one(cs, x, y, s, np.random.default_rng(0))
    assert r[0] == pytest.approx(1.0) and r[1] == pytest.approx(1.0)
    assert np.allclose(r[2], 1.0)
    assert np.allclose(r[5], -1.0)  # every mirrored and unmirrored pair of headings is reversed


def test_parallel_way_back_is_not_a_retrace_within_tolerance():
    cs, x, y, s = out_and_back(2000.0)
    r = cb.retrace_one(cs, x, y, s, np.random.default_rng(0))
    assert r[0] < 0.1  # 2 km apart: outside 1 km (the first point after the turn is not yet offset enough only at the turn)
    assert r[1] == pytest.approx(1.0)  # inside 3 km


def test_straight_route_is_not_a_turn_back_but_rotation_null_matches_geometry():
    """A way back at 90 deg from the way out: no overlap except next to the turn; the rotation null of a straight overlap is the chance of a random direction."""
    n = 100
    x = np.r_[np.arange(n + 1) * 500.0, np.full(n, n * 500.0)]
    y = np.r_[np.zeros(n + 1), np.arange(1, n + 1) * 500.0]
    cs = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    r = cb.retrace_one(cs, x, y, 50e3, np.random.default_rng(1))
    assert r[0] < 0.1
    assert r[5].min() > -0.5  # headings 4 km before (east) and after (north) are orthogonal: cos 0
    assert np.allclose(r[5], 0.0, atol=1e-9)


def test_needs_span_on_both_sides():
    cs, x, y, s = out_and_back(0.0, L=15e3)
    assert cb.retrace_one(cs, x, y, s, np.random.default_rng(0)) is None  # only 15 km on each side
    assert cb.retrace_one(cs, x, y, 5e3, np.random.default_rng(0)) is None


def test_thermal_reuse_counts():
    cs, x, y, s = out_and_back(0.0)
    carc = np.array([s - 10e3, s + 10e3, s + 12e3, s + 30e3])  # one climb before, one mirrored after, one 2 km off the mirror after, one outside the window
    out = cb.thermal_reuse(cs, x, y, s, carc, np.random.default_rng(0), np.array([x[np.searchsorted(cs, s)], 0.0]))
    assert out[0] == 2 and out[5] == 1
    assert out[1] == 1 and out[2] == 1  # only the mirrored climb is within 500 m and within 1 km


def test_chunk_rows_on_a_synthetic_chunk():
    cs, x, y, s = out_and_back(0.0)
    z = {"i": np.array([0]), "n_coarse": np.array([len(cs)]), "n_tb": np.array([1]), "cs": cs, "cx": x, "cy": y, "tb_s": np.array([s]), "ct": cs / 10}
    d = cb.chunk_rows(z, 0, np.array([1]))
    assert (d["src"] == 0).sum() == 1
    i = np.flatnonzero(d["src"] == 0)[0]
    assert d["idx1"][i, 0] == pytest.approx(1.0) and d["flight"][i] == 0 and d["k"][i] == 0


def test_json_sanity():
    if not JSON.exists():
        pytest.skip("run run_comeback first")
    r = json.loads(JSON.read_text())["cells"]
    assert len(r) == 4 * 3 * 2
    for k, v in r.items():
        assert v["n_kept"] <= v["n_turnbacks"] and 0 <= v["share_kept"] <= 1
        for name in ("idx1", "idx3", "rot1"):
            val, (lo, hi) = v[name]["data"]
            assert 0 <= lo <= hi <= 1 and 0 <= val <= 1
        for name in ("C_diag_mean", "C_off_mean"):
            assert -1 <= v[name]["data"][0] <= 1
    a = r["high mountains/alps|all|return"]
    assert a["idx1"]["data"][0] > a["rot1"]["data"][0]  # a reversal alone overlaps more than a random direction
    assert a["idx3"]["data"][0] >= a["idx1"]["data"][0]
    assert a["reuse1000"]["data"][0] >= a["reuse500"]["data"][0]


def test_json_matches_the_cache():
    """The point estimate (draw 0, all weights 1) of a cell is the plain mean over its turn-backs in the cache."""
    import pandas as pd

    from analyses.motion.paper import run_comeback as rcb
    from analyses.motion.unified import relief80_common as rc

    if not JSON.exists() or not cb.CACHE.exists():
        pytest.skip("run run_comeback first")
    rows, _ = rcb.load_rows()
    fl = rc.load_flights()
    cell = rcb.cell_of(fl)[rows["flight"]]
    m = (cell == "high mountains/pyrenees") & (rows["src"] == 0)
    r = json.loads(JSON.read_text())["cells"]["high mountains/pyrenees|all|all"]
    assert r["n_kept"] == int(m.sum())
    assert r["idx1"]["data"][0] == pytest.approx(rows["idx1"][m, 0].mean())
    assert r["C_4_4"]["data"][0] == pytest.approx(rows["C"][m, 0].mean())
    th = rows["th"][m].sum(0)
    assert r["reuse500"]["data"][0] == pytest.approx(th[1] / th[0])
