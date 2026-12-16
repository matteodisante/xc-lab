"""Tests of v11_survival.py (survival curves of the phase durations): exact counts on a toy window, S at the first threshold, monotonicity, the median, the n_<kind> columns against v7, and (skipped
when the disk or the JSON is missing) the identities of the JSON.

    common/memguard.sh 4 uv run pytest analyses/motion/group/test_v11_survival.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analyses.motion.group import v11_survival as v11
from analyses.motion.group import v7_clock_past as v7

DISK = Path("/Volumes/SSD_DATA").exists()
JSON = [p for p in (v11.OUT_DIR / "survival.json", v11.OUT_DIR / "survival_lab.json") if p.exists()]


def toy_table():
    """Flight 7 (cell 0): glides 0-100, 260-360, 400-500, 540-600 (durations 100, 100, 100, 60), searches 100-160, 360-400, 500-540 (60, 40, 40), climb 160-260 (100).
    Flight 9 (cell 1): a climb 0-30 and a glide 30-35."""
    rows = [(7, "glide", 100, 0), (7, "search", 60, 100), (7, "climb", 100, 160), (7, "glide", 100, 260), (7, "search", 40, 360), (7, "glide", 100, 400), (7, "search", 40, 500),
            (7, "glide", 60, 540), (9, "climb", 30, 0), (9, "glide", 5, 30)]
    t = pd.DataFrame(rows, columns=["flight_id", "kind", "duration", "t_start"])
    t["cls"] = ""
    return t


GRID = {"glide": np.array([10.0, 60.0, 100.0]), "search": np.array([10.0, 40.0, 59.0]), "climb": np.array([10.0, 100.0, 200.0])}


def features(cell, a, L):
    pw = v7.PhaseWindows(toy_table(), {7: 0, 9: 1})
    return pw, v11.survival_features(pw, cell, a, L, GRID)


def test_exact_counts_on_a_toy_window():
    # window [50, 450) of flight 7: phases that START in it: search 100 (60 s), climb 160 (100 s), glide 260 (100 s), search 360 (40 s), glide 400 (100 s); the glide at 0 started before
    pw, X = features([0], [50.0], 400)
    names = v11.col_names(GRID)
    x = dict(zip(names, X[0]))
    assert (x["n_glide"], x["n_search"], x["n_climb"]) == (2, 2, 1)
    # glides 100, 100: > 10: 2, > 60: 2, > 100 (strictly): 0
    assert [x[f"gt_glide_{i}"] for i in range(3)] == [2, 2, 0]
    # searches 60, 40: > 10: 2, > 40 (strictly): 1, > 59: 1
    assert [x[f"gt_search_{i}"] for i in range(3)] == [2, 1, 1]
    # climb 100: > 10: 1, > 100: 0, > 200: 0
    assert [x[f"gt_climb_{i}"] for i in range(3)] == [1, 0, 0]


def test_the_n_kind_columns_equal_v7_and_the_time_columns_too():
    pw = v7.PhaseWindows(toy_table(), {7: 0, 9: 1})
    cell, a = np.array([0, 0, 0, 1, 1]), np.array([0.0, 50.0, 100.0, 0.0, 20.0])
    X7 = pw.features(cell, a, 400)
    X = v11.survival_features(pw, cell, a, 400, GRID)
    for k in v7.KINDS:
        assert np.array_equal(X[:, v11.col_names(GRID).index(f"n_{k}")], X7[:, v7.COL[f"n_{k}"]])
        assert np.array_equal(X[:, v11.col_names(GRID).index(f"o_{k}")], X7[:, v7.COL[f"o_{k}"]])


def test_S_is_one_at_a_threshold_below_every_duration_and_non_increasing():
    pw, X = features([0, 0, 1], [0.0, 50.0, 0.0], 400)
    R = np.vstack([X, X * 2.0, X * 0.5])  # rows play the role of draws
    sp = v11.split_sums(R, GRID)
    for k, (S, n) in sp.items():
        ok = n > 0
        assert np.all(np.diff(S[ok], axis=1) <= 1e-12)
    # smallest duration in the toy is 5 s (a glide of flight 9), the threshold 10 s is above it: use a grid below it
    g = {k: np.array([1.0, 50.0]) for k in v7.KINDS}
    Xg = v11.survival_features(pw, [0], [0.0], 700, g)
    S, n = v11.split_sums(Xg, g)["glide"]
    assert n[0] == 4 and S[0, 0] == 1.0
    assert S[0, 1] == 1.0  # glides 100, 100, 100, 60, all longer than 50
    assert v11.split_sums(Xg, g)["search"][0][0, 0] == 1.0


def test_median_interpolation():
    d = np.array([10.0, 100.0, 1000.0])
    S = np.array([[1.0, 0.6, 0.2],     # crosses between 100 and 1000: frac = 0.1 / 0.4 = 0.25 -> 100 * 10 ** 0.25
                  [0.5, 0.2, 0.1],     # already <= 0.5 at the first threshold: below the grid
                  [0.9, 0.8, 0.7],     # never crosses
                  [1.0, 0.5, 0.1]])    # exactly 0.5 at 100
    m = v11.median_from_S(d, S)
    assert m[0] == pytest.approx(100 * 10 ** 0.25)
    assert np.isnan(m[1]) and np.isnan(m[2])
    assert m[3] == pytest.approx(100.0)


def test_grid_from_the_distinct_durations():
    pw = v7.PhaseWindows(toy_table(), {7: 0, 9: 1})
    # two windows of flight 7 that overlap: every glide counts once
    d = v11.distinct_durations(pw, "glide", np.array([0, 0]), np.array([0.0, 50.0]), 400)
    assert sorted(d.tolist()) == [100.0, 100.0, 100.0]  # glides at 0, 260, 400 (the one at 540 starts after both windows)
    g = v11.make_grid(pw, np.array([0, 1]), np.array([0.0, 0.0]), 700)
    assert all(len(v) == v11.GRID_N and v[0] == v11.GRID_MIN_S and np.all(np.diff(v) > 0) for v in g.values())


def test_compare_on_toy_windows_gives_survival_of_each_set():
    """Two sets of windows (flight-cells 0 and 1 as the cells of the draws): the reference has only glides of 100 s, the other only one of 5 s -> S_ref = 1 up to 100 s, S_oth = 0 from 10 s."""
    from analyses.motion.group import v4
    pw = v7.PhaseWindows(toy_table(), {7: 0, 9: 1})
    g = {k: np.array([10.0, 60.0, 100.0]) for k in v7.KINDS}
    A = v11.survival_features(pw, np.array([0, 1]), np.array([0.0, 0.0]), 700, g)
    Dm = np.vstack([np.ones(2)] + [np.ones(2) for _ in range(3)])
    U = type("U", (), {})()
    U.cell, U.flight = np.array([0, 1]), np.array([7, 7])
    spec = [("hour", 1)]
    U.hour = np.array([0.5, 0.5])
    out = v11.compare(U, A, np.array([0]), np.array([1]), Dm, spec, g)
    S_ref = out["w"]["glide"]["S"]["ref"]["value"]
    S_oth = out["w"]["glide"]["S"]["oth"]["value"]
    # flight 7: glides 100, 100, 100, 60 starting in [0, 700): > 10: 1, > 60: 3/4, > 100: 0; flight 9: one glide of 5 s: S = 0 everywhere
    assert S_ref == pytest.approx([1.0, 0.75, 0.0])
    assert S_oth == pytest.approx([0.0, 0.0, 0.0])
    assert out["w"]["glide"]["S"]["diff"]["value"] == pytest.approx([1.0, 0.75, 0.0])


@pytest.mark.skipif(not DISK or not JSON, reason="disk not mounted or JSON not built")
def test_json_identities():
    r = json.loads(JSON[0].read_text())
    for k in v11.KINDS:
        g = np.array(r["params"]["grid_s"][k])
        assert g[0] == v11.GRID_MIN_S and np.all(np.diff(g) > 0) and len(g) == v11.GRID_N
        for t in v11.v4.TERRAINS:
            y = r["yardstick"][t][k]["S"]["value"]
            assert np.all(np.diff(y) <= 1e-12) and 0 <= y[-1] <= y[0] <= 1
    for t in v11.v4.TERRAINS:
        for kind in v11.COMPARISONS:
            c = (r.get(t) or {}).get(kind)
            if not c:
                continue
            for k in v11.KINDS:
                node = c["w"][k]["S"]
                ref, oth, diff = (np.array(node[x]["value"]) for x in ("ref", "oth", "diff"))
                assert np.allclose(ref - oth, diff, atol=1e-9)
                assert np.all(np.diff(ref) <= 1e-12) and np.all(np.diff(oth) <= 1e-12)


def test_lookahead_masks_on_a_toy_case():
    """November label: G = [t, t + L] inside one lasting contact; A = alone label, stays in its stretch, no lasting contact touches [t, t + L]; a window touched by a contact is neither."""
    from analyses.motion.group import v6_past as v6
    L = 100
    # pilot (cell) 0 has one lasting contact [1000, 2000]; pilot 1 has none. Windows start at `utc`, the window is [utc, utc + L].
    lasting = v6.Contacts([0], [1000], [2000])
    cell = np.array([0, 0, 0, 0, 0, 1, 1])
    utc = np.array([1200.0, 1950.0, 950.0, 2100.0, 500.0, 1200.0, 500.0])
    #   0: [1200, 1300] fully inside the contact              -> G
    #   1: [1950, 2050] sticks out at the end                  -> touched, neither
    #   2: [950, 1050] sticks out at the start                 -> touched, neither
    #   3: [2100, 2200] after the contact, alone and in stretch -> A
    #   4: [500, 600] before it, alone label but the stretch ends at 550 -> neither (does not continue)
    #   5: [1200, 1300] of pilot 1 (no contact), alone, in stretch -> A
    #   6: [500, 600] of pilot 1, label G (old == 2)           -> neither
    old = np.array([2, 1, 1, 1, 1, 1, 2])
    start = utc.copy()
    stretch_end = np.array([5000.0, 5000.0, 5000.0, 5000.0, 550.0, 5000.0, 5000.0])
    g, a = v11.lookahead_masks(lasting, cell, utc, start, old, L, stretch_end)
    assert g.tolist() == [True, False, False, False, False, False, False]
    assert a.tolist() == [False, False, False, True, False, True, False]
    # no stretch at all (NaN) -> never A
    _, a_nan = v11.lookahead_masks(lasting, cell, utc, start, old, L, np.full(len(cell), np.nan))
    assert not a_nan.any()
