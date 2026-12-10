"""Tests of comeback_v2.py: the synthetic routes have a known answer, and the numbers of out/relief80dep_comeback_v2.json agree with the files they are made from."""

import json
from pathlib import Path

import numpy as np
import pytest

from analyses.motion.paper import comeback as cb
from analyses.motion.paper import comeback_v2 as v2

OUTD = Path(__file__).parent / "out"
V2 = OUTD / "relief80dep_comeback_v2.json"
CUT = OUTD / "relief80dep_comeback.json"
THERM = OUTD / "relief80dep_thermals.json"


def wiggly_out(seed=0, n=41):
    """A way out of n points every 500 m with a slowly turning heading, so that headings at different distances differ."""
    rng = np.random.default_rng(seed)
    ang = np.cumsum(rng.normal(0, 0.25, n - 1))
    steps = 500.0 * np.column_stack([np.cos(ang), np.sin(ang)])
    return np.vstack([[0.0, 0.0], np.cumsum(steps, axis=0)])


def test_perfect_mirror_has_index_one_and_diagonal_minus_one_and_off_diagonal_is_the_way_out_autocorrelation():
    out = wiggly_out()
    S, C = v2.synthetic_rows([out], "mirror")
    assert S[0, 0] == pytest.approx(1.0) and S[0, 1] == pytest.approx(1.0)
    assert np.allclose(C[0, v2.DIAG], -1.0)
    cs = np.arange(len(out)) * v2.GRID_M
    h = cb.heading(cs, out[:, 0], out[:, 1], cs[-1] - np.array(cb.X_KM) * 1e3)  # headings of the way out at the four distances before the turn
    assert np.allclose(C[0].reshape(4, 4), -(h @ h.T))  # C(x1, x2) = -cos(heading out at x1, heading out at x2): the way back runs through the same places
    assert v2.d_of_c(C)[0] == pytest.approx(-1.0 + np.mean((h @ h.T).ravel()[v2.OFF]))


def test_mirror_of_a_straight_way_out_has_no_diagonal_peak():
    out = np.column_stack([np.arange(41) * 500.0, np.zeros(41)])
    _, C = v2.synthetic_rows([out], "mirror")
    assert np.allclose(C, -1.0) and v2.d_of_c(C)[0] == pytest.approx(0.0)  # a straight route cannot show the peak: the test needs real, curved way-out segments


def test_corridor_keeps_the_steps_and_the_end_point_but_loses_the_place():
    out = wiggly_out(1)
    rng = np.random.default_rng(3)
    cs, x, y, s = v2.make_route(out, "corridor", rng)
    P = np.column_stack([x, y])
    n = len(out)
    assert len(P) == 2 * n - 1 and s == pytest.approx(500.0 * (n - 1))
    back = np.diff(P[n - 1:], axis=0)
    ref = -np.diff(out, axis=0)[::-1]
    key = lambda a: a[np.lexsort((a[:, 1], a[:, 0]))]
    assert np.allclose(key(back), key(ref))  # the same steps in another order
    assert np.allclose(P[-1], out[0])  # same end point as the perfect mirror
    blocks = back.reshape(-1, 4, 2)  # each block is a 2 km piece of the reversed track, in its own order
    assert any(np.allclose(b, r) for b in blocks for r in ref.reshape(-1, 4, 2))
    assert not np.allclose(back, ref)


def test_lateral_noise_has_the_stated_scale_and_starts_at_the_turn():
    z = np.array([v2.lateral_ou(401, np.random.default_rng(s)) for s in range(300)])
    assert (z[:, 0] == 0).all()
    assert z[:, 100:].std() == pytest.approx(v2.LAT_SD_M, rel=0.08)
    r = np.mean(z[:, 100:-1] * z[:, 101:]) / z[:, 100:].var()
    assert r == pytest.approx(np.exp(-v2.GRID_M / v2.LAT_CORR_M), abs=0.02)


def test_d_of_c_on_a_known_matrix():
    C = np.full((1, 16), -0.5)
    C[0, v2.DIAG] = -0.9
    assert v2.d_of_c(C)[0] == pytest.approx(-0.4)
    assert v2.d_of_c(C, v2.ADJ)[0] == pytest.approx(-0.4)


def test_seg_summary_point_estimate_is_the_mean_and_band_contains_it():
    rng = np.random.default_rng(0)
    S = rng.random((60, 4))
    C = rng.normal(-0.5, 0.2, (60, 16))
    r = v2.seg_summary(S, C, np.repeat(np.arange(30), 2), np.random.default_rng(1))
    assert r["idx1"][0] == pytest.approx(S[:, 0].mean()) and r["D"][0] == pytest.approx(v2.d_of_c(C).mean())
    assert r["C_diag_mean"][0] == pytest.approx(C[:, v2.DIAG].mean()) and r["C_off_mean"][0] == pytest.approx(C[:, v2.OFF].mean())
    for k in ("idx1", "D", "D_adj", "C_diag_mean"):
        assert r[k][1][0] <= r[k][0] <= r[k][1][1]
    assert r["n"] == 60 and r["n_flights"] == 30


def test_hollow_threshold_is_the_one_of_the_task():
    assert v2.MIN_N == 50


@pytest.mark.skipif(not V2.exists(), reason="relief80dep_comeback_v2.json not built")
def test_lowland_block_is_the_cut_json():
    C, R = json.loads(CUT.read_text())["cells"], json.loads(V2.read_text())["lowland"]
    assert set(R) == set(C)
    for k, r in R.items():
        assert r["n_kept"] == C[k]["n_kept"] and r["n_kept_null"] == C[k]["n_kept_null"]
        for s in ("data", "null", "diff"):
            assert r["idx1"][s] == C[k]["idx1"][s] and r["C_10_10"][s] == C[k]["C_10_10"][s]
        assert r["C_10_10"]["diff"][0] == pytest.approx(r["C_10_10"]["data"][0] - r["C_10_10"]["null"][0])
    assert R["lowland|returned|return"]["n_kept"] == 64 and R["lowland|open|return"]["n_kept"] == 5


@pytest.mark.skipif(not V2.exists(), reason="relief80dep_comeback_v2.json not built")
def test_thermal_block_is_the_thermals_json_and_differences_add_up():
    T, R = json.loads(THERM.read_text())["cells"], json.loads(V2.read_text())["thermal"]
    assert set(R) == set(T)
    for c in R:
        for s, e in R[c].items():
            assert e["n_turnbacks"] == T[c][s]["n_turnbacks"]
            for r in (500, 1000):
                assert e[f"diff_own{r}_minus_other_day{r}"][0] == pytest.approx(e[f"own{r}"][0] - e[f"other_day{r}"][0], abs=1e-9)
                assert e[f"diff_own{r}_minus_same_day{r}"][0] == pytest.approx(e[f"own{r}"][0] - e[f"same_day{r}"][0], abs=1e-9)
                lo, hi = e[f"diff_own{r}_minus_other_day{r}"][1]
                assert lo <= e[f"diff_own{r}_minus_other_day{r}"][0] <= hi


@pytest.mark.skipif(not V2.exists(), reason="relief80dep_comeback_v2.json not built")
def test_mirror_block_synthetic_answers_and_real_data():
    M = json.loads(V2.read_text())["mirror"]
    s = M["synthetic"]
    assert M["n_segments"] == 3000
    assert s["mirror"]["idx1"][0] == pytest.approx(1.0) and s["mirror"]["C_diag_mean"][0] == pytest.approx(-1.0)
    assert s["mirror"]["D"][1][1] < -0.1 and s["mirror_lat"]["D"][1][1] < -0.1 and s["mirror_white"]["D"][1][1] < -0.1  # the measure sees a mirror, with or without lateral noise
    assert abs(s["corridor"]["D"][0]) < 0.02 and s["corridor"]["D"][1][0] <= 0.0 + 0.01  # and sees none when only the corridor is kept
    assert s["corridor"]["idx1"][0] < s["mirror_lat"]["idx1"][0]
    A = M["real_and_null"]["high mountains/alps"]
    C = json.loads(CUT.read_text())["cells"]["high mountains/alps|all|return"]
    ix = lambda a, b: C[f"C_{a}_{b}"]["data"][0]
    diag = np.mean([ix(a, a) for a in cb.X_KM])
    off = np.mean([ix(a, b) for a in cb.X_KM for b in cb.X_KM if a != b])
    assert A["D"]["data"][0] == pytest.approx(diag - off, abs=1e-9)  # D is linear: the D of the means is the mean of the D
    assert A["C_diag_mean"]["data"][0] == pytest.approx(C["C_diag_mean"]["data"][0]) and A["n_data"] == C["n_kept"]
    assert A["D"]["diff"][0] == pytest.approx(A["D"]["data"][0] - A["D"]["null"][0])
    assert abs(A["D"]["diff"][0]) < 0.02 < abs(s["mirror"]["D"][0])  # far from a mirror
    b = M["mirror_fraction_bound"]
    assert b["f_max_mirror"] == pytest.approx(max(0.0, b["D_diff_band_low"] / (s["mirror"]["D"][0] - s["corridor"]["D"][0])))
    assert 0 <= b["f_max_mirror"] < 0.1
