"""Tests of selection_tests.py on tiny synthetic inputs, and sanity tests of out/relief80_selection.json (skipped until the json exists)."""

import json

import numpy as np
import pytest

from analyses.motion.paper import selection_tests as st


def piece(t0, xy, n=None):
    xy = np.asarray(xy, float)
    return {"t0": float(t0), "xy": xy, "glide": np.ones(len(xy), bool)}


def line(x0, x1, n=100, y=0.0):
    return np.column_stack([np.linspace(x0, x1, n), np.full(n, y)])


def test_cut_pieces_keeps_everything_before_the_farthest_fix():
    # out to 1000 m, back to 400 m, in two pieces: the farthest fix is the end of the first piece, so the second is dropped
    a, b = piece(0, line(0, 1000)), piece(200, line(1000, 400))
    out = st.cut_pieces([b, a])  # unsorted input
    assert len(out) == 1 and out[0]["t0"] == 0 and len(out[0]["xy"]) == 100


def test_cut_pieces_shortens_the_piece_that_holds_the_maximum():
    xy = np.vstack([line(0, 1000, 60), line(1000, 300, 40)[1:]])  # peak at index 59
    out = st.cut_pieces([piece(0, xy)])
    assert len(out) == 1 and len(out[0]["xy"]) == 60 and len(out[0]["glide"]) == 60
    assert out[0]["xy"][-1, 0] == 1000


def test_cut_pieces_whole_flight_when_it_ends_at_the_maximum():
    a, b = piece(0, line(0, 500)), piece(150, line(500, 2000))
    out = st.cut_pieces([a, b])
    assert len(out) == 2 and len(out[1]["xy"]) == 100


def test_cut_pieces_drops_a_stub_and_handles_empty():
    from analyses.motion.decomposition import pieces
    a, b = piece(0, line(0, 100, 100)), piece(150, line(100, 100.0, 100) + [5000.0, 0.0])
    # the maximum is the first fix of the second piece: its stub (1 fix) is shorter than MIN_PIECE_S and goes
    out = st.cut_pieces([a, b])
    assert len(out) == 1 and len(out[0]["xy"]) == 100 and pieces.MIN_PIECE_S > 1
    assert st.cut_pieces([]) == []


def test_cut_route_cuts_arc_and_turnbacks():
    cx, cy = np.array([0.0, 1000, 2000, 1500, 500]), np.zeros(5)
    cs = np.array([0.0, 1000, 2000, 2500, 3500])
    c = st.cut_route(cs, cx, cy, [500.0, 2200.0, 3000.0], [0.1, 0.2, 0.3])
    assert c[0].tolist() == [0, 1000, 2000] and c[3].tolist() == [500.0] and c[4].tolist() == [0.1]


def test_nearest_lag_and_alpha_pick():
    lags = [10, 1000, 2760, 3380, 9350]
    assert st.nearest_lag(lags, 3000) == 2760 and st.nearest_lag(lags, 9350) == 9350
    q = st.alpha_flight({"value": [0.9, 0.8, 0.7, 0.6, 0.5], "band": [[0.8] * 5, [1.0] * 5]}, lags, 2760)
    assert q == {"lag": 2760, "value": 0.7, "band": [0.8, 1.0]}


def test_crw_memory_is_exponential():
    rng = np.random.default_rng(1)
    ell = 8000.0
    T = st.crw_tangents(400, ell, rng, 3000)
    assert np.allclose(np.hypot(T[..., 0], T[..., 1]), 1)
    S, N = st.walk_sums(T[:1500])
    from analyses.motion.model import turn_decomp as td
    C = S.sum(0) / N.sum(0)
    u = td.KS_COH * st.STEP_M
    k = (u > 0) & (u <= 3 * ell)
    assert np.abs(C[k] - np.exp(-u[k] / ell)).max() < 0.03


def test_walk_msd_and_alpha_chain_ballistic_and_diffusive():
    ks = np.array([4, 6, 9, 14, 20, 30, 45, 70])
    n = 400
    t = np.arange(n + 1.0)
    P = np.column_stack([t, np.zeros(n + 1)]) * st.STEP_M  # ballistic: MSD ~ k^2, alpha* = 1
    S2 = np.array([st.walk_msd(P, ks)[0]] * 150)
    cnt = np.array([st.walk_msd(P, ks)[1]] * 150)
    u, a = st.alpha_chain(S2, cnt, np.full(150, n), ks)
    assert len(a) == len(ks) and np.allclose(a, 1.0, atol=1e-6)
    rng = np.random.default_rng(0)  # Brownian walk: MSD ~ k, alpha* = 1/2
    steps = rng.normal(size=(300, n, 2))
    Ps = np.concatenate([np.zeros((300, 1, 2)), np.cumsum(steps, axis=1)], axis=1)
    out = [st.walk_msd(p, ks) for p in Ps]
    u, a = st.alpha_chain(np.array([o[0] for o in out]), np.array([o[1] for o in out]), np.full(300, n), ks)
    assert np.abs(a - 0.5).max() < 0.08


def test_rho_of_straight_and_return():
    T = np.zeros((2, 20, 2))
    T[0, :, 0] = 1  # straight: rho = 1
    T[1, :10, 0], T[1, 10:, 0] = 1, -1  # out and back: rho = 0
    r = st.rho_of(T)
    assert r[0] == pytest.approx(1.0) and r[1] == pytest.approx(0.0)


def test_synthetic_filter_selects_the_straight_walks():
    rng = np.random.default_rng(3)
    r = st.synth_class(3000.0, np.full(50, 40e3), 20, 400, rng)
    assert 0 < r["share_open"] < 1
    u = np.array(r["u_km"])
    i = int(np.argmin(np.abs(u - 10)))
    assert r["open"]["value"][i] > r["all"]["value"][i]  # the filter can only raise C
    assert abs(r["all"]["value"][i] - r["exp_memory"][i]) < 0.1


# --- the numbers of the json --------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def S():
    if not st.OUT.exists():
        pytest.skip("out/relief80_selection.json not built")
    return json.loads(st.OUT.read_text())


def test_json_test1_alpha_outward_lies_in_range_and_matches_the_cut(S):
    a = S["test1"]["alpha"]
    assert len(a) == 9
    for key, v in a.items():
        for part in ("whole", "outward"):
            for lag in ("1000", "3000", "9350", "longest"):
                q = v[part][lag]
                if q["value"] is not None:
                    assert (-2 < q["value"] if part == "whole" else 0.4 < q["value"]) and q["value"] <= 1.05 and q["band"][0] <= q["value"] <= q["band"][1]
        assert v["outward"]["flights_total"] <= v["whole"]["flights_total"] + 1 and v["basis"] in ("all flights", "20% sample (every 5th chunk)")
        if key.endswith("/open"):  # an open flight ends at its farthest point: the cut barely changes it
            assert abs(v["outward"]["1000"]["value"] - v["whole"]["1000"]["value"]) < 0.05


def test_json_test1_route(S):
    r = S["test1"]["route"]
    assert len(r) == 9
    for key, v in r.items():
        for part in ("whole", "outward"):
            q = v[part]["C_at_km"]["1"]
            assert q is not None and 0.5 < q["value"] <= 1.0
        assert v["outward"]["n_flights"] <= v["whole"]["n_flights"]
        if key.endswith("/open"):
            assert abs(v["outward"]["C_at_km"]["10"]["value"] - v["whole"]["C_at_km"]["10"]["value"]) < 0.08


def test_json_test2a_cohorts_contain_the_filter(S):
    c = S["test2a_cohorts"]
    for t, v in c.items():
        for k, w in v.items():
            assert w["open"]["n_units"] <= w["all"]["n_units"]
            assert w["open"]["C_at_km"]["5"]["value"] >= w["all"]["C_at_km"]["5"]["value"] - 0.02  # the open cohort is straighter


def test_json_test2b_synthetic_matches_its_memory(S):
    for t, v in S["test2b_synthetic"].items():
        if t == "params":
            continue
        for k, r in v.items():
            if k == "cut_null":
                continue
            u = np.array(r["u_km"])
            i = int(np.argmin(np.abs(u - 5)))
            assert abs(r["all"]["value"][i] - r["exp_memory"][i]) < 0.05
            assert 0 < r["share_open"] <= 1 and r["n_open"] == pytest.approx(r["share_open"] * r["n_walks"], abs=1)


def test_json_cut_null_raises_alpha_a_little(S):
    for t, v in S["test2b_synthetic"].items():
        if t == "params":
            continue
        c = v["cut_null"]
        assert c["all"]["n"] == c["n_walks"] and c["returned"]["n"] + c["between"]["n"] + c["open"]["n"] == c["n_walks"]
        for sub in ("all", "open"):
            u = np.array(c[sub]["alpha_whole"]["u_km"])
            i = int(np.argmin(np.abs(u - 10)))
            w, k = c[sub]["alpha_whole"]["value"][i], c[sub]["alpha_cut"]["value"][i]
            assert 0 <= k - w < 0.1  # the cut at the farthest point biases alpha* up, but little on all walks


def test_json_whole_flight_alpha_is_the_quoted_run(S):
    """For the cells run on every flight the whole-flight alpha* at 1000 s is the value of the lab relief80_opening_alpha.json (both are uncut lab runs, out/, not out/freeze/)."""
    alpha = st.HERE / "out" / "relief80_opening_alpha.json"
    if not alpha.exists():
        pytest.skip("lab out/relief80_opening_alpha.json not built")
    q = json.loads(alpha.read_text())
    for key in ("lowland/returned", "low mountains/between"):
        assert S["test1"]["alpha"][key]["basis"] == "all flights"
        assert S["test1"]["alpha"][key]["whole"]["1000"]["value"] == pytest.approx(q[key]["alpha"]["flight"]["1000"]["value"], abs=1e-9)
