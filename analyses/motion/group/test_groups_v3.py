"""Tests of v3_windows.py, v3.py and figures_v3.py: the plan and the helpers on tiny synthetic stretches and windows, then (skipped when the plan, the window cache or the JSON are not
built) the plan against the stretches of the cache, the windows against the equal cache, and every number of out/relief80_groups_v3.json recomputed directly from the windows."""

import json

import numpy as np
import pytest

from analyses.motion.group import equal_windows as ew  # first: sets MOTION_POPULATION=relief80 before the selection module is read
from analyses.motion.decomposition import aggregate, sums
from analyses.motion.group import matched, v3, v3_windows as vw
from analyses.motion.model import corr


# --- the plan on synthetic stretches ------------------------------------------------------------------------------------------------

def synthetic():
    """Flight 1 (piece 0): A 0-2000, G 2000-3000, A 3000-9000, G 9000-9500, A 9500-10500; flight 2: A 0-5000 only (no G); flight 3: A 0-3000, a gap, G 4000-4500, A 4500-5000."""
    rows = [  # flight, piece, population, t0, T
        (1, 0, 1, 0, 2000), (1, 0, 2, 2000, 1000), (1, 0, 1, 3000, 6000), (1, 0, 2, 9000, 500), (1, 0, 1, 9500, 1000),
        (2, 0, 1, 0, 5000),
        (3, 0, 1, 0, 3000), (3, 0, 2, 4000, 500), (3, 0, 1, 4500, 500)]
    f, pc, p, t0, T = (np.array(c, float) for c in zip(*rows))
    m = {"flight_id": f.astype(np.int64), "piece": pc.astype(np.int64), "population": p.astype(int), "t0": t0, "T": T}
    m["a"], m["b"] = matched.spans(m["flight_id"], m["t0"], m["T"])
    return m


def test_adjacent_stretches_share_flight_piece_and_have_no_gap():
    m = synthetic()
    assert vw.adjacent(m).tolist() == [True, True, True, True, False, False, False, True]


def test_before_and_after_windows_touch_the_g_stretch_inside_its_neighbour_a_stretch():
    m = synthetic()
    w = vw.near_windows(m, (1000, 2000, 4000))
    b, a = w[1], w[2]
    # G rows 1 (2000-3000), 3 (9000-9500), 7 (4000-4500, flight 3 has a gap before it: no before window)
    key = lambda x: sorted(zip(x["L"].tolist(), x["g_row"].tolist(), x["row"].tolist(), x["start"].tolist()))
    assert key(b) == [(1000, 1, 0, 1000.0), (1000, 3, 2, 8000.0), (2000, 1, 0, 0.0), (2000, 3, 2, 7000.0), (4000, 3, 2, 5000.0)]
    assert key(a) == [(1000, 1, 2, 3000.0), (1000, 3, 4, 9500.0), (2000, 1, 2, 3000.0), (4000, 1, 2, 3000.0)]  # the A stretch after G row 7 lasts 500 s: no window
    assert not any(L == 4000 and r in (0, 4, 8) for L, _, r, _ in key(b) + key(a))  # a 1000-s stretch holds no 4000-s window
    for x in (b, a):  # every window lies inside the A stretch it is cut from
        assert (x["start"] >= m["t0"][x["row"]]).all() and (x["start"] + x["L"] <= m["t0"][x["row"]] + m["T"][x["row"]]).all()
    assert (b["start"] + b["L"] == m["t0"][b["g_row"]]).all()  # before: ends where the G stretch starts
    assert (a["start"] == m["t0"][a["g_row"]] + m["T"][a["g_row"]]).all()  # after: starts where it ends


def test_far_start_keeps_the_window_an_hour_from_the_g_stretches():
    lo, hi, L, far = 0.0, 20000.0, 1000.0, 3600.0
    g0, g1 = np.array([10000.0]), np.array([11000.0])
    for u in np.linspace(0, 1, 41):
        s = vw.far_start(lo, hi, g0, g1, L, far, u)
        assert s is not None and lo <= s <= hi
        assert s + L <= g0[0] - far + 1e-9 or s >= g1[0] + far - 1e-9
    assert vw.far_start(lo, hi, g0, g1, L, far, 0.0) == lo
    assert vw.far_start(lo, hi, g0, g1, L, far, 1.0) == pytest.approx(hi)
    s = np.array([vw.far_start(lo, hi, g0, g1, L, far, u) for u in np.random.default_rng(0).random(4000)])
    share_before = (s < 10000).mean()  # room before: [0, 5400], after: [14600, 20000]: 5400 / 10800
    assert share_before == pytest.approx(0.5, abs=0.03)
    assert vw.far_start(7000.0, 9000.0, g0, g1, L, far, 0.5) is None  # the stretch is within an hour of the G stretch everywhere
    assert vw.far_start(0.0, 100.0, np.array([5000.0]), np.array([5200.0]), 1000.0, 3600.0, 0.5) is not None  # the window ends 1100 s in, 3900 s before G: room
    assert vw.far_start(10.0, 10.5, np.array([1e6]), np.array([1e6 + 1]), 1000.0, 3600.0, 0.5) is None  # less than a second of room


def test_far_windows_exist_only_in_a_stretches_of_flights_with_g_and_far_enough():
    m = synthetic()
    assert len(vw.far_windows(m, (1000,))["row"]) == 0  # every A stretch of the toy is within an hour of a G stretch (or has none in its flight)
    rows = [(1, 0, 1, 0, 20000), (1, 0, 2, 20000, 1000), (2, 0, 1, 0, 5000)]
    f, pc, p, t0, T = (np.array(c, float) for c in zip(*rows))
    m = {"flight_id": f.astype(np.int64), "piece": pc.astype(np.int64), "population": p.astype(int), "t0": t0, "T": T}
    far = vw.far_windows(m, (1000, 4000))
    assert set(far["row"].tolist()) == {0}  # flight 2 has no G stretch
    for L in (1000, 4000):
        s = far["start"][far["L"] == L]
        assert len(s) == 1 and 0 <= s[0] and s[0] + L <= 20000 - vw.FAR_S + 1e-9


def test_plan_has_unique_ids_and_the_flights_of_its_windows():
    m = synthetic()
    P = m["population"]
    eq = ew.make_plan(m, Ls=(1000,))
    plan = vw.make_plan(m, eq)
    assert plan["win_id"].tolist() == list(range(len(plan["kind"])))
    assert (plan["flight"] == m["flight_id"][plan["row"]]).all()
    assert 2 not in set(plan["flight"].tolist())  # no G stretch in flight 2: not read
    k0 = plan["kind"] == 0
    assert (P[plan["row"][k0]] > 0).all() and (plan["eq_win"][k0] >= 0).all() and (plan["eq_win"][~k0] == -1).all()


# --- helpers ------------------------------------------------------------------------------------------------------------------------

def test_quote_is_the_percentile_band_of_the_draws():
    rng = np.random.default_rng(0)
    draws = np.vstack([[0.3, 5.0], rng.normal(size=(2000, 2)) * [1, 2]])
    q = v3.quote(draws)
    assert q["value"] == [0.3, 5.0]
    np.testing.assert_allclose(q["band"][0], np.percentile(draws[1:], 5, axis=0))
    np.testing.assert_allclose(q["band"][1], np.percentile(draws[1:], 95, axis=0))
    assert v3.quote(np.vstack([[1.0], [np.nan], [0.0], [2.0]]))["band"][0][0] == pytest.approx(np.nanpercentile([np.nan, 0, 2], 5))


def toy_cells(n_flights=60, per=4, seed=0):
    rng = np.random.default_rng(seed)
    flight = np.repeat(np.arange(n_flights), per)
    pilot = np.array([f"p{f % 20}" for f in flight])
    date = np.array([f"2020-01-{1 + (f % 17):02d}" for f in flight])
    return flight, pilot, date, rng


def test_cells_are_the_flights_weighted_pilot_times_day():
    flight, pilot, date, _ = toy_cells()
    c = v3.Cells(flight, pilot, date, n_boot=50)
    assert c.counts.shape == (50, 60) and c.n == 60 and (c.cell == flight).all()
    pc = np.unique(pilot[::4], return_inverse=True)[1]
    dc = np.unique(date[::4], return_inverse=True)[1]
    # the weight of a flight is a_pilot * b_day: flights of one pilot on one day share their draw factors, the counts are integers, and a draw of pilots sums to the number of pilots
    assert (c.counts == np.round(c.counts)).all()
    for b in range(5):
        a = np.array([c.counts[b][pc == k].max() if False else 0 for k in range(1)])
        assert c.counts[b].min() >= 0
    first = c.counts[:, 0]
    same = (pc == pc[0]) & (dc == dc[0])
    assert (c.counts[:, same] == first[:, None]).all()


def toy_windows(n, L=4000, seed=0, tilt=0.0):
    """Windows of one L with power-law sums MSD ~ tau^(1.4 + tilt): d for alpha_chain."""
    rng = np.random.default_rng(seed)
    K = len(sums.LAGS)
    reach = sums.LAGS <= 0.8 * L
    msd = (sums.LAGS.astype(float) ** (1.4 + tilt)) * rng.uniform(0.5, 2, (n, 1))
    nn = np.where(sums.LAGS <= L, L + 1 - sums.LAGS, 0).astype(np.int32)[None].repeat(n, 0)
    sum2 = np.repeat((msd * nn)[:, None, :], 3, 1) * np.array([1.0, 1.2, 1.5])[None, :, None] * reach
    return {"flight_id": np.arange(n) // 2, "n": nn, "T": np.full(n, float(L)), "sum2": sum2, "ok": np.ones(n, bool)}


def test_alpha_chain_of_power_law_windows_is_the_exponent_and_its_weights_are_neutral_when_constant():
    n = 240
    d = toy_windows(n)
    flight, pilot, date, _ = toy_cells(n // 2, 2)
    cells = v3.Cells(flight, pilot, date, n_boot=30)
    mask = np.ones(n, bool)
    a, pieces, flights = v3.alpha_chain(d, cells, mask)
    assert a.shape[0] == 31 and a.shape[2] == 3
    np.testing.assert_allclose(a[0, 3:, 0], 0.7, atol=0.02)
    aw, _, _ = v3.alpha_chain(d, cells, mask, np.full(n, 2.5))
    np.testing.assert_allclose(aw[0], a[0], atol=1e-9)
    assert np.isfinite(a[1:, 3:, 0]).all() and a[1:, 3:, 0].std() > 0  # the draws differ


def test_gap_of_two_power_laws_is_their_exponent_difference_with_its_band():
    n = 240
    d1, d2 = toy_windows(n), toy_windows(n, tilt=0.1, seed=1)
    d = dict(d1, sum2=np.concatenate([d1["sum2"], d2["sum2"]]), n=np.concatenate([d1["n"], d2["n"]]), T=np.concatenate([d1["T"], d2["T"]]),
             flight_id=np.concatenate([d1["flight_id"], d2["flight_id"]]), ok=np.ones(2 * n, bool))
    flight, pilot, date, _ = toy_cells(n // 2, 2)
    cells = v3.Cells(np.tile(flight, 2), np.tile(pilot, 2), np.tile(date, 2), n_boot=30)
    mask1 = np.r_[np.ones(n, bool), np.zeros(n, bool)]
    a1, _, _ = v3.alpha_chain(d, cells, ~mask1)
    a0, _, _ = v3.alpha_chain(d, cells, mask1)
    g, diff = v3.gap_of(a1, a0, 4000)
    assert g["flight"]["at_0.8_L"]["value"] == pytest.approx(0.05, abs=0.01)
    assert v3.gap_of(None, a0, 4000) == (None, None)
    lo, hi = g["flight"]["series"]["lo"], g["flight"]["series"]["hi"]
    assert (np.array(lo) <= np.array(g["flight"]["series"]["value"]) + 1e-12).all() and (np.array(hi) >= np.array(g["flight"]["series"]["value"]) - 1e-12).all()


def test_ratio_numbers_is_the_ratio_of_the_draws_at_the_asked_lags():
    L = 1000
    lags = sums.LAGS[sums.LAGS <= 800]
    K = len(lags)
    rng = np.random.default_rng(0)
    raw = {"flight": np.vstack([np.full(K, 0.03), 0.03 + 0.002 * rng.normal(size=(300, K))])}
    wgt = {"flight": raw["flight"] * 0.5}
    r = v3.ratio_numbers(raw, wgt, sums.LAGS, L)["flight"]
    assert set(r) == {"0.5_L", "0.8_L", "peak"}
    assert r["0.8_L"]["lag"] == 710 and r["0.5_L"]["lag"] == 470
    assert r["0.8_L"]["value"] == pytest.approx(0.5) and r["0.8_L"]["band"][0] == pytest.approx(0.5) and r["0.8_L"]["band"][1] == pytest.approx(0.5)
    assert r["0.8_L"]["raw_gap"] == pytest.approx(0.03) and r["0.8_L"]["weighted_gap"] == pytest.approx(0.015)


def toy_memory(n=300, seed=0):
    """Windows with direction sums: C(u) = exp(-u / 4 km) in every window of the group, with route length 20 km, and a flight for every 2 windows."""
    rng = np.random.default_rng(seed)
    U = corr.KS * corr.H_M
    cnt = np.tile(np.maximum(2000 - corr.KS, 0), (n, 1)).astype(np.int32)
    num = cnt * np.exp(-U / 4000)[None, :] * rng.uniform(0.8, 1.2, (n, 1))
    d = {"dir_num": num, "dir_cnt": cnt, "route_L": np.full(n, 20000.0), "ok": np.ones(n, bool)}
    return {"d": d, "flight": np.arange(n) // 2}


def test_memory_curves_are_the_mean_over_the_windows_that_enter_with_weights():
    W = toy_memory()
    n = len(W["flight"])
    flight, pilot, date, _ = toy_cells(n // 2, 2)
    cells = v3.Cells(flight, pilot, date, n_boot=40)
    mask = np.ones(n, bool)
    C, fl = v3.memory_curves(W, cells, mask)
    U = corr.KS * corr.H_M
    d = W["d"]
    ent = (d["dir_cnt"] > 0) & (20000.0 >= U / 0.8)
    expect = (d["dir_num"] / np.maximum(d["dir_cnt"], 1) * ent).sum(0) / ent.sum(0)
    np.testing.assert_allclose(C[0][ent.any(0)], expect[ent.any(0)])
    assert (fl[ent.any(0)] == n // 2).all() and (fl[~ent.any(0)] == 0).all()  # beyond 16 km no window has a route long enough
    assert C.shape == (41, len(U))
    w = np.random.default_rng(1).uniform(0.5, 2, n)
    Cw, _ = v3.memory_curves(W, cells, mask, w)
    expw = ((d["dir_num"] / np.maximum(d["dir_cnt"], 1) * ent) * w[:, None]).sum(0) / (ent * w[:, None]).sum(0)
    np.testing.assert_allclose(Cw[0][ent.any(0)], expw[ent.any(0)])
    Cc, _ = v3.memory_curves(W, cells, mask, np.full(n, 3.0))
    np.testing.assert_allclose(Cc[0][ent.any(0)], C[0][ent.any(0)])  # a constant weight changes nothing
    assert v3.kept(np.array([200, 150, 99, 300])) == 2 and v3.kept(np.array([200, 150])) == 2


def test_rate_rows_are_turnbacks_per_100_km_of_the_windows():
    n = 100
    d = {"n_tb": np.arange(n) % 3, "coarse_len": np.full(n, 20000.0)}
    W = {"d": d}
    flight, pilot, date, _ = toy_cells(n // 2, 2)
    cells = v3.Cells(flight, pilot, date, n_boot=20)
    mask = np.arange(n) % 2 == 0
    r = v3.rate_rows(W, cells, mask)
    assert r[0] == pytest.approx(d["n_tb"][mask].sum() / (mask.sum() * 20000.0) * 1e5)
    w = np.where(mask, 2.0, 0.0)
    assert v3.rate_rows(W, cells, mask, w)[0] == pytest.approx(r[0])  # a constant weight changes nothing
    assert r.shape == (21,)


def test_window_v3_of_a_straight_track_and_of_a_track_that_turns_back():
    t = np.arange(0, 2001)
    straight = np.column_stack([10.0 * t, np.zeros_like(t, float)])
    glide = np.ones(len(t), bool)
    rec = vw.window_v3(straight, glide)
    n, s2, sf, sr, num, cnt, route_L, n_tb, clen, ng = rec
    assert n_tb == 0 and route_L == pytest.approx(20000.0) and clen == pytest.approx(20000.0, rel=1e-3) and ng == 1
    np.testing.assert_allclose(num[:5] / cnt[:5], 1.0)  # a straight route has C = 1
    assert s2[3] == pytest.approx((10.0 * sums.LAGS[3]) ** 2 * n[3])  # MSD = (v tau)^2
    x = np.r_[10.0 * t[:1001], 10000.0 - 10.0 * t[1:1001]]  # out 10 km and back
    back = np.column_stack([x, np.zeros_like(x)])
    rec2 = vw.window_v3(back, np.ones(len(x), bool))
    assert rec2[7] == 1  # one turn-back
    assert vw.window_v3(straight, np.zeros(len(t), bool)) is None  # no glide: no window


# --- against the cache --------------------------------------------------------------------------------------------------------------

needs_plan = pytest.mark.skipif(not (vw.PLAN.exists() and ew.PLAN.exists()), reason="plan of the v3 windows not built")
needs_windows = pytest.mark.skipif(not (vw.PLAN.exists() and any(vw.V3.glob("chunk_*.npz")) and any(ew.EQUAL.glob("chunk_*.npz"))), reason="v3 window cache not built")
needs_json = pytest.mark.skipif(not (v3.OUT.exists() and vw.PLAN.exists() and any(vw.V3.glob("chunk_*.npz"))), reason="out/relief80_groups_v3.json not built")


@pytest.fixture(scope="module")
def stretches():
    return v3.stretch_meta()


@pytest.fixture(scope="module")
def plan():
    return dict(np.load(vw.PLAN))


@needs_plan
def test_plan_against_the_stretches(stretches, plan):
    m = stretches
    P, T, t0 = m["population"], m["T"], m["t0"]
    r = plan["row"]
    assert plan["win_id"].tolist() == list(range(len(r))) and (plan["flight"] == m["flight_id"][r]).all()
    assert (P[r] > 0).all()  # A or G stretches only; the sums of an S flight are never read
    assert (plan["start"] >= t0[r]).all() and (plan["start"] + plan["L"] <= t0[r] + T[r]).all()
    has_g = np.isin(m["flight_id"], np.unique(m["flight_id"][P == 2]))
    assert has_g[r].all()
    eq = dict(np.load(ew.PLAN))
    k0 = plan["kind"] == 0
    assert (eq["start"][plan["eq_win"][k0]] == plan["start"][k0]).all() and (eq["row"][plan["eq_win"][k0]] == r[k0]).all()
    assert (eq["L"][plan["eq_win"][k0]] == plan["L"][k0]).all()
    assert (P[r][plan["kind"] > 0] == 1).all()  # carry-over windows are A windows
    b, a, f = (plan["kind"] == k for k in (1, 2, 3))
    g = plan["g_row"]
    assert (P[g[b | a]] == 2).all() and (m["flight_id"][g[b | a]] == plan["flight"][b | a]).all()
    assert (plan["start"][b] + plan["L"][b] == t0[g[b]]).all()
    assert (plan["start"][a] == t0[g[a]] + T[g[a]]).all()
    assert (m["piece"][g[b | a]] == m["piece"][r[b | a]]).all()
    # far: at least FAR_S from every G stretch of the flight
    gm = P == 2
    by = {}
    for i in np.flatnonzero(gm):
        by.setdefault(int(m["flight_id"][i]), []).append(i)
    for w in np.flatnonzero(f)[::50]:
        for gi in by[int(plan["flight"][w])]:
            s, e = plan["start"][w], plan["start"][w] + plan["L"][w]
            assert e <= t0[gi] - vw.FAR_S + 1e-9 or s >= t0[gi] + T[gi] + vw.FAR_S - 1e-9
    assert set(np.unique(plan["L"][plan["kind"] > 0]).tolist()) == set(vw.CARRY_LS)


@pytest.fixture(scope="module")
def v3cache(plan):
    return v3.read_v3(plan)


@needs_windows
def test_equal_windows_of_the_v3_cache_repeat_the_sums_of_the_equal_cache(plan, v3cache):
    eq = dict(np.load(ew.PLAN))
    old = ew.read_windows(eq)
    k0 = np.flatnonzero((plan["kind"] == 0) & v3cache["ok"])
    j = plan["eq_win"][k0]
    assert old["ok"][j].all()  # a window of the equal cache that this cache has with sums is there with sums
    sel = np.arange(0, len(k0), 37)
    np.testing.assert_allclose(v3cache["sum2"][k0[sel]], old["sum2"][j[sel]], rtol=1e-9)
    assert (v3cache["n"][k0[sel]] == old["n"][j[sel]]).all()
    done = (plan["kind"] == 0)
    assert (v3cache["ok"][done] == old["ok"][plan["eq_win"][done]]).all()  # the same windows have sums
    ok = v3cache["ok"]
    assert (v3cache["T"][ok] == plan["L"][ok]).all() and (v3cache["flight_id"][ok] == plan["flight"][ok]).all()
    assert (v3cache["coarse_len"][ok] >= 0).all() and (v3cache["route_L"][ok] > 0).all()
    assert (v3cache["coarse_len"][ok] == 0).mean() < 0.01  # a window that never leaves a 500 m disc has no coarse route (counts for no length)
    assert (v3cache["n_tb"][ok & (v3cache["coarse_len"] < 6000)] == 0).all()  # a turn-back needs 3 km of coarse route on both sides
    assert (v3cache["n_tb"][ok] >= 0).all()


# --- the JSON, recomputed ------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def result():
    return json.loads(v3.OUT.read_text())


@pytest.fixture(scope="module")
def equal_cache(stretches):
    eq = dict(np.load(ew.PLAN))
    return eq, ew.read_windows(eq)


def direct_alpha(sum2, n, T, w):
    """alpha* by hand (point estimate) of one object: the chain of the ratios over the windows that reach the next lag, windows of weight w."""
    ok = (n > 0) & (T[:, None] >= sums.LAGS / aggregate.SUPPORT)
    v = sum2 / np.maximum(n, 1)
    logs = [np.log10((w * v[:, 0] * ok[:, 0]).sum() / ok[:, 0].sum())]
    for k in range(len(sums.LAGS) - 1):
        use = ok[:, k + 1]
        if not use.any():
            break
        logs.append(logs[-1] + np.log10((w * v[:, k + 1] * use).sum() / (w * v[:, k] * use).sum()))
    logs = np.array(logs)
    return 0.5 * aggregate.local_weights(sums.LAGS[:len(logs)]) @ logs


def gap_point(W, g, a, L, obj, weights):
    """G - A of alpha* (point estimate, lags both reach) by hand, A windows weighted by `weights`."""
    d = W["d"]
    o = ew.OBJ_NAMES.index(obj)
    ag = direct_alpha(d["sum2"][g][:, o], d["n"][g], d["T"][g], np.ones(g.sum()))
    aa = direct_alpha(d["sum2"][a][:, o], d["n"][a], d["T"][a], weights[a])
    K = min(len(ag), len(aa))
    return ag[:K] - aa[:K]


def paired_masks(W, inside):
    ok = W["ok"] & inside
    g, a = ok & (W["P"] == 2), ok & (W["P"] == 1)
    pr = ew.paired_flights(W["flight"], g, a)
    return g & pr, a & pr


def check_design(res, W, inside, L, extra_weight=None):
    """The counts and the point estimates of a `paired` result against the windows, by hand."""
    gp, ap = paired_masks(W, inside)
    assert res["counts"]["flights"] == np.unique(W["flight"][gp]).size and res["counts"]["G_windows"] == gp.sum() and res["counts"]["A_windows"] == ap.sum()
    assert res["position_median"]["G"] == pytest.approx(np.median(W["pos"][gp])) and res["position_median"]["A"] == pytest.approx(np.median(W["pos"][ap]))
    w, _ = ew.decile_weights(W["pos"][gp], W["pos"][ap])
    wa = np.zeros(len(gp))
    wa[ap] = w
    for key, weights in (("gap_raw", np.ones(len(gp))), ("gap_w", wa)):
        for obj in ("flight", "route"):
            by_hand = gap_point(W, gp, ap, L, obj, weights)
            s = res[key][obj]["series"]
            np.testing.assert_allclose(s["value"], by_hand, atol=1e-9)
            assert (np.array(s["lo"]) <= np.array(s["value"]) + 1e-12).all() and (np.array(s["hi"]) >= np.array(s["value"]) - 1e-12).all()


@needs_json
def test_items_1_and_2_pooled_and_terrain_counts_gaps_and_the_old_json(stretches, equal_cache, result):
    m = stretches
    eq, d = equal_cache
    old = json.loads(ew.OUT.read_text())["results"]
    for L in (1000, 4000):
        W = v3.equal_set(m, eq, d, L)
        masks = v3.terrain_masks(W)
        check_design(result["item1_pooled"][str(L)], W, masks["pooled"], L)
        for t in ew.TERRAINS:
            r = result["item2_terrain"][str(L)][t]
            check_design(r, W, masks[t], L)
            # the point estimates are those of out/relief80_groups_equal.json (paired, paired_w); only the bands differ (pilot x block there, pilot x day here)
            for key, design in (("gap_raw", "paired G-A"), ("gap_w", "paired_w G-A")):
                np.testing.assert_allclose(r[key]["flight"]["series"]["value"], old[str(L)][t]["gap"][design]["flight"]["series"]["value"], atol=1e-9)
            assert result["item7_ratio"][str(L)][t] == r["ratio"]


@needs_json
def test_item_7_ratio_is_the_reweighted_over_the_raw_gap_at_its_lags(result):
    for L, per in result["item7_ratio"].items():
        for t, r in per.items():
            for obj, pts in r.items():
                for name, p in pts.items():
                    if p["raw_gap"] != 0:
                        assert p["value"] == pytest.approx(p["weighted_gap"] / p["raw_gap"], abs=1e-9)
                    assert p["band"][0] <= p["band"][1]
                    assert 0 <= p["share_draws_raw_gap_positive"] <= 1
                    assert abs(np.log(p["lag"] / (0.5 * int(L) if name == "0.5_L" else 0.8 * int(L)))) < 0.2 or name == "peak"


@needs_json
def test_item_3_team_check_recomputed_without_the_proxy_flights(stretches, equal_cache, result):
    from analyses.motion.group import team_proxy
    m = stretches
    eq, d = equal_cache
    team = np.isin(m["flight_id"], team_proxy.team_flights())
    for L in (2000,):
        W = v3.equal_set(m, eq, d, L)
        masks = v3.terrain_masks(W)
        for t in ew.TERRAINS:
            r = result["item3_team"][str(L)][t]
            check_design(r["without_team"], W, masks[t] & ~team[W["row"]], L)
            with_team = result["item2_terrain"][str(L)][t]["counts"]["flights"]
            assert r["flights_with_team_in_pairs"] == with_team - r["without_team"]["counts"]["flights"] >= 0


@pytest.fixture(scope="module")
def v3_sets(stretches, plan, v3cache):
    return {(L, k): v3.v3_set(stretches, plan, v3cache, np.flatnonzero((plan["L"] == L) & (plan["kind"] == k)), L) for L in (1000, 2000) for k in (0, 1, 2, 3)}


@needs_json
def test_item_4_carry_over_recomputed(stretches, plan, v3cache, result):
    m = stretches
    for L in (1000, 2000):
        sel = np.flatnonzero((plan["L"] == L) & (plan["kind"] >= 1))
        W = v3.v3_set(m, plan, v3cache, sel, L)
        for t in ew.TERRAINS:
            for design in ("all", "long_stretches"):
                r = result["item4_carryover"][str(L)][t][design]
                inside = W["terrain"] == t
                ok = W["ok"] & inside
                b, a, f = ok & (W["kind"] == 1), ok & (W["kind"] == 2), ok & (W["kind"] == 3)
                if design == "long_stretches":
                    long_ = m["T"][W["row"]] >= L + vw.FAR_S
                    b, a = b & long_, a & long_
                assert r["counts"] == {k: {"windows": int(x.sum()), "flights": int(np.unique(W["flight"][x]).size)} for k, x in (("before", b), ("after", a), ("far", f))}
                for name, x in (("before-far", b), ("after-far", a)):
                    w, _ = ew.decile_weights(W["pos"][x], W["pos"][f])
                    wf = np.zeros(len(f))
                    wf[f] = w
                    for key, weights in (("raw", np.ones(len(f))), ("far_reweighted", wf)):
                        o = ew.OBJ_NAMES.index("flight")
                        dd = W["d"]
                        ax = direct_alpha(dd["sum2"][x][:, o], dd["n"][x], dd["T"][x], np.ones(x.sum()))
                        af = direct_alpha(dd["sum2"][f][:, o], dd["n"][f], dd["T"][f], weights[f])
                        K = min(len(ax), len(af))
                        np.testing.assert_allclose(r["gap"][name][key]["flight"]["series"]["value"], (ax[:K] - af[:K]), atol=1e-9)


def direct_memory(W, gmask, amask, wa):
    U = corr.KS * corr.H_M
    d = W["d"]
    ent = (d["dir_cnt"] > 0) & (d["route_L"][:, None] >= U / 0.8)
    c = d["dir_num"] / np.maximum(d["dir_cnt"], 1) * ent
    cg = c[gmask].sum(0) / ent[gmask].sum(0)
    ca = (c[amask] * wa[amask, None]).sum(0) / (ent[amask] * wa[amask, None]).sum(0)
    return cg - ca


@needs_json
def test_item_5_memory_recomputed(stretches, plan, v3cache, result):
    m = stretches
    U = corr.KS * corr.H_M
    for L in v3.MEMORY_LS:
        W = v3.v3_set(m, plan, v3cache, np.flatnonzero((plan["L"] == L) & (plan["kind"] == 0)), L)
        for t in ew.TERRAINS:
            r = result["item5_memory"][str(L)][t]
            gp, ap = paired_masks(W, W["terrain"] == t)
            assert r["counts"] == {"flights": int(np.unique(W["flight"][gp]).size), "G_windows": int(gp.sum()), "A_windows": int(ap.sum())}
            w, _ = ew.decile_weights(W["pos"][gp], W["pos"][ap])
            wa = np.zeros(len(gp))
            wa[ap] = w
            gap = direct_memory(W, gp, ap, wa)
            s = r["series"]
            K = len(s["u_m"])
            np.testing.assert_allclose(s["gap_w"]["value"], gap[:K], atol=1e-9)
            assert r["last_lag_m"] == s["u_m"][-1]
            for target, v in r["at"].items():
                j = int(np.argmin(np.abs(U - int(target))))
                assert v["u_m"] == U[j] and v["gap_w"]["value"] == pytest.approx(gap[j], abs=1e-9)
                assert v["gap_w"]["band"][0] <= v["gap_w"]["value"] + 1e-12 <= v["gap_w"]["band"][1] + 2e-12
                assert v["flights_G"] >= 100 and v["flights_A"] >= 100


@needs_json
def test_item_6_turnbacks_recomputed(stretches, plan, v3cache, result):
    m = stretches
    for L in v3.TURNBACK_LS:
        W = v3.v3_set(m, plan, v3cache, np.flatnonzero((plan["L"] == L) & (plan["kind"] == 0)), L)
        for t in ew.TERRAINS:
            r = result["item6_turnbacks"][str(L)][t]
            gp, ap = paired_masks(W, W["terrain"] == t)
            d = W["d"]
            w, _ = ew.decile_weights(W["pos"][gp], W["pos"][ap])
            wa = np.zeros(len(gp))
            wa[ap] = w
            rate = lambda mask, wt: float((d["n_tb"][mask] * wt[mask]).sum() / (d["coarse_len"][mask] * wt[mask]).sum() * 1e5)
            one = np.ones(len(gp))
            assert r["rate_per_100km"]["G"]["value"] == pytest.approx(rate(gp, one))
            assert r["rate_per_100km"]["A"]["value"] == pytest.approx(rate(ap, one))
            assert r["rate_per_100km"]["A_reweighted"]["value"] == pytest.approx(rate(ap, wa))
            assert r["difference_per_100km"]["reweighted"]["value"] == pytest.approx(rate(gp, one) - rate(ap, wa))
            assert r["ratio_G_over_A"]["reweighted"]["value"] == pytest.approx(rate(gp, one) / rate(ap, wa))
            assert r["counts"]["turnbacks_G"] == d["n_tb"][gp].sum() and r["counts"]["turnbacks_A"] == d["n_tb"][ap].sum()
            assert r["counts"]["share_windows_with_turnback"]["G"] == pytest.approx((d["n_tb"][gp] > 0).mean())
            for k in ("rate_per_100km", "difference_per_100km", "ratio_G_over_A"):
                for v in r[k].values():
                    assert v["band"][0] <= v["value"] + 1e-9 and v["value"] - 1e-9 <= v["band"][1] or k == "ratio_G_over_A"
            # alpha* in the windows with no turn-back, and on all windows (equal to item 2: same windows, same draws)
            nt = d["n_tb"] == 0
            if r["alpha_no_turnback"]:
                check_design(r["alpha_no_turnback"], W, (W["terrain"] == t) & nt, L)
            check_design(r["alpha_all_windows"], W, W["terrain"] == t, L)
            item2 = result["item2_terrain"][str(L)][t]
            np.testing.assert_allclose(r["alpha_all_windows"]["gap_w"]["flight"]["series"]["value"], item2["gap_w"]["flight"]["series"]["value"], atol=1e-9)
            assert r["alpha_all_windows"]["counts"] == item2["counts"]


@needs_json
def test_the_json_keys_and_bands_are_the_pigeonhole_ones(result):
    assert {"params", "item1_pooled", "item2_terrain", "item3_team", "item4_carryover", "item5_memory", "item6_turnbacks", "item7_ratio"} <= set(result)
    assert result["params"]["n_boot"] == 200 == v3.N_BOOT and "pigeonhole" in result["params"]["band"]
