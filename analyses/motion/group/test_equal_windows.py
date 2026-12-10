"""Tests of equal_windows.py: the plan and the weights on tiny synthetic stretches, the chain on windows against a direct computation, then (skipped when the plan, the
windows or the JSON are not built) the plan against the stretches of the cache and every number of out/relief80_groups_equal.json."""

import json

import numpy as np
import pytest

from analyses.motion.group import equal_windows as ew  # first: sets MOTION_POPULATION=relief80 before the selection module is read
from analyses.motion.decomposition import aggregate, sums, twoway
from analyses.motion.group import matched


def synthetic():
    rows = [  # flight, population, t0, T
        (1, 1, 0, 2000), (1, 1, 3000, 4500), (1, 2, 8000, 1200), (1, 2, 9400, 800),
        (2, 0, 0, 6000), (3, 0, 0, 5000), (3, 0, 6000, 6000), (4, 1, 0, 500)]
    f, p, t0, T = (np.array(c, float) for c in zip(*rows))
    m = {"flight_id": f.astype(np.int64), "population": p.astype(int), "t0": t0, "T": T}
    m["a"], m["b"] = matched.spans(m["flight_id"], m["t0"], m["T"])
    return m


def test_plan_has_one_window_of_L_in_every_stretch_that_is_long_enough():
    m = synthetic()
    plan = ew.make_plan(m, Ls=(1000, 4000))
    for L in (1000, 4000):
        s = plan["L"] == L
        rows = plan["row"][s]
        assert rows.tolist() == np.flatnonzero(m["T"] >= L).tolist()  # one each, none for the short ones
        assert (plan["start"][s] >= m["t0"][rows]).all() and (plan["start"][s] + L <= m["t0"][rows] + m["T"][rows]).all()
        assert (plan["start"][s] == np.rint(plan["start"][s])).all()
    assert plan["win_id"].tolist() == list(range(len(plan["L"])))
    assert (plan["flight"] == m["flight_id"][plan["row"]]).all()


def test_plan_is_seeded_and_spreads_the_windows_over_the_stretch():
    m = synthetic()
    a, b = ew.make_plan(m, Ls=(1000,)), ew.make_plan(m, Ls=(1000,))
    assert (a["start"] == b["start"]).all()
    assert (ew.make_plan(m, seed=1, Ls=(1000,))["start"] != a["start"]).any()
    big = {k: np.repeat(v[:1], 4000) for k, v in m.items()}  # one long stretch repeated: the start is uniform over the room (3000 s)
    big["t0"], big["T"] = np.zeros(4000), np.full(4000, 4000.0)
    s = ew.make_plan(big, Ls=(1000,))["start"]
    assert s.min() < 100 and s.max() > 2900 and abs(s.mean() - 1500) < 100


def test_position_is_the_middle_of_the_window_in_the_span_of_its_flight():
    m = synthetic()
    plan = {"row": np.array([0, 1]), "start": np.array([0.0, 3500.0]), "L": np.array([1000, 1000])}  # flight 1 spans 0-10200
    pos = ew.position(plan, m)
    assert pos[0] == pytest.approx(500 / 10200) and pos[1] == pytest.approx(4000 / 10200)


def test_paired_flights_need_a_g_and_an_a_window():
    fl = np.array([1, 1, 2, 3, 3, 4])
    g, a = np.array([1, 0, 1, 0, 0, 0], bool), np.array([0, 1, 0, 1, 1, 1], bool)
    assert ew.paired_flights(fl, g, a).tolist() == [True, True, False, False, False, False]


def test_decile_weights_make_the_a_windows_follow_the_g_positions():
    rng = np.random.default_rng(0)
    pg, pa = rng.beta(2, 5, 3000), rng.uniform(0, 1, 6000)
    w, edges = ew.decile_weights(pg, pa)
    assert len(edges) == ew.DECILES - 1
    share = np.bincount(np.searchsorted(edges, pa, side="right"), weights=w, minlength=ew.DECILES)
    np.testing.assert_allclose(share / share.sum(), np.full(ew.DECILES, 1 / ew.DECILES), atol=0.01)
    w1, _ = ew.decile_weights(pg, pg)  # the same positions: weight 1
    np.testing.assert_allclose(w1, 1.0, atol=0.02)
    w0, _ = ew.decile_weights(np.full(10, 0.5), np.array([0.1, 0.9]))  # an empty decile of A gets weight 0 instead of a division by zero
    assert np.isfinite(w0).all()


def toy_windows(n=400, seed=0):
    """Windows of one L with random sums: (data, meta) for alphas()."""
    rng = np.random.default_rng(seed)
    K = len(sums.LAGS)
    L = 4000
    reach = sums.LAGS <= 0.8 * L
    msd = (sums.LAGS.astype(float) ** 1.4) * rng.uniform(0.5, 2, (n, 1))
    nn = np.where(sums.LAGS <= L, L + 1 - sums.LAGS, 0).astype(np.int32)[None].repeat(n, 0)
    sum2 = np.repeat((msd * nn)[:, None, :], 3, 1) * np.array([1.0, 1.2, 1.5])[None, :, None] * reach
    d = {"flight_id": np.arange(n) // 2, "n": nn, "T": np.full(n, float(L)), "sum2": sum2, "ok": np.ones(n, bool)}
    block = rng.integers(0, 20, n)
    meta = {"pilot": rng.integers(0, 30, n), "block": block, "flight_id": d["flight_id"], "date": np.array([f"2020-01-{b + 1:02d}" for b in block])}  # blocks nest in days (the freeze draws days)
    return d, meta


def test_alphas_of_power_law_windows_is_the_exponent_and_a_constant_weight_changes_nothing():
    d, meta = toy_windows()
    mask = np.ones(len(d["T"]), bool)
    out = ew.alphas(d, meta, {"X": mask})
    a = out["X"][0]
    assert a is not None and a.shape[1] > 10
    np.testing.assert_allclose(a[0, 3:, 0], 0.7, atol=0.02)  # MSD ~ tau^1.4: alpha* = 0.7 (the first lags have a shorter window)
    out_w = ew.alphas(d, meta, {"X": mask}, {"X": np.full(len(mask), 3.7)})
    np.testing.assert_allclose(out_w["X"][0], a, atol=1e-9)


def test_weights_act_as_weights_of_the_windows():
    """Weights 0/1 equal dropping the windows (the same cells), and two windows with weight 1 and 3 equal one window plus three copies... checked as 0/1 and integer replication."""
    d, meta = toy_windows(seed=1)
    n = len(d["T"])
    rng = np.random.default_rng(2)
    d["sum2"] = d["sum2"] * rng.uniform(0.7, 1.4, (n, 1, 1)) ** np.arange(len(sums.LAGS))[None, None, :] / 3  # windows of different shape
    keep = rng.random(n) < 0.5
    a = ew.alphas(d, meta, {"G": np.ones(n, bool), "X": keep}, {"X": np.ones(n)})["X"][0]
    # the same cells, X as the group that only has the kept windows: weight 1 inside, 0 outside
    w = np.where(keep, 1.0, 0.0)
    b = ew.alphas(d, meta, {"G": np.ones(n, bool), "X": np.ones(n, bool)}, {"X": w})["X"][0]
    np.testing.assert_allclose(a[0], b[0], atol=1e-9)
    w2 = np.where(keep, 2.0, 1.0)  # weight 2 = the window twice: compare with the sums added twice in the first-point estimate (row 0, cell weights 1)
    c = ew.alphas(d, meta, {"X": np.ones(n, bool)}, {"X": w2})["X"][0][0, :, 0]
    direct = direct_alpha(d["sum2"][:, 0], d["n"], w2)
    np.testing.assert_allclose(c, direct[:len(c)], atol=1e-9)


def direct_alpha(sum2, n, w):
    """alpha* of the flight object (point estimate) by hand: MSD of each window, chain of the ratios over the windows that reach the next lag (T = 4000 here)."""
    ok = (n > 0) & (4000.0 >= sums.LAGS / aggregate.SUPPORT)
    v = sum2 / np.maximum(n, 1)
    logs = [np.log10((w * v[:, 0] * ok[:, 0]).sum() / ok[:, 0].sum())]
    for k in range(len(sums.LAGS) - 1):
        use = ok[:, k + 1]
        if not use.any():
            break
        logs.append(logs[-1] + np.log10((w * v[:, k + 1] * use).sum() / (w * v[:, k] * use).sum()))
    logs = np.array(logs)
    return 0.5 * aggregate.local_weights(sums.LAGS[:len(logs)]) @ logs


def test_gap_numbers_peak_and_values_at_half_and_0p8_L():
    lags = sums.LAGS[sums.LAGS <= 800]
    v = np.zeros(len(lags))
    v[(lags >= 250) & (lags <= 400)] = [0.01, 0.05, 0.02][:((lags >= 250) & (lags <= 400)).sum()]
    q = {"value": v, "band": [v - 0.01, v + 0.01]}
    g = ew.gap_numbers(lags, q, 1000)
    assert g["peak"]["lag"] == lags[np.argmax(v)] and g["peak"]["value"] == v.max()
    assert g["at_0.8_L"]["lag"] == 710 and g["at_half_L"]["lag"] == 470
    assert g["at_half_L"]["band"] == [pytest.approx(v[list(lags).index(470)] - 0.01), pytest.approx(v[list(lags).index(470)] + 0.01)]
    assert ew.gap_numbers(lags[:2], {"value": v[:2], "band": [v[:2], v[:2]]}, 1000)["peak"] is None  # no lag from PEAK_FROM on


# --- against the cache -----------------------------------------------------------------------------------------------------------------

needs_plan = pytest.mark.skipif(not ew.PLAN.exists(), reason="plan of the equal windows not built")
needs_json = pytest.mark.skipif(not (ew.OUT.exists() and ew.PLAN.exists() and any(ew.EQUAL.glob("chunk_*.npz"))), reason="out/relief80_groups_equal.json not built")


@pytest.fixture(scope="module")
def cache():
    m = ew.read_stretches()
    plan = dict(np.load(ew.PLAN))
    return m, plan


@needs_plan
def test_plan_has_one_window_per_long_enough_stretch_inside_it(cache):
    m, plan = cache
    for L in ew.LS:
        s = plan["L"] == L
        assert plan["row"][s].tolist() == np.flatnonzero(m["T"] >= L).tolist()
    r = plan["row"]
    assert (plan["start"] >= m["t0"][r]).all() and (plan["start"] + plan["L"] <= m["t0"][r] + m["T"][r]).all()
    assert (plan["flight"] == m["flight_id"][r]).all()
    pos = ew.position(plan, m)
    assert ((pos > 0) & (pos < 1)).all()


@pytest.fixture(scope="module")
def result():
    return json.loads(ew.OUT.read_text())


@pytest.fixture(scope="module")
def windows(cache):
    m, plan = cache
    return ew.read_windows(plan), ew.position(plan, m)


@needs_json
def test_json_counts_positions_and_pairing_are_recounted_from_the_plan(cache, result, windows):
    m, plan = cache
    d, pos = windows
    masks = ew.subset_masks(m)
    for L in ew.LS:
        for name, inside in masks.items():
            r = result["results"][str(L)][name]
            s = (plan["L"] == L) & inside[plan["row"]]
            assert r["windows_in_subset"] == s.sum() and r["windows_without_sums"] == (s & ~d["ok"]).sum()
            ok = s & d["ok"]
            P = m["population"][plan["row"]]
            fl = plan["flight"]
            g, a = ok & (P == 2), ok & (P == 1)
            both = np.intersect1d(fl[g], fl[a])
            gp, ap = g & np.isin(fl, both), a & np.isin(fl, both)
            assert r["counts"]["paired"] == {"flights": len(both), "G_windows": gp.sum(), "A_windows": ap.sum()}
            for k, p_ in (("S", 0), ("A", 1), ("G", 2)):
                x = ok & (P == p_)
                assert r["counts"]["all"][k] == {"windows": x.sum(), "flights": np.unique(fl[x]).size}
                assert r["position_median"]["all"][k] == (pytest.approx(np.median(pos[x])) if x.any() else None)
            if gp.any() and ap.any():
                assert r["position_median"]["paired"]["G"] == pytest.approx(np.median(pos[gp]))
                assert r["position_median"]["paired"]["A"] == pytest.approx(np.median(pos[ap]))
                w, edges = ew.decile_weights(pos[gp], pos[ap])
                assert r["position_deciles_G"] == pytest.approx(edges.tolist())
                assert r["paired_a_windows_weight_zero"] == (w == 0).sum()


@needs_json
def test_window_sums_are_those_of_the_plan(cache, windows):
    m, plan = cache
    d, _ = windows
    ok = d["ok"]
    assert (d["T"][ok] == plan["L"][ok]).all() and (d["flight_id"][ok] == plan["flight"][ok]).all()
    assert ok.mean() > 0.95  # a window is lost when it has no glide or the track cannot be cut
    n = d["n"][ok][:, :]
    L = plan["L"][ok][:, None]
    np.testing.assert_array_equal(n, np.where(sums.LAGS[None] <= L, L + 1 - sums.LAGS[None], 0))


@needs_json
def test_json_paired_gap_flight_point_estimate_equals_a_direct_chain(cache, result, windows):
    """alpha* of the flight object, G - A, paired, for high mountains at each L, from the windows by hand (weight 1 per window, no bootstrap)."""
    m, plan = cache
    d, _ = windows
    masks = ew.subset_masks(m)
    for L in ew.LS:
        s = (plan["L"] == L) & masks["high"][plan["row"]] & d["ok"]
        P, fl = m["population"][plan["row"]], plan["flight"]
        both = np.intersect1d(fl[s & (P == 2)], fl[s & (P == 1)])
        out = []
        for p_ in (2, 1):
            x = s & (P == p_) & np.isin(fl, both)
            out.append(direct_alpha_L(d["sum2"][x, 1], d["n"][x], float(L), fl[x]))
        k = min(len(out[0]), len(out[1]))
        mine = result["results"][str(L)]["high"]["gap"]["paired G-A"]["flight"]["series"]
        np.testing.assert_allclose(mine["value"], (out[0][:k] - out[1][:k])[:len(mine["value"])], atol=1e-9)


def direct_alpha_L(sum2, n, L, fl):
    """As direct_alpha for windows of length L, stopping at the first lag with fewer than MIN_FLIGHTS flights."""
    ok = (n > 0) & (L >= sums.LAGS / aggregate.SUPPORT)
    v = sum2 / np.maximum(n, 1)
    logs = [np.log10((v[:, 0] * ok[:, 0]).sum() / ok[:, 0].sum())]
    for k in range(len(sums.LAGS) - 1):
        use = ok[:, k + 1]
        if np.unique(fl[use]).size < aggregate.MIN_FLIGHTS:
            break
        logs.append(logs[-1] + np.log10((v[:, k + 1] * use).sum() / (v[:, k] * use).sum()))
    logs = np.array(logs)
    return 0.5 * aggregate.local_weights(sums.LAGS[:len(logs)]) @ logs


@needs_json
def test_json_gap_is_the_difference_of_the_alphas_and_quotes_are_peak_and_values(result):
    for L, subsets in result["results"].items():
        for name, r in subsets.items():
            for design, pair in (("paired", "paired G-A"), ("all", "all G-A"), ("paired_w", "paired_w G-A")):
                g = r["gap"].get(pair)
                if not g or design not in r["alpha"]:
                    continue
                a = r["alpha"][design]
                for obj in ("flight", "route"):
                    s = g[obj]["series"]
                    K = len(s["lags"])
                    assert s["lags"] == a["G"]["alpha"]["lags"][:K] and K == min(len(a["G"]["alpha"]["lags"]), len(a["A"]["alpha"]["lags"]))
                    np.testing.assert_allclose(s["value"], np.array(a["G"]["alpha"][obj]["value"][:K]) - np.array(a["A"]["alpha"][obj]["value"][:K]), atol=1e-9)
                    lags, v = np.array(s["lags"]), np.array(s["value"])
                    win = (lags >= ew.PEAK_FROM) & (lags <= 0.8 * int(L))
                    if win.any():
                        assert g[obj]["peak"]["value"] == v[win].max()
                    for key, f in (("at_half_L", 0.5), ("at_0.8_L", 0.8)):
                        q = g[obj][key]
                        if q:
                            j = s["lags"].index(q["lag"])
                            assert q["value"] == v[j] and abs(np.log(q["lag"] / (f * int(L)))) <= 0.2
                            assert (q["band"][0] <= v[j] <= q["band"][1]) or np.isnan(v[j])
            g = r["gap"].get("all A-S")
            if g:
                a = r["alpha"]["all"]
                K = len(g["flight"]["series"]["lags"])
                np.testing.assert_allclose(g["flight"]["series"]["value"], np.array(a["A"]["alpha"]["flight"]["value"][:K]) - np.array(a["S"]["alpha"]["flight"]["value"][:K]), atol=1e-9)
