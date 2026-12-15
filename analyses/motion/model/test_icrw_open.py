"""Tests of icrw_open.py: the pieces of the method on toy inputs (no disk), and every number of out/icrw_open/icrw_open.json against its own source (skipped when the disks or the JSON are absent).

    MOTION_POPULATION=relief80 common/memguard.sh 3 python -m pytest analyses/motion/model/test_icrw_open.py
"""

import json
import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pytest

from analyses.motion.model import estimate as es
from analyses.motion.model import icrw_open as io
from analyses.motion.model import numbers as nb
from analyses.motion.model import simulate as sm

JSON = io.OUT / "icrw_open.json"
needs_s = pytest.mark.skipif(not (io.OUT / "clock_fit.json").exists(), reason="clock_fit run is not there")
needs_run = pytest.mark.skipif(not JSON.exists() or not io.cache_dir().exists() or not io.AIR_C0.exists(), reason="icrw_open run or its disks are not there")


# ------------------------------------------------------------------------------------------------------------ the pieces
def test_wrap():
    assert np.allclose(io.wrap([np.pi + 0.1, -np.pi - 0.1, 0.3]), [-np.pi + 0.1, np.pi - 0.1, 0.3])


def test_route_heading_and_beta():
    t = np.arange(0, 20000.0)
    th = np.radians(30)
    x, y = 10.0 * t * np.cos(th), 10.0 * t * np.sin(th)
    assert abs(io.route_heading(t, x, y) - th) < 1e-6
    assert abs(io.beta_of(t, x, y, (0.0, 1.0)) - (th - np.pi / 2)) < 1e-6  # wind to the north
    assert abs(io.beta_of(t, x, y, (-1.0, 0.0)) - (th - np.pi)) < 1e-6  # 30 - 180 deg, inside (-pi, pi]
    assert np.isnan(io.route_heading(t[:300], x[:300], y[:300]))  # 3 km of route: shorter than 5 km


def test_wind_at_uses_the_simulator_window():
    wx, wy = np.array([1.0, np.nan, 3.0]), np.array([0.0, np.nan, 0.0])
    assert io.wind_at(wx, wy, 10, 0.0, 9.0, 9.0, 10 * 3600 + 5) == (1.0, 0.0)
    assert io.wind_at(wx, wy, 10, 0.0, 9.0, 8.0, 11 * 3600 + 5) == (9.0, 8.0)  # window without an estimate: fallback
    assert io.wind_at(wx, wy, 10, 100.0, 9.0, 8.0, 12 * 3600 - 50) == (3.0, 0.0)  # file clock = t + shift
    assert io.wind_at(wx, wy, 10, 0.0, 9.0, 8.0, 99 * 3600) == (9.0, 8.0)


def test_simulate_phi0_sets_the_initial_course_and_keeps_the_default():
    P = np.zeros(17)
    P[sm.VBAR], P[sm.KAPPA], P[sm.ELL_D], P[sm.ELL_PHI] = 10.0, 5.0, 800.0, 1e18
    P[sm.X_END], P[sm.S_END], P[sm.TAIL_P], P[sm.T_H] = 1e4, 0.5, 1e4, -1.0
    flags = np.zeros(6, np.bool_)
    legx, legS, z = np.array([0.0, 1e4]), np.array([1.0, 0.5]), np.zeros(1)
    args = (7, 600.0, 100.0, P, flags, legx, legS, z, z, 0, 0.0, 0.0, 0.0)
    x, y, _, n = sm.simulate_phi0(*args, 1.0)
    assert abs(np.arctan2(y[n], x[n]) - 1.0) < 1e-9  # ballistic, no bend: straight along phi0 (stub then steps)
    a = sm.simulate(*args)
    b = sm.simulate_phi0(*args, np.nan)
    assert all(np.array_equal(u, v) for u, v in zip(a, b))  # NaN: the old behaviour
    # the stream does not depend on phi0: with bend, the detour noise is the same with another phi0 (up to the rotation)
    flags2 = flags.copy()
    flags2[sm.BEND] = True
    r1 = sm.simulate_phi0(7, 600.0, 100.0, P, flags2, legx, legS, z, z, 0, 0.0, 0.0, 0.0, 0.0)
    r2 = sm.simulate_phi0(7, 600.0, 100.0, P, flags2, legx, legS, z, z, 0, 0.0, 0.0, 0.0, 1.0)
    d1 = np.hypot(r1[0][-1], r1[1][-1])
    d2 = np.hypot(r2[0][-1], r2[1][-1])
    assert abs(d1 - d2) < 1e-6  # same path, rotated


def test_draw_beta_pools():
    pools = {(0, -1): np.array([0.1, 0.2, 0.3]), (0, 1): np.arange(40) * 0.01, (0, 2): np.array([5.0])}
    assert io.draw_beta(pools, 0, 1, True, 5) in pools[(0, 1)]
    assert io.draw_beta(pools, 0, 2, True, 5) in pools[(0, -1)]  # pool under POOL_MIN: the terrain
    assert io.draw_beta(pools, 0, 1, False, 5) in pools[(0, -1)]  # no wind estimate: the terrain
    assert io.draw_beta(pools, 0, 1, True, 5) == io.draw_beta(pools, 0, 1, True, 5)  # seeded by the flight


def test_air_pieces_remove_a_constant_wind():
    w = (2.0, -1.0)
    t0s = [100.0, 400.0]
    plist = []
    for t0 in t0s:
        tt = t0 + np.arange(120)
        plist.append({"t0": t0, "xy": np.column_stack([5.0 * tt + w[0] * tt, w[1] * tt]), "glide": np.ones(120, bool)})
    out = io.air_pieces(plist, 100.0, {k: w for k in range(5)}, w, 0.0)
    for p in out:
        step = np.diff(p, axis=0)
        assert np.allclose(step, [5.0, 0.0], atol=1e-9)


def test_pools_and_beta_table_counts():
    import pandas as pd

    fl = pd.DataFrame({"has_air": [True, True, False, True], "beta": [0.1, 0.2, 0.3, np.nan]})
    pools = io.beta_pools(fl, np.array([0, 0, 0, 0]), np.array([1, 1, 1, 1]))
    assert list(pools[(0, 1)]) == [0.1, 0.2] and list(pools[(0, -1)]) == [0.1, 0.2] and len(pools[(1, -1)]) == 0


def toy_pieces(rng, n_fl, steps=2400):
    """n_fl random walks with persistence, as piece sums."""
    fid, nn, s2, T = [], [], [], []
    for f in range(n_fl):
        th = np.cumsum(rng.normal(0, 0.05, steps))
        xy = np.column_stack([np.cumsum(8 * np.cos(th)), np.cumsum(8 * np.sin(th))])
        r = es.piece_sum2(xy, np.ones(steps, bool))
        fid.append(f)
        nn.append(r[0])
        s2.append(r[1])
        T.append(r[2])
    return {"fid": np.array(fid), "n": np.array(nn), "s2": np.array(s2), "T": np.array(T)}


def test_alpha_rows_equals_the_ladder_estimator_and_the_band_covers_it():
    rng = np.random.default_rng(3)
    P = toy_pieces(rng, 130)
    acc = es.Acc()
    acc.pieces = [(0, (P["n"][i], P["s2"][i], P["T"][i])) for i in range(len(P["fid"]))]
    acc.close()
    lags, a = es.alpha_series(acc.M, acc.F, [0])
    W = rng.multinomial(130, np.full(130, 1 / 130), size=50).astype(np.float32)
    L, al, _ = io.alpha_rows(P, np.arange(130), W, 130, 100)
    assert np.allclose(al[0, :len(a["flight"])], a["flight"][:al.shape[1]], atol=1e-9)
    c = io.curve(P, P["fid"], W, {int(f): i for i, f in enumerate(P["fid"])}, 100)
    assert c["lags"][:5] == [10, 20, 30, 40, 50] and 0.3 < c["alpha"][5] <= 1.05
    j = 10
    assert c["lo"][j] <= c["alpha"][j] <= c["hi"][j]


def test_curve_refuses_a_small_cell():
    rng = np.random.default_rng(1)
    P = toy_pieces(rng, 12, 800)
    assert io.curve(P, P["fid"], np.ones((5, 12), np.float32), {i: i for i in range(12)}, 30) is None


def test_inside():
    d = {"at_lag": {"lo": 0.8, "hi": 0.9}}
    assert io.inside({"at_lag": {"value": 0.85}}, d) is True and io.inside({"at_lag": {"value": 0.95}}, d) is False and io.inside(None, d) is None


# ------------------------------------------------------------------------------------------------------------ the numbers of the JSON
@pytest.fixture(scope="module")
def res():
    return json.loads(JSON.read_text())


@pytest.fixture(scope="module")
def cached():
    """Recomputed from the caches: flights, data pieces, sim pieces, flight vectors, the table of the cells."""
    io.setup()
    cache = io.cache_dir()
    fl_d, pc = io.read_data(cache)
    flights, pieces, Vs = io.read_sim(cache)
    fl = io.G["fl"][io.G["fl"]["flight_id"].isin(fl_d["fid"])].reset_index(drop=True)
    return dict(fl_d=fl_d, pc=pc, flights=flights, pieces=pieces, Vs=Vs, fl=fl)


def alpha_point(P, fids, min_flights):
    """Point alpha*(LAG) of the pieces of the flights `fids` by the aggregator, independently of `curve`."""
    sel = np.isin(P["fid"], fids)
    acc = es.Acc()
    acc.pieces = [(0, (P["n"][i], P["s2"][i], P["T"][i])) for i in np.flatnonzero(sel)]
    acc.close()
    from analyses.motion.decomposition import aggregate as agg

    R = acc.M[[0]]
    fl = np.array([np.unique(P["fid"][sel][(P["n"][sel] > 0)[:, j] & (P["T"][sel] >= es.LAGS[j] / agg.SUPPORT)]).size for j in range(io.K)])
    logs = agg.chain(R, fl, min_flights, io.NOBJ)
    al = agg.alpha_of(logs)[0, :, 0]
    return float(al[io.J_LAG])


@needs_run
@pytest.mark.parametrize("code", io.TERR)
def test_ground_data_matches_the_frozen_macros(res, code):
    v = res["terrains"][code]["all"]["g"]["data"]["at_lag"]
    m, lo, hi = nb.band(f"AlphaOpenNineThreeFiveZero{code}")
    assert lo <= v["value"] <= hi, (code, v, m, lo, hi)
    assert abs(v["value"] - m) < 0.01


@needs_run
@pytest.mark.parametrize("code", io.TERR)
def test_alpha_values_of_the_json_recompute_from_the_caches(res, cached, code):
    t = io.TERR.index(code)
    fl, pc, pieces = cached["fl"], cached["pc"], cached["pieces"]
    base = fl["flight_id"].to_numpy()[fl["ti"].to_numpy() == t]
    own = fl["flight_id"].to_numpy()[(fl["ti"].to_numpy() == t) & fl["own"].to_numpy() & np.isin(fl["flight_id"], cached["fl_d"]["fid"][cached["fl_d"]["has_air"]])]
    T = res["terrains"][code]["all"]
    assert T["g"]["data"]["at_lag"]["value"] == pytest.approx(alpha_point(pc["g"], base, io.MIN_FLIGHTS), abs=1e-9)
    assert T["a"]["data"]["at_lag"]["value"] == pytest.approx(alpha_point(pc["a"], own, io.MIN_FLIGHTS), abs=1e-9)
    for r, key, fr, ids in (("A0", "A0", "g", base), ("A1", "A1", "g", base), ("B", "B", "a", own), ("A1s", "A1s", "g", base), ("Bs", "Bs", "a", own)):
        op = cached["flights"][r]
        op = op["fid"][op["cls"] == 0]
        want = alpha_point(pieces[r], np.intersect1d(op, ids), io.MIN_FLIGHTS)
        assert T[fr][key]["at_lag"]["value"] == pytest.approx(want, abs=1e-9), (code, r)


@needs_run
def test_wind_class_cells_recompute_and_have_enough_flights(res, cached):
    fl = cached["fl"]
    hit = 0
    for code in io.TERR:
        t = io.TERR.index(code)
        for name, cell in res["terrains"][code]["wind"].items():
            c = io.WIND_NAMES.index(name)
            ids = fl["flight_id"].to_numpy()[(fl["ti"].to_numpy() == t) & fl["own"].to_numpy() & (fl["wcls"].to_numpy() == c)]
            ids = np.intersect1d(ids, cached["fl_d"]["fid"][cached["fl_d"]["has_air"]])
            assert cell["flights_with_wind"] == len(ids) >= io.MIN_FLIGHTS_WIND
            if cell["a"]["data"] and cell["a"]["data"]["at_lag"]:
                assert cell["a"]["data"]["at_lag"]["value"] == pytest.approx(alpha_point(cached["pc"]["a"], ids, io.MIN_FLIGHTS_WIND), abs=1e-9)
                hit += 1
    assert hit >= 3


@needs_run
def test_pass_flags_follow_the_bands(res):
    for code in io.TERR:
        T = res["terrains"][code]["all"]
        for key, (fr, m) in {"g_A1": ("g", "A1"), "g_A0": ("g", "A0"), "a_B": ("a", "B"), "g_A1s": ("g", "A1s"), "a_Bs": ("a", "Bs")}.items():
            v, d = T[fr][m]["at_lag"], T[fr]["data"]["at_lag"]
            assert T["pass"][key] == bool(d["lo"] <= v["value"] <= d["hi"])
        assert T["g"]["data"]["at_lag"]["lo"] <= T["g"]["data"]["at_lag"]["value"] <= T["g"]["data"]["at_lag"]["hi"]
        assert T["a"]["data"]["at_lag"]["lo"] <= T["a"]["data"]["at_lag"]["value"] <= T["a"]["data"]["at_lag"]["hi"]


@needs_run
def test_beta_table_recomputes(res, cached):
    d = cached["fl_d"].merge(cached["fl"][["flight_id", "ti", "wcls"]], left_on="fid", right_on="flight_id")
    d = d[d["has_air"] & np.isfinite(d["beta"])]
    for code in io.TERR:
        t = io.TERR.index(code)
        b = res["terrains"][code]["beta"]
        x = d[d["ti"] == t]
        assert b["all"]["n"] == len(x)
        assert b["all"]["median_abs_deg"] == pytest.approx(float(np.degrees(np.abs(x["beta"])).median()), abs=1e-9)
        for c, name in enumerate(io.WIND_NAMES):
            y = x[x["wcls"] == c]
            assert b[name]["n"] == len(y)
            if len(y):
                assert b[name]["median_abs_deg"] == pytest.approx(float(np.degrees(np.abs(y["beta"])).median()), abs=1e-9)
        assert np.all(np.abs(x["beta"]) <= np.pi + 1e-12)


@needs_run
def test_beta_is_the_air_heading_minus_the_wind_on_a_real_flight(cached):
    """One real flight read again: beta recomputed with the pieces of this module equals the stored one."""
    import pandas as pd
    from analyses.motion.decomposition import run_objects as ro

    fl_d = cached["fl_d"]
    ok = fl_d[fl_d["has_air"] & np.isfinite(fl_d["beta"])]
    f = int(ok["fid"].iloc[7])
    row = io.G["table"][io.G["table"]["flight_id"] == f]
    i = io.G["popidx"][f]
    wins, fb, sh = io.pack_to_wins(io.G["pop"]["wind"][i])
    rec = io.flight_record(next(row.itertuples()), ro.read_runs(row).get(f, pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])), wins, fb, sh)
    assert rec["beta"] == pytest.approx(float(ok["beta"].iloc[7]), abs=1e-9)


@needs_run
@pytest.mark.parametrize("code", io.TERR)
def test_C_of_u(res, cached, code):
    t = io.TERR.index(code)
    C = res["C_u"][code]
    src = json.loads(io.AIR_C0.read_text())["cells"]
    name = ("lowland", "low mountains", "high mountains")[t]
    for lab, fr in (("data_g", "g"), ("data_a", "a")):
        c = src[f"{name}|open|{fr}"]
        assert C[lab]["flights"] == c["flights"]
        assert C[lab]["at_km"]["10"] == pytest.approx(float(np.interp(1e4, c["u_m"], c["C_all"])), abs=1e-12)
        assert abs(C[lab]["at_km"]["10"] - c["C_all_at_km"]["10"]) < 0.02  # air_c0's own reading of 10 km
        assert abs(C[lab]["at_km"]["3"] - c["C_all_at_km"]["3"]) < 0.02
    for lab, ri in (("A1_g", "A1"), ("B_a", "B"), ("A1s_g", "A1s"), ("Bs_a", "Bs")):
        s = io.heading_summary(cached["Vs"][ri][t, 1, 0])
        assert C[lab]["at_km"]["10"] == pytest.approx(io.c_at(np.array(s[0]), np.array(s[1], float), 10), abs=1e-12)
        assert C[lab]["flights"] == s[2]
        assert -1 <= C[lab]["at_km"]["10"] <= 1
    # the simulated flights are the real open flights with a wind estimate; those the model classes open are a share of them (the open share of the model is in sim_open_share)
    assert 0.7 < C["A1_g"]["flights"] / C["data_g"]["flights"] <= 1.0


@needs_run
@pytest.mark.parametrize("code", io.TERR)
def test_short_lag_values_recompute(res, cached, code):
    """alpha* at the lag nearest 500 s (data, A1, A1s, B, Bs) from the caches."""
    t = io.TERR.index(code)
    fl, pc, pieces = cached["fl"], cached["pc"], cached["pieces"]
    base = fl["flight_id"].to_numpy()[fl["ti"].to_numpy() == t]
    own = np.intersect1d(base, cached["fl_d"]["fid"][cached["fl_d"]["has_air"]])
    T = res["terrains"][code]["all"]
    assert T["g"]["data"]["at_short"]["lag_s"] == int(io.es.LAGS[io.J_SHORT])
    from analyses.motion.decomposition import aggregate as agg

    def at(P, ids):
        sel = np.isin(P["fid"], ids)
        acc = io.es.Acc()
        acc.pieces = [(0, (P["n"][i], P["s2"][i], P["T"][i])) for i in np.flatnonzero(sel)]
        acc.close()
        fl_ = np.array([np.unique(P["fid"][sel][(P["n"][sel] > 0)[:, j] & (P["T"][sel] >= io.es.LAGS[j] / agg.SUPPORT)]).size for j in range(io.K)])
        al = agg.alpha_of(agg.chain(acc.M[[0]], fl_, io.MIN_FLIGHTS, io.NOBJ))[0, :, 0]
        return float(al[io.J_SHORT])

    assert T["g"]["data"]["at_short"]["value"] == pytest.approx(at(pc["g"], base), abs=1e-9)
    assert T["a"]["data"]["at_short"]["value"] == pytest.approx(at(pc["a"], own), abs=1e-9)
    for r, fr, ids in (("A1", "g", base), ("A1s", "g", base), ("B", "a", own), ("Bs", "a", own)):
        op = cached["flights"][r]
        op = np.intersect1d(op["fid"][op["cls"] == 0], ids)
        assert T[fr][r]["at_short"]["value"] == pytest.approx(at(pieces[r], op), abs=1e-9), (code, r)


# ------------------------------------------------------------------------------------------------------------ C1 and C2: toy pieces
def test_ratio_band_and_inside_short():
    rng = np.random.default_rng(0)
    r = io.ratio_band([1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 2.0, 2.0], rng, 100)
    assert r["value"] == pytest.approx(10.0 / 8.0) and r["lo"] <= r["value"] <= r["hi"] and r["flights"] == 4
    assert io.ratio_band([], [], rng, 10) is None
    band = {"at_short": {"lo": 0.8, "hi": 0.9}}
    assert io.inside_short({"at_short": {"value": 0.85}}, band) is True and io.inside_short({"at_short": {"value": 0.95}}, band) is False and io.inside_short(None, band) is None


def test_rung_flags_of_the_c_rungs():
    f = io.rung_flags()
    assert f["C1"][sm.WIND] and f["C2"][sm.WIND] and not f["C1a"][sm.WIND] and not f["C2a"][sm.WIND]
    assert all(f[r][sm.CLOCK] and f[r][sm.REV] and f[r][sm.PAIRED] and not f[r][sm.HOME] for r in io.RUNGS_C)


# ------------------------------------------------------------------------------------------------------------ C1 and C2: the numbers of the JSON
needs_c = pytest.mark.skipif(not JSON.exists() or not (io.OUT / "calibration_c_LL.json").exists() or not io.cache_dir().exists() or not (io.cache_dir() / "sim_c").exists(), reason="C1/C2 run is not there")


def cohort(cached, code, rung, own=False, only_open=False):
    f = cached["flights"][rung]
    info = cached["fl"].set_index("flight_id")
    d = f[f["fid"].map(info["ti"]) == io.TERR.index(code)]
    d = d[d["cls"] == 0] if only_open else d
    return d[d["fid"].map(info["own"]).astype(bool)] if own else d


@needs_c
@pytest.mark.parametrize("code", io.TERR)
def test_turnback_rates_recompute(res, cached, code):
    T = res["terrains"][code]["rates"]
    M = nb.macros()
    assert T["ground"]["data"]["value"] == M[f"RateTbOpen{code}"] and T["air"]["data"]["value"] == M[f"AirLegRateAir{code}"]
    for fr, rungs in io.RATE_RUNGS.items():
        for r in rungs:
            for suffix, oo in (("", False), ("_simopen", True)):
                d = cohort(cached, code, r, own=fr == "air", only_open=oo)
                v = d["n_after"].sum() / (d["L_after"].sum() / 1e5)
                got = T[fr][r + suffix]
                assert got["value"] == pytest.approx(v, rel=1e-12) and got["flights"] == len(d) and got["lo"] <= v <= got["hi"], (code, r, suffix)
                assert 0.0 < v < 20.0


@needs_c
@pytest.mark.parametrize("code", io.TERR)
def test_turnback_angle_histograms(res, cached, code):
    A = res["terrains"][code]["tb_angle"]
    assert A["edges_deg"] == io.ANG_EDGES.tolist()
    for sel in ("all", "open"):
        D = A["data"][sel]
        assert sum(D["hist_share"]) == pytest.approx(1.0) and 120 < D["mean_abs_deg"]["value"] < 180 and D["share_within_10deg_of_180"] == D["hist_share"][-1]
    for r in io.RATE_RUNGS["ground"]:
        d = cohort(cached, code, r)
        h = np.array([d[f"ang{j}"].sum() for j in range(6)])
        n = d["ang7"].sum()
        assert n == d["n_after"].sum() and h.sum() == n  # every detected turn-back after the departure is in a bin of 120-180
        got = A[r]
        assert [x["value"] for x in got["hist_share"]] == pytest.approx((h / n).tolist(), rel=1e-12) and sum(x["value"] for x in got["hist_share"]) == pytest.approx(1.0)
        assert got["mean_abs_deg"]["value"] == pytest.approx(d["ang6"].sum() / n, rel=1e-12) and 120.0 < got["mean_abs_deg"]["value"] < 180.0
        assert got["share_within_10deg_of_180"]["value"] == pytest.approx(h[-1] / n, rel=1e-12)


@needs_c
@pytest.mark.parametrize("code", io.TERR)
def test_air_diag_recompute(res, cached, code):
    D = res["terrains"][code]["air_diag"]
    info = cached["fl"].set_index("flight_id")
    for name in ("all",) + io.WIND_NAMES:
        for r in io.RATE_RUNGS["air"]:
            d = cohort(cached, code, r, own=True)
            d = d[d["g_time"].notna()]
            if name != "all":
                d = d[d["fid"].map(info["wcls"]) == io.WIND_NAMES.index(name)]
            got = D[name][r]["glide_cos"]
            assert got["value"] == pytest.approx(d["g_sum"].sum() / d["g_time"].sum(), rel=1e-12) and -1 <= got["value"] <= 1 and got["flights"] == len(d)
            tb = D[name][r]["tb_share_in_break"]
            assert tb["value"] == pytest.approx(d["tb_break"].sum() / d["tb_n"].sum(), rel=1e-12) and 0 <= tb["value"] <= 1
    # the data numbers are those of diag_air.json
    dj = json.loads((io.OUT / "diag_air.json").read_text())["terrains"][code]
    assert D["all"]["data"]["glide_cos"] == dj["all"]["data"]["glide_cos_downwind_timeweighted"]["value"]


@needs_c
def test_calibrated_parameters_are_those_of_the_calibration_files(res):
    for code in io.TERR:
        for r in ("C1", "C2"):
            f = json.loads((io.OUT / io.CAL_FILE.format(code)).read_text())[r]
            assert res["calibration_c"][code][r]["params"] == f["params"]
            p = f["params"]
            assert len(p["l_w_m"]) == 4 and p["haz"] > 0 and 0.2 <= p["kappa"] <= 200
            # residuals stored are model minus input
            i = f["inputs"]
            assert np.allclose(np.array(i["C0_at_km"]["model"]) - np.array(i["C0_at_km"]["target"]), i["C0_at_km"]["residual"])
            assert i["air_turnback_rate_per_100km"]["residual_relative"] == pytest.approx(i["air_turnback_rate_per_100km"]["model"] / i["air_turnback_rate_per_100km"]["target"] - 1.0)


@needs_c
def test_c_params_use_the_calibration_and_the_class_of_the_flight(cached):
    io.ld.load_inputs()
    io.G["cal_c"] = io.load_cal_c()
    io.G["jtab"] = {c: io.jump_table(c) for c in io.TERR}
    pop = io.G["pop"]
    for ti, code in enumerate(io.TERR):
        i = int(np.flatnonzero((pop["ti"] == ti) & pop["own"] & (pop["wcls"] == 2))[0])
        for r in io.RUNGS_C:
            P, jt = io.c_params(r, ti, i)
            q = io.G["cal_c"][code][r[:2]]
            assert len(P) == 21 and P[sm.KAPPA] == q["kappa"] and P[sm.HAZ] == q["haz"] and P[sm.L_W] == q["l_w_m"][2] and P[sm.JUMP_RESET] == 1.0 and P[sm.T_H] == -1.0
            assert (jt.shape[1] > 1) == (r[:2] == "C2")
        assert io.wind_class_of(i) == 2


@needs_c
@pytest.mark.parametrize("code", io.TERR)
def test_c_rungs_in_the_json(res, cached, code):
    T = res["terrains"][code]["all"]
    for fr, rungs in (("g", ("A1s", "C1", "C2")), ("a", ("Bs", "C1a", "C2a"))):
        for r in rungs:
            c = T[fr][r]
            assert c and 0.4 < c["at_lag"]["value"] < 1.0 and 0.4 < c["at_short"]["value"] < 1.0
            d = T[fr]["data"]
            assert T["pass"][f"{fr}_{r}"] == bool(d["at_lag"]["lo"] <= c["at_lag"]["value"] <= d["at_lag"]["hi"])
            assert T["pass_short"][f"{fr}_{r}"] == bool(d["at_short"]["lo"] <= c["at_short"]["value"] <= d["at_short"]["hi"])
    # open shares as for A1s / Bs
    assert all(0.5 < T["sim_open_share"][r] <= 1.0 for r in ("C1", "C2", "C1a", "C2a"))
    C = res["C_u"][code]
    for lab in ("C1_g", "C1a_a", "C2_g", "C2a_a"):
        assert C[lab]["at_km"]["10"] is not None and -1 <= C[lab]["at_km"]["10"] <= 1
