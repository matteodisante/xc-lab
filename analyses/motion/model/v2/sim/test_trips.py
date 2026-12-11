"""Tests of step 2c (`sim/trips.py`): dwell pools and the semi-Markov mean time shares, a straight trip at v on a Const field, the solar-hour mapping, rho and the class of an out-and-back path, the base disc,
and the estimator wrapper recovering a pure hour hazard from synthetic trips. Tests that need the disks skip when they are not mounted."""

import json

import numpy as np
import pytest

from analyses.motion.model.v2.heading import sde_check as sc
from analyses.motion.model.v2.home import home as hm
from analyses.motion.model.v2.sim import trips as T

V = 8.0


VS = 1.85


def P_cq(q):
    """Transition matrix of the old three-state chain: glide -> search with probability q, else climb; stops -> glide; B never entered."""
    return np.array([[0, 1 - q, q, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], float)


def model(**kw):
    M = {"v": V, "v_s": VS, "D": 0.0, "lam": 0.0, "A_n": np.zeros(4), "F": sc.Const(0.5), "a_h": 1.0, "kappa": np.full((2, 4), 2.0), "P": P_cq(0.4),
         "pools": {"glide": np.array([1e9]), "climb": np.array([100.0]), "search": np.array([50.0]), "break": np.array([100.0])}, "kL": np.zeros(24), "kh": None}
    M.update(kw)
    return M


def starts(n, h0=8.0, theta0=0.3, x0=0.0, xb=-3000.0):
    z = np.zeros(n)
    return {"x0": z + x0, "y0": z.copy(), "xb": z + xb, "yb": z.copy(), "theta0": z + theta0, "wx": z.copy(), "wy": z.copy(), "tg": z.copy(), "a_g": z.copy(), "h0": z + h0}


# ------------------------------------------------------------------------------------------------------------ dwells and shares
def test_draw_steps_preserve_the_mean():
    rng = np.random.default_rng(1)
    pool = np.round(np.random.default_rng(2).lognormal(5.0, 0.8, 5000))
    k, d = T.draw_steps(pool, 400000, rng)
    assert k.min() >= 1
    assert k.mean() * T.DT == pytest.approx(pool.mean(), rel=0.01)
    assert d.mean() == pytest.approx(pool.mean(), rel=0.01)


def test_semi_markov_time_shares():
    pools = {k: np.round(np.random.default_rng(i).lognormal(m, 0.7, 3000)) + 20 for i, (k, m) in enumerate((("glide", 5.5), ("climb", 4.8), ("search", 4.2)))}
    pools["break"] = np.array([100.0])
    M = model(pools=pools, P=P_cq(0.4))
    r = T.simulate(starts(300, h0=0.0), M, 5, h_end=30.0)
    share = r["state_time"] / r["state_time"].sum()
    mg, mc, mq = (pools[k].mean() for k in ("glide", "climb", "search"))
    cyc = mg + 0.6 * mc + 0.4 * mq
    assert share[0] == pytest.approx(mg / cyc, abs=0.02)
    assert share[1] == pytest.approx(0.6 * mc / cyc, abs=0.02)
    assert share[2] == pytest.approx(0.4 * mq / cyc, abs=0.02)
    assert share[3] == 0.0


def test_four_state_chain_time_shares():
    """The empirical-style chain (glide -> C/Q, C/Q -> B or G, B -> G, C, Q): time shares are the stationary distribution of P weighted by the mean dwells."""
    P = np.array([[0.0, 0.53, 0.47, 0.0], [0.2, 0.0, 0.2, 0.6], [0.22, 0.22, 0.0, 0.56], [0.62, 0.2, 0.18, 0.0]])
    pools = {"glide": np.array([300.0]), "climb": np.array([150.0]), "search": np.array([80.0]), "break": np.array([200.0])}
    r = T.simulate(starts(400, h0=0.0), model(pools=pools, P=P), 9, h_end=30.0)
    share = r["state_time"] / r["state_time"].sum()
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmax(np.real(w))])
    pi /= pi.sum()
    exp = pi * np.array([300.0, 150.0, 80.0, 200.0])
    assert np.allclose(share, exp / exp.sum(), atol=0.015)


def test_break_moves_at_v_s_with_the_wind():
    st = starts(4, h0=8.0)
    st["wx"], st["wy"] = st["wx"] + 1.0, st["wy"] + 0.5
    P = np.array([[0, 0, 0, 1.0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1.0]])  # glide -> break, then breaks for good
    M = model(P=P, pools={"glide": np.array([100.0]), "climb": np.array([100.0]), "search": np.array([100.0]), "break": np.array([1e9])})
    r = T.simulate(st, M, 6, h_end=9.0)
    # 100 s glide at V along 0.3 rad, then 3500 s at VS along 0.3 rad plus the wind (D = 0, no goal, no lock: theta stays 0.3)
    x_end = V * 100 * np.cos(0.3) + (VS * np.cos(0.3) + 1.0) * 3500
    y_end = V * 100 * np.sin(0.3) + (VS * np.sin(0.3) + 0.5) * 3500
    assert np.allclose(r["xf"], x_end, rtol=1e-9) and np.allclose(r["yf"], y_end, rtol=1e-9)
    assert r["state_time"][3] == pytest.approx(4 * 3500.0)


def test_real_pools_reproduce_their_means():
    f = T.CACHE / "pools.npz"
    if not f.exists():
        pytest.skip("pools not built or disk not mounted")
    z = np.load(f)
    rng = np.random.default_rng(3)
    for k in ("glide", "climb", "search", "break"):
        steps, _ = T.draw_steps(z[k].astype(float), 300000, rng)
        assert steps.mean() * T.DT == pytest.approx(z[k].mean(), rel=0.03)


# ------------------------------------------------------------------------------------------------------------ motion
def test_straight_trip_moves_at_v():
    th0 = 0.3
    r = T.simulate(starts(5, h0=8.0, theta0=th0), model(), 1, h_end=9.0)
    assert np.allclose(r["t_land"], 3600.0) and (r["outcome"] == 2).all()
    k = 10  # sample 10 = 600 s
    assert np.allclose(r["xs"][:, k], 0.0 + V * 600 * np.cos(th0), rtol=1e-6)  # samples are float32
    assert np.allclose(r["ys"][:, k], V * 600 * np.sin(th0), rtol=1e-6)
    assert np.allclose(np.hypot(r["xf"], r["yf"]), V * 3600, rtol=1e-9)
    assert (r["state_time"][1:] == 0).all()


def test_stops_drift_with_the_wind():
    st = starts(3, h0=8.0)
    st["wx"], st["wy"] = st["wx"] + 4.0, st["wy"] - 2.0
    M = model(pools={"glide": np.array([100.0]), "climb": np.array([1e9]), "search": np.array([1e9]), "break": np.array([1.0])}, P=P_cq(0.0))
    r = T.simulate(st, M, 2, h_end=9.0)
    # 100 s of glide (10 steps along 0.3 rad), then a climb that lasts to the end: 3500 s of drift
    x_end = V * 100 * np.cos(0.3) + 4.0 * 3500
    y_end = V * 100 * np.sin(0.3) - 2.0 * 3500
    assert np.allclose(r["xf"], x_end, rtol=1e-9) and np.allclose(r["yf"], y_end, rtol=1e-9)


def test_landing_rate_and_end_of_day():
    M = model(kL=np.full(24, 0.5))
    r = T.simulate(starts(20000, h0=8.0), M, 3, h_end=30.0)
    assert r["t_land"].mean() / 3600 == pytest.approx(1 / 0.5, rel=0.03)
    assert (r["outcome"] == 0).all()
    r2 = T.simulate(starts(10, h0=19.9), model(), 3)
    assert (r2["outcome"] == 2).all() and np.allclose(r2["t_land"], 360.0, atol=T.DT)


def test_home_mode_reaches_the_base_disc():
    st = starts(200, h0=8.0, x0=3000.0, xb=0.0, theta0=0.5)
    M = model(kh=np.full(24, 1e3), kL=np.zeros(24))
    r = T.simulate(st, M, 4, h_end=14.0)
    assert (r["outcome"] == 1).mean() > 0.95
    assert np.nanmax(r["t_sw"]) < 60.0  # the switch is at once
    assert (np.hypot(r["xf"], r["yf"])[r["outcome"] == 1] < T.R0_M).all()


# ------------------------------------------------------------------------------------------------------------ corridor heading (step 2c-ter)
class FakeTraffic:
    """Constant traffic field: axis phi (east), coherence c, gradient of log(rho + 1) (gx, gy per m); the TrafficField interface (.at, .lgrad) of guide.heading_step / position_step, form corridor."""

    def __init__(self, phi=0.0, c=0.9, g=(0.0, 0.0)):
        self.phi, self.c, self.g = phi, c, g

    def at(self, x, y):
        return np.full(np.shape(x), self.phi), np.full(np.shape(x), self.c)

    def lgrad(self, x, y):
        return np.full(np.shape(x), self.g[0]), np.full(np.shape(x), self.g[1])


def corr(T_, u0=0.0, A_T=0.0):
    return {"form": "corridor", "T": T_, "A_T": np.full(4, A_T), "u0": u0, "g_med": 1e-4, "D": 0.0, "lam": 0.0, "sign": 1.0}


def test_corridor_without_noise_lock_or_drift_is_the_straight_trip():
    th0 = 0.3
    r = T.simulate(starts(5, h0=8.0, theta0=th0), model(corr=corr(FakeTraffic())), 1, h_end=9.0)
    assert np.allclose(np.hypot(r["xf"], r["yf"]), V * 3600, rtol=1e-9)
    assert np.allclose(r["ys"][:, 10], V * 600 * np.sin(th0), rtol=1e-6)


def test_corridor_drift_moves_the_position_across_the_axis():
    """Axis east, density gradient north (|g| = g_med, weight 1): the walker moves v dt forward plus u0 v dt north per step; no heading change (lock off)."""
    M = model(corr=corr(FakeTraffic(0.0, 0.9, (0.0, 1e-4)), u0=0.4))
    r = T.simulate(starts(5, h0=8.0, theta0=0.0), M, 1, h_end=9.0)
    assert np.allclose(r["xs"][:, 10], V * 600, rtol=1e-6)
    assert np.allclose(r["ys"][:, 10], 0.4 * V * 600, rtol=1e-6)


def test_corridor_home_mode_reaches_the_base_disc():
    st = starts(200, h0=8.0, x0=3000.0, xb=0.0, theta0=0.5)
    M = model(kh=np.full(24, 1e3), kL=np.zeros(24), corr=corr(FakeTraffic(0.0, 0.9, (0.0, 1e-4)), u0=0.4, A_T=0.05))
    r = T.simulate(st, M, 4, h_end=14.0)
    assert (r["outcome"] == 1).mean() > 0.9


# ------------------------------------------------------------------------------------------------------------ clock, rho, class
def path(x_of_t, t_land, xb=0.0):
    """(ct, cx, cy) of a trip along the x axis, base at xb, x(t) given, samples every 60 s from t = 0, the landing point at t_land."""
    K = int(np.ceil(t_land / 60 - 1e-9))
    xs = np.array([x_of_t(60.0 * k) for k in range(K)])
    return T.trip_path(xs, np.zeros(K), t_land, x_of_t(t_land), 0.0, xb, 0.0)


def test_solar_hour_is_h0_plus_t():
    ct, cx, cy = path(lambda t: 3000.0 + V * t, 3000.0)
    h0 = 10.5
    pp = hm.person_period(0.0, 3000.0, ct, cx, cy, h0 * 3600.0, 0.0)
    assert np.allclose(pp["hour"], h0 + 600.0 * np.arange(5) / 3600)
    assert np.allclose(pp["tau"], 600.0 * np.arange(5))
    assert pp["d"][0] == pytest.approx(3000.0) and pp["d"][1] == pytest.approx(3000.0 + V * 600)
    assert np.isclose(pp["exposure"].sum(), 3000.0)
    meta, (cols, expo, evh, evl) = T.trip_cells(ct, cx, cy, 23.9)  # the clock wraps at 24 h
    hb = np.unique(cols // (hm.NT * hm.ND))
    assert set(hb) <= {23, 0}


def test_rho_and_class_of_out_and_back():
    tf = 2520.0
    out_back = lambda t: 3000.0 + V * t if t <= tf else 3000.0 + V * tf - V * (t - tf)
    ct, cx, cy = path(out_back, 2 * tf)  # out 20 km, back to the departure point (3 km from the base)
    dmax, t_far, chord, rho, cls = T.trip_class(ct, cx, cy)
    assert dmax == pytest.approx(3000.0 + V * tf) and t_far == tf and chord == pytest.approx(3000.0) and rho == pytest.approx(3000.0 / (3000.0 + V * tf)) and cls == 2
    meta, (cols, expo, evh, evl) = T.trip_cells(ct, cx, cy, 9.0)
    assert evh.sum() == 1 and evl.sum() == 0 and meta["event"] == 1 and expo.sum() == pytest.approx(tf)
    # straight out: open, censored at the landing
    ct2, cx2, cy2 = path(lambda t: 3000.0 + V * t, 5000.0)
    meta2, (c2, e2, h2, l2) = T.trip_cells(ct2, cx2, cy2, 9.0)
    assert meta2["cls"] == 0 and h2.sum() == 0 and l2.sum() == 1 and e2.sum() == pytest.approx(5000.0)
    # out 23 km and back to 16 km: rho 0.7, between
    back = lambda t: 3000.0 + V * t if t <= tf else 23000.0 - V * (t - tf) * 0.35
    ct3, cx3, cy3 = path(back, 2 * tf)
    assert T.trip_class(ct3, cx3, cy3)[4] == 1


def test_trip_without_outward_part_is_dropped():
    ct, cx, cy = path(lambda t: 3000.0, 600.0)  # never farther than the departure point
    meta, cells = T.trip_cells(ct, cx, cy, 9.0)
    assert meta["status"] == 3 and cells is None


# ------------------------------------------------------------------------------------------------------------ estimator wrapper
def synthetic_trips(n, seed):
    """Out-and-back trips whose turn hazard depends on the solar hour only: k(h) = 0.05 + 0.9 ((h - 7) / 8)^2 per hour, out at V, back at V to the base, h0 uniform 7-13 h."""
    rng = np.random.default_rng(seed)
    h0 = rng.uniform(7, 13, n)
    kfun = lambda h: 0.05 + 0.9 * ((h - 7) / 8) ** 2
    t = np.zeros(n)
    turned = np.zeros(n, bool)
    t_turn = np.full(n, np.nan)
    for _ in range(600):  # 60 s steps up to 10 h
        t += 60.0
        p = 1 - np.exp(-kfun(h0 + t / 3600) * 60 / 3600)
        new = ~turned & (rng.random(n) < p)
        t_turn[new] = t[new]
        turned |= new
    t_turn[~turned] = 36000.0
    rows = []
    for j in range(n):
        tt = t_turn[j]
        xf = lambda s: 3000.0 + V * s if s <= tt else max(3000.0 + V * tt - V * (s - tt), 0.0)
        t_end = tt + (3000.0 + V * tt) / V
        rows.append((path(xf, t_end), h0[j]))
    return rows, kfun


def test_estimator_recovers_a_pure_hour_hazard():
    rows, kfun = synthetic_trips(6000, 11)
    tr, tc, te, th, tl = [], [], [], [], []
    for j, ((ct, cx, cy), h0) in enumerate(rows):
        meta, cells = T.trip_cells(ct, cx, cy, h0)
        if cells is None:
            continue
        u, e, evh, evl = cells
        tr.append(np.full(len(u), j)), tc.append(u), te.append(e), th.append(evh), tl.append(evl)
    sd = T.SimData(np.concatenate(tr), np.concatenate(tc), np.concatenate(te), np.concatenate(th), np.concatenate(tl), len(rows), n_boot=3)
    maps = {"hour": np.clip(np.arange(24) - 6, 0, 15), "tau": np.minimum(np.arange(20), 9), "d": np.arange(hm.ND)}
    bn = T.FixedBinning(maps)
    res = T.analyse(sd, bn, n_boot=3)
    on, dr = res["joint"]["one_factor_share"], res["joint"]["drop_one_share"]
    assert on["hour"]["value"] > 0.3 and on["hour"]["value"] > 2.5 * max(on["tau"]["value"], on["d"]["value"])
    assert dr["hour"]["value"] > 3 * max(dr["tau"]["value"], dr["d"]["value"])
    hr = np.array(res["joint"]["hr"]["hour"]["value"])
    # merged hour bin k holds fine hour k + 6; true ratio to the reference bin (fine hour 13, centre 13.5; trips turn up to ~ 15 h)
    for fine in (9, 11, 15):
        assert hr[fine - 6] == pytest.approx(kfun(fine + 0.5) / kfun(13.5), rel=0.3)


# ------------------------------------------------------------------------------------------------------------ cached starts
def test_starts_cache():
    f = T.CACHE / "starts.npz"
    if not f.exists():
        pytest.skip("starts not built or disk not mounted")
    st, lam = T.load_starts()
    n = len(st["x0"])
    assert n == json.loads(T.STEP0.read_text())["terrain"]["HM"]["n_flights"]
    assert np.median(np.hypot(st["x0"] - st["xb"], st["y0"] - st["yb"])) == pytest.approx(3000.0, abs=5.0)
    assert (st["h0"] >= 0).all() and (st["h0"] < 24).all() and 0.0 < lam < 0.2
    assert set(np.unique(st["cls_real"])) == {0.0, 1.0, 2.0}


# ------------------------------------------------------------------------------------------------------------ indirect inference of k_h
def identity_sim(kh_true, ref, hours=None):
    """Estimator = identity: HR_sim of a bin is k_h(bin) / k_h(reference bin); events proportional to the sum of k_h."""
    def sim_fn(kh, r):
        return kh / kh[ref], 1000.0 * kh.sum()
    return sim_fn


def test_update_rule_converges_in_one_round_when_the_estimator_is_the_identity():
    h = np.arange(24)
    ref = 13
    kh_true = 0.05 + 0.9 * np.clip((h - 7) / 8.0, 0, 1) ** 2
    err = 0.12 * np.sin(np.pi * (h - 7) / 13.0) * np.where(h >= 7, 1, 0)  # relative misfit of the start, within +- 0.12
    err = err - err[ref]  # the reference bin is the one the ratio is taken to
    kh0 = kh_true * np.exp(err) * 1.3  # also off in scale
    use = np.flatnonzero((h >= 8) & (h <= 19) & (h != ref))
    target = 1000.0 * kh_true.sum()
    sim_fn = identity_sim(kh_true, ref)
    rounds, conv = T.infer_kh(sim_fn, kh0, kh_true / kh_true[ref], np.arange(24), use, target)
    assert conv and len(rounds) == 2  # round 0: misfit 0.12 -> update -> round 1 converged
    assert rounds[0]["max_log_misfit"] > 0.05 > rounds[1]["max_log_misfit"]
    assert rounds[1]["max_log_misfit"] == pytest.approx(0.3 * rounds[0]["max_log_misfit"], rel=0.05)
    assert abs(rounds[1]["event_ratio"] - 1) < 0.03


def test_update_rule_stops_at_once_when_already_on_target():
    h = np.arange(24)
    kh = 0.05 + 0.9 * np.clip((h - 7) / 8.0, 0, 1) ** 2
    rounds, conv = T.infer_kh(identity_sim(kh, 13), kh, kh / kh[13], np.arange(24), np.flatnonzero((h >= 8) & (h <= 19) & (h != 13)), 1000.0 * kh.sum())
    assert conv and len(rounds) == 1
