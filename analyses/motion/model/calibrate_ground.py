"""Calibration of the ground-frame simulator (phase C), input to input: no test observable of the ladder enters.

Three steps per terrain, each on a random sample of the real flights (their duration, departure time, return time and terrain), seeds fixed per flight so that the objectives are smooth. The
simulated outward routes are read by the code that reads the data (`outward.outward_features`: coarse route, detector, cut at the departure and the farthest point).
 1. kappa, l_d, eps (Nelder-Mead on logs): heading memory C_0 of the outward route at 1 and 2 km, mean cosine of the detected turn-backs (targets C0_1KM, C0_2KM, MEAN_COS of `outward_legs.json`).
    The course does not wander (l_phi = inf): the ground route has no drift term, the wobble is the detour.
 2. the TRUE reversal hazard: the data survival with its hazard multiplied bin by bin by `ratio`, iterated (blocks of three bins, damped) until the DETECTED simulated S(l) of the outward part
    equals the data S(l): the wobble that the detector reads as turn-backs is not counted twice.
 3. kappa_h, the stiffness of the detour on the way home: the simulated homing flights (every flight homes) have the measured mean cosine between the step and the bearing to the take-off.
Open-only variant (`--group open`): the same on the open flights (the simulated flights that do not home and stay open) against the open-flight inputs.

    XC_FREEZE=1 common/memguard.sh 3 python -m analyses.motion.model.calibrate_ground [--group all]
"""

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize

from analyses.motion import freeze as fz
from analyses.motion.model import inputs_ground as ig
from analyses.motion.model import numbers as nb
from analyses.motion.model import outward as ou
from analyses.motion.model import simulate as sm
from analyses.motion.paper import departure as dp
from analyses.motion.paper import referee_tails as rtl
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import relief80_legs as rl

HERE = Path(__file__).parent
OUT = HERE / "out" / ("freeze" if fz.FREEZE else "")
SHARED = Path("/Volumes/SSD_DATA/xc-lab/motion/model/freeze")
SEED0 = 20261211
B, R, H, C = sm.BEND, sm.REV, sm.HOME, sm.CLOCK
FLAGS_OUT = np.zeros(6, np.bool_)
FLAGS_OUT[[B, R, C]] = True
FLAGS_HOME = np.zeros(6, np.bool_)
FLAGS_HOME[[B, R, H, C]] = True
# the numbers the three steps are fitted to (declared before the run; none of them is a test observable)
CALIBRATION_TARGETS = ("C_0 of the outward route at 1 km and 2 km", "mean cosine of the detected outward turn-backs", "detected outward leg survival S(l) (hazard ratio per bin)",
                       "mean cosine of the way home (step against the bearing to the take-off)")
TOL = {"c0": 0.02, "cos": 0.02}
N_SHAPE, N_HAZ, N_HOME = 700, 5000, 900
N_ITER = 5
BLOCK = 3
START = (4.0, 3000.0, 0.35)
LO, HI = np.log([0.3, 300.0, 0.02]), np.log([300.0, 1e6, 1.0])
G = {}


def light_population():
    """dict of arrays over the flights with a departure and a duration beyond it: fid, ti (terrain index), T, t_dep."""
    fl = rc.load_flights(with_profile90=False)[["flight_id", "profile_80"]]
    d = pd.read_parquet(dp.TABLE, columns=["flight_id", "t_dep", "duration"])
    assert (d["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    ti = fl["profile_80"].map({"lowland": 0, "low mountains": 1, "high mountains": 2}).to_numpy()
    ok = d["t_dep"].notna().to_numpy() & (d["duration"].to_numpy() > d["t_dep"].fillna(0).to_numpy() + 120) & np.isfinite(ti.astype(float))
    return {"fid": fl["flight_id"].to_numpy()[ok].astype(int), "ti": ti[ok].astype(int), "T": d["duration"].to_numpy(float)[ok], "t_dep": d["t_dep"].to_numpy(float)[ok]}


def home_draw(t, fid, T):
    """(homes, t_h) of a flight: the draws of `ladder.work` (same stream): homes with probability q_T, at eta * T, eta from the return-time law."""
    u1, u2 = np.random.default_rng(np.random.SeedSequence([SEED0, 99, fid])).random(2)
    return bool(u1 < t["q_T"]), float(np.interp(u2, np.linspace(0, 1, 101), t["eta_q"])) * T


def simulate_one(t, fl, fid, T, t_dep, stream, homes_at=None):
    """Simulate a flight with the table of terrain inputs t; homes_at: None (no homing) or the homing time."""
    P = t["P"].copy()
    P[sm.T_H] = -1.0 if homes_at is None else homes_at
    seed = int(np.random.SeedSequence([SEED0, stream, fid]).generate_state(1)[0])
    return sm.simulate(seed, T, t_dep, P, fl, t["legx"], t["legS"], np.zeros(1), np.zeros(1), 0, 0.0, 0.0, 0.0)


def outward_sums(code, cal_c, idx, group="all", want_V=True):
    """Sums over the simulated outward parts of the sample idx: dict(V, E, C, n_tb, km, flights)."""
    t = ig.terrain_inputs_ground(group, {code: cal_c}, codes=(code,))[code]
    pop = G["pop"]
    V, E, Cc = np.zeros(rl.NFEAT), np.zeros(ou.NB), np.zeros(ou.NB)
    n_tb, km, nf = 0, 0.0, 0
    for i in idx:
        fid, T, t_dep = int(pop["fid"][i]), float(pop["T"][i]), float(pop["t_dep"][i])
        homes, t_h = home_draw(t, fid, T)
        if group == "open" and homes:
            continue
        T_out = t_h if (homes and group == "all") else T
        x, y, _, n = simulate_one(t, FLAGS_OUT, fid, T_out, t_dep, 78)
        cs, cx, cy, tbs, tba, s_dep = ou.sim_route(x, y, n, t_dep)
        if s_dep is None:
            continue
        if group == "open":
            d = np.hypot(cx - cx[0], cy - cy[0])
            if min(d[-1] / d.max(), 1.0) <= 0.8:
                continue
        f = ou.outward_features(cs, cx, cy, tbs, tba, s_dep)
        if f is None:
            continue
        e, c = ou.leg_hist(f["L_out"], f["tb_rel"])
        E += e
        Cc += c
        n_tb += len(f["tb_rel"])
        km += f["L_out"] / 1e3
        nf += 1
        if want_V and f["V"] is not None:
            V += f["V"]
    return {"V": V, "E": E, "C": Cc, "n_tb": n_tb, "km": km, "flights": nf}


def c0_cos(V):
    """(C_0 at 1 km, at 2 km, mean cosine of the detected turn-backs) of summed feature vectors, as `outward.summary`."""
    rl._STATE["minf"] = 10
    s = rl.safe(rl.decomp_summary, np.vstack([V, V, V]), True)
    if s is None:
        return np.array([np.nan, np.nan]), np.nan
    return np.interp([1e3, 2e3], s["u_m"], s["curves"]["C_0"]["value"]), s["m"]["value"]


def course_targets(code, group):
    c = nb.frozen("outward_legs.json")["cells"][f"{ig.LONG[code]}/{group}"]["C_0"]
    return np.array([c["at_km"]["1"], c["at_km"]["2"]]), c["mean_cos_turnback"]


def fit_course(code, group, idx):
    want = course_targets(code, group)
    ratio = np.ones(ou.NB)

    def obj(theta):
        k, ld_, eps = np.exp(np.clip(theta, LO, HI))
        s = outward_sums(code, {"kappa": k, "ell_d_m": ld_, "eps_scale_rad": eps, "kappa_h": 0.0, "ratio": ratio}, idx, group)
        c0, m = c0_cos(s["V"])
        if not np.all(np.isfinite(c0)) or not np.isfinite(m):
            return 1e3
        return float(np.sum(((c0 - want[0]) / TOL["c0"]) ** 2) + ((m - want[1]) / TOL["cos"]) ** 2)

    th0 = np.log(START)
    r = minimize(obj, th0, method="Nelder-Mead", options={"maxiter": 70, "xatol": 0.03, "fatol": 0.05, "initial_simplex": th0 + np.vstack([np.zeros(3), np.eye(3) * 0.6])})
    k, ld_, eps = np.exp(np.clip(r.x, LO, HI))
    return {"kappa": float(k), "ell_d_m": float(ld_), "eps_scale_rad": float(eps)}, {"objective": float(r.fun), "evaluations": int(r.nfev), "target_C_0_1_2km": want[0].tolist(), "target_mean_cos": float(want[1])}


def hazards(E, C):
    S, at = rtl.km(E, C)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(at > 0, E / at, 0.0)
    return h, at, S


def hazard_update(E_d, C_d, E_m, C_m, k_end, ratio, damp=0.8, block=BLOCK, min_risk=30):
    """One damped multiplicative update of `ratio` (per bin): within blocks of `block` bins up to k_end, the true hazard is scaled by (cumulative detected data hazard / cumulative detected
    model hazard) ** damp, limited to [1/3, 3]; a block where the model has fewer than min_risk legs at risk keeps the ratio of the block before; both hazards (almost) zero: no change."""
    hd, at_d, _ = hazards(E_d, C_d)
    hm, at_m, _ = hazards(E_m, C_m)
    new = ratio.copy()
    last = 1.0
    for a in range(0, k_end + 1, block):
        b = min(a + block, k_end + 1)
        if at_m[a] < min_risk:
            new[a:b] = ratio[a:b] * last
            continue
        Hd, Hm = -np.log1p(-np.clip(hd[a:b], 0, 0.999)).sum(), -np.log1p(-np.clip(hm[a:b], 0, 0.999)).sum()
        r = 1.0 if Hd + Hm < 1e-9 else float(np.clip(Hd / max(Hm, 1e-9), 1 / 3, 3.0)) ** damp
        new[a:b] = ratio[a:b] * r
        last = r
    return new


def fit_hazard(code, group, course, idx):
    d = nb.frozen("outward_legs.json")["cells"][f"{ig.LONG[code]}/{group}"]["legs"]
    E_d, C_d = np.array(d["E"]), np.array(d["C"])
    k_end = int(np.searchsorted(rtl.EDGES_KM[1:], d["x_end_km"]))
    ratio = np.ones(ou.NB)
    hist = []
    for it in range(N_ITER + 1):
        s = outward_sums(code, {**course, "kappa_h": 0.0, "ratio": ratio}, idx, group, want_V=False)
        _, _, S_m = hazards(s["E"], s["C"])
        _, _, S_d = hazards(E_d, C_d)
        x = rtl.EDGES_KM[1:]
        hist.append({"iter": it, "rate_per_100km": 100 * s["n_tb"] / s["km"], "S_model_at_km": {str(q): float(np.interp(np.log(q), np.log(x), S_m)) for q in (10, 30, 100)},
                     "S_data_at_km": {str(q): float(np.interp(np.log(q), np.log(x), S_d)) for q in (10, 30, 100)}})
        print(code, group, "hazard iter", it, hist[-1]["rate_per_100km"], hist[-1]["S_model_at_km"], hist[-1]["S_data_at_km"], flush=True)
        if it < N_ITER:
            ratio = hazard_update(E_d, C_d, s["E"], s["C"], k_end, ratio)
    return ratio, hist, 100 * s["n_tb"] / s["km"]


def home_cos_model(code, group, cal_c, idx):
    """Mean cosine of the way home of simulated flights that all go home (length-weighted)."""
    t = ig.terrain_inputs_ground(group, {code: cal_c}, codes=(code,))[code]
    pop = G["pop"]
    hs = hw = 0.0
    for i in idx:
        fid, T, t_dep = int(pop["fid"][i]), float(pop["T"][i]), float(pop["t_dep"][i])
        _, t_h = home_draw(t, fid, T)
        x, y, _, n = simulate_one(t, FLAGS_HOME, fid, T, t_dep, 79, homes_at=t_h)
        cs, cx, cy, _, _, _ = ou.sim_route(x, y, n, t_dep)
        a, b = ou.way_home_cos(cx, cy, ou.far_index(cx, cy))
        hs, hw = hs + a, hw + b
    return hs / hw if hw > 0 else np.nan


def fit_home(code, group, cal_c, idx):
    want = nb.frozen("outward_legs.json")["cells"][f"{ig.LONG[code]}/nonopen"]["home_cos"]["value"]
    f = lambda lk: home_cos_model(code, group, {**cal_c, "kappa_h": float(np.exp(lk))}, idx) - want
    lo, hi = np.log(0.2), np.log(2000.0)
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:  # the target lies outside the range: the nearer end
        k = float(np.exp(lo if abs(flo) < abs(fhi) else hi))
        return k, {"target": want, "bracket_failed": True, "model_at_lo": flo + want, "model_at_hi": fhi + want}
    lk = brentq(f, lo, hi, xtol=0.05, maxiter=25)
    return float(np.exp(lk)), {"target": want, "model": f(lk) + want, "bracket_failed": False}


def calibrate(job):
    code, group = job
    t0 = time.time()
    pop = G["pop"]
    ti = ["LL", "LM", "HM"].index(code)
    rng = np.random.default_rng(SEED0 + 5)
    pool = np.flatnonzero(pop["ti"] == ti)
    s1, s2, s3 = (rng.choice(pool, n, replace=False) for n in (N_SHAPE, N_HAZ, N_HOME))
    course, info = fit_course(code, group, s1)
    print(code, group, "course", course, info, f"{time.time() - t0:.0f} s", flush=True)
    ratio, hist, rate = fit_hazard(code, group, course, s2)
    cal = {**course, "kappa_h": 0.0, "ratio": ratio.tolist()}
    s = outward_sums(code, {**cal, "ratio": ratio}, s1, group)
    c0, m = c0_cos(s["V"])
    kh, hinfo = fit_home(code, group, {**cal, "ratio": ratio}, s3)
    cal["kappa_h"] = kh
    cal["fit"] = {"course": info, "after_hazard_C_0_1_2km": c0.tolist(), "after_hazard_mean_cos": float(m), "hazard": hist, "home": hinfo, "wall_s": time.time() - t0,
                  "samples": {"course": N_SHAPE, "hazard": N_HAZ, "home": N_HOME}}
    print(code, group, "done", {k: v for k, v in cal.items() if k not in ("ratio", "fit")}, f"{time.time() - t0:.0f} s", flush=True)
    return code, cal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="all", choices=("all", "open"))
    a = ap.parse_args()
    G["pop"] = light_population()
    from multiprocessing import get_context
    with get_context("fork").Pool(3) as pool:
        res = dict(pool.map(calibrate, [(c, a.group) for c in ig.CODES]))
    name = "calibration_ground.json" if a.group == "all" else "calibration_ground_open.json"
    out = {"terrains": res, "group": a.group, "definition": __doc__.split("\n\n")[0], "calibration_targets": list(CALIBRATION_TARGETS), "params": {"n_boot": 0, "level": None}}
    fz.stamp(out, "relief80, calibration samples of the flights with a departure", n_boot=0, seeds={"seed0": SEED0})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(out, indent=1))
    if fz.FREEZE:
        SHARED.mkdir(parents=True, exist_ok=True)
        (SHARED / name).write_bytes((OUT / name).read_bytes())


if __name__ == "__main__":
    main()
