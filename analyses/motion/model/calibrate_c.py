"""Calibration, input to input, of the two rungs C1 and C2 of the open-flight ICRW (icrw_open.py), per terrain, in the AIR frame (no wind drift, as calibrate.py).

C1 = A1s + a persistent downwind bias of the course: d phi = -sin(phi - phi_w) / l_w ds (phi_w = direction of the wind of the current window), one length l_w per wind class (0-2, 2-3, 3-4, > 4 m/s) of
    the terrain (a class with fewer than MIN_CLASS_FLIGHTS open flights takes the neighbouring class).
C2 = C1 + break directions from the data: at the start of every break of at least 60 s the course jumps by an angle drawn from the measured signed law of the break air-chord angle relative to the
    preceding glide (diag_air.json, hist), and the next glide returns to the course before the break (the data: the next glide is closer to the preceding glide than to the break in 63-72% of the
    breaks, median 26-32 deg against 57-62 deg).

Parameters per terrain (nine, log scale): kappa, l_d, l_phi, eps (the course parameters of calibrate.py), a multiplier `haz` of the true reversal hazard (the leg lengths of the measured air legs are
divided by it, so that the DETECTED air turn-back rate can match when the other ingredients change it), and l_w of the four wind classes. Nine inputs (all measured on the real open flights, air frame):
  C_0(u) at 1, 3, 10 km and the mean cosine of the detected turn-backs (air_c0.json, open | a),
  the time-weighted mean cosine of the glide air heading with the downwind direction per wind class (diag_air.json, whole flight after the departure),
  the detected air turn-back rate per 100 km (air_legs.json, open, all).
No alpha*, no ground quantity and no break statistic other than those enters. The simulated flights are the real open flights with their own wind estimate (duration, departure, window winds, beta
start of icrw_open.py), the clock with the fitted duration laws (clock_fit.py), seeds fixed per flight; classes are sampled N_PER_CLASS each and weighted back to their real shares for the pooled targets.
Levenberg-Marquardt on the log-parameters with finite-difference Jacobian (the common random numbers make the objective deterministic).

    MOTION_POPULATION=relief80 common/memguard.sh 3 python -m analyses.motion.model.calibrate_c --rung C1 --terrain LL
"""

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

from analyses.motion.decomposition import objects as ob  # noqa: F401
from analyses.motion.model import diag_air as da
from analyses.motion.model import estimate as es
from analyses.motion.model import icrw_open as io
from analyses.motion.model import inputs as inp
from analyses.motion.model import ladder as ld
from analyses.motion.model import numbers as nb
from analyses.motion.model import simulate as sm
from analyses.motion.unified import relief80_legs as rl
from analyses.motion.unified import turnbacks as tb

HERE = Path(__file__).parent
OUT = io.OUT
N_PER_CLASS = 100
MIN_CLASS_FLIGHTS = 30  # open flights with a wind estimate of a class in the terrain (as MIN_CELL of diag_air)
KM = (1.0, 3.0, 10.0)
TOL = {"C0": 0.02, "mean_cos": 0.02, "glide_cos": 0.03, "rate_rel": 0.05}  # a residual is "calibrated" when below its tolerance
SEED_CAL = 78
NP = 9
START = {"kappa": None, "ell_d_m": None, "ell_phi_m": None, "eps_scale_rad": None, "haz": 1.0, "l_w_m": 3e4}
LO = np.log([0.2, 200.0, 1e3, 0.02, 0.2] + [2e3] * 4)
HI = np.log([200.0, 1e6, 1e9, 1.0, 5.0] + [1e8] * 4)
FLAGS = io.rung_flags()["Bs"]
G = {}


# ------------------------------------------------------------------------------------------------------------ setup
def setup(code, rung):
    """G: terrain inputs, sample, tables, targets of the terrain."""
    t = io.setup()
    cache = io.cache_dir()
    fl_d, _ = io.read_data(cache)
    m = fl_d.merge(io.G["fl"][["flight_id", "ti", "wcls"]], left_on="fid", right_on="flight_id")
    io.G["pools"] = io.beta_pools(m, m["ti"].to_numpy(), m["wcls"].to_numpy())
    ld.load_inputs()
    z = np.load(cache / "clock_tables.npz")
    G["qtab"] = np.vstack([z[f"{code}_glide_q"], z[f"{code}_break_q"], z[f"{code}_glide_r"], z[f"{code}_break_r"]])
    pop = io.G["pop"]
    ti = TERR_INDEX[code]
    ok = (pop["ti"] == ti) & pop["own"] & (pop["wcls"] >= 0)
    rng = np.random.default_rng(np.random.SeedSequence([ld.SEED0, SEED_CAL]))
    idx, wt, ncls = [], [], []
    for c in range(4):
        pool = np.flatnonzero(ok & (pop["wcls"] == c))
        ncls.append(len(pool))
        take = rng.choice(pool, min(N_PER_CLASS, len(pool)), replace=False) if len(pool) else np.zeros(0, int)
        idx.append(take)
    tot = sum(ncls)
    G["idx"] = idx
    G["weight"] = [ncls[c] / tot / max(len(idx[c]), 1) * sum(len(i) for i in idx) for c in range(4)]
    G["n_class"] = ncls
    G["sparse"] = [c for c in range(4) if ncls[c] < MIN_CLASS_FLIGHTS]
    G["terrain"], G["ti"] = code, ti
    G["P0"] = ld.G["inputs"]["E"][code]
    G["jtab"] = jump_table(code) if rung == "C2" else io.NOTAB
    G["rung"] = rung
    G["targets"] = targets(code)
    return t


TERR_INDEX = {c: i for i, c in enumerate(es.TERR)}


def jump_table(code):
    """(1, nq + 1) quantile function (rad) of the signed break air-chord angle against the preceding glide (diag_air.json, main sample of the terrain)."""
    q = json.loads((OUT / "diag_air.json").read_text())["hist"][code]["jump_quantiles_deg"]
    return np.radians(np.asarray(q, float))[None, :]


def targets(code):
    """The nine measured inputs of the terrain: C_0 at KM, mean turn-back cosine, glide cosine per wind class, air turn-back rate (per 100 km)."""
    c = nb.frozen("air_c0.json")["cells"][f"{inp.LONG[code]}|open|a"]
    c0 = np.interp(np.array(KM) * 1e3, c["u_m"], c["C_0"])
    dj = json.loads((OUT / "diag_air.json").read_text())["terrains"][code]
    gc = [dj[name]["data"]["glide_cos_downwind_timeweighted"] for name in io.WIND_NAMES]
    gc = [x["value"] if isinstance(x, dict) else x for x in gc]
    rate = nb.frozen("air_legs.json")["cells"][f"{code}/open/all"]["a"]["rate_per_100km"]["value"]
    return {"C0": c0, "mean_cos": float(c["mean_cos_turnback"]), "glide_cos": np.array(gc, float), "rate": float(rate)}


# ------------------------------------------------------------------------------------------------------------ one evaluation
def params(theta):
    """(P vector of the simulator, l_w per class) of the log-parameters theta (nine; a sparse class takes the nearest class with enough flights)."""
    k, ld_, lp, eps, haz = np.exp(np.clip(theta[:5], LO[:5], HI[:5]))
    lw = np.exp(np.clip(theta[5:], LO[5:], HI[5:]))
    for c in G["sparse"]:
        lw[c] = lw[min((x for x in range(4) if x not in G["sparse"]), key=lambda x: (abs(x - c), x))]
    P = np.zeros(21)
    P[:16] = G["P0"]["P"]
    P[sm.KAPPA], P[sm.ELL_D], P[sm.ELL_PHI], P[sm.EPS], P[sm.T_H] = k, ld_, lp, eps, -1.0
    P[sm.HAZ], P[sm.JUMP_RESET], P[sm.JUMP_MIN_S] = haz, 1.0, 60.0
    return P, lw


def simulate_flight(i, P, lw_c):
    """(x, y, glide, n) of the simulated air-frame flight i of the population under the parameters P, with l_w = lw_c (the class of the flight)."""
    pop = io.G["pop"]
    ti, fid, T, t_dep = int(pop["ti"][i]), int(pop["fid"][i]), float(pop["T"][i]), float(pop["t_dep"][i])
    t = G["P0"]
    wx, wy, k0, shift, fx, fy = pop["wind"][i]
    w = io.wind_at(wx, wy, k0, shift, fx, fy, max(int(t_dep), 1))
    beta = io.draw_beta(io.G["pools"], ti, int(pop["wcls"][i]), True, fid)
    P = P.copy()
    P[sm.L_W] = lw_c
    seed = int(np.random.SeedSequence([ld.SEED0, SEED_CAL, fid]).generate_state(1)[0])
    return sm.simulate_c(seed, T, t_dep, P, FLAGS, t["legx"], t["legS"], wx, wy, k0, shift, fx, fy, float(np.arctan2(w[1], w[0]) + beta), G["qtab"], G["jtab"])


def route_counts(x, y, n, t_dep):
    """(flight vector V or None, detected turn-backs after the departure, route length after the departure) of the coarse route of a track: the steps of `estimate.flight_stats`."""
    t = np.arange(n + 1, dtype=float)
    k = tb.coarse(t, x[:n + 1], y[:n + 1])
    px, py, pt = x[:n + 1][k], y[:n + 1][k], t[k]
    s = tb.arc(px, py)
    s_tb, ang, idx = tb.turnbacks(px, py)
    i = int(np.searchsorted(pt, t_dep, side="right"))
    if not 0 < i < len(pt):
        return None, 0, 0.0
    f = (t_dep - pt[i - 1]) / (pt[i] - pt[i - 1]) if pt[i] > pt[i - 1] else 0.0
    s_dep = s[i - 1] + f * (s[i] - s[i - 1])
    cut = rl.cut_route(s, px, py, s_tb, ang, s_dep)
    return (None if cut is None else rl.flight_vector(*cut)), int((pt[idx] >= t_dep).sum()), float(s[-1] - s_dep)


def measure(theta, full=False):
    """The simulated counterparts of the nine inputs at the parameters theta (and, `full`, the break statistics of the simulated tracks)."""
    P, lw = params(theta)
    pop = io.G["pop"]
    V = np.zeros(rl.NFEAT)
    nt = ln = 0.0
    gs, gw = np.zeros(4), np.zeros(4)
    extra = {"tb_in_break": [], "tb_all": 0.0, "next_prev": [], "next_break": [], "b_sang": []}
    for c in range(4):
        for i in G["idx"][c]:
            x, y, g, n = simulate_flight(i, P, lw[c])
            t_dep = float(pop["t_dep"][i])
            v, a, L = route_counts(x, y, n, t_dep)
            w = G["weight"][c]
            if v is not None:
                V += w * v
            nt += w * a
            ln += w * L
            wxs = pop["wind"][i]
            wind_fn = lambda t_, wxs=wxs: io.wind_at(*wxs, t_)
            xy = np.column_stack([x[:n + 1], y[:n + 1]])
            r = da.analyse_track([(0.0, xy, g[:n + 1])], t_dep, wind_fn)
            gs[c] += float((r["g_dur"] * r["g_cos"]).sum())
            gw[c] += float(r["g_dur"].sum())
            if full:
                extra["tb_in_break"] += [r["tb_win"]]
                extra["next_prev"] += [r["b_next_prev"]]
                extra["next_break"] += [r["b_next_break"]]
                extra["b_sang"] += [r["b_sang"]]
    rl._STATE["minf"] = 30
    d = rl.decomp_summary(np.vstack([V, V]), True)
    out = {"C0": np.interp(np.array(KM) * 1e3, d["u_m"], d["curves"]["C_0"]["value"]), "mean_cos": float(d["m"]["value"]), "glide_cos": gs / np.maximum(gw, 1.0),
           "rate": float(nt / ln * 1e5) if ln > 0 else np.nan, "params": {"kappa": float(np.exp(theta[0])), "ell_d_m": float(np.exp(theta[1])), "ell_phi_m": float(np.exp(theta[2])),
                                                                      "eps_scale_rad": float(np.exp(theta[3])), "haz": float(np.exp(theta[4])), "l_w_m": [float(v) for v in lw]}}
    if full:
        cat = lambda k: np.concatenate(extra[k]) if extra[k] else np.zeros(0)
        tw = cat("tb_in_break")
        npv, nbk = cat("next_prev"), cat("next_break")
        both = np.isfinite(npv) & np.isfinite(nbk)
        out["extra"] = {"n_air_turnbacks": int(len(tw)), "tb_share_window_mostly_break": float((tw[np.isfinite(tw)] > 0.5).mean()) if np.isfinite(tw).any() else None,
                        "next_glide_closer_to_break_share": float((np.abs(nbk[both]) < np.abs(npv[both])).mean()) if both.any() else None}
    return out


def residuals(m):
    """The nine residuals in units of their tolerance (C_0 x3, mean cos, glide cos x4, rate relative)."""
    T = G["targets"]
    r = list((m["C0"] - T["C0"]) / TOL["C0"]) + [(m["mean_cos"] - T["mean_cos"]) / TOL["mean_cos"]] + list((m["glide_cos"] - T["glide_cos"]) / TOL["glide_cos"])
    r.append((m["rate"] / T["rate"] - 1.0) / TOL["rate_rel"])
    r = np.array(r)
    return np.where(np.isfinite(r), r, 1e3)


def eval_theta(theta):
    return residuals(measure(np.asarray(theta, float)))


# ------------------------------------------------------------------------------------------------------------ fit
def lm(theta0, pool, iters, step=0.15, log=print):
    """Levenberg-Marquardt: the Jacobian by forward differences (the columns in parallel in `pool`), lambda adapted; stops when no step lowers the cost by more than 1e-3 relative."""
    th = np.clip(np.asarray(theta0, float), LO, HI)
    r = eval_theta(th)
    cost = float(r @ r)
    lam = 1.0
    hist = [(0, cost)]
    for it in range(1, iters + 1):
        cols = [np.clip(th + step * np.eye(NP)[j], LO, HI) for j in range(NP)]
        rs = pool.map(eval_theta, cols)
        J = np.stack([(rs[j] - r) / max(cols[j][j] - th[j], 1e-9) for j in range(NP)], axis=1)
        if G["sparse"]:  # a sparse class copies another: its own column is not a free parameter
            for c in G["sparse"]:
                J[:, 5 + c] = 0.0
        A, b = J.T @ J, J.T @ r
        improved = False
        for _ in range(8):
            d = np.linalg.solve(A + lam * np.diag(np.maximum(np.diag(A), 1e-3)), -b)
            d = np.clip(d, -1.0, 1.0)
            cand = np.clip(th + d, LO, HI)
            rc = eval_theta(cand)
            cc = float(rc @ rc)
            if cc < cost:
                gain = (cost - cc) / cost
                th, r, cost, lam, improved = cand, rc, cc, max(lam / 3, 1e-3), True
                break
            lam *= 4
        log(f"  it {it}: cost {cost:.2f}  lambda {lam:.3g}  max |res| {np.abs(r).max():.2f}")
        hist.append((it, cost))
        if not improved or gain < 1e-3 or np.abs(r).max() < 1.0:
            break
    return th, r, cost, hist


def start_theta(code, rung, restart=False):
    z = nb.frozen("calibration.json")["terrains"][code]
    th = [np.log(z["kappa"]), np.log(z["ell_d_m"]), np.log(z["ell_phi_m"]), np.log(z["eps_scale_rad"]), 0.0] + [np.log(START["l_w_m"])] * 4
    if rung == "C2" or restart:
        p = OUT / f"calibration_c_{code}.json"
        if p.exists():
            c1 = json.loads(p.read_text()).get("C1" if rung == "C2" and not restart else rung)
            if c1:
                q = c1["params"]
                th = [np.log(q["kappa"]), np.log(q["ell_d_m"]), np.log(q["ell_phi_m"]), np.log(q["eps_scale_rad"]), np.log(q["haz"])] + [np.log(v) for v in q["l_w_m"]]
    return np.array(th)


def nelder_mead(th0, maxiter, log=print):
    """Nelder-Mead polish on the sum of squared scaled residuals (as calibrate.py), simplex step 0.1 in log-parameters."""
    from scipy.optimize import minimize

    f = lambda th: float(np.sum(eval_theta(np.clip(th, LO, HI)) ** 2))
    r = minimize(f, th0, method="Nelder-Mead", options={"maxiter": maxiter, "xatol": 0.01, "fatol": 1e-3, "initial_simplex": th0 + np.vstack([np.zeros(NP), 0.1 * np.eye(NP)])})
    log(f"  Nelder-Mead: cost {r.fun:.2f} in {r.nfev} evaluations")
    th = np.clip(r.x, LO, HI)
    rr = eval_theta(th)
    return th, rr, float(rr @ rr)


def fit(code, rung, workers, iters, restart=False, step=0.15, nm=0):
    setup(code, rung)
    t0 = time.time()
    th0 = start_theta(code, rung, restart)
    print(f"{code} {rung}: flights per class {[len(i) for i in G['idx']]} of {G['n_class']}, sparse classes {G['sparse']}", flush=True)
    with get_context("fork").Pool(workers) as pool:
        th, r, cost, hist = lm(th0, pool, iters, step=step, log=lambda s: print(code, rung, s, flush=True))
    if nm:
        th, r, cost = nelder_mead(th, nm, log=lambda s: print(code, rung, s, flush=True))
        hist.append(("nelder_mead", cost))
    m = measure(th, full=True)
    T = G["targets"]
    tol_ok = {"C0": [bool(abs(a) < 1) for a in r[:3]], "mean_cos": bool(abs(r[3]) < 1), "glide_cos": [bool(abs(a) < 1) for a in r[4:8]], "rate": bool(abs(r[8]) < 1)}
    return {"params": m["params"], "start": {"kappa": float(np.exp(th0[0])), "ell_d_m": float(np.exp(th0[1])), "ell_phi_m": float(np.exp(th0[2])), "eps_scale_rad": float(np.exp(th0[3]))},
            "inputs": {"C0_at_km": {"km": list(KM), "target": T["C0"].tolist(), "model": m["C0"].tolist(), "residual": (m["C0"] - T["C0"]).tolist()},
                       "mean_cos_turnback": {"target": T["mean_cos"], "model": m["mean_cos"], "residual": m["mean_cos"] - T["mean_cos"]},
                       "glide_cos_downwind": {"classes": list(io.WIND_NAMES), "target": T["glide_cos"].tolist(), "model": m["glide_cos"].tolist(), "residual": (m["glide_cos"] - T["glide_cos"]).tolist()},
                       "air_turnback_rate_per_100km": {"target": T["rate"], "model": m["rate"], "residual_relative": m["rate"] / T["rate"] - 1.0}},
            "tolerances": TOL, "within_tolerance": tol_ok, "cost": cost, "history": hist, "extra": m["extra"],
            "sample": {"flights_per_class": [len(i) for i in G["idx"]], "open_flights_per_class": G["n_class"], "sparse_classes_copied": [io.WIND_NAMES[c] for c in G["sparse"]]},
            "wall_s": time.time() - t0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rung", choices=("C1", "C2"), required=True)
    ap.add_argument("--terrain", choices=es.TERR, required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--restart", action="store_true", help="start from the saved solution of the same rung")
    ap.add_argument("--nm", type=int, default=0, help="Nelder-Mead evaluations after the LM")
    ap.add_argument("--step", type=float, default=0.15)
    ap.add_argument("--bench", action="store_true", help="time one evaluation at the start parameters and stop")
    a = ap.parse_args()
    if a.bench:
        setup(a.terrain, a.rung)
        t0 = time.time()
        m = measure(start_theta(a.terrain, a.rung))
        print({k: v for k, v in m.items() if k != "params"}, f"{time.time() - t0:.1f} s")
        print("targets", G["targets"])
        return
    res = fit(a.terrain, a.rung, a.workers, a.iters, a.restart, a.step, a.nm)
    p = OUT / f"calibration_c_{a.terrain}.json"
    cur = json.loads(p.read_text()) if p.exists() else {}
    cur[a.rung] = res
    cur["definition"] = __doc__.split("\n\n")[0]
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cur, indent=1))
    print(json.dumps({k: res[k] for k in ("params", "inputs", "within_tolerance", "cost", "wall_s")}, indent=1))


if __name__ == "__main__":
    main()
