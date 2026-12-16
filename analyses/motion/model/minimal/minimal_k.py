"""Round 2 of the minimal walk: heading = course + bounded wiggle, wind drift, initial course from the wind, way home that ends in a loiter (rungs K0, K1 and ablations).

Heading theta = phi + delta. delta: d delta = -(sin delta / l_d) ds + sqrt(2 ds / (kappa l_d)) xi (stationary von Mises(kappa), relaxation length l_d in km); the course phi is constant except
at turn-backs (phi -> phi + pi at rate lambda per km, glides only). No free diffusion, no downwind bias. Initial course phi0 = direction of the flight's wind at the departure + beta, beta drawn
from the empirical pools of icrw_open.py (terrain x wind class of the open real flights, the flight itself excluded; no wind estimate: the donor wind of `ladder.population`, as before).
Wind: constant drift = the flight's mean wind on glides and breaks, AIR speeds v_g, v_b (measured in minimal.py). Way home (joint draw (t_turn / T, rho) of the terrain, only if rho < 0.8): from t_turn
glides head to the take-off (bearing + delta); when the distance falls to rho * d_max the walker LOITERS (position fixed, no drift) until T: the flight always lasts T.

Rungs: K0 course + wiggle + turn-backs + W (no home) | K1 = K0 + home with loiter (main) | K1-W (no drift, ground speeds, recalibrated) | K1-beta (phi0 uniform) | K1-tb (lambda = 0, kappa and l_d
recalibrated on C only) | K1-end (the home phase ends the flight, as in round 1). Same 20% flights and seeds as round 1.
Calibration, input to input per terrain on the open simulated flights, ground frame, no home: (kappa, l_d, lambda) on C(1 km), C(10 km) of the coarse route after the departure and the detected
ground turn-back rate (data: out/icrw_open/icrw_open.json). Nothing is fitted to alpha*.

    MOTION_POPULATION=relief80 common/memguard.sh 8 .venv/bin/python -m analyses.motion.model.minimal.minimal_k --stage calibrate --workers 7
"""

import argparse
import json
import os
import resource
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
from numba import njit
from scipy import optimize

from analyses.motion.model import estimate as es
from analyses.motion.model import ladder as ld
from analyses.motion.model.minimal import minimal as mm
from analyses.motion.paper import departure as dp
from analyses.motion.unified import relief80_legs as rl

G = mm.G
TERR = mm.TERR
SEED0 = mm.SEED0
ICRW_CACHE = Path("/Volumes/SSD_DATA/xc-lab/motion/icrw_open_dep3km_relief80_beta5km_seed20261211")  # data/chunk_*.npz: beta of every open real flight (icrw_open.py)
POOL_MIN = 30  # flights of a (terrain, wind class) beta pool (icrw_open.POOL_MIN)
KM = (1.0, 3.0, 10.0)
# name: (wind + air speeds, beta, turn-backs, home, home ends the flight, family)
K_RUNGS = {"K0": (1, 1, 1, 0, 0, "K"), "K1": (1, 1, 1, 1, 0, "K"), "K1-W": (0, 1, 1, 1, 0, "Knw"), "K1-beta": (1, 0, 1, 1, 0, "K"), "K1-tb": (1, 1, 0, 1, 0, "Ktb"), "K1-end": (1, 1, 1, 1, 1, "K"),
           "K1-hs": (1, 1, 1, 1, 0, "K"),  # diagnostic: the home phase heads straight to the take-off (no wiggle)
           "K0-W": (0, 1, 1, 0, 0, "Knw"), "K0-tb": (1, 1, 0, 0, 0, "Ktb")}  # the last two are only used to calibrate their family
SIM_RUNGS = ("K0", "K1", "K1-W", "K1-beta", "K1-tb", "K1-end", "K1-hs")
FAMILIES = {"K": "K0", "Knw": "K0-W", "Ktb": "K0-tb"}
TOL = {"C": 0.02, "rate": 0.05}


# ------------------------------------------------------------------------------------------------------------ the simulator
@njit(cache=True)
def kmc2(seed, T, vg, vb, kappa, ld_km, lam, phi0, qg, qb, t_turn, rho, wx, wy, end_at_home, home_wiggle=True):
    """One flight, 1 s steps from the take-off (0, 0). Heading theta = phi + delta (see the module docstring). phi0 NaN: uniform. t_turn < 0: no home. The same random numbers are drawn every second
    (common random numbers). Returns x, y (m), glide flags at t = 0 .. N, n (last second: N, or the arrival second when end_at_home) and n_arr (arrival second at rho * d_max, N + 1 if never)."""
    np.random.seed(seed)
    N = int(T)
    x = np.zeros(N + 1)
    y = np.zeros(N + 1)
    glide = np.ones(N + 1, np.bool_)
    u0 = np.random.uniform(0.0, 2 * np.pi)
    phi = u0 if np.isnan(phi0) else phi0
    delta = np.random.vonmises(0.0, kappa)
    th = phi + delta
    in_glide = True
    t_switch = mm.draw_q(qg, np.random.uniform())
    dmax = 0.0
    n = N
    n_arr = N + 1
    loiter = False
    for i in range(1, N + 1):
        if i > t_switch:
            in_glide = not in_glide
            t_switch += mm.draw_q(qg if in_glide else qb, np.random.uniform())
        xi = np.random.normal()
        u = np.random.uniform()
        if loiter:
            x[i] = x[i - 1]
            y[i] = y[i - 1]
            glide[i] = False
            continue
        home = t_turn >= 0 and i >= t_turn
        glide[i] = in_glide
        v = vb
        if in_glide:
            v = vg
            ds = vg / 1000.0
            delta += -np.sin(delta) / ld_km * ds + np.sqrt(2.0 * ds / (kappa * ld_km)) * xi
            if home:
                th = np.arctan2(-y[i - 1], -x[i - 1]) + (delta if home_wiggle else 0.0)
            else:
                if u < 1.0 - np.exp(-lam * ds):
                    phi += np.pi
                th = phi + delta
        x[i] = x[i - 1] + v * np.cos(th) + wx
        y[i] = y[i - 1] + v * np.sin(th) + wy
        d = np.sqrt(x[i] * x[i] + y[i] * y[i])
        if d > dmax:
            dmax = d
        if home and d <= rho * dmax:
            n_arr = i
            if end_at_home:
                n = i
                break
            loiter = True
    return x, y, glide, n, n_arr


# ------------------------------------------------------------------------------------------------------------ beta pools (initial course)
def wind_at(wx, wy, k0, shift, fx, fy, t):
    """Wind vector of the window of the time t (icrw_open.wind_at: window floor((t + shift) / 3600) - k0; no estimate: fallback)."""
    k = int(np.floor((t + shift) / 3600.0)) - k0
    if 0 <= k < len(wx) and not np.isnan(wx[k]):
        return float(wx[k]), float(wy[k])
    return float(fx), float(fy)


def beta_pools(pop):
    """{(terrain, wind class): (fids, betas)} of the open real flights with a wind estimate (icrw_open.beta_pools: data/chunk_*.npz `fid`, `has_air`, `beta`); wind class -1: the whole terrain."""
    fs = sorted((ICRW_CACHE / "data").glob("chunk_?????.npz"))
    zs = [np.load(f) for f in fs]
    fid = np.concatenate([z["fid"] for z in zs])
    beta = np.concatenate([z["beta"] for z in zs])
    has = np.concatenate([z["has_air"] for z in zs])
    where = {int(f): i for i, f in enumerate(pop["fid"])}
    idx = np.array([where.get(int(f), -1) for f in fid])
    ok = has & np.isfinite(beta) & (idx >= 0)
    ti, wc = np.full(len(fid), -1), np.full(len(fid), -1)
    ti[ok], wc[ok] = pop["ti"][idx[ok]], pop["wcls"][idx[ok]]
    pools = {}
    for t in range(3):
        m = ok & (ti == t)
        pools[(t, -1)] = (fid[m], beta[m])
        for c in range(4):
            pools[(t, c)] = (fid[m & (wc == c)], beta[m & (wc == c)])
    return pools


def draw_beta(pools, ti, wcls, own, fid):
    """beta of a simulated flight from its (terrain, wind class) pool without the flight itself (the terrain pool when it has no wind estimate or the pool has fewer than POOL_MIN flights)."""
    key = (ti, wcls) if own and wcls >= 0 and len(pools[(ti, wcls)][0]) >= POOL_MIN else (ti, -1)
    f, b = pools[key]
    b = b[f != fid]
    return float(np.random.default_rng(np.random.SeedSequence([SEED0, 77, fid])).choice(b))


# ------------------------------------------------------------------------------------------------------------ one simulated flight
def sim_flight_k(i, rung, par):
    """(x, y, glide, n, n_arr) of flight i of the population under the K rung; par[code] = {kappa, ld, lam}."""
    pop = G["pop"]
    ti, fid, T = int(pop["ti"][i]), int(pop["fid"][i]), float(pop["T"][i])
    code = TERR[ti]
    wind, beta_on, tb_on, home, end, _ = K_RUNGS[rung]
    m = G["measured"][code]
    qg, qb = (G["clock_exp"] if rung.startswith("K3") else G["clock"])[code]  # K3 rungs (round 4): exponential durations with the same means
    p = par[code]
    vg, vb = (m["v_g_air"], m["v_b_air"]) if wind else (m["v_g"], m["v_b"])
    phi0 = np.nan
    if beta_on:
        wx_, wy_ = wind_at(*pop["wind"][i], max(float(pop["t_dep"][i]), 1.0))
        phi0 = float(np.arctan2(wy_, wx_) + draw_beta(G["beta"], ti, int(pop["wcls"][i]), bool(pop["own"][i]), fid))
    t_turn, rho = -1.0, 1.0
    if home:
        pool = G["joint"][ti]
        j = pool[int(np.random.default_rng(np.random.SeedSequence([SEED0, 55, fid])).integers(len(pool)))]
        t_turn, rho = float(pop["t_turn"][j] / pop["T"][j] * T), float(pop["rho"][j])
        if not (np.isfinite(t_turn) and np.isfinite(rho)) or rho >= mm.RHO_OPEN:
            t_turn, rho = -1.0, 1.0
    wx, wy = (pop["wind"][i][4], pop["wind"][i][5]) if wind else (0.0, 0.0)
    seed = int(np.random.SeedSequence([SEED0, fid]).generate_state(1)[0])
    return kmc2(seed, T, vg, vb, p["kappa"], p["ld"], p["lam"] if tb_on else 0.0, phi0, qg, qb, t_turn, rho, wx, wy, bool(end), rung != "K1-hs")


# ------------------------------------------------------------------------------------------------------------ calibration
def heading_cs(V):
    """[C(1 km), C(3 km), C(10 km)] of the summed flight vectors V (as minimal.heading_c); NaN where the curve does not reach."""
    rl._STATE["minf"] = 100
    d = rl.safe(rl.decomp_summary, np.vstack([V, V, V]), True)
    if d is None:
        return [np.nan] * 3
    u, c = np.array(d["u_m"]), np.array(d["curves"]["C_all"]["value"], float)
    return [float(np.interp(k * 1e3, u, c)) if k * 1e3 <= u[-1] else np.nan for k in KM]


def cal_chunk(job):
    rung, idx, par = job
    V = np.zeros(rl.NFEAT)
    na = La = 0.0
    nopen = 0
    for i in idx:
        x, y, g, n, _ = sim_flight_k(i, rung, par)
        st = mm.light_stats(x, y, n, float(G["pop"]["t_dep"][i]))
        if st["cls"] == 0:
            nopen += 1
            na += st["n_after"]
            La += st["L_after"]
            if st["V"] is not None:
                V += st["V"]
    return V, na, La, nopen, len(idx)


def cal_eval(pool, code, kappa, ld_km, lam, rung):
    """([C(1), C(3), C(10)], detected turn-backs per 100 km, open flights, flights) of the simulated open flights of the terrain on the calibration sample."""
    idx = G["cal_idx"][code]
    par = {code: {"kappa": float(kappa), "ld": float(ld_km), "lam": float(lam)}}
    r = pool.map(cal_chunk, [(rung, idx[a:a + 100], par) for a in range(0, len(idx), 100)], chunksize=1)
    V = sum(x[0] for x in r)
    na, La = sum(x[1] for x in r), sum(x[2] for x in r)
    return heading_cs(V), (1e5 * na / La if La > 0 else np.nan), int(sum(x[3] for x in r)), int(sum(x[4] for x in r))


def data_targets():
    z = json.loads(mm.ICRW_OPEN.read_text())
    out = mm.data_targets()
    for c in TERR:
        out[c].update({"C": {str(k): z["C_u"][c]["data_g"]["at_km"][str(int(k))] for k in KM}})
    return out


def setup():
    cache = mm.cache_dir()
    G["cache"] = cache
    G["measured"] = json.loads((cache / "measured.json").read_text())["terrains"]
    G["clock"] = mm.clock_tables()
    pop = mm.load_pop()
    G["joint"] = [np.flatnonzero((pop["ti"] == t) & np.isfinite(pop["t_turn"]) & np.isfinite(pop["rho"])) for t in range(3)]
    G["beta"] = beta_pools(pop)
    return cache, pop


def stage_calibrate(workers):
    cache, pop = setup()
    t0 = time.time()
    sub = ld.subsample(pop, mm.FRAC_CAL, seed=SEED0 + 2)
    G["cal_idx"] = {code: sub[pop["ti"][sub] == t] for t, code in enumerate(TERR)}
    tg = data_targets()
    f = cache / "calibration_k.json"
    res = json.loads(f.read_text()) if f.exists() else {"families": {}}
    res.update({"targets": tg, "source": {"C": f"{mm.ICRW_OPEN} C_u.<code>.data_g.at_km['1','3','10']", "rate": f"{mm.ICRW_OPEN} terrains.<code>.rates.ground.data.value (per 100 km)"},
                "rule": "open simulated flights (rho > 0.8) after the departure, no home phase, ground frame; families: " + json.dumps(FAMILIES)})
    kmc2(1, 100.0, 10.0, 2.0, 3.0, 1.0, 0.01, np.nan, G["clock"]["LL"][0], G["clock"]["LL"][1], -1.0, 1.0, 1.0, 0.0, False)  # compile before the fork

    def resid(c, r, t, fam):
        out = [(c[0] - t["C"]["1.0"]) / TOL["C"], (c[2] - t["C"]["10.0"]) / TOL["C"]]
        if fam != "Ktb":
            out.append((np.log(max(r, 1e-9)) - np.log(t["rate"])) / TOL["rate"])
        return out

    with get_context("fork").Pool(workers) as pool:
        for fam, rung in FAMILIES.items():
            if fam in res["families"]:
                continue
            res["families"][fam] = {"rung": rung, "terrains": {}}
            for code in TERR:
                t = tg[code]
                rate0 = t["rate"] / 100.0
                lams = [0.0] if fam == "Ktb" else list(rate0 * np.array([1.0, 3.0]))
                grid = []
                for kap in (2.0, 5.0, 12.0):
                    for ldk in (0.5, 2.0, 6.0):
                        for lam in lams:
                            c, r, no, nf = cal_eval(pool, code, kap, ldk, lam, rung)
                            grid.append({"kappa": kap, "ld": ldk, "lam": float(lam), "C": c, "rate": r, "open": no})
                ok = [g for g in grid if np.all(np.isfinite(g["C"][::2])) and np.isfinite(g["rate"])]
                best = min(ok, key=lambda g: sum(v * v for v in resid(g["C"], g["rate"], t, fam)))
                free = [0, 1] if fam == "Ktb" else [0, 1, 2]
                x0 = np.log([best["kappa"], best["ld"], max(best["lam"], 1e-6)])

                def fun(p):
                    xx = x0.copy()
                    xx[free] = p
                    k_, l_, la_ = np.exp(xx)
                    c, r, _, _ = cal_eval(pool, code, k_, l_, 0.0 if fam == "Ktb" else la_, rung)
                    return resid([v if np.isfinite(v) else 0.0 for v in c], r if np.isfinite(r) else 1e-9, t, fam)

                lo, hi = np.log([0.05, 0.05, 1e-6]), np.log([200.0, 500.0, 1.0])
                sol = optimize.least_squares(fun, x0[free], bounds=(lo[free], hi[free]), diff_step=0.05, max_nfev=15)
                xx = x0.copy()
                xx[free] = sol.x
                kap, ldk, lam = (float(v) for v in np.exp(xx))
                lam = 0.0 if fam == "Ktb" else lam
                c, r, no, nf = cal_eval(pool, code, kap, ldk, lam, rung)
                res["families"][fam]["terrains"][code] = {"kappa": kap, "ld": ldk, "lam": lam, "C_sim": dict(zip(("1.0", "3.0", "10.0"), c)), "rate_sim": r, "C_data": t["C"], "rate_data": t["rate"],
                                                          "open_flights": no, "flights": nf, "nfev": int(sol.nfev), "grid": grid, "grid_best": best}
                print(fam, code, f"kappa {kap:.2f} l_d {ldk:.2f} km lambda {lam:.5f}/km  C(1/3/10) {c[0]:.3f}/{c[1]:.3f}/{c[2]:.3f} (data {t['C']['1.0']:.3f}/{t['C']['3.0']:.3f}/{t['C']['10.0']:.3f})  "
                      f"rate {r:.2f} (data {t['rate']:.2f})  {time.time() - t0:.0f} s", flush=True)
                f.write_text(json.dumps(res, indent=1))
    res["seconds"] = time.time() - t0
    f.write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------------------ sim
def sim_chunk(job):
    rung, k, idx = job
    out = G["cache"] / "sim" / rung / f"chunk_{k:05d}.npz"
    if out.exists():
        return k, 0
    acc, ob_acc = es.Acc(), {"out": es.Acc(), "back": es.Acc()}
    pop = G["pop"]
    par = G["par"][K_RUNGS[rung][5]]
    ratio, ti_l, cls_l = [], [], []
    stub = {"cls": 0, "V": None, "n_after": 0, "L_after": 0.0, "reach50": False, "comeback": None}
    for i in idx:
        x, y, g, n, n_arr = sim_flight_k(i, rung, par)
        t_dep = float(pop["t_dep"][i])
        st = es.flight_stats(x, y, g, n, t_dep)
        ti = int(pop["ti"][i])
        acc.add_flight(ti, st, -1, False)
        if st["cls"] == 2:
            for name, pc in zip(("out", "back"), mm.back_out_pieces(x, y, g, min(n, n_arr), t_dep)):  # the way back ends at the arrival (before the loiter)
                if pc is not None:
                    ob_acc[name].add_flight(ti, dict(stub, alpha=pc), -1, False)
        T = float(pop["T"][i])
        ratio.append(min(n_arr, T) / T)  # arrival time / T (1: never arrives or no home phase)
        ti_l.append(ti)
        cls_l.append(st["cls"])
    for a in (acc, *ob_acc.values()):
        a.close()
    tmp = out.with_name(out.stem + "_tmp.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tmp, M=acc.M, F=acc.F, cnt=acc.cnt, rate=acc.rate, V=acc.V, ratio=np.array(ratio), ti=np.array(ti_l), cls=np.array(cls_l), T=pop["T"][idx],
                        M_out=ob_acc["out"].M, F_out=ob_acc["out"].F, cnt_out=ob_acc["out"].cnt, M_back=ob_acc["back"].M, F_back=ob_acc["back"].F, cnt_back=ob_acc["back"].cnt)
    tmp.rename(out)
    return k, len(idx)


def stage_sim(workers, rungs, limit=None):
    cache, pop = setup()
    cal = json.loads((cache / "calibration_k.json").read_text())["families"]
    G["par"] = {fam: {c: {"kappa": v["terrains"][c]["kappa"], "ld": v["terrains"][c]["ld"], "lam": v["terrains"][c]["lam"]} for c in TERR} for fam, v in cal.items()}
    sub = ld.subsample(pop, mm.FRAC)
    jobs = [(r, k, sub[a:a + mm.BATCH]) for r in rungs for k, a in enumerate(range(0, len(sub), mm.BATCH))]
    jobs = [j for j in jobs if not (cache / "sim" / j[0] / f"chunk_{j[1]:05d}.npz").exists()]
    jobs = jobs[:limit] if limit else jobs
    print(f"{len(sub)} flights, rungs {rungs}, {len(jobs)} chunks to do", flush=True)
    kmc2(1, 100.0, 10.0, 2.0, 3.0, 1.0, 0.01, np.nan, G["clock"]["LL"][0], G["clock"]["LL"][1], -1.0, 1.0, 1.0, 0.0, False)
    t0 = time.time()
    with get_context("fork").Pool(workers) as pool:
        for n, _ in enumerate(pool.imap_unordered(sim_chunk, jobs), 1):
            if n % 20 == 0 or n == len(jobs):
                print(f"sim [{n}/{len(jobs)}] {(time.time() - t0) / 60:.1f} min", flush=True)
    f = cache / "sim_seconds_k.json"
    prev = json.loads(f.read_text()) if f.exists() else {"seconds": 0.0, "chunks": 0}
    f.write_text(json.dumps({"seconds": prev["seconds"] + time.time() - t0, "chunks": prev["chunks"] + len(jobs), "workers": workers}))


# ------------------------------------------------------------------------------------------------------------ analysis and figure
def stage_analysis():
    """Adds the K rungs to out/minimal/minimal.json (the round-1 rungs stay as they are)."""
    cache = mm.cache_dir()
    res = json.loads((mm.OUT / "minimal.json").read_text())
    min_f = res["min_flights_per_lag"]
    data = {(c, w): mm.data_curve(c, w) for c in TERR for w in ("all", "open")}
    cal = json.loads((cache / "calibration_k.json").read_text())
    res["calibration_k"] = {fam: {"rung": v["rung"], "terrains": {c: {k: x for k, x in v["terrains"][c].items() if k != "grid"} for c in TERR}} for fam, v in cal["families"].items()}
    res["calibration_k_source"] = cal["source"]
    for rung in SIM_RUNGS:
        r = mm.read_rung(cache, rung)
        if r is None:
            continue
        res["rungs"][rung] = {"flights": int(r["cnt"].sum()), "chunks": r["chunks"], "cells": {}}
        for t, c in enumerate(TERR):
            for w, rows in (("all", [es.cell(t, 0), es.cell(t, 1), es.cell(t, 2)]), ("open", [es.cell(t, 0)])):
                lags, a = mm.alpha_flight(r["M"], r["F"], rows, min_f)
                res["rungs"][rung]["cells"][f"{c}/{w}"] = {"flights": int(r["cnt"][rows].sum()), "lags": lags.tolist(), "alpha": [None if not np.isfinite(v) else float(v) for v in a],
                                                           "vs_data": mm.compare(lags, a, data[(c, w)])}
            m = r["ti"] == t
            arr = r["ratio"][m]
            res["early"].setdefault(rung, {})[c] = {"flights": int(m.sum()), "share_early": float((arr * r["T"][m] < r["T"][m] - mm.EARLY_S).mean()),
                                                    "median_arrival_over_T": float(np.median(arr[arr < 1.0])) if (arr < 1.0).any() else None, "median_n_over_T": float(np.median(arr)),
                                                    "share_open": float((r["cls"][m] == 0).mean()), "share_returned": float((r["cls"][m] == 2).mean())}
            ob_ = {}
            for part in ("out", "back"):
                lg, a = mm.alpha_flight(r[f"M_{part}"], r[f"F_{part}"], [es.cell(t, 0)], max(min_f // 2, 10))
                j = list(lg).index(mm.LAG_HI) if mm.LAG_HI in set(lg.tolist()) else None
                ob_[part] = {"flights": int(r[f"cnt_{part}"][es.cell(t, 0)]), "alpha_9350": None if j is None else float(a[j]), "lags": lg.tolist(), "alpha": [float(v) for v in a]}
            res["out_back"].setdefault(rung, {})[c] = ob_
    res["params"]["rungs"] = list(res["rungs"])
    f = cache / "sim_seconds_k.json"
    if f.exists():
        res["params"]["sim_wall_k"] = json.loads(f.read_text())
    (mm.OUT / "minimal.json").write_text(json.dumps(res, indent=1))


SHOW_K = {"K0": ("0.5", "--", "K0: course + wiggle + W"), "K1": ("#b0303a", "-", "K1: + way home, loiter"), "K1-end": ("#1f5fa8", "-.", "K1-end: home ends the flight"), "K1-hs": ("#1f5fa8", "-", "K1-hs: straight home (diagnostic)")}


def stage_figure(show):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from common import palette as pal

    res = json.loads((mm.OUT / "minimal.json").read_text())
    tcol = (pal.TERRAIN["lowland"], pal.TERRAIN["low"], pal.TERRAIN["high"])
    extra = ("#2a8a4a", ":", None)
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True, sharey=True)
    for j, c in enumerate(TERR):
        for i, w in enumerate(("all", "open")):
            ax = axs[i, j]
            d = res["data"][f"{c}/{w}"]
            ax.fill_between(d["lags"], d["lo"], d["hi"], color=tcol[j], alpha=0.35, lw=0)
            ax.plot(d["lags"], d["alpha"], color=tcol[j], lw=2.2, label="data (90% band)")
            for r in show:
                cell = res["rungs"][r]["cells"][f"{c}/{w}"]
                col, ls, lab = SHOW_K.get(r, extra[:2] + (r,))
                ax.plot(cell["lags"], [np.nan if v is None else v for v in cell["alpha"]], color=col, ls=ls, lw=1.6, label=lab)
            ax.axvline(mm.TAU_MIN, color="0.75", lw=0.8, ls=":")
            ax.set_xscale("log")
            ax.set_ylim(0.0, 1.05)
            ax.grid(alpha=0.25)
            if i == 0:
                ax.set_title(mm.TERR_LONG[c])
            if i == 1:
                ax.set_xlabel(r"$\tau$ (s)")
            if j == 0:
                ax.set_ylabel(r"$\alpha^*$ " + ("all flights" if w == "all" else "open flights"))
    axs[0, 0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(mm.OUT / f"minimal_alpha_k.{ext}", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("calibrate", "sim", "analysis", "figure"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--rungs", default=",".join(SIM_RUNGS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--show", default="K0,K1,K1-end")
    a = ap.parse_args()
    t0 = time.time()
    if a.stage == "calibrate":
        stage_calibrate(a.workers)
    elif a.stage == "sim":
        stage_sim(a.workers, a.rungs.split(","), a.limit or None)
    elif a.stage == "analysis":
        stage_analysis()
    else:
        stage_figure(a.show.split(","))
    print(f"{a.stage} done, {time.time() - t0:.0f} s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f} MB", flush=True)


if __name__ == "__main__":
    sys.exit(main())
