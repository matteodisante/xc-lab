"""Round 3 of the minimal walk: the turn home comes out of the model (clock + distance), not from the data.

Starts from K1-hs (course + bounded wiggle, wind drift with air speeds, initial course = wind + beta; home glides aim STRAIGHT at the take-off; at the arrival the walker loiters until T).
Way home: no t_turn draw. A flight draws only rho from its terrain's real distribution (the donor of K1, `minimal_k`); rho >= 0.8: open, no home phase. A flight with rho < 0.8 turns home at the first
second t when d(t) * (1 - rho) >= u_h * (T - t) (d = distance to the take-off, T the real duration, u_h the terrain's measured mean net speed of the real ways back); it arrives when d <= rho * d_max.
u_h = sum over the real flights with rho < 0.8 of d_max (1 - rho) / sum of (T - t_turn): distance covered toward the take-off over the duration, from the farthest fix of the coarse route (t_turn, d_max) to
the landing (coarse-route cache `route_table.npz`, population of `ladder.population`, flights with T - t_turn > 60 s).
Rungs: K2 (as above) | K2-lam (K2 + a turn-back rate lambda_ret for the flights with rho < 0.8 on the way out, calibrated per terrain so that the simulated detected rate of the way out of the
returned flights (rho < 0.2) without the 5 km around the farthest fix matches the data: out_back_turns, `relief80dep_out_back_turns.json` terrains.<name>.rates.way_out.excluded.per_100km; kappa, l_d, lambda
of K0 unchanged). The emergent t_turn / T of the simulated returned flights is compared with the data, it is a test and not an input.

    MOTION_POPULATION=relief80 common/memguard.sh 8 .venv/bin/python -m analyses.motion.model.minimal.minimal_r3 --stage uh
"""

import argparse
import json
import os
import resource
import sys
import time
from multiprocessing import get_context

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
from analyses.motion.model.minimal import minimal_k as mk
from analyses.motion.paper import out_back_turns as obt
from analyses.motion.unified import turnbacks as tb

G = mm.G
TERR = mm.TERR
SEED0 = mm.SEED0
RUNGS3 = ("K2", "K2-lam")
EXCL_M = obt.EXCL_KM * 1e3
MIN_WAY_BACK_S = 60.0


# ------------------------------------------------------------------------------------------------------------ the simulator
@njit(cache=True)
def kmc3(seed, T, vg, vb, kappa, ld_km, lam, lam_ret, phi0, qg, qb, rho, u_h, wx, wy):
    """One flight, 1 s steps from the take-off (0, 0), always lasting T. Heading theta = phi + delta (as kmc2). rho >= 0.8: no home phase, turn-back rate lam. rho < 0.8: turn-back rate lam_ret on the
    way out; home from the first second with d (1 - rho) >= u_h (T - t), then glides aim straight at the take-off; arrival at d <= rho * d_max, then loiter (position fixed, no drift) until T.
    Returns x, y (m), glide flags at t = 0 .. N, t_home (second of the turn, -1 if none) and n_arr (arrival second, N + 1 if never)."""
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
    t_home = -1
    n_arr = N + 1
    can_home = rho < 0.8
    lam_eff = lam_ret if can_home else lam
    homing = False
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
        d0 = np.sqrt(x[i - 1] * x[i - 1] + y[i - 1] * y[i - 1])
        if can_home and not homing and d0 * (1.0 - rho) >= u_h * (T - i):
            homing = True
            t_home = i
        glide[i] = in_glide
        v = vb
        if in_glide:
            v = vg
            ds = vg / 1000.0
            delta += -np.sin(delta) / ld_km * ds + np.sqrt(2.0 * ds / (kappa * ld_km)) * xi
            if homing:
                th = np.arctan2(-y[i - 1], -x[i - 1])
            else:
                if u < 1.0 - np.exp(-lam_eff * ds):
                    phi += np.pi
                th = phi + delta
        x[i] = x[i - 1] + v * np.cos(th) + wx
        y[i] = y[i - 1] + v * np.sin(th) + wy
        d = np.sqrt(x[i] * x[i] + y[i] * y[i])
        if d > dmax:
            dmax = d
        if homing and d <= rho * dmax:
            n_arr = i
            loiter = True
    return x, y, glide, t_home, n_arr


# ------------------------------------------------------------------------------------------------------------ inputs
def measure_uh():
    """u_h per terrain from the coarse-route cache: sum d_max (1 - rho) / sum (T - t_turn) over the real flights with rho < 0.8 (T - t_turn > 60 s); also the mean and median of the per-flight speeds."""
    pop = mm.load_pop()
    rt = np.load(mm.cache_dir() / "route_table.npz")
    import pandas as pd

    w = pd.Series(np.arange(len(rt["fid"])), index=rt["fid"]).reindex(pop["fid"]).to_numpy()
    ok = np.isfinite(w)
    dmax = np.where(ok, rt["dmax"][np.nan_to_num(w, nan=0).astype(int)], np.nan)
    out = {}
    for t, c in enumerate(TERR):
        m = (pop["ti"] == t) & np.isfinite(pop["rho"]) & (pop["rho"] < 0.8) & ((pop["T"] - pop["t_turn"]) > MIN_WAY_BACK_S)
        dist = dmax[m] * (1.0 - pop["rho"][m])
        dur = pop["T"][m] - pop["t_turn"][m]
        out[c] = {"u_h": float(dist.sum() / dur.sum()), "mean_per_flight": float((dist / dur).mean()), "median_per_flight": float(np.median(dist / dur)), "flights": int(m.sum()),
                  "source": f"{mm.cache_dir() / 'route_table.npz'} (coarse-route cache: dmax, rho, t_turn) with the durations T of ladder.population; ratio of sums over the real flights with rho < 0.8"}
    return out


def data_returned_tturn(pop):
    """t_turn / T of the real flights with rho < 0.2 per terrain: median, quartiles."""
    out = {}
    for t, c in enumerate(TERR):
        m = (pop["ti"] == t) & np.isfinite(pop["rho"]) & (pop["rho"] < 0.2) & np.isfinite(pop["t_turn"])
        r = pop["t_turn"][m] / pop["T"][m]
        out[c] = {"median": float(np.median(r)), "q25": float(np.percentile(r, 25)), "q75": float(np.percentile(r, 75)), "flights": int(m.sum())}
    return out


def data_way_out_rate():
    z = json.loads(mm.OUT_BACK.parent.joinpath("relief80dep_out_back_turns.json").read_text())["terrains"]
    return {c: {"per_100km": z[mm.TERR_LONG[c]]["rates"]["way_out"]["excluded"]["per_100km"], "band": z[mm.TERR_LONG[c]]["rates"]["way_out"]["excluded"]["band"],
                "n_flights": z[mm.TERR_LONG[c]]["rates"]["way_out"]["excluded"]["n_flights"]} for c in TERR}


def setup():
    cache, pop = mk.setup()
    G["rho_pool"] = [np.flatnonzero((pop["ti"] == t) & np.isfinite(pop["rho"])) for t in range(3)]
    G["uh"] = json.loads((cache / "uh.json").read_text()) if (cache / "uh.json").exists() else None
    cal = json.loads((cache / "calibration_k.json").read_text())["families"]["K"]["terrains"]
    G["parK"] = {c: {"kappa": cal[c]["kappa"], "ld": cal[c]["ld"], "lam": cal[c]["lam"]} for c in TERR}
    f = cache / "calibration_r3.json"
    G["lam_ret"] = {c: v["lam_ret"] for c, v in json.loads(f.read_text())["terrains"].items()} if f.exists() else {c: G["parK"][c]["lam"] for c in TERR}
    G["clock_exp"] = exp_tables(G["clock"])
    f4 = cache / "calibration_r4.json"
    G["par4"] = {fam: {c: {"kappa": v["terrains"][c]["kappa"], "ld": v["terrains"][c]["ld"], "lam": v["terrains"][c]["lam"]} for c in TERR} for fam, v in json.loads(f4.read_text())["families"].items()} if f4.exists() else {}
    return cache, pop


def exp_tables(tabs):
    """Quantile tables of EXPONENTIAL glide and break durations with the means of the measured tables (mean of a quantile function = integral over u in [0, 1], trapezoid): {code: (qg, qb)}, and the means in G."""
    u = np.arange(20001) / 20000.0
    u[-1] = 1.0 - 1.0 / 40000.0
    out, means = {}, {}
    for c, (qg, qb) in tabs.items():
        mg, mb = float(np.trapezoid(qg, dx=1 / 20000.0)), float(np.trapezoid(qb, dx=1 / 20000.0))
        e = -np.log(1.0 - u)
        e = e / np.trapezoid(e, dx=1 / 20000.0)
        out[c] = (mg * e, mb * e)
        means[c] = (mg, mb)
    G["clock_means"] = means
    return out


def draw_rho(i):
    pop = G["pop"]
    ti, fid = int(pop["ti"][i]), int(pop["fid"][i])
    pool = G["rho_pool"][ti]
    j = pool[int(np.random.default_rng(np.random.SeedSequence([SEED0, 55, fid])).integers(len(pool)))]
    return float(pop["rho"][j])


# round 4 rungs: K3 = K2 without beta, with exponential glide / break durations (same means) and one lambda; K3s calibrated on short range; K3s-noW without the wind drift (ground speeds)
RUNGS4 = ("K3", "K3s", "K3s-noW")
RUNGS5 = ("K4", "K4-loiter", "K4-noW", "K4-nohome", "K4-noflip", "K4L-noW", "K4L-noflip")  # round 5 (minimal_r5.py)
RUNG4 = {"K3": "K3", "K3s": "K3s", "K3s-noW": "K3sW"}  # rung -> calibration family of calibration_r4.json


def sim_flight3(i, rung, lam_ret=None):
    """(x, y, glide, t_home, n_arr, rho drawn) of flight i under K2 / K2-lam / K3 / K3s / K3s-noW."""
    pop = G["pop"]
    ti, fid, T = int(pop["ti"][i]), int(pop["fid"][i]), float(pop["T"][i])
    code = TERR[ti]
    m = G["measured"][code]
    r4 = rung in RUNG4
    qg, qb = (G["clock_exp"] if r4 else G["clock"])[code]
    p = G["par4"][RUNG4[rung]][code] if r4 else G["parK"][code]
    wind = rung != "K3s-noW"
    phi0 = np.nan
    if not r4:
        wx_, wy_ = mk.wind_at(*pop["wind"][i], max(float(pop["t_dep"][i]), 1.0))
        phi0 = float(np.arctan2(wy_, wx_) + mk.draw_beta(G["beta"], ti, int(pop["wcls"][i]), bool(pop["own"][i]), fid))
    rho = draw_rho(i)
    lr = p["lam"] if (rung == "K2" or r4) else (G["lam_ret"][code] if lam_ret is None else lam_ret)
    seed = int(np.random.SeedSequence([SEED0, fid]).generate_state(1)[0])
    vg, vb = (m["v_g_air"], m["v_b_air"]) if wind else (m["v_g"], m["v_b"])
    wx, wy = (pop["wind"][i][4], pop["wind"][i][5]) if wind else (0.0, 0.0)
    x, y, g, t_home, n_arr = kmc3(seed, T, vg, vb, p["kappa"], p["ld"], p["lam"], lr, phi0, qg, qb, rho, G["uh"][code]["u_h"], wx, wy)
    return x, y, g, t_home, n_arr, rho


# ------------------------------------------------------------------------------------------------------------ calibration of lambda_ret
def way_out_counts(x, y, n, t_dep):
    """(turn-backs, route length m) of the way out without the 5 km around the farthest fix (out_back_turns.part_counts 'out_ex') of a simulated track."""
    t = np.arange(n + 1, dtype=float)
    k = tb.coarse(t, x[:n + 1], y[:n + 1])
    px, py, pt = x[:n + 1][k], y[:n + 1][k], t[k]
    s = tb.arc(px, py)
    s_tb, _, _ = tb.turnbacks(px, py)
    i = int(np.searchsorted(pt, t_dep, side="right"))
    if not 0 < i < len(pt):
        return 0, 0.0, 0
    f = (t_dep - pt[i - 1]) / (pt[i] - pt[i - 1]) if pt[i] > pt[i - 1] else 0.0
    s_dep = s[i - 1] + f * (s[i] - s[i - 1])
    got = obt.part_counts(s_dep, obt.far_arc(s, px, py), float(s[-1]), s_tb)["out_ex"]
    d = np.hypot(px - px[0], py - py[0])
    rho = min(d[-1] / d.max(), 1.0)
    return got[0], got[1], int(rho < 0.2)


def cal3_chunk(job):
    idx, lam_ret = job
    n = L = 0.0
    for i in idx:
        x, y, g, t_home, n_arr, rho = sim_flight3(i, "K2-lam", lam_ret)
        a, b, ret = way_out_counts(x, y, len(x) - 1, float(G["pop"]["t_dep"][i]))
        if ret:
            n += a
            L += b
    return n, L


def stage_calibrate(workers):
    cache, pop = setup()
    assert G["uh"] is not None, "run --stage uh first"
    t0 = time.time()
    tg = data_way_out_rate()
    rng = np.random.default_rng(SEED0 + 3)
    cal_idx = {}
    for t, c in enumerate(TERR):  # flights of the terrain whose drawn rho < 0.2 (the cap keeps the evaluation short)
        ok = np.array([i for i in np.flatnonzero(pop["ti"] == t)[: 40000] if draw_rho(i) < 0.2])
        cal_idx[c] = np.sort(rng.choice(ok, min(len(ok), 2500), replace=False))
    f = cache / "calibration_r3.json"
    res = {"terrains": {}, "target": tg, "source": f"{mm.OUT_BACK.parent / 'relief80dep_out_back_turns.json'} terrains.<name>.rates.way_out.excluded.per_100km (returned flights, rho < 0.2, way out without the 5 km around the farthest fix)"}
    mk.kmc2(1, 100.0, 10.0, 2.0, 3.0, 1.0, 0.01, np.nan, G["clock"]["LL"][0], G["clock"]["LL"][1], -1.0, 1.0, 1.0, 0.0, False)
    kmc3(1, 1000.0, 10.0, 2.0, 3.0, 1.0, 0.01, 0.01, np.nan, G["clock"]["LL"][0], G["clock"]["LL"][1], 0.1, 3.0, 0.0, 0.0)
    with get_context("fork").Pool(workers) as pool:
        for c in TERR:
            idx = cal_idx[c]

            def rate(lr):
                r = pool.map(cal3_chunk, [(idx[a:a + 100], float(lr)) for a in range(0, len(idx), 100)], chunksize=1)
                n, L = sum(x[0] for x in r), sum(x[1] for x in r)
                return 1e5 * n / L if L > 0 else np.nan

            r0 = tg[c]["per_100km"]
            sol = optimize.least_squares(lambda p: [np.log(max(rate(np.exp(p[0])), 1e-9)) - np.log(r0)], [np.log(r0 / 100.0 / 2)], bounds=([np.log(1e-5)], [np.log(2.0)]), diff_step=0.1, max_nfev=15)
            lr = float(np.exp(sol.x[0]))
            res["terrains"][c] = {"lam_ret": lr, "lam_K0": G["parK"][c]["lam"], "rate_sim": rate(lr), "rate_data": r0, "rate_band": tg[c]["band"], "flights": int(len(idx)), "nfev": int(sol.nfev)}
            print(c, f"lambda_ret {lr:.5f}/km (K0 lambda {G['parK'][c]['lam']:.5f})  sim way-out rate {res['terrains'][c]['rate_sim']:.2f} data {r0:.2f} /100 km  {time.time() - t0:.0f} s", flush=True)
            f.write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------------------ sim
def sim_chunk3(job):
    rung, k, idx = job
    out = G["cache"] / "sim" / rung / f"chunk_{k:05d}.npz"
    if out.exists():
        return k, 0
    acc, ob_acc = es.Acc(), {"out": es.Acc(), "back": es.Acc()}
    pop = G["pop"]
    ratio, thome, ti_l, cls_l = [], [], [], []
    stub = {"cls": 0, "V": None, "n_after": 0, "L_after": 0.0, "reach50": False, "comeback": None}
    for i in idx:
        x, y, g, t_home, n_arr, rho = sim_flight3(i, rung)
        T = float(pop["T"][i])
        t_dep = float(pop["t_dep"][i])
        n = len(x) - 1
        st = es.flight_stats(x, y, g, n, t_dep)
        ti = int(pop["ti"][i])
        acc.add_flight(ti, st, -1, False)
        if st["cls"] == 2:
            for name, pc in zip(("out", "back"), mm.back_out_pieces(x, y, g, min(n, n_arr), t_dep)):
                if pc is not None:
                    ob_acc[name].add_flight(ti, dict(stub, alpha=pc), -1, False)
        ratio.append(min(n_arr, T) / T)
        thome.append(t_home / T if t_home >= 0 else np.nan)
        ti_l.append(ti)
        cls_l.append(st["cls"])
    for a in (acc, *ob_acc.values()):
        a.close()
    tmp = out.with_name(out.stem + "_tmp.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tmp, M=acc.M, F=acc.F, cnt=acc.cnt, rate=acc.rate, V=acc.V, ratio=np.array(ratio), thome=np.array(thome), ti=np.array(ti_l), cls=np.array(cls_l), T=pop["T"][idx],
                        M_out=ob_acc["out"].M, F_out=ob_acc["out"].F, cnt_out=ob_acc["out"].cnt, M_back=ob_acc["back"].M, F_back=ob_acc["back"].F, cnt_back=ob_acc["back"].cnt)
    tmp.rename(out)
    return k, len(idx)


def stage_sim(workers, rungs):
    cache, pop = setup()
    assert G["uh"] is not None and (cache / "calibration_r3.json").exists(), "run --stage uh and --stage calibrate first"
    sub = ld.subsample(pop, mm.FRAC)
    jobs = [(r, k, sub[a:a + mm.BATCH]) for r in rungs for k, a in enumerate(range(0, len(sub), mm.BATCH))]
    jobs = [j for j in jobs if not (cache / "sim" / j[0] / f"chunk_{j[1]:05d}.npz").exists()]
    print(f"{len(sub)} flights, rungs {rungs}, {len(jobs)} chunks to do", flush=True)
    kmc3(1, 1000.0, 10.0, 2.0, 3.0, 1.0, 0.01, 0.01, np.nan, G["clock"]["LL"][0], G["clock"]["LL"][1], 0.1, 3.0, 0.0, 0.0)
    t0 = time.time()
    with get_context("fork").Pool(workers) as pool:
        for n, _ in enumerate(pool.imap_unordered(sim_chunk3, jobs), 1):
            if n % 20 == 0 or n == len(jobs):
                print(f"sim [{n}/{len(jobs)}] {(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------------------------------------------------ analysis and figure
def stage_analysis():
    cache, pop = setup()
    res = json.loads((mm.OUT / "minimal.json").read_text())
    min_f = res["min_flights_per_lag"]
    data = {(c, w): mm.data_curve(c, w) for c in TERR for w in ("all", "open")}
    res["round3"] = {"u_h": G["uh"], "lambda_ret": json.loads((cache / "calibration_r3.json").read_text()), "tturn_over_T_data_rho_lt_0.2": data_returned_tturn(pop), "emergent_tturn_over_T": {}}
    for rung in RUNGS3 + RUNGS4 + RUNGS5:
        r = mm.read_rung(cache, rung)
        if r is None:
            continue
        z = [np.load(f) for f in sorted((cache / "sim" / rung).glob("chunk_?????.npz"))]
        thome = np.concatenate([a["thome"] for a in z])
        res["rungs"][rung] = {"flights": int(r["cnt"].sum()), "chunks": r["chunks"], "cells": {}}
        for t, c in enumerate(TERR):
            for w, rows in (("all", [es.cell(t, 0), es.cell(t, 1), es.cell(t, 2)]), ("open", [es.cell(t, 0)])):
                lags, a = mm.alpha_flight(r["M"], r["F"], rows, min_f)
                res["rungs"][rung]["cells"][f"{c}/{w}"] = {"flights": int(r["cnt"][rows].sum()), "lags": lags.tolist(), "alpha": [None if not np.isfinite(v) else float(v) for v in a],
                                                           "vs_data": mm.compare(lags, a, data[(c, w)])}
            m = r["ti"] == t
            arr = r["ratio"][m]
            res["early"][rung] = res["early"].get(rung, {})
            res["early"][rung][c] = {"flights": int(m.sum()), "share_early": float((arr * r["T"][m] < r["T"][m] - mm.EARLY_S).mean()),
                                     "median_arrival_over_T": float(np.median(arr[arr < 1.0])) if (arr < 1.0).any() else None, "share_open": float((r["cls"][m] == 0).mean()),
                                     "share_returned": float((r["cls"][m] == 2).mean()), "share_home_phase": float(np.isfinite(thome[m]).mean())}
            tt = thome[m & (r["cls"] == 2)]
            tt = tt[np.isfinite(tt)]
            res["round3"]["emergent_tturn_over_T"].setdefault(rung, {})[c] = ({"median": float(np.median(tt)), "q25": float(np.percentile(tt, 25)), "q75": float(np.percentile(tt, 75)), "flights": int(len(tt))}
                                                                              if len(tt) else {"median": None, "q25": None, "q75": None, "flights": 0})
            ob_ = {}
            for part in ("out", "back"):
                lg, a = mm.alpha_flight(r[f"M_{part}"], r[f"F_{part}"], [es.cell(t, 0)], max(min_f // 2, 10))
                j = list(lg).index(mm.LAG_HI) if mm.LAG_HI in set(lg.tolist()) else None
                ob_[part] = {"flights": int(r[f"cnt_{part}"][es.cell(t, 0)]), "alpha_9350": None if j is None else float(a[j]), "lags": lg.tolist(), "alpha": [float(v) for v in a]}
            res["out_back"].setdefault(rung, {})[c] = ob_
    res["params"]["rungs"] = list(res["rungs"])
    (mm.OUT / "minimal.json").write_text(json.dumps(res, indent=1))


def stage_figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from common import palette as pal

    res = json.loads((mm.OUT / "minimal.json").read_text())
    tcol = (pal.TERRAIN["lowland"], pal.TERRAIN["low"], pal.TERRAIN["high"])
    style = {"K1": ("0.5", "--", "K1 (t_turn drawn)"), "K2": ("#b0303a", "-", "K2 (turn home from the model)"), "K2-lam": ("#1f5fa8", "-", r"K2-lam (+ $\lambda_{ret}$)")}
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True, sharey=True)
    for j, c in enumerate(TERR):
        for i, w in enumerate(("all", "open")):
            ax = axs[i, j]
            d = res["data"][f"{c}/{w}"]
            ax.fill_between(d["lags"], d["lo"], d["hi"], color=tcol[j], alpha=0.35, lw=0)
            ax.plot(d["lags"], d["alpha"], color=tcol[j], lw=2.2, label="data (90% band)")
            for r, (col, ls, lab) in style.items():
                cell = res["rungs"][r]["cells"][f"{c}/{w}"]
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
        fig.savefig(mm.OUT / f"minimal_alpha_r3.{ext}", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("uh", "calibrate", "sim", "analysis", "figure"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--rungs", default=",".join(RUNGS3))
    a = ap.parse_args()
    t0 = time.time()
    if a.stage == "uh":
        u = measure_uh()
        (mm.cache_dir() / "uh.json").write_text(json.dumps(u, indent=1))
        for c, v in u.items():
            print(c, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items() if k != "source"})
    elif a.stage == "calibrate":
        stage_calibrate(a.workers)
    elif a.stage == "sim":
        stage_sim(a.workers, a.rungs.split(","))
    elif a.stage == "analysis":
        stage_analysis()
    else:
        stage_figure()
    print(f"{a.stage} done, {time.time() - t0:.0f} s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f} MB", flush=True)


if __name__ == "__main__":
    sys.exit(main())
