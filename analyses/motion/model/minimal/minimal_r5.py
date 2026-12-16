"""Round 5 (final model) of the minimal walk: K4 and its ablations.

K4 = K3 (uniform initial course, exponential clock with the measured means, wind drift with air speeds, heading = course + bounded wiggle, turn-backs in glides) with
(a) lambda = 0 in LL; (b) one common l_d = 1.25 km for all terrains, kappa (and lambda in LM, HM) recalibrated on the same targets C(1 km), C(10 km), ground turn-back rate of the open
flights (no home; in LL kappa is fitted on C(1), C(10) and the rate is only reported); (c) a home leg without loiter: after the turn (rule of K2/K3 with u_h) the walker moves straight to the
take-off at net speed exactly u_h (no clock states, no drift), the flight ends at the arrival (d <= rho * d_max) or at T. A break that starts after the turn aims at the take-off (fix).
Ablations: K4-loiter (K3's home leg: straight at normal speeds with the drift, loiter at the arrival; same parameters) | K4-noW (no drift, ground speeds, recalibrated) |
K4-nohome (no home phase, every flight walks until T; same parameters) | K4-noflip (lambda = 0 everywhere, kappa recalibrated on C only).
Bands: 90% of alpha*(tau) of K4 by bootstrap over the simulated flights of each terrain (200 draws, flights resampled with replacement, the open cell keeps the open ones of the resample).

    MOTION_POPULATION=relief80 common/memguard.sh 8 .venv/bin/python -m analyses.motion.model.minimal.minimal_r5 --stage calibrate --workers 7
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

from analyses.motion.decomposition import aggregate as agg
from analyses.motion.decomposition import objects as ob
from analyses.motion.model import estimate as es
from analyses.motion.model import ladder as ld
from analyses.motion.model.minimal import minimal as mm
from analyses.motion.model.minimal import minimal_k as mk
from analyses.motion.model.minimal import minimal_r3 as m3
from analyses.motion.model.minimal import minimal_r4 as m4

G = mm.G
TERR = mm.TERR
SEED0 = mm.SEED0
LD = 1.25  # km, common to all terrains
KMS = (1.0, 3.0, 10.0, 20.0)
mk.KM = KMS
RUNGS5 = m3.RUNGS5
# rung: (parameter family, home mode: 0 u_h leg / 1 loiter / -1 none, wind)
RUNG5 = {"K4": ("K4", 0, 1), "K4-loiter": ("K4", 1, 1), "K4-noW": ("K4nW", 0, 0), "K4-nohome": ("K4", -1, 1), "K4-noflip": ("K4nf", 0, 1),
          "K4L-noW": ("K4nW", 1, 0), "K4L-noflip": ("K4nf", 1, 1)}  # K4L-*: ablations of the final model K4-loiter (loiter home leg)
# family: (calibration rung (no home; K3-cal = wind, K3sW-cal = no wind), lambda free per terrain)
FAMILIES5 = {"K4": ("K3-cal", {"LL": False, "LM": True, "HM": True}), "K4nW": ("K3sW-cal", {"LL": False, "LM": True, "HM": True}), "K4nf": ("K3-cal", {"LL": False, "LM": False, "HM": False})}
TOL = mk.TOL
BOOT = 200


# ------------------------------------------------------------------------------------------------------------ the simulator
@njit(cache=True)
def kmc4(seed, T, vg, vb, kappa, ld_km, lam, phi0, qg, qb, rho, u_h, wx, wy, loiter_mode):
    """As `minimal_r3.kmc3` (heading phi + delta, turn-backs, turn home at the first second with d (1 - rho) >= u_h (T - t), rho >= 0.8: no home) with two home legs. loiter_mode False: after the
    turn the walker moves straight to the take-off at net speed exactly u_h per second (no clock, no drift, glide flag True), the flight ends at the arrival (d <= rho * d_max) or at T. loiter_mode True:
    straight at the normal speeds with the drift (glides and breaks aim at the take-off), loiter at the arrival (position fixed until T).
    Returns x, y (m), glide flags at t = 0 .. N, t_home (-1: none), n_arr (arrival second, N + 1 if never) and n (last second: the arrival for the u_h leg, else N)."""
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
    n = N
    can_home = rho < 0.8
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
        if homing and not loiter_mode:
            if d0 <= 0.0:
                n_arr = i
                n = i
                break
            step = min(u_h, d0)
            x[i] = x[i - 1] - step * x[i - 1] / d0
            y[i] = y[i - 1] - step * y[i - 1] / d0
            if d0 - step <= rho * dmax:
                n_arr = i
                n = i
                break
            continue
        glide[i] = in_glide
        v = vb
        if in_glide:
            v = vg
            ds = vg / 1000.0
            delta += -np.sin(delta) / ld_km * ds + np.sqrt(2.0 * ds / (kappa * ld_km)) * xi
            if homing:
                th = np.arctan2(-y[i - 1], -x[i - 1])
            else:
                if u < 1.0 - np.exp(-lam * ds):
                    phi += np.pi
                th = phi + delta
        elif homing:
            th = np.arctan2(-y[i - 1], -x[i - 1])
        x[i] = x[i - 1] + v * np.cos(th) + wx
        y[i] = y[i - 1] + v * np.sin(th) + wy
        d = np.sqrt(x[i] * x[i] + y[i] * y[i])
        if d > dmax:
            dmax = d
        if homing and d <= rho * dmax:
            n_arr = i
            loiter = True
    return x, y, glide, t_home, n_arr, n


def sim_flight4(i, rung):
    """(x, y, glide, t_home, n_arr, n, rho drawn) of flight i under a K4 rung."""
    pop = G["pop"]
    ti, fid, T = int(pop["ti"][i]), int(pop["fid"][i]), float(pop["T"][i])
    code = TERR[ti]
    m = G["measured"][code]
    fam, hmode, wind = RUNG5[rung]
    qg, qb = G["clock_exp"][code]
    p = G["par5"][fam][code]
    rho = m3.draw_rho(i)
    if hmode < 0:
        rho = 1.0
    seed = int(np.random.SeedSequence([SEED0, fid]).generate_state(1)[0])
    vg, vb = (m["v_g_air"], m["v_b_air"]) if wind else (m["v_g"], m["v_b"])
    wx, wy = (pop["wind"][i][4], pop["wind"][i][5]) if wind else (0.0, 0.0)
    x, y, g, t_home, n_arr, n = kmc4(seed, T, vg, vb, p["kappa"], p["ld"], p["lam"], np.nan, qg, qb, rho, G["uh"][code]["u_h"], wx, wy, hmode == 1)
    return x, y, g, t_home, n_arr, n, rho


def setup():
    cache, pop = m3.setup()
    f = cache / "calibration_r5.json"
    G["par5"] = {fam: {c: {"kappa": t["kappa"], "ld": LD, "lam": t["lam"]} for c, t in v["terrains"].items()} for fam, v in json.loads(f.read_text())["families"].items()} if f.exists() else {}
    return cache, pop


# ------------------------------------------------------------------------------------------------------------ calibration
def stage_calibrate(workers):
    cache, pop = m3.setup()
    t0 = time.time()
    sub = ld.subsample(pop, mm.FRAC_CAL, seed=SEED0 + 2)
    G["cal_idx"] = {code: sub[pop["ti"][sub] == t] for t, code in enumerate(TERR)}
    tg = mm.data_targets()
    dc = m4.data_c()
    f = cache / "calibration_r5.json"
    res = json.loads(f.read_text()) if f.exists() else {"families": {}}
    res.update({"l_d_km": LD, "data_C": dc, "rate_data": {c: tg[c]["rate"] for c in TERR}, "targets": "C(1 km), C(10 km) and the ground turn-back rate (lambda free) of the open flights, no home, uniform phi0, exponential clock"})
    mk.kmc2(1, 100.0, 10.0, 2.0, 3.0, 1.0, 0.01, np.nan, G["clock"]["LL"][0], G["clock"]["LL"][1], -1.0, 1.0, 1.0, 0.0, False)

    def resid(c, r, code, with_rate):
        out = [(c[0] - dc[code]["1.0"]) / TOL["C"], (c[2] - dc[code]["10.0"]) / TOL["C"]]
        if with_rate:
            out.append((np.log(max(r, 1e-9)) - np.log(tg[code]["rate"])) / TOL["rate"])
        return out

    with get_context("fork").Pool(workers) as pool:
        for fam, (rung, lam_free) in FAMILIES5.items():
            if fam in res["families"]:
                continue
            res["families"][fam] = {"rung": rung, "terrains": {}}
            for code in TERR:
                free_l = lam_free[code]
                rate0 = tg[code]["rate"] / 100.0
                grid = []
                for kap in (1.5, 3.0, 6.0, 12.0, 25.0):
                    for lam in (list(rate0 * np.array([1.0, 3.0])) if free_l else [0.0]):
                        c, r, no, nf = mk.cal_eval(pool, code, kap, LD, lam, rung)
                        grid.append({"kappa": kap, "lam": float(lam), "C": c, "rate": r, "open": no})
                ok = [g for g in grid if np.isfinite(g["C"][0]) and np.isfinite(g["C"][2]) and np.isfinite(g["rate"])]
                best = min(ok, key=lambda g: sum(v * v for v in resid(g["C"], g["rate"], code, free_l)))
                x0 = np.log([best["kappa"], max(best["lam"], 1e-6)])

                def fun(p):
                    lam = float(np.exp(p[1])) if free_l else 0.0
                    c, r, _, _ = mk.cal_eval(pool, code, float(np.exp(p[0])), LD, lam, rung)
                    return resid([v if np.isfinite(v) else 0.0 for v in c], r if np.isfinite(r) else 1e-9, code, free_l)

                if free_l:
                    sol = optimize.least_squares(fun, x0, bounds=(np.log([0.05, 1e-6]), np.log([200.0, 1.0])), diff_step=0.05, max_nfev=15)
                    kap, lam = (float(v) for v in np.exp(sol.x))
                else:
                    sol = optimize.least_squares(lambda p: fun([p[0], 0.0]), x0[:1], bounds=([np.log(0.05)], [np.log(200.0)]), diff_step=0.05, max_nfev=15)
                    kap, lam = float(np.exp(sol.x[0])), 0.0
                c, r, no, nf = mk.cal_eval(pool, code, kap, LD, lam, rung)
                res["families"][fam]["terrains"][code] = {"kappa": kap, "lam": lam, "lam_free": free_l, "C_sim": {str(k): v for k, v in zip(KMS, c)}, "rate_sim": r, "open_flights": no, "flights": nf,
                                                          "nfev": int(sol.nfev), "grid": grid}
                print(fam, code, f"kappa {kap:.2f} lambda {lam:.5f}/km  C(1/3/10/20) " + "/".join(f"{v:.3f}" for v in c) + " (data " + "/".join(f"{dc[code][str(k)]:.3f}" for k in KMS) + f")  rate {r:.2f} (data {tg[code]['rate']:.2f})  {time.time() - t0:.0f} s", flush=True)
                f.write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------------------ sim
def sim_chunk5(job):
    rung, k, idx = job
    out = G["cache"] / "sim" / rung / f"chunk_{k:05d}.npz"
    if out.exists():
        return k, 0
    acc, ob_acc = es.Acc(), {"out": es.Acc(), "back": es.Acc()}
    pop = G["pop"]
    ratio, thome, ti_l, cls_l, pf, pn, ps, pT = [], [], [], [], [], [], [], []
    stub = {"cls": 0, "V": None, "n_after": 0, "L_after": 0.0, "reach50": False, "comeback": None}
    for i in idx:
        x, y, g, t_home, n_arr, n, rho = sim_flight4(i, rung)
        T = float(pop["T"][i])
        t_dep = float(pop["t_dep"][i])
        st = es.flight_stats(x, y, g, n, t_dep)
        ti = int(pop["ti"][i])
        acc.add_flight(ti, st, -1, False)
        if st["alpha"] is not None and st["cls"] >= 0:
            pf.append(i)
            pn.append(st["alpha"][0])
            ps.append(st["alpha"][1])
            pT.append(st["alpha"][2])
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
    K, NO = len(es.LAGS), es.NOBJ
    np.savez_compressed(tmp, M=acc.M, F=acc.F, cnt=acc.cnt, rate=acc.rate, V=acc.V, ratio=np.array(ratio), thome=np.array(thome), ti=np.array(ti_l), cls=np.array(cls_l), T=pop["T"][idx], fi=np.array(idx),
                        pf=np.array(pf, int), pn=np.array(pn).reshape(-1, K), ps=np.array(ps).reshape(-1, NO, K), pT=np.array(pT),
                        M_out=ob_acc["out"].M, F_out=ob_acc["out"].F, cnt_out=ob_acc["out"].cnt, M_back=ob_acc["back"].M, F_back=ob_acc["back"].F, cnt_back=ob_acc["back"].cnt)
    tmp.rename(out)
    return k, len(idx)


def stage_sim(workers, rungs):
    cache, pop = setup()
    sub = ld.subsample(pop, mm.FRAC)
    jobs = [(r, k, sub[a:a + mm.BATCH]) for r in rungs for k, a in enumerate(range(0, len(sub), mm.BATCH))]
    jobs = [j for j in jobs if not (cache / "sim" / j[0] / f"chunk_{j[1]:05d}.npz").exists()]
    print(f"{len(sub)} flights, rungs {rungs}, {len(jobs)} chunks to do", flush=True)
    kmc4(1, 1000.0, 10.0, 2.0, 3.0, 1.0, 0.01, np.nan, G["clock_exp"]["LL"][0], G["clock_exp"]["LL"][1], 0.1, 3.0, 0.0, 0.0, False)
    t0 = time.time()
    with get_context("fork").Pool(workers) as pool:
        for n, _ in enumerate(pool.imap_unordered(sim_chunk5, jobs), 1):
            if n % 20 == 0 or n == len(jobs):
                print(f"sim [{n}/{len(jobs)}] {(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------------------------------------------------ analysis
def bootstrap_band(rung, min_f):
    """{cell: {lags, alpha, lo, hi}} of the rung: alpha*(tau) of the flights of each terrain resampled with replacement (BOOT draws); the open cell is the open flights of the resample."""
    cache = mm.cache_dir()
    zs = [np.load(f) for f in sorted((cache / "sim" / rung).glob("chunk_?????.npz"))]
    fi = np.concatenate([z["fi"] for z in zs])
    ti = np.concatenate([z["ti"] for z in zs])
    cls = np.concatenate([z["cls"] for z in zs])
    pf = np.concatenate([z["pf"] for z in zs])
    pn = np.concatenate([z["pn"] for z in zs])
    ps = np.concatenate([z["ps"] for z in zs])
    pT = np.concatenate([z["pT"] for z in zs])
    K, NO = len(es.LAGS), es.NOBJ
    out = {}
    for t, c in enumerate(TERR):
        sel = np.flatnonzero((ti == t) & (cls >= 0))
        fl = fi[sel]
        pos = {int(f): j for j, f in enumerate(fl)}
        keep = np.array([int(f) in pos for f in pf])
        cell = np.array([pos[int(f)] for f in pf[keep]])
        chunk = {"flight_id": pf[keep], "n": pn[keep], "sum2": ps[keep], "T": pT[keep]}
        M, _, _, _, _ = agg.stream([chunk], cell, np.empty(0, int), np.inf, agg.SUPPORT, len(fl), n_objects=NO, load=lambda f: f)
        okp = (pn[keep] > 0) & (pT[keep][:, None] >= es.LAGS / agg.SUPPORT)
        Fl = np.zeros((len(fl), K))
        np.add.at(Fl, cell, okp)
        is_open = (cls[sel] == 0).astype(float)
        rng = np.random.default_rng(np.random.SeedSequence([SEED0, 91, t]))
        W = rng.multinomial(len(fl), np.full(len(fl), 1.0 / len(fl)), size=BOOT).astype(np.float64)
        for w, mask in (("all", np.ones(len(fl))), ("open", is_open)):
            rows = np.vstack([mask @ M, (W * mask) @ M])
            F0 = mask @ Fl
            logs = agg.chain(rows, F0, min_f, NO)
            al = agg.alpha_of(logs)[:, :, ob.OBJECTS.index("flight")]
            lo, hi = np.nanpercentile(al[1:], [5, 95], axis=0)
            out[f"{c}/{w}"] = {"lags": es.LAGS[:logs.shape[1]].tolist(), "alpha": al[0].tolist(), "lo": lo.tolist(), "hi": hi.tolist(), "n_flights": int(mask.sum())}
    return out


def final_numbers(res):
    """Numbers of the final model K4-loiter per cell and per terrain, for the report."""
    cache = mm.cache_dir()
    meas = json.loads((cache / "measured.json").read_text())["terrains"]
    uh = json.loads((cache / "uh.json").read_text())
    cal = json.loads((cache / "calibration_r5.json").read_text())["families"]["K4"]["terrains"]
    means = res["round4"]["clock_means_s"]
    out = {"model": "K4-loiter", "tau_range_s": [mm.TAU_MIN, mm.LAG_HI], "cells": {}, "params": {}}
    for cell, c in res["rungs"]["K4-loiter"]["cells"].items():
        v = c["vs_data"]
        b = res["round5"]["band_loiter"][cell]
        d = res["data"][cell]
        j, jd = b["lags"].index(mm.LAG_HI), d["lags"].index(mm.LAG_HI)
        out["cells"][cell] = {"max_abs_delta_tau_ge_300": v["tau_ge_300"]["max_abs_delta"], "share_in_data_band_tau_ge_300": v["tau_ge_300"]["share_inside"],
                              "alpha_9350_sim": b["alpha"][j], "alpha_9350_sim_band": [b["lo"][j], b["hi"][j]], "half_width_sim": (b["hi"][j] - b["lo"][j]) / 2,
                              "alpha_9350_data": d["alpha"][jd], "alpha_9350_data_band": [d["lo"][jd], d["hi"][jd]], "half_width_data": (d["hi"][jd] - d["lo"][jd]) / 2}
    out["HM_all_alpha_14030"] = res["rungs"]["K4-loiter"]["cells"]["HM/all"]["vs_data"].get("alpha_14030")
    ob = res["out_back"]["K4-loiter"]["HM"]
    out["falsifier_HM_alpha_9350"] = {"sim_out": ob["out"]["alpha_9350"], "sim_back": ob["back"]["alpha_9350"], "data": {"out": 0.674, "back": 0.630, "open": 0.843}}
    out["emergent_tturn_over_T"] = {"sim": res["round3"]["emergent_tturn_over_T"]["K4-loiter"], "data": res["round3"]["tturn_over_T_data_rho_lt_0.2"]}
    for c in TERR:
        out["params"][c] = {"v_g_air": meas[c]["v_g_air"], "v_b_air": meas[c]["v_b_air"], "mean_glide_s": means[c]["glide"], "mean_break_s": means[c]["break"],
                            "kappa": cal[c]["kappa"], "l_d_km": LD, "lambda_per_km": cal[c]["lam"], "u_h": uh[c]["u_h"]}
    return out


def stage_analysis():
    m3.stage_analysis()  # point curves, early, emergent t_turn / T, out / back of every rung present (K2 ... K4)
    cache = mm.cache_dir()
    res = json.loads((mm.OUT / "minimal.json").read_text())
    cal = json.loads((cache / "calibration_r5.json").read_text())
    res["round5"] = {"l_d_km": LD, "calibration": {fam: {"rung": v["rung"], "terrains": {c: {k: x for k, x in t.items() if k != "grid"} for c, t in v["terrains"].items()}} for fam, v in cal["families"].items()},
                     "data_C": cal["data_C"], "rate_data": cal["rate_data"], "k4_vs_k3": {}, "band": {}, "band_half_width_9350": {}}
    for cell, c4 in res["rungs"]["K4"]["cells"].items():
        for other in ("K3",):
            a3 = res["rungs"][other]["cells"][cell]["vs_data"]["tau_ge_300"]["max_abs_delta"]
            a4 = c4["vs_data"]["tau_ge_300"]["max_abs_delta"]
            res["round5"]["k4_vs_k3"][cell] = {"K3": a3, "K4": a4, "K4_minus_K3": a4 - a3}
    for key, rung in (("", "K4"), ("_loiter", "K4-loiter")):
        band = bootstrap_band(rung, res["min_flights_per_lag"])
        res["round5"]["band" + key] = band
        res["round5"]["band_half_width_9350" + key] = {}
        for cell, b in band.items():
            if mm.LAG_HI in b["lags"]:
                j = b["lags"].index(mm.LAG_HI)
                res["round5"]["band_half_width_9350" + key][cell] = {"half_width": (b["hi"][j] - b["lo"][j]) / 2, "alpha": b["alpha"][j], "lo": b["lo"][j], "hi": b["hi"][j]}
    res["final_numbers"] = final_numbers(res)
    (mm.OUT / "minimal_final_numbers.json").write_text(json.dumps(res["final_numbers"], indent=1))
    (mm.OUT / "minimal.json").write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------------------ figures
def _fig(res, curves, name, band_for=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from common import palette as pal

    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 10, "axes.linewidth": 0.8, "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    tcol = (pal.TERRAIN["lowland"], pal.TERRAIN["low"], pal.TERRAIN["high"])
    fig, axs = plt.subplots(2, 3, figsize=(12 / 2.54, 7 / 2.54), sharex=True, sharey=True)
    for j, c in enumerate(TERR):
        for i, w in enumerate(("all", "open")):
            ax = axs[i, j]
            d = res["data"][f"{c}/{w}"]
            ax.fill_between(d["lags"], d["lo"], d["hi"], color=tcol[j], alpha=0.35, lw=0, label="data")
            ax.plot(d["lags"], d["alpha"], color=tcol[j], lw=1.6)
            for r, col, ls, lab in curves:
                if r == band_for:
                    b = res["round5"]["band" + ("_loiter" if band_for == "K4-loiter" else "")][f"{c}/{w}"]
                    ax.fill_between(b["lags"], b["lo"], b["hi"], color=col, alpha=0.25, lw=0)
                    ax.plot(b["lags"], b["alpha"], color=col, ls=ls, lw=1.6, label=lab)
                else:
                    cell = res["rungs"][r]["cells"][f"{c}/{w}"]
                    ax.plot(cell["lags"], [np.nan if v is None else v for v in cell["alpha"]], color=col, ls=ls, lw=1.6, label=lab)
            ax.set_xscale("log")
            ax.set_xlim(300, 3e4)
            ax.set_ylim(0.0, 1.05)
            ax.set_xticks([1e3, 1e4])
            ax.set_yticks([0, 0.5, 1])
            ax.set_yticklabels(["0", "0.5", "1"])
            ax.minorticks_off()
            ax.grid(alpha=0.25)
            if i == 0:
                ax.set_title(mm.TERR_LONG[c])
            if i == 1:
                ax.set_xlabel(r"$\tau$ (s)")
            if j == 0:
                ax.set_ylabel(r"$\alpha^*$ " + ("all" if w == "all" else "open"))
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, handlelength=1.3, columnspacing=0.8, handletextpad=0.4, borderaxespad=0.1)
    fig.tight_layout(rect=(0, 0.09, 1, 1), h_pad=0.5, w_pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(mm.OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def stage_figure():
    res = json.loads((mm.OUT / "minimal.json").read_text())
    _fig(res, [("K4-loiter", "#b0303a", "-", "final")], "minimal_alpha_final", band_for="K4-loiter")
    _fig(res, [("K4-loiter", "#b0303a", "-", "final"), ("K4L-noW", "#1f5fa8", "--", "no wind"), ("K4-nohome", "0.35", ":", "no home")], "minimal_ablation")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("calibrate", "sim", "analysis", "figure"))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    if a.stage == "calibrate":
        stage_calibrate(a.workers)
    elif a.stage == "sim":
        stage_sim(a.workers, list(RUNGS5))
    elif a.stage == "analysis":
        stage_analysis()
    else:
        stage_figure()
    print(f"{a.stage} done, {time.time() - t0:.0f} s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f} MB", flush=True)


if __name__ == "__main__":
    sys.exit(main())
