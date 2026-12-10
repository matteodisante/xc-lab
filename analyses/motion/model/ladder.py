"""The model ladder on the real population: every flight with a departure (about 126,000) is simulated once from its departure with its own duration, terrain and window winds; the motion
estimators (`estimate.py`) read the simulated tracks; the targets T1-T14 are the motion macros (`numbers.py`).

Rungs (flags of `simulate.py`): M0 ballistic | M1 + bending (detour delta, course wander) | M2 + reversals, i.i.d. legs | M2p the same with the measured lag-one pairing | M3 + wind | M4 + homing
| M5 + clock (E: exponential leg tail; P: power-law tail) | leave-one-out of M5: bend, rev, wind, home (the leave-out of the clock is M4). M3 and above use the pairing (a measured input).
Seeds: SeedSequence([20261211, rung id, flight id]) per flight; homing draws and come-back draws use the same stream for every rung (common random numbers).
Population: `departure_3km.parquet` (t_dep, duration), terrain `profile_80`, window winds `wind_terrain.read_windows`; a flight without a wind estimate takes the windows, fallback and clock shift of a random
same-terrain flight that has one. Homing: with probability q_T = 1 - open share the flight turns to the take-off at eta T, eta from the empirical law of the terrain (`eta.json`).

    common/memguard.sh 3 python -m analyses.motion.model.ladder bench
    common/memguard.sh 3 python -m analyses.motion.model.ladder run M5 --frac 0.333 --workers 4
"""

import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.model import estimate as es
from analyses.motion.model import inputs as inp
from analyses.motion.model import numbers as nb
from analyses.motion.model import simulate as sm
from analyses.motion.paper import departure as dp
from analyses.motion.paper import wind_air as wa
from analyses.motion.paper import wind_terrain as wt
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import relief80_legs as rl

HERE = Path(__file__).parent
OUT = HERE / "out" / ("freeze" if fz.FREEZE else "runs")
SHARED = Path("/Volumes/SSD_DATA/xc-lab/motion/model/freeze")
SEED0 = 20261211
BATCH = 200
B, R, W, H, C, PR = sm.BEND, sm.REV, sm.WIND, sm.HOME, sm.CLOCK, sm.PAIRED


def flags(*on):
    f = np.zeros(6, np.bool_)
    f[list(on)] = True
    return f


# name: (id, flags, tail)
RUNGS = {"M0": (0, flags(), "E"), "M1": (1, flags(B), "E"), "M2": (2, flags(B, R), "E"), "M2p": (3, flags(B, R, PR), "E"), "M3": (4, flags(B, R, W, PR), "E"),
         "M4": (5, flags(B, R, W, H, PR), "E"), "M5": (6, flags(B, R, W, H, C, PR), "E"), "M5P": (7, flags(B, R, W, H, C, PR), "P"),
         "loo_bend": (8, flags(R, W, H, C, PR), "E"), "loo_rev": (9, flags(B, W, H, C), "E"), "loo_wind": (10, flags(B, R, H, C, PR), "E"), "loo_home": (11, flags(B, R, W, C, PR), "E"),
         "M5i": (12, flags(B, R, W, H, C), "E"),
         # phase C, ground frame (inputs of inputs_ground.py, no wind): g0 ballistic | g1 + bending | g2 + reversals | g3 + homing (= leave-out of the clock) | g4 + clock (the model) | leave-one-out of g4
         "g0": (20, flags(), "E"), "g1": (21, flags(B), "E"), "g2": (22, flags(B, R), "E"), "g3": (23, flags(B, R, H), "E"), "g4": (24, flags(B, R, H, C), "E"),
         "g_loo_bend": (25, flags(R, H, C), "E"), "g_loo_rev": (26, flags(B, H, C), "E"), "g_loo_home": (27, flags(B, R, C), "E"), "g4_open": (28, flags(B, R, H, C), "E")}
GROUND = ("g0", "g1", "g2", "g3", "g4", "g_loo_bend", "g_loo_rev", "g_loo_home", "g4_open")
LADDER = ("M0", "M1", "M2", "M2p", "M3", "M4", "M5", "loo_bend", "loo_rev", "loo_wind", "loo_home")
G = {}


# ------------------------------------------------------------------------------------------------------------ population
def population():
    """dict of arrays over the simulated flights (a departure and a duration beyond it): fid, ti (terrain index), T, t_dep, wcls, own, and the wind of each flight as lists (donor for the flights without one)."""
    fl = rc.load_flights(with_profile90=False)[["flight_id", "profile_80"]]
    d = pd.read_parquet(dp.TABLE, columns=["flight_id", "t_dep", "duration"])
    assert (d["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    w = wt.read_windows()
    wind = wt.flight_wind(w)
    wv = wt.window_vectors(w)
    ls = [pd.read_parquet(wt.CACHE_WIND / f, columns=["flight_id", "shift"]) for f in ("sample.parquet", "sample_rest.parquet", "sample_rest2.parquet") if (wt.CACHE_WIND / f).exists()]
    shift = pd.concat(ls).drop_duplicates("flight_id").set_index("flight_id")["shift"]
    ti = fl["profile_80"].map({"lowland": 0, "low mountains": 1, "high mountains": 2}).to_numpy()
    ok = d["t_dep"].notna().to_numpy() & (d["duration"].to_numpy() > d["t_dep"].fillna(0).to_numpy() + 120) & np.isfinite(ti.astype(float))
    fid = fl["flight_id"].to_numpy()[ok].astype(int)
    own = np.array([(f in wv) and (f in shift.index) and (f in wind.index) for f in fid])
    wcls = np.full(len(fid), -1)
    have = np.flatnonzero(own)
    wcls[have] = wt.wind_class(wind.loc[fid[have], "W"].to_numpy())
    pop = {"fid": fid, "ti": ti[ok].astype(int), "T": d["duration"].to_numpy(float)[ok], "t_dep": d["t_dep"].to_numpy(float)[ok], "wcls": wcls, "own": own}

    def pack(f):
        v = wv[f]
        k0, k1 = min(v), max(v)
        wx, wy = np.full(k1 - k0 + 1, np.nan), np.full(k1 - k0 + 1, np.nan)
        for k, (x, y) in v.items():
            wx[k - k0], wy[k - k0] = x, y
        return wx, wy, k0, float(shift[f]), float(wind.loc[f, "wx"]), float(wind.loc[f, "wy"])

    packed = {int(f): pack(int(f)) for f in fid[have]}
    rng = np.random.default_rng(SEED0)
    donors = {t: fid[have][pop["ti"][have] == t] for t in range(3)}
    pop["wind"] = []
    for f, t, o in zip(fid, pop["ti"], own):
        pop["wind"].append(packed[int(f)] if o else packed[int(rng.choice(donors[t]))])
    return pop


def subsample(pop, frac, seed=SEED0):
    """Indices of a random `frac` of the flights of each terrain (stratified), sorted."""
    rng = np.random.default_rng(seed)
    out = []
    for t in range(3):
        i = np.flatnonzero(pop["ti"] == t)
        out.append(rng.choice(i, int(round(len(i) * frac)), replace=False))
    return np.sort(np.concatenate(out))


# ------------------------------------------------------------------------------------------------------------ one batch
def work(job):
    rung, idx, key = job
    _, fl, _ = RUNGS[rung]
    I = G["inputs"][key]
    pop = G["pop"]
    q = np.linspace(0, 1, 101)
    acc = es.Acc()
    for i in idx:
        ti, fid, T, t_dep = int(pop["ti"][i]), int(pop["fid"][i]), float(pop["T"][i]), float(pop["t_dep"][i])
        t = I[es.TERR[ti]]
        P = t["P"].copy()
        rh = np.random.default_rng(np.random.SeedSequence([SEED0, 99, fid]))
        u1, u2 = rh.random(2)
        P[sm.T_H] = float(np.interp(u2, q, t["eta_q"])) * T if (fl[sm.HOME] and u1 < t["q_T"]) else -1.0
        wx, wy, k0, shift, fx, fy = pop["wind"][i]
        s = G.get("wscale", (1.0,) * 3)[ti]
        if s != 1.0:
            wx, wy, fx, fy = wx * s, wy * s, fx * s, fy * s
        seed = int(np.random.SeedSequence([SEED0, RUNGS[rung][0], fid]).generate_state(1)[0])
        x, y, g, n = sm.simulate(seed, T, t_dep, P, fl, t["legx"], t["legS"], wx, wy, k0, shift, fx, fy)
        st = es.flight_stats(x, y, g, n, t_dep, comeback=G["comeback"], rng=np.random.default_rng(np.random.SeedSequence([SEED0, 98, fid])))
        acc.add_flight(ti, st, int(pop["wcls"][i]), bool(pop["own"][i]))
    acc.close()
    return acc


ACC_KEYS = ("V", "M", "F", "cnt", "rate", "wind", "reach", "back")


def work_j(args):
    j, job = args
    return j, work(job)


def run(rung, idx, key="point", workers=4, comeback=True, log=None, ckpt=None):
    """Acc of the flights `idx` under the rung and the inputs set `key`. With `ckpt` (a name) the sums and the list of finished batches are saved every 10 batches in OUT/partial/<ckpt>.npz and a
    rerun with the same arguments continues from them (batches are fixed by idx and BATCH)."""
    G["comeback"] = comeback
    jobs = [(rung, idx[a:a + BATCH], key) for a in range(0, len(idx), BATCH)]
    acc = es.Acc()
    done, prior = set(), 0.0
    part = OUT / "partial" / f"{ckpt}.npz" if ckpt else None
    if part is not None and part.exists():
        z = np.load(part)
        if int(z["n_jobs"]) == len(jobs):
            for k in ACC_KEYS:
                getattr(acc, k)[...] = z[k]
            done, prior = set(z["done"].tolist()), float(z["wall"])
            print(f"  {ckpt}: resuming, {len(done)}/{len(jobs)} batches done", file=log or sys.stdout, flush=True)
    t0 = time.time()
    todo = [(j, jb) for j, jb in enumerate(jobs) if j not in done]

    def save():
        if part is None:
            return
        part.parent.mkdir(parents=True, exist_ok=True)
        tmp = part.with_name(part.stem + "_tmp.npz")
        np.savez(tmp, n_jobs=len(jobs), done=np.array(sorted(done)), wall=prior + time.time() - t0, **{k: getattr(acc, k) for k in ACC_KEYS})
        tmp.rename(part)

    with get_context("fork").Pool(workers) as pool:
        for n, (j, a) in enumerate(pool.imap_unordered(work_j, todo), 1):
            acc.merge(a)
            done.add(j)
            if n % 10 == 0:
                save()
            if log and (n % 20 == 0 or n == len(todo)):
                print(f"  {rung}/{key}: {len(done)}/{len(jobs)} batches {(prior + time.time() - t0) / 60:.1f} min", file=log, flush=True)
    acc.wall_s = prior + time.time() - t0
    if part is not None and part.exists():
        part.unlink()
    return acc


# ------------------------------------------------------------------------------------------------------------ the targets
def alpha_at(M, F, rows, obj="flight", lag=9350):
    lags, a = es.alpha_series(M, F, rows)
    j = int(np.searchsorted(es.LAGS, lag))
    return float(a[obj][j]) if j < len(lags) else float("nan")


def group_summary(V, rows):
    s = V[rows].sum(0, keepdims=True)
    return rl.summarize_group(np.vstack([s, s]))


def metrics(acc):
    """{macro name: value} of the targets of one run (the macros' names with the terrain code)."""
    out = {}
    for t, code in enumerate(es.TERR):
        o, b, r = es.cell(t, 0), es.cell(t, 1), es.cell(t, 2)
        allc = [o, b, r]
        out[f"AlphaFlightNineThreeFiveZero{code}"] = alpha_at(acc.M, acc.F, allc)
        out[f"AlphaOpenNineThreeFiveZero{code}"] = alpha_at(acc.M, acc.F, [o])
        lags, a = es.alpha_series(acc.M, acc.F, [r])
        from analyses.motion.paper import regime_map as rm
        h = rm.half_edge(lags, a["flight"], rm.BREAKS_MAX_S)
        out[f"HalfCrossMinRet{code}"] = float("nan") if h is None else h / 60.0
        for name, rows in (("Open", [o]), ("Ret", [r])):
            try:
                S = group_summary(acc.V, rows)["decomp_flight"]
            except Exception:  # a class with too few flights
                S = None
            if S is None:
                continue
            out[f"CMin{name}{code}"] = S["min_C_all"]["C"]["value"]
            if name == "Open":
                out[f"CAllOpenTenKm{code}"] = S["at_km"]["C_all"]["10"]["value"] if S["at_km"]["C_all"]["10"] else float("nan")
                out[f"PZeroOpenTenKm{code}"] = 100 * S["at_km"]["p_0"]["10"]["value"] if S["at_km"]["p_0"]["10"] else float("nan")
            else:
                from analyses.motion.paper import endless as en
                u0, c0 = en.with_origin(np.array(S["u_m"]) / 1e3, S["curves"]["C_all"]["value"])
                I0, K0 = en.moments(u0, c0)
                rr = en.lobe_block(u0, c0, I0, K0)["rms_radius_at_I_zero_km"]
                out[f"EndlessRStarKmRet{code}"] = float("nan") if rr is None else rr
        for name, c in (("Open", o), ("Ret", r)):
            n, L = acc.rate[c, 1], acc.rate[c, 2]
            out[f"RateTb{name}{code}"] = 1e5 * n / L if L > 0 else float("nan")
        for name, cls, k in (("WindGCalm", 0, 0), ("WindGFour", 0, 3), ("WindRetGroundCalm", 2, 0), ("WindRetGroundFour", 2, 3)):
            n, L = acc.wind[t, cls, k, 1], acc.wind[t, cls, k, 2]
            out[f"{name}{code}"] = 1e5 * n / L if L > 0 else float("nan")
        tot = acc.cnt[allc].sum()
        out[f"ShareRet{code}"] = 100 * acc.cnt[r] / tot
        out[f"ShareBtw{code}"] = 100 * acc.cnt[b] / tot
        bk = acc.back[r]
        out[f"CrossTenDataRet{code}"] = bk[2] / bk[0] if bk[0] > 0 else float("nan")
        d, nl = acc.back[allc, :3].sum(0), acc.back[allc, 3:].sum(0)
        out[f"RetraceOneDiffAll{code}"] = d[1] / d[0] - nl[1] / nl[0] if d[0] > 0 and nl[0] > 0 else float("nan")
        out[f"ReachShareFiveZeroKmOpen{code}"] = acc.reach[o, 1] / acc.reach[o, 0] if acc.reach[o, 0] > 0 else float("nan")
    return out


# macros of the targets: (prefix, terrains the data has, tolerance when the macro has no band: ("rel", x) relative or ("abs", x))
TARGETS = (("AlphaFlightNineThreeFiveZero", "T1"), ("AlphaOpenNineThreeFiveZero", "T2"), ("HalfCrossMinRet", "T3"), ("EndlessRStarKmRet", "T4"), ("CMinOpen", "T5"), ("CMinRet", "T5"),
           ("CAllOpenTenKm", "T6"), ("PZeroOpenTenKm", "T7"), ("RateTbOpen", "T8"), ("RateTbRet", "T8"), ("WindGCalm", "T9"), ("WindGFour", "T9"), ("WindRetGroundCalm", "T10"),
           ("WindRetGroundFour", "T10"), ("ShareRet", "T11"), ("ShareBtw", "T11"), ("CrossTenDataRet", "T12"), ("RetraceOneDiffAll", "T13"), ("ReachShareFiveZeroKmOpen", "T14"))
NO_BAND = {"HalfCrossMinRet": ("rel", 0.25), "EndlessRStarKmRet": ("rel", 0.25), "ShareRet": ("abs", 5.0), "ShareBtw": ("abs", 5.0)}
MAC = {"WindRetGroundCalm": ("HM",), "WindRetGroundFour": ("HM",)}
BAND_FLOOR = {"AlphaFlightNineThreeFiveZero": 0.01, "AlphaOpenNineThreeFiveZero": 0.01}


def table(m):
    """{macro name: {target, model, data, lo, hi, pass}} of the macros that exist for the terrain; the band is the macro's, else NO_BAND (declared) tolerance."""
    M = nb.macros()
    out = {}
    for prefix, tg in TARGETS:
        for code in es.TERR:
            name = prefix + code
            if name not in M or name not in m:
                continue
            v, lo, hi = nb.band(name)
            kind = "macro band"
            if lo is None or hi is None:
                k, x = NO_BAND.get(prefix, ("abs", 0.05))
                half = abs(v) * x if k == "rel" else x
                lo, hi, kind = v - half, v + half, f"tolerance {k} {x}"
            elif prefix in BAND_FLOOR and hi - lo < 2 * BAND_FLOOR[prefix]:
                lo, hi, kind = v - BAND_FLOOR[prefix], v + BAND_FLOOR[prefix], f"tolerance floor {BAND_FLOOR[prefix]}"
            mv = m[name]
            out[name] = {"target": tg, "model": None if not np.isfinite(mv) else float(mv), "data": v, "lo": min(lo, hi), "hi": max(lo, hi), "band": kind,
                         "pass": bool(np.isfinite(mv) and min(lo, hi) <= mv <= max(lo, hi))}
    return out


# ------------------------------------------------------------------------------------------------------------ main
def load_inputs(draws=(), wscale="1"):
    """G['inputs']: 'E' / 'P' point inputs, and draws: {'E@b': inputs with the Kaplan-Meier curve of draw b}."""
    cal = nb.frozen("calibration.json")["terrains"]
    lf = "air_legs.json" if wscale == "1" else f"air_legs_w{wscale}.json"
    G["wscale"] = (1.099, 1.057, 0.899) if wscale == "cal" else (float(wscale),) * 3  # per terrain index LL, LM, HM (k* of deciding_wind_calibration.json for "cal")
    G["inputs"] = {"E": inp.terrain_inputs("E", cal, lf), "P": inp.terrain_inputs("P", cal, lf)}
    G["inputs"]["point"] = G["inputs"]["E"]
    if draws:
        z = np.load(nb.LOCAL / "air_legs_draws.npz") if (nb.LOCAL / "air_legs_draws.npz").exists() else np.load(nb.SHARED / "air_legs_draws.npz")
        legs = nb.frozen("air_legs.json")
        for tail in ("E", "P"):
            for b in draws:
                I = inp.terrain_inputs(tail, cal)
                for code in es.TERR:
                    L = legs["cells"][f"{code}/open/all"]["a"]["legs"]
                    S = np.minimum.accumulate(z[f"S_draws/{code}/open/all/a"][b])
                    x = np.array(L["x_km"]) * 1e3
                    k = int(np.searchsorted(x, L["x_end_km"] * 1e3))
                    I[code]["legx"], I[code]["legS"] = np.r_[0.0, x[:k + 1]], np.r_[1.0, S[:k + 1]]
                    I[code]["P"][sm.S_END] = S[k]
                G["inputs"][f"{tail}@{b}"] = I


def write_run(name, rung, acc, extra):
    m = metrics(acc)
    res = {"rung": rung, "metrics": m, "targets": table(m), "cells": {"terrain": list(es.TERR), "class": list(es.CLS), "flights": acc.cnt.tolist()}, "wall_s": acc.wall_s, **extra}
    res["params"] = {"n_boot": 0, "level": None}
    fz.stamp(res, "relief80, flights with a departure, simulated once each", n_boot=0, seeds={"seed0": SEED0, "rung_id": RUNGS[rung][0], "per_flight": "SeedSequence([seed0, rung id, flight id])"},
             rung=rung, flags=[bool(v) for v in RUNGS[rung][1]], tail=RUNGS[rung][2])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    np.savez_compressed(OUT / f"{name}_sums.npz", V=acc.V, M=acc.M, F=acc.F, cnt=acc.cnt, rate=acc.rate, wind=acc.wind, reach=acc.reach, back=acc.back)
    if fz.FREEZE:
        SHARED.mkdir(parents=True, exist_ok=True)
        (SHARED / f"{name}.json").write_bytes((OUT / f"{name}.json").read_bytes())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("bench", "run", "draws"))
    ap.add_argument("rung", nargs="?", default="M5")
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n", type=int, default=500, help="bench: flights per terrain")
    ap.add_argument("--ndraws", type=int, default=30)
    ap.add_argument("--name")
    ap.add_argument("--wind-scale", default="1", help="robustness variant: 'cal' (window winds x k* of the terrain) or a number, in the simulation and the air_legs_w<spec>.json inputs")
    a = ap.parse_args()
    t0 = time.time()
    pop = population()
    G["pop"] = pop
    print(f"population: {len(pop['fid'])} flights, {pop['own'].mean():.2f} with their own wind, {(time.time() - t0):.0f} s", flush=True)
    if a.cmd == "draws":
        b = list(range(1, 1000, 1000 // a.ndraws))[:a.ndraws]
        load_inputs(b)
    else:
        load_inputs(wscale=a.wind_scale)
    if a.cmd == "bench":
        rng = np.random.default_rng(1)
        idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(pop["ti"] == t), a.n, replace=False) for t in range(3)]))
        t1 = time.time()
        acc = run(a.rung, idx, "E", a.workers, log=sys.stdout)
        wall = time.time() - t1
        print(f"bench {a.rung}: {len(idx)} flights, wall {wall:.1f} s, {wall * a.workers / len(idx):.3f} CPU-s/flight (workers {a.workers}), full population {wall * a.workers / len(idx) * len(pop['fid']) / 3600:.1f} CPU-h")
        print(json.dumps({k: round(v, 3) for k, v in metrics(acc).items() if np.isfinite(v)}, indent=0))
        return
    idx = subsample(pop, a.frac) if a.frac < 1 else np.arange(len(pop["fid"]))
    name = a.name or f"{a.rung}_f{a.frac:g}"
    tail = RUNGS[a.rung][2]
    if a.cmd == "run":
        if (OUT / f"{name}.json").exists():
            print(name, "already done, skipped", flush=True)
            return
        acc = run(a.rung, idx, tail, a.workers, log=sys.stdout, ckpt=name)
        res = write_run(name, a.rung, acc, {"flights": int(len(idx)), "frac": a.frac})
        print(name, "done", f"{acc.wall_s / 60:.1f} min", sum(v["pass"] for v in res["targets"].values()), "/", len(res["targets"]), "pass", flush=True)
    else:
        if (OUT / f"{name}_draws.json").exists():
            print(name, "draws already done, skipped", flush=True)
            return
        sub = subsample(pop, a.frac, seed=SEED0 + 1)
        vals = {}
        for b in list(range(1, 1000, 1000 // a.ndraws))[:a.ndraws]:
            f = OUT / "partial" / f"{name}_draw{b}.json"
            if f.exists():
                vals[b] = json.loads(f.read_text())
                continue
            acc = run(a.rung, sub, f"{tail}@{b}", a.workers, comeback=True, log=sys.stdout, ckpt=f"{name}_draw{b}")
            vals[b] = metrics(acc)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(vals[b], default=float))
        res = {"rung": a.rung, "draws": {str(b): v for b, v in vals.items()}, "flights": int(len(sub)), "frac": a.frac}
        res["params"] = {"n_boot": a.ndraws, "level": None}
        fz.stamp(res, "relief80, flights with a departure, 30 input draws on one stratified subsample, common random numbers", n_boot=a.ndraws,
                 seeds={"seed0": SEED0, "rung_id": RUNGS[a.rung][0]})
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{name}_draws.json").write_text(json.dumps(res, indent=1, default=float))
        if fz.FREEZE:
            SHARED.mkdir(parents=True, exist_ok=True)
            (SHARED / f"{name}_draws.json").write_bytes((OUT / f"{name}_draws.json").read_bytes())


if __name__ == "__main__":
    main()
