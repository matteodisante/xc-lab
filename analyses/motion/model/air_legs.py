"""Legs and reversal angles of the route in the AIR frame (inputs of the model paper): Kaplan-Meier leg survival, turn-back rate, reversal-angle law, leg independence.

The route is the one of the motion paper's wind_air.py (coarse route of the cleaned fixes, 500 m; air = every fix minus the cumulative wind displacement of the 60 min climb-drift windows),
cut at the departure (ground-frame time t_dep, first exit beyond 3 km from the take-off), same detector (3 km chords, >= 120 deg, merge within 3 km, run on the whole route, those at or after
t_dep kept). Cohort = the flights of wind_air's air-frame cache (rho open or returned, a departure, a wind estimate). The ground frame is rebuilt on the SAME flights (control: the
ground-frame numbers of this cohort against motion's frozen ones, so that a difference between frames is not a difference between cohorts).

Stage `build`: per flight and frame (g ground, a air): the arc positions of the turn-backs after the departure (m from the departure), their signed angles and the route length after
the departure; one chunk_<first row group>.npz per chunk of `unified/run_turnbacks` (resumable) in CACHE, + PARAMETERS.md.
Stage `analysis`: out/freeze/air_legs.json (XC_FREEZE=1: pigeonhole bootstrap pilot x day, 1000 draws, 95% bands; lab: 200 draws, 90%). Per terrain (LL, LM, HM) x class (open, returned) x
frame (g, a): turn-backs per 100 km after the departure (all lengths and the 40-80 km cohort of the wind tables), Kaplan-Meier survival of the legs (the estimator of
`paper/referee_tails.py`: events = departure + turn-backs, the last leg censored; its window fits, exponential and power law), the pairs of consecutive legs and the reversal angle
(`paper/leg_correlation.py`: Cell, build).

    common/memguard.sh 1.5 python -m analyses.motion.model.air_legs --stage build --workers 2 [--limit-chunks N]
    XC_FREEZE=1 common/memguard.sh 3 python -m analyses.motion.model.air_legs --stage analysis
"""

import argparse
import glob
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.paper import leg_correlation as lc
from analyses.motion.paper import referee_tails as rtl
from analyses.motion.paper import wind_air as wa
from analyses.motion.paper import wind_terrain as wt
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import turnbacks as tb

HERE = Path(__file__).parent
SPEC = os.environ.get("XC_WIND_SCALE", "1")  # robustness variant: "1" nominal; "cal": every window wind and fallback times k* of the flight's terrain; a number: times that number
K_STAR = {"lowland": 1.099, "low mountains": 1.057, "high mountains": 0.899}  # wind scale at which the glide airspeed is independent of the heading (coordinator's self-calibration, deciding_wind_calibration.json)
SUF = "" if SPEC == "1" else f"_w{SPEC}"
CACHE = Path(f"/Volumes/SSD_DATA/xc-lab/motion/model/air_legs_dep3km{SUF}")
OUT = HERE / "out" / ("freeze" if fz.FREEZE else "")
SHARED = Path("/Volumes/SSD_DATA/xc-lab/motion/model/freeze")  # copy of the frozen JSON and draws of the model inputs
FRAMES = ("g", "a")
TERRAINS = ("LL", "LM", "HM")
CLASSES = ("open", "returned")
COHORT_KM = wa.COHORT_KM
MIN_LEGS = 30
CHUNK_FIELDS = ("flight_id", "n_tb_g", "n_tb_a", "tb_s_g", "tb_s_a", "tb_ang_g", "tb_ang_a", "L_after_g", "L_after_a")


# ------------------------------------------------------------------------------------------------------------ 1. one flight
def route_arcs(t, x, y, t_dep):
    """(tb_rel, tb_ang, L_after) of a route with fix times t (s) and positions x, y (m): arc positions (m from the departure) and signed angles (rad) of the turn-backs at or after the
    time t_dep, and the coarse route length after t_dep. The same coarse route, detector and cut as `wind_air.route_numbers` (whose counts these reproduce)."""
    k = tb.coarse(t, x, y)
    px, py, pt = np.asarray(x, float)[k], np.asarray(y, float)[k], np.asarray(t, float)[k]
    s = tb.arc(px, py)
    s_tb, ang, idx = tb.turnbacks(px, py)
    i = int(np.searchsorted(pt, t_dep, side="right"))
    if i >= len(pt) or t_dep < pt[0]:
        return np.zeros(0), np.zeros(0), 0.0
    f = (t_dep - pt[i - 1]) / (pt[i] - pt[i - 1]) if i > 0 and pt[i] > pt[i - 1] else 0.0
    s_dep = s[i - 1] + f * (s[i] - s[i - 1]) if i > 0 else 0.0
    keep = pt[idx] >= t_dep
    return s_tb[keep] - s_dep, ang[keep], float(s[-1] - s_dep)


def flight_arcs(t, x, y, wins, fallback, shift, t_dep):
    """{frame: (tb_rel, tb_ang, L_after)} of one flight, ground and air (wind_air.air_positions)."""
    t = np.asarray(t, float) - t[0]
    xa, ya = wa.air_positions(t, x, y, wins, fallback, shift)
    return {"g": route_arcs(t, x, y, t_dep), "a": route_arcs(t, xa, ya, t_dep)}


# ------------------------------------------------------------------------------------------------------------ 2. the cache
G = {}  # filled before the Pool forks (as wind_air.G)


def chunk(a):
    """One chunk (first row group a), skipped if done: chunk_<a>.npz (flat arrays; n_tb_<frame> turn-backs per flight)."""
    from analyses.motion.decomposition import cleaned as cl
    from analyses.motion.unified import run_turnbacks as rt
    out = CACHE / f"chunk_{a:05d}.npz"
    if out.exists():
        return a, 0
    rows = []
    for item in cl.stream(rt.DISCIPLINE, G["ids"], a, a + rt.CHUNK):
        fid = int(item["flight"])
        rows.append((fid, flight_arcs(item["t"], item["E"], item["N"], G["wins"].get(fid, {}), G["fb"][fid], G["shift"][fid], G["t_dep"][fid])))
    z = {"flight_id": np.array([r[0] for r in rows], np.int64)}
    for f in FRAMES:
        z[f"n_tb_{f}"] = np.array([len(r[1][f][0]) for r in rows], np.int32)
        z[f"tb_s_{f}"] = np.concatenate([r[1][f][0] for r in rows] + [np.zeros(0)]).astype(np.float32)
        z[f"tb_ang_{f}"] = np.concatenate([r[1][f][1] for r in rows] + [np.zeros(0)]).astype(np.float32)
        z[f"L_after_{f}"] = np.array([r[1][f][2] for r in rows], np.float64)
    tmp = CACHE / f"tmp_{a:05d}.npz"
    np.savez(tmp, **z)
    tmp.rename(out)
    return a, len(rows)


def write_parameters(n):
    (CACHE / "PARAMETERS.md").write_text(
        "# air_legs_dep3km\n\nWritten by `analyses/motion/model/air_legs.py --stage build` (2026-12-10). The turn-backs of the route after the departure cut, in the ground and in the air frame, of the "
        f"{n} flights of `../relief80_extra/wind_airframe_route_dep3km` (rho open or returned, a departure (3 km), a climb-wind estimate); same coarse route (500 m), air positions, detector "
        "(3 km chords, >= 120 deg, merge 3 km) and departure time as `analyses/motion/paper/wind_air.py`.\n\n"
        "- chunk_<first row group>.npz (chunks of `unified/run_turnbacks`): flight_id (n,), and for each frame suffix g / a: n_tb (n,) turn-backs at or after the departure per flight, tb_s (sum n_tb,) arc "
        "position in m from the departure, tb_ang (sum n_tb,) signed turn angle in rad, L_after (n,) coarse route length after the departure in m.\n")


def read_cache():
    """The cache as one table of flights and the flat turn-back arrays: (DataFrame flight_id, n_tb_g, n_tb_a, L_after_g, L_after_a; {frame: (flight row, tb_s, tb_ang)})."""
    files = sorted(glob.glob(str(CACHE / "chunk_*.npz")))
    zs = [np.load(f) for f in files]
    d = pd.DataFrame({k: np.concatenate([z[k] for z in zs]) for k in ("flight_id", "n_tb_g", "n_tb_a", "L_after_g", "L_after_a")})
    tbs = {}
    for f in FRAMES:
        tbs[f] = (np.repeat(np.arange(len(d)), d[f"n_tb_{f}"].to_numpy()), np.concatenate([z[f"tb_s_{f}"] for z in zs]).astype(float), np.concatenate([z[f"tb_ang_{f}"] for z in zs]).astype(float))
    return d, tbs


def run_build(workers, limit=None):
    from analyses.motion.decomposition import cleaned as cl
    from analyses.motion.unified import run_turnbacks as rt
    w = wt.read_windows()
    wind = wt.flight_wind(w)
    t = wt.load_table(wind)
    c, wv, fb = wa.cohort_table(t, w, wind)
    if SPEC != "1":
        terr = t.set_index("flight_id")["profile_80"]
        sc = {f: (K_STAR[terr[f]] if SPEC == "cal" else float(SPEC)) for f in fb}
        wv = {f: {k: (sc[f] * x, sc[f] * y) for k, (x, y) in v.items()} for f, v in wv.items()}
        fb = {f: (sc[f] * x, sc[f] * y) for f, (x, y) in fb.items()}
    G.update(ids={str(f) for f in c["flight_id"]}, wins=wv, fb=fb, shift=dict(zip(c["flight_id"].astype(int), c["shift"])), t_dep=dict(zip(c["flight_id"].astype(int), c["t_dep"])))
    CACHE.mkdir(parents=True, exist_ok=True)
    write_parameters(len(c))
    starts = list(range(0, cl.n_row_groups(rt.DISCIPLINE), rt.CHUNK))
    todo = [a for a in starts if not (CACHE / f"chunk_{a:05d}.npz").exists()]
    todo = todo[:limit] if limit else todo
    print(len(c), "flights;", len(starts), "chunks,", len(todo), "to do", flush=True)
    t0 = time.time()
    if workers <= 1:
        for n, a in enumerate(todo, 1):
            print(f"[{n}/{len(todo)}] chunk {a}: {chunk(a)[1]} flights {(time.time() - t0) / 60:.1f} min", flush=True)
    else:
        with get_context("fork").Pool(workers) as pool:
            for n, (a, nf) in enumerate(pool.imap_unordered(chunk, todo), 1):
                print(f"[{n}/{len(todo)}] chunk {a}: {nf} flights {(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------------------------------------------------ 3. statistics
def cells_of(t, d, rows):
    """{(terrain, class, cohort): indices into d}: the cohort 'all' (any route length after the departure) and '40-80km' (ground route after the departure, as the wind tables)."""
    tm = wt.terrain_masks(t)
    cls = t["cls"].to_numpy()[rows]
    Lg = d["L_after_g"].to_numpy(float)
    out = {}
    for terr in TERRAINS:
        for cl in CLASSES:
            m = tm[terr][rows] & (cls == cl)
            for name, (lo, hi) in COHORT_KM.items():
                out[(terr, cl, "40-80km" if name == "40-80km" else "all")] = np.flatnonzero(m & (Lg >= lo) & (Lg < hi))
    return out


def rate_stats(d, cells, tw, rows, n_boot):
    """Turn-backs per 100 km after the departure, ground and air, per cell: {(cell, frame): (value, draws)}; total count / total km of the weighted flights."""
    out = {}
    for c, i in cells.items():
        for f in FRAMES:
            n, L = d[f"n_tb_{f}"].to_numpy(float)[i], d[f"L_after_{f}"].to_numpy(float)[i]
            v = 1e5 * n.sum() / L.sum()
            dr = np.array([1e5 * (w @ n) / (w @ L) for w in (tw.w(b)[rows][i] for b in range(n_boot))])
            out[(c, f)] = (v, dr)
    return out


def km_stats(d, tbs, cells, tw, rows, n_boot):
    """Kaplan-Meier survival of the legs per cell and frame (referee_tails.km on the weighted histograms), with the window fits of the point estimate and of every draw."""
    res = {}
    for f in FRAMES:
        fl, s, _ = tbs[f]
        L = d[f"L_after_{f}"].to_numpy(float)
        nb = len(rtl.EDGES_KM) - 1
        E, C = np.zeros((len(d), nb)), np.zeros((len(d), nb))
        starts = np.r_[0, np.cumsum(d[f"n_tb_{f}"].to_numpy())]
        for j in range(len(d)):
            if L[j] > 0:
                E[j], C[j] = rtl.leg_histograms(L[j], s[starts[j]:starts[j + 1]])
        for c, i in cells.items():
            if c[2] != "all":
                continue
            x = rtl.EDGES_KM[1:]
            e, cc = E[i].sum(0), C[i].sum(0)
            S, at = rtl.km(e, cc)
            ends = np.flatnonzero(at >= rtl.MIN_AT_RISK)
            x_end = float(x[ends[-1]]) if len(ends) else float(x[0])
            fit = rtl.window_fit(x, S, rtl.X_MIN_KM, x_end)
            dr = np.empty((n_boot, nb))
            for b in range(n_boot):
                w = tw.w(b)[rows][i]
                dr[b] = rtl.km(w @ E[i], w @ C[i])[0]
            fits = [rtl.window_fit(x, q, rtl.X_MIN_KM, x_end) for q in dr]
            ok = [q for q in fits if q]
            lo, hi = fz.band(dr)
            res[(c, f)] = {"S": S, "at_risk": at, "x_end": x_end, "fit": fit, "S_draws": dr, "S_band": (lo, hi), "fits": ok,
                           "power_share": float(np.mean([q["kept"] == "power" for q in ok])) if ok else None,
                           "S_end": float(S[ends[-1]]) if len(ends) else None, "n_events": float(e.sum()), "n_censored": float(cc.sum())}
    return res


def pair_stats(t, d, tbs, rows, n_boot, tw):
    """Pairs of consecutive legs and reversal angles per cell (terrain x class, all lengths) and frame, with leg_correlation.Cell on the flights of the cohort (row = flight of d)."""
    out = {}
    tm = wt.terrain_masks(t)
    cls = t["cls"].to_numpy()[rows]
    for f in FRAMES:
        fl, s, ang = tbs[f]
        data = lc.build(fl, s, ang, np.zeros(len(d)), d[f"L_after_{f}"].to_numpy(float))
        for terr in TERRAINS:
            for cl in CLASSES:
                m = tm[terr][rows] & (cls == cl) & (d[f"L_after_{f}"].to_numpy() > 0)
                cell = lc.Cell(data, m)
                if len(cell.leg) < MIN_LEGS:
                    continue
                draws = [cell.draw(np.ones(len(d)) if b < 0 else tw.w(b)[rows]) for b in range(-1, n_boot)]
                out[((terr, cl, "all"), f)] = lc.summarize(cell, draws, int(m.sum()))
                DRAWS[((terr, cl, "all"), f)] = {"mean_cos": np.array([q.get("mean_cos", np.nan) for q in draws]),
                                                 "hist": np.array([q.get("hist", np.full(len(lc.REVERSAL_EDGES) - 1, np.nan)) for q in draws])}
    return out


DRAWS = {}  # {(cell, frame): {"mean_cos": (1 + n_boot,), "hist": (1 + n_boot, bins)}}: draw 0 is the data; kept in air_legs_draws.npz as per-draw inputs of the model


def pb(value, draws):
    return {"value": float(value), "band": fz.lo_hi(np.asarray(draws, float))}


def analysis(n_boot=None):
    n_boot = n_boot or fz.nboot(200)
    w = wt.read_windows()
    t = wt.load_table(wt.flight_wind(w))
    d, tbs = read_cache()
    rows = wa.rows_in(t, d)
    tw = rc.TwoWay(t, n_boot=n_boot, seed=rc.SEED)
    cells = cells_of(t, d, rows)
    cells = {c: i for c, i in cells.items() if len(i) >= wt.MIN_FLIGHTS}
    res = {"cells": {}, "definition": fz.label(
        "legs and turn-backs of the route after the departure (3 km), air frame = fixes minus the cumulative wind displacement (60 min climb-drift windows), ground frame on the same flights; "
        "flights: rho open or returned, a departure, a wind estimate; rate = turn-backs per 100 km of the route after the departure in the frame; legs: Kaplan-Meier survival, events = "
        "departure + turn-backs, last leg censored (paper/referee_tails.py), window fits of ln S exponential (S = a exp(-x/ell)) and power law (S = a x^-beta) on [3 km, last bin with >= 100 legs at risk]; "
        f"pairs and reversal angles: paper/leg_correlation.py; bands 90%, pigeonhole pilot x day, {n_boot} draws")}
    rates = rate_stats(d, cells, tw, rows, n_boot)
    kms = km_stats(d, tbs, cells, tw, rows, n_boot)
    pairs = pair_stats(t, d, tbs, rows, n_boot, tw)
    pil = t["pilot"].to_numpy()[rows]
    for (c, f), (v, dr) in rates.items():
        cell = res["cells"].setdefault("/".join(c), {}).setdefault(f, {})
        i = cells[c]
        cell["flights"], cell["pilots"] = int(len(i)), int(len(set(pil[i])))
        cell["turnbacks"], cell["km_after"] = int(d[f"n_tb_{f}"].to_numpy()[i].sum()), float(d[f"L_after_{f}"].to_numpy()[i].sum() / 1e3)
        cell["rate_per_100km"] = pb(v, dr)
        if (c, f) in kms:
            k = kms[(c, f)]
            fit = k["fit"]
            exp_ell = [q["exp"]["ell"] for q in k["fits"] if q["exp"]["ell"] is not None]
            pw_beta = [q["power"]["beta"] for q in k["fits"]]
            cell["legs"] = {"x_km": rtl.EDGES_KM[1:].tolist(), "S": {"value": k["S"].tolist(), "band": [k["S_band"][0].tolist(), k["S_band"][1].tolist()]}, "at_risk": k["at_risk"].tolist(),
                            "x_end_km": k["x_end"], "S_end": {"value": k["S_end"], "band": fz.lo_hi(np.array([q[np.searchsorted(rtl.EDGES_KM[1:], k["x_end"])] for q in k["S_draws"]]))},
                            "n_events": k["n_events"], "n_censored": k["n_censored"], "kept": fit and fit["kept"], "power_share_draws": k["power_share"],
                            "exp": fit and {"ell_km": pb(fit["exp"]["ell"], exp_ell) if fit["exp"]["ell"] else None, "rms": fit["exp"]["rms"]},
                            "power": fit and {"beta": pb(fit["power"]["beta"], pw_beta), "rms": fit["power"]["rms"]},
                            "S_at_km": {str(q): float(np.interp(np.log(q), np.log(rtl.EDGES_KM[1:]), k["S"])) for q in (10, 30, 100)}}
        if (c, f) in pairs:
            cell["pairs"] = pairs[(c, f)]
    res["params"] = {"n_boot": n_boot, "seed": rc.SEED, "cohort": "rho open or returned, a departure, a climb-wind estimate (wind_air cache)", "flights": int(len(d)), "cache": str(CACHE),
                     "edges_km": rtl.EDGES_KM.tolist(), "x_min_km": rtl.X_MIN_KM, "min_at_risk": rtl.MIN_AT_RISK}
    fz.stamp(res, "relief80, routes after the departure cut (dep3km), open and returned flights with a wind estimate, ground and air frame", n_boot=n_boot)
    OUT.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for (c, f), k in kms.items():
        arrays[f"S_draws/{'/'.join(c)}/{f}"] = k["S_draws"]
    for (c, f), (v, dr) in rates.items():
        arrays[f"rate_draws/{'/'.join(c)}/{f}"] = dr
    for (c, f), dd in DRAWS.items():
        arrays[f"cos_draws/{'/'.join(c)}/{f}"], arrays[f"hist_draws/{'/'.join(c)}/{f}"] = dd["mean_cos"], dd["hist"]
    np.savez_compressed(OUT / f"air_legs_draws{SUF}.npz", **arrays)
    (OUT / f"air_legs{SUF}.json").write_text(json.dumps(res, indent=1))
    if fz.FREEZE:  # out/ is git-ignored and a worktree is temporary: the frozen files also go to the shared disk
        SHARED.mkdir(parents=True, exist_ok=True)
        for name in (f"air_legs{SUF}.json", f"air_legs_draws{SUF}.npz"):
            (SHARED / name).write_bytes((OUT / name).read_bytes())
    print(OUT / f"air_legs{SUF}.json")
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("build", "analysis"), required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit-chunks", type=int)
    p.add_argument("--boots", type=int, default=0)
    a = p.parse_args()
    if a.stage == "build":
        run_build(a.workers, a.limit_chunks)
    else:
        analysis(a.boots)


if __name__ == "__main__":
    main()
