"""Operator null (H1 of the model review): the surrogate operator of `surrogate.py` applied to MODEL tracks.

The surrogate test replaces, on every non-open real flight, the part after the farthest point by outward legs of donor flights. Its lift of alpha* (HM 0.335 -> 0.747) could come from the operator itself:
the cut sits at a radial turning point every finite track has, the donor leaves along the arrival heading, and the donors are the straightest open routes. Here the SAME operator (`surrogate.replace_after`,
real-data donors from `surrogate.donor_paths`, heading rule unchanged) is applied to the tracks of the model, flown on the flights of the model run (`ladder.population`):

  home     the headline ground model g4 (bending, reversals, homing, clock): the lift should resemble the data's;
  nohome   the goal-free ablation g_loo_home (g4 without homing): the lift is the operator's own push without a goal (the null).

The tracks are the ones of the frozen runs (same seeds: SeedSequence([seed0, rung id, flight id]), same inputs), so `before` equals the headline alpha*(9350 s) of g4_full.json / g_loo_home_full.json.
Non-open = model flights with rho <= 0.8 (`estimate.flight_stats`: chord / dmax of the coarse route, `opening.classify`), as for the data. alpha* of ALL flights of a terrain, before (real model track)
and after (non-open flights replaced), with `estimate.piece_sum2` + `aggregate.chain` (the estimators of the model run, `surrogate.alpha_rows`).
Uncertainty: the point is the model run (one simulation per flight); `band` is the 95% of 200 bootstrap draws over the flights (one cell per flight, independent simulations; the data's three-factor
bootstrap does not apply: pilots and days are not simulated) with the same draw for before and after, so the lift has its own paired band; `seeds` is the range of alpha*(9350) over 3 operator seeds
(donor choice, mirroring) on the same tracks.

    XC_FREEZE=1 common/memguard.sh 4 python -m analyses.motion.model.surrogate_model --workers 3 [--frac 1.0]
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

from analyses.motion import freeze as fz
from analyses.motion.decomposition import aggregate as agg
from analyses.motion.model import estimate as es
from analyses.motion.model import ladder as ld
from analyses.motion.model import ladder_ground as lg
from analyses.motion.model import simulate as sm
from analyses.motion.model import surrogate as su
from analyses.motion.paper import departure as dp
from analyses.motion.paper import opening
from analyses.motion.unified import turnbacks as tb

HERE = Path(__file__).parent
OUT = HERE / "out" / ("freeze" if fz.FREEZE else "runs")
SHARED = ld.SHARED
SEED_OP = 20261213
N_SEEDS = 3
N_BOOT = 200
SEED_BOOT = 20261214
RUNS = {"home": "g4", "nohome": "g_loo_home"}
LAG = 9350
BATCH = 200
G = {}


def track(pop, i, rung):
    """(x, y, glide, n, t_dep) of flight i of the population under the rung: exactly the track of `ladder.work` (same seeds and inputs)."""
    _, fl, _ = ld.RUNGS[rung]
    ti, fid, T, t_dep = int(pop["ti"][i]), int(pop["fid"][i]), float(pop["T"][i]), float(pop["t_dep"][i])
    t = ld.G["inputs"]["E"][es.TERR[ti]]
    P = t["P"].copy()
    q = np.linspace(0, 1, 101)
    rh = np.random.default_rng(np.random.SeedSequence([ld.SEED0, 99, fid]))
    u1, u2 = rh.random(2)
    P[sm.T_H] = float(np.interp(u2, q, t["eta_q"])) * T if (fl[sm.HOME] and u1 < t["q_T"]) else -1.0
    wx, wy, k0, shift, fx, fy = pop["wind"][i]
    seed = int(np.random.SeedSequence([ld.SEED0, ld.RUNGS[rung][0], fid]).generate_state(1)[0])
    x, y, g, n = sm.simulate(seed, T, t_dep, P, fl, t["legx"], t["legS"], wx, wy, k0, shift, fx, fy)
    return x[:n + 1], y[:n + 1], g[:n + 1], n, t_dep


def opening_rho(x, y, n):
    """rho = chord / dmax of the coarse route of the whole track, as `estimate.flight_stats`."""
    t = np.arange(n + 1, dtype=float)
    k = tb.coarse(t, x, y)
    px, py = x[k], y[k]
    d = np.hypot(px - px[0], py - py[0])
    dmax = float(d.max())
    return min(float(d[-1]) / dmax, 1.0) if dmax > 0 else np.nan


def flight_sets(x, y, glide, t_dep, nonopen, donors, fid, n_seeds=N_SEEDS):
    """(real, [surrogate per operator seed]) with real = (n, sum2, T) of the piece after the departure (`estimate.piece_sum2`), or None when the flight has no piece after the cut.
    The surrogate of an open flight is the real piece; of a non-open one the piece with the part after the farthest point replaced (`surrogate.replace_after`, the cut of `surrogate.flight_records`)."""
    xy = np.column_stack([x, y])
    cp = dp.cut_piece(0, xy, glide, t_dep)
    if cp is None:
        return None
    t0, xyc, gc = cp
    r = es.piece_sum2(xyc, gc)
    if r is None:
        return None
    if not nonopen:
        return r, [r] * n_seeds
    kf = int(np.argmax(np.hypot(*(xy - xy[0]).T)))  # farthest fix of the whole track from the first fix
    i_far = max(kf - int(round(t0)), 0)
    out = []
    for k in range(n_seeds):
        s = r
        if i_far < len(xyc) - 1:
            rng = np.random.default_rng(np.random.SeedSequence([SEED_OP, k, int(fid)]))
            s = es.piece_sum2(su.replace_after(xyc, gc, i_far, donors, rng), gc) or r
        out.append(s)
    return r, out


def work(job):
    rung, idx = job
    pop = ld.G["pop"]
    rec = []
    for i in idx:
        x, y, g, n, t_dep = track(pop, i, rung)
        rho = opening_rho(x, y, n)
        nonopen = bool(np.isfinite(rho) and str(opening.classify(rho)) != "open")
        got = flight_sets(x, y, g, t_dep, nonopen, G["donors"][int(pop["ti"][i])], pop["fid"][i])
        if got is None:
            rec.append((int(i), nonopen, None))
        else:
            rec.append((int(i), nonopen, got))
    return rec


def simulate_all(rung, idx, workers, log=sys.stdout):
    jobs = [(rung, idx[a:a + BATCH]) for a in range(0, len(idx), BATCH)]
    rec = []
    t0 = time.time()
    with get_context("fork").Pool(workers) as pool:
        for n, r in enumerate(pool.imap_unordered(work, jobs), 1):
            rec += r
            if n % 25 == 0 or n == len(jobs):
                print(f"  {rung}: {n}/{len(jobs)} batches {(time.time() - t0) / 60:.1f} min", file=log, flush=True)
    rec.sort(key=lambda r: r[0])
    return rec


def chunk(rec, which, terr_rows, pop):
    """chunk dict of `agg.stream` for the pieces of the flights of one terrain (rows into the population, sorted): which -1 real, k the surrogate of operator seed k. Also the cell of each piece."""
    pos = {int(i): c for c, i in enumerate(terr_rows)}
    fid, n, s2, T, cell = [], [], [], [], []
    for i, _, got in rec:
        if got is None or i not in pos:
            continue
        a = got[0] if which < 0 else got[1][which]
        fid.append(int(pop["fid"][i]))
        n.append(a[0])
        s2.append(a[1])
        T.append(a[2])
        cell.append(pos[i])
    return {"flight_id": np.array(fid), "n": np.array(n), "sum2": np.array(s2), "T": np.array(T)}, np.array(cell)


def weights(n_cells, seed=SEED_BOOT):
    rng = np.random.default_rng(seed)
    return np.array([rng.multinomial(n_cells, np.full(n_cells, 1.0 / n_cells)) for _ in range(N_BOOT)], np.float32)


def alpha_of_terrain(rec, terr_rows, pop):
    """{'lags', 'real': (1 + draws, lags), 'sur': [one per operator seed]} of alpha*(tau) of the flights `terr_rows`; the draws are the same for every set."""
    W = weights(len(terr_rows))
    sets = {}
    for name, which in [("real", -1)] + [(f"s{k}", k) for k in range(N_SEEDS)]:
        ch, cell = chunk(rec, which, terr_rows, pop)
        lags, al, fl = su.alpha_rows(ch, cell, W, len(terr_rows), agg.MIN_FLIGHTS)
        sets[name] = al
    return lags, sets, fl


def summarize(rec, pop, rung_name):
    out = {}
    for t, code in enumerate(es.TERR):
        rows = np.flatnonzero(pop["ti"] == t)
        sub = [r for r in rec if pop["ti"][r[0]] == t]
        lags, sets, fl = alpha_of_terrain(rec, rows, pop)
        j = int(np.searchsorted(lags, LAG))
        assert lags[j] == LAG
        before, after = sets["real"][:, j], np.vstack([sets[f"s{k}"][:, j] for k in range(N_SEEDS)])
        lo, hi = fz.band(before[1:])
        alo, ahi = fz.band(after[0, 1:])
        llo, lhi = fz.band(after[0, 1:] - before[1:])
        seeds = after[:, 0]
        out[code] = {
            "flights": len(sub), "pieces_flights": int(sum(r[2] is not None for r in sub)), "nonopen_flights": int(sum(r[1] for r in sub)),
            "before": {"alpha_9350": float(before[0]), "band": [float(lo), float(hi)], "min_alpha": float(np.nanmin(sets["real"][0][:j + 1])), "alpha_curve": sets["real"][0].tolist()},
            "after": {"alpha_9350": float(after[0, 0]), "band": [float(alo), float(ahi)], "seed_values": [float(v) for v in seeds], "seed_range": [float(seeds.min()), float(seeds.max())],
                      "min_alpha": float(np.nanmin(sets["s0"][0][:j + 1])), "alpha_curve": sets["s0"][0].tolist()},
            "lift": {"value": float(after[0, 0] - before[0]), "band": [float(llo), float(lhi)]},
            "lags": [int(v) for v in lags], "flights_at_lag": [int(v) for v in fl]}
        print(rung_name, code, "flights", len(sub), "non-open", out[code]["nonopen_flights"], "before %.3f after %.3f [%.3f, %.3f] seeds %s" % (before[0], after[0, 0], alo, ahi, np.round(seeds, 3)), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--runs", nargs="*", default=list(RUNS))
    ap.add_argument("--name", default="surrogate_model_null")
    a = ap.parse_args()
    t0 = time.time()
    ld.G["pop"] = pop = ld.population()
    lg.load_inputs()
    G["donors"] = su.donor_paths()
    print(f"population {len(pop['fid'])} flights, donors {[len(G['donors'][t]) for t in range(3)]} {time.time() - t0:.0f} s", flush=True)
    idx = ld.subsample(pop, a.frac) if a.frac < 1 else np.arange(len(pop["fid"]))
    res = {"definition": __doc__.split("\n\n")[0], "runs": {}, "params": {"frac": a.frac, "seed_op": SEED_OP, "n_seeds": N_SEEDS, "n_boot": N_BOOT, "seed_boot": SEED_BOOT, "bootstrap": "flights (one cell per flight)",
                                                                           "donors": {c: len(G["donors"][t]) for t, c in enumerate(es.TERR)}, "flights": int(len(idx))}}
    for name in a.runs:
        rung = RUNS[name]
        rec = simulate_all(rung, idx, a.workers)
        res["runs"][name] = {"rung": rung, "terrains": summarize(rec, pop, name)}
        res["runs"][name]["headline_check"] = {c: ld_headline(rung, c) for c in es.TERR} if a.frac == 1.0 else None
        del rec
    fz.stamp(res, f"model flights of the ground ladder ({100 * a.frac:.0f}% of the flights of the model run), non-open ones (rho <= 0.8) with the way after the farthest point replaced by outward legs of the terrain",
             n_boot=N_BOOT, seeds={"seed_op": SEED_OP, "seed_boot": SEED_BOOT, "seed0": ld.SEED0})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.name}.json").write_text(json.dumps(res, indent=1))
    if fz.FREEZE:
        SHARED.mkdir(parents=True, exist_ok=True)
        (SHARED / f"{a.name}.json").write_bytes((OUT / f"{a.name}.json").read_bytes())
    if a.frac == 1.0 and a.name == "surrogate_model_null":
        write_tex(res)
    print("done", f"{(time.time() - t0) / 60:.1f} min", flush=True)


TEX = Path(__file__).resolve().parents[3] / "story" / "model" / "model_numbers_opnull.tex"
WORDS = {"home": "Home", "nohome": "NoHome"}


def tex_lines(res):
    """[(macro, value, '% file:key' source)] of surrogate_model_null.json: \\MGOpNull<Home|NoHome><Before|After>Alpha<terrain>[Lo|Hi] (alpha* at 9350 s of all flights, band over flights), the lift
    (after - before) with its paired band, and the number of non-open model flights."""
    rows = []
    for name, run in res["runs"].items():
        w = WORDS[name]
        for code, t in run["terrains"].items():
            for k in ("before", "after"):
                src = f"surrogate_model_null.json:runs/{name}/terrains/{code}/{k}"
                key = f"MGOpNull{w}{k.capitalize()}Alpha{code}"
                rows += [(key, f"{t[k]['alpha_9350']:.3f}", src + "/alpha_9350"), (key + "Lo", f"{t[k]['band'][0]:.3f}", src + "/band"), (key + "Hi", f"{t[k]['band'][1]:.3f}", src + "/band")]
            src = f"surrogate_model_null.json:runs/{name}/terrains/{code}/lift"
            key = f"MGOpNull{w}LiftAlpha{code}"
            rows += [(key, f"{t['lift']['value']:.3f}", src + "/value"), (key + "Lo", f"{t['lift']['band'][0]:.3f}", src + "/band"), (key + "Hi", f"{t['lift']['band'][1]:.3f}", src + "/band")]
            rows.append((f"MGOpNull{w}NonopenFlights{code}", str(t["nonopen_flights"]), f"surrogate_model_null.json:runs/{name}/terrains/{code}/nonopen_flights"))
    return rows


def write_tex(res):
    lines = ["% Operator null (H1): the surrogate operator on model tracks; generated by analyses/motion/model/surrogate_model.py from out/freeze/surrogate_model_null.json; do not edit.",
             f"% code version {res['params'].get('git_sha', '?')}; MGOpNull<Home|NoHome><Before|After>Alpha<terrain>: alpha* at 9350 s of all model flights, Lo/Hi 95% of 200 bootstrap draws over flights; Lift = after - before (paired band);",
             "% Home = the ground model g4, NoHome = g_loo_home (no homing); NonopenFlights: model flights with rho <= 0.8."]
    lines += [f"\\newcommand{{\\{n}}}{{{v}}} % {src}" for n, v, src in tex_lines(res)]
    TEX.write_text("\n".join(lines) + "\n")


def ld_headline(rung, code):
    """alpha*(9350 s) of all flights of the terrain in the frozen run of the rung (the macro of the headline), for the check `before == headline`."""
    from analyses.motion.model import numbers as nb
    return nb.frozen(f"{rung}_full.json")["metrics"][f"AlphaFlightNineThreeFiveZero{code}"]


if __name__ == "__main__":
    main()
