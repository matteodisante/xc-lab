"""The duration laws of glides, searches, climbs and breaks (step 2, Q4), from the phase table of phases.py.

Per phase, the events (durations) and the censored (lower bounds, cut by a gap) are counted per integer second in every
pilot x block cell. A search phase is the found and refound searches (events) with the failed and the cut ones (censored).

  - Kaplan-Meier survival of the phase, its median, its mean restricted to HORIZON (the pooled 99th percentile rounded up
    to ROUND digits) and its 90th percentile x_t;
  - the five laws of common/laws.FIVE by maximum likelihood on the durations above x0, conditional on exceeding x0 + 1/2
    (the continuity correction of integer durations), with the censored as lower bounds, for x0 in X0; AIC, and the tail
    score l_tail = sum over x_i > x_t of log f(x_i) / S(x_t) (the censored above x_t: log S(x_i) / S(x_t));
  - 90% bands of the parameters and of the Kaplan-Meier numbers at x0 = X0[0]: the pilot x block draws of twoway.py
    applied to the histograms of the cells (N_BOOT draws of each of the three one-way bootstraps).

Writes out/full/durations.json. `--subset <prefix>` keeps the phases of the pieces whose `range` label (taken from the decomposition cache of
the current mode, MOTION_POPULATION) is the prefix or under it, and writes to out/<mode>/<subset>/ (selection.out_dir).

    common/memguard.sh 3 uv run python -m analyses.motion.durations.fit [--sample] [--subset alps] [--boot N] [--workers W]
"""

import argparse
import json
import resource
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from analyses.motion.decomposition import selection, twoway
from analyses.motion.durations import phases
from common.laws import FIVE, PARAM_NAMES, fit_all, fit_law, logpdf, logsf

OUT = Path(__file__).parent / "out"
PHASES = ("glide", "search", "climb", "break")
EVENT_CLS, CENSORED_CLS = ("found", "refound"), ("failed", "cut")  # the searches that count
X0 = (15, 30)  # s; why: three intervals of the coarsest logger (5 s); the shortest phases are labelling flicker
N_BOOT = 200  # draws of each one-way bootstrap (600 in all); why: enough for the 90% band of a parameter
TAIL_P = 0.9  # x_t is the Kaplan-Meier percentile of the phase; why: the long phases weigh on H
HORIZON_P = 0.99  # the horizon of the restricted mean is this percentile of the pooled phase, rounded up; why: it covers nearly every phase
ROUND = 2  # significant digits of the horizon
CHUNK = 50  # draws per block of a matrix product
CURVE = 300  # points of the Kaplan-Meier curve kept for the figure
LOMAX_LIMIT = (2900, 9e5)  # a Lomax fit with mu or tau0 above this has no finite maximum (the exponential limit)
_STATE = {}


def init(mats, weights):
    _STATE.update(matrices=mats, weights=weights)


def restrict(t, subset):
    """The phases of `t` whose piece has a `range` label that is `subset` or under it. phases.parquet has no label, so it is taken from
    the decomposition cache by (flight_id, piece); pilot and block are coded again from 0, as the bootstrap draws over their codes."""
    ranges = selection.piece_ranges(phases.STEP1 / phases.STEP1_NAME)
    label = t[["flight_id", "piece"]].merge(ranges, how="left", on=["flight_id", "piece"])["range"]
    assert label.notna().all(), "a phase has a piece that the decomposition cache lacks"
    t = t[selection.in_subset(label.to_numpy(), subset)].copy()
    for k in ("pilot", "block"):
        t[k] = np.unique(t[k].to_numpy(), return_inverse=True)[1].ravel().astype(np.int32)
    return t


def phase_sets(t):
    """{phase: (events, censored)}, each the pair (duration, cell) of arrays of the phase table `t`, and the cells."""
    cells, cell = np.unique(t["pilot"].to_numpy(np.int64) * (int(t["block"].max()) + 1) + t["block"].to_numpy(), return_inverse=True)
    t = t.assign(cell=cell.ravel())
    out = {}
    for name in PHASES:
        rows = t[t["kind"] == name]
        if name == "search":
            event, censored = rows["cls"].isin(EVENT_CLS), rows["cls"].isin(CENSORED_CLS)
        else:
            event, censored = ~rows["censored"], rows["censored"]
        out[name] = tuple((rows.loc[m, "duration"].to_numpy(), rows.loc[m, "cell"].to_numpy()) for m in (event, censored))
    return out, cells


def matrices(sets, n_cells):
    """Per phase: the sorted distinct durations, and the sparse (cells, durations) counts of the events and the censored."""
    out = {}
    for name, ((de, ce), (dc, cc)) in sets.items():
        vals = np.unique(np.concatenate([de, dc]))
        count = lambda d, c: coo_matrix((np.ones(len(d)), (c, np.searchsorted(vals, d))), shape=(n_cells, len(vals))).tocsr()
        out[name] = (vals.astype(float), count(de, ce), count(dc, cc))
    return out


def km(e, c):
    """Kaplan-Meier survival just after each value, from the events e and the censored c at each (along the last axis);
    at a tie the censored stay at risk."""
    n = np.cumsum((e + c)[..., ::-1], axis=-1)[..., ::-1]
    return np.cumprod(1 - np.divide(e, n, out=np.zeros_like(e, float), where=n > 0), axis=-1)


def quantile(vals, s, p):
    """The first value where the survival s is at most 1 - p (NaN if it never is), along the last axis."""
    below = s <= 1 - p
    return np.where(below.any(-1), vals[np.argmax(below, -1)], np.nan)


def restricted_mean(vals, s, horizon):
    """The area under the survival s (a step function, 1 before the first value, constant after the last) up to `horizon`."""
    t = np.minimum(vals, horizon)
    return t[0] + (s * np.diff(np.r_[t, horizon])).sum(-1)


def round_up(x, digits=ROUND):
    """x rounded up to `digits` significant digits."""
    unit = 10.0 ** (np.floor(np.log10(x)) - digits + 1)
    return float(np.ceil(x / unit) * unit)


def tail_score(name, p, vals, e, c, xt):
    """l_tail of the law (name, p): over the events above xt log f(x) / S(xt), over the censored above xt
    log S(x) / S(xt); xt is a value of the grid, so the conditioning point is xt + 1/2."""
    above = vals > xt
    s = logsf(name, p, xt + 0.5)
    return float(np.sum(e[above] * logpdf(name, p, vals[above])) + np.sum(c[above] * logsf(name, p, vals[above])) - (e[above].sum() + c[above].sum()) * s)


def point_fits(vals, e, c, x0, xt):
    """The five laws at x0 on the part of the histograms above it: {law: {params, aic, daic, ltail, ltail_rank}}, the law
    of the lowest AIC and the law of the highest l_tail."""
    keep = vals > x0
    fits = fit_all(vals[keep], e[keep], x0 + 0.5, k=c[keep], laws=FIVE)
    out = {n: {"names": list(PARAM_NAMES[n]), "params": list(p), "aic": a, "ltail": tail_score(n, p, vals, e, c, xt)} for n, (p, a) in fits.items()}
    best, tail = min(out, key=lambda n: out[n]["aic"]), max(out, key=lambda n: out[n]["ltail"])
    rank = {n: 1 + sum(out[m]["ltail"] > out[n]["ltail"] for m in out) for n in out}
    for n in out:
        out[n].update(daic=out[n]["aic"] - out[best]["aic"], ltail_rank=rank[n])
    return {"x0": x0, "events": float(e[keep].sum()), "censored": float(c[keep].sum()), "laws": out, "best_aic": best, "best_tail": tail,
            "agree": best == tail, "limit": [n for n in FIVE if n == "lomax" and (out[n]["params"][0] > LOMAX_LIMIT[0] or out[n]["params"][1] > LOMAX_LIMIT[1])]}


def chosen(point):
    """The law of a fit at one x0: the one of highest l_tail; a Lomax at its exponential limit is the exponential."""
    law = point["best_tail"]
    return "exponential" if law in point["limit"] else law


def run_phase(name):
    """Everything of one phase: counts, Kaplan-Meier numbers, fits at each x0, and the draws of their bands."""
    vals, E, C = _STATE["matrices"][name]
    weights = _STATE["weights"]
    n_events, n_censored = E.sum(), C.sum()
    e0, c0 = np.asarray(E.sum(0)).ravel(), np.asarray(C.sum(0)).ravel()
    s0 = km(e0, c0)
    top = float(quantile(vals, s0, HORIZON_P))
    horizon = round_up(vals[-1] if np.isnan(top) else top)
    xt = float(quantile(vals, s0, TAIL_P))
    fits = {str(x0): point_fits(vals, e0, c0, x0, xt) for x0 in X0}
    first = fits[str(X0[0])]
    start = {n: first["laws"][n]["params"] for n in FIVE}
    keep = vals > X0[0]
    stats = []  # per draw: median, restricted mean, x_t, 99th percentile, then the parameters of the laws
    for a in range(0, len(weights), CHUNK):
        w = weights[a:a + CHUNK].astype(float)
        e, c = (E.T @ w.T).T, (C.T @ w.T).T
        s = km(e, c)
        km_part = np.column_stack([quantile(vals, s, 0.5), restricted_mean(vals, s, horizon), quantile(vals, s, TAIL_P), quantile(vals, s, HORIZON_P)])
        for row in range(len(w)):
            params = [fit_law(n, vals[keep], e[row, keep], X0[0] + 0.5, start[n], c[row, keep]) for n in FIVE]
            stats.append(np.r_[km_part[row], np.concatenate(params)])
    return name, {"events": float(n_events), "censored": float(n_censored), "horizon": horizon, "xt": xt, "fits": fits,
                  "stats": np.array(stats), "survival": s0, "vals": vals}


def curve(vals, s, x0):
    """The Kaplan-Meier survival given a duration above x0, at CURVE values spaced as the logarithm of their rank above
    x0, for the figure."""
    above = np.flatnonzero(vals > x0)
    pick = above[0] + np.unique(np.geomspace(1, len(above), CURVE).astype(int) - 1)
    return {"x": vals[pick].tolist(), "survival": (s[pick] / s[above[0] - 1]).tolist()}


def collect(r):
    """The JSON entry of a phase from its worker's result."""
    stats = r["stats"]
    q = twoway.quote(stats)
    cols = {"median": 0, "mean": 1, "xt": 2, "q99": 3}
    out = {"events": r["events"], "censored": r["censored"], "share_censored": r["censored"] / (r["events"] + r["censored"]),
           "horizon": r["horizon"], "xt": r["xt"], "fits": r["fits"], "curve": curve(r["vals"], r["survival"], X0[0]),
           "km": {k: {"value": q["value"][j], "band": [q["band"][0][j], q["band"][1][j]]} for k, j in cols.items()}}
    j = len(cols)
    for n in FIVE:
        k = len(PARAM_NAMES[n])
        out["fits"][str(X0[0])]["laws"][n]["band"] = [[q["band"][0][j + i], q["band"][1][j + i]] for i in range(k)]
        j += k
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", action="store_true", help="read the phases of the sample of phases.py")
    p.add_argument("--boot", type=int, default=N_BOOT, help="draws of each one-way bootstrap")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--subset", help="keep the phases of the pieces whose range label is this prefix or under it (alps, plain, plain/Normandy, ...)")
    args = p.parse_args()
    t0 = time.time()
    folder = phases.CACHE / phases.NAME / ("sample" if args.sample else "")
    t = pd.read_parquet(folder / "phases.parquet")
    if args.subset:
        t = restrict(t, args.subset)
    sets, cells = phase_sets(t)
    nb = int(t["block"].max()) + 1
    counts = twoway.counts(cells // nb, cells % nb, np.random.default_rng(twoway.SEED), args.boot)
    weights = np.vstack([np.ones((1, len(cells)), np.uint8), counts])  # row 0: every cell once, the point estimate
    res = {"folder": str(folder), **({"selection": {"mode": selection.MODE, "subset": args.subset}} if args.subset or selection.MODE != "mountain" else {}),
           "params": {"x0": X0, "n_boot": args.boot, "seed": twoway.SEED, "tail_p": TAIL_P, "horizon_p": HORIZON_P, "round": ROUND},
           "population": {"phases": len(t), "pieces": int(t[["flight_id", "piece"]].drop_duplicates().shape[0]), "flights": int(t["flight_id"].nunique()),
                          "pilots": int(t["pilot"].nunique()), "blocks": int(t["block"].nunique()), "cells": len(cells)},
           "search_classes": t[t["kind"] == "search"]["cls"].value_counts().to_dict(), "phases": {}}
    ex = t[(t["kind"] == "search") & (t["cls"] == "exit")]["duration"]
    res["exits"] = {"count": len(ex), "median": float(ex.median())}
    del t
    with Pool(min(args.workers, len(PHASES)), initializer=init, initargs=(matrices(sets, len(cells)), weights)) as pool:
        for name, r in pool.imap_unordered(run_phase, PHASES):
            res["phases"][name] = collect(r)
            print(f"{name}: {time.time() - t0:.0f} s", flush=True)
    res["peak_rss_mb"] = max(resource.getrusage(r).ru_maxrss for r in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)) / 2**20
    res["seconds"] = time.time() - t0
    out = selection.out_dir(OUT, args.subset, args.sample)
    out.mkdir(parents=True, exist_ok=True)
    (out / "durations.json").write_text(json.dumps(res))
    print(f"{res['seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB")


if __name__ == "__main__":
    main()
