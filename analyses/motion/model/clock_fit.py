"""Glide and break durations of the open flights and their parametric laws (exponential, Weibull, lognormal, gamma) fitted by maximum likelihood with right censoring.

Durations: the legs (`decomposition/objects.legs`) of the 1 s pieces of the real open flights (rho > 0.8) after the departure (`departure.cut_piece`), glide flags of the refit labels; a glide is a
glide run, a break is everything between two glides (the definition of the route of the paper and of `break_speed.py`). Duration = b - a seconds of the leg. The first and the last leg of every piece
touch the edge of the observation (gap, departure cut, landing): they are kept as right-censored observations. The current simulator inputs T_f, T_s (`inputs.py`) are the means of exponentials,
share of glide time x 3600 / glides per hour and its complement; only the shape changes here.

Floor: if the Kaplan-Meier survival is 1 up to a minimum duration (a floor of the labeller, `FLOOR_*`), the laws are fitted on duration - floor.
Bootstrap: flights drawn with replacement (one-way: the draws are of the flights of the terrain), 200 draws, 90% band of the parameters of the best family.

    MOTION_POPULATION=relief80 common/memguard.sh 6 python -m analyses.motion.model.clock_fit --stage read --workers 4
    MOTION_POPULATION=relief80 common/memguard.sh 3 python -m analyses.motion.model.clock_fit --stage fit
    MOTION_POPULATION=relief80 common/memguard.sh 2 python -m analyses.motion.model.clock_fit --stage figure
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from analyses.motion.decomposition import objects as ob
from analyses.motion.decomposition import run_objects as ro
from analyses.motion.model import icrw_open as io
from analyses.motion.paper import departure as dp
from analyses.motion.paper.departure_sample import read_flight

OUT = io.OUT
FAMILIES = ("exponential", "weibull", "lognormal", "gamma")
STATES = ("glide", "break")
N_BOOT = 200
MIN_RISK = 100  # at risk: range of the check of |S_KM - S_fit|
NQ = 20000  # quantile grid of the simulator tables
SEED = 20261215


# ------------------------------------------------------------------------------------------------------------ reading
def leg_durations(glide):
    """(duration s, censored, is_glide) arrays of the legs of one piece; the first and the last leg are censored."""
    L = ob.legs(np.asarray(glide, bool))
    d = np.array([b - a for a, b, _ in L], float)
    g = np.array([x for _, _, x in L], bool)
    c = np.zeros(len(L), bool)
    if len(L):
        c[0] = c[-1] = True
    return d, c, g


def dur_chunk(job):
    k, rows = job
    out = io.G["cache"] / "dur" / f"chunk_{k:05d}.npz"
    if out.exists():
        return k, 0
    runs = ro.read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    F, D, C, Gl = [], [], [], []
    for row in rows.itertuples():
        fid = int(row.flight_id)
        try:
            got = read_flight(row, runs.get(fid, empty))
            if got is None:
                continue
            plist, _, t_dep, _, _ = got
            if np.isnan(t_dep) or not plist:
                continue
            for p in plist:
                c = dp.cut_piece(p["t0"], p["xy"], p["glide"], t_dep)
                if c is None:
                    continue
                d, cen, g = leg_durations(c[2])
                F.append(np.full(len(d), fid))
                D.append(d)
                C.append(cen)
                Gl.append(g)
        except Exception as e:
            print(f"flight {fid}: {type(e).__name__}: {e}", flush=True)
    cat = lambda x, t: np.concatenate(x) if x else np.zeros(0, t)
    tmp = out.with_name(out.stem + "_tmp.npz")
    np.savez_compressed(tmp, fid=cat(F, int), d=cat(D, float), cens=cat(C, bool), glide=cat(Gl, bool))
    tmp.rename(out)
    return k, len(F)


def stage_read(workers, limit=None):
    io.setup()
    cache = io.G["cache"] = io.cache_dir()
    (cache / "dur").mkdir(exist_ok=True)
    table = io.G["table"]
    jobs = [(k, table.iloc[a:a + io.BATCH_DATA]) for k, a in enumerate(range(0, len(table), io.BATCH_DATA))]
    jobs = [j for j in jobs if not (cache / "dur" / f"chunk_{j[0]:05d}.npz").exists()]
    jobs = jobs[:limit] if limit else jobs
    print(f"{len(table)} open flights, {len(jobs)} chunks to do", flush=True)
    io.run_pool(dur_chunk, jobs, workers, "dur")


def read_legs(cache=None):
    """DataFrame fid, d, cens, glide of all legs, and the terrain index of each flight (Series)."""
    cache = cache or io.cache_dir()
    zs = [np.load(f) for f in sorted((cache / "dur").glob("chunk_?????.npz"))]
    df = pd.DataFrame({k: np.concatenate([z[k] for z in zs]) for k in ("fid", "d", "cens", "glide")})
    return df


# ------------------------------------------------------------------------------------------------------------ Kaplan-Meier and MLE
def kaplan_meier(d, cens):
    """(t, S, at_risk) at the distinct uncensored durations (right censoring)."""
    d, cens = np.asarray(d, float), np.asarray(cens, bool)
    t = np.unique(d[~cens])
    ev = np.array([np.sum((d == x) & ~cens) for x in t]) if len(t) < 3000 else np.bincount(np.searchsorted(t, d[~cens]), minlength=len(t))
    n_ge = len(d) - np.searchsorted(np.sort(d), t, side="left")
    S = np.cumprod(1.0 - ev / n_ge)
    return t, S, n_ge


def km_at(t, S, x):
    """Right-continuous KM survival at x (1 before the first event)."""
    i = np.searchsorted(t, x, side="right") - 1
    return np.where(i >= 0, S[np.clip(i, 0, None)], 1.0)


def dist(family, theta):
    """scipy frozen distribution of the family with parameters theta (positive scale first parametrisation: see PARAMS)."""
    if family == "exponential":
        return stats.expon(scale=theta[0])
    if family == "weibull":
        return stats.weibull_min(theta[0], scale=theta[1])
    if family == "lognormal":
        return stats.lognorm(theta[1], scale=np.exp(theta[0]))
    if family == "gamma":
        return stats.gamma(theta[0], scale=theta[1])
    raise ValueError(family)


PARAMS = {"exponential": ("scale_s",), "weibull": ("shape", "scale_s"), "lognormal": ("mu", "sigma"), "gamma": ("shape", "scale_s")}


def logpdf_logsf(family, theta, x):
    """(log density, log survival) of the family at x > 0, closed forms (scipy.stats objects are 50 times slower in the bootstrap)."""
    if family == "exponential":
        s = theta[0]
        return -np.log(s) - x / s, -x / s
    if family == "weibull":
        k, s = theta
        r = x / s
        return np.log(k) - np.log(s) + (k - 1) * np.log(r) - r ** k, -(r ** k)
    if family == "lognormal":
        mu, sg = theta
        z = (np.log(x) - mu) / sg
        return -np.log(x) - np.log(sg) - 0.5 * np.log(2 * np.pi) - 0.5 * z * z, special.log_ndtr(-z)
    k, s = theta
    r = x / s
    return (k - 1) * np.log(x) - r - special.gammaln(k) - k * np.log(s), np.log(np.maximum(special.gammaincc(k, r), 1e-300))


def nll(family, theta, x, w, cens):
    """Negative log-likelihood of the values x (> 0) with weights w, right-censored where cens."""
    lp, ls = logpdf_logsf(family, theta, x)
    v = -(w * np.where(cens, ls, lp)).sum()
    return v if np.isfinite(v) else 1e30


def start_values(family, x, w, cens):
    ev = x[~cens]
    m = np.average(x, weights=w)
    if family == "exponential":
        return [m]
    if family == "weibull":
        return [0.9, m]
    if family == "lognormal":
        l = np.log(np.maximum(ev, 1e-3))
        return [l.mean(), max(l.std(), 0.1)]
    v = max(np.average((x - m) ** 2, weights=w), 1e-6)
    return [m * m / v, v / m]


def fit(family, x, w, cens):
    """(theta, nll) by maximum likelihood on the log-parameters (Nelder-Mead from moment-like starts, then a polish)."""
    x, w, cens = np.asarray(x, float), np.asarray(w, float), np.asarray(cens, bool)
    s0 = start_values(family, x, w, cens)
    pos = [True] * len(s0)
    if family == "lognormal":
        pos = [False, True]

    def f(p):
        th = [np.exp(v) if q else v for v, q in zip(p, pos)]
        return nll(family, th, x, w, cens)

    p0 = [np.log(v) if q else v for v, q in zip(s0, pos)]
    r = optimize.minimize(f, p0, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 4000})
    r = optimize.minimize(f, r.x, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 4000})
    th = [float(np.exp(v)) if q else float(v) for v, q in zip(r.x, pos)]
    return th, float(r.fun)


def aic(nll_v, k):
    return 2 * k + 2 * nll_v


FLOOR_S = 0.0  # no floor: the shortest uncensored legs (0 s glides, 2 s breaks) are 0.2-0.3% of the legs each, no spike, so the survival starts at 1 without a plateau (see min_s, share_at_min)


def floor_of(d, cens):
    """(floor used, smallest uncensored duration, share of the uncensored legs at it): the floor is FLOOR_S = 0 unless a spike at the minimum says otherwise."""
    ev = d[~cens]
    m = float(ev.min())
    return FLOOR_S, m, float((ev == m).mean())


def compress(x, cens):
    """Unique (x, cens) pairs with counts."""
    df = pd.DataFrame({"x": x, "c": cens})
    g = df.groupby(["x", "c"]).size().reset_index(name="n")
    return g["x"].to_numpy(float), g["c"].to_numpy(bool), g["n"].to_numpy(float)


def fit_cell(d, cens, floor):
    """dict per family: theta, nll, aic, for the legs d (s) with floor subtracted (a leg at the floor keeps x = 0.5 s: the density is evaluated at x > 0)."""
    x = np.maximum(d - floor, 0.5)
    xs, cs, ws = compress(x, cens)
    out = {}
    for fam in FAMILIES:
        th, v = fit(fam, xs, ws, cs)
        out[fam] = {"theta": th, "nll": v, "aic": aic(v, len(th))}
    return out


def survival_check(fam, theta, floor, d, cens):
    """max |S_KM - S_fit| over the durations with at least MIN_RISK at risk, and where it is."""
    t, S, n = kaplan_meier(d, cens)
    ok = n >= MIN_RISK
    x = np.maximum(t[ok] - floor, 0.0)
    Sf = dist(fam, theta).sf(x)
    Sf = np.where(t[ok] < floor, 1.0, Sf)
    diff = np.abs(S[ok] - Sf)
    j = int(np.argmax(diff))
    return float(diff[j]), float(t[ok][j])


def cell_fit(d, fid, cens, rng, n_boot=N_BOOT):
    """The full fit of one (terrain, state) cell: KM, the four fits, the best by AIC, the check and the bootstrap band of the best family."""
    floor, dmin, share = floor_of(d, cens)
    fits = fit_cell(d, cens, floor)
    order = sorted(FAMILIES, key=lambda f: fits[f]["aic"])
    best = order[0]
    res = {"n_legs": int(len(d)), "n_censored": int(cens.sum()), "n_flights": int(len(np.unique(fid))), "mean_s": float(d.mean()), "floor_s": floor, "min_s": dmin, "share_at_min": share, "fits": fits, "best": best,
           "delta_aic_to_second": float(fits[order[1]]["aic"] - fits[best]["aic"]), "order": order}
    res["max_dS"] = {f: dict(zip(("value", "at_s"), survival_check(f, fits[f]["theta"], floor, d, cens))) for f in FAMILIES}
    res["mean_fit_s"] = {f: float(floor + dist(f, fits[f]["theta"]).mean()) for f in FAMILIES}
    u, inv = np.unique(fid, return_inverse=True)
    boot = []
    x = np.maximum(d - floor, 0.5)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv].astype(float)
        m = w > 0
        xs, cs, ws = compress_w(x[m], cens[m], w[m])
        th, _ = fit(best, xs, ws, cs)
        boot.append(th)
    boot = np.array(boot)
    lo, hi = np.percentile(boot, (5, 95), axis=0)
    res["bootstrap"] = {"n_boot": n_boot, "level": 0.9, "params": list(PARAMS[best]), "lo": lo.tolist(), "hi": hi.tolist()}
    return res


def compress_w(x, cens, w):
    df = pd.DataFrame({"x": x, "c": cens, "w": w})
    g = df.groupby(["x", "c"])["w"].sum().reset_index()
    return g["x"].to_numpy(float), g["c"].to_numpy(bool), g["w"].to_numpy(float)


# ------------------------------------------------------------------------------------------------------------ tables for the simulator
def quantile_tables(fam, theta, floor, nq=NQ):
    """(duration quantiles, residual quantiles) on the grid u = k / nq, k = 0 .. nq (the last at 1 - 1e-7): the inverse cdf of the duration D = floor + X, and of the residual life of the
    equilibrium (stationary) renewal process, F_e(y) = (1 / E[D]) integral_0^y P(D > s) ds, which draws the first interval of a flight (a random time falls in a length-biased interval)."""
    D = dist(fam, theta)
    u = np.minimum(np.arange(nq + 1) / nq, 1 - 1e-7)
    q = floor + D.ppf(u)
    ymax = floor + float(D.ppf(1 - 1e-9))
    y = np.unique(np.r_[np.linspace(0, ymax, 60001), np.geomspace(1e-3, ymax, 4000)])
    S = np.where(y < floor, 1.0, D.sf(np.maximum(y - floor, 0.0)))
    cum = np.r_[0.0, np.cumsum(0.5 * (S[1:] + S[:-1]) * np.diff(y))]
    mean = floor + float(D.mean())
    Fe = cum / mean
    r = np.interp(u, Fe / max(Fe[-1], 1e-12), y)
    return q, r


def stage_fit():
    io.setup()
    legs = read_legs()
    fl = io.G["fl"][["flight_id", "ti"]].set_index("flight_id")["ti"]
    legs["ti"] = fl.reindex(legs["fid"].to_numpy()).to_numpy()
    legs = legs[legs["ti"].notna()]
    rng = np.random.default_rng(SEED)
    res = {"definition": __doc__.split("\n\n")[0], "terrains": {}}
    tabs = {}
    for t, code in enumerate(io.TERR):
        res["terrains"][code] = {}
        for st, isg in (("glide", True), ("break", False)):
            m = (legs["ti"] == t) & (legs["glide"] == isg)
            x = legs[m]
            c = cell_fit(x["d"].to_numpy(), x["fid"].to_numpy(), x["cens"].to_numpy(bool), rng)
            res["terrains"][code][st] = c
            b = c["best"]
            q, r = quantile_tables(b, c["fits"][b]["theta"], c["floor_s"])
            tabs[f"{code}_{st}_q"], tabs[f"{code}_{st}_r"] = q, r
            print(code, st, b, {k: round(v, 4) for k, v in zip(PARAMS[b], c["fits"][b]["theta"])}, "dAIC", round(c["delta_aic_to_second"], 1), "maxdS", {f: round(c["max_dS"][f]["value"], 3) for f in FAMILIES},
                  "floor", c["floor_s"], flush=True)
    ld = io.ld
    ld.load_inputs()
    for code in io.TERR:
        P = ld.G["inputs"]["E"][code]["P"]
        res["terrains"][code]["current_inputs"] = {"T_f_s": float(P[io.sm.T_F]), "T_s_s": float(P[io.sm.T_S]), "F_M": float(P[io.sm.F_M])}
    res["params"] = {"n_boot": N_BOOT, "level": 0.9, "bootstrap": "flights of the terrain drawn with replacement", "min_at_risk": MIN_RISK, "seed": SEED, "quantile_grid": NQ}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "clock_fit.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(io.cache_dir() / "clock_tables.npz", **tabs)
    return res


# ------------------------------------------------------------------------------------------------------------ figure
def stage_figure():
    for loglog in (False, True):
        figure(loglog)


def figure(loglog):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from common import palette as pal

    res = json.loads((OUT / "clock_fit.json").read_text())
    legs = read_legs()
    io.setup()
    fl = io.G["fl"][["flight_id", "ti"]].set_index("flight_id")["ti"]
    legs["ti"] = fl.reindex(legs["fid"].to_numpy()).to_numpy()
    tcol = (pal.TERRAIN["lowland"], pal.TERRAIN["low"], pal.TERRAIN["high"])
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.4), sharey="row")
    rng = np.random.default_rng(1)
    for j, code in enumerate(io.TERR):
        for i, (st, isg) in enumerate((("glide", True), ("break", False))):
            ax = axs[i, j]
            c = res["terrains"][code][st]
            x = legs[(legs["ti"] == j) & (legs["glide"] == isg)]
            d, cens, fid = x["d"].to_numpy(), x["cens"].to_numpy(bool), x["fid"].to_numpy()
            t, S, n = kaplan_meier(d, cens)
            ok = n >= MIN_RISK
            u, inv = np.unique(fid, return_inverse=True)
            grid = t[ok][::max(1, ok.sum() // 150)]
            # band of the KM: bootstrap over flights by weights (weighted KM)
            B = []
            for _ in range(60):
                w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv].astype(float)
                B.append(km_weighted(d, cens, w, grid))
            lo, hi = np.nanpercentile(np.array(B), (5, 95), axis=0)
            ax.fill_between(grid, lo, hi, color=tcol[j], alpha=0.3, lw=0)
            ax.plot(t[ok], S[ok], color=tcol[j], lw=2, label="Kaplan-Meier")
            fl_ = c["floor_s"]
            b = c["best"]
            xs = np.linspace(fl_, t[ok].max(), 600)
            ax.plot(xs, dist(b, c["fits"][b]["theta"]).sf(xs - fl_), color="0.1", lw=1.4, label=f"best: {b}")
            ax.plot(xs, dist("exponential", c["fits"]["exponential"]["theta"]).sf(xs - fl_), color="0.5", lw=1.1, ls="--", label="exponential")
            ax.set_yscale("log")
            ax.set_ylim(1e-3, 1.2)
            if loglog:
                ax.set_xscale("log")
                ax.set_xlim(10, None)
            ax.set_title(f"{code}  {st}  ({c['n_legs']} legs)", fontsize=9)
            if i == 1:
                ax.set_xlabel("duration (s)")
            if j == 0:
                ax.set_ylabel("survival")
            ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"icrw_open_survival{'_loglog' if loglog else ''}.{ext}", dpi=160)
    plt.close(fig)


def km_weighted(d, cens, w, grid):
    """Weighted KM survival at the grid points (weights = bootstrap counts of the flights)."""
    o = np.argsort(d, kind="stable")
    d, cens, w = d[o], cens[o], w[o]
    ev = ~cens & (w > 0)
    t = np.unique(d[ev])
    if not len(t):
        return np.full(len(grid), np.nan)
    wev = np.bincount(np.searchsorted(t, d[ev]), weights=w[ev], minlength=len(t))
    cw = np.cumsum(w[::-1])[::-1]  # weight at risk at index i: sum of w for sorted index >= i
    risk = cw[np.searchsorted(d, t, side="left")]
    S = np.cumprod(1.0 - wev / risk)
    return km_at(t, S, grid)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("read", "fit", "figure"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    t0 = time.time()
    {"read": lambda: stage_read(a.workers, a.limit), "fit": stage_fit, "figure": stage_figure}[a.stage]()
    print(f"{a.stage} done {(time.time() - t0) / 60:.1f} min", file=sys.stdout, flush=True)


if __name__ == "__main__":
    main()
