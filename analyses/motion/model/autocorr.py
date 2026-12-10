"""The autocorrelations of the motion, from the per-piece cache of run_model.py, with the pilot x block bands of twoway.py.

Direction memory C(u) = <cos Delta theta(u)> of the route and of the flight path in arc length, one weight per piece (the
mean over the pieces that enter the lag u of their own mean of t_i . t_(i+k)). Velocity autocorrelation in time
C_v(tau) = <v(t) . v(t + tau)> / <v^2> of the flight, route + clock and route, and of the clock speed dS/dt centred on the
piece mean: the mean over the pieces that enter tau of their covariance over the mean over the same pieces of their variance.
A piece enters the lag u (tau) when its length L (duration T) is at least u / SUPPORT (tau / SUPPORT), and a lag is kept while
at least MIN_FLIGHTS flights enter it. Bands: 90%, N_BOOT draws of each of the three one-way bootstraps of twoway.py.

On the tail of C(u), from the lag where C falls below TAIL_START to the last lag whose 90% band lies above 0 (beyond it C is
indistinguishable from 0 or negative, and log C is undefined), two fits of log C (exponential: log C against u; power law: log C against log u) and their rms residuals;
l = integral of C(u) du up to the last lag. The check: MSD(s) = h^2 [k + 2 sum_(m<k) (k - m) C(m)] with s = k h, predicted from
C(u) against the chained MSD* of the route in arc length (the step-1 estimator), both as alpha*(s).

    common/memguard.sh 3 uv run python -m analyses.motion.model.autocorr [--cache DIR] [--out DIR]
    common/memguard.sh 2 uv run python -m analyses.motion.model.autocorr --plot [--out DIR]   # redraw from autocorr.json

The figures go to --out (PDF and PNG) and, when --out is out/full, as PDF to story/figures/ as memory_route, memory_velocity and memory_msdcheck.
`--subset <prefix>` keeps the pieces whose `range` label is the prefix or under it and writes to out/<mode>/<subset>/ (selection.out_dir).
"""

import argparse
import json
import resource
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from analyses.motion import figstyle as fs
from analyses.motion import freeze as fz
from analyses.motion.decomposition import aggregate, selection, twoway
from analyses.motion.decomposition.figures import BAND_ALPHA, OBJ, at_guide, curve
from analyses.motion.model import corr
from analyses.motion.model.run_model import CACHE, NAME

OUT = Path(__file__).parent / "out" / "full"
FIGURES = Path(__file__).parents[1] / "story" / "figures"
N_BOOT = fz.nboot(200)  # draws of each one-way bootstrap; why: the bands of this step (the 1000 of step 1 cost five times more)
SUPPORT, MIN_FLIGHTS = aggregate.SUPPORT, aggregate.MIN_FLIGHTS  # as step 1
TAIL_START = 0.5  # C below this starts the tail; why: user, where the memory is half gone
LIMIT_KM = 70  # km; the figure of C(u) ends here: beyond, C is not positive and has no place on a log axis
BREAK_TOL = 0.05  # the exponential regime of C ends at the last lag up to which an exponential fit stays within 5% of C; why: user, the bar of memory_route_semilog
SEMILOG_LINEAR_KM = 190  # km; the linear panel of memory_route_semilog shows the whole supported C, negative lobe included
PROMINENCE = 0.02  # a minimum or maximum of C_v counts when it stands this far above the rest; why: below, wiggles are within the bands
U_M = corr.KS * corr.H_M
COLOR = {"route": OBJ["route"][0], "path": "#7A7A7A"}
LABEL = {"route": "route", "path": "flight path"}
SERIES = dict(zip(corr.VELOCITIES, ("flight", "route + clock", "route", "clock speed")))
VEL_COLOR = {"flight": OBJ["flight"][0], "route_clock": OBJ["route_clock"][0], "route": OBJ["route"][0], "clock": OBJ["clock"][0]}


def stream(files, cell, make):
    """The cells' sums over the pieces of the chunks, M (cells, columns), and the flights entering each lag. `make(z)` gives the
    columns of the pieces of a chunk and the matrix of the lags they enter; `cell`: the cell of each piece in the chunks' order."""
    M, flights, start = None, 0, 0
    for f in files:
        z = np.load(f)
        c = cell[start:start + len(z["flight_id"])]
        start += len(c)
        if not len(c):
            continue
        X, ok = make(z)
        fid = z["flight_id"]
        if (c < 0).any():  # a piece left out (outside the subset)
            X, ok, c, fid = X[c >= 0], ok[c >= 0], c[c >= 0], fid[c >= 0]
        M = np.zeros((cell.max() + 1, X.shape[1])) if M is None else M
        aggregate.add(M, c, X)
        flights = flights + np.array([np.unique(fid[ok[:, j]]).size for j in range(ok.shape[1])])
    return M, flights


def weighted(counts, M):
    """Row 0 the sum over the cells, then one row per draw of `counts`: the cells weighted by their count."""
    out = np.empty((1 + len(counts), M.shape[1]))
    out[0] = M.sum(0)
    for a in range(0, len(counts), twoway.CHUNK):
        out[1 + a:1 + a + twoway.CHUNK] = counts[a:a + twoway.CHUNK].astype(float) @ M
    return out


def route_columns(z):
    """Per piece: route and flight path means of t_i . t_(i+k) and the pieces entering each lag (u = k h), then the MSD chain
    columns of the route (first lag, its pieces, and the sums at k and k + 1 over the pieces that enter k + 1)."""
    L, Lp, cnt = z["L"], z["L_path"], z["dir_cnt"]
    ok, okp = (cnt[:, 0] > 0) & (L[:, None] >= U_M / SUPPORT), (cnt[:, 1] > 0) & (Lp[:, None] >= U_M / SUPPORT)
    c = z["dir_num"] / np.maximum(cnt, 1)
    m = z["msd_num"] / (cnt[:, 0] + 1)
    return np.hstack([c[:, 0] * ok, ok, c[:, 1] * okp, okp, m[:, :1] * ok[:, :1], ok[:, :1], m[:, :-1] * ok[:, 1:], m[:, 1:] * ok[:, 1:]]), ok


def velocity_columns(i):
    """The columns of series i of VELOCITIES: per piece its covariance at each lag and its variance, on the lags it enters."""
    def make(z):
        T = z["T"].astype(float)
        ok = (T[:, None] - corr.V_LAGS > 0) & (T[:, None] >= corr.V_LAGS / SUPPORT)
        cov = z["vel_num"][:, i].astype(float) / np.maximum(T[:, None] - corr.V_LAGS, 1)
        return np.hstack([cov * ok, (z["vel_ssq"][:, i] / T)[:, None] * ok]), ok
    return make


def kept(flights):
    """How many lags keep MIN_FLIGHTS flights (up to the first that does not)."""
    return len(flights) if (flights >= MIN_FLIGHTS).all() else int(np.argmin(flights >= MIN_FLIGHTS))


def chain(R, K):
    """log10 MSD* of the rows of R, (rows, K lags), from the MSD chain columns of route_columns (the step-1 chain)."""
    n = len(corr.KS)
    first = np.log10(R[:, [4 * n]] / R[:, [4 * n + 1]])
    A, B = R[:, 4 * n + 2:5 * n + 1], R[:, 5 * n + 1:]
    return np.cumsum(np.hstack([first, np.log10(B[:, :K - 1] / A[:, :K - 1])]), axis=1)


def msd_from_c(c, h=corr.H_M):
    """MSD(k h) of unit steps of length h whose directions have the memory c(m), m = 0..n (c[0] = 1), for k = 0..n:
    h^2 [k + 2 sum_(m=1)^(k-1) (k - m) c(m)]."""
    m = np.arange(len(c))
    s0, s1 = np.cumsum(np.where(m > 0, c, 0.0)), np.cumsum(m * np.where(m > 0, c, 0.0))
    out = np.zeros(len(c))
    out[1:] = h ** 2 * (m[1:] + 2 * (m[1:] * s0[:-1] - s1[:-1]))
    return out


def predicted_msd(c, ks, h=corr.H_M):
    """msd_from_c at the lags ks (steps), for the memory c on the grid KS interpolated log-linearly."""
    m = np.arange(ks.max() + 1)
    cm = np.interp(np.log(np.maximum(m, 1)), np.log(corr.KS[:len(c)]), c)
    return msd_from_c(np.r_[1.0, cm[1:]], h)[ks]


def alpha_of(log_msd, lags):
    """alpha* of the rows of log10 MSD (rows, lags): half the local slope in the window of aggregate.local_weights; NaN where a lag of
    the window is NaN."""
    w = aggregate.local_weights(np.asarray(lags, float))
    bad = np.isnan(log_msd)
    out = 0.5 * np.where(bad, 0.0, log_msd) @ w.T
    out[bad.astype(float) @ (w != 0).T.astype(float) > 0] = np.nan
    return out


def tail_fits(u, C, i0, i1):
    """The two fits of log C on the lags i0..i1 of the rows of C: exponential (log C = a - u / l) and power law
    (log C = b - beta log u). Per row and fit: (l in m or beta, the intercept a or b, the rms residual of log C); NaN where a lag of
    the window has C <= 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.log(np.where(C[:, i0:i1 + 1] > 0, C[:, i0:i1 + 1], np.nan))
    out = {}
    for name, x in (("exp", u[i0:i1 + 1]), ("power", np.log(u[i0:i1 + 1]))):
        xc = x - x.mean()
        slope = (y - y.mean(1, keepdims=True)) @ xc / (xc @ xc)
        intercept = y.mean(1) - slope * x.mean()
        resid = y - y.mean(1, keepdims=True) - slope[:, None] * xc
        out[name] = (-1 / slope if name == "exp" else -slope, intercept, np.sqrt((resid ** 2).mean(1)))
    return out


def better_share(a, b):
    """Share of the draws, among those where both are defined, with a below b."""
    ok = ~(np.isnan(a) | np.isnan(b))
    return float((a[ok] < b[ok]).mean())


def first_below(x, level):
    """Index of the first x below level, or None."""
    k = np.flatnonzero(x < level)
    return int(k[0]) if len(k) else None


def tail_window(c0, band_low):
    """(i0, i1) the first and last lag of the tail of C (estimate `c0`, lower edge of its band `band_low`): from the first lag below
    TAIL_START to the last lag before the band reaches 0, and never past the minimum of C (after it C rises because at long lags only
    long, straight flights remain: a selection effect, not memory). If C never falls below TAIL_START in the supported lags (long-memory
    routes, as plain), the tail starts at the first lag below half-way between 1 and the minimum of C."""
    kmin = int(np.argmin(c0))
    i0 = first_below(c0, TAIL_START)
    if i0 is None:
        i0 = first_below(c0, (1.0 + c0[kmin]) / 2)
    below = np.flatnonzero(np.array(band_low)[i0:] <= 0)
    i1 = i0 + int(below[0]) - 1 if len(below) else len(c0) - 1
    return i0, max(i0, min(i1, kmin))


def regime_break(u, c, i0, tol=BREAK_TOL):
    """Index of the last lag j such that the exponential fitted to log c on the lags i0..j stays within tol (relative) of c at every
    one of them: where the exponential regime of C ends. Needs c > 0 on i0..j and at least three lags."""
    j = i0 + 1
    for k in range(i0 + 2, len(c)):
        if c[k] <= 0:
            break
        x, y = u[i0:k + 1], np.log(c[i0:k + 1])
        p = np.polyfit(x, y, 1)
        if np.abs(np.exp(np.polyval(p, x) - y) - 1).max() > tol:
            break
        j = k
    return j


def regime_fits(r, tol=BREAK_TOL):
    """The exponential and power-law fits of log C of the route (estimate) from the start of the tail to the regime break: the window,
    l (m), beta, the intercepts and the rms residuals of log C, and the first lag where C is not positive."""
    u, c = np.array(r["u_m"]), np.array(r["C"]["route"]["value"])
    i0 = int(np.flatnonzero(u >= r["tail"]["first_lag_m"])[0])
    j = regime_break(u, c, i0, tol)
    fits = tail_fits(u, c[None, :], i0, j)
    return {"first_lag_m": float(u[i0]), "break_lag_m": float(u[j]), "next_lag_m": float(u[j + 1]), "tol": tol,
            "first_not_positive_m": float(u[np.flatnonzero(c <= 0)[0]]) if (c <= 0).any() else float("inf"),  # inf: C stays positive (lowland)
            "exp": {"ell_m": float(fits["exp"][0][0]), "intercept": float(fits["exp"][1][0]), "rms": float(fits["exp"][2][0])},
            "power": {"beta": float(fits["power"][0][0]), "intercept": float(fits["power"][1][0]), "rms": float(fits["power"][2][0])}}


def crossing(lags, c, level=0.0):
    """The lag where c first falls to level (linear interpolation between lags), or None."""
    i = first_below(c, level)
    if i is None or i == 0:
        return None
    return float(lags[i - 1] + (lags[i] - lags[i - 1]) * (c[i - 1] - level) / (c[i - 1] - c[i]))


def velocity_features(lags, c):
    """First zero and 1/e lag (s, linear interpolation, over all the lags), and on the lags up to V_SHORT_S the first minimum with a
    prominence of at least PROMINENCE and the maximum after it, [lag, value] (for a damped oscillation the lag of the maximum is
    its period)."""
    zero, efold = crossing(lags, c), crossing(lags, c, 1 / np.e)
    s = lags <= corr.V_SHORT_S
    c = c[s]
    low, high = find_peaks(-c, prominence=PROMINENCE)[0], find_peaks(c, prominence=PROMINENCE)[0]
    after = high[high > low[0]] if len(low) else []
    point = lambda i: [int(lags[s][i]), float(c[i])]
    return {"first_zero": zero, "e_fold": efold, "first_min": point(low[0]) if len(low) else None,
            "next_max": point(after[0]) if len(after) else None}


def aggregate_all(files, takeoff, size=N_BOOT, subset=None):
    with np.errstate(divide="ignore", invalid="ignore"):
        return _aggregate_all(files, takeoff, size, subset)


def _aggregate_all(files, takeoff, size, subset=None):
    """`subset`: only the pieces whose `range` label is this prefix or under it."""
    t0 = time.time()
    meta = aggregate.read_meta(files, ("range",) if subset else ())
    inside = selection.in_subset(meta["range"], subset) if subset else np.ones(len(meta["flight_id"]), bool)
    block, _ = aggregate.fill_blocks(meta, takeoff)
    cell, pilot, blk = aggregate.cells_inside(meta, block, inside)
    day = aggregate.cell_days({k: v[inside] for k, v in meta.items()}, cell[inside]) if fz.FREEZE else None
    counts = twoway.counts(pilot, blk, np.random.default_rng(twoway.SEED), size, day=day)
    ks = corr.KS

    M, flights = stream(files, cell, route_columns)
    R = weighted(counts, M)
    del M
    K = kept(flights)
    n = len(ks)
    C = {"route": R[:, :n] / R[:, n:2 * n], "path": R[:, 2 * n:3 * n] / R[:, 3 * n:4 * n]}
    log_msd, s_m = chain(R, K), U_M[:K]
    alpha_meas = alpha_of(log_msd, s_m)
    log_pred = np.log10(np.array([predicted_msd(c[:K], ks[:K]) for c in C["route"]]))
    alpha_pred = alpha_of(log_pred, s_m)

    c0 = C["route"][0, :K]
    band = twoway.band(c0, C["route"][1:, :K])
    i0, i1 = tail_window(c0, band[0])
    fits = tail_fits(U_M, C["route"], i0, i1)
    u = np.r_[0.0, U_M[:K]]
    ell_int = np.array([np.trapezoid(np.r_[1.0, c[:K]], u) for c in C["route"]])
    ell_pos = np.array([np.trapezoid(np.r_[1.0, c[:i1 + 1]], u[:i1 + 2]) for c in C["route"]])
    tail = {"first_lag_m": float(U_M[i0]), "last_lag_m": float(U_M[i1]), "lags": int(i1 - i0 + 1), "last_supported_m": float(U_M[K - 1]),
            "exp": {"ell_m": twoway.quote(fits["exp"][0]), "intercept": float(fits["exp"][1][0]), "rms": twoway.quote(fits["exp"][2])},
            "power": {"beta": twoway.quote(fits["power"][0]), "intercept": float(fits["power"][1][0]), "rms": twoway.quote(fits["power"][2])},
            "exp_better_share": better_share(fits["exp"][2][1:], fits["power"][2][1:]),
            "better": "exp" if fits["exp"][2][0] < fits["power"][2][0] else "power"}
    route = {"u_m": U_M[:K].tolist(), "flights": flights[:K].tolist(), "C": {k: twoway.quote(C[k][:, :K]) for k in C}, "tail": tail,
             "ell_integral_m": twoway.quote(ell_int), "ell_to_last_positive_m": twoway.quote(ell_pos),
             "msd_check": {"s_m": s_m.tolist(), "alpha_measured": twoway.quote(alpha_meas), "alpha_predicted": twoway.quote(alpha_pred),
                           "msd_ratio": twoway.quote(10 ** (log_pred - log_msd)),
                           "max_abs_diff": float(np.abs(alpha_pred[0] - alpha_meas[0]).max()),
                           "msd_measured_m2": (10 ** log_msd[0]).tolist()}}

    velocity = {}
    for i, name in enumerate(corr.VELOCITIES):
        M, fl = stream(files, cell, velocity_columns(i))
        R = weighted(counts, M)
        del M
        V = kept(fl)
        v = len(corr.V_LAGS)
        c = R[:, :v] / R[:, v:]
        velocity[name] = {"lags": corr.V_LAGS[:V].tolist(), "flights": fl[:V].tolist(), "C": twoway.quote(c[:, :V]),
                          "features": velocity_features(corr.V_LAGS[:V], c[0, :V])}
    return {"cache": str(files[0].parent), "params": {"h_m": corr.H_M, "ks": ks.tolist(), "support": SUPPORT, "min_flights": MIN_FLIGHTS,
            "n_boot": size, "tail_start": TAIL_START, "seed": twoway.SEED, "weight": "one per piece"},
            **({"selection": {"mode": selection.MODE, "subset": subset}} if subset or selection.MODE != "mountain" else {}),
            "counts": {"pieces": int(inside.sum()), "flights": int(np.unique(meta["flight_id"][inside]).size), "pilots": int(pilot.max() + 1),
                       "blocks": int(blk.max() + 1), "cells": int(len(pilot))},
            "route": route, "velocity": velocity,
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, "seconds": time.time() - t0}


def save(fig, out, name, story=None):
    """The figure as PDF and PNG in `out`; with `story`, also as PDF named `story` in the figures of the note."""
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    if story and Path(out).resolve() == OUT.resolve():  # why: a subset, a lowland run or a scratch folder never writes the figures of the note
        FIGURES.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES / f"{story}.pdf")
    plt.close(fig)


def route_figure(r, out):
    """autocorr_route: C(u) of the route and the flight path, log C against u (a straight line is an exponential) and log C
    against log u (a straight line is a power law), with the two tail fits on the lags they were fitted on. Only where C is positive
    (a log axis); the curves stop at LIMIT_KM."""
    fs.apply()
    u, t = np.array(r["u_m"]), r["tail"]
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 2.9), gridspec_kw=dict(wspace=0.3))
    show = u <= LIMIT_KM * 1e3
    for ax, xscale in zip(axes, ("linear", "log")):
        for k in ("path", "route"):
            q = r["C"][k]
            hi = np.where(np.array(q["band"][1]) > 0, q["band"][1], np.nan)
            ax.fill_between(u[show] / 1e3, np.maximum(q["band"][0], 1e-4)[show], hi[show], color=COLOR[k], alpha=BAND_ALPHA if k == "route" else 0.15, lw=0)
            ax.plot(u[show] / 1e3, np.where(np.array(q["value"]) > 0, q["value"], np.nan)[show], color=COLOR[k], lw=fs.LW if k == "route" else 0.8, label=LABEL[k])
        w = (u >= t["first_lag_m"]) & (u <= t["last_lag_m"])
        x = np.log(u[w])
        ax.plot(u[w] / 1e3, np.exp(t["exp"]["intercept"] - u[w] / t["exp"]["ell_m"]["value"]), color="#0072B2", ls="--", lw=1.0,
                label=f"exponential, $\\ell$ = {t['exp']['ell_m']['value'] / 1e3:.1f} km")
        ax.plot(u[w] / 1e3, np.exp(t["power"]["intercept"] - t["power"]["beta"]["value"] * x), color="#D55E00", ls=":", lw=1.2,
                label=f"power law, $\\beta$ = {t['power']['beta']['value']:.2f}")
        ax.set(yscale="log", xscale=xscale, ylim=(1e-2, 1.1), xlabel="$u$ (km)", ylabel="$C(u)$")
    axes[1].set_xlim(u[0] / 1e3, LIMIT_KM)
    axes[0].set_xlim(0, LIMIT_KM)
    axes[0].legend(frameon=False, loc="lower left")
    fs.letter(axes[0], "a")
    fs.letter(axes[1], "b")
    save(fig, out, "autocorr_route", "memory_route")


def semilog_figure(r, out):
    """autocorr_route_semilog: C(u) of the route alone, log C against u (an exponential is a straight line), up to the last positive
    lag, with the exponential and power-law fits of regime_fits on their window (drawn on, faint, beyond it) and a vertical bar at the
    regime break."""
    fs.apply()
    f = regime_fits(r)
    u, q = np.array(r["u_m"]) / 1e3, r["C"]["route"]
    c, lo, hi = (np.array(x) for x in (q["value"], *q["band"]))
    a, b = f["first_lag_m"] / 1e3, f["break_lag_m"] / 1e3
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 2.8), gridspec_kw=dict(wspace=0.3))
    for ax, log in zip(axes, (False, True)):
        show = u < (f["first_not_positive_m"] / 1e3 if log else SEMILOG_LINEAR_KM)
        end = u[show][-1]
        ax.fill_between(u[show], np.maximum(lo[show], 1e-3) if log else lo[show], hi[show], color=COLOR["route"], alpha=BAND_ALPHA, lw=0)
        ax.plot(u[show], c[show], color=COLOR["route"], lw=fs.LW, label="route")
        for x, faint in ((np.linspace(a, b, 100), False), (np.linspace(b, end, 80), True)):
            kw = dict(alpha=0.35) if faint else {}
            ax.plot(x, np.exp(f["exp"]["intercept"] - 1e3 * x / f["exp"]["ell_m"]), color="#0072B2", ls="--", lw=1.0,
                    label=None if faint else f"exponential, $\\ell$ = {f['exp']['ell_m'] / 1e3:.1f} km", **kw)
            ax.plot(x, np.exp(f["power"]["intercept"] - f["power"]["beta"] * np.log(1e3 * x)), color="#D55E00", ls=":", lw=1.2,
                    label=None if faint else f"power law, $\\beta$ = {f['power']['beta']:.2f}", **kw)
        ax.axvspan(a, b, color=fs.GUIDE, alpha=0.15, lw=0, zorder=0)
        ax.axvline(b, color="k", lw=1.0)
        if log:
            ax.set(yscale="log", xlim=(0, end + 1), ylim=(5e-3, 1.1))
        else:
            ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
            ax.set(xlim=(0, end + 2), ylim=(-0.2, 1.02))
        ax.set(xlabel="$u$ (km)", ylabel="$C(u)$")
    axes[0].legend(frameon=False, loc="upper right")
    fs.letter(axes[0], "a")
    fs.letter(axes[1], "b")
    save(fig, out, "autocorr_route_semilog", "memory_route_semilog")


def velocity_figure(v, out):
    """autocorr_velocity: C_v(tau) of the flight, route + clock and route, and the clock speed autocorrelation; lags 1 to 300 s
    on a linear axis, the long lags on a log axis."""
    fs.apply()
    fig, axes = plt.subplots(2, 2, figsize=(fs.TEXT_WIDTH_IN, 5.0), gridspec_kw=dict(wspace=0.3, hspace=0.45))
    for row, names in enumerate((("flight", "route_clock", "route"), ("clock",))):
        for col in range(2):
            ax = axes[row, col]
            for k in names:
                lags = np.array(v[k]["lags"])
                s = lags <= corr.V_SHORT_S if col == 0 else lags >= 10
                q = {"value": np.array(v[k]["C"]["value"])[s], "band": [np.array(b)[s] for b in v[k]["C"]["band"]]}
                curve(ax, lags[s], q, VEL_COLOR[k], SERIES[k])
            ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
            ax.set(xlabel=r"$\tau$ (s)", ylabel=r"$C_v(\tau)$" if row == 0 else r"$C_{\dot S}(\tau)$", ylim=(-0.3, 1.02),
                   xscale="linear" if col == 0 else "log")
            ax.legend(frameon=False, loc="lower left" if row == 0 else "upper right")
            fs.letter(ax, "abcd"[2 * row + col])
    save(fig, out, "autocorr_velocity", "memory_velocity")


def check_figure(r, out):
    """msd_route_check: alpha*(s) of the route in arc length, measured (chained MSD*) and predicted from C(u)."""
    fs.apply()
    c = r["msd_check"]
    s = np.array(c["s_m"])
    fig, ax = plt.subplots(figsize=(fs.TEXT_WIDTH_IN, 2.9))
    at_guide(ax)
    at_guide(ax, 0.5)
    curve(ax, s, c["alpha_measured"], COLOR["route"], r"measured, chained MSD*")
    curve(ax, s, c["alpha_predicted"], "#0072B2", r"predicted from $C(u)$")
    ax.set(xscale="log", xlabel="$s$ (m)", ylabel=r"$\alpha^*(s)$", xlim=(s[0], s[-1]))
    ax.legend(frameon=False, loc="lower left")
    save(fig, out, "msd_route_check", "memory_msdcheck")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=CACHE / NAME)
    p.add_argument("--out", type=Path, help="output folder; default selection.out_dir (out/full for the mountain without subset)")
    p.add_argument("--subset", help="keep the pieces whose range label is this prefix or under it (alps, plain, plain/Normandy, ...)")
    p.add_argument("--plot", action="store_true", help="redraw the figures from autocorr.json, no pass over the cache")
    args = p.parse_args()
    args.out = args.out or selection.out_dir(OUT.parent, args.subset)
    if args.plot:
        res = json.loads((args.out / "autocorr.json").read_text())
        route_figure(res["route"], args.out)
        semilog_figure(res["route"], args.out)
        velocity_figure(res["velocity"], args.out)
        check_figure(res["route"], args.out)
        return
    files = sorted(args.cache.glob("chunk_*.npz"))
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    res = aggregate_all(files, takeoff, subset=args.subset)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "autocorr.json").write_text(json.dumps(res))
    route_figure(res["route"], args.out)
    semilog_figure(res["route"], args.out)
    velocity_figure(res["velocity"], args.out)
    check_figure(res["route"], args.out)
    print(f"{len(files)} chunks, {res['counts']['pieces']} pieces, {res['seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
