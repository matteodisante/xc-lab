"""alpha*(tau) of route + clock far beyond the flights, from the direction memory C(u) of the route and the real clocks.

Semi-analytic prediction (part `semi`, the main result; no distribution of the route is assumed). The route in arc length has
MSD M_R(s) = 2 int_0^s (s - u) C(u) du; in steps of corr.H_M, M_R(k h) = h^2 [k + 2 sum_(m<k) (k - m) C(m)]. C is the measured one
(point estimate of autocorr.py, log-linear in u between its lags) up to its last reliable lag, then a tail form: (a) exp the
exponential fit of autocorr.py, (b) power the power-law fit, (c) none C = 0. Two variants of the last reliable lag: `positive`, the
last lag whose 90% band lies above 0 (the main one), and `lobe`, the last lag that keeps MIN_FLIGHTS flights, which keeps the negative
lobe of C. M_R is the MSD of a route and cannot be negative: with the lobe it turns negative at a finite s, and alpha* is NaN there.
With the route independent of the clock, X(t) = R(S(t)) has MSD_X(tau) = E[M_R(Delta S(tau))], the expectation over the increments
Delta S(tau) = S(t + tau) - S(t) of clocks S: the real 1 s speeds of the pieces that cover CLOCK_MIN_S, in random order (each at
most once per path), end to end for T_SYN_S seconds, N_PATHS paths, origins every max(1, tau / ORIGINS, T / MAX_ORIGINS) s from a random start, M_R linear between steps.
alpha* is half the local slope of the MSD (aggregate.local_weights); the band is the 90% interval of the bootstrap over the paths
(the uncertainty of C and of the fits is not in it: the three tail forms show the spread of the extension).

Check (part `sim`). The Gaussian-angle simulation: the tangent angle theta(s) has stationary increments with
Var[theta(s + u) - theta(s)] = gamma(u) = -2 ln C(u), so that <cos Delta theta> = C(u) exactly; increments X_i = theta_(i+1) - theta_i
have covariance r(m) = [gamma(m + 1) - 2 gamma(m) + gamma(m - 1)] / 2, simulated exactly by circulant embedding (Wood and Chan 1994; a
negative eigenvalue is set to 0 and its share counted). It needs C > 0: C is the measured one up to the end of the tail window of
autocorr.py (last lag with C above TAIL_FLOOR), then the exponential fit joined there. The same clocks, MSD of the synthetic X(t) as
above. Alongside, the semi-analytic curve of the same C and the same clocks, which the simulation must follow.

    common/memguard.sh 1.5 uv run python -m analyses.motion.model.asymptotic --part semi
    common/memguard.sh 1.5 uv run python -m analyses.motion.model.asymptotic --part sim
    common/memguard.sh 1.5 uv run python -m analyses.motion.model.asymptotic --part plot

`plot` redraws from the JSONs; asymptotic_alpha is also written as PDF to story/figures/memory_asymptotic.pdf (only when --out is out/full).
`--subset <prefix>` uses the pieces whose `range` label is the prefix or under it, reads autocorr.json and decomposition.json of the same subset
and writes to out/<mode>/<subset>/ (selection.out_dir).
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
from scipy.fft import fft, next_fast_len

from analyses.motion import figstyle as fs
from analyses.motion.decomposition import aggregate, selection, sums, twoway
from analyses.motion.decomposition.figures import BAND_ALPHA, OBJ, at_guide, curve
from analyses.motion.model import autocorr, corr
from analyses.motion.model.run_model import CACHE, NAME

OUT = Path(__file__).parent / "out" / "full"
DECOMPOSITION_OUT = Path(aggregate.__file__).parent / "out"  # decomposition.json of a subset is in selection.out_dir of it
H = corr.H_M
TAU_MAX_S = 1_000_000  # s; why: the plan asks for the lags far beyond the longest flights (about 3e4 s)
T_SYN_S = 2_000_000  # s; why: a piece enters the lag tau when T >= tau / SUPPORT, so 1.25e6 s for tau = 1e6 s; 2e6 s keeps 1e6 s of origins
N_PATHS = 400  # why: at 1e6 s a path gives about one independent increment; 400 paths bring the band of alpha* there to about +-0.02
ORIGINS = 20  # origins closer than tau / 20 add no information (strongly correlated increments)
MAX_ORIGINS = 20000  # origins per lag and path; why: more add nothing, 400 paths give 8e6 in all
TABLE_FACTOR = 1.5  # the table of M_R reaches this times the mean increment at TAU_MAX_S; why: the largest increment stays below it (asserted)
SIM_KEEP = 0.3  # share of the clocks the simulation draws from; why: the FFT arrays and all the clocks together exceed 1.5 GB
C_MIN = 1e-3  # C is kept above this before -2 ln C; why: the measured point estimate is within its band of 0 below a few percent
EIG_TOL = 1e-9  # share of the largest eigenvalue below which a negative eigenvalue is a rounding error
N_CHECK = 8  # paths on which C(u) of the synthetic routes is measured
SEED = 20261129
_R = 1000 ** (1 / 34)  # the geometric step of the lags of step 1 (sums.LAGS)
LAGS = np.unique(np.r_[sums.LAGS, np.round(sums.LAGS[-1] * (_R ** np.arange(1, 60)) / 10).astype(int) * 10])
LAGS = np.r_[LAGS[LAGS < TAU_MAX_S], TAU_MAX_S]
FORMS = ("exp", "power", "none")
VARIANTS = ("positive", "lobe")
NAME_FORM = {"exp": "(a) exponential tail", "power": "(b) power-law tail", "none": "(c) C = 0 beyond the last lag"}
COLOR_FORM = {"exp": "#D55E00", "power": "#CC79A7", "none": "#56B4E9"}


def load_clocks(files, keep=1.0, seed=SEED, subset=None):
    """The 1 s speeds of the pieces that cover CLOCK_MIN_S, one float16 array per piece; each piece is kept with probability `keep`
    (`subset`: only the pieces whose `range` label is this prefix or under it)."""
    rng = np.random.default_rng(seed)
    out = []
    for f in files:
        z = np.load(f)
        start, T, speeds = z["clock_start"], z["T"].astype(int), z["clock_speed"]
        pick = (start >= 0) & (rng.random(len(start)) < keep)
        if subset:
            pick &= selection.in_subset(z["range"], subset)
        out += [speeds[a:a + n] if keep == 1 else speeds[a:a + n].copy() for a, n in zip(start[pick], T[pick])]
    return out


def mean_speed_of(clocks):
    return sum(float(c.astype(float).sum()) for c in clocks) / sum(len(c) for c in clocks)


def clock_path(clocks, rng, seconds):
    """The arc length S(t) at t = 0..seconds: pieces drawn without replacement, their speeds end to end."""
    order, total, take = rng.permutation(len(clocks)), 0, []
    for i in order:
        take.append(i)
        total += len(clocks[i])
        if total >= seconds:
            break
    speed = np.concatenate([clocks[i] for i in take]).astype(float)[:seconds]
    return np.r_[0.0, np.cumsum(speed)]


def extended_c(c, form, tail, n):
    """C at the steps 0..n: the measured c on the grid KS (log-linear between its lags) up to its last lag, then `form`, with
    `tail` the dict of autocorr.json: (a) exp(a - u / l), (b) exp(b) u^-beta, (c) 0."""
    k = np.arange(n + 1)
    cm = np.interp(np.log(np.maximum(k, 1)), np.log(corr.KS[:len(c)]), c)
    cm[0] = 1.0
    beyond, u = k > corr.KS[len(c) - 1], k * H
    if form == "exp":
        cm[beyond] = np.exp(tail["exp"]["intercept"] - u[beyond] / tail["exp"]["ell_m"]["value"])
    elif form == "power":
        cm[beyond] = np.exp(tail["power"]["intercept"]) * u[beyond] ** -tail["power"]["beta"]["value"]
    else:
        cm[beyond] = 0.0
    return cm


def origins(rng, n, tau):
    """Origins t of the increments of lag tau in a series of n points: regular, from a random start."""
    step = max(1, tau // ORIGINS, (n - tau) // MAX_ORIGINS)
    return rng.integers(step) + np.arange(0, n - tau - step, step)


def clock_expectation(tables, clocks, n_paths, seed):
    """E[M(Delta S(tau))] at LAGS for each table of M at the steps 0..n (linear between steps): (paths, tables, lags), the mean over
    the origins of each path; NaN where the path is too short for the lag (tau > 0.8 T)."""
    rng = np.random.default_rng(seed)
    out = np.full((n_paths, len(tables), len(LAGS)), np.nan)
    t0 = time.time()
    for p in range(n_paths):
        s = clock_path(clocks, rng, T_SYN_S)
        for j, tau in enumerate(LAGS[LAGS <= 0.8 * (len(s) - 1)]):
            t = origins(rng, len(s), tau)
            k = (s[t + tau] - s[t]) / H
            i = k.astype(int)
            assert i.max() < tables.shape[1] - 1, "the table of M_R is too short for the increments of the clock"
            f = k - i
            for m, tab in enumerate(tables):
                out[p, m, j] = (tab[i] + f * (tab[i + 1] - tab[i])).mean()
        if p % 50 == 49:
            print(f"  path {p + 1}/{n_paths}, {(time.time() - t0) / 60:.1f} min", flush=True)
    return out


def alpha_paths(msd, size=autocorr.N_BOOT, seed=SEED):
    """alpha* of the mean MSD over the paths and of the bootstrap over paths: rows (1 + size, lags), NaN where fewer than half the
    paths reach the lag or the MSD is not positive. msd: (paths, lags)."""
    rng = np.random.default_rng(seed)
    keep = (~np.isnan(msd)).sum(0) >= len(msd) / 2
    draws = [np.nanmean(msd[rng.integers(0, len(msd), len(msd))], axis=0)[keep] for _ in range(size)]
    with np.errstate(divide="ignore", invalid="ignore"):
        rows = np.log10(np.vstack([np.nanmean(msd, axis=0)[keep], draws]))
    out = np.full((1 + size, len(LAGS)), np.nan)
    out[:, keep] = autocorr.alpha_of(rows, LAGS[keep])
    return out


def quote_paths(rows):
    """Point estimate (row 0) and 90% band from the standard deviation of the other rows (a one-way bootstrap)."""
    sd = np.nanstd(rows[1:], axis=0)
    return {"value": rows[0].tolist(), "band": [(rows[0] - twoway.Z * sd).tolist(), (rows[0] + twoway.Z * sd).tolist()]}


def agreement(alpha, x, measured, x_measured=None, relative=False):
    """Model alpha* (on the points x) against the measured quote {value, band} on x_measured (default: the first points of x): the
    largest gap (absolute, or as a share of the measured value) and where, the gap at the last measured point, and the share of
    points inside the measured band."""
    xm = np.asarray(x[:len(measured["value"])] if x_measured is None else x_measured, float)
    j = np.array([int(np.argmin(np.abs(np.log(x) - np.log(t)))) for t in xm])
    a, m = alpha[j], np.array(measured["value"])
    gap = (a - m) / m if relative else a - m
    k = int(np.nanargmax(np.abs(gap)))
    return {"max_abs_gap": float(abs(gap[k])), "at": float(xm[k]), "gap_at_last": float(gap[-1]), "gap_at": {str(int(t)): float(gap[int(np.argmin(abs(xm - t)))]) for t in (1e3, 5e3, 1e4)},
            "inside_band": float(np.nanmean((a >= measured["band"][0]) & (a <= measured["band"][1])))}


def at(alpha, taus=(1e3, 1e4, 1e5, 1e6)):
    """alpha* and band at the lags of LAGS nearest to taus, from the rows of alpha_paths."""
    sd = np.nanstd(alpha[1:], axis=0)
    return {str(int(t)): {"lag": int(LAGS[j]), "value": float(alpha[0, j]), "band": [float(alpha[0, j] - twoway.Z * sd[j]), float(alpha[0, j] + twoway.Z * sd[j])]}
            for t in taus for j in [int(np.argmin(np.abs(LAGS - t)))]}


def load_route(out):
    r = json.loads((out / "autocorr.json").read_text())["route"]
    return np.array(r["C"]["route"]["value"]), r["tail"], r


def semi(files, out, n_paths, subset=None):
    """Part `semi`: alpha*(tau) of route + clock and alpha*(s) of the route, for each variant of the last reliable lag and each tail form."""
    t0 = time.time()
    c0, tail, route = load_route(out)
    data = json.loads((selection.out_dir(DECOMPOSITION_OUT, subset) / "decomposition.json").read_text())["chain"]
    clocks = load_clocks(files, subset=subset)
    v = mean_speed_of(clocks)
    n = int(TABLE_FACTOR * TAU_MAX_S * v / H)
    print(f"{len(clocks)} clocks, mean speed {v:.2f} m/s, tables of {n} steps", flush=True)
    last = {"positive": tail["last_lag_m"], "lobe": tail["last_supported_m"]}
    c = {(var, form): extended_c(c0[:int((corr.KS * H <= last[var]).sum())], form, tail, n) for var in VARIANTS for form in FORMS}
    tables = np.array([autocorr.msd_from_c(x) for x in c.values()])
    msd = clock_expectation(tables, clocks, n_paths, SEED)
    ks = np.unique(np.round(10 ** (np.arange(0, np.log10(n) * corr.U_PER_DECADE) / corr.U_PER_DECADE)).astype(int))
    s = ks * H
    beta = tail["power"]["beta"]["value"]
    res = {"params": {"h_m": H, "t_syn_s": T_SYN_S, "tau_max_s": TAU_MAX_S, "n_paths": n_paths, "origins": ORIGINS, "max_origins": MAX_ORIGINS, "seed": SEED,
                      "clocks": len(clocks), "mean_speed": v, "table_steps": n},
           "lags": LAGS.tolist(), "arc_s_m": s.tolist(), "variants": {var: {"last_lag_m": last[var], "forms": {}} for var in VARIANTS}}
    with np.errstate(divide="ignore", invalid="ignore"):
        for m, (var, form) in enumerate(c):
            alpha = alpha_paths(msd[:, m])
            bad = np.flatnonzero(tables[m] <= 0)
            arc = autocorr.alpha_of(np.log10(tables[m][ks])[None], s)[0]
            res["variants"][var]["forms"][form] = {
                "alpha": quote_paths(alpha), "at": at(alpha), "msd": np.nanmean(msd[:, m], axis=0).tolist(), "paths_at_lag": (~np.isnan(msd[:, m])).sum(0).tolist(),
                "arc_alpha": arc.tolist(), "arc_msd_over_2s_m": (tables[m][ks] / (2 * s)).tolist(),
                "msd_not_positive_from_m": float(bad[bad > 0][0] * H) if (bad > 0).any() else None,
                "ell_inf_m": float(H * (c[var, form].sum() - 0.5)) if form != "power" else None,
                "arc_vs_measured": agreement(arc, s, route["msd_check"]["alpha_measured"]),
                "tau_vs_data": agreement(alpha[0], LAGS, data["alpha"]["route_clock"], np.array(data["lags"]), relative=True)}
    res["asymptote"] = {"exp": 0.5, "none": 0.5, "power": 1 - beta / 2 if beta < 1 else 0.5, "beta": beta,
                        "note": "power: 1 - beta / 2 for beta < 1; for beta >= 1 the integral of C diverges at most as ln u and alpha* tends to 1/2"}
    res["seconds"], res["peak_rss_mb"] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    return res


def gamma_of_c(c, ell, k1, n):
    """gamma(k) = Var Delta theta at k steps, k = 0..n: -2 ln of the measured C (c on the grid of autocorr up to the lag k1, kept
    above C_MIN), then the exponential tail of persistence length ell joined at k1: gamma(k1) + 2 (k - k1) h / ell."""
    k = np.arange(n + 1)
    grid = corr.KS[corr.KS <= k1]
    g = -2 * np.log(np.interp(np.log(np.maximum(k, 1)), np.log(grid), np.maximum(c[:len(grid)], C_MIN)))
    g[0] = 0.0
    g[k > k1] = g[k1] + 2 * (k[k > k1] - k1) * H / ell
    return g


def increment_spectrum(gamma):
    """Eigenvalues of the circulant embedding of the stationary increments with variogram gamma (gamma[0] = 0, len = n + 2): size
    2 n, covariance r(m) = [gamma(m + 1) - 2 gamma(m) + gamma(m - 1)] / 2 for m = 1..n, r(0) = gamma(1). Returns the eigenvalues
    (negative ones set to 0) and the share of the variance they carried."""
    n = len(gamma) - 2
    r = np.r_[gamma[1], (gamma[2:n + 2] - 2 * gamma[1:n + 1] + gamma[:n]) / 2]
    lam = fft(np.r_[r, r[-2:0:-1]]).real
    neg = lam < -EIG_TOL * lam.max()
    return np.where(neg, 0.0, np.maximum(lam, 0.0)), float(-lam[neg].sum() / lam.clip(0).sum())


def angle_paths(lam, rng, n_steps):
    """Two independent paths of the tangent angle theta_i, i = 0..n_steps - 1, from the eigenvalues lam: cumulative sums of the
    two stationary Gaussian increment series (real and imaginary part of one FFT), theta_0 uniform."""
    m = len(lam)
    w = fft(np.sqrt(lam / m) * (rng.normal(size=m) + 1j * rng.normal(size=m)))
    return [rng.uniform(0, 2 * np.pi) + np.r_[0.0, np.cumsum(x[:n_steps - 1])] for x in (w.real, w.imag)]


def route_points(theta):
    """The points of the route with unit steps of length H in the directions theta, from the origin."""
    return np.r_[0.0, H * np.cumsum(np.cos(theta))], np.r_[0.0, H * np.cumsum(np.sin(theta))]


def path_msd(x, lags, rng):
    """Mean of |x(t + tau) - x(t)|^2 over the origins of `origins` at each lag; x is (2, n)."""
    out = np.zeros(len(lags))
    for j, tau in enumerate(lags):
        t = origins(rng, x.shape[1], tau)
        out[j] = ((x[0, t + tau] - x[0, t]) ** 2 + (x[1, t + tau] - x[1, t]) ** 2).mean()
    return out


def simulate(gamma, clocks, n_paths, seed, n_check=0):
    """The MSD of n_paths synthetic X(t) at LAGS (paths, lags), the C(u) measured on the first n_check routes at corr.KS, and the
    share of the variance of the embedding that was negative."""
    rng = np.random.default_rng(seed)
    lam, clipped = increment_spectrum(gamma)
    n_steps = len(lam) // 2
    msd, num, cnt, spare, t0 = [], np.zeros(len(corr.KS)), np.zeros(len(corr.KS)), None, time.time()
    for p in range(n_paths):
        if not spare:
            spare = angle_paths(lam, rng, n_steps)
        theta = spare.pop()
        s = clock_path(clocks, rng, T_SYN_S)
        s = s[s <= (n_steps - 1) * H]  # the route is long enough for the clock; a longer clock is cut
        grid = np.arange(n_steps + 1) * H
        rx, ry = route_points(theta)
        x = np.array([np.interp(s, grid, rx), np.interp(s, grid, ry)])
        msd.append(path_msd(x, LAGS[LAGS <= 0.8 * len(s)], rng))
        if p < n_check:
            a, b = corr.direction_sums(np.column_stack([np.cos(theta), np.sin(theta)]))
            num, cnt = num + a, cnt + b
        if p % 50 == 49:
            print(f"  path {p + 1}/{n_paths}, {(time.time() - t0) / 60:.1f} min", flush=True)
    return np.array([np.r_[m, np.full(len(LAGS) - len(m), np.nan)] for m in msd]), num / np.maximum(cnt, 1), clipped


def sim(files, out, n_paths, subset=None):
    """Part `sim`: the Gaussian-angle simulation with the exponential tail and, on the same clocks, the semi-analytic curve of the same C."""
    t0 = time.time()
    c0, tail, _ = load_route(out)
    clocks = load_clocks(files, SIM_KEEP, subset=subset)
    v = mean_speed_of(clocks)
    n = next_fast_len(int(1.2 * T_SYN_S * v / H))
    print(f"{len(clocks)} clocks, mean speed {v:.2f} m/s, {n} steps per route", flush=True)
    k1 = int(round(tail["last_lag_m"] / H))
    gamma = gamma_of_c(c0, tail["exp"]["ell_m"]["value"], k1, n + 1)
    msd, c_syn, clipped = simulate(gamma, clocks, n_paths, SEED, N_CHECK)
    c_model = np.exp(-gamma / 2)
    table = autocorr.msd_from_c(c_model[:n + 1])[None]
    semi_msd = clock_expectation(table, clocks, n_paths, SEED + 1)[:, 0]
    alpha, alpha_semi = alpha_paths(msd), alpha_paths(semi_msd)
    gap = np.nan_to_num(alpha[0] - alpha_semi[0])
    return {"params": {"n_paths": n_paths, "clocks": len(clocks), "mean_speed": v, "steps": n, "join_lag_m": k1 * H, "ell_m": tail["exp"]["ell_m"]["value"]},
            "alpha": quote_paths(alpha), "at": at(alpha), "alpha_semi_same_c": quote_paths(alpha_semi), "at_semi_same_c": at(alpha_semi),
            "max_abs_gap": float(np.abs(gap).max()), "max_gap_lag": int(LAGS[int(np.argmax(np.abs(gap)))]),
            "clipped_variance_share": clipped, "c_synthetic": c_syn.tolist(), "c_model": c_model[corr.KS].tolist(), "u_m": (corr.KS * H).tolist(),
            "seconds": time.time() - t0, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}


def alpha_figure(res, data, route, out):
    """asymptotic_alpha: (a) alpha*(tau) of route + clock, the data, the semi-analytic prediction with each tail form and the Gaussian
    simulation (light dashed); (b) alpha*(s) of the route in arc length, measured and for each tail form. Thin grey: the variant that keeps
    the negative lobe of C, alpha* undefined where its MSD is not positive."""
    fs.apply()
    fig, (top, bot) = plt.subplots(2, 1, figsize=(fs.TEXT_WIDTH_IN, 6.2), gridspec_kw=dict(height_ratios=[1.6, 1], hspace=0.4))
    d = data["chain"]
    lags_d = np.array(d["lags"])
    s = res["semi"]
    pos, lobe = s["variants"]["positive"]["forms"], s["variants"]["lobe"]["forms"]["none"]
    for ax in (top, bot):
        at_guide(ax)
        at_guide(ax, 0.5)
    curve(top, lags_d, d["alpha"]["route_clock"], OBJ["route_clock"][0], "data, route + clock", lw=1.8)
    for form in FORMS:
        curve(top, np.array(s["lags"]), pos[form]["alpha"], COLOR_FORM[form], NAME_FORM[form], lw=1.1, shade=0.15)
    top.plot(s["lags"], lobe["alpha"]["value"], color="#555555", lw=0.7, label="negative lobe kept, to 185 km")
    if "sim" in res:
        a = res["sim"]["alpha"]
        top.plot(LAGS[:len(a["value"])], a["value"], color=COLOR_FORM["exp"], lw=0.8, ls="--", alpha=0.6, label="Gaussian simulation of (a)")
    top.axvline(lags_d[-1], color=fs.GUIDE, lw=0.6, ls=":")
    top.set(ylabel=r"$\alpha^*(\tau)$", xlabel=r"$\tau$ (s)", ylim=(0.2, 1.03), xscale="log", xlim=(LAGS[0], TAU_MAX_S))
    top.legend(frameon=False, loc="lower left")
    m = route["msd_check"]
    curve(bot, np.array(m["s_m"]), m["alpha_measured"], OBJ["route"][0], "route, measured", lw=1.8)
    for form in FORMS:
        bot.plot(s["arc_s_m"], pos[form]["arc_alpha"], color=COLOR_FORM[form], lw=1.1, label=NAME_FORM[form])
    bot.plot(s["arc_s_m"], lobe["arc_alpha"], color="#555555", lw=0.7, label="negative lobe kept, to 185 km")
    bot.axvline(m["s_m"][-1], color=fs.GUIDE, lw=0.6, ls=":")
    bot.set(ylabel=r"$\alpha^*(s)$", xlabel="$s$ (m)", ylim=(0.2, 1.03), xscale="log", xlim=(s["arc_s_m"][0], s["arc_s_m"][-1]))
    fs.letter(top, "a")
    fs.letter(bot, "b")
    autocorr.save(fig, out, "asymptotic_alpha", "memory_asymptotic")


def synthetic_figure(res, route, out):
    """model_autocorr: C(u) of the data, of the Gaussian model (-2 ln C = Var Delta theta) and measured on the synthetic routes."""
    fs.apply()
    fig, ax = plt.subplots(figsize=(fs.TEXT_WIDTH_IN, 2.9))
    u = np.array(route["u_m"])
    q = route["C"]["route"]
    ax.fill_between(u / 1e3, np.maximum(q["band"][0], 1e-4), np.maximum(q["band"][1], 1e-4), color=autocorr.COLOR["route"], alpha=BAND_ALPHA, lw=0)
    ax.plot(u / 1e3, np.maximum(q["value"], 1e-4), color=autocorr.COLOR["route"], lw=fs.LW, label="data")
    uu, sm = np.array(res["u_m"]), res
    ax.plot(uu / 1e3, sm["c_model"], color=COLOR_FORM["exp"], lw=0.9, label="model")
    ax.plot(uu / 1e3, sm["c_synthetic"], color=COLOR_FORM["exp"], lw=0.8, ls=":", label="measured on the synthetic routes")
    ax.set(yscale="log", xscale="log", xlim=(uu[0] / 1e3, 3e3), ylim=(1e-3, 1.1), xlabel="$u$ (km)", ylabel="$C(u)$")
    ax.legend(frameon=False, loc="lower left")
    autocorr.save(fig, out, "model_autocorr")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=("semi", "sim", "plot"), required=True)
    p.add_argument("--cache", type=Path, default=CACHE / NAME)
    p.add_argument("--out", type=Path, help="output folder; default selection.out_dir (out/full for the mountain without subset)")
    p.add_argument("--subset", help="the pieces whose range label is this prefix or under it (alps, plain, plain/Normandy, ...)")
    p.add_argument("--paths", type=int, default=N_PATHS)
    args = p.parse_args()
    args.out = args.out or selection.out_dir(OUT.parent, args.subset)
    path = args.out / "asymptotic.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    files = sorted(args.cache.glob("chunk_*.npz"))
    if args.part in ("semi", "sim"):
        res[args.part] = (semi if args.part == "semi" else sim)(files, args.out, args.paths, args.subset)
        path.write_text(json.dumps(res))
        print(f"{args.part}: {res[args.part]['seconds']:.0f} s, peak {res[args.part]['peak_rss_mb']:.0f} MB", flush=True)
    else:
        data = json.loads((selection.out_dir(DECOMPOSITION_OUT, args.subset) / "decomposition.json").read_text())
        route = json.loads((args.out / "autocorr.json").read_text())["route"]
        alpha_figure(res, data, route, args.out)
        if "sim" in res:
            synthetic_figure(res["sim"], route, args.out)


if __name__ == "__main__":
    main()
