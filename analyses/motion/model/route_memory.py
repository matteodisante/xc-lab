"""The direction memory C(u | L) of the routes as a function of their length L, from the per-piece cache of run_model.py.

Classes of L (EDGES_KM; a class with fewer than MIN_FLIGHTS flights is merged into the class below, the lowest into the one above).
A class [a, b) is a fixed population: its routes only, at the lags u <= a, so that every route of the class enters every lag
(autocorr.py estimator: the mean over the routes of their own mean of t_i . t_(i+k); 90% bands pilot x block, N_BOOT draws of each
one-way bootstrap). Routes shorter than the lowest edge are not in a class. The same sums give the MSD of the route in arc
length of each class.

Per class, log C is fitted by least squares over the lags up to the first C < C_FLOOR (equal weight per lag), with FORMS: one exponential,
a stretched exponential, a power law, two exponentials w e^(-u/l1) + (1 - w) e^(-u/l2); the form is chosen by AIC as autocorr.py
chooses its tail. The two-exponential parameters against the median L of the classes give the continuous law C(u | L): l2 = c L^gamma
(least squares of log l2 on log L, one weight per class: the scatter of the classes about the law is larger than their bands), and w, l1 constant where the slope of their log against log L is
within Z standard errors of 0, a power law of L otherwise.

Checks. alpha*(s) of each class from M_R(s) = 2 int (s - u) C du (autocorr.msd_from_c) with its fitted C and with the law at the median L,
against the measured alpha*(s). The pooled C(u) (all routes, as autocorr.py) against the mixture of C(u | L) over the routes that
enter each u (L >= u / SUPPORT): the law at the L of every route, and the fitted C of the classes weighted by their routes.

    common/memguard.sh 3 uv run python -m analyses.motion.model.route_memory [--cache DIR] [--out DIR]
    common/memguard.sh 1 uv run python -m analyses.motion.model.route_memory --plot [--out DIR]   # redraw from route_memory.json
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
from scipy.optimize import least_squares

from analyses.motion import figstyle as fs
from analyses.motion.decomposition import aggregate, selection, twoway
from analyses.motion.model import corr
from analyses.motion.model.autocorr import MIN_FLIGHTS, N_BOOT, SUPPORT, alpha_of, msd_from_c, route_columns, weighted
from analyses.motion.model.run_model import CACHE, NAME

OUT = Path(__file__).parent / "out" / "full"
H_M = corr.H_M
EDGES_KM = (1, 2, 5, 10, 20, 50, 100, 150, 200, np.inf)  # why: 1 km is the shortest route that holds enough lags (the pieces below make 46% of the pieces and 3% of the route length); the others from the plan
Z = twoway.Z
C_FLOOR = 0.05  # why: below it a positive C is noise around the zero crossing and its log, far below the rest, would decide the fit
MIX_SAMPLE = 2000  # routes (quantiles of L) that stand for those entering a lag in the mixture
FORMS = {  # log C of each form, u in km; the number of parameters
    "exp": (1, lambda u, p: -u / p[0]),
    "stretched": (2, lambda u, p: -((u / p[0]) ** p[1])),
    "power": (2, lambda u, p: -p[1] * np.log1p(u / p[0])),
    "two_exp": (3, lambda u, p: np.log(p[2] * np.exp(-u / p[0]) + (1 - p[2]) * np.exp(-u / p[1]) + 1e-300)),
}
BOUNDS = {"exp": ([1e-3], [1e4]), "stretched": ([1e-3, 0.05], [1e4, 3.0]), "power": ([1e-3, 0.05], [1e4, 30.0]),
          "two_exp": ([1e-3, 1e-3, 0.0], [1e4, 1e4, 1.0])}  # lengths in km
PARAMS = {"exp": ("l_km",), "stretched": ("l_km", "beta"), "power": ("l_km", "beta"), "two_exp": ("l1_km", "l2_km", "w")}


def make_classes(L, flight_id, edges_km=EDGES_KM, min_flights=MIN_FLIGHTS):
    """The classes [a, b) of L (m): a list of dicts lo, hi, with the empty or short ones merged (see the module doc)."""
    cls = [[a * 1e3, b * 1e3] for a, b in zip(edges_km[:-1], edges_km[1:])]

    def flights(c):
        return np.unique(flight_id[(L >= c[0]) & (L < c[1])]).size
    while len(cls) > 1:
        short = [i for i, c in enumerate(cls) if flights(c) < min_flights]
        if not short:
            break
        i = short[0]
        j = i - 1 if i > 0 else 1
        lo, hi = min(cls[i][0], cls[j][0]), max(cls[i][1], cls[j][1])
        cls[min(i, j)] = [lo, hi]
        del cls[max(i, j)]
    return [dict(lo=a, hi=b) for a, b in cls]


def lags_of(lo):
    """The lags (steps) every route of length >= lo has pairs at."""
    return corr.KS[corr.KS <= int(lo // H_M) - 1]


def fit_form(form, u, logc, starts):
    """Least squares of log C on `form` over the lags u (km) with logc finite; best of `starts`. Returns (params, rss) or NaN."""
    ok = np.isfinite(logc)
    npar = FORMS[form][0]
    if ok.sum() <= npar:
        return np.full(npar, np.nan), np.nan
    best = (None, np.inf)
    for s in starts:
        try:
            r = least_squares(lambda p: FORMS[form][1](u[ok], p) - logc[ok], s, bounds=BOUNDS[form])
        except (ValueError, FloatingPointError):
            continue
        if 2 * r.cost < best[1]:
            best = (r.x, 2 * r.cost)
    if best[0] is None:
        return np.full(npar, np.nan), np.nan
    p = best[0]
    if form == "two_exp" and p[0] > p[1]:
        p = np.array([p[1], p[0], 1 - p[2]])
    return p, best[1]


def initial(form, u):
    """Starting points of the fit of `form` on the lags u (km)."""
    top = u.max()
    if form == "exp":
        return [[top / 2]]
    if form in ("stretched", "power"):
        return [[a * top, b] for a in (0.05, 0.5) for b in (0.5, 1.0)]
    return [[a * top, b * top, w] for a in (0.02, 0.2) for b in (1, 10) for w in (0.3, 0.7)]


def fit_all(u, C, forms=tuple(FORMS)):
    """The fits of every form on the rows of C (rows, lags): the window is that of row 0 (the lags before its first C < C_FLOOR); the other
    rows start from the parameters of row 0. Returns {form: (params (rows, p), rss (rows,))}, the window length and u (km) of it."""
    pos = np.flatnonzero(C[0] < C_FLOOR)
    n = int(pos[0]) if len(pos) else C.shape[1]
    uk = u[:n] / 1e3
    with np.errstate(divide="ignore", invalid="ignore"):
        logc = np.log(np.where(C[:, :n] > 0, C[:, :n], np.nan))
    out = {}
    for f in forms:
        p0, r0 = fit_form(f, uk, logc[0], initial(f, uk))
        params, rss = np.full((len(C), len(p0)), np.nan), np.full(len(C), np.nan)
        params[0], rss[0] = p0, r0
        if np.isfinite(p0).all():
            for i in range(1, len(C)):
                params[i], rss[i] = fit_form(f, uk, logc[i], [p0])
        out[f] = (params, rss)
    return out, n


def aic(rss, n, k):
    return n * np.log(rss / n) + 2 * k


def curve(form, u_km, p):
    return np.exp(FORMS[form][1](np.asarray(u_km, float), p))


def law_curve(u_km, L_m, law):
    """C(u | L) of the law (dict of (a, b) per parameter: p = exp(a) L_km^b, in km)."""
    w, l1, l2 = (np.exp(law[k][0]) * (np.asarray(L_m) / 1e3) ** law[k][1] for k in ("w", "l1", "l2"))
    return w * np.exp(-u_km / l1) + (1 - w) * np.exp(-u_km / l2)


def wls_loglog(x, y, wt):
    """Weighted least squares of y on x: (intercept, slope, intercept covariance row) for each row of y (rows, classes)."""
    xm = (wt * x).sum() / wt.sum()
    xc = x - xm
    slope = (wt * xc * (y - (wt * y).sum(1, keepdims=True) / wt.sum())).sum(1) / (wt * xc * xc).sum()
    return (wt * y).sum(1) / wt.sum() - slope * xm, slope


def fit_law(logL_km, params):
    """The law from the two-exponential parameters (rows, classes, 3) at the median log L (km) of the classes. For each of l1, w, l2 a
    power law of L (fit of the log); a constant for l1 and w when the slope is within Z se of 0. Returns the draws of (a, b) per
    parameter (rows, 2) and which are constant."""
    out, const = {}, {}
    for k, name in enumerate(("l1", "l2", "w")):
        y = np.log(params[:, :, k])
        wt = np.isfinite(y[0]).astype(float)
        y = np.nan_to_num(y, nan=0.0)
        a, b = wls_loglog(logL_km, y, wt)
        if name != "l2":
            c = abs(b[0]) < Z * np.nanstd(b[1:])
            const[name] = bool(c)
            if c:
                a, b = (wt * y).sum(1) / wt.sum(), np.zeros(len(y))
        out[name] = np.column_stack([a, b])
    return out, const


def stream(files, cell, classes, L, keep=None, load=np.load):
    """One pass over the chunks: (pooled, M): the cells' sums of the pooled columns (route_columns: C and routes entering each lag, all
    routes, then those with L >= the lowest edge) and of the columns of each class (mean C, MSD at its lags, routes). `keep`: a boolean over
    the pieces of the chunks, in their order; the classes hold the kept pieces only. `load`: file -> the arrays of a chunk."""
    n = len(corr.KS)
    cols = [2 * len(lags_of(c["lo"])) + 1 for c in classes]
    lo = classes[0]["lo"]
    pooled, M, start = np.zeros((cell.max() + 1, 4 * n)), np.zeros((cell.max() + 1, sum(cols))), 0
    for f in files:
        z = load(f)
        m = len(z["L"])
        c, Lc = cell[start:start + m], z["L"]
        ok = np.ones(m, bool) if keep is None else keep[start:start + m]
        start += m
        if not m:
            continue
        rc, _ = route_columns(z)
        big = (Lc >= lo)[:, None]
        aggregate.add(pooled, c, np.hstack([rc[:, :2 * n], rc[:, :2 * n] * big]))
        mean = z["dir_num"][:, 0] / np.maximum(z["dir_cnt"][:, 0], 1)
        msd = z["msd_num"] / (z["dir_cnt"][:, 0] + 1)
        X = []
        for k in classes:
            inside = ((Lc >= k["lo"]) & (Lc < k["hi"]) & ok)[:, None]
            nk = len(lags_of(k["lo"]))
            X.append(np.hstack([mean[:, :nk] * inside, msd[:, :nk] * inside, inside]))
        aggregate.add(M, c, np.hstack(X))
    assert start == len(cell), "the chunks and the metadata disagree"
    return pooled, M, cols


def predicted_alpha(c_of_m, ks, lags_m):
    """alpha*(s) at the lags ks (steps) of unit steps with the memory c_of_m(m h), m = 1..max(ks)."""
    m = np.arange(1, ks.max() + 1)
    msd = msd_from_c(np.r_[1.0, c_of_m(m * H_M / 1e3)], H_M)[ks]
    return alpha_of(np.log10(msd)[None], lags_m)[0]


def fit_classes(R, cols, classes, L, flight_id, keep=None):
    """The classes with their C (quoted), forms fitted on every draw, the AIC choice and the minimum of C. `R`: the draws of the cells'
    sums of stream (rows, columns of `cols`); the arrays _C, _MSD, _fit of each class (draws) are kept for the checks."""
    keep = np.ones(len(L), bool) if keep is None else keep
    u_all, start, results = corr.KS * H_M, 0, []
    for k, ncol in zip(classes, cols):
        nk = len(lags_of(k["lo"]))
        B = R[:, start:start + ncol]
        start += ncol
        inside = (L >= k["lo"]) & (L < k["hi"]) & keep
        C, MSD = B[:, :nk] / B[:, [-1]], B[:, nk:2 * nk] / B[:, [-1]]
        u = u_all[:nk]
        fit, nfit = fit_all(u, C)
        j = int(np.nanargmin(C[0]))
        k.update(minimum={"u_m": float(u[j]), "C": float(C[0, j]), "band": [float(b[j]) for b in twoway.band(C[0], C[1:])]},
                 routes=int(inside.sum()), flights=int(np.unique(flight_id[inside]).size), median_L_m=float(np.median(L[inside])),
                 u_m=u.tolist(), n_fit=nfit, C=twoway.quote(C))
        k["forms"] = {f: {"params": {name: twoway.quote(p[:, i]) for i, name in enumerate(PARAMS[f])}, "rss": float(r[0]),
                          "aic": float(aic(r[0], nfit, FORMS[f][0]))} for f, (p, r) in fit.items()}
        k["best"] = min(k["forms"], key=lambda f: k["forms"][f]["aic"])
        k["_C"], k["_MSD"], k["_fit"] = C, MSD, fit
        results.append(k)
    return results


def law_mixture(u_all, L, lo, law_draws, rows):
    """The mean of C(u | L) of the law over the routes that enter each lag u (L >= max(u / SUPPORT, lo)), for each of `rows` draws of the law
    (law_draws: {parameter: (rows, 2)}); the routes are MIX_SAMPLE quantiles of their L."""
    Ls = np.sort(L)
    out = np.full((rows, len(u_all)), np.nan)
    for j, uj in enumerate(u_all):
        sel = Ls[np.searchsorted(Ls, max(uj / SUPPORT, lo), side="left"):]
        if not len(sel):
            continue
        sel = sel[np.linspace(0, len(sel) - 1, min(len(sel), MIX_SAMPLE)).astype(int)]
        for r in range(rows):
            out[r, j] = law_curve(uj / 1e3, sel, {n_: law_draws[n_][r] for n_ in law_draws}).mean()
    return out


def aggregate_all(files, takeoff, size=N_BOOT):
    with np.errstate(divide="ignore", invalid="ignore"):
        return _aggregate_all(files, takeoff, size)


def _aggregate_all(files, takeoff, size):
    t0 = time.time()
    meta = aggregate.read_meta(files)
    L = np.concatenate([np.load(f)["L"] for f in files])
    block, _ = aggregate.fill_blocks(meta, takeoff)
    cell, pilot, blk = aggregate.cells(meta, block)
    counts = twoway.counts(pilot, blk, np.random.default_rng(twoway.SEED), size)
    classes = make_classes(L, meta["flight_id"])
    pooled, M, cols = stream(files, cell, classes, L)
    R, Rp = weighted(counts, M), weighted(counts, pooled)
    n = len(corr.KS)
    u_all = corr.KS * H_M
    results = fit_classes(R, cols, classes, L, meta["flight_id"])
    # the law
    two = np.stack([k["_fit"]["two_exp"][0] for k in results], axis=1)  # (rows, classes, 3): l1, l2, w
    logL = np.log(np.array([k["median_L_m"] for k in results]) / 1e3)
    law_draws, const = fit_law(logL, two)

    # the check of alpha*
    alpha = []
    for i, k in enumerate(results):
        nk = len(lags_of(k["lo"]))
        ks, lags_m = corr.KS[:nk], u_all[:nk]
        meas = alpha_of(np.log10(k["_MSD"]), lags_m)
        pred_fit = np.array([predicted_alpha(lambda x, p=two[r, i]: curve("two_exp", x, p[[0, 1, 2]]), ks, lags_m) for r in range(len(meas))])
        pred_law = np.array([predicted_alpha(lambda x, r=r, L0=k["median_L_m"]: law_curve(x, L0, {n_: law_draws[n_][r] for n_ in law_draws}), ks, lags_m)
                             for r in range(len(meas))])
        gap = lambda pr: np.nanmax(np.abs(pr - meas), axis=1)
        alpha.append({"s_m": lags_m.tolist(), "measured": twoway.quote(meas), "predicted_fit": twoway.quote(pred_fit), "predicted_law": twoway.quote(pred_law),
                      "max_gap_fit": twoway.quote(gap(pred_fit)[:, None]), "max_gap_law": twoway.quote(gap(pred_law)[:, None])})
    for k in results:
        for key in ("_C", "_MSD", "_fit"):
            del k[key]

    # pooled against the mixture
    u = u_all
    pool_c = Rp[:, :n] / Rp[:, n:2 * n]
    pool_big = Rp[:, 2 * n:3 * n] / Rp[:, 3 * n:]
    mix_law = law_mixture(u_all, L, classes[0]["lo"], law_draws, len(Rp))
    mix_cls = np.full((len(Rp), n), np.nan)
    for j, uj in enumerate(u):
        wts = np.array([((L >= max(uj / SUPPORT, k["lo"])) & (L < k["hi"])).sum() for k in classes], float)
        if wts.sum():
            cv = np.array([[curve("two_exp", uj / 1e3, two[r, i]) for i in range(len(classes))] for r in range(len(Rp))])
            mix_cls[:, j] = (cv * wts).sum(1) / wts.sum()
    return {"cache": str(files[0].parent),
            "params": {"h_m": H_M, "edges_km": [float(e) for e in EDGES_KM], "min_flights": MIN_FLIGHTS, "n_boot": size, "support": SUPPORT, "seed": twoway.SEED,
                       "forms": {f: PARAMS[f] for f in FORMS}, "z": Z},
            "counts": {"pieces": int(len(L)), "below_lowest_edge": int((L < classes[0]["lo"]).sum())},
            "classes": results,
            "law": {"point": {n_: law_draws[n_][0].tolist() for n_ in law_draws}, "constant": const,
                    **{n_: {"a": twoway.quote(law_draws[n_][:, :1]), "b": twoway.quote(law_draws[n_][:, 1:])} for n_ in law_draws},
                    "median_L_km": np.exp(logL).tolist(),
                    **{f"{name}_class": twoway.quote(two[:, :, i]) for i, name in enumerate(("l1_km", "l2_km", "w"))}},
            "alpha": alpha,
            "pooled": {"u_m": u.tolist(), "C": twoway.quote(pool_c), "C_from_lowest_edge": twoway.quote(pool_big),
                       "mixture_law": twoway.quote(mix_law), "mixture_classes": twoway.quote(mix_cls)},
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, "seconds": time.time() - t0}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=CACHE / NAME)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--boots", type=int, default=N_BOOT, help="draws of each one-way bootstrap")
    p.add_argument("--plot", action="store_true", help="redraw the figure from route_memory.json")
    args = p.parse_args()
    if args.plot:
        figure(json.loads((args.out / "route_memory.json").read_text()), args.out)
        return
    files = sorted(args.cache.glob("chunk_*.npz"))
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    res = aggregate_all(files, takeoff, args.boots)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "route_memory.json").write_text(json.dumps(res))
    figure(res, args.out)
    print(f"{len(files)} chunks, {res['counts']['pieces']} pieces, {res['seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB", flush=True)


def figure(res, out):
    """route_memory.pdf: (a) C(u) of each class with its two-exponential fit; (b) l1 and l2 against the median L, with the law; (c) w;
    (d) alpha*(s) of each class, measured, from the fit and from the law; (e, f) the pooled C(u) against the mixtures (f: zoom)."""
    fs.apply()
    cls, law = res["classes"], res["law"]
    col = plt.cm.viridis(np.linspace(0, 0.95, len(cls)))
    fig, axes = plt.subplots(2, 3, figsize=(fs.TEXT_WIDTH_IN * 1.6, 5.8), gridspec_kw=dict(wspace=0.38, hspace=0.42))
    label = lambda k: f"{k['lo'] / 1e3:g}-{'' if np.isinf(k['hi']) else format(k['hi'] / 1e3, 'g')} km"
    ax = axes[0, 0]
    for k, c in zip(cls, col):
        u = np.array(k["u_m"]) / 1e3
        ax.fill_between(u, *k["C"]["band"], color=c, alpha=0.2, lw=0)
        ax.plot(u, k["C"]["value"], color=c, lw=0.9, label=label(k))
        p = [k["forms"]["two_exp"]["params"][n]["value"] for n in ("l1_km", "l2_km", "w")]
        ax.plot(u[:k["n_fit"]], curve("two_exp", u[:k["n_fit"]], p), color="k", lw=0.6, ls="--")
    ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
    ax.set(xscale="log", xlabel="$u$ (km)", ylabel="$C(u)$ of the class", ylim=(-0.2, 1.02))
    ax.legend(frameon=False, fontsize=5.5, ncol=2, loc="lower left")
    L = np.array(law["median_L_km"])
    grid = np.geomspace(L[0], L[-1], 50)
    for ax, names, lab in ((axes[0, 1], ("l1_km", "l2_km"), "$\\ell$ (km)"), (axes[0, 2], ("w",), "$w$")):
        for name, c in zip(names, ("#0072B2", "#D55E00")):
            q = law[f"{name}_class"]
            y, lo, hi = (np.array(x) for x in (q["value"], *q["band"]))
            ax.errorbar(L, y, yerr=[np.maximum(y - lo, 0), np.maximum(hi - y, 0)], color=c, fmt="o", ms=3, lw=0.8, label=name.split("_")[0])
            a, b = law["point"][name.split("_")[0]]
            ax.plot(grid, np.exp(a) * grid ** b, color=c, lw=0.8, ls="--")
        ax.set(xscale="log", xlabel="median $L$ of the class (km)", ylabel=lab)
    axes[0, 1].set(yscale="log")
    axes[0, 1].legend(frameon=False, fontsize=6, loc="upper left")
    axes[0, 1].set_title(f"$\\ell_2$ = {np.exp(law['point']['l2'][0]):.2f} $L^{{{law['point']['l2'][1]:.2f}}}$", fontsize=7)
    ax = axes[1, 0]
    for k, a, c in zip(cls, res["alpha"], col):
        s = np.array(a["s_m"]) / 1e3
        ax.fill_between(s, *a["measured"]["band"], color=c, alpha=0.2, lw=0)
        ax.plot(s, a["measured"]["value"], color=c, lw=0.9)
        ax.plot(s, a["predicted_fit"]["value"], color=c, lw=0.8, ls="--")
        ax.plot(s, a["predicted_law"]["value"], color=c, lw=0.8, ls=":")
    ax.plot([], [], "k-", lw=0.9, label="measured")
    ax.plot([], [], "k--", lw=0.8, label="fit of the class")
    ax.plot([], [], "k:", lw=0.8, label="law at the median $L$")
    ax.set(xscale="log", xlabel="$s$ (km)", ylabel=r"$\alpha^*(s)$ of the route", ylim=(0.5, 1.02))
    ax.legend(frameon=False, fontsize=6, loc="lower left")
    pool = res["pooled"]
    u = np.array(pool["u_m"]) / 1e3
    for ax, zoom in ((axes[1, 1], False), (axes[1, 2], True)):
        for key, c, lab, ls in (("C", "#000000", "pooled", "-"), ("mixture_law", "#D55E00", "mixture, law", "--"), ("mixture_classes", "#0072B2", "mixture, classes", ":")):
            q = pool[key]
            ax.fill_between(u, *q["band"], color=c, alpha=0.15, lw=0)
            ax.plot(u, q["value"], color=c, lw=0.9, ls=ls, label=lab)
        ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
        ax.set(xscale="log", xlabel="$u$ (km)", ylabel="$C(u)$, all routes")
        if zoom:
            ax.set(xlim=(10, u[-1]), ylim=(-0.2, 0.4))
    axes[1, 1].legend(frameon=False, fontsize=6, loc="lower left")
    for a, c in zip(axes.ravel(), "abcdef"):
        fs.letter(a, c)
    fig.savefig(out / "route_memory.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
