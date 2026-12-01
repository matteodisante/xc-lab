"""The laws of the parametric synthetic clock (synclock.py), each fitted on its own data, with the checks that it describes them.

  - T of the pieces: the five laws of common/laws.FIVE and the two-component mixtures of synclock.T_MIXTURES, by maximum likelihood
    above x0 (the conditional likelihood of durations/fit.py), AIC, the tail score beyond the 90th percentile of T, the Kolmogorov
    distance of the survival;
  - the normalised speed of a glide: the scipy laws of synclock.GLIDE_U (location 0) by maximum likelihood, AIC, Kolmogorov distance;
  - a log-regression (v on T, the speed of a break on its duration): the degrees of synclock.MEAN_DEGREES and SIGMA_DEGREES by
    Gaussian maximum likelihood and AIC, then the law of the standardised residual among synclock.RESIDUALS.
Every fit returns its table (name, parameters, AIC) and the data of its check (curves, quantiles).
"""

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit, logit

from analyses.motion.durations import fit
from analyses.motion.model import synclock as sc
from common.laws import FIVE, N_PARAMS, logpdf, logsf, parameters

CURVE = 200  # points of the survival curves of a check
BINS_CHECK = 20  # quantile bins of x in the check of a regression
# the start of a mixture component by its place: the short pieces (fragments) and the long ones (flights)
START_LONG = {"lomax": (3.0, 5000.0), "gamma": (3.0, 2500.0), "weibull": (2.0, 9000.0), "lognormal": (np.log(7000.0), 0.9)}
START_SHORT = {"lomax": (1.0, 60.0), "gamma": (2.0, 40.0), "weibull": (1.0, 80.0), "lognormal": (np.log(60.0), 1.0)}


def mix_logpdf(comps, w, x):
    return np.log(sum(wi * np.exp(logpdf(n, p, x)) for (n, p), wi in zip(comps, w)))


def mix_logsf(comps, w, x):
    return sc.mixture_logsf(comps, w, x)


def survival_check(vals, c, comps, w, x0, xt):
    """The fitted survival against the empirical one of the histogram (vals, c) given T > x0: the Kolmogorov distance, the largest gap of
    log S beyond xt, and CURVE points of both (log-spaced in rank)."""
    keep = vals > x0
    v, n = vals[keep], c[keep]
    emp = 1 - np.cumsum(n) / n.sum()
    ref = mix_logsf(comps, w, x0 + 0.5)
    model = np.exp(mix_logsf(comps, w, v + 0.5) - ref)
    emp_before = np.r_[1.0, emp[:-1]]
    tail = (v > xt) & (emp > 0)
    pick = np.unique(np.geomspace(1, len(v), CURVE).astype(int) - 1)
    return {"ks": float(max(np.abs(emp - model).max(), np.abs(emp_before - np.exp(mix_logsf(comps, w, v - 0.5) - ref)).max())),
            "max_log_gap_tail": float(np.abs(np.log(emp[tail]) - np.log(model[tail])).max()),
            "curve": {"x": v[pick].tolist(), "empirical": emp[pick].tolist(), "model": model[pick].tolist()}}


def fit_mixture(vals, c, x0, xt, names):
    """The two-component mixture of laws `names` (short first) on the histogram (vals, c) given T > x0 + 1/2: (comps, weights, aic, ltail)."""
    keep = vals > x0
    x, n = vals[keep].astype(float), c[keep].astype(float)
    ref = x0 + 0.5

    def unpack(q):
        w = expit(q[0])
        p1 = parameters(names[0], q[1:3])
        p2 = parameters(names[1], q[3:5])
        return [(names[0], p1), (names[1], p2)], [w, 1 - w]

    def nll(q):
        comps, w = unpack(q)
        with np.errstate(all="ignore"):
            v = -(np.sum(n * mix_logpdf(comps, w, x)) - n.sum() * mix_logsf(comps, w, ref))
        return v if np.isfinite(v) else 1e300

    def q_of(name, p):  # the search space of laws.parameters: the logs of the parameters, but the mu of the lognormal itself
        return np.r_[p[0] if name == "lognormal" else np.log(p[0]), np.log(p[1])]

    q0 = np.r_[logit(0.7), q_of(names[0], START_SHORT[names[0]]), q_of(names[1], START_LONG[names[1]])]
    best = None
    for _ in range(3):  # restarts: Nelder-Mead stalls on a flat valley
        r = minimize(nll, q0, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 6000, "maxfev": 6000})
        q0 = r.x
        best = r
    comps, w = unpack(best.x)
    ll = -best.fun
    tail = x > xt
    ltail = float(np.sum(n[tail] * mix_logpdf(comps, w, x[tail])) - n[tail].sum() * mix_logsf(comps, w, xt + 0.5))
    return [(a, list(map(float, b))) for a, b in comps], [float(i) for i in w], 2 * (N_PARAMS[names[0]] + N_PARAMS[names[1]] + 1) - 2 * ll, ltail


def fit_pieces_T(T):
    """The law of T of the pieces (whole seconds, none censored): the table of laws, the chosen one (lowest AIC) and its checks."""
    vals, c = np.unique(T, return_counts=True)
    x0 = float(vals[0] - 1)
    xt = float(np.quantile(T, fit.TAIL_P))
    point = fit.point_fits(vals.astype(float), c.astype(float), np.zeros(len(c)), x0, xt)
    table = {n: {"comps": [(n, list(point["laws"][n]["params"]))], "weights": [1.0], "aic": point["laws"][n]["aic"], "ltail": point["laws"][n]["ltail"]} for n in FIVE}
    for names in sc.T_MIXTURES:
        comps, w, aic, lt = fit_mixture(vals, c.astype(float), x0, xt, names)
        table["+".join(names)] = {"comps": comps, "weights": w, "aic": aic, "ltail": lt}
    best = min(table, key=lambda k: table[k]["aic"])
    rank = {k: 1 + sum(table[m]["ltail"] > table[k]["ltail"] for m in table) for k in table}
    for k in table:
        table[k].update(daic=table[k]["aic"] - table[best]["aic"], ltail_rank=rank[k])
    ch = table[best]
    check = survival_check(vals.astype(float), c.astype(float), [tuple(x) for x in ch["comps"]], ch["weights"], x0, xt)
    check["best_tail"] = max(table, key=lambda k: table[k]["ltail"])
    return {"x0": x0, "xt": xt, "t_min": int(vals[0]), "t_max": int(vals[-1]), "n": int(len(T)), "table": table, "best": best, "check": check}


def ks_of(name, params, data):
    return float(stats.kstest(data, getattr(stats, name)(*params).cdf).statistic)


def fit_scipy(data, names, rng, location=None):
    """The scipy laws `names` on `data` (location fixed to `location` if given): {name: {params, aic, ks}} and the best by AIC.
    The fit is made on at most FIT_SAMPLE points, the AIC and the Kolmogorov distance on all."""
    sample = data if len(data) <= sc.FIT_SAMPLE else rng.choice(data, sc.FIT_SAMPLE, replace=False)
    out = {}
    for name in names:
        d = getattr(stats, name)
        p = d.fit(sample, floc=location) if location is not None else d.fit(sample)
        free = len(p) - (location is not None)
        ll = float(d.logpdf(data, *p).sum())
        out[name] = {"params": [float(x) for x in p], "aic": 2 * free - 2 * ll, "ks": ks_of(name, p, data)}
    best = min(out, key=lambda k: out[k]["aic"])
    for k in out:
        out[k]["daic"] = out[k]["aic"] - out[best]["aic"]
    return out, best


def fit_glide_u(u, rng):
    """The law of the glide speed, independent of the duration, and the data of its check: the survival curve and the QQ."""
    table, best = fit_scipy(u, sc.GLIDE_U, rng, location=0)
    p = table[best]["params"]
    q = np.quantile(u, sc.CHECK_QUANTILES)
    srt = np.sort(u)
    pick = np.unique(np.geomspace(1, len(srt), CURVE).astype(int) - 1)
    return {"table": table, "best": best, "n": int(len(u)), "check": {
        "ks": table[best]["ks"], "quantiles": sc.CHECK_QUANTILES.tolist(), "empirical": q.tolist(),
        "model": getattr(stats, best).ppf(sc.CHECK_QUANTILES, *p).tolist(),
        "survival": {"x": srt[pick].tolist(), "empirical": ((len(srt) - pick - 0.5) / len(srt)).tolist(), "model": getattr(stats, best).sf(srt[pick], *p).tolist()}}}


def design(z, degree):
    return np.vander(z, degree + 1, increasing=True)


def gauss_fit(z, y, dm, ds):
    """Gaussian maximum likelihood of y = m(z) + exp(s(z)) eps, m and s polynomials of degrees dm and ds: (mean, sigma, log likelihood)."""
    A, B = design(z, dm), design(z, ds)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    q0 = np.r_[coef, np.log((y - A @ coef).std()), np.zeros(ds)]

    def nll(q):
        m, s = A @ q[:dm + 1], B @ q[dm + 1:]
        e = (y - m) * np.exp(-s)
        g = np.r_[-(A.T @ (e * np.exp(-s))), B.T @ (1 - e * e)]
        return np.sum(s + e * e / 2) + len(y) / 2 * np.log(2 * np.pi), g

    r = minimize(nll, q0, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-13, "gtol": 1e-8})
    return r.x[:dm + 1], r.x[dm + 1:], -r.fun


def gauss_baseline(z, ly):
    mean, sigma, ll = gauss_fit(z, ly, 1, 0)
    return mean, sigma, 2 * 3 - 2 * ll


def fit_regression(x, y, rng, degrees=None, residuals=sc.RESIDUALS):
    """log y = m(log x) + sigma(log x) eps: the Gaussian fits of every degree pair (only `degrees` = (mean, sigma) if given), the chosen
    (lowest AIC), the law of the standardised residual among `residuals`, and the data of the check: per quantile bin of x the 5, 50 and 95% quantiles of y and of one draw of the model for each
    point, the standard deviation of the standardised residual, and the QQ of the residual."""
    lx, ly = np.log(x), np.log(y)
    center, scale = float(lx.mean()), float(lx.std())
    z = (lx - center) / scale
    grid = {}
    pairs = [degrees] if degrees else [(dm, ds) for dm in sc.MEAN_DEGREES for ds in sc.SIGMA_DEGREES]
    for dm, ds in pairs:
        mean, sigma, ll = gauss_fit(z, ly, dm, ds)
        grid[(dm, ds)] = (mean, sigma, 2 * (dm + 1 + ds + 1) - 2 * ll)
    best = min(grid, key=lambda k: grid[k][2])
    baseline = grid.get((1, 0)) or gauss_baseline(z, ly)
    mean, sigma, _ = grid[best]
    m, s = np.polynomial.polynomial.polyval(z, mean), np.exp(np.polynomial.polynomial.polyval(z, sigma))
    eps = (ly - m) / s
    table, law = fit_scipy(eps, residuals, rng)
    reg = sc.Regression(center, scale, [float(i) for i in mean], [float(i) for i in sigma], sc.ScipyLaw(law, tuple(table[law]["params"])))
    edges = np.quantile(x, np.linspace(0, 1, BINS_CHECK + 1))
    k = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, BINS_CHECK - 1)
    drawn = reg.draw(x, rng)
    qs = (0.05, 0.5, 0.95)
    by_bin = lambda a: [np.quantile(a[k == i], qs).tolist() for i in range(BINS_CHECK)]
    lin_m = np.polynomial.polynomial.polyval(z, baseline[0])
    lin_res = ly - lin_m
    return reg, {
        "grid": {f"{a},{b}": {"aic": v[2], "daic": v[2] - grid[best][2]} for (a, b), v in grid.items()}, "best": list(best),
        "resid_table": table, "resid_best": law, "n": int(len(x)),
        "linear": {"mean": [float(i) for i in baseline[0]], "sigma": float(np.exp(baseline[1][0])), "aic": baseline[2], "daic": baseline[2] - grid[best][2],
                   "resid_sd_by_bin": [float(lin_res[k == i].std()) for i in range(BINS_CHECK)], "resid_mean_by_bin": [float(lin_res[k == i].mean()) for i in range(BINS_CHECK)],
                   "skew": float(stats.skew(lin_res)), "excess_kurtosis": float(stats.kurtosis(lin_res))},
        "check": {"x_median": [float(np.median(x[k == i])) for i in range(BINS_CHECK)], "data": by_bin(y), "model": by_bin(drawn), "quantiles": list(qs),
                  "resid_sd_by_bin": [float(eps[k == i].std()) for i in range(BINS_CHECK)], "resid_mean_by_bin": [float(eps[k == i].mean()) for i in range(BINS_CHECK)],
                  "gaussian_skew": float(stats.skew(eps)), "gaussian_excess_kurtosis": float(stats.kurtosis(eps)),
                  "ks": table[law]["ks"], "quantiles_qq": sc.CHECK_QUANTILES.tolist(), "qq_empirical": np.quantile(eps, sc.CHECK_QUANTILES).tolist(),
                  "qq_model": getattr(stats, law).ppf(sc.CHECK_QUANTILES, *table[law]["params"]).tolist(),
                  "ks_standardised_by_bin_edges": [float(i) for i in edges]}}
