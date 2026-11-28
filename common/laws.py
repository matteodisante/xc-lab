"""Maximum likelihood fits of positive durations by parametric laws.

The estimators of FAMILIES and lomax_fit take the distinct values x and how many times each occurs, w, and fit
the whole sample: a duration is continuous, x >= 0. Law, loglik, fit_law and fit_all handle the laws of LAWS
conditional on exceeding x0, the continuity correction of integer durations. The three-parameter families
(Burr XII, Dagum, generalised gamma) are maximised numerically, the others by closed or one-dimensional equations.
"""

import numpy as np
from scipy import stats
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import digamma, gammaincc, gammainccinv, gammaln


def exponential(x, w):
    """scale = mean."""
    return (np.average(x, weights=w),)


def gamma(x, w):
    """(shape, scale). The scale equation gives scale = mean / shape; the shape solves
    log(shape) - digamma(shape) = log(mean) - mean(log x)."""
    mean = np.average(x, weights=w)
    s = np.log(mean) - np.average(np.log(x), weights=w)
    shape = brentq(lambda k: np.log(k) - digamma(k) - s, 1e-6, 1e6)
    return shape, mean / shape


def weibull(x, w):
    """(shape, scale). The scale equation gives scale^shape = mean(x^shape); the shape solves
    sum(x^k log x) / sum(x^k) - 1/k - mean(log x) = 0."""
    log_x = np.log(x)
    mean_log = np.average(log_x, weights=w)

    def score(k):
        xk = x**k
        return np.sum(w * xk * log_x) / np.sum(w * xk) - 1 / k - mean_log

    shape = brentq(score, 0.05, 20)
    return shape, np.average(x**shape, weights=w) ** (1 / shape)


def lognormal(x, w):
    """(mu, sigma) of log x: its mean and standard deviation."""
    log_x = np.log(x)
    mu = np.average(log_x, weights=w)
    return mu, np.sqrt(np.average((log_x - mu) ** 2, weights=w))


def numerical(law, starts):
    """Estimator of the weighted maximum likelihood of the scipy law `law` (shapes, then scale): the
    log-likelihood is maximised over the logs of the parameters by Nelder-Mead from each of `starts`
    (shapes; the scale starts at the median), keeping the best."""

    def estimate(x, w):
        median = x[np.searchsorted(np.cumsum(w), w.sum() / 2)]

        def negative(q):
            return -np.sum(w * law.logpdf(x, *np.exp(q[:-1]), scale=np.exp(q[-1])))

        best = min((minimize(negative, np.log([*shapes, median]), method="Nelder-Mead",
                             options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 4000}) for shapes in starts),
                   key=lambda r: r.fun)
        return tuple(np.exp(best.x))

    return estimate


# name: estimator, parameter names, the scipy law of a set of parameters
FAMILIES = {
    "exponential": (exponential, ("scale",), lambda p: stats.expon(scale=p[0])),
    "gamma": (gamma, ("shape", "scale"), lambda p: stats.gamma(p[0], scale=p[1])),
    "Weibull": (weibull, ("shape", "scale"), lambda p: stats.weibull_min(p[0], scale=p[1])),
    "lognormal": (lognormal, ("mu", "sigma"), lambda p: stats.lognorm(p[1], scale=np.exp(p[0]))),
    # S(x) = (1 + (x / scale)^c)^-k: flat at small x, a power law x^(-c k) at large x
    "Burr XII": (numerical(stats.burr12, [(1.5, 1.0), (3.0, 0.5)]), ("c", "k", "scale"),
                 lambda p: stats.burr12(p[0], p[1], scale=p[2])),
    # F(x) = (1 + (x / scale)^-c)^-k: a power law x^(-c) at large x
    "Dagum": (numerical(stats.burr, [(2.0, 1.0), (4.0, 0.5)]), ("c", "k", "scale"),
              lambda p: stats.burr(p[0], p[1], scale=p[2])),
    # f(x) ~ x^(c a - 1) exp(-(x / scale)^c): the gamma with a stretched exponential
    "generalised gamma": (numerical(stats.gengamma, [(1.0, 1.0), (0.5, 1.5)]), ("a", "c", "scale"),
                          lambda p: stats.gengamma(p[0], p[1], scale=p[2])),
}


def aic(family, x, w, parameters):
    """2 * parameters - 2 * log-likelihood of the sample (x, w)."""
    law = FAMILIES[family][2](parameters)
    return 2 * len(parameters) - 2 * float(np.sum(w * law.logpdf(x)))


def bands(estimate, x, blocks, rng, n_boot, percentiles=(5, 95)):
    """5-95% band of each parameter of `estimate` over n_boot draws of the dependency blocks: a
    block is drawn with all its runs (as in tamsd.ensemble), so the weight of a run is the number
    of times its block is drawn. `x` are the durations, `blocks` the block of each."""
    values, value = np.unique(x, return_inverse=True)
    ids, block = np.unique(blocks, return_inverse=True)
    draws = []
    for _ in range(n_boot):
        times = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)))
        draws.append(estimate(values, np.bincount(value, weights=times[block], minlength=len(values))))
    return np.percentile(draws, percentiles, axis=0).T.tolist()  # one [lo, hi] per parameter


def lomax_mean_log(x, w, scale):
    """Mean of log(1 + x / scale), observation i counted w[i] times."""
    return np.average(np.log1p(x / scale), weights=w)


def lomax_fit(x, w=None):
    """The (alpha, scale) that maximise the log-likelihood of the sample x, observation i counted w[i] times:

        l(alpha, scale) / n = log(alpha) - log(scale) - (alpha + 1) * s,   s = mean(log(1 + x / scale)).

    For a given scale, dl/dalpha = 0 gives alpha = 1 / s. Putting it back, the log-likelihood per
    observation is  -log(s) - log(scale) - 1 - s,  a function of the scale alone, which is
    maximised over log(scale) in a window of e^12 around the mean of x. When the maximum lies at the
    edge of the window the likelihood keeps rising towards the exponential limit (alpha and scale
    to infinity, alpha / scale = 1 / mean): there is no finite maximum and the result is (nan, nan)."""
    w = np.ones(len(x)) if w is None else np.asarray(w, float)
    centre = np.log(np.average(x, weights=w))

    def negative(log_scale):
        s = lomax_mean_log(x, w, np.exp(log_scale))
        return np.log(s) + log_scale + 1 + s

    best = minimize_scalar(negative, bounds=(centre - 12, centre + 12), method="bounded")
    if abs(best.x - centre) > 11.9:
        return np.nan, np.nan
    scale = np.exp(best.x)
    return 1 / lomax_mean_log(x, w, scale), scale


def lomax_bands(x, blocks, rng, n_boot, percentiles=(5, 95)):
    """5-95% bands of alpha and scale over n_boot draws of the dependency blocks: a block is drawn
    with all its runs (as in tamsd.ensemble), so the weight of a run is the number of times its block
    is drawn. `x` are the durations, `blocks` the block of each; the fit runs on the distinct values."""
    values, value = np.unique(x, return_inverse=True)
    ids, block = np.unique(blocks, return_inverse=True)
    draws = []
    for _ in range(n_boot):
        times = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)))
        draws.append(lomax_fit(values, np.bincount(value, weights=times[block], minlength=len(values))))
    return np.nanpercentile(draws, percentiles, axis=0).T.tolist()  # [[alpha lo, hi], [scale lo, hi]]


LAWS = ("lomax", "exponential", "weibull", "gamma")
N_PARAMS = {"lomax": 2, "exponential": 1, "weibull": 2, "gamma": 2}
PARAM_NAMES = {"lomax": ("mu", "tau0"), "exponential": ("theta",), "weibull": ("k", "lam"), "gamma": ("a", "theta")}


class Law:
    """A duration law conditional on exceeding x0: survival, quantiles, sampling, mean, equilibrium residual."""

    def __init__(self, name, params, x0):
        self.name, self.p, self.x0 = name, tuple(float(v) for v in params), float(x0)

    def isf(self, u):
        """Duration whose survival is u (0 < u <= 1; u = 1 gives x0)."""
        u, x0, p = np.asarray(u, float), self.x0, self.p
        if self.name == "lomax":
            return (p[1] + x0) * u ** (-1 / p[0]) - p[1]
        if self.name == "exponential":
            return x0 - p[0] * np.log(u)
        if self.name == "weibull":
            return p[1] * ((x0 / p[1]) ** p[0] - np.log(u)) ** (1 / p[0])
        return p[1] * gammainccinv(p[0], u * gammaincc(p[0], x0 / p[1]))

    def surv(self, t):
        """P(duration > t) given that it exceeds x0 (1 below x0)."""
        t, x0, p = np.maximum(np.asarray(t, float), self.x0), self.x0, self.p
        if self.name == "lomax":
            return ((p[1] + t) / (p[1] + x0)) ** -p[0]
        if self.name == "exponential":
            return np.exp(-(t - x0) / p[0])
        if self.name == "weibull":
            return np.exp(-((t / p[1]) ** p[0] - (x0 / p[1]) ** p[0]))
        return gammaincc(p[0], t / p[1]) / gammaincc(p[0], x0 / p[1])

    def sample(self, rng, n):
        """n durations in whole seconds, at least ceil(x0)."""
        return np.maximum(np.round(self.isf(rng.random(n))), np.ceil(self.x0)).astype(int)

    def _table(self):
        """The survival on a grid of levels, as (t, u) from u = 1 down to 1e-12."""
        if not hasattr(self, "_t"):
            u = np.geomspace(1, 1e-12, 3000)
            self._u, self._t = u, self.isf(u)
        return self._t, self._u

    def mean(self):
        t, u = self._table()
        return self.x0 + float(np.sum(0.5 * (u[1:] + u[:-1]) * np.diff(t)))

    def residual(self, rng):
        """Time left in the phase in progress at a random instant: density S(t) / E[T]."""
        t, u = self._table()
        area = np.r_[self.x0, self.x0 + np.cumsum(0.5 * (u[1:] + u[:-1]) * np.diff(t))]  # integral of S from 0 to t
        target = rng.random() * area[-1]
        if target <= self.x0:
            return target
        return float(np.interp(target, area, t))

    def to_dict(self):
        return {"name": self.name, "params": list(self.p), "x0": self.x0}

    @staticmethod
    def from_dict(d):
        return Law(d["name"], d["params"], d["x0"])


def loglik(name, p, x, c, x0):
    """Log likelihood of the values x with multiplicities c under the law conditional on exceeding x0."""
    n = np.sum(c)
    if name == "lomax":
        mu, tau0 = p
        return n * (np.log(mu) - np.log(tau0 + x0)) - (mu + 1) * np.sum(c * np.log((tau0 + x) / (tau0 + x0)))
    if name == "exponential":
        return -n * np.log(p[0]) - np.sum(c * (x - x0)) / p[0]
    if name == "weibull":
        k, lam = p
        return (n * (np.log(k) - np.log(lam)) + (k - 1) * np.sum(c * np.log(x / lam)) - np.sum(c * (x / lam) ** k) + n * (x0 / lam) ** k)
    a, th = p
    return np.sum(c * ((a - 1) * np.log(x) - x / th)) - n * (gammaln(a) + a * np.log(th)) - n * np.log(gammaincc(a, x0 / th))


def fit_law(name, x, c, x0, start=None):
    """Maximum likelihood parameters of one law for the values x with multiplicities c."""
    m = np.sum(c * x) / np.sum(c)
    if name == "exponential":
        return (np.sum(c * (x - x0)) / np.sum(c),)
    first = {"lomax": [3.0, max(m - x0, 1.0)], "weibull": [1.0, m], "gamma": [1.0, m]}[name]
    s0 = np.log(start if start is not None else first)
    lo, hi = np.log([1e-2, 1e-1]), np.log([3e3, 1e6])

    def nll(q):
        with np.errstate(all="ignore"):
            v = -loglik(name, np.exp(np.clip(q, lo, hi)), x, c, x0)
        return v if np.isfinite(v) else 1e300

    r = minimize(nll, s0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 2000})
    return tuple(np.exp(np.clip(r.x, lo, hi)))


def histogram(x, w=None):
    """Distinct values and their (weighted) multiplicities."""
    u, inv = np.unique(x, return_inverse=True)
    return u, np.bincount(inv, weights=w, minlength=len(u))


def fit_all(u, c, x0, start=None):
    """All four laws on the histogram (u, c): {name: (params, aic)}."""
    out = {}
    for name in LAWS:
        p = fit_law(name, u, c, x0, None if start is None else start.get(name))
        out[name] = (p, 2 * N_PARAMS[name] - 2 * loglik(name, p, u, c, x0))
    return out
