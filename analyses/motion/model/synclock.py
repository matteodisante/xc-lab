"""A synthetic clock S(t) of a piece, generated from the duration laws, to test against the real clock.

Phases alternate glide, break, glide, ...; the first is a glide with probability `first_glide`. A phase lasts a whole number of
seconds: above x0 it is drawn from the fitted law of its kind (a Law of common/laws, conditional on exceeding x0 + 1/2), below
x0 from the empirical durations below x0, with probability `p_below`. In the phase the clock advances at v u, with v = L / T of
the piece and u the normalised speed of a real phase (the arc length of the phase over its duration, over v), drawn from the
real phases whose duration falls in the same quantile bin of its kind. Phases are independent. S(t) is cut at T.

The real phases of a piece are its legs (decomposition/objects.legs): a glide is run along its fixes, a break along its chord.

The parametric mode replaces every empirical ingredient by a law with few parameters (Model.from_laws, the dict of synfit.py): no
phase below x0, the normalised speed of a glide from one law independent of the duration, that of a break from a log-regression on the
duration (Regression), and, to draw the pieces too, T from a discrete law and v from a log-regression on T (PieceLaw).
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.stats import spearmanr

from analyses.motion.decomposition.objects import legs
from analyses.motion.durations import fit
from common.laws import Law, logsf

BINS = 10  # quantile bins of the duration of each kind; why: keeps the speed-duration link without a model of it
SEED = 20261201
X0 = fit.X0[0]  # s: the laws of durations/fit.py are fitted above it
LAWS = {"glide": "lomax", "break": "gamma"}
ZQ = (1.0, 1.25, 1.5, 1.75, 2.0)  # the moments of the structure functions of the test
BATCH = 16  # phases drawn at once (even, so that the alternation continues)
# the parametric mode: the candidates of each law, the form being picked by AIC (synfit.py)
T_MIXTURES = (("lomax", "lognormal"), ("lognormal", "lognormal"), ("gamma", "lognormal"), ("lomax", "gamma"), ("lognormal", "gamma"),
              ("lognormal", "weibull"), ("lomax", "weibull"))  # two-component laws of T, beside the five of laws.FIVE
GLIDE_U = ("lognorm", "gamma", "weibull_min", "fisk", "invgauss")  # scipy laws of the glide speed, location 0
RESIDUALS = ("norm", "t", "skewnorm")  # scipy laws of the standardised residual of a log-regression
MEAN_DEGREES, SIGMA_DEGREES = (1, 2, 3, 4, 5), (0, 1, 2, 3, 4)  # degrees in log x of the mean and of log sigma of a log-regression
FIT_SAMPLE = 200_000  # points on which the numerical fits of the residual laws are made (the AIC is over all)
SIMPLE = {"degrees": (1, 0), "residuals": ("norm",)}  # the simplest log-regression: a + b log x and a Gaussian residual
INDEPENDENT = {"degrees": (0, 0), "residuals": ("norm",)}  # a log-regression with no dependence on x: one Gaussian for log y
CONSTANT_LOG_SIGMA = -30.0  # log sigma of a constant: the spread is 1e-13, no draw differs from the median
CHECK_QUANTILES = np.r_[0.001, np.linspace(0.01, 0.99, 99), 0.999]  # the quantiles of the QQ checks


def phase_legs(clock, glide):
    """The legs of a piece in time order (decomposition/objects.legs): is_glide, duration b - a (s) and arc length over duration
    of each (NaN for a leg of no duration)."""
    a, b, g = (np.array(x) for x in zip(*legs(glide)))
    with np.errstate(divide="ignore", invalid="ignore"):
        return g.astype(bool), b - a, np.where(b > a, (clock[b] - clock[a]) / (b - a), np.nan)


@dataclass
class Kind:
    """The phases of one kind: law above x0, empirical durations `below` x0 (probability p_below), and the normalised speeds of the real
    phases in `flat`, sorted by duration bin, bin k at flat[offsets[k]:offsets[k + 1]]; `edges` the upper limits of the bins but the last.
    With `speed` (an object with draw(d, rng)) the speeds come from it instead."""
    law: Law
    p_below: float = 0.0
    below: np.ndarray = None
    edges: np.ndarray = None
    flat: np.ndarray = None
    offsets: np.ndarray = None
    speed: object = None

    def durations(self, n, rng):
        d = self.law.sample(rng, n)
        if self.p_below:
            low = rng.random(n) < self.p_below
            d[low] = rng.choice(self.below, int(low.sum()))
        return d

    def speeds(self, d, rng):
        if self.speed is not None:
            return self.speed.draw(d, rng)
        k = np.searchsorted(self.edges, d, side="right")
        lo = self.offsets[k]
        return self.flat[lo + (rng.random(len(d)) * (self.offsets[k + 1] - lo)).astype(int)]


@dataclass
class Model:
    first_glide: float
    kinds: dict
    pieces: object = None  # a PieceLaw, in the parametric mode

    @staticmethod
    def from_laws(d, variant=None):
        """The parametric Model of the dict of laws of synfit.py: {"first_glide", "glide": {"law", "u"}, "break": {"law", "u"}, "pieces",
        "variants"}; with `variant` (a key of "variants") the regression of v on T (`v`), that of the break speed (`u`) and the law of the
        glide speed (`g`) are replaced by those of the variant, if it has them (None, or no key, leaves the law as it is)."""
        var = d.get("variants", {}).get(variant, {})
        pieces = dict(d["pieces"], v=var.get("v") or d["pieces"]["v"])
        speed = {"glide": ScipyLaw.from_dict(var.get("g") or d["glide"]["u"]), "break": Regression.from_dict(var.get("u") or d["break"]["u"])}
        kinds = {k: Kind(Law.from_dict(d[k]["law"]), speed=speed[k]) for k in LAWS}
        return Model(d["first_glide"], kinds, PieceLaw.from_dict(pieces))


def make_kind(law, p_below, below, duration, speed, bins=BINS):
    """A Kind from the complete real phases of the kind: their `duration` and normalised `speed`."""
    edges = np.unique(np.quantile(duration, np.arange(1, bins) / bins, method="inverted_cdf"))
    k = np.searchsorted(edges, duration, side="right")
    offsets = np.r_[0, np.cumsum(np.bincount(k, minlength=len(edges) + 1))]
    assert (np.diff(offsets) > 0).all(), "a duration bin has no phase"
    return Kind(law, p_below, np.asarray(below, int), edges, np.asarray(speed, float)[np.argsort(k, kind="stable")], offsets)


def law_of(kind, durations_json):
    """The Law of `kind` from out/full/durations.json: the fit at X0, conditional on exceeding X0 + 1/2."""
    f = durations_json["phases"][kind]["fits"][str(X0)]["laws"][LAWS[kind]]
    return Law(LAWS[kind], f["params"], X0 + 0.5)


def synthetic_phases(T, model, rng):
    """The phases of a piece of T seconds: (is_glide, duration, normalised speed), the last one the first to pass T."""
    first = rng.random() < model.first_glide
    parts, total = [], 0
    while total < T:
        glide = (np.arange(BATCH) % 2 == 0) == first
        d, u = np.empty(BATCH, int), np.empty(BATCH)
        for name, m in (("glide", glide), ("break", ~glide)):
            d[m] = model.kinds[name].durations(int(m.sum()), rng)
            u[m] = model.kinds[name].speeds(d[m], rng)
        parts.append((glide, d, u))
        total += int(d.sum())
    glide, d, u = (np.concatenate(x) for x in zip(*parts))
    n = int(np.searchsorted(np.cumsum(d), T)) + 1
    return glide[:n], d[:n], u[:n]


def synthetic_clock(T, v, model, rng):
    """S(t), t = 0..T, (T + 1,): v times the integral of the normalised speeds of synthetic_phases, on the 1 s grid."""
    T = int(T)
    _, d, u = synthetic_phases(T, model, rng)
    return v * np.r_[0.0, np.cumsum(np.repeat(u, d)[:T])]


def speed_correlation(duration, speed):
    """Spearman correlation of the normalised speed with the duration of the phases, and its p-value."""
    r = spearmanr(duration, speed)
    return float(r.statistic), float(r.pvalue)


@dataclass
class ScipyLaw:
    """A scipy law `name` with parameters `params`, whose draws do not depend on the duration."""
    name: str
    params: tuple

    def draw(self, d, rng):
        return getattr(stats, self.name).rvs(*self.params, size=len(d), random_state=rng)

    def to_dict(self):
        return {"name": self.name, "params": list(self.params)}

    @staticmethod
    def from_dict(d):
        return ScipyLaw(d["name"], tuple(d["params"]))


def constant_law(y):
    """The ScipyLaw whose draws are all the median of `y`."""
    return ScipyLaw("norm", (float(np.median(y)), 1e-12))


def constant_regression(y):
    """The Regression whose draws are all the median of `y`."""
    return Regression(0.0, 1.0, [float(np.log(np.median(y)))], [CONSTANT_LOG_SIGMA], ScipyLaw("norm", (0.0, 1.0)))


@dataclass
class Regression:
    """y = exp(m(x) + sigma(x) eps) with z = (log x - center) / scale, m and log sigma polynomials of z (`mean`, `sigma`: coefficients
    from degree 0) and eps from the scipy law `resid` (a ScipyLaw of the standardised residual)."""
    center: float
    scale: float
    mean: list
    sigma: list
    resid: ScipyLaw

    def moments(self, x):
        """m(x) and sigma(x)."""
        z = (np.log(x) - self.center) / self.scale
        return np.polynomial.polynomial.polyval(z, self.mean), np.exp(np.polynomial.polynomial.polyval(z, self.sigma))

    def draw(self, x, rng):
        m, s = self.moments(np.asarray(x, float))
        return np.exp(m + s * self.resid.draw(x, rng))

    def to_dict(self):
        return {"center": self.center, "scale": self.scale, "mean": list(self.mean), "sigma": list(self.sigma), "resid": self.resid.to_dict()}

    @staticmethod
    def from_dict(d):
        return Regression(d["center"], d["scale"], d["mean"], d["sigma"], ScipyLaw.from_dict(d["resid"]))


def mixture_logsf(comps, weights, x):
    """log of the survival at x of the mixture of the laws `comps` ((name, params) of common/laws) with `weights`."""
    from common.laws import logsf
    return np.log(sum(w * np.exp(logsf(n, p, x)) for (n, p), w in zip(comps, weights)))


@dataclass
class PieceLaw:
    """The pieces: T (s) from a mixture of laws of common/laws, conditional on exceeding x0 and cut above t_max, as a discrete law on
    the whole seconds (P(T = t) the survival at t - 1/2 minus the survival at t + 1/2); v from a Regression on T."""
    comps: list  # [name, params] of each component
    weights: list
    x0: float
    t_max: int
    v: Regression

    def table(self):
        if not hasattr(self, "_cdf"):
            t = np.arange(int(np.ceil(self.x0 + 0.5)), self.t_max + 1)
            s = np.exp(mixture_logsf([(c[0], c[1]) for c in self.comps], self.weights, np.r_[t - 0.5, self.t_max + 0.5]))
            p = s[:-1] - s[1:]
            self._t, self._cdf = t, np.cumsum(p) / p.sum()
        return self._t, self._cdf

    def draw(self, n, rng):
        """n pieces: (T, v)."""
        t, cdf = self.table()
        T = t[np.minimum(np.searchsorted(cdf, rng.random(n)), len(t) - 1)]
        return T, self.v.draw(T, rng)

    def to_dict(self):
        return {"comps": self.comps, "weights": list(self.weights), "x0": self.x0, "t_max": self.t_max, "v": self.v.to_dict()}

    @staticmethod
    def from_dict(d):
        return PieceLaw(d["comps"], d["weights"], d["x0"], d["t_max"], Regression.from_dict(d["v"]))
