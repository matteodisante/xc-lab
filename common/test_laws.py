import numpy as np
import pytest
from scipy import stats

from common.laws import FAMILIES, Law, aic, bands, fit_all, histogram, lomax_bands, lomax_fit

N = 100_000
RNG = np.random.default_rng(3)
SAMPLES = {  # family: the parameters drawn, and a sample of N
    "exponential": ((50.0,), stats.expon(scale=50.0)),
    "gamma": ((2.0, 30.0), stats.gamma(2.0, scale=30.0)),
    "Weibull": ((1.5, 100.0), stats.weibull_min(1.5, scale=100.0)),
    "lognormal": ((4.0, 0.8), stats.lognorm(0.8, scale=np.exp(4.0))),
    "Burr XII": ((2.0, 1.5, 60.0), stats.burr12(2.0, 1.5, scale=60.0)),
    "Dagum": ((2.5, 0.8, 100.0), stats.burr(2.5, 0.8, scale=100.0)),
    "generalised gamma": ((0.8, 1.3, 50.0), stats.gengamma(0.8, 1.3, scale=50.0)),
}


@pytest.mark.parametrize("family", SAMPLES)
def test_fit_recovers_the_parameters(family):
    truth, law = SAMPLES[family]
    x = law.rvs(size=N, random_state=RNG)
    assert FAMILIES[family][0](x, np.ones(N)) == pytest.approx(truth, rel=0.06)


@pytest.mark.parametrize("family", SAMPLES)
def test_a_weight_is_a_repetition(family):
    sample = np.round(stats.gamma(1.5, scale=60.0).rvs(size=3000, random_state=np.random.default_rng(4))) + 1
    x, w = np.unique(sample, return_counts=True)
    estimate = FAMILIES[family][0]
    assert estimate(x, w) == pytest.approx(estimate(sample, np.ones(len(sample))), rel=1e-3)


def test_the_true_family_has_the_lowest_aic():
    x = stats.gamma(0.7, scale=80.0).rvs(size=N, random_state=RNG)
    w = np.ones(N)
    scores = {f: aic(f, x, w, FAMILIES[f][0](x, w)) for f in FAMILIES}
    assert min(scores, key=scores.get) == "gamma"


def test_bands_contain_the_truth():
    rng = np.random.default_rng(5)
    x = stats.gamma(2.0, scale=30.0).rvs(size=20_000, random_state=rng)
    (k_lo, k_hi), (s_lo, s_hi) = bands(FAMILIES["gamma"][0], x, rng.integers(0, 2000, len(x)), rng, 200, (0.5, 99.5))
    assert k_lo < 2.0 < k_hi
    assert s_lo < 30.0 < s_hi


def test_lomax_fit_recovers_the_parameters():
    x = stats.lomax.rvs(c=1.7, scale=40, size=200_000, random_state=np.random.default_rng(0))
    alpha, scale = lomax_fit(x)
    assert alpha == pytest.approx(1.7, rel=0.03)
    assert scale == pytest.approx(40, rel=0.03)


def test_no_finite_maximum_for_a_tail_lighter_than_the_exponential():
    x = np.random.default_rng(2).gamma(4.0, 50.0, size=50_000)  # standard deviation / mean = 0.5
    assert np.isnan(lomax_fit(x)).all()


def test_lomax_a_weight_is_a_repetition():
    x, w = np.array([1.0, 2.0, 5.0, 20.0, 100.0]), np.array([3, 1, 2, 1, 4])
    assert lomax_fit(x, w) == pytest.approx(lomax_fit(np.repeat(x, w)))


def test_lomax_bands_contain_the_truth():
    rng = np.random.default_rng(1)
    x = stats.lomax.rvs(c=1.2, scale=15, size=20_000, random_state=rng)
    (a_lo, a_hi), (s_lo, s_hi) = lomax_bands(x, rng.integers(0, 2000, len(x)), rng, 200, (1, 99))
    assert a_lo < 1.2 < a_hi
    assert s_lo < 15 < s_hi


def sample(name, params, n, seed):
    return Law(name, params, 4.5).sample(np.random.default_rng(seed), n).astype(float)


def test_every_law_is_recovered_and_the_right_one_wins_by_aic():
    for name, params in (("lomax", (4.0, 900.0)), ("exponential", (150.0,)), ("weibull", (0.7, 120.0)), ("gamma", (2.5, 60.0))):
        x = sample(name, params, 60_000, 1)
        x0 = x.min() - 0.5
        u, c = histogram(x)
        fits = fit_all(u, c, x0)
        best = min(fits, key=lambda k: fits[k][1])
        assert best == name or (name == "exponential" and fits[name][1] - fits[best][1] < 3), (name, best)
        assert np.allclose(fits[best][0], params, rtol=0.15), (name, fits[best][0])


def test_law_survival_mean_and_quantiles_agree():
    for law in (Law("lomax", (4.0, 700.0), 4.5), Law("weibull", (0.7, 120.0), 4.5), Law("gamma", (2.5, 60.0), 4.5), Law("exponential", (90.0,), 4.5)):
        u = np.array([1.0, 0.5, 0.1, 0.01])
        assert np.allclose(law.surv(law.isf(u)), u, atol=1e-9), law.name
        x = law.isf(np.random.default_rng(0).random(300_000))
        assert abs(x.mean() - law.mean()) / law.mean() < 0.03, law.name
