import numpy as np

from analyses.motion.model import synclock as sc, synfit


def test_gauss_fit_recovers_a_heteroscedastic_regression():
    rng = np.random.default_rng(0)
    z = rng.normal(size=100000)
    y = 1.0 - 0.5 * z + 0.2 * z ** 2 + np.exp(-1.0 + 0.3 * z) * rng.normal(size=len(z))
    mean, sigma, _ = synfit.gauss_fit(z, y, 2, 1)
    assert np.allclose(mean, [1.0, -0.5, 0.2], atol=0.02) and np.allclose(sigma, [-1.0, 0.3], atol=0.02)


def test_scipy_fit_picks_the_law_that_made_the_data():
    rng = np.random.default_rng(1)
    u = rng.lognormal(0.4, 0.25, 50000)
    table, best = synfit.fit_scipy(u, sc.GLIDE_U, rng, location=0)
    assert best == "lognorm" and abs(table[best]["params"][2] - np.exp(0.4)) < 0.02 and table[best]["ks"] < 0.01


def test_mixture_fit_recovers_its_weight_and_parameters():
    rng = np.random.default_rng(2)
    T = np.round(np.where(rng.random(100000) < 0.8, rng.lognormal(4.0, 1.0, 100000), rng.lognormal(9.0, 0.5, 100000))).astype(int) + 30
    vals, c = np.unique(T, return_counts=True)
    comps, w, aic, _ = synfit.fit_mixture(vals, c.astype(float), float(vals[0] - 1), float(np.quantile(T, 0.9)), ("lognormal", "lognormal"))
    assert abs(w[0] - 0.8) < 0.03 and abs(comps[1][1][0] - 9.0) < 0.15
