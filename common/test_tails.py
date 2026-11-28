import numpy as np
import powerlaw
import pytest

from common import tails


def test_trim_drops_the_extreme_values():
    x = np.r_[np.ones(10), np.arange(2.0, 100.0), np.full(10, 500.0)]
    t = tails.trim(x)
    assert t.min() == 2 and t.max() == 99


def test_fit_recovers_a_pareto_exponent():
    rng = np.random.default_rng(1)
    body = rng.uniform(1, 100, 3000)
    tail = 100 * rng.uniform(size=3000) ** (-1 / 2.5)
    f = tails.fit(np.r_[body, tail])
    assert f["mu"] == pytest.approx(2.5, abs=0.15)
    assert 80 < f["xmin"] < 130


def test_hill_is_the_powerlaw_estimate_at_fixed_xmin():
    x = np.random.default_rng(2).pareto(2.0, 2000) * 10 + 10
    f = powerlaw.Fit(x, xmin=20.0, verbose=0)
    assert tails.hill(x, 20.0) == pytest.approx(f.power_law.alpha - 1, rel=1e-9)


def test_log_resample_spans_the_survival():
    x, y = tails.ccdf(np.arange(1.0, 1001.0))
    rx, ry = tails.log_resample(x, y)
    assert len(rx) == 30 and rx[0] == pytest.approx(1) and rx[-1] == pytest.approx(999)
    assert ry[0] == pytest.approx(0.999)
