"""Tests of phase_tails.py: the Hill estimator, the survival, the flight bootstrap, and the quoted mu against the stored runs."""

import json

import numpy as np
import pandas as pd
import pytest

from synthesis.code import phase_tails as pt
from synthesis.code.pieces import RESULTS


def test_hill_recovers_the_exponent_of_a_pareto_law():
    rng = np.random.default_rng(1)
    x = 10.0 * (1 - rng.random(200_000)) ** (-1 / 3.0)  # S(x) = (x / 10)^-3 above 10
    assert pt.hill(x, 10.0) == pytest.approx(3.0, rel=0.02)
    assert pt.hill(x, 100.0) == pytest.approx(3.0, rel=0.1)  # same mu at a higher cutoff: a power law


def test_survival_counts_the_longer_runs():
    assert pt.survival(np.array([1.0, 2.0, 2.0, 5.0]), np.array([0.5, 2.0, 5.0])).tolist() == [1.0, 0.25, 0.0]


def test_bootstrap_draw_of_every_flight_once_is_the_point_estimate(monkeypatch):
    class Once:  # draws each of the 3 flights exactly once
        def integers(self, lo, hi, n):
            return np.arange(n)

    monkeypatch.setattr(pt, "N_DRAWS", 1)
    x = np.array([40.0, 60.0, 90.0, 200.0, 35.0])
    flight = np.array([7, 7, 8, 9, 9])
    mu, ell = pt.hill_draws(x, flight, np.array([30.0, 50.0]), Once())
    grid = np.array([38.0, 60.0, 100.0])
    assert pt.survival_draws(x, flight, grid, Once())[0].tolist() == pytest.approx(pt.survival(x, grid).tolist())
    assert mu[0].tolist() == pytest.approx([pt.hill(x, 30.0), pt.hill(x, 50.0)])
    assert ell[0].tolist() == pytest.approx([pt.mean_excess(x, 30.0), pt.mean_excess(x, 50.0)])


def test_mean_excess_is_flat_for_an_exponential_and_grows_for_a_power_law():
    rng = np.random.default_rng(2)
    x = rng.exponential(100.0, 500_000)
    assert pt.mean_excess(x, 50.0) == pytest.approx(100.0, rel=0.02)
    assert pt.mean_excess(x, 400.0) == pytest.approx(100.0, rel=0.05)
    p = 10.0 * (1 - rng.random(500_000)) ** (-1 / 3.0)  # mu = 3: ell = x_min / (mu - 1)
    assert pt.mean_excess(p, 20.0) == pytest.approx(10.0, rel=0.05)
    assert pt.mean_excess(p, 40.0) == pytest.approx(20.0, rel=0.1)


def test_theory_curves_match_the_estimators_on_samples():
    u = 1 - np.random.default_rng(3).random(1_000_000)  # x such that S(x) = u
    x_mins = np.array([150.0, 400.0])
    for x, (mu, ell) in ((-200.0 * np.log(u), pt.exponential_law(x_mins, 200.0)), (100.0 * u ** (-1 / 3.0), pt.power_law(x_mins, 3.0))):
        assert [pt.hill(x, m) for m in x_mins] == pytest.approx(mu.tolist(), rel=0.03)
        assert [pt.mean_excess(x, m) for m in x_mins] == pytest.approx(ell.tolist(), rel=0.03)


@pytest.mark.skipif(not (RESULTS / "phase_durations.parquet").exists(), reason="SSD_DISANTE not mounted or phase_tails not run")
def test_quoted_mu_from_the_stored_runs():
    runs = pd.read_parquet(RESULTS / "phase_durations.parquet")
    res = json.loads((RESULTS / "phase_tails.json").read_text())
    for key, short in pt.RELIEFS.items():
        for phase in pt.PHASES.values():
            x = runs.loc[(runs["relief"] == key) & (runs["phase"] == phase), "duration"].to_numpy()
            r = res["mu"][f"{phase}/{short}"]
            assert r["runs"] == len(x)
            for top in ("top10", "top1"):
                assert pt.hill(x, r[top]["x_min_s"]) == pytest.approx(r[top]["mu"])
                assert r[top]["band"][0] < r[top]["mu"] < r[top]["band"][1]
    assert res["mu"]["glide/HM"]["top10"]["mu"] == pytest.approx(2.78, abs=0.005)
    assert res["mu"]["climb/LL"]["top1"]["mu"] == pytest.approx(6.84, abs=0.005)
