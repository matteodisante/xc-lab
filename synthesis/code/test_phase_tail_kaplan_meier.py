"""Tests of phase_tail_kaplan_meier.py: equal to phase_tails.py without cut runs, right on durations cut at random, quoted numbers."""

import json

import numpy as np
import pytest

from synthesis.code import phase_tail_kaplan_meier as km
from synthesis.code import phase_tails as pt


def test_without_cut_runs_it_is_phase_tails():
    d = np.random.default_rng(1).integers(1, 400, 2000)
    S, mu, ell = km.tails(d, np.ones(2000, bool), np.ones(2000), [30, 200])
    assert S.tolist() == pytest.approx(pt.survival(d, np.arange(len(S))).tolist())
    assert mu.tolist() == pytest.approx([pt.hill(d, 30), pt.hill(d, 200)])
    assert ell.tolist() == pytest.approx([pt.mean_excess(d, 30), pt.mean_excess(d, 200)])


def test_cut_runs_exponential_and_power_law():
    rng = np.random.default_rng(2)
    n = 1_000_000
    cut = np.ceil(rng.exponential(1000, n))
    for full, name, true in ((rng.exponential(100, n), "ell", 100.0), (50 * rng.random(n) ** (-1 / 4.0), "mu", 4.0)):
        full = np.ceil(full)
        d, finished = np.minimum(full, cut).astype(int), full <= cut
        _, mu, ell = km.tails(d, finished, np.ones(n), [200])
        assert {"mu": mu, "ell": ell}[name][0] == pytest.approx(true, rel=0.03)


@pytest.mark.skipif(not km.RESULTS_KM.exists(), reason="SSD_DATA not mounted or phase_tail_kaplan_meier not run")
def test_stored_survival_is_that_of_survival_km():
    res, other = json.loads(km.RESULTS_KM.read_text()), json.loads(km.KM_FILE.read_text())
    for k, c in res["curves"].items():
        assert c["S"] == pytest.approx([other[k]["km"]["S"][x] for x in c["x"]])
        for n in ("S", "mu", "ell"):
            assert (np.array(c[n + "_lo"]) <= np.array(c[n]) * 1.02).all() and (np.array(c[n + "_hi"]) >= np.array(c[n]) * 0.98).all()
