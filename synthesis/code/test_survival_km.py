"""Tests of survival_km.py: a case by hand, no cut runs, cut runs on simulated durations, and the stored complete-only curves."""

import json

import numpy as np
import pytest

from synthesis.code import phase_tails as pt
from synthesis.code import survival_km as sk
from synthesis.code.pieces import RESULTS


def test_kaplan_meier_by_hand():
    d, finished = np.array([1, 2, 2, 4]), np.array([True, True, False, True])
    S, in_progress = sk.kaplan_meier(d, finished, np.ones(4))
    assert in_progress.tolist() == [4, 4, 3, 1, 1]
    assert S.tolist() == pytest.approx([1, 3 / 4, 3 / 4 * 2 / 3, 1 / 2, 0])


def test_without_cut_runs_it_is_the_share_of_longer_runs():
    d = np.random.default_rng(1).integers(1, 50, 1000)
    S, _ = sk.kaplan_meier(d, np.ones(1000, bool), np.ones(1000))
    assert S.tolist() == pytest.approx(pt.survival(d, np.arange(d.max() + 1)).tolist())


def test_it_recovers_an_exponential_cut_at_random_where_complete_runs_fall_too_fast():
    rng = np.random.default_rng(2)
    full, cut = np.ceil(rng.exponential(100, 400_000)), np.ceil(rng.exponential(300, 400_000))
    d, finished = np.minimum(full, cut).astype(int), full <= cut
    assert sk.kaplan_meier(d, finished, np.ones(len(d)))[0][300] == pytest.approx(np.exp(-3), rel=0.03)
    assert (d[finished] > 300).mean() < 0.5 * np.exp(-3)


@pytest.mark.skipif(not (sk.KM_FILE.exists() and RESULTS.exists()), reason="disks not mounted or survival_km not run")
def test_stored_complete_curves_are_those_of_phase_tails():
    new, old = (json.loads(f.read_text()) for f in (sk.KM_FILE, RESULTS / "phase_tails.json"))
    for k, c in old["curves"].items():
        S = new[k]["complete"]["S"]
        for x, s in zip(c["x"], c["S"]):
            if x < len(S):
                assert S[int(x)] == pytest.approx(s, abs=1e-12)
    assert new["glide/LL"]["ratio"]["1000"] == pytest.approx(1.89, abs=0.01)
    assert new["climb/HM"]["ratio"]["1000"] == pytest.approx(1.06, abs=0.01)
