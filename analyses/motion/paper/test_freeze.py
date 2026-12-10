"""Tests of the number-freeze switch (analyses/motion/freeze.py) and of the pigeonhole draws of decomposition/twoway.py under it."""

import numpy as np
import pytest

from analyses.motion import freeze as fz
from analyses.motion.decomposition import aggregate, twoway


def test_switch_off_by_default_keeps_the_lab_settings():
    if fz.FREEZE:
        pytest.skip("run with XC_FREEZE=1")
    assert fz.nboot(200) == 200 and fz.PCT == (5, 95) and fz.LEVEL == 90 and fz.out("x.json").parent == fz.PAPER_OUT


def test_switch_on_changes_draws_level_and_folder(monkeypatch):
    monkeypatch.setattr(fz, "FREEZE", True)
    monkeypatch.setattr(fz, "PCT", (2.5, 97.5))
    assert fz.nboot(200) == 1000
    assert fz.out("x.json") == fz.PAPER_OUT / "freeze" / "x.json"
    lo, hi = fz.band(np.arange(101.0))
    assert (lo, hi) == (2.5, 97.5)
    assert fz.lo_hi(np.arange(101.0)) == [2.5, 97.5]


def test_day_codes_and_cell_first():
    d = twoway.day_codes(np.array(["2020-01-01", "", "2020-01-01", "2020-01-02"]), np.array([1, 2, 3, 4]))
    assert d[0] == d[2] and len(set(d)) == 3  # the flight without a date is its own day
    assert twoway.cell_first(np.array([0, 0, 1, -1, 1]), np.array([5, 6, 7, 8, 9])).tolist() == [5, 7]


def test_lab_counts_are_three_stacked_draws_and_need_no_day(monkeypatch):
    monkeypatch.setattr(fz, "FREEZE", False)
    pilot, blk = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    c = twoway.counts(pilot, blk, np.random.default_rng(1), size=7)
    assert c.shape == (21, 4)


def test_freeze_counts_are_pilot_times_day_weights(monkeypatch):
    monkeypatch.setattr(fz, "FREEZE", True)
    pilot, blk, day = np.array([0, 0, 1, 1, 2]), np.array([0, 1, 0, 1, 2]), np.array([0, 1, 0, 1, 1])
    with pytest.raises(AssertionError):
        twoway.counts(pilot, blk, np.random.default_rng(1), size=5)
    c = twoway.counts(pilot, blk, np.random.default_rng(1), size=2000, day=day)
    assert c.shape == (2000, 5)
    assert np.allclose(c.mean(0), 1.0, atol=0.12)  # a pilot and a day are each drawn once on average
    assert (c[:, 0] > 0).any() and (c[:, 4] != c[:, 0]).any()
    same_day = twoway.counts(pilot, blk, np.random.default_rng(1), size=50, day=np.zeros(5, int))  # one day: cells of one pilot weigh the same
    assert (same_day[:, 0] == same_day[:, 1]).all() and (same_day[:, 2] == same_day[:, 3]).all()
    one_pilot = twoway.counts(np.zeros(5, int), blk, np.random.default_rng(1), size=50, day=day)  # one pilot: cells of one day weigh the same
    assert (one_pilot[:, 0] == one_pilot[:, 2]).all() and (one_pilot[:, 1] == one_pilot[:, 4]).all()
    assert c.dtype == np.uint16


def test_freeze_band_is_the_percentile_band_and_the_same_draws_serve_a_difference(monkeypatch):
    monkeypatch.setattr(fz, "FREEZE", True)
    monkeypatch.setattr(fz, "PCT", (2.5, 97.5))
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1000, 2))
    lo, hi = twoway.band(0.0, x)
    assert np.allclose(lo, np.percentile(x, 2.5, axis=0)) and np.allclose(hi, np.percentile(x, 97.5, axis=0))
    q = twoway.quote(np.r_[0.0, x[:, 0]])
    assert q["band"][0] == pytest.approx(np.percentile(x[:, 0], 2.5))
    assert twoway.parts(x) == {}


def test_cell_days_of_the_aggregator_takes_the_day_of_the_first_piece():
    meta = {"date": np.array(["a", "a", "b", "b"]), "flight_id": np.array([1, 2, 3, 4])}
    assert aggregate.cell_days(meta, np.array([0, 0, 1, 1])).tolist() == [0, 1]
