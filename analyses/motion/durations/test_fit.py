import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from analyses.motion.durations import fit, macros, phases
from common.laws import histograms


def test_kaplan_meier_with_ties_and_censoring():
    e, c = np.array([1.0, 1, 0, 1]), np.array([0.0, 1, 1, 1])  # at risk 6, 5, 3, 2
    assert fit.km(e, c) == pytest.approx([5 / 6, 2 / 3, 2 / 3, 1 / 3])


def test_quantile_and_restricted_mean_of_a_step_survival():
    vals, s = np.array([10.0, 20.0, 30.0]), np.array([0.8, 0.5, 0.25])
    assert fit.quantile(vals, s, 0.5) == 20 and fit.quantile(vals, s, 0.75) == 30 and np.isnan(fit.quantile(vals, s, 0.9))
    assert fit.restricted_mean(vals, s, 25.0) == pytest.approx(10 + 10 * 0.8 + 5 * 0.5)
    assert fit.restricted_mean(vals, s, 40.0) == pytest.approx(10 + 8 + 5 + 10 * 0.25)


def test_the_horizon_is_rounded_up_to_two_digits():
    assert [fit.round_up(x) for x in (1434.0, 1011.0, 639.2, 1100.0, 99.5)] == [1500, 1100, 640, 1100, 100]


def test_kaplan_meier_of_censored_exponentials_has_the_true_median_and_restricted_mean():
    rng = np.random.default_rng(0)
    x, cut = np.round(rng.exponential(100.0, 400_000)), np.round(rng.exponential(250.0, 400_000))
    seen, event = np.minimum(x, cut), x <= cut
    vals, e, c = histograms(seen[event], seen[~event])
    s = fit.km(e, c)
    assert fit.quantile(vals, s, 0.5) == pytest.approx(100 * np.log(2), abs=1.5)
    assert fit.restricted_mean(vals, s, 300.0) == pytest.approx(100 * (1 - np.exp(-3)), rel=0.01)


def test_the_tail_score_is_the_sum_over_the_observations_above_xt():
    p = (2.0, 150.0)
    events, censored, xt = np.array([100.0, 400.0, 900.0]), np.array([500.0, 50.0]), 300.0
    vals, e, c = histograms(events, censored)
    law = stats.lomax(*p[:1], scale=p[1])
    expect = sum(law.logpdf(x) - law.logsf(xt + 0.5) for x in (400.0, 900.0)) + law.logsf(500.0) - law.logsf(xt + 0.5)
    assert fit.tail_score("lomax", p, vals, e, c, xt) == pytest.approx(expect)


def test_the_law_of_lowest_aic_is_the_true_one_and_the_ranks_are_a_permutation():
    law = stats.weibull_min(0.6, scale=120.0)
    rng = np.random.default_rng(3)
    x = np.round(law.rvs(size=200_000, random_state=rng))
    cut = np.round(rng.exponential(400.0, len(x)))
    seen = np.minimum(x, cut)
    vals, e, c = histograms(seen[x <= cut], seen[x > cut])
    r = fit.point_fits(vals.astype(float), e.astype(float), c.astype(float), 15, 300.0)
    assert r["best_aic"] == "weibull" and min(l["daic"] for l in r["laws"].values()) == 0
    assert sorted(l["ltail_rank"] for l in r["laws"].values()) == [1, 2, 3, 4, 5]
    assert r["laws"]["weibull"]["params"] == pytest.approx((0.6, 120.0), rel=0.05)


TABLE = Path("/Volumes/SSD_DISANTE/xc-lab/motion/durations") / phases.NAME / "phases.parquet"
RESULT = Path(__file__).parent / "out" / "full" / "durations.json"
DECOMPOSITION = Path(__file__).parents[1] / "decomposition" / "out" / "full" / "decomposition.json"
ON_DISK = pytest.mark.skipif(not (TABLE.exists() and RESULT.exists() and DECOMPOSITION.exists()), reason="the phase table or the results are not there")


@ON_DISK
def test_the_phase_table_holds_the_pieces_of_step_1_and_the_counts_of_the_result():
    t = pd.read_parquet(TABLE, columns=["flight_id", "piece", "kind", "cls", "censored"])
    r = json.loads(RESULT.read_text())
    assert t[["flight_id", "piece"]].drop_duplicates().shape[0] == json.loads(DECOMPOSITION.read_text())["counts"]["pieces"] == r["population"]["pieces"]
    for name in ("glide", "climb", "break"):
        k = t[t["kind"] == name]
        assert r["phases"][name]["events"] == (~k["censored"]).sum() and r["phases"][name]["censored"] == k["censored"].sum()
    s = t[t["kind"] == "search"]["cls"].value_counts()
    assert r["phases"]["search"]["events"] == s["found"] + s["refound"] and r["phases"]["search"]["censored"] == s["failed"] + s["cut"]
    assert r["exits"]["count"] == s["exit"]


@ON_DISK
def test_the_macros_have_letter_names_and_the_numbers_of_the_result():
    r = json.loads(RESULT.read_text())
    m = macros.macros(r)
    assert all(k.isalpha() for k in m)
    assert m["GlideEvents"] == macros.count(r["phases"]["glide"]["events"]) and m["Pieces"] == macros.count(r["population"]["pieces"])
    assert macros.sig(1234.5) == "1\\,234" and macros.sig(0.04567) == "0.0457" and macros.sig(12.14) == "12.1"


def test_restrict_keeps_the_phases_of_the_subset_and_codes_pilots_and_blocks_again(monkeypatch):
    from analyses.motion.decomposition import selection
    ranges = pd.DataFrame({"flight_id": [1, 2, 3, 4], "piece": [0, 0, 0, 1], "range": ["plain/Normandy", "hill/East", "plain/other", "plain/Normandy"]})
    monkeypatch.setattr(selection, "piece_ranges", lambda folder: ranges)
    t = pd.DataFrame({"flight_id": [1, 1, 2, 3, 4], "piece": [0, 0, 0, 0, 1], "pilot": [0, 0, 1, 2, 3], "block": [0, 0, 1, 2, 3], "duration": 10})
    got = fit.restrict(t, "plain")
    assert got["flight_id"].tolist() == [1, 1, 3, 4] and got["pilot"].tolist() == [0, 0, 1, 2] and got["block"].tolist() == [0, 0, 1, 2]
    assert fit.restrict(t, "plain/Normandy")["flight_id"].tolist() == [1, 1, 4]
