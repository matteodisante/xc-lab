"""Tests of the referee-round modules (referee_null, referee_tails, referee_rolled, referee_misc, referee_figures) on tiny synthetic inputs, and consistency checks of their frozen outputs
and macros (skipped until out/freeze/ holds them)."""

import json
import re

import numpy as np
import pytest

from analyses.motion.paper import numbers_tex as nt
from analyses.motion.paper import referee_misc as rm
from analyses.motion.paper import referee_null as rn
from analyses.motion.paper import referee_rolled as rr
from analyses.motion.paper import referee_tails as rt

FZ = nt.SRC
needs = lambda *files: pytest.mark.skipif(not all((FZ / f).exists() for f in files), reason="freeze outputs not built")


# --- referee_null -------------------------------------------------------------------------------------------------------------------------

def test_alpha_at_interpolates_in_log_u_and_is_nan_outside():
    u, a = [1.0, 10.0, 100.0], [1.0, 0.8, 0.6]
    assert rn.alpha_at(u, a, 10.0) == pytest.approx(0.8)
    assert rn.alpha_at(u, a, np.sqrt(10 * 100)) == pytest.approx(0.7)
    assert np.isnan(rn.alpha_at(u, a, 500.0)) and np.isnan(rn.alpha_at(u[:1], a[:1], 1.0))


def test_walks_alpha_straight_and_random_limits_and_the_filter_only_raises_alpha():
    rng = np.random.default_rng(1)
    L = np.full(50, 150e3)  # 150 km walks
    straight = rn.walks_alpha(1e9, 8.0, L, 300, rng, n_boot=5)  # ell = 1e9 m: a straight line
    assert straight["share_open"] == 1.0 and straight["all"]["1000"]["value"] == pytest.approx(1.0, abs=0.01)
    diffusive = rn.walks_alpha(500.0, 8.0, L, 300, rng, n_boot=5)  # ell = 500 m: a random walk on every scale of the lags
    assert diffusive["all"]["9350"]["value"] == pytest.approx(0.5, abs=0.05)
    mid = rn.walks_alpha(20e3, 8.0, L, 600, rng, n_boot=5)
    assert 0 < mid["share_open"] < 1
    assert mid["open"]["9350"]["value"] > mid["all"]["9350"]["value"] - 0.02  # rho > 0.8 keeps the walks that went away: no lower
    assert mid["u_km"]["1000"] == pytest.approx(8.0)
    lo, hi = mid["all"]["1000"]["band"]
    assert lo <= mid["all"]["1000"]["value"] + 1e-9 <= hi + 2e-9


def test_walks_cohort_gain_and_exponential_reference():
    rng = np.random.default_rng(2)
    L = np.full(40, 60e3)
    r = rn.walks_cohort(15e3, L, 40, 80, 400, rng, n_boot=5)
    assert r["u_km"][-1] <= 40 and set(r["C_at_km"]) <= {"5", "10", "20", "40"}
    for q in r["C_at_km"].values():
        assert q["gain"] == pytest.approx(q["open"] - q["all"])
    # C of a long cohort of walks follows the exponential memory
    i = int(np.argmin(np.abs(np.array(r["u_km"]) - 10)))
    assert r["all"]["value"][i] == pytest.approx(r["exp_memory"][i], abs=0.08)


# --- referee_tails ------------------------------------------------------------------------------------------------------------------------

def test_leg_histograms_censor_the_last_leg_and_count_the_others():
    e, c = rt.leg_histograms(30e3, np.array([10e3, 20e3]))  # legs of 10, 10, 10 km: two events, one censored
    assert e.sum() == 2 and c.sum() == 1
    k = np.searchsorted(rt.EDGES_KM, 10.0, side="right") - 1
    assert e[k] == 2 and c[k] == 1
    e, c = rt.leg_histograms(12e3, np.array([]))  # no turn-back: the whole route is one censored leg
    assert e.sum() == 0 and c.sum() == 1


def test_km_of_exponential_legs_recovers_the_survival_and_handles_censoring():
    rng = np.random.default_rng(3)
    ell = 20.0
    x = rng.exponential(ell, 40000)
    cens = rng.uniform(0, 200, 40000)  # censoring unrelated to the length
    obs, ev = np.clip(np.minimum(x, cens), 0.26, 499.0), x <= cens  # like leg_histograms: a leg under 0.25 km goes in the first bin
    E = np.histogram(obs[ev], bins=rt.EDGES_KM)[0].astype(float)
    C = np.histogram(obs[~ev], bins=rt.EDGES_KM)[0].astype(float)
    S, at = rt.km(E, C)
    for q in (5.0, 20.0, 60.0):
        assert np.interp(np.log(q), np.log(rt.EDGES_KM[1:]), S) == pytest.approx(np.exp(-q / ell), abs=0.02)
    assert at[0] == len(x) and (np.diff(S) <= 1e-12).all()


def test_window_fit_keeps_the_exponential_and_the_power_law_where_they_are_true():
    x = np.logspace(0, 3, 40)
    f = rt.window_fit(x, np.exp(-x / 30.0), 3.0, 500.0)
    assert f["kept"] == "exp" and f["exp"]["ell"] == pytest.approx(30.0, rel=1e-6) and f["exp"]["rms"] < 1e-9
    f = rt.window_fit(x, x ** -1.3, 3.0, 500.0)
    assert f["kept"] == "power" and f["power"]["beta"] == pytest.approx(1.3, rel=1e-6) and f["decades"] == pytest.approx(np.log10(x[(x <= 500)][-1] / x[x >= 3][0]), abs=1e-9)
    assert rt.window_fit(x[:3], np.exp(-x[:3]), 0.0, 1e9) is None


def test_heavy_needs_a_power_law_that_describes_an_observed_tail():
    x = np.logspace(0, 3, 40)
    power = rt.window_fit(x, x ** -1.2, 1.0, 1e9)
    assert rt.heavy(power, 1.0, 0.001)
    assert not rt.heavy(power, 0.9, 0.001)  # not kept on 95% of the draws
    assert not rt.heavy(power, 1.0, 0.5)  # no tail observed: the curve does not fall to 0.1
    assert not rt.heavy(rt.window_fit(x, np.exp(-x / 30.0), 1.0, 1e9), 1.0, 0.001)  # an exponential
    assert not rt.heavy(rt.window_fit(x, x ** -2.5, 1.0, 1e9), 1.0, 0.001)  # beta outside (0, 2)


# --- referee_rolled -----------------------------------------------------------------------------------------------------------------------

def test_rolled_logs_identity_and_zero_error_for_a_product():
    rows, lags = 2, 3
    route = np.full((rows, lags), 0.9)
    clock = np.full((rows, lags), 0.95)
    rc = route * clock  # the product rule holds: no factorization error
    alpha = np.stack([rc, route, clock, rc * 1.01, clock * 1.0], axis=2)  # rolled route + clock 1% above, rolled clock = clock
    own, rolled, diff, clock_gap = rr.rolled_logs(alpha)
    assert own == pytest.approx(0.0, abs=1e-12) and rolled == pytest.approx(-np.log(1.01)) and diff == pytest.approx(np.log(1.01)) and clock_gap == pytest.approx(0.0, abs=1e-12)


# --- referee_misc -------------------------------------------------------------------------------------------------------------------------

def test_plains_hills_counts_shares_of_n1_to_n4():
    import pandas as pd
    p = pd.DataFrame({"n1": [90, 0, 10, 0], "n2": [10, 95, 80, 0], "n3": [0, 5, 10, 100], "n4": [0, 0, 0, 0], "profile_80": ["lowland", "lowland", "lowland", "low mountains"]})
    r = rm.plains_hills(p)
    assert r["flights_plains"] == 1 and r["flights_hills"] == 2 and r["lowland_flights"] == 3 and r["median_hill_share_lowland"] == pytest.approx(0.8)
    y = rm.seasons(pd.DataFrame({"date": ["2003-05-01", "2004-01-01", "2012-06-01", "2020-06-01"]}))
    assert y["flights"] == 4 and y["flights_before_2004"] == 1 and y["first_full_season"] == 2004 and y["share_from_2012"] == pytest.approx(0.5)


# --- frozen outputs and macros ------------------------------------------------------------------------------------------------------------

L = lambda f: json.loads((FZ / f).read_text())


@needs("relief80dep_referee_null.json", "relief80dep_opening_legs.json", "relief80dep_opening.json")
def test_null_json_matches_its_sources():
    N, legs, O = L("relief80dep_referee_null.json"), L("relief80dep_opening_legs.json"), L("relief80dep_opening.json")
    assert N["params"]["level"] == 0.95 and N["params"]["n_boot"] == 1000
    for t, long in (("lowland", "lowland"), ("low", "low mountains"), ("high", "high mountains")):
        # real open alpha* at 9350 s is the one of the opening JSON; the cohort C are the cells of the legs JSON
        assert N["real"][t]["open"]["flight"]["9350"]["value"] == pytest.approx(O["alpha"][f"{long}/open"]["alpha"]["flight"]["9350"]["value"])
        for cl in ("all", "open"):
            c = legs["groups"][f"{long}/{cl}"]["route_cohorts"]["40-80"]
            assert N["test2a_cohorts"][t][cl]["C_at_km"]["20"]["value"] == pytest.approx(c["C_at_km"]["20"]["value"]) and N["test2a_cohorts"][t][cl]["n_units"] == c["n_units"]
        a = N["alpha_null"][t]
        for lag in ("1000", "2760", "9350"):
            for k in ("all", "open"):
                v, (lo, hi) = a[k][lag]["value"], a[k][lag]["band"]
                assert 0 < v <= 1 and lo <= v + 0.02 and v - 0.02 <= hi  # the band of the bootstrap over walks holds the estimate (up to the interpolation)
        assert a["share_open"] > a["real_share_open"] - 0.05  # without the homing the walks are at least as open as the real flights


@needs("relief80dep_referee_null.json")
def test_the_walks_do_not_reach_the_real_open_alpha_in_the_mountains():
    N = L("relief80dep_referee_null.json")
    for t in ("low", "high"):
        assert N["alpha_null"][t]["open"]["9350"]["value"] < N["real"][t]["open"]["flight"]["9350"]["value"] - 0.1


@needs("relief80dep_referee_tails.json")
def test_tails_json_curves_and_counts():
    T = L("relief80dep_referee_tails.json")
    for k, d in T["legs"].items():
        S = np.array(d["S"]["value"])
        assert (np.diff(S) <= 1e-9).all() and S[0] <= 1 and (S >= 0).all(), k
        lo, hi = np.array(d["S"]["band"][0]), np.array(d["S"]["band"][1])
        assert (lo <= S + 1e-9).all() and (S <= hi + 1e-9).all(), k
        assert d["n_legs"] + d["n_censored"] >= d["n_flights"] and d["n_censored"] <= d["n_flights"]
        assert d["fit"]["kept"] == ("power" if d["fit"]["power"]["rms"] < d["fit"]["exp"]["rms"] else "exp")
        assert d["heavy"] == rt.heavy(d["fit"], d["power_share_draws"], d["S_end"])
    for long, v in T["durations"].items():
        for p, d in v.items():
            S = np.array(d["S"])
            assert (np.diff(S) <= 1e-9).all() and d["S_end"] >= rt.S_MIN - 1e-12
            assert d["heavy"] == rt.heavy(d["fit"], 1.0 if d["fit"]["kept"] == "power" else 0.0, d["S_end"])
    # the legs are counted on the flights of the opening table: terrain totals add up
    for long in ("lowland", "low mountains", "high mountains"):
        assert sum(T["legs"][f"{long}/{c}"]["n_flights"] for c in ("open", "returned", "between")) == T["legs"][f"{long}/all"]["n_flights"]


@needs("relief80dep_referee_tails.json")
def test_no_tail_is_heavy_within_a_class():
    T = L("relief80dep_referee_tails.json")
    assert not any(d["heavy"] for k, d in T["legs"].items() if not k.endswith("/all"))
    assert not any(d["heavy"] for v in T["durations"].values() for d in v.values())


@needs("relief80dep_rolled_clock.json", "relief80dep_summary.json")
def test_rolled_json_reproduces_the_headline_error_and_the_alignment_part_is_own_minus_rolled():
    R, S = L("relief80dep_rolled_clock.json")["terrains"], L("relief80dep_summary.json")["terrains"]
    for t in ("lowland", "low", "high"):
        at = R[t]["at"]
        for lag in ("1000", "9350"):
            assert at["alignment_part"][lag]["value"] == pytest.approx(at["factorization_error_own"][lag]["value"] - at["factorization_error_rolled"][lag]["value"], abs=1e-9)
        # the 20% sample gives the factorization error of the headline run within 0.004 (its own sampling)
        assert at["factorization_error_own"]["1000"]["value"] == pytest.approx(S[t]["terms"]["at"]["composition"]["1000"]["value"], abs=0.004)
        # the rolled clock keeps its statistics: alpha* of the clock changes by less than 0.01
        assert abs(at["alpha"]["rolled_clock"]["1000"]["value"] - at["alpha"]["clock"]["1000"]["value"]) < 0.01
    assert R["high"]["at"]["factorization_error_rolled"]["1000"]["value"] == pytest.approx(0.0, abs=0.003)


@needs("relief80dep_referee_misc.json")
def test_misc_json():
    M = L("relief80dep_referee_misc.json")
    assert M["plains_hills"]["flights_plains"] < M["plains_hills"]["flights_hills"] < M["plains_hills"]["lowland_flights"]
    assert 0.9 < M["seasons"]["share_from_2012"] < 0.97


@needs("relief80dep_summary.json", "relief80dep_referee_null.json", "relief80dep_rolled_clock.json", "relief80dep_referee_tails.json", "relief80dep_referee_misc.json")
def test_the_new_macros_are_in_the_tex_with_the_json_values():
    built = nt.build()
    N, R, T = L("relief80dep_referee_null.json"), L("relief80dep_rolled_clock.json")["terrains"], L("relief80dep_referee_tails.json")
    assert built["AlphaWalkOpenNineThreeFiveZeroHM"]["value"] == pytest.approx(N["alpha_null"]["high"]["open"]["9350"]["value"])
    assert built["CohortCOpenFourZeroKmLL"]["value"] == pytest.approx(N["test2a_cohorts"]["lowland"]["open"]["C_at_km"]["40"]["value"])
    assert built["RolledFactAlignOneZeroZeroZeroHM"]["value"] == pytest.approx(R["high"]["at"]["alignment_part"]["1000"]["value"])
    assert built["LegRmsExpRetHM"]["value"] == pytest.approx(T["legs"]["high mountains/returned"]["fit"]["exp"]["rms"])
    assert built["NHeavyLegsClasses"]["value"] == 0 and built["NLegCells"]["value"] == 9
    assert built["WalkCohortGainTwoZeroKmLM"]["value"] == pytest.approx(N["test2b_filtered_walk"]["low"]["C_at_km"]["20"]["gain"])
    assert "CrestShareRealUncut" in built and "AuditWidthEAlphaHMOpen" in built and "AlphaFlightNineThreeFiveZeroLLUncut" in built
    assert all(re.fullmatch(r"[A-Za-z]+", k) for k in built)


@needs("relief80dep_summary.json")
def test_split_figure_stops_where_the_macro_says():
    """The lags of the split figure (referee_figures.split_terrain_v2) are those of numbers_tex.ln_defined_lags, whose last lag is \\LastLagLnDefined."""
    S = L("relief80dep_summary.json")
    built = nt.build()
    for t, s in nt.SUMMARY_KEY.items():
        d = nt.ln_defined_lags(S["terrains"][s])
        assert max(d) == built[f"LastLagLnDefined{t}"]["value"]
    assert built["LastLagLnDefinedHM"]["value"] == 14030
