"""Tests of endless.py: the physics on synthetic memories (exponential -> I_inf = ell, power law -> exponent of I, a lobe that cancels -> I -> 0, plateau -> ballistic),
the closed form of alpha*, then every number of out/relief80dep_endless.json against the frozen files it comes from."""

import json

import numpy as np
import pytest

from analyses.motion.paper import endless as en

HAVE = en.OUT.exists() and en.LEGS.exists() and en.SUMMARY.exists() and en.REGIME.exists()
needs_data = pytest.mark.skipif(not HAVE, reason="relief80dep_endless.json not built")


def grid(n=800, hi=200.0):
    return np.linspace(0.25, hi, n)


def band(c, rel=0.01):
    return c - rel * np.abs(c) - 1e-4, c + rel * np.abs(c) + 1e-4


# ------------------------------------------------------------------------------------------------------------------ physics on synthetic C
def test_alpha_star_closed_form_matches_the_derivative_of_the_msd():
    u0 = np.linspace(0, 60, 6001)
    c = np.exp(-u0 / 7) * np.cos(u0 / 20) + 0.1
    I, K = en.moments(u0, c)
    msd = en.msd_of(u0, I, K)
    num = 0.5 * np.gradient(np.log(msd[1:]), np.log(u0[1:]))
    a = en.alpha_of(u0, I, K)[1:]
    sel = slice(300, 6000)
    assert np.allclose(a[sel], num[sel], atol=2e-3)


def test_alpha_star_limits_ballistic_and_diffusive():
    u0 = np.linspace(0, 1000, 20001)
    for c, target in ((np.ones_like(u0), 1.0), (np.exp(-u0 / 5), 0.5)):
        I, K = en.moments(u0, c)
        assert en.alpha_of(u0, I, K)[-1] == pytest.approx(target, abs=0.01)


def test_exponential_memory_gives_diffusion_with_I_inf_equal_ell():
    ell = 20.0
    u = grid()
    c = np.exp(-u / ell)
    lo, hi = band(c)
    a = en.analyse(u, c, lo, hi, win=(10, 200, False))
    assert a["forms"]["exp"]["ell"] == pytest.approx(ell, rel=1e-6)
    p = a["predictions"]["exp"]
    assert p["regime"] == "diffusive" and p["alpha_inf"] == 0.5
    assert p["I_inf_km"] == pytest.approx(ell, rel=0.02)  # the integral of the data from the origin plus the tail
    assert p["D_route_km"] == p["I_inf_km"]
    assert a["I_last_km"] == pytest.approx(ell, rel=0.02)
    assert a["alpha_last"] == pytest.approx(0.5, abs=0.06)
    assert p["crossover_km"] is not None and p["crossover_km"] < 50 * ell


def test_power_law_memory_gives_superdiffusion_and_the_exponent_of_I():
    beta = 0.5
    u = grid(hi=100.0)
    u = u[u >= 1.0]
    c = u ** -beta
    lo, hi = band(c)
    a = en.analyse(u, c, lo, hi, win=(0, len(u) - 1, False))
    assert a["forms"]["power"]["beta"] == pytest.approx(beta, rel=1e-6)
    assert a["chosen"] == "power"
    p = a["predictions"]["power"]
    assert p["regime"] == "superdiffusive" and p["alpha_inf"] == pytest.approx(1 - beta / 2)
    assert p["I_inf_km"] is None and p["D_route_km"] is None  # I diverges: no diffusion constant
    ex = a["_extrapolation"]["power"]
    m = (ex["u"] > 1e3) & (ex["u"] < 1e6)
    slope = np.polyfit(np.log(ex["u"][m]), np.log(ex["I"][m]), 1)[0]
    assert slope == pytest.approx(1 - beta, abs=0.01)  # I ~ u^(1 - beta)
    assert ex["alpha"][-1] == pytest.approx(1 - beta / 2, abs=0.01)  # alpha* -> 1 - beta / 2


def test_power_law_with_beta_above_one_is_diffusive_with_finite_I_inf():
    u = grid(hi=100.0)
    u = u[u >= 1.0]
    c = u ** -1.5
    a = en.analyse(u, c, *band(c), win=(0, len(u) - 1, False))
    p = a["predictions"]["power"]
    assert p["regime"] == "diffusive" and p["alpha_inf"] == 0.5
    # int_0^1 C (C(0) = 1, C(1 km) = 1: 1 km) + int_1^inf u^-1.5 = 2
    assert p["I_inf_km"] == pytest.approx(3.0, rel=0.03)


def test_plateau_memory_is_ballistic_and_C_inf_is_recovered():
    u = grid(hi=150.0)
    c = 0.5 + 0.5 * np.exp(-u / 10)
    a = en.analyse(u, c, *band(c, 0.002), win=(0, 300, False))
    assert a["forms"]["plateau"]["C_inf"] == pytest.approx(0.5, abs=0.01)
    assert a["chosen"] == "plateau"
    p = a["predictions"]["plateau"]
    assert p["regime"] == "ballistic" and p["alpha_inf"] == 1.0 and p["I_inf_km"] is None
    assert a["_extrapolation"]["plateau"]["alpha"][-1] == pytest.approx(1.0, abs=0.01)


def test_lobe_that_cancels_gives_I_to_zero_and_is_called_confined():
    b = 10.0
    u = grid(hi=300.0)
    c = (1 - u / b) * np.exp(-u / b)  # I(u) = u exp(-u / b) -> 0
    lo, hi = band(c, 0.02)
    a = en.analyse(u, c, lo, hi)
    assert a["lobe"] and "predictions" not in a
    assert a["I_last_km"] == pytest.approx(300 * np.exp(-30), abs=0.05)
    assert a["lobe_block"]["I_max_km"] == pytest.approx(b / np.e, rel=0.08)  # max of u exp(-u / b) is b / e, at u = b
    assert a["regime"].startswith("confined")


def test_lobe_that_overshoots_crosses_zero_and_the_msd_peaks_there():
    u = grid(hi=200.0)
    c = np.exp(-u / 10) - 0.2 * np.exp(-u / 80)  # I(inf) = 10 - 16 < 0
    a = en.analyse(u, c, *band(c, 0.02))
    lb = a["lobe_block"]
    assert lb["u_I_crosses_0_km"] is not None and 20 < lb["u_I_crosses_0_km"] < 80
    u0, c0 = en.with_origin(u, c)
    msd = en.msd_of(u0, *en.moments(u0, c0))
    assert lb["msd_at_I_zero_km2"] == pytest.approx(msd.max(), rel=0.02)  # dMSD/ds = 2 I: the MSD peaks where I crosses 0
    assert a["regime"].startswith("confined: I crosses 0")


def test_choice_rule_uses_the_corrected_rms_and_flags_ties():
    f = {"exp": {"rms_adj": 0.010}, "power": {"rms_adj": 0.0105}, "plateau": {"rms_adj": 0.004}}
    assert en.choose(f) == ("plateau", False, ["plateau"])
    f = {"exp": {"rms_adj": 0.0040}, "power": {"rms_adj": 0.0043}, "plateau": {"rms_adj": 0.02}}
    name, undecided, tied = en.choose(f)
    assert name == "exp" and undecided and tied == ["exp", "power"]  # within 10%
    assert en.choose({"exp": {"rms_adj": 0.01}, "power": {"rms_adj": 0.02}, "plateau": None})[:2] == ("exp", False)


def test_verdict_switches_when_the_in_window_choice_fails_beyond_the_window():
    beyond = {"exp": {"rms_C": 0.1, "inside_band_share": 0.0}, "power": {"rms_C": 0.01, "inside_band_share": 1.0}, "plateau": {"rms_C": 0.1, "inside_band_share": 0.1}}
    assert en.verdict("plateau", beyond) == ("power", "power")
    assert en.verdict("power", beyond) == ("power", "power")
    assert en.verdict("plateau", None) == ("plateau", None)


def test_window_follows_the_paper_rule():
    u = grid(hi=100.0)
    c = np.exp(-u / 20)
    i0, j, ext = en.window(u, c, c - 1e-3)
    assert c[i0] < 0.5 and c[i0 - 1] >= 0.5  # starts where C falls below TAIL_START
    assert j - i0 + 1 >= en.MIN_WIN


# ------------------------------------------------------------------------------------------------------------------ the frozen numbers
@pytest.fixture(scope="module")
def res():
    return json.loads(en.OUT.read_text())


@pytest.fixture(scope="module")
def legs():
    return json.loads(en.LEGS.read_text())["groups"]


@needs_data
def test_params_and_rows(res):
    p = res["params"]
    assert p["level"] == 0.95 and p["n_boot"] == 1000 and p["departure"] == "dep3km" and "relief80" in p["population"]
    assert set(res["rows"]) == {f"{t}/{c}" for t in en.TERRAINS for c in en.CLASSES}


@needs_data
def test_I_last_is_the_trapezoid_of_the_stored_C_and_the_band_brackets_it(res, legs):
    for key, r in res["rows"].items():
        cur = legs[key]["decomp_flight"]["curves"]["C_all"]
        u = np.r_[0, np.array(legs[key]["decomp_flight"]["u_m"]) / 1e3]
        c = np.r_[1.0, cur["value"]]
        assert r["I_last_km"] == pytest.approx(np.trapezoid(c, u), rel=1e-9)
        assert r["u_last_km"] == pytest.approx(u[-1])
        lo, hi = r["I_last_band_km"]
        assert lo <= r["I_last_km"] <= hi
        assert r["n_flights"] == legs[key]["n_flights"]


@needs_data
def test_lobe_rows_are_the_ones_whose_band_goes_below_zero(res, legs):
    for key, r in res["rows"].items():
        hi = np.array(legs[key]["decomp_flight"]["curves"]["C_all"]["band"][1], float)
        assert r["lobe"] == bool((hi < 0).any())
        if r["lobe"]:
            lb = r["lobe_block"]
            assert r["regime"].startswith("confined")
            assert lb["u_I_crosses_0_km"] is not None and 0 < lb["u_I_crosses_0_km"] < r["u_last_km"]
            assert lb["I_last_km"] < lb["I_max_km"] and lb["C_last"] < 0  # still falling at the last lag
            assert lb["rms_radius_at_I_zero_km"] > 0
        else:
            assert "predictions" in r
    # open flights keep a positive memory in every terrain; returned and between flights have the lobe
    for t in en.TERRAINS:
        assert not res["rows"][f"{t}/open"]["lobe"]
        assert res["rows"][f"{t}/returned"]["lobe"] and res["rows"][f"{t}/between"]["lobe"]


@needs_data
def test_choice_regime_and_alpha_inf_follow_the_fitted_forms(res):
    for key, r in res["rows"].items():
        if r["lobe"]:
            continue
        f = r["forms"]
        adj = {k: v["rms_adj"] for k, v in f.items() if v}
        assert r["chosen"] == min(adj, key=adj.get)
        srt = sorted(adj.values())
        assert r["undecided"] == ((srt[1] - srt[0]) / srt[1] < en.TIE)
        for name, p in r["predictions"].items():
            if name == "exp":
                assert p["alpha_inf"] == 0.5 and p["regime"] == "diffusive" and p["param"] == f["exp"]["ell"]
                assert p["D_route_km"] == p["I_inf_km"] > 0
                assert p["D_time_m2_s"] == pytest.approx(p["D_route_km"] * 1e3 * res["terrains"][key.split("/")[0]]["speed_ms"])
            if name == "power":
                assert p["param"] == f["power"]["beta"]
                assert p["alpha_inf"] == pytest.approx(1 - p["param"] / 2 if p["param"] < 1 else 0.5)
            if name == "plateau":
                assert p["alpha_inf"] == 1.0 and p["D_route_km"] is None and 0 <= p["param"] < 1
            assert p["param_band"][0] - 1e-9 <= p["param"] <= p["param_band"][1] + 1e-9
            lo, hi = p["alpha_inf_band"]
            assert lo - 1e-9 <= p["alpha_inf"] <= hi + 1e-9
        assert r["verdict"] in r["predictions"]
        if r["beyond_window"] is None:
            assert r["verdict"] == r["chosen"]
        elif r["verdict"] != r["chosen"]:
            assert r["beyond_window"][r["chosen"]]["inside_band_share"] < 0.5 and r["verdict"] == r["chosen_beyond"]


@needs_data
def test_the_exponential_fit_never_gives_I_below_the_measured_I_by_construction(res):
    """For every diffusive form I_inf is the I at the end of the window plus the integral of the tail, so it is not below the I at the end of the window."""
    for key, r in res["rows"].items():
        if r["lobe"]:
            continue
        p = r["predictions"]["exp"]
        assert p["I_inf_km"] > 0
        assert p["I_extrapolated_at_last_lag_km"] <= p["I_inf_km"] + 1e-9


@needs_data
def test_the_paper_fit_of_the_summary_memory_is_reproduced_for_all_flights(res):
    """The summary memory (route C of the terrain, finer grid) and C_all of decomp_flight are two estimators of one curve: beta of the lowland power fit agrees."""
    s = res["terrains"]["lowland"]["paper_summary_all"]
    assert res["rows"]["lowland/all"]["forms"]["power"]["beta"] == pytest.approx(s["beta"], abs=0.02)


@needs_data
def test_terrain_context_is_the_regime_map(res):
    reg = json.loads(en.REGIME.read_text())["crossovers"]
    for t in en.TERRAINS:
        assert res["terrains"][t]["turnback_spacing_km"] == reg[t]["spacing_km"]
        assert res["terrains"][t]["speed_ms"] == reg[t]["speed_ms"]


@needs_data
def test_selection_zone_start_is_the_first_lag_below_half_of_the_flights_at_1_km(res, legs):
    for key, r in res["rows"].items():
        d = legs[key]["decomp_flight"]
        fl, u = np.array(d["flights"], float), np.array(d["u_m"]) / 1e3
        assert r["flights_at_first_lag"] == fl[0]
        k = np.flatnonzero(fl < 0.5 * fl[0])
        assert r["selection_start_km"] == (u[k[0]] if len(k) else None)
        if r["selection_start_km"] is not None:
            assert fl[u < r["selection_start_km"]].min() >= 0.5 * fl[0]


@needs_data
def test_lambda_is_the_turn_back_spacing_of_open_flights(res):
    for t in en.TERRAINS:
        assert res["terrains"][t]["lambda_km"] == res["terrains"][t]["turnback_spacing_km"] > 0
