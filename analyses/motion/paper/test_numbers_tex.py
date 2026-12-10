"""Tests of numbers_tex.py: the formatting, the names, and the macros of story/motion_numbers.tex against the JSONs of out/freeze/ (skipped when the freeze is not there)."""

import json
import re

import pytest

from analyses.motion.paper import numbers_tex as nt

FREEZE_THERE = (nt.SRC / "relief80dep_summary.json").exists() and (nt.SRC / "relief80dep_comeback_v2.json").exists()
needs_freeze = pytest.mark.skipif(not FREEZE_THERE, reason="out/freeze/ not built (run_freeze.sh)")


def test_names_spell_digits_and_drop_everything_else():
    assert nt.words(60) == "SixZero" and nt.words(9350) == "NineThreeFiveZero" and nt.words("high mountains/2") == "highmountainsTwo"
    assert nt.name("Alpha", "Flight", 9350, "HM") == "AlphaFlightNineThreeFiveZeroHM"


def test_format_rounds_and_signs():
    assert nt.fmt(0.97546, 3) == "0.975" and nt.fmt(-0.2812, 2) == "\\ensuremath{-0.28}" and nt.fmt(-0.0004, 2) == "0.00" and nt.fmt(89.4, 0) == "89"


def test_put_scales_and_adds_band_macros_and_skips_missing():
    nt.MACROS.clear()
    nt.put("X", 0.894, 0, "k", [0.88, 0.9], scale=100)
    nt.put("Y", None, 0, "k")
    nt.put("Z", float("nan"), 0, "k")
    assert sorted(nt.MACROS) == ["X", "XHi", "XLo"]
    assert nt.MACROS["X"]["value"] == pytest.approx(89.4) and nt.MACROS["XLo"]["value"] == pytest.approx(88.0)
    nt.MACROS.clear()


@pytest.fixture(scope="module")
def built():
    return dict(nt.build())


@needs_freeze
def test_every_name_is_letters_unique_and_commented_and_bands_bracket_values(built):
    assert len(built) > 500
    for k, m in built.items():
        assert re.fullmatch(r"[A-Za-z]+", k), k
        assert m["key"]
    for k in built:
        if k.endswith("Lo") and k[:-2] in built and k[:-2] + "Hi" in built:
            v, lo, hi = built[k[:-2]]["value"], built[k]["value"], built[k[:-2] + "Hi"]["value"]
            assert lo <= v + 1e-9 and v <= hi + 1e-9, (k, lo, v, hi)


@needs_freeze
def test_the_tex_file_is_the_rendering_of_the_jsons(built):
    assert nt.OUT_TEX.exists() and nt.OUT_TEX.read_text() == nt.render()


@needs_freeze
def test_macros_equal_the_json_values(built):
    L = lambda f: json.loads((nt.SRC / f).read_text())
    S, O, W, A, F, V2, R = (L(f) for f in ("relief80dep_summary.json", "relief80dep_opening.json", "relief80_wind.json", "relief80_wind_air.json", "relief80_fpt_rho.json",
                                           "relief80dep_comeback_v2.json", "regime_map.json"))
    a = S["terrains"]["high"]["alpha"]["at"]["flight"]["9350"]
    assert built["AlphaFlightNineThreeFiveZeroHM"]["value"] == a["value"] and built["AlphaFlightNineThreeFiveZeroHMLo"]["value"] == a["band"][0] and built["AlphaFlightNineThreeFiveZeroHMHi"]["value"] == a["band"][1]
    assert built["NFlightsAll"]["value"] == sum(S["populations"][k]["flights"] for k in ("lowland", "low", "high"))
    c = O["counts"]["by_terrain"]["high mountains"]
    assert built["ShareOpenHM"]["value"] == pytest.approx(100 * c["open"] / c["all"])
    assert built["ShareComeHomeHM"]["value"] == pytest.approx(100 * (c["returned"] + c["between"]) / c["all"])
    r = O["rate_per_100km"]["high mountains/open"]
    assert (built["RateTbOpenHM"]["value"], built["RateTbOpenHMLo"]["value"], built["RateTbOpenHMHi"]["value"]) == (r["per_100km"], r["band90"][0], r["band90"][1])
    t = S["terrains"]["lowland"]["terms"]["at"]
    assert built["TermBreaksPlusFactNineThreeFiveZeroLL"]["value"] == pytest.approx(t["breaks"]["9350"]["value"] + t["composition"]["9350"]["value"])
    assert built["GlidesPerHourLL"]["value"] == S["terrains"]["lowland"]["clock"]["quantities"]["rate_glide"]["value"]
    q = A["ratios_vs_lowland"]["HM"]["open"]["40-80km"]["at_HM_wind"]["a_rate_per_100km"]
    assert (built["WindAirRatioHM"]["value"], built["WindAirRatioHMLo"]["value"], built["WindAirRatioHMHi"]["value"]) == (q["value"], q["band"][0], q["band"][1])
    q = A["ratios_vs_lowland"]["HM"]["open"]["40-80km"]["per_class"]["0-2"]["g_rate_per_100km"]  # one cohort for the wind section: the ground route after departure, 40-80 km
    assert built["WindRatioCalmHM"]["value"] == q["value"] and built["WindRatioCalmHMHi"]["value"] == q["band"][1]
    assert built["WindGroundCalmLL"]["value"] == A["cells"]["LL"]["open"]["40-80km"]["0-2"]["g_rate_per_100km"]["value"] == built["WindGCalmLL"]["value"]
    p = F["cells"]["lowland/open"]["plateau"]["50"]
    assert built["ReachShareFiveZeroKmOpenLL"]["value"] == p["value"] and built["ReachShareFiveZeroKmOpenLLLo"]["value"] == p["band"][0]
    th = V2["thermal"]["high mountains/alps"]["matched"]["own500"]
    assert built["ThermalOwnAlps"]["value"] == pytest.approx(100 * th[0]) and built["ThermalOwnAlpsHi"]["value"] == pytest.approx(100 * th[1][1])
    assert built["HalfCrossMinRetHM"]["value"] == pytest.approx(R["rows"]["high mountains/returned"]["half_edge_s"] / 60)
    g = O["legs"]["groups"]
    h, l = g["high mountains/open"]["decomp_flight"]["at_km"], g["lowland/open"]["decomp_flight"]["at_km"]
    gap = l["C_all"]["10"]["value"] - h["C_all"]["10"]["value"]
    assert 0 < built["GapClosedByC"]["value"] / 100 < 1 and built["GapClosedByC"]["value"] > built["GapClosedByP"]["value"] > 0
    assert gap > 0


@needs_freeze
def test_the_freeze_bands_are_the_95_percent_pigeonhole_ones():
    S = json.loads((nt.SRC / "relief80dep_summary.json").read_text())
    O = json.loads((nt.SRC / "relief80dep_opening.json").read_text())
    assert O["params"]["n_boot"] == 1000
    # the percentile band of the pigeonhole bootstrap brackets the point estimate of every alpha* of the flight
    for s in ("lowland", "low", "high"):
        q = S["terrains"][s]["alpha"]["series"]["flight"]
        assert all(lo <= v <= hi for v, lo, hi in zip(q["value"], q["band"][0], q["band"][1]) if v is not None and lo is not None)


@needs_freeze
def test_radius_macros_equal_the_json(built):
    R = json.loads((nt.SRC / "relief80_departure_radius.json").read_text())
    e = R["radii"]["5"]["high mountains/open"]
    assert built["RadAlphaNineThreeFiveZeroFiveKmOpenHM"]["value"] == e["alpha_9350"]["value"]
    assert built["RadAlphaNineThreeFiveZeroFiveKmOpenHMHi"]["value"] == e["alpha_9350"]["band"][1]
    assert built["RadRateTbOneZeroKmOpenLM"]["value"] == R["radii"]["10"]["low mountains/open"]["turnbacks_per_100km"]["per_100km"]
    assert built["RadTbRatioOneZeroKmOpenHMOverLL"]["value"] == R["tb_terrain_ratios"]["10"]["open"]["HM_over_LL"]


@needs_freeze
def test_round2_macros_equal_their_sources(built):
    L = lambda f: json.loads((nt.SRC / f).read_text())
    S, W, F, Sel = L("relief80dep_summary.json"), L("relief80_wind.json"), L("relief80_fpt_rho.json"), L("relief80dep_selection.json")
    hm = S["terrains"]["high"]
    lags, alpha, split = hm["alpha"]["lags"], hm["alpha"]["series"]["flight"]["value"], hm["terms"]["series"]["flight"]["value"]
    last = built["LastLagLnDefinedHM"]["value"]  # the last lag with alpha* > 0 and a finite split: alpha* is positive there and negative at the next lags
    i = lags.index(last)
    assert alpha[i] > 0 and split[i] is not None and alpha[i + 1] < 0 and 1.3e4 < last < 1.5e4
    comp = hm["terms"]["series"]["composition"]["value"]
    f = built["FactLargeFromHM"]["value"]
    assert comp[lags.index(f)] < -nt.FACT_LARGE and all(c is None or c >= -nt.FACT_LARGE for l, c in zip(lags, comp) if 1230 < l < f) and 1.0e4 < f < 1.2e4
    o = Sel["alpha"]["lowland/returned"]["cut"]["outward"]["3000"]
    assert o["lag"] == 2760 and built["AlphaOutwardRetTwoSevenSixZeroLL"]["value"] == o["value"] and built["AlphaOutwardRetTwoSevenSixZeroLLHi"]["value"] == o["band"][1]
    assert [round(built[f"AlphaOutwardRetTwoSevenSixZero{t}"]["value"], 2) for t in ("LL", "LM", "HM")] == [0.82, 0.85, 0.87]
    assert built["AlphaSelWholeOpenTwoSevenSixZeroHM"]["value"] == Sel["alpha"]["high mountains/open"]["cut"]["whole"]["3000"]["value"]
    assert built["WindAirspeedHM"]["value"] == W["air_frame"]["terrains"]["HM"]["covered"]["median_speed_air_ms"] and (round(built["WindAirspeedHM"]["value"], 1), round(built["WindAirspeedLL"]["value"], 1)) == (9.6, 9.8)
    c = nt.J("relief80_wind_air.json")["coverage"]["HM"]["open"]
    assert built["WindCoverageOpenHM"]["value"] == pytest.approx(100 * c["share"]) and min(built[f"WindCoverageOpen{t}"]["value"] for t in ("LL", "LM", "HM")) > 97
    t = nt.JL("relief80_turns.json")["angle"]
    assert built["MedianTbAngleUncutHM"]["value"] == pytest.approx(t["high mountains"]["median_deg"]) and (round(built["MedianTbAngleUncutLL"]["value"]), round(built["MedianTbAngleUncutHM"]["value"])) == (164, 173)
    for tt, name, end in (("LL", "lowland", 30), ("LM", "low mountains", 50), ("HM", "high mountains", 150)):
        c = F["cells"][f"{name}/returned"]
        assert built[f"ReachEndKmRet{tt}"]["value"] == end and c["n_reach"][str(end)] >= F["min_reach"] and all(n < F["min_reach"] for r, n in c["n_reach"].items() if int(r) > end)


@needs_freeze
def test_wind_cohort_is_the_ground_route_after_departure():
    """The calm-lowland open rate is 1.01 (cohort = ground route after departure 40-80 km, relief80_wind_air.json) and 1.15 in relief80_wind.json (cohort = whole-route length, uncut): the wind macros take the first."""
    A = json.loads((nt.SRC / "relief80_wind_air.json").read_text())
    W = json.loads((nt.SRC / "relief80_wind.json").read_text())
    assert "length of the ground route after departure" in A["definition"]
    a, w = A["cells"]["LL"]["open"]["40-80km"]["0-2"], W["cells"]["LL"]["open"]["40-80km"]["0"]
    assert round(a["g_rate_per_100km"]["value"], 2) == 1.01 and round(w["rate_per_100km"]["value"], 2) == 1.15 and a["flights"] < w["flights"]
