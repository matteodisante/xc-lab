"""Tests of numbers_tex.py: the formatting, the names, and the macros of story/motion/motion_numbers.tex against the JSONs of out/freeze/ (skipped when the freeze is not there)."""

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


def _band(built, nm):
    return built[nm]["value"], built[nm + "Lo"]["value"], built[nm + "Hi"]["value"]


@needs_freeze
def test_endless_macros_equal_the_json(built):
    E = nt.J("relief80dep_endless.json")
    for t, tt in nt.TERR.items():
        for k, K in nt.CLS.items():
            r = E["rows"][f"{t}/{k}"]
            assert _band(built, f"EndlessILastKm{K}{tt}") == (r["I_last_km"], *r["I_last_band_km"])
            assert built[f"EndlessULastKm{K}{tt}"]["value"] == r["u_last_km"] and built[f"EndlessSelStartKm{K}{tt}"]["value"] == r["selection_start_km"]
            # u* and R exist exactly for the classes with a negative lobe
            assert (f"EndlessUStarKm{K}{tt}" in built) == r["lobe"] == (f"EndlessRStarKm{K}{tt}" in built)
            if r["lobe"]:
                assert built[f"EndlessUStarKm{K}{tt}"]["value"] == r["lobe_block"]["u_I_crosses_0_km"] and built[f"EndlessRStarKm{K}{tt}"]["value"] == r["lobe_block"]["rms_radius_at_I_zero_km"]
        assert built[f"EndlessLambdaKm{tt}"]["value"] == E["terrains"][t]["lambda_km"]
    # the open classes have no lobe, the returned and between classes of every terrain have one; I stays positive on open flights
    assert not any(f"EndlessUStarKmOpen{tt}" in built for tt in nt.TERR.values()) and all(f"EndlessUStarKmRet{tt}" in built for tt in nt.TERR.values())
    assert all(built[f"EndlessILastKmOpen{tt}"]["value"] > 0 for tt in nt.TERR.values())


@needs_freeze
def test_leg_correlation_macros_equal_the_json(built):
    L = nt.J("relief80dep_leg_correlation.json")["cells"]
    for t, tt in nt.TERR.items():
        for k, K in nt.CLS.items():
            c = L[f"{t}/{k}"]
            q = c["pairs"]["complete"]["spearman"]
            assert _band(built, f"LegCorrLagOne{K}{tt}") == (q["value"], *q["band"])
            assert built[f"NLegCorrPairs{K}{tt}"]["value"] == c["pairs"]["complete"]["n_pairs"]
            assert built[f"LegCorrOutBack{K}{tt}"]["value"] == c["pairs"]["out_back"]["spearman"]["value"]  # complete legs, not out_back_cens
            assert (f"LegCorrLagTwo{K}{tt}" in built) == ("lag2" in c["pairs"])
            if "lag2" in c["pairs"]:
                assert built[f"LegCorrLagTwo{K}{tt}"]["value"] == c["pairs"]["lag2"]["spearman"]["value"]
                q2 = c["pairs"]["lag2"]["pearson"]
                assert _band(built, f"LegCorrPearsonLagTwo{K}{tt}") == (q2["value"], *q2["band"])
            assert built[f"LegRevMeanCos{K}{tt}"]["value"] == c["reversal"]["mean_cos"]["value"] and built[f"LegCV{K}{tt}"]["value"] == c["legs"]["cv_L"]["value"]
            R = c["reversal"]
            assert R["hist_edges_deg"][-2:] == [170.0, 180.0] and built[f"LegRevShareNear{K}{tt}"]["value"] == pytest.approx(100 * R["hist_share"][-1])
            assert built[f"LegRevShareNear{K}{tt}Hi"]["value"] == pytest.approx(100 * R["hist_band"][1][-1])
            assert built[f"LegIInfIndep{K}{tt}"]["value"] == c["prediction"]["I_inf_2d_km"]["value"] and built[f"LegIAxisIndep{K}{tt}"]["value"] == c["prediction"]["I_axis_km"]["value"]
    assert built["LegRevMeanCosOpenHM"]["value"] < -0.85  # reversals are nearly full


@needs_freeze
def test_between_check_and_rho_by_label_macros(built):
    B = nt.J("relief80dep_between_check.json")["by_terrain"]
    for t, tt in nt.TERR.items():
        S_ = B[t]["stats"]
        assert _band(built, f"ShareBtwLandThreeKm{tt}") == pytest.approx((100 * S_["between_lt3"]["value"], 100 * S_["between_lt3"]["band"][0], 100 * S_["between_lt3"]["band"][1]))
        assert built[f"DmaxBtwLandThreeMedianKm{tt}"]["value"] == S_["dmax_between_lt3_median_km"]["value"]
        assert built[f"NBtwLandThreeKm{tt}"]["value"] == B[t]["n_between_lt3"] == round(B[t]["n_between"] * S_["between_lt3"]["value"])
        for src, R_ in (("paper", "Paper"), ("alt", "Abs")):
            sh = [built[f"ShareRule{R_}{K}{tt}"]["value"] for K in ("Ret", "Btw", "Open")]
            assert sum(sh) == pytest.approx(100) and sh[2] == pytest.approx(100 * S_[f"{src}/open"]["value"])  # the three class shares add to 100
    # the rho of the label agrees with the opening classes: the band macros complete the existing CfdClosedNotRet / CfdOpenNotOpen
    R = nt.J("relief80dep_rho_by_label.json")["terrains"]
    for t, tt in nt.TERR.items():
        for key, N in (("closed_not_returned", "CfdClosedNotRet"), ("open_not_open", "CfdOpenNotOpen")):
            assert built[f"{N}{tt}"]["value"] == pytest.approx(100 * R[t][key]["value"])
            assert _band(built, f"{N}{tt}")[1:] == pytest.approx((100 * R[t][key]["band"][0], 100 * R[t][key]["band"][1]))


@needs_freeze
def test_main_figures_macros_and_the_ones_that_already_exist(built):
    M = nt.J("main_figures.json")
    for t, tt in nt.TERR.items():
        for ph, P in (("search", "Search"), ("break", "Break"), ("glide", "Glide"), ("climb", "Climb")):
            v, lo, hi = M["clock_main"][f"share_{ph}"][t]
            assert _band(built, f"Share{P}{tt}") == pytest.approx((100 * v, 100 * lo, 100 * hi))
        assert built[f"ShareGlide{tt}"]["value"] + built[f"ShareSearch{tt}"]["value"] + built[f"ShareClimb{tt}"]["value"] == pytest.approx(100)
        assert built[f"ShareBreak{tt}"]["value"] == pytest.approx(built[f"ShareSearch{tt}"]["value"] + built[f"ShareClimb{tt}"]["value"])
        for k, K in (("open", "Open"), ("between", "Btw"), ("returned", "Ret")):
            assert built[f"LegShortOverExp{K}{tt}"]["value"] == M["clock_main"]["leg_short_over_exp"][t][k]
        assert _band(built, f"FigCOneRealTenKm{tt}") == tuple(M["memory_split"]["C1_real_10km"][t])
        assert built[f"BelowHalfFigLagRet{tt}"]["value"] == M["below_half"][t]["returned_cross_half_s"]
        # figure numbers that are macros already, from other sources: the values agree
        tb = M["turnback_rates"][t]
        for k, K in (("open", "Open"), ("between", "Btw"), ("returned", "Ret")):
            assert built[f"RateTb{K}{tt}"]["value"] == tb[k][0]
            a9 = M["below_half"][t][f"{k}_9350"]  # None where the class has no alpha* at 9350 s (lowland between)
            assert (a9 is None) == (f"Alpha{K}NineThreeFiveZero{tt}" not in built) and (a9 is None or built[f"Alpha{K}NineThreeFiveZero{tt}"]["value"] == a9[0])
        assert built[f"PZeroOpenTenKm{tt}"]["value"] == pytest.approx(100 * M["memory_split"]["p0_open_10km"][t][0])
        assert built[f"CZeroAllTenKm{tt}"]["value"] == M["memory_split"]["C0_all_10km"][t][0]
        assert built[f"DurEllExpGlide{tt}"]["value"] == M["clock_main"]["ell_glide_s"][t]
        for ph, P in (("glide", "Glide"), ("search", "Search"), ("climb", "Climb"), ("break", "Break")):  # censored MLE exponential and Lomax of the durations
            c = M["clock_main"]["dur_mle"][t][ph]
            assert built[f"DurExpThetaMle{P}{tt}"]["value"] == c["exp_theta_s"][0]
            mu = built[f"DurLomaxMu{P}{tt}"]["value"]
            assert (mu == r"$\infty$") if c["lomax_at_limit"] else (mu == c["lomax_mu"][0] and c["lomax_mu"][0] > 2)
        for k, K in (("open", "Open"), ("returned", "Ret")):
            if "50" in M["fpt_times"][t][k]:
                assert built[f"ReachMedianHFiveZeroKm{K}{tt}"]["value"] == M["fpt_times"][t][k]["50"][0]
    ds = M["clock_main"]["dur_mle_summary"]
    mm = ds["lomax_mu_min"]
    assert _band(built, "DurLomaxMuMin") == (mm["value"], mm["lo"], mm["hi"]) and mm["value"] > 2
    assert built["DurLomaxMuMinTerrain"]["value"] == mm["terrain"] and built["DurLomaxMuMinPhase"]["value"] == {"glide": "glides", "search": "searches", "climb": "climbs", "break": "breaks"}[mm["phase"]]
    assert built["NDurLomaxAtLimit"]["value"] == ds["n_lomax_at_limit"] and built["NDurCells"]["value"] == ds["n_cells"] == 12
    assert sum(built[f"DurLomaxMu{P}{tt}"]["value"] == r"$\infty$" for P in ("Glide", "Search", "Climb", "Break") for tt in nt.TERR.values()) == ds["n_lomax_at_limit"]
    for r, rr in (("Alps", "Alps"), ("Pyrenees", "Pyr")):
        for lag in ("1000", "9350"):
            assert built[nt.name("AlphaFlight", lag, rr)]["value"] == M["alps_pyrenees"][r][lag][0]
    C = M["comeback_matrix"]
    assert built["CrossTenDataAllAlps"]["value"] == C["C_alps_data"]["10_10"] and built["CrossTenNullAllAlps"]["value"] == C["C_alps_null"]["10_10"]
    assert built["CrossTenMirrorAlps"]["value"] == C["C_mirror"]["10_10"] and built["CrossTenCorridorAlps"]["value"] == C["C_corridor"]["10_10"]
    assert _band(built, "DiagMinusOffDataAlps") == tuple(C["D"]["alps_data"]) and built["DiagMinusOffNullAlps"]["value"] == C["D"]["alps_null"][0]
    assert built["SynthDMirror"]["value"] == C["D"]["mirror"][0] and built["SynthDCorridor"]["value"] == C["D"]["corridor"][0]
    for rg, cc in (("lowland", "LL"), ("low mountains", "LM"), ("Alps", "Alps"), ("Pyrenees", "Pyr")):
        e = C["excess_slices"][rg]
        assert e["n_turnbacks"] == built[f"NReturnTbAll{cc}"]["value"]
        for i, sname in enumerate(("ZeroFive", "FiveTen", "TenFifteen", "FifteenTwenty")):
            assert _band(built, f"RetraceSlice{sname}{cc}") == (e["value"][i], e["lo"][i], e["hi"][i])


@needs_freeze
def test_pooled_vs_chained_macros(built):
    P = nt.J("relief80dep_pooled_vs_chained.json")
    for tt, s in nt.SUMMARY_KEY.items():
        a = P[s]["at_lag"]["9350"]
        assert _band(built, f"AlphaChainedNineThreeFiveZero{tt}") == (a["chained"][0], *a["chained"][1])
        assert _band(built, f"AlphaPooledNineThreeFiveZero{tt}") == (a["pooled"][0], *a["pooled"][1])
        assert built[f"AlphaPooledMinusChainedNineThreeFiveZero{tt}"]["value"] == pytest.approx(built[f"AlphaPooledNineThreeFiveZero{tt}"]["value"] - built[f"AlphaChainedNineThreeFiveZero{tt}"]["value"])
        # the chained curve of the file is the alpha* of the flight of the summary
        assert built[f"AlphaChainedNineThreeFiveZero{tt}"]["value"] == pytest.approx(built[f"AlphaFlightNineThreeFiveZero{tt}"]["value"])
        lag = built[f"PooledAgreeMaxLag{tt}"]["value"]
        d = {l: abs(p - c) for l, c, p in zip(P[s]["lags"], P[s]["chained"]["value"], P[s]["pooled"]["value"]) if c is not None and p is not None}
        assert all(v <= 0.05 for l, v in d.items() if l <= lag) and min(v for l, v in d.items() if l > lag) > 0.05 or max(d) == lag
        assert built[f"PooledMaxDiff{tt}"]["value"] == P[s]["max_abs_diff"]["value"] and built[f"PooledMaxDiffLag{tt}"]["value"] == P[s]["max_abs_diff"]["lag_s"]


@needs_freeze
def test_si_macros_equal_the_json(built):
    S = nt.J("si_freeze.json")
    for tt, s in nt.SUMMARY_KEY.items():
        Z = S["zeta_terrain"][s]
        assert built[f"ZetaKsMax{tt}"]["value"] == Z["ks_three_lags"] >= built[f"ZetaKsPair{tt}"]["value"] == Z["ks_300_3600"]  # the three-lag maximum contains the pair
        assert _band(built, f"ZetaFlatnessThreeTwoZero{tt}") == (Z["flatness_320s"][0], *Z["flatness_320s"][1])
        c = S["memory_terrain_cohort"][s]
        assert built[f"NCohortTerrain{tt}"]["value"] == c["flights"] and _band(built, f"CohortTerrainCTwoZeroKm{tt}") == (c["C_20km"][0], *c["C_20km"][1])
        k = nt.SUMMARY_KEY_LONG[s]
        d = S["detector_null"][k]
        assert built[f"DetCOneDiffTenKm{tt}"]["value"] == d["C1_diff_10km"][0]
        assert built[f"DetCOneDiffTenKm{tt}"]["value"] == pytest.approx(built[f"COneReal{'TenKm'}{tt}"]["value"] - built[f"COneNullTenKm{tt}"]["value"], abs=0.006)  # real - null of null_compare
        # the rates of glides, searches and climbs: the glide macro of the summary is the same number as the SI file's
        assert built[f"GlidesPerHour{tt}"]["value"] == S["clock_terrain"][s]["rate_glide"][0] and _band(built, f"GlidesPerHour{tt}")[1:] == tuple(S["clock_terrain"][s]["rate_glide"][1])
        assert built[f"SearchesPerHour{tt}"]["value"] == S["clock_terrain"][s]["rate_search"][0]
    for rg, rr in (("alps", "Alps"), ("pyrenees", "Pyr")):
        d = S["detector_null"][f"high mountains/{rg}"]["C1_real_10km"]
        assert _band(built, f"DetCOneRealTenKm{rr}") == (d[0], *d[1])
    for t, tt in nt.TERR.items():
        for k, K in (("open", "Open"), ("returned", "Ret")):
            a, r = S["memory_axial"][f"{t}/{k}"], S["range_growth"][f"{t}/{k}"]
            assert built[f"AxialCLegsTenKm{K}{tt}"]["value"] == a["C_legs_10km"][0] and built[f"AxialCTwoRouteTenKm{K}{tt}"]["value"] == a["C2_route_10km"][0]
            assert built[f"RangeDThreeHKm{K}{tt}"]["value"] == pytest.approx(r["D_tau_3h"][0] / 1e3) and built[f"RangeSlopeRPath{K}{tt}"]["value"] == r["slope_R_s"][0]
            assert built[f"RangeRThreeHKm{K}{tt}Hi"]["value"] == pytest.approx(r["R_tau_3h"][1][1] / 1e3)
        for k, K in (("open", "Open"), ("between", "Btw"), ("returned", "Ret")):
            o = S["turnback_outcome"][f"{t}/{k}"]
            sh = [built[f"ShareOutcome{O}{K}{tt}"]["value"] for O in ("Detour", "Return", "Other")]
            assert sh == pytest.approx([100 * o[x][0] for x in ("share_detour", "share_return", "share_other")]) and sum(sh) == pytest.approx(100)
    # the new between cells of the selection check (outward way of the between flights) and the old ones agree with si_freeze
    Sel = S["selection"]["alpha_2760"]
    assert built["AlphaOutwardBtwTwoSevenSixZeroLL"]["value"] == Sel["lowland/between"]["outward"][0] and built["AlphaSelWholeBtwTwoSevenSixZeroHM"]["value"] == Sel["high mountains/between"]["whole"][0]


@needs_freeze
def test_crest_macros_added_equal_the_json(built):
    C = nt.J("relief80dep_crests.json")
    q = C["share"]["open"]["at_250"]["within_real"]
    assert built["CrestShareOpenReal"]["value"] == pytest.approx(100 * q["value"]) and built["CrestShareOpenRealHi"]["value"] == pytest.approx(100 * q["band"][1])
    assert built["CrestCOpenOneKm"]["value"] == C["memory"]["open"]["at"]["1000"]["route"]["value"]
    u = C["memory"]["all"]["u_m"]
    i = u.index(21540.0)
    assert 21500 <= u[i] <= 21600 and all(abs(x - 21500) > abs(u[i] - 21500) for x in u if x != u[i])  # the grid point nearest to 21.5 km
    for grp, key, K in (("all", "route", "CRoute"), ("all", "paths", "CPaths"), ("open", "route", "COpen")):
        s = C["memory"][grp][key]
        assert _band(built, f"Crest{K}TwoOneFiveKm") == (s["value"][i], s["band"][0][i], s["band"][1][i])
    # the Crest macros wired before: the share and C at 1, 3 and 10 km of all flights, open C at 3 and 10 km
    for nm in ("CrestShareReal", "CrestShareNull", "CrestCRouteOneKm", "CrestCPathsTenKm", "CrestCOpenThreeKm", "CrestCOpenTenKm"):
        assert nm in built and nm + "Lo" in built


@needs_freeze
def test_judges_v7_macros_equal_the_json(built):
    """Judges v7: returned rates at matched length (item 3), the air spacing of open routes (item 10), the Alps / Pyrenees terms at 1000 s (item 18)."""
    A = nt.J("relief80_wind_air.json")
    for tt in ("LL", "LM", "HM"):
        q = A["returned_ground_rates"][tt]["40-80km"]["covered"]
        assert _band(built, f"RateTbRetMatched{tt}") == (q["value"], q["band"][0], q["band"][1])
        rates = [c["a_rate_per_100km"]["value"] for k, c in A["cells"][tt]["open"]["40-80km"].items() if k in ("0-2", "2-3", "3-4", ">4")]
        assert built[f"AirSpacingMinKm{tt}"]["value"] == pytest.approx(100 / max(rates)) and built[f"AirSpacingMaxKm{tt}"]["value"] == pytest.approx(100 / min(rates))
        assert built[f"AirSpacingMinKm{tt}"]["value"] <= built[f"AirSpacingMaxKm{tt}"]["value"]
    # lowland: about 60 km through the air, far below the ground spacing
    assert 40 < built["AirSpacingMinKmLL"]["value"] < built["AirSpacingMaxKmLL"]["value"] < 80 < built["EndlessLambdaKmLL"]["value"]
    R = nt.J("relief80dep_extra.json")["regions_terms"]
    for reg, rr in (("high/alps", "Alps"), ("high/pyrenees", "Pyr")):
        for k, K in (("topology", "TermTopology"), ("dynamics", "TermIntermittency")):
            q = R[reg]["cut"]["terms"][k]["1000"]
            assert _band(built, f"{K}OneZeroZeroZero{rr}") == (q["value"], q["band"][0], q["band"][1])
    # the Pyrenean route term lies above the Alpine one beyond the bands
    assert built["TermTopologyOneZeroZeroZeroPyrLo"]["value"] > built["TermTopologyOneZeroZeroZeroAlpsHi"]["value"]


@pytest.mark.skipif(not nt.AIR_LEGS.exists(), reason="model/out/freeze/air_legs.json not built")
@needs_freeze
def test_air_leg_macros_equal_the_json(built):
    """Legs of open flights through the air (model/out/freeze/air_legs.json): the numbers of the endless-flight paragraph."""
    A = json.loads(nt.AIR_LEGS.read_text())["cells"]
    for tt in ("LL", "LM", "HM"):
        for fr, F in (("a", "Air"), ("g", "Ground")):
            c = A[f"{tt}/open/all"][fr]
            q = c["rate_per_100km"]
            assert _band(built, f"AirLegRate{F}{tt}") == (q["value"], q["band"][0], q["band"][1])
            q = c["pairs"]["pairs"]["complete"]["spearman"]
            assert _band(built, f"AirLegSpearman{F}{tt}") == (q["value"], q["band"][0], q["band"][1])
            assert built[f"AirLegSEnd{F}{tt}"]["value"] == c["legs"]["S_end"]["value"]
            assert built[f"AirLegPowerShare{F}{tt}"]["value"] == pytest.approx(100 * c["legs"]["power_share_draws"])
        # through the air: more turn-backs, fewer legs reaching the end of the window, the exponential wins, successive legs anti-correlated
        assert built[f"AirLegRateAir{tt}"]["value"] > built[f"AirLegRateGround{tt}"]["value"]
        assert built[f"AirLegSEndAir{tt}"]["value"] < built[f"AirLegSEndGround{tt}"]["value"]
        assert built[f"AirLegPowerShareAir{tt}"]["value"] < 50
        assert built[f"AirLegSpearmanAir{tt}"]["value"] < 0
        if tt != "LM":  # three-factor bands: anti-correlated (band below 0) in lowland and high mountains; in low mountains the band reaches 0 (-0.13 [-0.31, 0.06]; pilot x day gave [-0.25, -0.01])
            assert built[f"AirLegSpearmanAir{tt}Hi"]["value"] < 0
        else:
            assert built[f"AirLegSpearmanAir{tt}Lo"]["value"] < 0 < built[f"AirLegSpearmanAir{tt}Hi"]["value"]


# ----------------------------------------------------------------------------------------------------------- deciding tests (judges v7)
DECIDING_THERE = all((nt.SRC / f"deciding_{k}.json").exists() for k in ("wind_scale", "detector_sens", "returned_duration", "takeoff_cluster", "crest_match"))
needs_deciding = pytest.mark.skipif(not DECIDING_THERE, reason="deciding_*.json not in out/freeze/")


@needs_deciding
def test_wind_scale_macros_equal_the_json(built):
    W = nt.J("deciding_wind_scale.json")["scales"]
    for s, S in nt.SCALES.items():
        for tt in ("LL", "LM", "HM"):
            q = W[s]["rate"][tt]["covered"]
            assert _band(built, f"WindScaleRate{S}{tt}") == (q["value"], q["band"][0], q["band"][1])
        q = W[s]["ratio"]["HM/LL"]["covered"]
        assert _band(built, f"WindScaleRatio{S}HM") == (q["value"], q["band"][0], q["band"][1])
    # the nominal scale is the frozen air rate; the pooled air ratio is above 1 at x0.8 and x1.0 (band above 1); at x1.2 the value is below 1 and the three-factor band (up to 1.06) reaches 1
    assert built["WindScaleRateNomLL"]["value"] == pytest.approx(1.7309685396388856)
    assert built["WindScaleRatioDownHMLo"]["value"] > 1 and built["WindScaleRatioNomHMLo"]["value"] > 1 and built["WindScaleRatioUpHM"]["value"] < 1 <= built["WindScaleRatioUpHMHi"]["value"] < 1.1


@needs_deciding
def test_detector_sensitivity_macros_equal_the_json(built):
    V = nt.J("deciding_detector_sens.json")["variants"]
    assert len(V) == 10
    for v in V.values():
        F = {"g": "Ground", "a": "Air"}[v["frame"]]
        tag = nt.name(F, "W", int(v["chord_m"]), "T", int(v["thr_deg"]))
        q = v["ratio"]["HM/LL"]["covered"]
        assert _band(built, f"DetSensRatio{tag}") == (q["value"], q["band"][0], q["band"][1])
        assert built[f"DetSensRateGroundWThreeZeroZeroZeroTOneTwoZeroHM"]["value"] > 0
    # the order LL < LM < HM holds in >= 99.8% of the draws of every variant; the air HM/LL bands stay above 1
    # (three-factor bands: the order holds in >= 95% of the draws of every variant, 95.3% at the weakest)
    assert built["DetSensOrderMin"]["value"] >= 95.0 and built["DetSensAirRatioBandMin"]["value"] > 1
    assert 1.4 < built["DetSensAirRatioMin"]["value"] <= built["DetSensAirRatioMax"]["value"] < 2.0


@needs_deciding
def test_returned_duration_macros_equal_the_json(built):
    R = nt.J("deciding_returned_duration.json")
    for c, C in (("2-3h", "TwoThree"), ("3-4h", "ThreeFour"), ("4-6h", "FourSix")):
        for tt in ("LL", "LM", "HM"):
            q = R["duration"][c][tt]["alpha_2760"]
            assert _band(built, f"RetDurAlpha{C}{tt}") == (q["value"], q["band"][0], q["band"][1])
    x = [R["treturn"][c][tt]["below_half_over_t_return"]["value"] for c in R["treturn"] for tt in ("LL", "LM", "HM")]
    assert built["RetCrossOverTReturnMin"]["value"] == min(x) and built["RetCrossOverTReturnMax"]["value"] == max(x)
    assert 0.6 < min(x) and max(x) < 1.0


@needs_deciding
def test_takeoff_cluster_macros_equal_the_json(built):
    T = nt.J("deciding_takeoff_cluster.json")
    h = T["alpha"]["headline_HM"]["site_day"]
    assert _band(built, "TakeoffSiteAlphaFlightHM") == (h["value"], h["band"][0], h["band"][1])
    assert built["NTakeoffSitesHM"]["value"] == h["sites_or_pilots"] and built["TakeoffWidthRatioHeadHM"]["value"] == h["width_ratio"]
    # wider bands, and the contrasts survive: HM flights below 1/2 at 2.6 h, air HM/LL above 1
    assert 1.0 < built["TakeoffWidthRatioMin"]["value"] < built["TakeoffWidthRatioMax"]["value"] == pytest.approx(h["width_ratio"])
    assert built["TakeoffSiteAlphaFlightHMHi"]["value"] < 0.5 and built["TakeoffSiteAirRatioHMLo"]["value"] > 1


@needs_deciding
def test_crest_match_macros_equal_the_json(built):
    D = nt.J("deciding_crest_match.json")
    a = D["a_crest_share"]["pilot_day_site"]["within"]
    for k, K in (("real", "Real"), ("null_rotated", "NullRot"), ("excess_over_rotated", "ExcessRot")):
        q = a[k]
        assert _band(built, f"CrestMatch{K}") == pytest.approx((100 * q["value"], 100 * q["band"][0], 100 * q["band"][1]))
    # (a) passes: excess over the in-place null >= 10 points, band above 0; (b) the two ranges' crest paths are not distinguishable at 3 km
    assert built["CrestMatchExcessRot"]["value"] >= 10 and built["CrestMatchExcessRotLo"]["value"] > 0
    assert built["CrestMatchPathsDiffThreeKmLo"]["value"] < 0 < built["CrestMatchPathsDiffThreeKmHi"]["value"]


@pytest.mark.skipif(not (nt.SRC / "deciding_wind_calibration.json").exists() or "calibrated" not in json.loads((nt.SRC / "relief80_wind_air.json").read_text()) if (nt.SRC / "relief80_wind_air.json").exists() else True,
                    reason="no calibrated air frame in out/freeze/")
def test_air_calibrated_macros_equal_the_json(built):
    C = nt.J("relief80_wind_air.json")["calibrated"]
    K = nt.J("deciding_wind_calibration.json")["cells"]["A_open_40-80km"]
    for tt, v in (("LL", 1.099), ("LM", 1.057), ("HM", 0.899)):
        assert built[f"AirCalK{tt}"]["value"] == pytest.approx(K[tt]["all"]["k_star"]["value"]) == pytest.approx(v, abs=0.002)
        assert C["k_star"][tt] == K[tt]["all"]["k_star"]["value"]  # the cache was built at the k* of the JSON that is there
        for s, S in (("calibrated", "Cal"), ("nominal", "Nom")):
            q = C["rate"][s][tt]["covered"]
            assert _band(built, f"Air{S}Rate{tt}") == (q["value"], q["band"][0], q["band"][1])
    for tt in ("LM", "HM"):
        for s, S in (("calibrated", "Cal"), ("nominal", "Nom")):
            r = C["ratios"][s][f"{tt}/LL"]
            assert _band(built, f"Air{S}Ratio{tt}") == (r["covered"]["value"], r["covered"]["band"][0], r["covered"]["band"][1])
            assert _band(built, f"Air{S}RatioStd{tt}") == (r["at_HM_wind"]["value"], r["at_HM_wind"]["band"][0], r["at_HM_wind"]["band"][1])
            # the covered ratio is the ratio of the two covered rates
            assert built[f"Air{S}Ratio{tt}"]["value"] == pytest.approx(built[f"Air{S}Rate{tt}"]["value"] / built[f"Air{S}RateLL"]["value"], rel=1e-9)


def _has_speed_to_fly():
    p = nt.SRC / "relief80_wind_air.json"
    return p.exists() and "speed_to_fly_scales" in json.loads(p.read_text()).get("calibrated", {})


@pytest.mark.skipif(not _has_speed_to_fly(), reason="no speed-to-fly keys in out/freeze/relief80_wind_air.json")
def test_air_speed_to_fly_macros_equal_the_json(built):
    C = nt.J("relief80_wind_air.json")["calibrated"]
    K = nt.J("deciding_wind_calibration.json")["cells"]["A_open_40-80km"]
    for tag, w, f in (("calibrated_f0.1", "One", 0.1), ("calibrated_f0.2", "Two", 0.2), ("calibrated_f0.3", "Three", 0.3), ("calibrated_f0.4", "Four", 0.4), ("calibrated_f0.5", "Five", 0.5)):
        assert C["speed_to_fly_scales"][tag]["f"] == f
        for tt in ("LL", "LM", "HM"):
            assert built[f"AirCalK{tt}F{w}"]["value"] == pytest.approx(K[tt]["all"]["k_star"]["value"] * (1 + f), abs=6e-4)  # three decimals
            assert C["speed_to_fly_scales"][tag]["scales"][tt] == pytest.approx(K[tt]["all"]["k_star"]["value"] * (1 + f))
            q = C["rate"][tag][tt]["covered"]
            assert _band(built, f"AirCalRate{tt}F{w}") == (q["value"], q["band"][0], q["band"][1])
        for tt in ("LM", "HM"):
            r = C["ratios"][tag][f"{tt}/LL"]
            assert _band(built, f"AirCalRatio{tt}F{w}") == (r["covered"]["value"], r["covered"]["band"][0], r["covered"]["band"][1])
            assert _band(built, f"AirCalRatioStd{tt}F{w}") == (r["at_HM_wind"]["value"], r["at_HM_wind"]["band"][0], r["at_HM_wind"]["band"][1])
            assert built[f"AirCalRatio{tt}F{w}"]["value"] == pytest.approx(built[f"AirCalRate{tt}F{w}"]["value"] / built[f"AirCalRateLLF{w}"]["value"], rel=1e-9)


def _has_exclusion():
    p = nt.SRC / "relief80dep_thermals.json"
    return p.exists() and "exclusion" in json.loads(p.read_text())


def test_zone_names_are_spelled_kilometres():
    assert nt.words_zone("2000") == "Two" and nt.words_zone("5000") == "Five" and nt.words_zone(2000.0) == "Two"


@pytest.mark.skipif(not _has_exclusion(), reason="no exclusion key in out/freeze/relief80dep_thermals.json")
def test_thermal_exclusion_macros_equal_the_json(built):
    T = nt.J("relief80dep_thermals.json")
    assert set(T["exclusion"]) == {"2000", "5000"}
    for z, suf in (("2000", "ExTwo"), ("5000", "ExFive")):
        for tt in ("LL", "LM", "HM", "All"):
            kind, key = ("terrain", "all" if tt == "All" else tt)
            e = T["exclusion"][z][kind][key]["matched"]
            assert built[f"ThermalReuseNTb{tt}{suf}"]["value"] == e["n_turnbacks"]
            for k, K in (("own500", "Data"), ("shift_own500", "CorridorNull"), ("null500", "Rotated"), ("same_day500", "SameDay"), ("shift_same_day500", "SameDayCorridorNull"),
                         ("other_day500", "OtherDay"), ("diff_own500_minus_shift_own500", "DataMinusCorridorNull"), ("diff_own500_minus_null500", "DataMinusRotated")):
                assert _band(built, f"ThermalReuse{K}{tt}{suf}") == pytest.approx((100 * e[k][0], 100 * e[k][1][0], 100 * e[k][1][1]), abs=0.06)
        for tt in ("LL", "LM", "HM"):  # a zone only removes climbs: fewer turn-backs have climbs on both sides, fewer climbs are counted
            e, e0 = T["exclusion"][z]["terrain"][tt]["all"], T["terrain"][tt]["all"]
            assert e["n_turnbacks"] <= e0["n_turnbacks"] and e["n_return_climbs"] <= e0["n_return_climbs"] and e["n_own_outward_climbs"] <= e0["n_own_outward_climbs"]
    assert T["exclusion"]["5000"]["terrain"]["HM"]["all"]["n_turnbacks"] <= T["exclusion"]["2000"]["terrain"]["HM"]["all"]["n_turnbacks"]


@pytest.mark.skipif(not (nt.SRC / "deciding_wind_calibration.json").exists() or "speed_to_fly_climb_sensitivity" not in json.loads((nt.SRC / "deciding_wind_calibration.json").read_text()),
                    reason="no speed_to_fly_climb_sensitivity in out/freeze/deciding_wind_calibration.json")
def test_speed_to_fly_f_macros_equal_the_json(built):
    D = nt.J("deciding_wind_calibration.json")
    S = D["speed_to_fly_climb_sensitivity"]
    for k, K in (("0.5", "ZeroFive"), ("1", "One"), ("1.5", "OneFive"), ("2", "Two")):
        assert built[f"SpeedToFlyFAt{K}"]["value"] == pytest.approx(S[f"climb_{k}"]) and built[f"SpeedToFlyFAt{K}"]["dec"] == 2
    assert built["SpeedToFlyFAtOne"]["value"] == pytest.approx(D["speed_to_fly"]["f"])  # the 1 m/s case is the f of the calibration
    assert [round(built[f"SpeedToFlyFAt{K}"]["value"], 2) for K in ("ZeroFive", "One", "OneFive", "Two")] == [0.47, 0.52, 0.39, 0.05]


@pytest.mark.skipif(not (nt.SRC / "relief80_wind_air.json").exists(), reason="no relief80_wind_air.json")
def test_air_over_ground_macros_equal_the_json(built):
    A = nt.J("relief80_wind_air.json")["cells"]
    for tt in ("LL", "LM", "HM"):
        for k, K in {"0-2": "Calm", "2-3": "Two", "3-4": "Three", ">4": "Four", "covered": "Cov"}.items():
            q = A[tt]["open"]["40-80km"][k]["route_length_air_over_ground"]
            assert _band(built, f"WindAirOverGround{K}{tt}") == (q["value"], q["band"][0], q["band"][1]) and built[f"WindAirOverGround{K}{tt}"]["dec"] == 2


@pytest.mark.skipif(not (nt.SRC / "relief80_wind_share.json").exists(), reason="no relief80_wind_share.json (run wind_share.py under XC_FREEZE=1)")
def test_wind_share_macros_equal_the_json(built):
    S = nt.J("relief80_wind_share.json")["terrains"]
    cn = {"0-2": "Calm", "2-3": "Two", "3-4": "Three", ">4": "Four"}
    for tt in ("LL", "LM", "HM"):
        m = S[tt]["median_wind"]
        assert _band(built, f"WindMedian{tt}") == (m["value"], m["band"][0], m["band"][1]) and built[f"WindMedian{tt}"]["dec"] == 1
        for k, K in cn.items():
            for blk, M in (("come_home", "WindShareComeHome"), ("returned", "WindShareRet"), ("class_share", "WindClassShare")):
                c = S[tt][blk][k]
                if c["value"] is None:  # a cell under 30 flights: no macro
                    assert f"{M}{K}{tt}" not in built
                else:
                    assert _band(built, f"{M}{K}{tt}") == pytest.approx((100 * c["value"], 100 * c["band"][0], 100 * c["band"][1])) and built[f"{M}{K}{tt}"]["dec"] == 0
