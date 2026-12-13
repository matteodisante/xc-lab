"""Tests of main_figures.py: the numbers of out/freeze/main_figures.json against the frozen sources (read again here with plain code) and, where the paper quotes them, against
the macros of story/motion/motion_numbers.tex. Skips when the JSON has not been made (run_freeze.sh main).

    MEMGUARD_OFF=1 uv run pytest analyses/motion/paper/test_main_figures.py
"""

import json
import re
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
SRC = HERE / "out" / "freeze"
MAIN = SRC / "main_figures.json"
TEX = HERE.parents[2] / "story" / "motion" / "motion_numbers.tex"
needs = pytest.mark.skipif(not MAIN.exists(), reason="out/freeze/main_figures.json missing (run_freeze.sh main)")


def J(name):
    return json.loads((SRC / name).read_text())


def M():
    return json.loads(MAIN.read_text())


def macro(name):
    """The value of \\newcommand{\\name}{value} in motion_numbers.tex as a float (\\ensuremath{-0.3} read as -0.3)."""
    m = re.search(r"\\newcommand\{\\" + name + r"\}\{(?:\\ensuremath\{)?(-?[0-9.]+)\}?\}", TEX.read_text())
    assert m, name
    return float(m.group(1))


def agree(x, macro_value, dec):
    return abs(x - macro_value) <= 0.5 * 10 ** (-dec) + 1e-12


# ---------------------------------------------------------------------------------------------------------------------------- turnback_rates
@needs
def test_turnback_rates_are_the_frozen_rates_and_the_paper_macros():
    T = M()["turnback_rates"]
    R = J("relief80dep_opening.json")["rate_per_100km"]
    for terr, short in (("lowland", "LL"), ("low mountains", "LM"), ("high mountains", "HM")):
        for cl, name in (("open", "Open"), ("returned", "Ret")):
            v, lo, hi = T[terr][cl]
            assert v == R[f"{terr}/{cl}"]["per_100km"] and lo < v < hi
            assert agree(v, macro(f"RateTb{name}{short}"), 2)
        assert all(T[terr][c][1] < T[terr][c][0] < T[terr][c][2] for c in ("open", "between", "returned"))
    # the opening class order of the text: open flights turn back least, and almost as often as returned ones in high mountains
    assert T["lowland"]["open"][0] < T["low mountains"]["open"][0] < T["high mountains"]["open"][0]
    assert T["high mountains"]["open"][0] > 0.8 * T["high mountains"]["returned"][0]


@needs
def test_relief_rates_hills_do_not_exceed_plains_among_open_flights():
    T = M()["turnback_rates"]["relief"]
    for grp, name in (("all", "All"), ("rho_open", "Open")):
        for rl, short in (("plains", "Plains"), ("hills", "Hills"), ("low mountains", "LowMtn"), ("high mountains", "HighMtn")):
            assert agree(T[grp][rl][0], macro(f"RateRelief{name}{short}"), 2), (grp, rl)
    # the claim of the text: hills no more than plains (the bands overlap) and the step at the mountains
    p, h, lm = T["rho_open"]["plains"], T["rho_open"]["hills"], T["rho_open"]["low mountains"]
    assert h[1] <= p[2] and p[1] <= h[2]
    assert lm[1] > max(p[2], h[2])


# ---------------------------------------------------------------------------------------------------------------------------- memory_split
@needs
def test_memory_split_numbers_are_the_paper_macros():
    S = M()["memory_split"]
    for terr, short in (("lowland", "LL"), ("low mountains", "LM"), ("high mountains", "HM")):
        assert agree(100 * S["p0_open_10km"][terr][0], macro(f"PZeroOpenTenKm{short}"), 0)
        assert agree(S["C0_open_10km"][terr][0], macro(f"CZeroOpenTenKm{short}"), 2)
        assert agree(100 * S["p0_all_10km"][terr][0], macro(f"PZeroAllTenKm{short}"), 0)
        assert agree(S["C0_all_10km"][terr][0], macro(f"CZeroAllTenKm{short}"), 2)
        for k, name in (("real", "COneReal"), ("null", "COneNull")):
            if short != "LL":  # the text quotes the mountains
                assert agree(S[f"C1_{k}_10km"][terr][0], macro(f"{name}TenKm{short}"), 2), (terr, k)


@needs
def test_memory_split_curves_are_ordered_by_terrain_and_the_mountain_null_is_as_negative_as_the_data():
    S = M()["memory_split"]
    p = [S["p0_open_10km"][t][0] for t in ("lowland", "low mountains", "high mountains")]
    assert p[0] > p[1] > p[2]
    # C_1 across one turn-back is negative on every terrain, and in the mountains the random-sign null is within 0.06 of the data
    for t in ("low mountains", "high mountains"):
        assert S["C1_real_10km"][t][0] < 0 and abs(S["C1_real_10km"][t][0] - S["C1_null_10km"][t][0]) < 0.06


# ---------------------------------------------------------------------------------------------------------------------------- below_half
@needs
def test_below_half_numbers_are_the_paper_macros():
    B = M()["below_half"]
    for terr, short in (("lowland", "LL"), ("low mountains", "LM"), ("high mountains", "HM")):
        b = B[terr]
        assert agree(b["open_9350"][0], macro(f"AlphaOpenNineThreeFiveZero{short}"), 3)
        assert agree(b["cohort_open_9350"][0], macro(f"CohortAlphaOpenNineThreeFiveZero{short}"), 2)
        assert agree(b["walk_open_9350"][0], macro(f"AlphaWalkOpenNineThreeFiveZero{short}"), 3)
        assert agree(b["outward_returned_2760"][0], macro(f"AlphaOutwardRetTwoSevenSixZero{short}"), 2)
        assert round(b["returned_cross_half_s"] / 60) == macro(f"HalfCrossMinRet{short}")
        if short != "LL":  # lowland returned and between flights have no 9350 s point
            assert agree(b["returned_9350"][0], macro(f"AlphaRetNineThreeFiveZero{short}"), 3)
            assert agree(b["between_9350"][0], macro(f"AlphaBtwNineThreeFiveZero{short}"), 3)


@needs
def test_below_half_open_flights_stay_above_half_and_the_walk_falls_short():
    B = M()["below_half"]
    for terr in B:
        b = B[terr]
        assert b["open_9350"][1] > 0.5 and b["cohort_open_9350"][1] > 0.5 and b["outward_returned_2760"][1] > 0.5  # bands above 1/2
        assert b["walk_open_9350"][2] < b["open_9350"][1]  # the filtered memory walk is below the real open flights (bands do not meet)
    # returned flights cross 1/2 within the hour and a half of the text's range, later in rougher terrain
    h = [B[t]["returned_cross_half_s"] for t in ("lowland", "low mountains", "high mountains")]
    assert h[0] < h[1] < h[2] and 40 * 60 < h[0] and h[2] < 100 * 60


# ---------------------------------------------------------------------------------------------------------------------------- clock_main
@needs
def test_clock_shares_and_scales_are_the_paper_macros():
    C = M()["clock_main"]
    for terr, short in (("lowland", "LL"), ("low mountains", "LM"), ("high mountains", "HM")):
        assert agree(100 * C["share_climb"][terr][0], macro(f"ShareClimb{short}"), 0)
        assert agree(100 * C["share_glide"][terr][0], macro(f"ShareGlide{short}"), 0)
        assert agree(C["ell_glide_s"][terr], macro(f"DurEllExpGlide{short}"), 0)
        assert agree(C["ell_break_s"][terr], macro(f"DurEllExpBreak{short}"), 0)
        for cl, name in (("open", "Open"), ("between", "Btw"), ("returned", "Ret")):
            assert agree(C["leg_ell_km"][terr][cl], macro(f"LegEllKm{name}{short}"), 0)
        s = C["share_glide"][terr][0] + C["share_search"][terr][0] + C["share_climb"][terr][0]
        assert abs(s - 1) < 1e-6  # glides, searches and climbs make the flight
        assert abs(C["share_break"][terr][0] - (C["share_search"][terr][0] + C["share_climb"][terr][0])) < 1e-6  # break = search + climb


@needs
def test_clock_exponential_laws_are_the_kept_ones_for_durations_and_the_leg_fit_is_beyond_3_km():
    C, T = M()["clock_main"], J("relief80dep_referee_tails.json")
    for terr in ("lowland", "low mountains", "high mountains"):
        assert C["kept_glide"][terr] == "exp" and C["kept_break"][terr] == "exp"  # durations of glides and breaks: exponential (S2 of the paper)
        for cl in ("open", "between", "returned"):
            f = T["legs"][f"{terr}/{cl}"]["fit"]
            assert f["x_window"][0] >= 3.0  # the detector window
            assert C["leg_kept"][terr][cl] == f["kept"]
            assert C["leg_short_over_exp"][terr][cl] > 1  # the data start at 1 and the extension of the tail law below 3 km lies under them


DUR = HERE.parent / "durations" / "out" / "relief80dep3km"  # lab fits of the durations (censored MLE)
needs_dur = pytest.mark.skipif(not (DUR / "high" / "durations.json").exists(), reason="durations/out/relief80dep3km missing")


@needs
@needs_dur
def test_clock_mle_fits_are_those_of_durations_json_and_no_free_lomax_has_mu_below_2():
    C = M()["clock_main"]
    names = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
    free = []
    for short, terr in names.items():
        P = json.loads((DUR / short / "durations.json").read_text())["phases"]
        for ph in ("glide", "search", "climb", "break"):
            f = P[ph]["fits"]["15"]
            c = C["dur_mle"][terr][ph]
            e, L = f["laws"]["exponential"], f["laws"]["lomax"]
            assert c["exp_theta_s"] == [e["params"][0], *e["band"][0]] and c["lomax_mu"] == [L["params"][0], *L["band"][0]]
            assert c["daic_exp"] == e["daic"] and c["daic_lomax"] == L["daic"] and c["best_aic"] == f["best_aic"]
            assert c["lomax_at_limit"] == (L["params"][0] >= 2999 or "lomax" in f["limit"])
            if not c["lomax_at_limit"]:
                assert c["lomax_mu"][0] > 2 and c["lomax_mu"][1] > 2  # no power tail with a mean-free or variance-free index: mu and its lower band end are above 2
                free.append((c["lomax_mu"][0], c["lomax_mu"][1], c["lomax_mu"][2], ph, terr))
    S = C["dur_mle_summary"]
    assert S["n_cells"] == 12 and S["n_lomax_at_limit"] == 12 - len(free)
    v, lo, hi, ph, terr = min(free)
    assert S["lomax_mu_min"] == {"value": v, "lo": lo, "hi": hi, "phase": ph, "terrain": terr} and v > 2


@needs
def test_clock_mle_summary_macros():
    C = M()["clock_main"]
    m = C["dur_mle_summary"]["lomax_mu_min"]
    assert agree(m["value"], macro("DurLomaxMuMin"), 1) and agree(m["lo"], macro("DurLomaxMuMinLo"), 1) and agree(m["hi"], macro("DurLomaxMuMinHi"), 1)
    assert agree(C["dur_mle_summary"]["n_lomax_at_limit"], macro("NDurLomaxAtLimit"), 0) and macro("NDurCells") == 12


# ---------------------------------------------------------------------------------------------------------------------------- comeback_matrix
@needs
def test_comeback_matrix_cells_are_the_frozen_ones_and_the_paper_macros():
    C = M()["comeback_matrix"]
    cell = J("relief80dep_comeback.json")["cells"]["high mountains/alps|all|return"]
    assert abs(C["C_alps_data"]["10_10"] - cell["C_10_10"]["data"][0]) < 1e-12
    assert abs(C["C_alps_null"]["10_10"] - cell["C_10_10"]["null"][0]) < 1e-12
    assert agree(C["C_alps_data"]["10_10"], macro("CrossTenDataAllAlps"), 2)
    assert agree(C["C_alps_null"]["10_10"], macro("CrossTenNullAllAlps"), 2)
    mirror = J("relief80dep_comeback_v2.json")["mirror"]["synthetic"]
    assert abs(C["C_mirror"]["4_4"] + 1) < 1e-9 and abs(C["C_corridor"]["10_10"] - mirror["corridor"]["C_10_10"][0]) < 1e-12
    for k in ("alps_data", "alps_null", "mirror", "corridor"):
        m = np.array([[C[f"C_{k}"][f"{a}_{b}"] for b in (4, 6, 10, 15)] for a in (4, 6, 10, 15)])
        assert np.allclose(m, m.T, atol=0.06) and (m < 0).all()  # the matrix is symmetric to within 0.06 (the corridor shuffle is not symmetric in x1, x2) and every heading reverses


@needs
def test_comeback_excess_is_the_retrace_difference_and_peaks_near_8_km_in_the_alps():
    C = M()["comeback_matrix"]
    E = C["excess_slices"]
    cell = J("relief80dep_comeback.json")["cells"]["high mountains/alps|all|return"]
    assert abs(E["Alps"]["value"][1] - cell["prof1_1"]["diff"][0]) < 1e-12
    v = E["Alps"]["value"]
    assert v.index(max(v)) == 1 and min(v) > 0 and E["Alps"]["lo"][1] > 0.15  # (three-factor band: lower end 0.19) the excess grows to about 10 km (the 5-10 km slice) and falls after
    assert max(E["lowland"]["value"]) < 0.05  # the lowland shows none
    assert 0.3 < E["low mountains"]["value"][1] / v[1] < 0.9
    assert agree(C["D"]["alps_data"][0] - C["D"]["alps_null"][0], macro("DiagMinusOffDiffAlps"), 3)


# ---------------------------------------------------------------------------------------------------------------------------- fpt_times, alps_pyrenees
@needs
def test_fpt_median_times_are_the_paper_macros_and_grow_with_distance():
    F = M()["fpt_times"]
    for terr, short in (("lowland", "LL"), ("low mountains", "LM"), ("high mountains", "HM")):
        assert agree(F[terr]["open"]["50"][0], macro(f"ReachMedianHFiveZeroKm" + f"Open{short}"), 1)
        for cl in ("open", "returned"):
            v = [F[terr][cl][k][0] for k in sorted(F[terr][cl], key=int)]
            assert all(b > a for a, b in zip(v, v[1:]))  # a farther radius takes longer
    # at 50 km the lowland is reached first and high mountains last, among open flights
    assert F["lowland"]["open"]["50"][0] < F["low mountains"]["open"]["50"][0] < F["high mountains"]["open"]["50"][0]


@needs
def test_alps_pyrenees_alpha_is_the_paper_macro_and_the_pyrenees_spread_less_at_1000_s():
    A = M()["alps_pyrenees"]
    assert agree(A["Alps"]["1000"][0], macro("AlphaFlightOneZeroZeroZeroAlps"), 3) and agree(A["Pyrenees"]["1000"][0], macro("AlphaFlightOneZeroZeroZeroPyr"), 3)
    assert agree(A["Alps"]["9350"][0], macro("AlphaFlightNineThreeFiveZeroAlps"), 3) and agree(A["Pyrenees"]["9350"][0], macro("AlphaFlightNineThreeFiveZeroPyr"), 3)
    assert A["Pyrenees"]["1000"][2] < A["Alps"]["1000"][1]  # bands apart at 1000 s
    assert A["Pyrenees"]["9350"][2] > A["Alps"]["9350"][1]  # bands meet at 9350 s
