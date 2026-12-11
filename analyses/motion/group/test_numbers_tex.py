"""Tests of numbers_tex.py: the formatting, the names, and the macros of story/groups/groups_numbers.tex against the JSONs of out/freeze/ (skipped when the freeze is not there)."""

import json
import re
import shutil
import subprocess

import pytest

from analyses.motion.group import numbers_tex as nt

FREEZE_THERE = all((nt.SRC / f).exists() for f in (nt.V4_FILE, nt.EQ_FILE, nt.SUM_FILE))
needs_freeze = pytest.mark.skipif(not FREEZE_THERE, reason="group/out/freeze/ not built (run_freeze.sh)")


def test_names_spell_digits_and_drop_everything_else():
    assert nt.words(2000) == "TwoZeroZeroZero" and nt.words("q0.05") == "qZeroZeroFive"
    assert nt.name("ItGap", "W", 2000, "HM") == "GrpItGapWTwoZeroZeroZeroHM"


def test_format_rounds_and_signs():
    assert nt.fmt(0.97546, 3) == "0.975" and nt.fmt(-0.2812, 2) == "\\ensuremath{-0.28}" and nt.fmt(-0.0004, 2) == "0.00" and nt.fmt(89.4, 0) == "89"


def test_put_scales_adds_band_macros_skips_missing_and_refuses_a_name_twice():
    nt.MACROS.clear()
    nt.put("X", 0.894, 0, "k", [0.88, 0.9], scale=100)
    nt.put("Y", None, 0, "k")
    nt.put("Z", float("nan"), 0, "k")
    assert sorted(nt.MACROS) == ["X", "XHi", "XLo"]
    assert nt.MACROS["X"]["value"] == pytest.approx(89.4) and nt.MACROS["XLo"]["value"] == pytest.approx(88.0)
    with pytest.raises(AssertionError):
        nt.put("X", 1.0, 0, "k")
    nt.MACROS.clear()


@pytest.fixture(scope="module")
def built():
    return dict(nt.build())


@needs_freeze
def test_every_name_is_letters_prefixed_unique_and_commented_and_bands_bracket_values(built):
    assert len(built) > 1500
    for k, m in built.items():
        assert re.fullmatch(r"Grp[A-Za-z]+", k), k
        assert m["key"]
    n = 0
    for k in built:
        if k.endswith("Lo") and k[:-2] in built and k[:-2] + "Hi" in built:
            v, lo, hi = built[k[:-2]]["value"], built[k]["value"], built[k[:-2] + "Hi"]["value"]
            assert lo <= v + 1e-9 and v <= hi + 1e-9, (k, lo, v, hi)
            n += 1
    assert n > 500
    # the tex file defines each name once
    tex = nt.render()
    defs = re.findall(r"\\newcommand\{\\(\w+)\}", tex)
    assert len(defs) == len(set(defs)) == len(built)


@needs_freeze
def test_the_tex_file_is_the_rendering_of_the_jsons(built):
    assert nt.OUT_TEX.exists() and nt.OUT_TEX.read_text() == nt.render()


@needs_freeze
def test_the_freeze_is_1000_draws_and_the_95_percent_band():
    V = json.loads((nt.SRC / nt.V4_FILE).read_text())
    assert V["params"]["n_boot"] == 1000 and V["params"]["freeze"] is True and "95%" in V["params"]["band"]
    e = json.loads((nt.SRC / nt.EQ_FILE).read_text())
    assert e["params"]["n_boot"] == 1000
    # a percentile band brackets the point estimate of the key ITT gap
    for L in V["test1_itt"]["q0.1"]:
        for t in ("lowland", "low", "high"):
            q = V["test1_itt"]["q0.1"][L][t]["key"]["flight"]["w"]["gap"]
            assert q["band"][0] <= q["value"] <= q["band"][1]


@needs_freeze
def test_macros_equal_the_json_values(built):
    V, E, S = (json.loads((nt.SRC / f).read_text()) for f in (nt.V4_FILE, nt.EQ_FILE, nt.SUM_FILE))
    b = lambda n: built[n]["value"]
    for L in V["test1_itt"]["q0.1"]:
        W = nt.words(L)
        for t, tt in nt.TERR.items():
            r = V["test1_itt"]["q0.1"][L][t]
            q = r["key"]["flight"]["w"]["gap"]
            assert (b(f"GrpItGapW{W}{tt}"), b(f"GrpItGapW{W}{tt}Lo"), b(f"GrpItGapW{W}{tt}Hi")) == (q["value"], q["band"][0], q["band"][1])
            q = r["key"]["flight"]["raw"]["gap"]
            assert b(f"GrpItGapRaw{W}{tt}") == q["value"]
            assert b(f"GrpItEssFlights{W}{tt}") == r["ess_A_reweighted"]["flights"]["point"] and b(f"GrpItNFlights{W}{tt}") == r["counts"]["flights"]
            assert b(f"GrpItqZeroZeroFiveGapW{W}{tt}") == V["test1_itt"]["q0.05"][L][t]["key"]["flight"]["w"]["gap"]["value"]
            sc = V["test1_itt"]["share_contained"][L][t]
            assert b(f"GrpItShareLeaveG{W}{tt}") == pytest.approx(100 * (1 - sc["G"])) and b(f"GrpItShareContainedA{W}{tt}") == pytest.approx(100 * sc["A"])
            c = V["test1_itt"]["q0.1_contained"][L][t]["key"]["flight"]["w"]["gap"]
            assert b(f"GrpItContainedGapW{W}{tt}") == c["value"]
        c = V["test4_terrain"]["itt_q0.1"][L]["flight"]["w"]
        assert b(f"GrpItContrastW{W}GapHMminusLL") == c["high-lowland_gap"]["value"] and b(f"GrpItContrastW{W}RoomLMminusLL") == c["low-lowland_room_left"]["value"]
        assert b(f"GrpItContrastW{W}LowlandGapUpper") == c["lowland_gap_upper95"]
        k = V["test5_clock"]["itt"][L]["high"]["w"]["rate_glide"]["ratio_G_over_A"]
        assert (b(f"GrpClockIttRatioWGlide{W}HM"), b(f"GrpClockIttRatioWGlide{W}HMHi")) == (k["value"], k["band"][1])
        tb = V["test6_memory"]["turnbacks"][L]["low"]["w"]["ratio_G_over_A"]
        assert (b(f"GrpTbRatioW{W}LM"), b(f"GrpTbRatioW{W}LMLo")) == (tb["value"], tb["band"][0])
        mm = V["test6_memory"]["memory"][L]["high"]["2930"]["gap_w"]
        assert b(f"GrpMemGapWThreeKm{W}HM") == mm["value"]
        co = V["test3_carryover"].get(L)
        if co:
            assert b(f"GrpCarryGFarW{W}HM") == co["high"]["G_minus_A_far"]["key"]["flight"]["w"]["gap"]["value"]
    for L in E["results"]:
        g = E["results"][L]["high"]["gap"]["paired G-A"]["flight"]["at_0.8_L"]
        assert (b(f"GrpEqGapRaw{nt.words(L)}HM"), b(f"GrpEqGapRaw{nt.words(L)}HMLo")) == (g["value"], g["band"][0])
    for L in V["test2_current"]:
        r = V["test2_current"][L]["high"]["position_only"]["key"]["flight"]["w"]["gap"]
        assert b(f"GrpOldGapWPos{nt.words(L)}HM") == r["value"]
    c = S["counts"]["high"]
    assert b("GrpNFlightsGHM") == c["G"]["flights"] and b("GrpNStretchesAHM") == c["A"]["stretches"]
    assert b("GrpShareHoursGHM") == pytest.approx(100 * c["G"]["hours"] / sum(c[p]["hours"] for p in "SAG"))
    assert b("GrpCompOpenGminusALM") == pytest.approx(100 * S["composition"]["low"]["open"]["G-A"]["value"])
    assert b("GrpClockWholeRatioGAGlideHM") == S["subsets"]["high"]["clock"]["ratio"]["G/A"]["rate_glide"]["value"]
    assert b("GrpNFlightsTable") == V["params"]["flights_in_table"]


@needs_freeze
def test_the_populations_add_up(built):
    S = json.loads((nt.SRC / nt.SUM_FILE).read_text())
    for t, tt in nt.TERR.items():
        assert sum(built[f"GrpShareHours{p}{tt}"]["value"] for p in nt.POP) == pytest.approx(100)
        for p in nt.POP:
            assert sum(S["composition"][t][c][p]["value"] for c in nt.CLS) == pytest.approx(1)


@needs_freeze
def test_the_macro_file_compiles_in_a_minimal_document(tmp_path, built):
    if shutil.which("pdflatex") is None:
        pytest.skip("pdflatex not installed")
    doc = "\\documentclass{article}\n\\input{" + str(nt.OUT_TEX) + "}\n\\begin{document}\nITT HM L=2000: \\GrpItGapWTwoZeroZeroZeroHM [\\GrpItGapWTwoZeroZeroZeroHMLo, \\GrpItGapWTwoZeroZeroZeroHMHi]. Share leaving G: \\GrpItShareLeaveGTwoZeroZeroZeroHM\\%.\n\\end{document}\n"
    (tmp_path / "t.tex").write_text(doc)
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "t.tex"], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout[-1500:]
    assert (tmp_path / "t.pdf").exists()


# --- counts of cells whose band excludes the null ------------------------------------------------------------------------------------------------

def q(value, lo, hi):
    return {"value": value, "band": [lo, hi]}


def test_side_and_edge_of_a_band():
    assert nt.side(q(0.01, 0.002, 0.02)) == 1 and nt.side(q(-0.01, -0.02, -0.002)) == -1 and nt.side(q(0.0, -0.01, 0.01)) == 0
    assert nt.side(q(0.8, 0.7, 0.95), 1.0) == -1 and nt.side(q(0.8, 0.7, 1.05), 1.0) == 0
    assert nt.side(q(0.0, float("nan"), 1.0)) is None and nt.side(None) is None
    assert nt.near_null(q(0.007, 0.0005, 0.015)) and not nt.near_null(q(0.007, 0.002, 0.015)) and nt.near_null(q(0.0, -0.0004, 0.02))
    assert nt.near_null(q(0.9, 0.8, 0.9995), 1.0) and not nt.near_null(q(0.9, 0.8, 0.95), 1.0)


def test_tally_counts_lists_and_flags_the_edges():
    nt.MACROS.clear()
    cells = {"D = 10 min, L = 1000 s": q(0.007, 0.005, 0.009), "D = 20 min, L = 1000 s": q(0.007, 0.0005, 0.015), "D = 10 min, L = 2000 s": q(0.0, -0.01, 0.01),
             "D = 20 min, L = 2000 s": q(-0.01, -0.02, -0.004), "bad": q(0, float("nan"), 1)}
    nt.tally("GrpX", cells, "k")
    v = {k: m.get("value", m.get("text")) for k, m in nt.MACROS.items()}
    assert (v["GrpXNCells"], v["GrpXNExcl"], v["GrpXNExclPos"], v["GrpXNExclNeg"], v["GrpXNEdge"]) == (4, 3, 2, 1, 1)
    assert v["GrpXExclList"] == "D = 10 min, L = 1000 s; D = 20 min, L = 1000 s; D = 20 min, L = 2000 s" and v["GrpXEdgeList"] == "D = 20 min, L = 1000 s"
    nt.MACROS.clear()
    nt.tally("GrpY", {"a": q(0.0, -1, 1)}, "k")
    assert nt.MACROS["GrpYExclList"]["text"] == "none" and nt.MACROS["GrpYEdgeList"]["text"] == "none"
    nt.MACROS.clear()


def test_a_text_macro_is_rendered_as_it_is_and_cannot_be_defined_twice():
    nt.MACROS.clear()
    nt.puts("GrpT", "D = 10 min; L = 2000 s", "k")
    assert "\\newcommand{\\GrpT}{D = 10 min; L = 2000 s} % k" in nt.render()
    with pytest.raises(AssertionError):
        nt.puts("GrpT", "x", "k")
    nt.MACROS.clear()


def test_minutes_word_of_a_past():
    assert [nt.dmin(d) for d in ("600", "1200", "2285", 600)] == ["10", "20", "38.1", "10"]


@needs_freeze
def test_cell_counts_equal_an_independent_recount_of_the_jsons(built):
    P = json.loads((nt.SRC / nt.V6_FILE).read_text())
    N = json.loads((nt.SRC / nt.NEAR_FILE).read_text())
    for t, tt in nt.TERR.items():
        n = ex = 0
        edge = 0
        for L in [k for k in P if k != "params"]:
            for D, per in P[L][t].items():
                lo, hi = per["real"]["alpha"]["full"]["key"]["flight"]["w"]["gap"]["band"]
                n += 1
                ex += (lo > 0) or (hi < 0)
                edge += min(abs(lo), abs(hi)) < 0.001
        assert (built[f"GrpCellsPast{tt}NCells"]["value"], built[f"GrpCellsPast{tt}NExcl"]["value"], built[f"GrpCellsPast{tt}NEdge"]["value"]) == (n, ex, edge)
        v = N["verdict"][t]
        assert built[f"GrpNear{'NCells'}{tt}"]["value"] == v["n_cells"] == len(v["cells_with_support"])
        assert built[f"GrpNearNCellsGPGain{tt}"]["value"] == v["n_GP_gain"]
        assert built[f"GrpNearVerdict{tt}"]["text"] == v["verdict"]
        listed = built[f"GrpNearCompanyList{tt}"]["text"]
        assert (0 if listed == "none" else len(listed.split("; "))) == v["n_GP_gain"]
        assert sum(m["value"] for k, m in built.items() if k.startswith("GrpNearNCompany") and k.endswith(tt) and any(w in k for w in ("OneZero", "TwoZero", "ThreeEight"))) == v["n_GP_gain"]
    # the number of company cells of every metric is at most the number of company cells' supported cells
    hm = built["GrpNearNCompanyAlphaHM"]["value"]
    assert hm <= built["GrpNearNCellsHM"]["value"]


@needs_freeze
def test_every_cell_of_the_edge_list_is_within_a_thousandth_of_the_null(built):
    P = json.loads((nt.SRC / nt.V6_FILE).read_text())
    listed = built["GrpCellsPastHMEdgeList"]["text"]
    for lab in [] if listed == "none" else listed.split("; "):
        d, L = lab.replace("D = ", "").replace(" min", "").replace("L = ", "").replace(" s", "").split(", ")
        Ds = next(k for k in P[L]["high"] if nt.dmin(k) == d)
        lo, hi = P[L]["high"][Ds]["real"]["alpha"]["full"]["key"]["flight"]["w"]["gap"]["band"]
        assert min(abs(lo), abs(hi)) < 0.001


@needs_freeze
@pytest.mark.skipif(not (nt.SRC / nt.DROP_FILE).exists(), reason="itt_dropped.py not run")
def test_the_dropped_window_macros_are_the_counts_of_the_json(built):
    D = json.loads((nt.SRC / nt.DROP_FILE).read_text())
    for L in [k for k in D if k != "params"]:
        for t, tt in nt.TERR.items():
            for lab, c in D[L][t].items():
                nm = nt.name("Drop", lab, L, tt)
                assert built[nm + "N"]["value"] == c["n"] and built[nm + "NDropped"]["value"] == c["n_dropped"]
                if c["n"]:
                    assert built[nm + "Share"]["value"] == pytest.approx(100 * c["n_dropped"] / c["n"])
                    assert 0 <= c["n_dropped"] <= c["n"]
            # a window of 4000 s needs more of the flight than one of 1000 s: more start points are dropped
    for t, tt in nt.TERR.items():
        for lab in D["1000"][t]:
            assert D["1000"][t][lab]["n_dropped"] <= D["2000"][t][lab]["n_dropped"] <= D["4000"][t][lab]["n_dropped"]


@needs_freeze
def test_flights_of_the_three_terrains_are_summed_and_the_stamp_records_the_factors(built):
    S = json.loads((nt.SRC / nt.SUM_FILE).read_text())
    assert built["GrpNFlightsDepartureSum"]["value"] == sum(S["departure"][t]["flights"] for t in nt.TERR)
    assert nt.render().count("pigeonhole bootstrap over") == 1
