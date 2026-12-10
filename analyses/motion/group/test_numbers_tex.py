"""Tests of numbers_tex.py: the formatting, the names, and the macros of story/groups_numbers.tex against the JSONs of out/freeze/ (skipped when the freeze is not there)."""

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
