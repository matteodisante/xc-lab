"""Tests of numbers_v2_tex.py: names, formatting, every macro against its JSON, the numbers that decision_v2.md quotes (skipped when the frozen outputs are not there)."""

import json
import re

import pytest

from analyses.motion.group import numbers_v2_tex as nv
from analyses.motion.group.numbers_tex import fmt

THERE = all((nv.SRC / f).exists() for f in (nv.CLOCK, nv.LEAD, nv.THERM, nv.DCLOCK, nv.DLEAD, nv.DTHERM, nv.TALLY, nv.GATE, nv.FREEZE_DEC))
needs_out = pytest.mark.skipif(not THERE, reason="group/out/ (v7_clock, v8_lead, v8_thermal, v9_decisive, v2_gate, freeze) not there")


def test_names_spell_digits_and_keep_letters():
    assert nv.name("Clock", "GA", "mean_search", "HM", 2000, "2285") == "GvClockGAMeanSearchHMTwoZeroZeroZeroTwoTwoEightFive"
    assert nv.name("Thermal", "HM", "hour_sets", "OC", "rate3", "MH") == "GvThermalHMHourSetsOCRateThreeMH"
    assert nv.name("Swap", "no2020") == "GvSwapNoTwoZeroTwoZero"


def test_put_refuses_a_name_twice_and_skips_missing():
    nv.MACROS.clear()
    nv.put("GvX", 1.5, 1, "k")
    nv.put("GvY", None, 1, "k")
    nv.put("GvZ", float("nan"), 1, "k")
    assert sorted(nv.MACROS) == ["GvX"]
    with pytest.raises(AssertionError):
        nv.put("GvX", 2.0, 1, "k")
    nv.MACROS.clear()


@pytest.fixture(scope="module")
def built():
    return dict(nv.build())


def _read(file, path, field):
    """Independent re-read of a JSON number: the file straight from disk, the path key by key."""
    node = json.loads((nv.SRC / file).read_text())
    for k in path:
        node = node[k]
    for f in field:
        node = node[f]
    return node


@needs_out
def test_names_are_letters_unique_commented_and_the_file_is_the_rendering(built):
    assert len(built) > 8000
    for k, m in built.items():
        assert re.fullmatch(r"Gv[A-Za-z]+", k), k
        assert m["key"]
    tex = nv.render()
    defs = re.findall(r"\\newcommand\{\\(\w+)\}", tex)
    assert len(defs) == len(set(defs)) == len(built)
    assert nv.OUT_TEX.read_text() == tex
    assert all(line.count("% ") >= 1 for line in tex.splitlines() if line.startswith("\\newcommand"))


@needs_out
def test_every_macro_equals_its_json_value(built):
    n = 0
    tex = nv.OUT_TEX.read_text()
    for k, m in built.items():
        if m["ref"] is None:
            continue
        file, path, field, scale = m["ref"]
        v = _read(file, path, field) * scale
        assert m["value"] == pytest.approx(v, rel=1e-12, abs=1e-15), k
        assert f"\\newcommand{{\\{k}}}{{{fmt(v, m['dec'])}}} %" in tex, k
        n += 1
    assert n > 8000
    # the macros that have no JSON number are the computed ratios, and they say so
    assert all(m["key"].startswith("computed") for m in built.values() if m["ref"] is None)


@needs_out
def test_bands_bracket_values(built):
    n = 0
    for k in built:
        if k.endswith("Lo") and k[:-2] in built and k[:-2] + "Hi" in built:
            v, lo, hi = built[k[:-2]]["value"], built[k]["value"], built[k[:-2] + "Hi"]["value"]
            assert lo - 1e-9 <= v <= hi + 1e-9, (k, lo, v, hi)
            n += 1
    assert n > 2000


@needs_out
def test_the_frozen_outputs_are_the_three_factor_1000_draw_95_percent_runs():
    for f in (nv.CLOCK, nv.LEAD, nv.DCLOCK, nv.DLEAD, nv.DTHERM, nv.TALLY):
        P = json.loads((nv.SRC / f).read_text())["params"]
        assert P["n_boot"] == 1000 and P.get("level", 0.95) == 0.95 and P["factors"] == ["pilot", "day", "site"], f


def _txt(built, nm, dec=None):
    m = built[nm]
    return fmt(m["value"], m["dec"] if dec is None else dec)


def _triple(built, nm):
    return tuple(fmt(built[nm + s]["value"], built[nm + s]["dec"]) if nm + s in built else None for s in ("", "Lo", "Hi"))


@needs_out
def test_the_numbers_decision_v2_quotes(built):
    n = nv.name
    # v1: near misses +0.030 against real +0.012 (the November design, HM, L = 1000 s)
    assert _txt(built, n("Old", "Near", "Gap", "HM", 1000)) == "0.030" and _txt(built, n("Old", "Real", "Gap", "HM", 1000)) == "0.012"
    # search, HM, L = 1000 s, D = 10 min: group 2-3 s less per search; P - A -4.9 [-10.1, +0.2]; G - P -0.7 [-4.3, +2.3]
    assert -3.0 < built[n("Search", "FullAllYears", "mean_search", "HM", 1000, 600)]["value"] < -2.0
    assert _triple(built, n("Search", "NostrPA", "mean_search", "HM", 1000, "SixZeroZero")) == ("\\ensuremath{-4.9}", "\\ensuremath{-10.1}", "0.2")
    assert _triple(built, n("Search", "NostrGP", "mean_search", "HM", 1000, "SixZeroZero")) == ("\\ensuremath{-0.7}", "\\ensuremath{-4.3}", "2.3")
    # landing, HM, D = 10 min: G - A -4.5 (L = 1000) to -6.8 (L = 2000); near miss -4.6 to -5.8; G - P -1.4 to -3.4 pp
    for cmp, a, b in (("GA", "-4.5", "-6.8"), ("PA", "-4.6", "-5.8"), ("GP", "-1.4", "-3.4")):
        assert _txt(built, n("Land", cmp, "HM", 1000, "SixZeroZero")) == f"\\ensuremath{{{a}}}"
        assert _txt(built, n("Land", cmp, "HM", 2000, "SixZeroZero")) == f"\\ensuremath{{{b}}}"
    # role swap, HM, L = 2000 s: net speed +0.10 [-0.20, +0.41] against a relief contrast of -10.6; landing -0.001 [-0.012, +0.010] (here in pp)
    assert _triple(built, n("Swap", "all", "lead", "role_swap", "net_speed", "HM", 2000)) == ("0.10", "\\ensuremath{-0.20}", "0.41")
    assert _txt(built, n("YardLead", "HMLL", "net_speed", 2000), 1) == "\\ensuremath{-10.6}"
    assert _triple(built, n("LandSwap", "RoleSwap", "HM", 2000)) == ("\\ensuremath{-0.1}", "\\ensuremath{-1.2}", "1.0")
    # 0 of 60 cells (10 outcomes; no climb rate) excluding zero in every set
    for sub in ("all", "no2020", "dt_le2"):
        for kind in ("lead", "side"):
            for est in ("role_swap", "did"):
                assert built[n("SwapCells", sub, kind, est, "cells")]["value"] == 60 and built[n("SwapCells", sub, kind, est, "exclude_zero")]["value"] == 0
    # the same tally by v9_decisive (decisive_tally.json): 60 cells, no climb rate, 0 hits
    for sub in ("All", "NoTwoZeroTwoZero", "DtLeTwo"):
        for kind in ("Lead", "Side"):
            for est in ("RoleSwap", "Did"):
                assert built[f"GvTallyLead{sub}{kind}{est}Cells"]["value"] == 60 and built[f"GvTallyLead{sub}{kind}{est}HitsAll"]["value"] == 0
    # the label: median C(0) 0.93, 75% of followers behind; roles alternate: 69% of runs are one window, 22% of consecutive lead windows swap
    assert _txt(built, n("Gate", "all", "clear_median_c0", "HM")) == "0.93" and _txt(built, n("Gate", "all", "follower_behind_share", "HM")) == "75"
    assert _txt(built, n("Role", "single_run_share", "All")) == "69" and _txt(built, n("Role", "flip_2000", "All")) == "22"
    # thermals, HM: MH -0.0005 [-0.017, +0.018]; equal-weight -0.032; hotspot x day x hour -0.11; recent - cold -0.061 [-0.076, -0.041]; t_climb about 3 s shorter
    assert _triple(built, n("Thermal", "HM", "all", "OC", "found", "MH")) == ("\\ensuremath{-0.0005}", "\\ensuremath{-0.0165}", "0.0176")
    assert _txt(built, n("Thermal", "HM", "all", "OC", "found", "equal"), 3) == "\\ensuremath{-0.032}"
    assert _txt(built, n("Thermal", "HM", "hour_sets", "OC", "found", "MH"), 2) == "\\ensuremath{-0.11}"
    assert _triple(built, n("Thermal", "HM", "all", "RC", "found", "MH")) == ("\\ensuremath{-0.0609}", "\\ensuremath{-0.0756}", "\\ensuremath{-0.0408}")
    assert _txt(built, n("Thermal", "HM", "all", "OC", "t_climb", "MH"), 0) == "\\ensuremath{-3}"
    # tallies: 9 hits of 324 cells (16 expected), 7 of them the HM search cells
    assert built[n("Tally", "v7", "real_w", "all", "cells")]["value"] == 324 and built[n("Tally", "v7", "real_w", "all", "hits_nondegenerate")]["value"] == 9
    assert _txt(built, n("Tally", "v7", "real_w", "all", "ExpectedByNoise"), 0) == "16"
    assert built[n("Tally", "v7", "real_w", "high_search", "hits_nondegenerate")]["value"] == 7


@needs_out
def test_the_computed_ratios_follow_the_json(built):
    L = json.loads((nv.SRC / nv.LEAD).read_text())
    v = L["all"]["high"]["2000"]["lead"]["role_swap"]["net_speed"]["value"]
    y = L["yardstick"]["2000"]["HM-LL"]["net_speed"]["value"]
    assert built[nv.name("Swap", "all", "lead", "role_swap", "net_speed", "OverContrast", "HM", 2000)]["value"] == pytest.approx(100 * v / y)
    # the contrast of share_search at HM is not different from 0, so it has no ratio
    assert nv.name("Swap", "all", "lead", "role_swap", "share_search", "OverContrast", "HM", 2000) not in built
