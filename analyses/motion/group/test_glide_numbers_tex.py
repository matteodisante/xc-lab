"""Tests of glide_numbers_tex.py: the formatting and the names on toy JSONs, then (skipped when the two JSONs are not built) every macro of story/groups/groups_v2_glide_numbers.tex against the JSON value it quotes.

    common/memguard.sh 1 uv run pytest analyses/motion/group/test_glide_numbers_tex.py
"""

import json
import re

import pytest

from analyses.motion.group import glide_numbers_tex as gn

THERE = gn.CLOCK_JSON.exists() and gn.LEAD_JSON.exists()
needs_json = pytest.mark.skipif(not THERE, reason="clock_past_glide.json / lead_glide.json not built")


def parse(text):
    """{macro name: (value as float, comment)} of the \\newcommand lines of the tex."""
    out = {}
    for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(?:\\ensuremath\{(-[0-9.]+)\}|([0-9.]+))\} % (.+)", text):
        out[m.group(1)] = (float(m.group(2) or m.group(3)), m.group(4))
    return out


def toy_jsons(tmp_path):
    q = lambda v: {"value": v, "band": [v - 0.5, v + 0.25]}
    clock = {}
    for L in gn.LS:
        clock[L] = {"yardstick": {"HM-LL": {o: q(1.0) for o in gn.OUTCOMES}}}
        for t in gn.TERRAINS:
            clock[L][t] = {D: {k: {"w": {o: {"diff": q(-0.0004 if (D, k) == ("600", "GP") else 0.123456)} for o in gn.OUTCOMES}} for k in gn.CLOCK_CMP} for D in gn.D_CLOCK}
    lead = {"yardstick": {L: {"HM-LL": {o: q(2.0) for o in gn.OUTCOMES}} for L in gn.LS}, "all": {t: {L: {"lead": {k: {o: q(-1.5) for o in gn.OUTCOMES} for k in gn.LEAD_ROLE}} for L in gn.LS} for t in gn.TERRAINS}}
    (tmp_path / "c.json").write_text(json.dumps(clock))
    (tmp_path / "l.json").write_text(json.dumps(lead))
    return tmp_path / "c.json", tmp_path / "l.json"


def test_format_signs_and_rounding():
    assert gn.fmt(0.97546, 3) == "0.975" and gn.fmt(-0.2812, 3) == "\\ensuremath{-0.281}" and gn.fmt(-0.0004, 3) == "0.000" and gn.fmt(12.349, 1) == "12.3"


def test_names_counts_and_bands_on_toy_jsons(tmp_path):
    gn.build(*toy_jsons(tmp_path))
    names = set(gn.MACROS)
    assert all(re.fullmatch(r"GvGlide[A-Za-z]+", n) for n in names)
    # clock: 2 outcomes x 2 terrains x 2 L x (GA at 2 D + PA and GP at 1 D = 4) x 3 (value, Lo, Hi); lead: 2 x 2 x 2 x 2 x 3; yardsticks: 2 sources x 2 outcomes x 2 L x 3
    assert len(names) == 2 * 2 * 2 * 4 * 3 + 2 * 2 * 2 * 2 * 3 + 2 * 2 * 2 * 3
    assert "GvGlideClockLengthGAHMTwoZeroZeroZeroTauStar" in names and "GvGlideClockLengthPAHMTwoZeroZeroZeroTauStar" not in names
    assert "GvGlideClockDurationGPLMOneZeroZeroZeroTenMinHi" in names and "GvGlideLeadDurationDiDHMTwoZeroZeroZeroLo" in names and "GvGlideYardLeadLengthOneZeroZeroZero" in names
    got = parse(gn.render())
    assert len(got) == len(names)  # one definition per name, no repeats
    for nm, (v, key) in got.items():
        assert nm in names and ":" in key
        if not nm.endswith(("Lo", "Hi")):
            assert got[nm + "Lo"][0] <= v <= got[nm + "Hi"][0]


@needs_json
def test_every_macro_equals_the_json_value():
    gn.build()
    tex = gn.OUT_TEX.read_text()
    got = parse(tex)
    assert len(got) == len(gn.MACROS) > 100
    files = {gn.CLOCK_JSON.name: json.loads(gn.CLOCK_JSON.read_text()), gn.LEAD_JSON.name: json.loads(gn.LEAD_JSON.read_text())}
    for nm, m in gn.MACROS.items():
        v, comment = got[nm]
        fname, path = m["key"].split(" [")[0].split(":", 1)
        node = files[fname]
        for part in path.split("/"):
            node = node[part]
        side = {"value": node["value"], "band lo]": node["band"][0], "band hi]": node["band"][1]}
        want = side["value"] if " [" not in m["key"] else side[m["key"].split(" [")[1]]
        assert comment == m["key"]
        assert v == pytest.approx(want, abs=0.5 * 10 ** -m["dec"] + 1e-12), (nm, v, want)
    for k in gn.OUTCOMES:  # the outcomes are in the JSONs of both scripts, as units of the paper (km, s)
        assert files[gn.CLOCK_JSON.name]["params"]["units"][k] == {"glide_length": "km", "glide_duration": "s"}[k]
