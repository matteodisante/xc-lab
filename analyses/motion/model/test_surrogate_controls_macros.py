"""Tests of the macros of the control variants of the surrogate test: every macro equals the value in the JSON it names."""

import re

import numpy as np
import pytest

from analyses.motion.model import surrogate_controls_macros as sm

LAGS = [10, 1000, 9350]


def fake(seed):
    rng = np.random.default_rng(seed)
    t = {}
    for code in sm.TERR:
        t[code] = {}
        for kind in ("real", "surrogate"):
            a = rng.uniform(0.2, 0.9, len(LAGS))  # below 0.93, so that the upper band has 3 decimals like the rest
            t[code][kind] = {"lags": LAGS, "alpha": a.tolist(), "band": [(a - 0.05).tolist(), (a + 0.07).tolist()]}
    return {"terrains": t, "params": {"git_sha": "abc1234"}}


def parse(path):
    return {m.group(1): m.group(2) for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{([^}]*)\} % (\S+)", path.read_text())}


def test_macros_equal_the_json_values(tmp_path):
    data = {pre: fake(i) for i, (pre, _) in enumerate(sm.VARIANTS)}
    f = tmp_path / "m.tex"
    sm.write_tex(data, f)
    m = parse(f)
    for pre in ("AllRandom", "AllPost"):
        for code in sm.TERR:
            for kind, w in sm.KIND:
                k = data[pre]["terrains"][code][kind]
                assert float(m[f"MGSurrCtl{pre}{w}Alpha{code}"]) == pytest.approx(k["alpha"][2], abs=5e-4)
                assert float(m[f"MGSurrCtl{pre}{w}Alpha{code}Lo"]) == pytest.approx(k["band"][0][2], abs=5e-4)
                assert float(m[f"MGSurrCtl{pre}{w}Alpha{code}Hi"]) == pytest.approx(k["band"][1][2], abs=5e-4)
    for pre, _ in sm.VARIANTS:
        for kind, w in sm.KIND:
            k = data[pre]["terrains"]["HM"][kind]
            for lag, name, j in ((10, "Ten", 0), (1000, "Thousand", 1)):
                assert float(m[f"MGSurrCtl{pre}{w}AlphaHM{name}"]) == pytest.approx(k["alpha"][j], abs=5e-4)
                assert float(m[f"MGSurrCtl{pre}{w}AlphaHM{name}Lo"]) == pytest.approx(k["band"][0][j], abs=5e-4)
                assert float(m[f"MGSurrCtl{pre}{w}AlphaHM{name}Hi"]) == pytest.approx(k["band"][1][j], abs=5e-4)
    assert not any(n.startswith("MGSurrCtlHead") and n.endswith(("LL", "LM", "LLLo", "LMHi")) for n in m)  # the headline only gives the short lags of HM
    assert len(m) == 2 * 3 * 2 * 3 + 3 * 2 * 2 * 3  # (2 variants x 3 terrains + 3 variants x 2 lags of HM) x real/surr x (value, Lo, Hi)


def test_the_tex_in_the_story_equals_the_json_values():
    data = {pre: sm.read(f) for pre, f in sm.VARIANTS}
    if any(d is None for d in data.values()) or not sm.TEX.exists():
        pytest.skip("frozen surrogate files or the generated tex not there")
    m = parse(sm.TEX)
    for name, val, _ in sm.rows(data):
        assert m[name] == val
    assert len(m) == len(sm.rows(data))
