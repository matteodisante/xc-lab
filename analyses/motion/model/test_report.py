"""Tests of report.py: the logic of the table of targets and, where the frozen runs exist, one test per number quoted in story/model/model_numbers.tex."""

import json
import re

import pytest

from analyses.motion.model import report as rp


def fake(passes):
    return {"targets": {n: {"target": "T1", "model": 1.0 if p else 5.0, "pass": p} for n, p in passes.items()}, "wall_s": 60.0}


def test_by_target_first_pass_and_needs():
    runs = {"M0": fake({"A": False, "B": False}), "M2": fake({"A": True, "B": False}), "M5": fake({"A": True, "B": True}), "loo_wind": fake({"A": True, "B": False}),
            "loo_home": fake({"A": True, "B": True})}
    t = rp.by_target(runs)
    assert t["A"]["first_pass_rung"] == "M2" and t["A"]["needs"] == []
    assert t["B"]["first_pass_rung"] == "M5" and t["B"]["needs"] == ["wind"]


def test_pairing_difference():
    runs = {"M2": fake({"A": True, "B": False}), "M2p": fake({"A": True, "B": True})}
    p = rp.m2_pairing(runs)
    assert p["pass_changed"] == ["B"] and p["n_compared"] == 2
    assert rp.m2_pairing({"M2": runs["M2"]}) is None


def test_fmt():
    assert rp.fmt(0.123456) == "0.123" and rp.fmt(123.4) == "123" and rp.fmt(float("nan")) is None


def test_tex_names_are_letters_only():
    res = {"runs": {"M5": {"pass": 3, "n_targets": 5, "wall_min": 12.3, "targets": {"RateTbOpenLL": {"target": "T8", "model": 0.1234, "pass": True}}}}, "by_target": {"RateTbOpenLL": {"needs": ["wind"]}},
           "m2_pairing": None, "params": {}}
    rows = rp.tex_lines(res)
    assert all(re.fullmatch(r"[A-Za-z]+", n) for n, _, _ in rows)
    d = {n: v for n, v, _ in rows}
    assert d["ModelMFiveRateTbOpenLL"] == "0.123" and d["ModelMFivePass"] == "3" and d["ModelNeedsRateTbOpenLL"] == "1"


def numbers_in_tex():
    if not rp.TEX.exists() or not (rp.OUT / "targets.json").exists():
        return []
    return re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\} % (\S+)", rp.TEX.read_text())


@pytest.mark.parametrize("name,val,src", numbers_in_tex() or [("none", "0", "none")])
def test_each_quoted_number_matches_targets_json(name, val, src):
    if name == "none":
        pytest.skip("no frozen runs yet")
    J = json.loads((rp.OUT / "targets.json").read_text())
    path = src.split(":", 1)[1].split(" ")[0].split("/")
    x = J
    for p in path:
        x = x[p]
    if isinstance(x, list):
        x = len(x)
    assert rp.fmt(float(x)) == val
