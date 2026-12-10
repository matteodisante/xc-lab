"""Tests of main_figures.py: the numbers of out/freeze/main_figures.json against the frozen sources (read again here with plain code) and, where the paper quotes them, against
the macros of story/motion_numbers.tex. Skips when the JSON has not been made (run_freeze.sh main).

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
TEX = HERE.parents[2] / "story" / "motion_numbers.tex"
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
