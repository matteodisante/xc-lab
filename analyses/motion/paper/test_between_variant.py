"""Tests of between_variant.py: the class rule abs on toy flights, the labels the aggregator reads, the frozen JSON (provenance, paper values equal to relief80dep_opening.json,
bands bracket the values, class sizes) and the macros AlphaAbs* / RateTbAbs* / NAbs* against it. Run with conftest.py (freeze env)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analyses.motion.paper import between_variant as bv
from analyses.motion.paper import numbers_tex as nt

FZ = Path(__file__).parent / "out" / "freeze"
JSON = FZ / "relief80dep_between_variant.json"
needs = pytest.mark.skipif(not (JSON.exists() and (FZ / "relief80dep_opening.json").exists() and (FZ / "relief80dep_summary.json").exists()), reason="freeze outputs not built")


def toy():
    """chord (m), dmax (m): returned by rho; between landing near (rho .33, 3000 m: not < 3 km, stays between; 2900 m: returned); between far; open far; open landing within 3 km (rho > .8)."""
    rows = [("lowland", 1000, 10000), ("lowland", 3000, 9000), ("lowland", 2900, 8000), ("lowland", 6000, 12000), ("lowland", 9500, 10000), ("high mountains", 2900, 3000)]
    d = pd.DataFrame(rows, columns=["profile_80", "chord", "dmax_m"])
    d["rho"] = d["chord"] / d["dmax_m"]
    d["flight_id"] = np.arange(len(d)) + 100
    return d


def test_the_rule_abs_on_toy_flights():
    d = toy()
    assert list(bv.abs_classes(d)) == ["returned", "between", "returned", "between", "open", "returned"]  # the last: rho .97 but lands 2.9 km away
    assert list(bv.abs_classes(d.assign(rho=np.nan))) == ["unknown"] * 6


def test_the_labels_of_the_aggregator():
    d = toy()
    lab = bv.abs_labels(d, bv.abs_classes(d))
    assert lab.loc[102] == "lowland/returned" and lab.loc[105] == "high/returned" and lab.loc[104] == "lowland/open"


def J(name):
    return json.loads((FZ / name).read_text())


@needs
def test_the_json_has_the_provenance_and_the_paper_values_are_the_opening_ones():
    R, O = J("relief80dep_between_variant.json"), J("relief80dep_opening.json")
    p = R["params"]
    assert p["departure"] == "dep3km" and p["level"] == pytest.approx(0.95) and p["n_boot"] == 1000 and p["close_m"] == 3000.0
    for t in bv.TERRAINS:
        for k in bv.CLASSES:
            c = R["by_terrain"][t][k]
            a = O["alpha"][f"{t}/{k}"]["alpha"]["flight"]["9350"]
            assert c["paper"]["alpha"]["value"] == (a["value"] if a else None)
            assert c["paper"]["rate"]["value"] == O["rate_per_100km"][f"{t}/{k}"]["per_100km"]
            assert c["paper"]["n_flights"] == O["counts"]["by_terrain"][t][k]
            for rule in ("paper", "abs"):
                for q in ("alpha", "rate"):
                    v, b = c[rule][q]["value"], c[rule][q]["band"]
                    if v is None:  # fewer than 100 flights at 9350 s (alpha* only)
                        assert q == "alpha" and b is None
                    else:
                        assert b[0] <= v <= b[1], (t, k, rule, q)


@needs
def test_the_class_sizes_follow_the_rule():
    R = J("relief80dep_between_variant.json")["by_terrain"]
    B = J("relief80dep_between_check.json")["by_terrain"]
    for t in bv.TERRAINS:
        n = {k: R[t][k]["abs"]["n_flights"] for k in bv.CLASSES}
        n0 = {k: R[t][k]["paper"]["n_flights"] for k in bv.CLASSES}
        assert sum(n.values()) == sum(n0.values())  # the same flights, other labels
        # abs returned = paper returned + the between and open flights that land within 3 km; the between_check counts are those flights
        assert n["returned"] - n0["returned"] == B[t]["n_between_lt3"] + B[t]["n_open_lt3"]
        assert n["between"] == n0["between"] - B[t]["n_between_lt3"]
        assert n["open"] == n0["open"] - B[t]["n_open_lt3"]


@needs
def test_the_macros_equal_the_json():
    nt.build()
    R = J("relief80dep_between_variant.json")["by_terrain"]
    for t, tt in nt.TERR.items():
        for k, K in (("open", "Open"), ("between", "Btw"), ("returned", "Ret")):
            c = R[t][k]["abs"]
            for nm, q in ((f"AlphaAbs{K}NineThreeFiveZero{tt}", c["alpha"]), (f"RateTbAbs{K}{tt}", c["rate"])):
                m = nt.MACROS
                if q["value"] is None:
                    assert nm not in m
                    continue
                assert (m[nm]["value"], m[nm + "Lo"]["value"], m[nm + "Hi"]["value"]) == (q["value"], q["band"][0], q["band"][1])
            assert nt.MACROS[f"NAbs{K}{tt}"]["value"] == c["n_flights"]
