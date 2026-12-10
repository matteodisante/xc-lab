"""Tests of between_check.py: the shares on a toy table (hand-computed), the alternative rule, and the frozen JSON against the frozen opening counts. Run with conftest.py (freeze env)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analyses.motion.paper import between_check as bc

FZ = Path(__file__).parent / "out" / "freeze"
JSON = FZ / "relief80dep_between_check.json"
needs = pytest.mark.skipif(not (JSON.exists() and (FZ / "relief80dep_opening.json").exists()), reason="freeze outputs not built")


def toy():
    """Two terrains; lowland: 4 flights (returned, between near, between far, open); low mountains: 2 flights (between near, open near but rho > 0.8). chord in m, dmax in m."""
    rows = [("lowland", 1000, 10000), ("lowland", 3000, 9000), ("lowland", 6000, 12000), ("lowland", 9500, 10000), ("low mountains", 2000, 6000), ("low mountains", 2900, 3000)]
    d = pd.DataFrame(rows, columns=["profile_80", "chord", "dmax_m"])
    d["rho"] = d["chord"] / d["dmax_m"]
    d["opening_class"] = np.where(d["rho"] < 0.2, "returned", np.where(d["rho"] > 0.8, "open", "between"))
    d["pilot"] = [f"p{i}" for i in range(len(d))]
    d["date"] = [f"2020-01-{i + 1:02d}" for i in range(len(d))]
    return d


def test_alternative_rule():
    d = toy()
    # rho: .1 / .333 / .5 / .95 / .333 / .967; 2000 m and 2900 m land within 3 km, 3000 m does not (strict <)
    assert list(bc.alt_classes(d["rho"], d["chord"])) == ["returned", "between", "between", "open", "returned", "returned"]
    assert bc.alt_classes([np.nan], [100.0])[0] == "unknown"


def test_wquantile():
    assert bc.wquantile([1, 2, 3, 4], [1, 1, 1, 1], (0.25, 0.5, 1.0)) == [1.0, 2.0, 4.0]
    assert bc.wquantile([1, 2, 3], [0, 0, 5], (0.5,)) == [3.0]
    assert np.isnan(bc.wquantile([], [], (0.5,))[0])


def test_scalars_on_the_toy_table():
    d = toy()
    a = bc.table(d)
    m = a["terrain"] == "lowland"
    s = bc.scalars(a["cls"][m], a["alt"][m], a["d_land"][m], a["d_max"][m], np.ones(m.sum()))
    assert s["between_lt3"] == 0.0 and s["between_lt5"] == 0.5  # between: 3000 m (not < 3 km), 6000 m
    assert s["open_lt3"] == 0.0
    assert (s["paper/returned"], s["paper/between"], s["paper/open"]) == (0.25, 0.5, 0.25)
    assert (s["alt/returned"], s["alt/between"], s["alt/open"]) == (0.25, 0.5, 0.25)
    m = a["terrain"] == "low mountains"
    s = bc.scalars(a["cls"][m], a["alt"][m], a["d_land"][m], a["d_max"][m], np.ones(m.sum()))
    assert s["between_lt3"] == 1.0 and s["open_lt3"] == 1.0 and s["open_lt5"] == 1.0
    assert s["dmax_between_lt3_median_km"] == 6.0
    assert (s["paper/between"], s["paper/open"], s["alt/returned"], s["alt/between"], s["alt/open"]) == (0.5, 0.5, 1.0, 0.0, 0.0)


def test_weights_enter_the_shares():
    d = toy()
    a = bc.table(d)
    m = a["terrain"] == "lowland"
    s = bc.scalars(a["cls"][m], a["alt"][m], a["d_land"][m], a["d_max"][m], np.array([1.0, 0.0, 3.0, 0.0]))
    assert s["paper/returned"] == 0.25 and s["paper/between"] == 0.75 and s["between_lt5"] == 0.0


def test_run_on_the_toy_table_has_bands_around_the_point():
    r = bc.run(toy(), n_boot=50, terrains=("lowland", "low mountains"))
    low = r["lowland"]
    assert low["n_flights"] == 4 and low["n_between"] == 2 and low["n_between_lt5"] == 1 and low["n_open_lt3"] == 0
    for k in ("paper/returned", "alt/between"):
        lo, hi = low["stats"][k]["band"]
        assert 0 <= lo <= hi <= 1


@needs
def test_json_is_the_freeze_one_and_matches_the_opening_counts():
    r = json.loads(JSON.read_text())
    p = r["params"]
    assert p["level"] == 0.95 and p["n_boot"] == 1000 and p["departure"] == "dep3km" and "population" in p
    c = json.loads((FZ / "relief80dep_opening.json").read_text())["counts"]["by_terrain"]
    for t, v in r["by_terrain"].items():
        assert v["n_flights"] == c[t]["all"] and v["n_between"] == c[t]["between"] and v["n_open"] == c[t]["open"]
        s = v["stats"]
        for k, q in s.items():
            lo, hi = q["band"]
            assert lo - 1e-9 <= q["value"] <= hi + 1e-9, (t, k)
        for rule in ("paper", "alt"):
            assert sum(s[f"{rule}/{k}"]["value"] for k in bc.CLASSES) == pytest.approx(1.0)
        assert s["between_lt3"]["value"] == pytest.approx(v["n_between_lt3"] / v["n_between"])
        assert s["open_lt5"]["value"] == pytest.approx(v["n_open_lt5"] / v["n_open"])
        assert s["paper/between"]["value"] == pytest.approx(v["n_between"] / v["n_flights"], abs=1e-3)  # unknown-class flights, if any, are outside the denominator
        assert s["alt/open"]["value"] <= s["paper/open"]["value"] + 1e-12 and s["alt/between"]["value"] < s["paper/between"]["value"]
