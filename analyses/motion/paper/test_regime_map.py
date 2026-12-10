"""Tests of Fig. R (regime_map.py): the alpha* = 1/2 edge on toy rows, then every number of out/regime_map.json against the dep summary and opening JSON it comes from."""

import json

import numpy as np
import pytest

from analyses.motion.paper import regime_map as rm

HAVE = rm.OPENING.exists() and rm.SUMMARY.exists()
needs_data = pytest.mark.skipif(not HAVE, reason="relief80dep JSONs not built")


def test_breaks_only_below_60_s():
    lags = [10, 20, 30, 60, 80, 90]
    assert rm.breaks_until(lags, ["breaks", "breaks", "breaks", "breaks", "breaks", "topology"]) == 60  # 80 s is beyond the limit
    assert rm.breaks_until(lags, ["topology"] * 6) is None


def test_half_edge_interpolates_on_log_lag():
    lags = [100, 400, 1600]
    # 0.9 -> 0.1 between 400 s and 1600 s: alpha* = 1/2 half-way, i.e. at the geometric mean 800 s
    assert rm.half_edge(lags, [1.0, 0.9, 0.1], None) == pytest.approx(800.0)
    assert rm.half_edge(lags, [1.0, 0.9, 0.5], None) == pytest.approx(1600.0)  # a value of exactly 1/2 counts as fallen
    assert rm.half_edge(lags, [1.0, 0.9, 0.8], None) is None  # never falls
    assert rm.first_lag_at_or_below(lags, [1.0, 0.9, 0.1], None) == 1600


def test_half_edge_ignores_the_breaks_lags_and_a_row_that_starts_below():
    lags = [10, 20, 30, 40]
    assert rm.half_edge(lags, [0.3, 0.95, 0.9, 0.2], until=10) == pytest.approx(np.exp(np.log(30) + (0.9 - 0.5) / (0.9 - 0.2) * (np.log(40) - np.log(30))))
    assert rm.half_edge(lags, [0.3, 0.2, 0.1, 0.0], until=10) is None  # already below 1/2 at the first lag after the breaks
    assert rm.first_lag_at_or_below(lags, [0.3, 0.95, 0.9, 0.2], until=10) == 40


def test_edges_are_geometric_midpoints():
    e = rm.edges([10, 40, 160])
    assert list(e) == pytest.approx([10, 20, 80, 160])


@needs_data
def test_json_matches_sources():
    R = rm.build(write=False)
    S, O = json.loads(rm.SUMMARY.read_text()), json.loads(rm.OPENING.read_text())
    for t in rm.TERRAINS:
        k = S["terrains"][rm.SHORT[t]]
        a = k["alpha"]["lags"]
        for c in rm.CLASSES:
            assert O["alpha"][f"{t}/{c}"]["lags"][:5] == a[:5]  # the breaks limit applies to the same lags
        assert R["breaks_until_s"][t] <= rm.BREAKS_MAX_S
        x = R["crossovers"][t]
        q = k["clock"]["quantities"]
        assert x["cycle_s"] == pytest.approx(3600 / q["rate_glide"]["value"])
        assert x["flight_s"] == pytest.approx(3600 * q["time_h"]["value"])
        assert x["spacing_km"] == pytest.approx(100 / O["rate_per_100km"][f"{t}/open"]["per_100km"])
        assert x["spacing_s"] == pytest.approx(x["spacing_km"] * 1e3 / q["speed"]["value"])
        assert "ell_v_s" not in x  # the memory length over the speed is no longer drawn
    for name, row in R["rows"].items():
        cell = O["alpha"][name]
        assert row["lags"] == cell["lags"] and row["value"] == cell["alpha_series"]["flight"]["value"]
        assert row["last_lag_s"] == cell["lags"][-1] and cell["flights_at_lag"][-1] >= 100  # stops at the last supported lag
        t = name.split("/")[0]
        h, g = row["half_edge_s"], row["half_first_grid_lag_s"]
        assert (h is None) == (g is None)
        if h is not None:
            i = row["lags"].index(g)
            assert row["value"][i] <= rm.HALF and row["lags"][i - 1] < h <= g  # the edge lies between the last lag above 1/2 and the first at or below it
            assert all(v > rm.HALF for l, v in zip(row["lags"][:i], row["value"][:i]) if l > R["breaks_until_s"][t])


@needs_data
def test_quoted_numbers_of_the_outline():
    R = rm.build(write=False)
    x = R["crossovers"]
    assert all(7.5 < x[t]["cycle_s"] / 60 < 8.6 for t in rm.TERRAINS)  # one clock cycle, about 8 min
    assert x["high mountains"]["spacing_km"] == pytest.approx(44, abs=0.5) and x["high mountains"]["spacing_s"] / 3600 == pytest.approx(1.9, abs=0.05)
    assert x["low mountains"]["spacing_km"] == pytest.approx(104, abs=0.5) and x["low mountains"]["spacing_s"] / 3600 == pytest.approx(4.1, abs=0.05)
    assert x["lowland"]["spacing_s"] > rm.LAG_MAX_S  # beyond any lowland flight: off the axis
    assert [round(x[t]["flight_s"] / 3600, 1) for t in rm.TERRAINS] == [2.0, 2.1, 3.0]
    # the open rows never fall to 1/2; the returned rows do
    for t in rm.TERRAINS:
        assert R["rows"][f"{t}/open"]["half_edge_s"] is None
        assert R["rows"][f"{t}/returned"]["half_edge_s"] is not None
