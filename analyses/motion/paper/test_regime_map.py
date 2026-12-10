"""Tests of Fig. R (regime_map.py): the regime boundaries on toy rows, then every number of out/regime_map.json against the dep summary and opening JSON it comes from."""

import json

import numpy as np
import pytest

from analyses.motion.paper import regime_map as rm

HAVE = rm.OPENING.exists() and rm.SUMMARY.exists()
needs_data = pytest.mark.skipif(not HAVE, reason="relief80dep JSONs not built")


def test_classify_thresholds():
    assert rm.classify(1.0) == rm.classify(0.9) == "ballistic"
    assert rm.classify(0.8999) == rm.classify(0.5001) == "transient"
    assert rm.classify(0.5) == rm.classify(-0.2) == "bounded"
    assert rm.classify(None) is None and rm.classify(float("nan")) is None


def test_breaks_only_below_60_s():
    lags = [10, 20, 30, 60, 80, 90]
    assert rm.breaks_until(lags, ["breaks", "breaks", "breaks", "breaks", "breaks", "topology"]) == 60  # 80 s is beyond the limit
    assert rm.breaks_until(lags, ["topology"] * 6) is None
    assert rm.row_regimes([10, 20, 30, 40], [0.5, 0.95, 0.95, 0.7], 20) == ["breaks", "breaks", "ballistic", "transient"]


def test_boundaries_on_a_toy_row():
    lags = [10, 20, 30, 40, 50, 60]
    v = [0.5, 0.95, 0.85, 0.6, 0.45, 0.2]  # the first lag is inside breaks: its low value must not count
    lo, hi = [x - 0.1 for x in v], [x + 0.1 for x in v]
    b = rm.boundaries(lags, v, lo, hi, until=10)
    assert b["leaves_ballistic"] == {"value": 30, "band": [20, 40]}  # lower band < 0.9 already at 20 s, upper band only at 40 s
    assert b["crosses_half"]["value"] == 50


def test_boundaries_never_crossed():
    b = rm.boundaries([10, 20], [0.97, 0.95], [0.96, 0.94], [0.98, 0.96], until=None)
    assert b["leaves_ballistic"]["value"] is None and b["crosses_half"]["value"] is None


@needs_data
def test_json_matches_sources():
    R = rm.build()
    S, O = json.loads(rm.SUMMARY.read_text()), json.loads(rm.OPENING.read_text())
    for t in rm.TERRAINS:
        k = S["terrains"][rm.SHORT[t]]
        # the terrain summary and the opening chains share the first lags: the breaks limit applies to the same lags
        a = k["alpha"]["lags"]
        for c in rm.CLASSES:
            lags = O["alpha"][f"{t}/{c}"]["lags"]
            assert lags[:5] == a[:5]
        assert R["breaks_until_s"][t] <= rm.BREAKS_MAX_S
        x = R["crossovers"][t]
        q = k["clock"]["quantities"]
        assert x["cycle_s"] == pytest.approx(3600 / q["rate_glide"]["value"])
        assert x["flight_s"] == pytest.approx(3600 * q["time_h"]["value"])
        assert x["spacing_km"] == pytest.approx(100 / O["rate_per_100km"][f"{t}/open"]["per_100km"])
        assert x["spacing_s"] == pytest.approx(x["spacing_km"] * 1e3 / q["speed"]["value"])
        assert x["ell_exponential"] == (k["memory"]["tail_better"] == "exp")
        assert (x["ell_v_s"] is None) == (not x["ell_exponential"])
        if x["ell_exponential"]:
            assert x["ell_v_s"] == pytest.approx(k["memory"]["regime"]["ell_m"] / q["speed"]["value"])
    for name, row in R["rows"].items():
        lags, v = row["lags"], row["value"]
        cell = O["alpha"][name]
        assert row["last_lag_s"] == cell["lags"][-1] and cell["flights_at_lag"][-1] >= 100  # stops at the last supported lag
        t = name.split("/")[0]
        for l, reg, val in zip(lags, row["regime"], v):
            assert reg == ("breaks" if l <= R["breaks_until_s"][t] else rm.classify(val))
        b = row["boundaries"]
        if b["leaves_ballistic"]["value"]:
            i = lags.index(b["leaves_ballistic"]["value"])
            assert v[i] < rm.BALLISTIC and all(x >= rm.BALLISTIC for l, x in zip(lags[:i], v[:i]) if l > R["breaks_until_s"][t])
        if b["crosses_half"]["value"]:
            i = lags.index(b["crosses_half"]["value"])
            assert v[i] <= rm.HALF and all(x > rm.HALF for l, x in zip(lags[:i], v[:i]) if l > R["breaks_until_s"][t])


@needs_data
def test_quoted_numbers_of_the_outline():
    R = rm.build()
    x = R["crossovers"]
    assert all(7.5 < x[t]["cycle_s"] / 60 < 8.6 for t in rm.TERRAINS)  # one clock cycle, about 8 min
    assert x["high mountains"]["ell_v_s"] / 60 == pytest.approx(17, abs=0.5)
    assert x["low mountains"]["ell_v_s"] / 60 == pytest.approx(33, abs=0.5)
    assert x["lowland"]["ell_v_s"] is None  # the lowland tail is a power law: no memory length
    assert x["high mountains"]["spacing_km"] == pytest.approx(44, abs=0.5) and x["high mountains"]["spacing_s"] / 3600 == pytest.approx(1.9, abs=0.05)
    assert x["low mountains"]["spacing_km"] == pytest.approx(104, abs=0.5) and x["low mountains"]["spacing_s"] / 3600 == pytest.approx(4.1, abs=0.05)
    assert x["lowland"]["spacing_s"] > rm.LAG_MAX_S  # beyond any lowland flight: off the axis
    assert [round(x[t]["flight_s"] / 3600, 1) for t in rm.TERRAINS] == [2.0, 2.1, 3.0]
    # the open rows never fall to 1/2; the returned rows do
    for t in rm.TERRAINS:
        assert R["rows"][f"{t}/open"]["boundaries"]["crosses_half"]["value"] is None
        assert R["rows"][f"{t}/returned"]["boundaries"]["crosses_half"]["value"] is not None
