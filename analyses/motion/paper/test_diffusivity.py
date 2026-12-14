"""Tests of diffusivity.py: D = MSD*/4 tau of the frozen decompositions, the K prefactor, the pooled D, and the macros of motion_numbers.tex that quote them (skipped when the
freeze outputs, or for the open flights the SSD_DATA disk, are not there)."""

import json
from pathlib import Path

import numpy as np
import pytest

from analyses.motion.paper import diffusivity as dv
from analyses.motion.paper import numbers_tex as nt

JSON = nt.SRC / "relief80dep_diffusivity.json"
needs_freeze = pytest.mark.skipif(not JSON.exists() or not dv.POOLED.exists() or not (dv.DECOMP / "high" / "decomposition.json").exists(), reason="freeze outputs not built")
needs_open = pytest.mark.skipif(not Path("/Volumes/SSD_DATA").exists() or not dv.OPEN.exists(), reason="SSD_DATA not mounted")
TT = {"LL": "lowland", "LM": "low", "HM": "high"}


@pytest.fixture(scope="module")
def res():
    return json.loads(JSON.read_text())


@pytest.fixture(scope="module")
def built():
    return dict(nt.build())


def _band(built, nm):
    return built[nm]["value"], built[nm + "Lo"]["value"], built[nm + "Hi"]["value"]


def test_d_of_divides_value_and_band_by_four_tau_in_thousands():
    q = {"value": [4000.0, 8000.0], "band": [[2000.0, 4000.0], [8000.0, 16000.0]]}
    d = dv.d_of([10, 20], q)
    assert d["value"] == pytest.approx([0.1, 0.1]) and d["band"][0] == pytest.approx([0.05, 0.05]) and d["band"][1] == pytest.approx([0.2, 0.2])


@needs_freeze
@pytest.mark.parametrize("t", dv.TERRAINS)
def test_d_at_the_chosen_lags_is_the_msd_of_the_decomposition_over_four_tau_and_the_band_follows(res, t):
    c = json.loads((dv.DECOMP / t / "decomposition.json").read_text())["chain"]
    A = res[t]["all"]
    assert A["lags"] == c["lags"] and A["flights"] == c["flights"] and min(c["flights"]) >= 100
    for lag in dv.AT:
        i = c["lags"].index(lag)
        v, (lo, hi) = A["at"][str(lag)]["D"]
        m = c["msd"]["flight"]
        assert v == pytest.approx(m["value"][i] / (4 * lag * 1e3)) and lo == pytest.approx(m["band"][0][i] / (4 * lag * 1e3)) and hi == pytest.approx(m["band"][1][i] / (4 * lag * 1e3))
        assert lo <= v <= hi
    j = int(np.argmax(A["D"]["value"]))
    assert A["max"]["lag_s"] == c["lags"][j] and A["max"]["D"][0] == pytest.approx(max(A["D"]["value"]))
    assert A["last"]["lag_s"] == c["lags"][-1]


@needs_freeze
@pytest.mark.parametrize("t", dv.TERRAINS)
def test_k_is_msd_over_tau_to_two_alpha_at_two_lags_and_its_span_is_the_log_ratio(res, t):
    c = json.loads((dv.DECOMP / t / "decomposition.json").read_text())["chain"]
    A = res[t]["all"]
    for lag in (60, 9350):
        i = c["lags"].index(lag)
        assert A["K"]["value"][i] == pytest.approx(c["msd"]["flight"]["value"][i] / lag ** (2 * c["alpha"]["flight"]["value"][i]))
    K = np.array([k for k in A["K"]["value"] if k is not None])
    assert A["K_span_decades"] == pytest.approx(np.log10(K.max() / K.min()))


@needs_freeze
@pytest.mark.parametrize("t", dv.TERRAINS)
def test_pooled_d_is_the_pooled_msd_over_four_tau_and_the_ratio_is_of_the_point_values(res, t):
    P = json.loads(dv.POOLED.read_text())[t]
    i = P["lags"].index(9350)
    at = res[t]["pooled"]["at"]["9350"]
    assert at["D_pooled"][0] == pytest.approx(P["pooled_msd"]["value"][i] / (4 * 9350e3))
    assert at["D_pooled"][1] == pytest.approx([P["pooled_msd"]["band"][0][i] / (4 * 9350e3), P["pooled_msd"]["band"][1][i] / (4 * 9350e3)])
    assert at["pooled_over_chained"] == pytest.approx(at["D_pooled"][0] / res[t]["all"]["at"]["9350"]["D"][0])
    # the pooled and the chained MSD have the same first lag by construction
    assert P["pooled_msd"]["value"][0] == pytest.approx(json.loads((dv.DECOMP / t / "decomposition.json").read_text())["chain"]["msd"]["flight"]["value"][0])


@needs_freeze
@needs_open
@pytest.mark.parametrize("t", dv.TERRAINS)
def test_open_d_matches_the_open_decomposition_and_ends_at_its_last_lag_with_100_flights(res, t):
    c = json.loads((dv.OPEN / f"{t}_open.json").read_text())["chain"]
    O = res[t]["open"]
    assert O["lags"] == c["lags"] and min(c["flights"]) >= 100
    i = c["lags"].index(9350)
    assert O["at"]["9350"]["D"][0] == pytest.approx(c["msd"]["flight"]["value"][i] / (4 * 9350e3))
    assert O["at"]["9350"]["D"][1][0] == pytest.approx(c["msd"]["flight"]["band"][0][i] / (4 * 9350e3))


@needs_freeze
def test_macros_equal_the_json(res, built):
    for tt, t in TT.items():
        A = res[t]["all"]
        for lag, w, dec in ((60, "SixZero", 2), (9350, "NineThreeFiveZero", 0)):
            v, (lo, hi) = A["at"][str(lag)]["D"]
            assert _band(built, f"DiffAll{w}{tt}") == (v, lo, hi) and built[f"DiffAll{w}{tt}"]["dec"] == dec
            if "open" in res[t]:
                v, (lo, hi) = res[t]["open"]["at"][str(lag)]["D"]
                assert _band(built, f"DiffOpen{w}{tt}") == (v, lo, hi) and built[f"DiffOpen{w}{tt}"]["dec"] == dec
        P = res[t]["pooled"]["at"]["9350"]
        assert _band(built, f"DiffPooledNineThreeFiveZero{tt}") == (P["D_pooled"][0], *P["D_pooled"][1])
        assert built[f"DiffPooledOverChained{tt}"]["value"] == P["pooled_over_chained"] and built[f"DiffPooledOverChained{tt}"]["dec"] == 2
        assert built[f"KSpanDecades{tt}"]["value"] == A["K_span_decades"] and f"KSpanDecades{tt}Lo" not in built
    H = res["high"]["all"]
    assert _band(built, "DiffAllMaxHM") == (H["max"]["D"][0], *H["max"]["D"][1])
    assert built["DiffAllMaxLagHM"]["value"] == H["max"]["lag_s"] and "DiffAllMaxLagHMLo" not in built
    assert _band(built, "DiffAllLastHM") == (H["last"]["D"][0], *H["last"]["D"][1]) and built["DiffAllLastHM"]["dec"] == 1


@needs_freeze
def test_the_peak_of_d_is_inside_the_curve_for_the_high_mountains(res):
    D = res["high"]["all"]["D"]["value"]
    assert 0 < int(np.argmax(D)) < len(D) - 1  # D rises, peaks and falls: the last lag is below the peak
