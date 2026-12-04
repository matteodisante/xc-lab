"""Tests of turnback_facts.py: the fixed-cohort estimator on paths with a known answer, and the macros against the JSON and the disk."""

import json

import numpy as np
import pytest

from analyses.motion.model import corr, turnback_facts as tb

U = tb.U_M
LEG_M = 1000.0
LEGS = 20


def pieces(xs):
    """num, cnt, msd, L of the pieces that go through the x of xs (one list of x per piece, y = 0): the route in arc length."""
    rows = []
    for x in xs:
        x = np.asarray(x, float)
        s = np.r_[0, np.cumsum(np.abs(np.diff(x)))]
        r = corr.arc_resample(np.column_stack([x, 0 * x]), s)
        n, c = corr.direction_sums(corr.tangents(r))
        m, _ = corr.msd_sums(r)
        rows.append((n, c, m, s[-1]))
    num, cnt, msd, L = (np.array(a) for a in zip(*rows))
    return num, cnt, msd, L


def zigzag(legs=LEGS, leg=LEG_M):
    return np.cumsum(np.r_[0, leg * (-1.0) ** np.arange(legs)])  # out and back along x, each leg `leg` long


def test_back_and_forth_paths_give_minus_one_after_one_leg():
    num, cnt, _, L = pieces([zigzag()] * 4)
    m = tb.minimum(num, cnt, L, np.arange(4), U, 2 * LEG_M, n_boot=50)
    assert m["lag_m"] == LEG_M and np.isclose(m["c_min"], -1.0)
    assert np.isclose(m["u_over_l"], LEG_M / (LEGS * LEG_M)) and m["band"] == [-1.0, -1.0]


def test_straight_paths_keep_full_memory():
    num, cnt, msd, L = pieces([np.arange(0, 20001, 10.0)] * 3)
    m = tb.minimum(num, cnt, L, np.arange(3), U, 5000.0, n_boot=50)
    assert np.isclose(m["c_min"], 1.0) and m["band"] == [1.0, 1.0]
    s_m, alpha = tb.alpha_arc(msd, cnt, L, U, 5000.0)
    assert np.allclose(alpha, 1.0)  # MSD = s^2, alpha* = 1


def test_cohort_C_is_the_ratio_of_the_sums_and_the_band_follows_the_flights():
    """Half the flights zigzag, half go straight: C(1 km) = (-n_z + n_s) / (n_z + n_s) with the pair counts as weights."""
    num, cnt, _, L = pieces([zigzag()] * 5 + [np.arange(0, 20001, 10.0)] * 5)
    lags, C = tb.cohort_C(num, cnt, L, U, 2 * LEG_M)
    j = lags[U[lags] == LEG_M][0]
    assert np.isclose(C[U[lags] == LEG_M], num[:, j].sum() / cnt[:, j].sum()) and abs(C[U[lags] == LEG_M]) < 0.05
    m = tb.minimum(num, cnt, L, np.arange(10), U, 2 * LEG_M, n_boot=400)
    assert m["band"][0] <= m["band"][1]
    assert m["band"][0] < m["c_min"] + 0.8 and m["band"][0] <= m["band"][1]  # ten flights: a wide band that contains the point
    assert m["band"][0] <= C[U[lags] == LEG_M][0] <= m["band"][1]


def test_significance_needs_the_whole_band_below_zero():
    assert tb.significant(dict(c_min=-0.1, band=[-0.2, -0.05]))
    assert not tb.significant(dict(c_min=-0.1, band=[-0.2, 0.01]))
    assert not tb.significant(dict(c_min=0.1, band=[0.05, 0.2]))


def test_macros_format_and_names():
    r = dict(flights=dict(total=1234, **{t: 1 for t in tb.TYPES}), classes={"Dist 2 pts": {"50-100": dict(
        c_min=-0.0197, band=[-0.03, -0.01], lag_m=46420.0, u_over_l=0.663, flights=4991)}},
        alpha_cohort=dict(alpha_last=0.2851, last_lag_m=135940.0, first_below_half_m=100000.0),
        first_significant_km={"Dist 2 pts": 50}, u_over_l_range=[0.59, 0.66])
    m = tb.macros(r)
    assert m["Flights"] == "1\\,234" and m["CMinTwoFifty"] == "$-$0.02" and m["LagTwoFifty"] == "46.4"
    assert m["ULTwoFifty"] == "0.66" and m["AlphaLast"] == "0.29" and m["FirstEdgeTwo"] == "50"


JSON = tb.OUT / "turnback_facts.json"
MACROS = tb.GENERATED / "turnback_macros.tex"
disk = pytest.mark.skipif(not (tb.CACHE / tb.NAME).exists() or not tb.CATALOGUE.exists(), reason="disk not mounted")


@pytest.mark.skipif(not JSON.exists() or not MACROS.exists(), reason="run turnback_facts and --macros first")
def test_macros_file_is_the_json():
    r = json.loads(JSON.read_text())
    assert MACROS.read_text() == "".join(f"\\newcommand{{\\tb{k}}}{{{v}}}\n" for k, v in sorted(tb.macros(r).items()))
    f = r["flights"]
    assert f["total"] == sum(f[t] for t in tb.TYPES) == 38080 and f["Dist 3 pts"] == 21385 and f["Dist 2 pts"] == 16145
    assert all(m["c_min"] < 0 for c in r["classes"].values() for m in c.values())
    assert 0.5 < r["u_over_l_range"][0] < r["u_over_l_range"][1] < 0.7


@disk
@pytest.mark.skipif(not JSON.exists(), reason="run turnback_facts first")
def test_json_matches_the_cache():
    r = json.loads(JSON.read_text())
    fid, L, numer, cnt, msd = tb.load_pieces()
    typ = tb.flight_types(fid)
    s = (typ == "Dist 3 pts") & (L >= 150e3) & (L < 200e3)
    m = tb.minimum(numer[s], cnt[s], L[s], fid[s], U, 150e3, seed=150)
    j = r["classes"]["Dist 3 pts"]["150-200"]
    assert np.isclose(m["c_min"], j["c_min"]) and m["lag_m"] == j["lag_m"] and np.allclose(m["band"], j["band"])
    assert len(np.unique(fid)) == r["flights"]["total"]
