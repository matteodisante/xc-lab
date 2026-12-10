"""Tests of same_pilots_rho.py: the pooled and paired statistics on a toy table, then the numbers of out/relief80dep_same_pilots_rho.json against the headline rates."""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion.paper import same_pilots_rho as sp
from analyses.motion.unified import relief80_common as rc

RATES = sp.HERE / "out" / "relief80dep_opening_rates.json"
needs_data = pytest.mark.skipif(not (sp.OUT.exists() and RATES.exists()), reason="outputs not built")


def toy():
    """Four pilots, three open flights per terrain each (LL: 1 turn-back per 100 km, 3 km: pilot 3 has 5; HM: 2, 4, 6, 8 per 100 km by pilot), one returned flight that must not count."""
    rows = []
    k = 0
    for p, (a, b) in enumerate([(1, 2), (1, 4), (1, 6), (5, 8)]):
        for terr, rate in (("lowland", a), ("high mountains", b)):
            for j in range(3):
                k += 1
                rows.append(dict(flight_id=k, pilot=f"p{p}", date=f"d{k}", terrain=terr, opening_class="open", dep=True, n_tb=rate, L_c=1e5, chord=9e4,
                                 cn_10=1.0, cc_10=2.0, cn_30=0.0, cc_30=1.0, closed=False))
    rows.append(dict(rows[0], flight_id=99, date="dz", opening_class="returned", n_tb=50))
    rows.append(dict(rows[0], flight_id=98, date="dy", dep=False, n_tb=50, L_c=0.0))  # no departure: out
    return pd.DataFrame(rows)


def test_pilot_values_and_paired_mean():
    code = np.array([0, 0, 1, 1, 2])
    N, D = np.array([1.0, 3.0, 2.0, 2.0, 5.0]), np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    v = sp.pilot_values(code, np.ones(5), N, D, np.ones(5, bool), 3)
    assert v[:2] == pytest.approx([2.0, 2.0]) and np.isnan(v[2])  # pilot 2 has no denominator
    assert sp.paired_mean(np.array([1.0, 2.0, np.nan]), np.array([3.0, 6.0, 1.0]), np.array([1.0, 1.0, 1.0])) == pytest.approx(3.0)
    assert sp.paired_mean(np.array([1.0, 2.0]), np.array([3.0, 6.0]), np.array([3.0, 1.0])) == pytest.approx((3 * 2 + 4) / 4)  # weighted by the bootstrap count
    assert np.isnan(sp.paired_mean(np.array([1.0]), np.array([3.0]), np.array([0.0])))  # pilot absent from the draw


def test_same_class_on_a_toy_table():
    d = toy()
    tw = rc.TwoWay(d, n_boot=30)
    r = sp.same_class(d, tw, "open", 30)["pairs"]["lowland|high mountains"]
    assert r["pilots_same"] == 4 and r["flights"] == {"all_A": 12, "all_B": 12, "same_A": 12, "same_B": 12}
    s = r["stats"]["rate_per_100km"]
    assert s["all_A"]["value"] == pytest.approx(100 * (3 * (1 + 1 + 1 + 5)) / (12 * 100))  # 24 turn-backs over 1200 km
    assert s["all_B"]["value"] == pytest.approx(100 * (3 * (2 + 4 + 6 + 8)) / (12 * 100))
    assert s["ratio_all"]["value"] == pytest.approx(s["all_B"]["value"] / s["all_A"]["value"])
    assert s["diff_same"]["value"] == pytest.approx(s["same_B"]["value"] - s["same_A"]["value"])
    # pilot rates per 100 km: LL 1, 1, 1, 5; HM 2, 4, 6, 8 -> differences 1, 3, 5, 3
    p = s["paired"]
    assert p["pilots"] == 4 and p["mean_diff"]["value"] == pytest.approx(3.0) and p["median_diff"] == pytest.approx(3.0) and p["share_B_greater"] == 1.0


def test_min_flights_per_terrain():
    d = toy()
    d.loc[d["flight_id"] == 1, "terrain"] = "low mountains"  # pilot p0 now has 2 lowland flights: not a same pilot for lowland|high mountains
    r = sp.same_class(d, rc.TwoWay(d, n_boot=5), "open", 5)["pairs"]["lowland|high mountains"]
    assert r["pilots_same"] == 3


@needs_data
def test_all_pilot_rates_are_the_headline_rates():
    res, head = json.loads(sp.OUT.read_text()), json.loads(RATES.read_text())
    short = {"lowland": "lowland", "low mountains": "low mountains", "high mountains": "high mountains"}
    for k, p in res["pairs"].items():
        a, b = k.split("|")
        r = p["stats"]["rate_per_100km"]
        for g, t in (("all_A", a), ("all_B", b)):
            h = head[f"{short[t]}/open"]
            assert r[g]["value"] == pytest.approx(h["per_100km"], rel=1e-9)
            assert p["flights"][g] == h["n_flights"]
            assert r[g]["band"][0] <= r[g]["value"] <= r[g]["band"][1]
        assert r["ratio_all"]["value"] == pytest.approx(r["all_B"]["value"] / r["all_A"]["value"])
        assert r["ratio_same"]["value"] == pytest.approx(r["same_B"]["value"] / r["same_A"]["value"])
        assert p["flights"]["same_A"] <= p["flights"]["all_A"] and p["flights"]["same_B"] <= p["flights"]["all_B"]


@needs_data
def test_paired_difference_from_the_table():
    res = json.loads(sp.OUT.read_text())
    d = sp.build_table()
    ok = d["dep"] & (d["L_c"] > 0) & (d["opening_class"] == "open")
    for k, p in res["pairs"].items():
        a, b = k.split("|")
        g = {t: d[ok & (d["terrain"] == t)].groupby("pilot") for t in (a, b)}
        r = {t: g[t]["n_tb"].sum() / g[t]["L_c"].sum() * 1e5 for t in g}
        n = {t: g[t].size() for t in g}
        same = [x for x in r[a].index if x in r[b].index and n[a][x] >= 3 and n[b][x] >= 3]
        diff = (r[b][same] - r[a][same])
        assert p["pilots_same"] == len(same)
        q = p["stats"]["rate_per_100km"]["paired"]
        assert q["mean_diff"]["value"] == pytest.approx(diff.mean()) and q["median_diff"] == pytest.approx(diff.median())
        assert q["share_B_greater"] == pytest.approx((diff > 0).mean())
