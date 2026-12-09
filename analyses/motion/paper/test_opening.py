"""Tests of opening.py (rho, classes, counts, rates) on tiny synthetic inputs, and a sanity test of out/relief80_opening.json."""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion.paper import opening

OUT = opening.OUT


def toy():
    return pd.DataFrame({
        "profile_80": ["lowland"] * 4 + ["high mountains"] * 4, "region": ["other"] * 4 + ["alps"] * 4,
        "rho": [0.0, 0.1, 0.5, 1.0, 0.19, 0.2, 0.8, 0.81], "closed": [True, True, False, False, True, False, False, False],
        "n_tb": [4, 2, 1, 0] * 2, "L_c": [1e4, 2e4, 3e4, 4e4] * 2, "pilot": list("abcdefgh"), "date": ["d"] * 8})


def test_classify_thresholds():
    c = opening.classify([0.0, 0.19, 0.2, 0.5, 0.8, 0.81, 1.0])
    assert list(c) == ["returned", "returned", "between", "between", "between", "open", "open"]


def test_counts_and_crosstab():
    d = toy()
    d["opening_class"] = opening.classify(d["rho"])
    c = opening.counts(d)
    assert c["by_terrain"]["lowland"] == {"all": 4, "returned": 2, "between": 1, "open": 1}
    assert c["by_terrain"]["high mountains"] == {"all": 4, "returned": 1, "between": 2, "open": 1}
    x = c["crosstab_cfd"]["lowland"]
    assert x["returned"] == {"closed_label": 2, "open_label": 0} and x["open"] == {"closed_label": 0, "open_label": 1}
    assert x["agreement"]["returned_given_closed_label"] == 1.0
    assert c["by_region_high"]["alps"]["all"] == 4


def test_rho_histogram_counts_all_flights():
    d = toy()
    h = opening.rho_histogram(d, bins=5)
    assert sum(h["lowland"]) == 4 and sum(h["high mountains"]) == 4


def test_rate_is_total_count_over_total_length():
    d = pd.concat([toy()] * 20, ignore_index=True)
    d["opening_class"] = opening.classify(d["rho"])
    from analyses.motion.unified import relief80_common as rc
    d["pilot"] = [f"p{i % 7}" for i in range(len(d))]
    d["date"] = [f"d{i % 5}" for i in range(len(d))]
    tw = rc.TwoWay(d, n_boot=20, seed=1)
    r = opening.rate_by_class(d, tw)
    # lowland returned: rho 0.0 and 0.1 flights = (4 + 2) turn-backs over (1e4 + 2e4) m, per 100 km
    assert abs(r["lowland/returned"]["per_100km"] - 100 * 6 / 30) < 1e-9
    assert r["lowland/returned"]["n_flights"] == 40 and r["lowland/returned"]["n_turnbacks"] == 120


@pytest.mark.skipif(not OUT.exists(), reason="out/relief80_opening.json not built")
def test_json_sanity():
    S = json.loads(OUT.read_text())
    c = S["counts"]
    for t, n in c["by_terrain"].items():
        assert n["returned"] + n["between"] + n["open"] == n["all"]
    assert c["n_flights"] == sum(n["all"] for n in c["by_terrain"].values())
    for k, v in S["rate_per_100km"].items():
        assert v["band90"][0] <= v["per_100km"] <= v["band90"][1], k
        t, cl = k.split("/")
        if cl != "all":
            assert v["n_flights"] == c["by_terrain"][t][cl] or v["n_flights"] <= c["by_terrain"][t][cl]
    # the turn-backs of the three classes add up to those of the terrain
    for t in c["by_terrain"]:
        parts = sum(S["rate_per_100km"][f"{t}/{cl}"]["n_turnbacks"] for cl in opening.CLASSES if f"{t}/{cl}" in S["rate_per_100km"])
        assert parts <= S["rate_per_100km"][f"{t}/all"]["n_turnbacks"]
    for k, g in S.get("legs", {}).get("groups", {}).items():
        d = g.get("decomp_flight")
        if d:
            m = d["min_C_all"]["C"]
            assert m["band"][0] <= m["value"] <= m["band"][1] and -1 <= m["value"] <= 1, k
    for k, a in S.get("alpha", {}).items():
        v = a["alpha"]["flight"]["9350"]
        if v is None:  # the subset has fewer than 100 flights at that lag
            v = a["alpha"]["flight"]["longest"]
        assert v["band"][0] <= v["value"] <= v["band"][1], k
        assert -2 < v["value"] < 1.2, k  # negative for flights that come home: the MSD falls


@pytest.mark.skipif(not opening.TABLE.exists(), reason="opening table not built")
def test_table_matches_rule():
    d = pd.read_parquet(opening.TABLE)
    ok = d["rho"].notna()
    assert (d.loc[ok, "rho"].between(0, 1)).all()
    assert (opening.classify(d.loc[ok, "rho"]) == d.loc[ok, "opening_class"].to_numpy()).all()
    assert d["flight_id"].is_unique and len(d) == 126798
    assert d["n_tb"].sum() == 252459  # the turn-backs of turnbacks_events.parquet


def test_at_lags_missing_lag_is_none():
    from analyses.motion.paper import opening_alpha
    q = {"value": [0.9, 0.5, 0.2], "band": [[0.8, 0.4, 0.1], [1.0, 0.6, 0.3]]}
    r = opening_alpha.at_lags(q, [60, 1000, 5000])
    assert r["9350"] is None and r["60"]["value"] == 0.9 and r["1000"]["band"] == [0.4, 0.6]
    assert r["longest"]["lag"] == 5000 and r["longest"]["value"] == 0.2
