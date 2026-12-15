"""Tests of rate_matched.py (v2) on a tiny synthetic flight table: per-unit rates, route filter, band edges, counts, labels, the cap and the curve comparison."""

import numpy as np
import pandas as pd

from analyses.motion.paper import rate_matched as rm


def table():
    """Five flights of one terrain: open 1 (50 km, 0 turn-backs), open 2 (100 km, 6), open 3 (10 km: too short), returned 4 (way out 25 km with 2, way back 40 km with 2),
    returned 5 (no departure)."""
    return pd.DataFrame({
        "flight_id": [1, 2, 3, 4, 5],
        "terrain": ["high mountains"] * 5,
        "opening_class": ["open", "open", "open", "returned", "returned"],
        "dep": [True, True, True, True, False],
        "n_whole": [0, 6, 1, 0, 0], "L_whole": [50e3, 100e3, 10e3, 0, 0],
        "n_out_ex": [0, 0, 0, 2, 9], "L_out_ex": [0, 0, 0, 25e3, 30e3],
        "n_back_ex": [0, 0, 0, 2, 9], "L_back_ex": [0, 0, 0, 40e3, 30e3],
    })


def test_rate_per_100km():
    r = rm.rate_per_100km([3, 0, 5], [50e3, 20e3, 0])
    assert r[0] == 6.0 and r[1] == 0.0 and np.isnan(r[2])


def test_bands_edges_belong_to_the_band_under_them():
    rate = np.array([0, 1.0, 1.0001, 3.0, 3.0001, 6.0, 6.5, np.nan])
    assert list(rm.band_of(rate)) == [0, 0, 1, 1, 2, 2, 3, -1]


def test_unit_table_rates_route_filter_and_bands():
    u = rm.unit_table(table())
    got = {(r.flight_id, r.kind): (r.rate, r.band) for r in u.itertuples()}
    assert got[(1, "open")] == (0.0, 0)  # 0 turn-backs over 50 km
    assert got[(2, "open")] == (6.0, 2)  # 6 over 100 km: the edge 6 belongs to (3, 6]
    assert got[(4, "out")] == (8.0, 3)  # 2 over 25 km
    assert got[(4, "back")] == (5.0, 2)  # 2 over 40 km
    assert not (u["flight_id"] == 3).any()  # route 10 km < 20 km
    assert not (u["flight_id"] == 5).any()  # no departure
    assert len(u) == 4 and (u["relief"] == "high").all()


def test_count_table_pools_way_and_labels():
    u = rm.unit_table(table())
    c = rm.count_table(u)
    assert c.loc[("high", "open")].tolist() == [1, 0, 1, 0]
    assert c.loc[("high", "out")].tolist() == [0, 0, 0, 1] and c.loc[("high", "back")].tolist() == [0, 0, 1, 0]
    assert c.loc[("high", "way")].tolist() == [0, 0, 1, 1]  # out + back
    assert c.loc[("lowland", "way")].tolist() == [0, 0, 0, 0]  # every relief x class is listed
    lab = rm.labels_for(u, "out", "way")
    assert lab[4] == "high/way|b3" and len(lab) == 1
    assert rm.labels_for(u, "back", "way")[4] == "high/way|b2"


def curve(v, lo, hi, lags=(10, 100, 1000), cap=None):
    return {"lags": list(lags), "value": list(v), "lo": list(lo), "hi": list(hi), "cap_lag": cap if cap is not None else lags[-1]}


def test_capped_cuts_at_the_cap_lag():
    c = curve([0.9, 0.8, 0.7], [0.85, 0.75, 0.65], [0.95, 0.85, 0.75], cap=100)
    lags, v, lo, hi = rm.capped(c)
    assert list(lags) == [10, 100] and list(v) == [0.9, 0.8]


def test_compare_overlap_and_separation():
    a = rm.capped(curve([0.9, 0.8, 0.7], [0.85, 0.75, 0.65], [0.95, 0.85, 0.75]))
    b = rm.capped(curve([0.9, 0.7, 0.5, 0.4], [0.85, 0.65, 0.45, 0.3], [0.95, 0.75, 0.55, 0.5], lags=(10, 100, 1000, 10000), cap=1000))  # 10000 s is past its cap
    c = rm.compare(a, b)
    assert c["lags_compared"] == [10, 1000] and c["n"] == 3  # common lags only
    assert c["n_separated"] == 1 and c["first_separated_lag"] == 1000  # at 100 s the bands touch at 0.75
    assert abs(c["max_ratio"] - 0.2 / np.sqrt(0.005)) < 1e-9 and c["lag_at_max_ratio"] == 1000
    assert abs(c["max_abs_diff"] - 0.2) < 1e-12 and c["lag_at_max_abs_diff"] == 1000
    assert rm.compare(a, a)["overlap_all"] is True


def test_compare_respects_the_cap():
    a = rm.capped(curve([0.9, 0.8, 0.7], [0.85, 0.75, 0.65], [0.95, 0.85, 0.75]))
    b = rm.capped(curve([0.9, 0.7, 0.5], [0.85, 0.65, 0.45], [0.95, 0.75, 0.55], cap=100))  # b is cut before the lag where they separate
    c = rm.compare(a, b)
    assert c["lags_compared"] == [10, 100] and c["overlap_all"] is True


def test_compare_all_common_intersection():
    a = rm.capped(curve([0.9, 0.8], [0.8, 0.7], [1.0, 0.9], lags=(10, 100)))
    b = rm.capped(curve([0.85, 0.75], [0.75, 0.65], [0.95, 0.85], lags=(10, 100)))
    c = rm.capped(curve([0.6, 0.5], [0.5, 0.4], [0.7, 0.6], lags=(10, 100)))
    assert rm.compare_all({"a": a, "b": b})["all_overlap"]["all_share_a_value_at_every_lag"] is True
    bad = rm.compare_all({"a": a, "b": b, "c": c})
    assert bad["all_overlap"]["all_share_a_value_at_every_lag"] is False and bad["all_overlap"]["n_lags_without_common_value"] == 2
    assert bad["a vs c"]["overlap_all"] is False
