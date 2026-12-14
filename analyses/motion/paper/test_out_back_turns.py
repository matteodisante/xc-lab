"""Tests of out_back_turns.py: the split of the turn-backs of a flight into way out / way back with the 5 km exclusion, the 10 km trim of the pieces, the JSON against its
sources (no-exclusion rates add up to RateTb of relief80dep_opening.json, open curve = relief80dep_opening.json). Skipped when /Volumes/SSD_DATA is not mounted or the
JSON is not built."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

DISK = Path("/Volumes/SSD_DATA").exists()
pytestmark = pytest.mark.skipif(not DISK, reason="/Volumes/SSD_DATA not mounted")

if DISK:
    from analyses.motion.paper import out_back as ob
    from analyses.motion.paper import out_back_turns as obt

    HAVE = obt.OUT.exists()
else:
    HAVE = False
needs_json = pytest.mark.skipif(not HAVE, reason="relief80dep_out_back_turns.json not built")


def test_far_arc_is_the_arc_of_the_farthest_point():
    cs = np.array([0, 1000, 2000, 3000, 4000.0])
    cx, cy = np.array([0, 1000, 2000, 1000, 0.0]), np.zeros(5)
    assert obt.far_arc(cs, cx, cy) == 2000.0


def test_part_counts_split_and_exclusion():
    # departure at 3 km, farthest at 20 km, landing at 40 km; turn-backs at 5, 10, 16 (within 5 km before), 20 (at the farthest fix), 24 (within 5 km after), 30, 39 km
    tb = np.array([2, 5, 10, 16, 20, 24, 30, 39]) * 1e3  # the one at 2 km is before the departure
    c = obt.part_counts(3e3, 20e3, 40e3, tb)
    assert c["out"] == (3, 17e3) and c["back"] == (4, 20e3) and c["whole"] == (7, 37e3)
    assert c["out_ex"] == (2, 12e3) and c["back_ex"] == (2, 15e3)  # 5, 10 | 30, 39; the stretches within 5 km of the farthest fix leave the length too
    assert c["out"][0] + c["back"][0] == c["whole"][0] and c["out"][1] + c["back"][1] == c["whole"][1]


def test_part_counts_short_parts_do_not_give_negative_length():
    c = obt.part_counts(3e3, 6e3, 8e3, np.array([4e3, 7e3]))
    assert c["out_ex"] == (0, 0.0) and c["back_ex"] == (0, 0.0) and c["out"] == (1, 3e3) and c["back"] == (1, 2e3)


def piece(t0, n, step=10.0):
    return dict(t0=float(t0), xy=np.column_stack([np.arange(n) * step, np.zeros(n)]), glide=np.zeros(n, bool), segment=0)


def length(pl):
    return sum(float(obt.arcs(p).sum()) for p in pl)


def test_trim_end_removes_the_route_from_the_end_over_pieces():
    pl = [piece(0, 101), piece(500, 101)]  # two pieces of 1000 m
    out = obt.trim_end(pl, 1500)
    assert len(out) == 1 and out[0]["t0"] == 0 and 480 <= length(out) <= 500 and length(out) == pytest.approx(500, abs=10)  # at least 1500 m removed, one step of slack
    out = obt.trim_end(pl, 300)
    assert len(out) == 2 and out[1]["t0"] == 500 and length(pl) - length(out) >= 300 and length(pl) - length(out) <= 310
    assert obt.trim_end(pl, 5000) == []
    assert len(obt.trim_end(pl, 0)) == 2


def test_trim_start_removes_the_route_from_the_start_and_moves_t0():
    pl = [piece(0, 101), piece(500, 101)]
    out = obt.trim_start(pl, 1500)
    assert len(out) == 1 and out[0]["t0"] == 500 + 50 and length(pl) - length(out) >= 1500 and length(pl) - length(out) <= 1510
    out = obt.trim_start(pl, 300)
    assert out[0]["t0"] == 30 + 0 and len(out[0]["xy"]) == 101 - 30 and out[0]["xy"][0, 0] == 300.0
    assert obt.trim_start(pl, 5000) == []


def test_a_piece_left_under_30_fixes_is_dropped():
    pl = [piece(0, 40)]  # 390 m
    assert obt.trim_end(pl, 110) == [] and obt.trim_start(pl, 110) == []  # 29 fixes left
    assert len(obt.trim_end(pl, 50)) == 1


def load(path):
    return json.loads(Path(path).read_text())


@needs_json
def test_rates_without_exclusion_add_up_to_rate_tb():
    R, O = load(obt.OUT)["terrains"], load(ob.OPENING_JSON)["rate_per_100km"]
    for name in obt.LONG.values():
        r = R[name]["rates"]
        for part, cls in (("open", "open"),):
            o = O[f"{name}/{cls}"]
            assert r[part]["all"]["n_turnbacks"] == o["n_turnbacks"] and r[part]["all"]["per_100km"] == pytest.approx(o["per_100km"], rel=1e-9)
        o = O[f"{name}/returned"]
        n = r["way_out"]["all"]["n_turnbacks"] + r["way_back"]["all"]["n_turnbacks"]
        L = r["way_out"]["all"]["length_km"] + r["way_back"]["all"]["length_km"]
        assert n == o["n_turnbacks"] and L == pytest.approx(o["length_km"], rel=1e-9) and 100 * n / L == pytest.approx(o["per_100km"], rel=1e-9)
        assert r["way_out"]["all"]["n_flights"] == r["way_back"]["all"]["n_flights"] == o["n_flights"]


@needs_json
def test_exclusion_only_removes_turnbacks_and_length_and_bands_hold_the_value():
    R = load(obt.OUT)["terrains"]
    for name in obt.LONG.values():
        for part in obt.PARTS:
            a, e = R[name]["rates"][part]["all"], R[name]["rates"][part]["excluded"]
            assert e["n_turnbacks"] <= a["n_turnbacks"] and e["length_km"] <= a["length_km"] + 1e-9
            for x in (a, e):
                assert x["band"][0] <= x["per_100km"] <= x["band"][1]
        assert R[name]["rates"]["open"]["excluded"] == R[name]["rates"]["open"]["all"]  # open flights: nothing excluded
        # at most 5 km of route per flight and side leave the way out / back
        n = R[name]["rates"]["way_out"]["all"]["n_flights"]
        for part in ("way_out", "way_back"):
            lost = R[name]["rates"][part]["all"]["length_km"] - R[name]["rates"][part]["excluded"]["length_km"]
            assert 0 <= lost <= obt.EXCL_KM * n + 1e-6


@needs_json
def test_open_curve_is_the_opening_json_and_curves_stop_at_100_flights():
    R, O = load(obt.OUT)["terrains"], load(ob.OPENING_JSON)["alpha"]
    for name in obt.LONG.values():
        o, r = O[f"{name}/open"], R[name]["alpha"]
        keep = [i for i, n in enumerate(o["flights_at_lag"]) if n >= 100]
        assert r["open"]["lags"] == [o["lags"][i] for i in keep]
        assert r["open"]["alpha"]["value"] == pytest.approx([o["alpha_series"]["flight"]["value"][i] for i in keep])
        for part in obt.PARTS:
            b = r[part]
            assert min(b["flights_at_lag"]) >= 100 and len(b["lags"]) == len(b["alpha"]["value"]) == len(b["alpha"]["band"][0])
            for lag, q in b["at"].items():
                if q is not None:
                    i = b["lags"].index(int(lag))
                    assert q["value"] == b["alpha"]["value"][i] and q["band"] == [b["alpha"]["band"][0][i], b["alpha"]["band"][1][i]]


@needs_json
def test_inside_open_band_flags_agree_with_the_curves():
    R = load(obt.OUT)["terrains"]
    for name in obt.LONG.values():
        a = R[name]["alpha"]
        for part in ("way_out", "way_back"):
            ins = a[part]["inside_open_band"]
            ol = {l: i for i, l in enumerate(a["open"]["lags"])}
            flags = [a["open"]["alpha"]["band"][0][ol[l]] <= v <= a["open"]["alpha"]["band"][1][ol[l]]
                     for l, v in zip(a[part]["lags"], a[part]["alpha"]["value"]) if l in ol and l <= 9350]
            assert ins["n_lags"] == len(flags) and ins["all_inside"] == all(flags) and ins["share_inside"] == pytest.approx(np.mean(flags))
            assert (ins["first_lag_outside_s"] is None) == ins["all_inside"]


@needs_json
def test_trimmed_way_out_agrees_with_the_untrimmed_one_at_short_lags():
    """Removing the last 10 km of a way out of tens of km hardly changes alpha* at 60 s; the trimmed curve has no more flights than the untrimmed one at any lag."""
    T, U = load(obt.OUT)["terrains"], load(ob.OUT)["terrains"]
    for name in obt.LONG.values():
        for part in ("way_out", "way_back"):
            t, u = T[name]["alpha"][part], U[name][part]
            assert t["counts"]["flights"] <= u["counts"]["flights"] and t["counts"]["pieces"] <= u["counts"]["pieces"]
            i, j = t["lags"].index(60), u["lags"].index(60)
            assert abs(t["alpha"]["value"][i] - u["alpha"]["value"][j]) < 0.05
