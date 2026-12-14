"""Tests of out_back.py: the cut of a flight at its farthest fix (way out / way back), the JSON against its sources (open curve = relief80dep_opening.json, way out =
the outward part of relief80dep_selection.json where the basis is the same), the macros of motion_numbers.tex against the JSON. Skipped when /Volumes/SSD_DATA is not mounted
or the freeze JSON is not built."""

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
    from analyses.motion.paper import numbers_tex as nt
    from analyses.motion.paper import out_back as ob
    from analyses.motion.paper import selection_tests as st

    HAVE = ob.OUT.exists()
else:
    HAVE = False
needs_json = pytest.mark.skipif(not HAVE, reason="relief80dep_out_back.json not built")


def piece(t0, xs):
    xy = np.column_stack([np.asarray(xs, float), np.zeros(len(xs))])
    return dict(t0=float(t0), xy=xy, glide=np.zeros(len(xs), bool))


def test_cut_splits_a_flight_at_the_farthest_fix_and_both_parts_share_it():
    # piece 0: out to 100 m; piece 1 (gap): out to 5000 m at index 59 then back to 2000; piece 2: whole, to 1000 m
    p0 = piece(0, np.linspace(0, 100, 40))
    p1 = piece(100, np.concatenate([np.linspace(100, 5000, 60), np.linspace(5000, 2000, 50)[1:]]))
    p2 = piece(300, np.linspace(1500, 1000, 45))
    found = [p2, p0, p1]  # unsorted on purpose
    out, back = st.cut_pieces(found), ob.cut_pieces_back(found)
    assert [p["t0"] for p in out] == [0, 100] and len(out[1]["xy"]) == 60
    assert [p["t0"] for p in back] == [159, 300] and len(back[0]["xy"]) == 50 and len(back[1]["xy"]) == 45
    assert out[-1]["xy"][-1, 0] == back[0]["xy"][0, 0] == 5000  # the farthest fix closes the way out and opens the way back
    assert back[0]["t0"] == out[-1]["t0"] + len(out[-1]["xy"]) - 1  # on the 1 s grid


def test_a_stub_under_30_fixes_is_dropped_on_either_side():
    p = piece(0, np.concatenate([np.linspace(0, 5000, 20), np.linspace(5000, 4000, 100)[1:]]))  # farthest at fix 19: the way out holds 20 fixes
    assert st.cut_pieces([p]) == [] and len(ob.cut_pieces_back([p])) == 1
    q = piece(0, np.concatenate([np.linspace(0, 5000, 100), np.linspace(5000, 4900, 20)[1:]]))  # the way back holds 20 fixes
    assert len(st.cut_pieces([q])) == 1 and ob.cut_pieces_back([q]) == []
    assert ob.cut_pieces_back([]) == []


def load(path):
    return json.loads(Path(path).read_text())


@needs_json
def test_open_curve_is_the_opening_json_at_every_lag_with_100_flights():
    R, O = load(ob.OUT)["terrains"], load(ob.OPENING_JSON)["alpha"]
    for long in ob.LONG.values():
        o, r = O[f"{long}/open"], R[long]["open"]
        keep = [i for i, n in enumerate(o["flights_at_lag"]) if n >= 100]
        assert r["lags"] == [o["lags"][i] for i in keep]
        assert r["alpha"]["value"] == pytest.approx([o["alpha_series"]["flight"]["value"][i] for i in keep])
        assert r["alpha"]["band"][1] == pytest.approx([o["alpha_series"]["flight"]["band"][1][i] for i in keep])
        assert min(r["flights_at_lag"]) >= 100


@needs_json
def test_every_curve_stops_at_100_flights_and_the_quotes_are_on_the_curve():
    R = load(ob.OUT)["terrains"]
    for long in ob.LONG.values():
        for part in ob.PARTS:
            b = R[long][part]
            assert min(b["flights_at_lag"]) >= 100 and len(b["lags"]) == len(b["alpha"]["value"]) == len(b["alpha"]["band"][0])
            for lag, q in b["at"].items():
                if q is not None:
                    i = b["lags"].index(int(lag))
                    assert q["value"] == b["alpha"]["value"][i] and q["flights"] == b["flights_at_lag"][i]
            below = b["below_half_lag_s"]
            if below is not None:
                i = b["lags"].index(below)
                assert b["alpha"]["value"][i] < 0.5 and all(v >= 0.5 for v in b["alpha"]["value"][:i])


@needs_json
def test_way_out_agrees_with_the_outward_part_of_the_selection_json():
    """Lowland and low mountains: the selection json holds every returned flight (same basis): same flights, same curve. High mountains: its outward part is the 20% sample,
    so the full-population value only has to lie inside its band (the difference is printed)."""
    R, S = load(ob.OUT)["terrains"], load(ob.SELECTION_JSON)["alpha"]
    for long in ob.LONG.values():
        s = S[f"{long}/returned"]["cut"]
        for lag, key in (("1000", "1000"), ("2760", "3000")):
            mine, theirs = R[long]["way_out"]["at"][lag], s["outward"][key]
            assert mine["lag"] == theirs["lag"]
            diff = mine["value"] - theirs["value"]
            print(f"{long} way out at {lag} s: {mine['value']:.4f} (n={mine['flights']}) against selection {theirs['value']:.4f} (n={theirs['flights']}, {s['basis']}): {diff:+.4f}")
            if s["basis"] == "all flights":
                assert abs(diff) < 0.005 and mine["flights"] == theirs["flights"]
            else:
                assert theirs["band"][0] <= mine["value"] <= theirs["band"][1]


@needs_json
def test_macros_equal_the_json():
    R = load(ob.OUT)["terrains"]
    built = dict(nt.build())
    for long, tt in nt.TERR.items():
        for part, P in (("open", "Open"), ("way_out", "Out"), ("way_back", "Back")):
            for lag, L in (("1000", "OneZeroZeroZero"), ("2760", "TwoSevenSixZero")):
                q = R[long][part]["at"][lag]
                for suffix, v in (("", q["value"]), ("Lo", q["band"][0]), ("Hi", q["band"][1])):
                    m = built[f"OutBack{P}{L}{tt}{suffix}"]
                    assert m["dec"] == 2 and m["value"] == pytest.approx(v)
        below = R[long]["way_back"]["below_half_lag_s"]
        key = f"OutBackBackBelowHalfLag{tt}"
        assert (key in built) == (below is not None)
        if below is not None:
            assert built[key]["value"] == below and built[key]["dec"] == 0
    tex = nt.OUT_TEX.read_text()
    assert "\\newcommand{\\OutBackOpenOneZeroZeroZeroLL}" in tex
