"""Tests of the departure check: pure functions on synthetic inputs, and sanity checks of out/relief80_departure*.json (skipped when the outputs or the disk are missing)."""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion.paper import departure as dp
from analyses.motion.paper import departure_json as dj

OUT = dp.HERE / "out"
J = OUT / "relief80_departure.json"
SAMPLE = dp.TABLE.parent / "departure_3km_sample"


# ------------------------------------------------------------------------------------------------ pure functions
def straight(L=20e3, v=10.0, step=500.0):
    s = np.arange(0, L + 1, step)
    return s, s.copy(), np.zeros_like(s), s / v


def test_crossing_interpolates_and_handles_never_and_start_beyond():
    t = np.array([0.0, 100.0, 200.0])
    d = np.array([0.0, 2000.0, 4000.0])
    assert dp.crossing(t, d, 3000.0) == (pytest.approx(150.0), 2)
    assert np.isnan(dp.crossing(t, d, 5000.0)[0])
    assert dp.crossing(t, np.array([4000.0, 4100.0, 4200.0]), 3000.0)[0] == 0.0


def test_flight_departure_straight_route():
    s, x, y, t = straight()
    f = dp.flight_departure(s, x, y, t)
    assert f["t_dep"] == pytest.approx(300.0)  # 3 km at 10 m/s
    assert f["s_dep"] == pytest.approx(3000.0)
    assert f["duration"] == pytest.approx(2000.0) and f["L"] == pytest.approx(20e3)


def test_flight_departure_out_and_back_never_leaves_3km():
    s = np.array([0.0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000])
    x = np.array([0.0, 500, 1000, 1500, 2000, 1500, 1000, 500, 0])
    f = dp.flight_departure(s, x, np.zeros_like(x), s / 10)
    assert np.isnan(f["t_dep"]) and np.isnan(f["s_dep"]) and f["dmax"] == pytest.approx(2000.0)


def test_s_dep_counts_arc_not_distance():
    # east 2 km, north 2 km, then east: 3 km from the start is reached at about x = 2236 m, after about 4.2 km of route
    x = np.array([0.0, 2000, 2000, 4000])
    y = np.array([0.0, 0, 2000, 2000])
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    f = dp.flight_departure(s, x, y, s / 10)
    assert 4100 < f["s_dep"] < 4300 and f["t_dep"] == pytest.approx(f["s_dep"] / 10)


def test_cut_piece():
    xy = np.column_stack([np.arange(100.0), np.zeros(100)])
    glide = np.arange(100) % 2 == 0
    t0, x2, g2 = dp.cut_piece(1000.0, xy, glide, 1010.5, min_len=30)
    assert t0 == 1011.0 and len(x2) == 89 and x2[0, 0] == 11.0 and (g2 == glide[11:]).all()  # the first second at or after t_dep
    assert dp.cut_piece(1000.0, xy, glide, 900.0)[0] == 1000.0  # starts after the departure: unchanged
    assert dp.cut_piece(1000.0, xy, glide, 1080.0, min_len=30) is None  # 20 s left
    assert dp.cut_piece(1000.0, xy, glide, 2000.0) is None  # ends before the departure


def test_share_before():
    s = dp.share_before([300.0, np.nan, 5000.0], [3000.0, 1000.0, 4000.0])
    assert s == pytest.approx([0.1, 1.0, 1.0])


def test_tb_counts_before_after():
    t = pd.DataFrame({"flight_id": [1, 2, 3], "t_dep": [100.0, np.nan, 50.0]})
    ev = pd.DataFrame({"flight_id": [1, 1, 1, 2, 3, 9], "t_since_start_s": [10.0, 100.0, 500.0, 700.0, 20.0, 5.0]})
    nb, na = dp.tb_counts(t, ev)
    assert nb.tolist() == [1, 1, 1] and na.tolist() == [2, 0, 0]  # t = t_dep counts as after; no departure: all before; unknown flight ignored


def test_km_median_plain_and_censored():
    d = np.arange(1, 101)
    cell = np.zeros(100, int)
    med, band = dp_med(d, np.zeros(100, bool), cell, 1)
    assert med == 50.0  # first value where the survival is <= 1/2
    # the last 50 durations are only known to exceed their value: the median is the same, the curve is above it
    med2, _ = dp_med(d, np.arange(100) >= 50, cell, 1)
    assert med2 >= 50.0 and band[0] <= band[1]


def dp_med(d, cens, cell, n_cells):
    draws = np.ones((6, n_cells), np.uint8)  # six identical draws: a zero-width band
    return dp.km_median(d, cens, cell, n_cells, draws)


def test_verdict_and_entry():
    assert dj.verdict(1.0, [0.9, 1.1], 0.05) == "within"
    assert dj.verdict(1.0, [0.9, 1.1], -0.2) == "outside"
    assert dj.verdict(None, [0.9, 1.1], 0.0) is None
    assert dj.verdict(np.nan, [np.nan, np.nan], 0.1) is None and dj.entry(np.nan, [np.nan, np.nan], np.nan)["shift"] is None
    e = dj.entry(0.5, [0.4, 0.6], 0.3)
    assert e["with_cut"] == pytest.approx(0.8) and e["verdict"] == "outside" and e["shift_over_half_band"] == pytest.approx(3.0)


def test_at_lag():
    q = {"value": [1.0, 2.0, 3.0], "band": [[0.5, 1.5, 2.5], [1.5, 2.5, 3.5]]}
    assert dj.at_lag(q, [10, 20, 9350], 9350) == (3.0, [2.5, 3.5])
    assert dj.at_lag(q, [10, 20], 9350) == (None, None)  # the chain stops before the lag


# ------------------------------------------------------------------------------------------------ outputs
needs_json = pytest.mark.skipif(not J.exists(), reason="out/relief80_departure.json not built")


@needs_json
def test_json_structure_and_arithmetic():
    r = json.loads(J.read_text())
    assert set(r["alpha_split"]) == set(dj.SUBSETS)
    for s, v in r["alpha_split"].items():
        for k, e in v["metrics"].items():
            if e["shift"] is None:
                assert e["verdict"] is None and e["with_cut"] is None
                continue
            assert e["with_cut"] == pytest.approx(e["without_cut"] + e["shift"])
            if e["band_without_cut"] is not None:
                assert e["band_without_cut"][0] <= e["without_cut"] <= e["band_without_cut"][1] or k.endswith("share")
                assert e["verdict"] == ("within" if e["band_without_cut"][0] <= e["with_cut"] <= e["band_without_cut"][1] else "outside")
            p = e["sample"]["shift_parts"]
            assert p["drop_no_departure"] + p["trim_pieces"] == pytest.approx(e["shift"])
    for s, v in r["durations"].items():
        for ph, e in v.items():
            assert e["with_cut"] == pytest.approx(e["without_cut"] + e["shift"])


@needs_json
def test_json_time_and_turnbacks_consistent_with_tables():
    r = json.loads(J.read_text())
    tab = pd.read_parquet(dp.TABLE)
    for terr in dp.rc.TERRAINS:
        g = r["time"][terr]
        x = tab[tab["terrain"] == terr]
        assert g["flights"] == len(x)
        assert g["median_t_dep_s"] == pytest.approx(x["t_dep"].median())
        assert 0 < g["median_share_before"] < 1 and 0 <= g["share_no_departure"] < 0.1
    assert (tab["t_dep"].dropna() <= tab.loc[tab["t_dep"].notna(), "duration"] + 1e-6).all()
    assert ((tab["share_before"] >= 0) & (tab["share_before"] <= 1)).all()
    n = sum(r["turnbacks"][t]["rate_before_departure"]["turnbacks"] + r["turnbacks"][t]["rate_after_departure"]["turnbacks"] for t in ("lowland", "low", "high"))
    assert n == 252459  # every turn-back of turnbacks_events.parquet is before or after departure
    for s, v in r["turnbacks"].items():
        assert 0 <= v["share_turnbacks_before"] <= 1 and 0 <= v["share_km_before"] <= 1


@needs_json
def test_uncut_duration_medians_equal_the_summary():
    r = json.loads(J.read_text())
    summ = json.loads((OUT / "relief80_summary.json").read_text())
    for s in ("lowland", "low", "high"):
        for ph in dp.PHASES:
            assert r["durations"][s][ph]["without_cut"] == summ["terrains"][s]["durations"]["phases"][ph]["km"]["median"]["value"]


@pytest.mark.skipif(not (SAMPLE / "cut").exists(), reason="sample caches not on disk")
def test_sample_cut_pieces_start_after_departure():
    z = np.load(sorted((SAMPLE / "cut").glob("chunk_*.npz"))[0])
    u = np.load(sorted((SAMPLE / "uncut").glob("chunk_*.npz"))[0])
    m = pd.read_parquet(sorted((SAMPLE / "meta").glob("chunk_*.parquet"))[0]).set_index("flight_id")
    td = m.loc[z["flight_id"], "t_dep_file"].to_numpy()
    assert not np.isnan(td).any() and (z["t0"] >= td - 1e-6).all()  # a cut piece starts at or after its flight's departure
    assert z["T"].sum() < u["T"].sum()  # the cut removes time
    assert set(z["flight_id"]) <= set(m.index[m["t_dep_file"].notna()])
