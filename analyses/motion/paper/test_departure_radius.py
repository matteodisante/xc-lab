"""Tests of departure_radius.py: the cuts at several radii on synthetic routes, the bootstrap share, and (when out/relief80_departure_radius.json and the caches are built) the
consistency of the JSON with its sources and with the 3 km departure table.

    MOTION_POPULATION=relief80 common/memguard.sh 1.5 uv run pytest analyses/motion/paper/test_departure_radius.py
"""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion.paper import departure as dp
from analyses.motion.paper import departure_radius as dr
from analyses.motion.unified import relief80_common as rc

HAVE_JSON = dr.OUT.exists()
HAVE_DEPS = (dr.ROOT / "departures.parquet").exists() and dp.TABLE.exists()


def test_departure_time_grows_with_the_radius():
    s = np.arange(0, 20001, 500.0)
    x, y, t = s.copy(), np.zeros_like(s), s / 10  # 10 m/s straight
    d = {r: dp.flight_departure(s, x, y, t, r=r * 1e3) for r in dr.RADII_KM}
    assert [d[r]["t_dep"] for r in dr.RADII_KM] == [300.0, 500.0, 1000.0]
    assert [d[r]["s_dep"] for r in dr.RADII_KM] == [3000.0, 5000.0, 10000.0]


def test_a_flight_that_stays_inside_has_no_departure_at_that_radius():
    s = np.arange(0, 8001, 500.0)
    d = dp.flight_departure(s, s.copy(), np.zeros_like(s), s / 10, r=10e3)
    assert np.isnan(d["t_dep"]) and np.isnan(d["s_dep"])
    assert not np.isnan(dp.flight_departure(s, s.copy(), np.zeros_like(s), s / 10, r=5e3)["t_dep"])


def test_flight_records_cut_at_each_radius_and_share_equal_pieces(monkeypatch):
    calls = []

    def fake(row, j, seg, t0, xy, glide):
        calls.append((j, t0, len(xy)))
        return {"piece": j, "t0": t0, "n": len(xy)}

    monkeypatch.setattr(dr, "record", fake)
    n = 1000
    plist = [dict(segment=0, t0=0.0, xy=np.zeros((n, 2)), glide=np.zeros(n, bool)), dict(segment=0, t0=2000.0, xy=np.zeros((n, 2)), glide=np.zeros(n, bool)),
             dict(segment=0, t0=4000.0, xy=np.zeros((n, 2)), glide=np.zeros(n, bool))]
    out = dr.flight_records(None, plist, {3: 100.0, 5: 100.0, 10: 2500.0})
    assert [len(out[r]) for r in dr.RADII_KM] == [3, 3, 2]  # at 10 km the first piece ends before the departure (t = 2500), the second loses its first 500 s
    assert [r["n"] for r in out[3]] == [900, 1000, 1000] and out[3] == out[5]
    assert [(r["t0"], r["n"]) for r in out[10]] == [(2500.0, 500), (4000.0, 1000)]
    assert len(calls) == 4  # the pieces cut the same way at 3, 5 and 10 km (the third) are measured once: 3 + 1 for the shortened second piece at 10 km


def test_flight_without_departure_at_a_radius_has_no_records(monkeypatch):
    monkeypatch.setattr(dr, "record", lambda *a: {"x": 1})
    plist = [dict(segment=0, t0=0.0, xy=np.zeros((500, 2)), glide=np.zeros(500, bool))]
    out = dr.flight_records(None, plist, {3: 10.0, 5: np.nan, 10: np.nan})
    assert [len(out[r]) for r in dr.RADII_KM] == [1, 0, 0]


def test_two_way_share_is_the_mean_of_the_indicator_and_its_band_brackets_it():
    class TW:
        n_boot = 200

        def __init__(self, n):
            rng = np.random.default_rng(0)
            self.W = rng.multinomial(n, np.full(n, 1 / n), size=self.n_boot).astype(float)

        def w(self, b):
            return self.W[b]

    n = 400
    dep = np.arange(n) % 4 != 0
    mask = np.ones(n, bool)
    sh, lo, hi = dr.two_way_share(dep, mask, TW(n))
    assert sh == pytest.approx(0.75) and lo < 0.75 < hi and hi - lo < 0.15


def test_outside_reference():
    ref = {"value": 0.5, "band": [0.4, 0.6]}
    assert not dr.outside_reference({"value": 0.45}, ref) and dr.outside_reference({"value": 0.7}, ref)


@pytest.mark.skipif(not HAVE_DEPS, reason="departures.parquet or departure_3km.parquet missing")
def test_3km_departures_are_those_of_the_departure_table():
    d = pd.read_parquet(dr.ROOT / "departures.parquet")
    t = pd.read_parquet(dp.TABLE)
    assert (d["flight_id"].to_numpy() == t["flight_id"].to_numpy()).all()
    assert np.allclose(d["t_dep_3"], t["t_dep"], equal_nan=True) and np.allclose(d["s_dep_3"], t["s_dep"], equal_nan=True)
    assert np.allclose(d["L"], t["L"])


@pytest.mark.skipif(not HAVE_DEPS, reason="departures missing")
def test_larger_radius_departs_later_and_fewer_flights():
    d = pd.read_parquet(dr.ROOT / "departures.parquet")
    a, b, c = (d[f"t_dep_{r}"] for r in dr.RADII_KM)
    ok = a.notna() & b.notna() & c.notna()
    assert (a[ok] <= b[ok] + 1e-9).all() and (b[ok] <= c[ok] + 1e-9).all()
    assert (c.notna() <= b.notna()).all() and (b.notna() <= a.notna()).all()
    assert 0.19 < d["in_sample"].mean() < 0.21  # the 20% sample


@pytest.mark.skipif(not HAVE_JSON, reason="relief80_departure_radius.json not built")
def test_json_is_consistent_with_its_sources():
    S = json.loads(dr.OUT.read_text())
    assert set(S["radii"]) == {"3", "5", "10"}
    deps = pd.read_parquet(dr.ROOT / "departures.parquet")
    fl = rc.load_flights(with_profile90=False)
    op = pd.read_parquet(dr.opening.TABLE, columns=["flight_id", "opening_class"])
    cls = fl[["flight_id", "profile_80"]].merge(op, on="flight_id").iloc[deps["row"].to_numpy()].reset_index(drop=True)
    ins = deps["in_sample"].to_numpy()
    for r in dr.RADII_KM:
        dep = deps[f"t_dep_{r}"].notna().to_numpy()
        for key, e in S["radii"][str(r)].items():
            terr, c = key.split("/")
            m = ins & (cls["profile_80"] == terr).to_numpy() & (cls["opening_class"] == c).to_numpy()
            tb = e["turnbacks_per_100km"]
            assert tb["n_sample_flights"] == m.sum()
            assert tb["share_departing"] == pytest.approx(dep[m].mean())
            assert tb["median_t_dep_s"] == pytest.approx(np.median(deps.loc[m & dep, f"t_dep_{r}"]))
            assert tb["n_with_departure"] <= (m & dep).sum()
            assert tb["per_100km"] == pytest.approx(100e3 * tb["n_turnbacks"] / (tb["length_km"] * 1e3))
            assert tb["band"][0] <= tb["per_100km"] <= tb["band"][1]
            assert tb["share_departing_band"][0] <= tb["share_departing"] <= tb["share_departing_band"][1]
            for k in ("alpha_1000", "alpha_9350"):
                if e[k] is not None:  # None: the lag grid of the cell does not reach this lag (too few flights)
                    assert e[k]["band"][0] <= e[k]["value"] <= e[k]["band"][1] and -1 < e[k]["value"] < 1.05
            # alpha* is quoted from the aggregator JSON of the radius
            short = {v: k for k, v in dr.opening_alpha.LONG.items()}[terr]
            dec = json.loads((dr.ROOT / f"alpha_R{r}km{'_freeze' if dr.fz.FREEZE else ''}" / f"{short}_{c}.json").read_text())
            ab = dr.st.alpha_block(dec)["9350"]
            assert (e["alpha_9350"] is None) == (not np.isfinite(ab["value"]))
            assert e["alpha_9350"] is None or e["alpha_9350"]["value"] == pytest.approx(ab["value"])
            assert e["alpha_flights"] == dec["counts"]["flights"]
    for terr in ("lowland", "low mountains", "high mountains"):
        for c in dr.CLASSES:  # fewer flights depart at a larger radius, later
            v = [S["radii"][str(r)][f"{terr}/{c}"]["turnbacks_per_100km"] for r in dr.RADII_KM]
            assert v[0]["share_departing"] >= v[1]["share_departing"] >= v[2]["share_departing"]
            assert v[0]["median_t_dep_s"] <= v[1]["median_t_dep_s"] <= v[2]["median_t_dep_s"]


@pytest.mark.skipif(not HAVE_JSON, reason="relief80_departure_radius.json not built")
def test_vs_3km_block_is_the_difference_to_the_3km_row():
    S = json.loads(dr.OUT.read_text())
    for r in ("5", "10"):
        for k, d in S["vs_3km"][r].items():
            a, b = S["radii"][r][k], S["radii"]["3"][k]
            if a["alpha_9350"] is None or b["alpha_9350"] is None:
                assert d["alpha_9350_diff"] is None and d["alpha_9350_outside_3km_band"] is None
                continue
            assert d["alpha_9350_diff"] == pytest.approx(a["alpha_9350"]["value"] - b["alpha_9350"]["value"])
            assert d["tb_ratio"] == pytest.approx(a["turnbacks_per_100km"]["per_100km"] / b["turnbacks_per_100km"]["per_100km"])
            lo, hi = b["alpha_9350"]["band"]
            assert d["alpha_9350_outside_3km_band"] == (not lo <= a["alpha_9350"]["value"] <= hi)


@pytest.mark.skipif(not HAVE_JSON, reason="relief80_departure_radius.json not built")
def test_3km_on_the_sample_is_close_to_the_headline_on_all_flights():
    """The 20% sample reproduces the full-population 3 km numbers (relief80dep_opening.json) within the sum of the two 90% half-widths."""
    S = json.loads(dr.OUT.read_text())
    full = json.loads((dr.HERE / "out" / "relief80dep_opening.json").read_text())
    for key, e in S["radii"]["3"].items():
        f = full["alpha"][key]["alpha"]["flight"]["9350"]
        if f is not None and e["alpha_9350"] is not None and e["alpha_9350"]["lag"] == f["lag"]:  # lowland returned: the lag grid does not reach 9350 s
            w = (e["alpha_9350"]["band"][1] - e["alpha_9350"]["band"][0]) / 2 + (f["band"][1] - f["band"][0]) / 2
            assert abs(e["alpha_9350"]["value"] - f["value"]) < w + 0.02, key
        g = full["rate_per_100km"][key]
        w = (e["turnbacks_per_100km"]["band"][1] - e["turnbacks_per_100km"]["band"][0]) / 2 + (g["band90"][1] - g["band90"][0]) / 2
        assert abs(e["turnbacks_per_100km"]["per_100km"] - g["per_100km"]) < w + 0.05, key
