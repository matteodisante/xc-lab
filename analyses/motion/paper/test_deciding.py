"""Tests of the deciding tests of the judges' panel v7 (deciding_common, deciding_variants, deciding_alpha, deciding_crests): the pieces on synthetic data, and the reported numbers of the
JSONs in out/freeze/ against the caches and the frozen files (each skips when its input is not there)."""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion import freeze as fz
from analyses.motion.paper import deciding_alpha as da
from analyses.motion.paper import deciding_common as dc
from analyses.motion.paper import deciding_crests as dcr
from analyses.motion.paper import deciding_variants as dv
from analyses.motion.paper import wind_air as wa
from analyses.motion.unified import relief80_common as rc

FREEZE = fz.PAPER_OUT / "freeze"


def read(name):
    f = FREEZE / name
    if not f.exists():
        pytest.skip(f"{name} not written")
    return json.loads(f.read_text())


# ------------------------------------------------------------------------------------------------------ common
def test_site_clusters_are_single_linkage_within_2_km():
    lat0 = 45.0
    dlat = lambda km: km / 111.19  # noqa: E731  km north in degrees
    lat = np.array([lat0, lat0 + dlat(1.5), lat0 + dlat(3.0), lat0 + dlat(10.0), lat0 + dlat(10.0)])
    lon = np.full(5, 6.0)
    c = dc.cluster_points(lat, lon)
    assert c[0] == c[1] == c[2]  # chained: 1.5 km apart each, 3 km end to end
    assert c[3] == c[4] and c[3] != c[0]  # a second site, two flights at the same take-off
    assert len(set(c)) == 2


def test_pigeon_weights_reproduce_the_frozen_two_way_bootstrap():
    rng = np.random.default_rng(1)
    t = pd.DataFrame({"pilot": rng.integers(0, 30, 400).astype(str), "date": rng.integers(0, 50, 400).astype(str)})
    ref = rc.TwoWay(t, n_boot=20)
    mine = dc.PigeonWeights(t["pilot"], dc.day_codes(t), 20)
    for b in (0, 7, 19):
        assert np.array_equal(ref.w(b), mine.w(b))
    assert mine.sizes == (t["pilot"].nunique(), t["date"].nunique())


def test_pigeon3_weights_are_products_of_three_counts_with_mean_one():
    rng = np.random.default_rng(2)
    a, b, c = rng.integers(0, 20, 600), rng.integers(0, 25, 600), rng.integers(0, 10, 600)
    w = dc.Pigeon3(a, b, c, 200)
    assert w.sizes == (20, 25, 10)
    mean = np.mean([w.w(i).mean() for i in range(200)])
    assert mean == pytest.approx(1.0, abs=0.08)
    i = 3
    assert w.w(i)[0] == w.M[0][i][dc.dense(a)[0]] * w.M[1][i][dc.dense(b)[0]] * w.M[2][i][dc.dense(c)[0]]


# ------------------------------------------------------------------------------------------------------ variants
def two_leg(wind_y=9.0, va=10.0, hours=1.0, dt=5.0):
    n = int(hours * 3600 / dt)
    v = np.r_[np.tile([va, wind_y], (n, 1)), np.tile([-va, wind_y], (n, 1))]
    t = np.arange(2 * n + 1) * dt
    pos = np.vstack([[0.0, 0.0], np.cumsum(v * dt, axis=0)])
    return t, pos[:, 0], pos[:, 1]


def test_variants_reproduce_route_numbers_of_wind_air_and_scale_one_is_identity():
    t, x, y = two_leg()
    wins, fb = {0: (0.0, 9.0), 1: (0.0, 9.0)}, (0.0, 9.0)
    row = dv.flight_variants(t, x, y, wins, fb, 0.0, 0.0)
    g, a = wa.route_numbers(t, x, y, 0.0), wa.route_numbers(t, *wa.air_positions(t, x, y, wins, fb, 0.0), 0.0)
    assert row["n_g1_W3000_T120"] == g["n_after"] == 0 and row["L_g1"] == pytest.approx(g["L_after"])
    assert row["n_a1_W3000_T120"] == a["n_after"] == 1 and row["L_a1"] == pytest.approx(a["L_after"])


def test_wind_scale_changes_the_air_route_and_the_detector_variants_order_the_counts():
    t, x, y = two_leg()
    wins, fb = {0: (0.0, 9.0), 1: (0.0, 9.0)}, (0.0, 9.0)
    row = dv.flight_variants(t, x, y, wins, fb, 0.0, 0.0)
    # wind x0.8 leaves a residual drift of 1.8 m/s: the out-and-back turns by 2 atan(10 / 1.8) = 160 deg > 120 deg (detected); x1.2 over-corrects by 1.8 m/s the other way: the same 160 deg
    assert row["n_a0.8_W3000_T120"] == 1 and row["n_a1.2_W3000_T120"] == 1
    assert row["L_a0.8"] == pytest.approx(row["L_a1.2"], rel=1e-6)  # symmetric residuals of +-1.8 m/s
    assert row["L_a0.8"] > row["L_a1"]  # the exact wind gives the shortest air route
    # a higher threshold never finds more turn-backs than a lower one
    assert row["n_a1_W3000_T140"] <= row["n_a1_W3000_T120"] <= row["n_a1_W3000_T100"]
    assert row["n_g1_W3000_T140"] <= row["n_g1_W3000_T120"] <= row["n_g1_W3000_T100"]


def test_cache_default_variants_equal_the_wind_air_cache():
    if not dv.CACHE.exists() or not list(dv.CACHE.glob("chunk_*.parquet")):
        pytest.skip("variant cache not built")
    d = dv.read_cache()
    A = d[d["kind"] == "A"].set_index("flight_id")
    air = wa.read_air().set_index("flight_id").loc[A.index]
    for mine, ref in (("n_g1_W3000_T120", "n_after_g"), ("L_g1", "L_after_g"), ("n_a1_W3000_T120", "n_after_a"), ("L_a1", "L_after_a")):
        assert np.array_equal(A[mine].to_numpy(), air[ref].to_numpy())


def test_wind_scale_json_scale_one_equals_the_frozen_wind_air_json_and_points_equal_the_cache():
    j = read("deciding_wind_scale.json")
    for k, v in j["frozen_check"].items():
        assert v["here"] == pytest.approx(v["frozen"], abs=1e-9), k
        assert v["band_here"] == pytest.approx(v["band_frozen"], abs=1e-9), k
    if not dv.CACHE.exists():
        pytest.skip("variant cache not built")
    from analyses.motion.paper import wind_terrain as wt
    d = dv.read_cache()
    A = d[d["kind"] == "A"].copy()
    t = wt.load_table(wt.flight_wind(wt.read_windows())).set_index("flight_id")
    A["terr"] = t.loc[A["flight_id"], "profile_80"].map({"lowland": "LL", "low mountains": "LM", "high mountains": "HM"}).to_numpy()
    for scale in (0.8, 1.0, 1.2):
        for terr in ("LL", "HM"):
            m = A[A["terr"] == terr]
            rate = 1e5 * m[f"n_a{scale:g}_W3000_T120"].sum() / m[f"L_a{scale:g}"].sum()
            assert j["scales"][f"a{scale:g}"]["rate"][terr]["covered"]["value"] == pytest.approx(rate, rel=1e-9)
    # the claim's reading: the ratio at the frozen scale is above 1 in every draw
    r = j["scales"]["a1"]["ratio"]["HM/LL"]["covered"]
    assert r["value"] > 1 and r["band"][0] > 1
    assert j["scales"]["a0.8"]["ratio"]["HM/LL"]["covered"]["value"] > j["scales"]["a1"]["ratio"]["HM/LL"]["covered"]["value"] > j["scales"]["a1.2"]["ratio"]["HM/LL"]["covered"]["value"]


def test_detector_json_terrain_order_and_bands():
    j = read("deciding_detector_sens.json")
    assert len(j["variants"]) == 10  # ground and air x {default, W 1500, W 6000, T 100, T 140}
    for n, v in j["variants"].items():
        r = v["rate"]
        assert r["LL"]["covered"]["value"] < r["LM"]["covered"]["value"] < r["HM"]["covered"]["value"], n
        lo, hi = v["ratio"]["HM/LL"]["covered"]["band"]
        assert lo < v["ratio"]["HM/LL"]["covered"]["value"] < hi


def test_takeoff_rate_baseline_scheme_equals_the_wind_scale_json():
    t, w = read("deciding_takeoff_rate.json"), read("deciding_wind_scale.json")
    b = t["schemes"]["pilot_day"]["a1_W3000_T120"]["rate"]["HM"]["covered"]
    assert b["value"] == pytest.approx(w["scales"]["a1"]["rate"]["HM"]["covered"]["value"], abs=1e-12)
    # the headline bands are three-factor (pilot x day x site); the comparison keeps the two-factor pilot x day scheme: same value, and its band lies inside the headline one
    h = w["scales"]["a1"]["rate"]["HM"]["covered"]["band"]
    assert h[0] <= b["band"][0] and b["band"][1] <= h[1]


# ------------------------------------------------------------------------------------------------------ alpha
def test_crossing_and_at():
    lags = [10, 100, 1000, 10000]
    q = {"value": [0.9, 0.7, 0.45, 0.3], "band": [[0.85, 0.6, 0.4, 0.2], [0.95, 0.8, 0.55, 0.45]]}
    assert da.crossing(q, lags) == {"value": 1000, "earliest_band": 1000, "latest_band": 10000}
    assert da.at(q, lags, 120)["lag"] == 100
    assert da.at(q, lags, 1e6) is None


def test_takeoff_alpha_baseline_equals_the_frozen_headline():
    parts = read("deciding_alpha_parts.json")
    if "takeoff/headline_HM/pilot_day" not in parts:
        pytest.skip("takeoff part not run")
    s = json.loads((FREEZE / "relief80dep_summary.json").read_text())["terrains"]["high"]["alpha"]["at"]["flight"]["9350"]
    q = parts["takeoff/headline_HM/pilot_day"]["alpha"]["9350"]
    assert q["value"] == pytest.approx(s["value"], abs=1e-9)
    assert s["band"][0] <= q["band"][0] and q["band"][1] <= s["band"][1]  # the headline band is three-factor; the pilot x day scheme of the comparison is narrower
    o = json.loads((FREEZE / "relief80dep_opening.json").read_text())["alpha"]
    for key, name in (("open_LL", "lowland/open"), ("open_HM", "high mountains/open")):
        if f"takeoff/{key}/pilot_day" in parts:
            q = parts[f"takeoff/{key}/pilot_day"]["alpha"]["9350"]
            ref = o[name]["alpha"]["flight"]["9350"]
            assert q["value"] == pytest.approx(ref["value"], abs=1e-9)
            assert ref["band"][0] <= q["band"][0] + 1e-9 and q["band"][1] <= ref["band"][1] + 1e-9


def test_duration_cohort_ge3h_equals_the_frozen_cohort():
    parts = read("deciding_alpha_parts.json")
    ref = json.loads((FREEZE / "relief80dep_cohort_rho.json").read_text())["cohort_3h"]
    for t in da.TERR:
        key = f"duration/3-infh/{t}"
        if key in parts and "alpha" in parts[key]:
            r = ref["cells"][f"{da.LONG[t]}/returned"]["alpha"]["flight"]["2760"]
            assert parts[key]["alpha"]["2760"]["value"] == pytest.approx(r["value"], abs=1e-9), key
            assert parts[key]["alpha"]["2760"]["band"] == pytest.approx(r["band"], abs=1e-9), key


# ------------------------------------------------------------------------------------------------------ crests
def test_rotation_null_stays_in_place_and_keeps_the_shape():
    class Mask:  # everything is inside
        def share(self, route):
            return 1.0

    r = np.column_stack([np.linspace(0, 5000, 501), 200 * np.sin(np.linspace(0, 20, 501))])
    n = dcr.rotated(r, Mask(), np.random.default_rng(3))
    assert np.allclose(n.mean(0), r.mean(0))  # the centroid does not move
    assert np.allclose(np.hypot(*np.diff(n, axis=0).T), np.hypot(*np.diff(r, axis=0).T))  # lengths of the steps are kept

    class Nowhere:
        def share(self, route):
            return 0.0

    assert dcr.rotated(r, Nowhere(), np.random.default_rng(3)) is None


def test_crest_json_internal_consistency():
    j = read("deciding_crest_match.json")
    for b, v in j["a_crest_share"].items():
        for k in ("within", "follow"):
            x = v[k]
            assert x["excess_over_rotated"]["value"] == pytest.approx(x["real"]["value"] - x["null_rotated"]["value"], abs=1e-12)
            assert x["excess_over_moved"]["value"] == pytest.approx(x["real"]["value"] - x["null_moved"]["value"], abs=1e-12)
    for name, v in j["b_memory"]["per_range"].items():
        for u in ("3000", "10000"):
            assert v[u]["diff"]["value"] == pytest.approx(v[u]["route"]["value"] - v[u]["paths"]["value"], abs=1e-12), (name, u)
    # the baseline variant of (c) is the paper's: route minus paths at 3 and 10 km of the open set
    base = j["c_variants"]["turn135_min2000"]
    assert base["3000"]["route"]["value"] == pytest.approx(j["b_memory"]["per_range"]["all"]["3000"]["route"]["value"], abs=1e-12)
    paper = json.loads((FREEZE / "relief80dep_crests.json").read_text())["memory"]["open"]["at"]
    assert base["3000"]["route"]["value"] == pytest.approx(paper["3000"]["route"]["value"], abs=1e-9)
    assert base["10000"]["paths"]["value"] == pytest.approx(paper["10000"]["paths"]["value"], abs=1e-9)


def test_alpha_parts_of_other_factors_are_redone(monkeypatch):
    """`do` skips a part that has alpha with the factors of the run (parts without `factors` are the two-factor runs of the first freeze), and runs it again otherwise."""
    calls = []

    def fake_run_agg(*a, **k):
        calls.append(1)
        raise RuntimeError("stop")

    monkeypatch.setattr(da, "run_agg", fake_run_agg)
    monkeypatch.setattr(da, "save_parts", lambda p: None)
    cur = list(fz.FACTORS)
    other = ["pilot", "day"] if cur == ["pilot", "day", "site"] else ["pilot", "day", "site"]
    parts = {"k1": {"alpha": {}, "factors": cur}, "k2": {"alpha": {}, "factors": other}, "k3": {"alpha": {}}}
    for key in ("k1", "k2", "k3"):
        da.do(parts, key, None, None, "high", None)
    assert len(calls) == (1 if cur == ["pilot", "day"] else 2)  # k2 always redone; k3 (no factors = pilot, day) redone only under three factors
    assert parts["k1"].get("alpha") == {}
