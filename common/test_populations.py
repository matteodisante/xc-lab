"""Tests of common/populations.py: the purity and profile rules on synthetic counts, the grid and the class map on synthetic flights."""

import numpy as np
import pytest

from common import populations as pop


def counts(**c):
    """One flight: grid points per code, e.g. counts(n1=10, n3=90)."""
    row = np.zeros(6)
    for k, v in c.items():
        row[int(k[1])] = v
    return row


def prof(row, purity=0.8):
    return pop.profile_table([row], purity=purity).iloc[0]


def test_pure_flights():
    assert prof(counts(n4=100))["profile"] == "high mountains"
    assert prof(counts(n3=100))["profile"] == "low mountains"
    assert prof(counts(n1=100))["profile"] == "lowland"
    assert prof(counts(n2=100))["profile"] == "lowland"


def test_plains_and_hills_merge():
    # 50 plains + 40 hills + 10 low mountains: neither of 1, 2 reaches 0.8, the merged lowland does (0.9)
    r = prof(counts(n1=50, n2=40, n3=10))
    assert r["profile"] == "lowland" and r["purity"] == pytest.approx(0.9)


def test_purity_threshold_08_and_07():
    row = counts(n3=75, n4=25)
    assert prof(row, 0.8)["profile"] == "mixed"
    assert prof(row, 0.7)["profile"] == "low mountains"
    assert prof(row, 0.7)["purity"] == pytest.approx(0.75)
    assert prof(counts(n3=80, n4=20), 0.8)["profile"] == "low mountains"  # purity exactly at the threshold counts


def test_purity_is_over_points_1_to_4():
    # 40 points of code 5 do not lower the purity of the 60 known points: 54 high / 6 low = 0.9; coverage 0.6
    r = prof(counts(n4=54, n3=6, n5=40))
    assert r["purity"] == pytest.approx(0.9) and r["coverage"] == pytest.approx(0.6) and r["profile"] == "high mountains"


def test_unknown_rule():
    assert prof(counts(n4=49, n5=51))["profile"] == "unknown"  # coverage 0.49 < 0.5
    assert prof(counts(n4=50, n5=50))["profile"] == "high mountains"  # coverage 0.5 is known
    assert prof(counts(n0=30, n5=70, n4=0))["profile"] == "unknown"
    assert prof(np.zeros(6))["profile"] == "unknown"  # no point at all
    assert prof(counts(n0=60, n3=40))["profile"] == "unknown"  # code 0 counts as not known


def test_vectorised_matches_one_by_one():
    rng = np.random.default_rng(0)
    c = rng.integers(0, 30, size=(50, 6))
    whole = pop.profile_table(c)
    for i in range(len(c)):
        assert whole.iloc[i]["profile"] == prof(c[i])["profile"]


def test_region():
    r = pop.region_of([0.9, 0.2, 0.5, 0.3, 0.6], [0.0, 0.7, 0.5, 0.1, 0.55])
    assert list(r) == ["alps", "pyrenees", "alps", "other", "alps"]


def test_grid_points_inside_segments():
    t = np.array([0.0, 25.0, 100.0, 105.0, 130.0])
    seg = np.array([0, 0, 0, 1, 1])
    x = t * 2.0
    got = list(pop.grid_points(t, seg, x))
    k0, s0, x0 = got[0]
    assert s0 == 0 and list(k0) == list(range(0, 11)) and np.allclose(x0, 20.0 * k0)  # 0 to 100 s on the 10 s grid
    k1, s1, x1 = got[1]
    assert s1 == 1 and list(k1) == [11, 12, 13] and np.allclose(x1, 20.0 * k1)  # 110, 120, 130 s: none between the segments


def test_measure_synthetic_flight():
    """A flight due east over a synthetic map: plains for x < 1000 m, high mountains after; masks empty."""
    from common.lambert import lambert93

    cls = np.full((50, 50), 4, np.uint8)
    cls[:, :5] = 1
    x0, y0 = 700_000.0, 6_600_200.0  # the point (700000 + x, 6600001) is in row 0, column x // 200
    terrain = dict(cls=cls, valid=np.ones_like(cls, bool), x0=x0, y0=y0, cell=200.0)
    x, y = lambert93(np.array([46.5]), np.array([3.0]))
    assert abs(x[0] - 700_000.0) < 1e-3 and abs(y[0] - 6_600_000.0) < 1e-3
    # the frame origin is lat0, lon0 = (46.5, 3.0); a pilot flies east at 10 m/s for 1000 s (10 s grid: 101 points, E from 0 to 10 km)
    t = np.arange(0.0, 1001.0, 1.0)
    item = dict(t=t, seg=np.zeros(len(t), int), E=10.0 * t + 50.0, N=np.zeros(len(t)) + 1.0, z=np.zeros(len(t)), frame=(46.5, 3.0, 0.0))
    masks = {"alps": (np.zeros((10, 10), bool), 0.0, 1.0, 1000.0), "pyrenees": (np.zeros((10, 10), bool), 0.0, 1.0, 1000.0)}
    rec = pop.measure(item, terrain, masks)
    n = sum(rec[f"n{c}"] for c in range(6))
    assert n == 101
    assert rec["n1"] == 10 and rec["n4"] == 90 and rec["n5"] == 1  # x = 50, 150, .. 950 m on the first five cells; the last point (10050 m) is off the 10 km map
    assert rec["length_km"] == pytest.approx(10.0, rel=0.02)
    assert rec["alps"] == 0.0 and rec["pyrenees"] == 0.0


def test_cell_class_outside():
    cls = np.full((4, 4), 3, np.uint8)
    valid = np.ones((4, 4), bool)
    valid[0, 0] = False
    terrain = dict(cls=cls, valid=valid, x0=0.0, y0=800.0, cell=200.0)
    got = pop.cell_class(terrain, [100.0, 300.0, -50.0, 100.0], [700.0, 700.0, 700.0, 900.0])
    assert list(got) == [5, 3, 5, 5]  # invalid cell, ok, west of the map, north of the map


needs_disk = pytest.mark.skipif(not (pop.MAP.exists() and pop.RUN.exists() and pop.CACHE.exists()), reason="disks not mounted or table not built")


@needs_disk
def test_known_places():
    terrain = pop.load_map()
    from common.lambert import lambert93

    for name, lat, lon, expect in (("Mont Blanc", 45.83, 6.865, 4), ("Beauce", 48.2, 1.7, {1, 2})):
        x, y = lambert93(np.array([lat]), np.array([lon]))
        c = int(pop.cell_class(terrain, x, y)[0])
        assert c in (expect if isinstance(expect, set) else {expect}), name


@needs_disk
def test_table_consistency():
    import pandas as pd

    path = pop.CACHE / "populations.parquet"
    if not path.exists():
        pytest.skip("populations.parquet not built")
    t = pd.read_parquet(path)
    assert t["flight_id"].is_unique
    assert set(t["profile_80"]) <= {"lowland", "low mountains", "high mountains", "mixed", "unknown"}
    known = t["profile_80"] != "unknown"
    assert (t.loc[known, "coverage"] >= 0.5).all() and (t.loc[~known & t["n0"].notna(), "coverage"] < 0.5).all()
    # a flight pure at 0.8 is pure at 0.7; the 0.7 profile only moves mixed flights
    pure = ~t["profile_80"].isin(["mixed", "unknown"])
    assert (t.loc[pure, "profile_70"] == t.loc[pure, "profile_80"]).all()
    p90 = ~t["profile_90"].isin(["mixed", "unknown"])  # pure at 0.9 is pure at 0.8, with the same class; only mixed and unknown differ
    assert (t.loc[p90, "profile_80"] == t.loc[p90, "profile_90"]).all()
    assert ((t["profile_90"] == "unknown") == (t["profile_80"] == "unknown")).all()
    assert t["closed"].sum() > 0 and (~t["closed"]).sum() > 0
    assert (t["group"] == (t["group_s"] > 0)).all()
    assert t["region"].isin(["alps", "pyrenees", "other"]).all()


def test_purity_090():
    assert prof(counts(n3=85, n4=15), 0.9)["profile"] == "mixed"
    assert prof(counts(n3=90, n4=10), 0.9)["profile"] == "low mountains"
    assert prof(counts(n1=45, n2=45, n3=10), 0.9)["profile"] == "lowland"  # 1 + 2 merged first
    assert prof(counts(n4=40, n5=60), 0.9)["profile"] == "unknown"
