import numpy as np
import pytest

from analyses.motion.decomposition import flights as fl
from analyses.motion.model import noturn_memory as nm, run_closed as rc
from analyses.motion.unified import turnbacks as tb


def mask(inside_x, cell=1000.0, n=200):
    """Toy mask dict: n x n cells of 1 km with the west part (x < inside_x) inside, west edge 0, north edge n * cell."""
    m = np.zeros((n, n), bool)
    m[:, : int(inside_x / cell)] = True
    return {"alps": (m, 0.0, n * cell, cell), "pyrenees": (np.zeros((n, n), bool), 0.0, n * cell, cell)}


def line(x0, x1, y=100_000.0, n=50):
    return np.column_stack([np.linspace(x0, x1, n), np.full(n, y)])


def test_mountain_label_inside_outside_and_threshold():
    masks = mask(100_000.0)
    lab, sh = rc.mountain_label(masks, line(10_000, 90_000))
    assert lab == "alps" and sh["alps"] == 1.0
    lab, sh = rc.mountain_label(masks, line(110_000, 190_000))
    assert lab is None and sh["alps"] == 0.0
    # a route of 100 km with x from 0 to 100 km, mask to x < 91 km: 91% inside kept, 89% dropped
    assert rc.mountain_label(mask(91_000.0), line(0, 100_000, n=401))[0] == "alps"
    assert rc.mountain_label(mask(89_000.0), line(0, 100_000, n=401))[0] is None


def polyline(vertices, step=500.0, laps=1):
    """Coarse polyline (cs, cx, cy) with a point every `step` m along the closed polygon `vertices` run `laps` times."""
    v = np.vstack([vertices, vertices[:1]] * 1)
    pts = [v[0]]
    for _ in range(laps):
        for a, b in zip(v[:-1], v[1:]):
            n = int(round(np.hypot(*(b - a)) / step))
            pts += [a + (b - a) * (k / n) for k in range(1, n + 1)]
    p = np.array(pts)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    return s, p[:, 0], p[:, 1]


def equilateral(side=30_000.0):
    return np.array([[0.0, 0.0], [side, 0.0], [side / 2, side * np.sqrt(3) / 2]])


def test_toy_triangle_memory_and_closure():
    side = 30_000.0
    L = 3 * side
    k3 = np.array([int(side / nm.H_M)])  # lag L/3, not on the log grid of nm.KS: the estimator takes any lags
    # one lap: every pair at u = L/3 (tangent steps of 250 m) has its points on neighbouring legs, 120 degrees apart
    cs, cx, cy = polyline(equilateral(side))
    T = nm.tangents(cs, cx, cy)
    c, ok = nm.stretch_c(T, ks=k3)
    assert ok[0] and abs(c[0] + 0.5) < 0.02
    # two laps: the tangent at s + L equals the one at s, C(L) = 1 (the closure)
    cs2, cx2, cy2 = polyline(equilateral(side), laps=2)
    T2 = nm.tangents(cs2, cx2, cy2)
    ks = np.array([int(L / nm.H_M)])
    c2, ok2 = nm.stretch_c(T2, ks=ks)
    assert ok2[0] and abs(c2[0] - 1) < 1e-6
    c3, _ = nm.stretch_c(T2, ks=np.array([int(side / nm.H_M)]))
    assert abs(c3[0] + 0.5) < 1e-6


def test_turnbacks_of_out_and_back_and_corners():
    leg = 20_000.0
    n = int(leg / 500)
    x = np.r_[np.arange(n + 1) * 500.0, leg - np.arange(1, n + 1) * 500.0]
    ts, ang, idx = tb.turnbacks(x, np.zeros_like(x))
    assert len(ts) == 1 and abs(ts[0] - leg) < 1500 and abs(abs(ang[0]) - np.pi) < 1e-9
    # a sharp triangle corner (interior 30 deg, exterior turn 150 deg) counts too, a flat one (interior 90 deg) does not
    sharp = np.array([[0.0, 0.0], [40_000.0, 0.0], [40_000.0 - 30_000 * np.cos(np.pi / 6), 30_000 * np.sin(np.pi / 6)]])
    s, px, py = polyline(sharp)
    assert len(tb.turnbacks(px, py)[0]) >= 1
    s, px, py = polyline(np.array([[0.0, 0.0], [30_000.0, 0.0], [30_000.0, 30_000.0], [0.0, 30_000.0]]))
    assert len(tb.turnbacks(px, py)[0]) == 0


def test_flight_sets_cut_the_out_and_back():
    leg = 20_000.0
    n = int(leg / 500)
    x = np.r_[np.arange(n + 1) * 500.0, leg - np.arange(1, n + 1) * 500.0]
    cs = np.r_[0.0, np.cumsum(np.abs(np.diff(x)))]
    s = rc.flight_sets(cs, x, np.zeros_like(x), [leg])
    assert len(s["all"]) == 1 and len(s["noturn"]) == 2
    k30 = int(np.argmin(abs(nm.U - 30_000)))
    assert s["all"][0][0][k30] < -0.9
    assert rc.flight_sets(cs[:2], x[:2], np.zeros(2), []) is None  # 500 m route: fewer than 3 tangents


def test_groups_and_cohorts():
    assert rc.group_names("triangle", 70_000.0) == ["triangle", "closed", "triangle|50-100", "closed|50-100"]
    assert rc.group_names("Aller-Retour", 30_000.0) == ["Aller-Retour", "closed"]
    assert rc.group_names("triangle FAI", 150_000.0)[-1] == "closed|150-200"


def test_one_flight_on_a_toy_out_and_back():
    """A 40 km out-and-back (the cleaned item of a flight, local frame at 45 N, 6 E) is kept in the Alps with one turn-back."""
    rng = np.random.default_rng(1)
    m = 4000
    E = np.r_[np.linspace(0, 20_000, m // 2), np.linspace(20_000, 0, m // 2)]
    item = dict(t=np.arange(m) * 5.0, E=E, N=rng.normal(0, 20, m), z=np.full(m, 2000.0), frame=(45.0, 6.0, 0.0))
    e0, n0 = fl.lambert93(45.0, 6.0)
    m_all = np.ones((100, 100), bool)
    masks = {"alps": (m_all, e0 - 50_000, n0 + 50_000, 1000.0), "pyrenees": (np.zeros((100, 100), bool), e0 - 50_000, n0 + 50_000, 1000.0)}
    r, share = rc.one_flight(item, masks)
    assert r is not None and r["label"] == "alps" and share["alps"] == 1.0
    assert len(r["ts"]) == 1 and abs(r["ts"][0] - 20_000) < 1_500
    away = {"alps": (m_all, e0 + 200_000, n0 + 50_000, 1000.0), "pyrenees": (np.zeros((100, 100), bool), e0 + 200_000, n0 + 50_000, 1000.0)}
    r, share = rc.one_flight(item, away)
    assert r is None and share["alps"] == 0.0


def test_catalog_counts_if_disk():
    from pathlib import Path
    if not Path(rc.CATALOG).exists():
        pytest.skip("SSD_DATA not mounted")
    c = rc.catalog_table()
    assert set(c["type"]) == set(rc.TYPES) and c["flight_id"].is_unique and (c["type"] == "triangle").sum() > 50_000
    assert not (c["pilot"].str.strip() == "").any()


def test_rate_stats_band_contains_value():
    v = np.array([[2, 100e3, 1, 1, -1.9], [0, 80e3, 1, 0, 0.0], [1, 60e3, 1, 1, -0.95], [3, 90e3, 2, 2, -2.7]] * 5, float)
    r = rc.rate_stats(v, seed=1)
    assert abs(r["per_100km"]["value"] - 1e5 * 6 / 330e3) < 1e-9
    assert r["per_100km"]["band"][0] <= r["per_100km"]["value"] <= r["per_100km"]["band"][1]
    assert abs(r["mean_cos"]["value"] + 0.925) < 1e-9
