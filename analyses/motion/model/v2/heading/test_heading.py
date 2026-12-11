"""Tests of the heading diagnosis (axis field, angle wrapping, step labels, regression recovering known coefficients on a simulated walk, JSON keys and ranges)."""

import json
from pathlib import Path

import numpy as np
import pytest

from analyses.motion.model.v2.heading import axis_field as af
from analyses.motion.model.v2.heading import heading as hd

CELL = 200.0
OUT = Path(hd.__file__).parent / "out" / "step0"


# ------------------------------------------------------------------------------------------------------------ axis field
def grid_xy(n=300):
    r, c = np.mgrid[0:n, 0:n]
    return c * CELL, -r * CELL  # row 0 is the north edge, y decreases down the rows


def stripes(phi_deg, n=300, wavelength=6000.0):
    """Parallel ridges whose crest lines run along direction phi (degrees from east, counter-clockwise)."""
    x, y = grid_xy(n)
    p = np.radians(phi_deg)
    return (300 * np.sin(2 * np.pi * (-x * np.sin(p) + y * np.cos(p)) / wavelength)).astype(np.float32)


def test_parallel_ridges_give_their_direction_and_coherence_one():
    phi, coh, en = af.structure_axis(stripes(30.0), CELL, 400.0, 3.0)
    mid = (slice(60, 240), slice(60, 240))
    d = np.degrees(np.angle(np.exp(2j * (phi[mid] - np.radians(30.0)))) / 2)  # axial difference
    assert np.abs(d).max() < 1.0
    assert coh[mid].min() > 0.95
    assert (phi[mid] >= 0).all() and (phi[mid] < np.pi).all() and (en[mid] > 0).all()


def test_ridge_direction_is_axial_and_follows_the_north_up_row_order():
    phi, _, _ = af.structure_axis(stripes(100.0), CELL, 400.0, 3.0)  # 100 deg = 100 - 180 = -80 deg: the same axis
    assert np.degrees(phi[150, 150]) == pytest.approx(100.0, abs=1.0)


def test_radial_bump_has_no_coherence_at_its_centre():
    x, y = grid_xy()
    r2 = (x - 150 * CELL) ** 2 + (y + 150 * CELL) ** 2
    dem = (1000 * np.exp(-r2 / (2 * 3000.0 ** 2))).astype(np.float32)
    _, coh, _ = af.structure_axis(dem, CELL, 400.0, 3.0)
    assert coh[150, 150] < 0.1
    assert coh[150, 150 + 25] > coh[150, 150]  # off-centre the slope has a direction again


def test_nan_island_is_nan_and_does_not_pull_its_surroundings():
    dem = stripes(30.0)
    dem[140:160, 140:160] = np.nan  # a 4 km lake
    phi, coh, _ = af.structure_axis(dem, CELL, 400.0, 3.0)
    assert np.isnan(phi[150, 150]) and np.isnan(coh[150, 150])
    ring = phi[130:170, 163:167]  # 600 m beside the lake
    ok = np.isfinite(ring)
    assert ok.mean() > 0.9
    assert np.abs(np.degrees(np.angle(np.exp(2j * (ring[ok] - np.radians(30)))) / 2)).max() < 3.0


def test_axis_field_sampling_off_the_grid_is_nan(tmp_path):
    f = af.folder(3.0, root=tmp_path)
    f.mkdir(parents=True)
    np.save(f / "phi.npy", np.full((10, 10), 1.0, np.float32))
    np.save(f / "coh.npy", np.full((10, 10), 0.5, np.float32))
    F = af.AxisField(3.0, root=tmp_path)
    phi, coh = F.at([F.x0 + 300, F.x0 - 5000], [F.y0 - 300, F.y0 - 300])
    assert phi[0] == pytest.approx(1.0) and coh[0] == pytest.approx(0.5)
    assert np.isnan(phi[1])


# ------------------------------------------------------------------------------------------------------------ small pieces
def test_wrap_is_in_minus_pi_pi():
    assert hd.wrap(3 * np.pi / 2) == pytest.approx(-np.pi / 2)
    assert hd.wrap(-3 * np.pi / 2) == pytest.approx(np.pi / 2)
    assert hd.wrap(np.pi) == pytest.approx(np.pi)
    assert hd.wrap(0.3 + 4 * np.pi) == pytest.approx(0.3)


def test_glide_fraction_counts_the_time_inside_the_phases():
    starts, ends = np.array([0.0, 100.0]), np.array([50.0, 200.0])
    f = hd.glide_fraction(np.array([0.0, 40.0, 60.0, 90.0, 300.0]), np.array([50.0, 60.0, 90.0, 150.0, 400.0]), starts, ends)
    assert f == pytest.approx([1.0, 0.5, 0.0, 50 / 60, 0.0])


def test_lag_sums_of_a_straight_route_are_one_and_short_routes_skip_long_lags():
    n = 300
    T = np.tile([1.0, 0.0], (n, 1))
    S, N = hd.lag_sums(T)
    ok = N > 0
    assert (S[ok] / N[ok] == pytest.approx(1.0))
    assert ok[hd.K10] and not ok[hd.K80]  # 75 km route: the 80 km lag needs 100 km of route
    assert (N == 0).sum() > 0


def test_cut_part_starts_at_the_departure_and_stops_at_the_end_index():
    cs = np.arange(0.0, 10000, 500.0)
    x, y, t = cs.copy(), np.zeros_like(cs), cs / 10
    s, px, py, pt = hd.cut_part(cs, x, y, t, 1250.0, 8)
    assert s[0] == 1250 and px[0] == pytest.approx(1250) and pt[0] == pytest.approx(125) and s[-1] == 4000
    assert hd.cut_part(cs, x, y, t, 99999.0) is None


# ------------------------------------------------------------------------------------------------------------ regression on a simulated walk
class StripeField:
    """Terrain axis alternating 30 deg / 120 deg every 20 km in x, coherence 1."""

    def at(self, x, y):
        x = np.asarray(x, float)
        return np.where(np.floor(x / 20000.0).astype(int) % 2 == 0, np.radians(30.0), np.radians(120.0)), np.ones_like(x)


def simulate(a_n, a_w, D, theta_w, n_flights=250, n_steps=300, ds_km=0.5, seed=1):
    """Summed feature vector of flights with d theta = - a_w sin(theta - theta_w) ds - a_n sin 2(theta - phi(x)) ds + sqrt(2 D ds) xi, a step every ds_km, all of it glide, wind 5 m/s."""
    rng = np.random.default_rng(seed)
    F = StripeField()
    V = np.zeros(hd.NFEAT)
    wx, wy = 5 * np.cos(theta_w), 5 * np.sin(theta_w)
    win = (np.arange(8), np.full(8, 3.0), np.full(8, wx), np.full(8, wy))
    for _ in range(n_flights):
        th = rng.uniform(0, 2 * np.pi)
        p = np.array([rng.uniform(0, 4e4), rng.uniform(0, 4e4)])
        pts, ths = [p.copy()], []
        for _ in range(n_steps):
            ths.append(th)
            p = p + ds_km * 1e3 * np.array([np.cos(th), np.sin(th)])
            pts.append(p.copy())
            phi = F.at(p[0:1], p[1:2])[0][0]
            th = th - a_w * np.sin(th - theta_w) * ds_km - a_n * np.sin(2 * (th - phi)) * ds_km + np.sqrt(2 * D * ds_km) * rng.normal()
        pts = np.array(pts)
        s = np.arange(len(pts)) * ds_km * 1e3
        t = np.arange(len(pts)) * 60.0
        v = hd.part_vector(s, pts[:, 0], pts[:, 1], t, np.zeros(0), (pts[0, 0], pts[0, 1]), 0.0, (np.array([-1.0]), np.array([1e9])), win, {hd.MAIN: F}, np.random.default_rng(rng.integers(1e9)))
        V += v
    return V


def test_regression_recovers_the_known_coefficients_and_the_rotated_null_has_none():
    a_n, a_w, D = 0.30, 0.20, 0.03
    V = simulate(a_n, a_w, D, np.radians(70.0))
    ds = float(hd.get(V, "ds")[0, 0] / hd.get(V, "ds")[0, 1] / 1e3)
    assert ds == pytest.approx(0.5, abs=0.02)
    c = hd.coefficients(V[None], ds)
    both, null = c["both/data"], c["both/null"]
    assert both["a_n"][0] == pytest.approx(a_n, rel=0.15)
    assert both["a_w"][0] == pytest.approx(a_w, rel=0.15)
    assert both["D"][0] == pytest.approx(D, rel=0.15)
    assert abs(null["a_n"][0]) < 0.05 and abs(null["a_w"][0]) < 0.05
    assert c["terrain/data"]["a_n"][0] > 0.2  # each regressor alone is still clearly positive
    lag2 = hd.coefficients(V[None], float(hd.get(V, "ds")[1, 0] / hd.get(V, "ds")[1, 1] / 1e3), lag=2)["both/data"]
    assert 0.3 * a_n < lag2["a_n"][0] < 0.7 * a_n and 0.3 * a_w < lag2["a_w"][0] < 0.95 * a_w  # without any noise the lag-2 control recovers about half: the heading decorrelates over its 1.5 km


def test_order_parameter_of_a_walk_along_the_axis_is_one_and_across_it_minus_one():
    F = StripeField()
    xm = np.full(5, 1000.0)
    ones = np.ones(5)
    phi, coh = F.at(xm, xm)
    along, _ = hd.order_sums(np.full(5, np.radians(30.0)), ones, phi, coh, np.ones(5, bool))
    across, _ = hd.order_sums(np.full(5, np.radians(120.0)), ones, phi, coh, np.ones(5, bool))
    assert along[0, 3, 0] / along[0, 3, 1] == pytest.approx(1.0)
    assert across[0, 3, 0] / across[0, 3, 1] == pytest.approx(-1.0)


# ------------------------------------------------------------------------------------------------------------ the JSON of the run
def result():
    for name in ("step0_heading.json", "step0_heading_sample0.02.json"):
        if (OUT / name).exists():
            return json.loads((OUT / name).read_text())
    pytest.skip("no step0 JSON (run the summary stage)")


def test_json_keys_and_ranges():
    R = result()
    for k in ("params", "M1", "M2", "M3", "M4", "coverage"):
        assert k in R
    for pop in ("open", "outward"):
        for code in hd.TERRAINS:
            for g, d in R["M1"][pop][code].items():
                C = [x for x in d["C"] if x is not None]
                assert all(-1.0001 <= x <= 1.0001 for x in C) and 0 <= d["R2"]["value"] <= 1
                assert len(d["C"]) == len(hd.KS) and set(d["C_at_km"]) == {"10", "40", "80"}
            m3 = R["M3"][pop][code]["sigma"]
            assert set(m3) == {"1.5", "3", "6"} and len(m3["3"]["all"]["dS_by_coherence"]) == 4
            assert -1 <= m3["3"]["all"]["dS"]["value"] <= 1 and 0.5 < R["M3"][pop][code]["sigma"]["3"]["share_on_dem"]["data"] <= 1
            mod = R["M4"][pop][code]["models"]
            assert {"terrain/data", "terrain/null", "wind/data", "wind/null", "both/data", "both/null"} <= set(mod)
            assert mod["terrain/data"]["D"]["value"] > 0 and len(R["M4"][pop][code]["drift_vs_psi"]["data"]["value"]) == hd.NB_BIN
    for code, cl in R["M2"].items():
        for k, d in cl.items():
            assert -1 <= d["cos_beta_heading"]["value"] <= 1 and 0 <= d["share_within_45_heading"]["value"] <= 1
