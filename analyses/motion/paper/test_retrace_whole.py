"""Tests of retrace_whole.py: synthetic routes with a known answer, and checks of the cache and the JSON (skipped when the disk or the JSON is not there)."""

import json
from pathlib import Path

import numpy as np
import pytest

from analyses.motion.paper import retrace_whole as rw

JSON = Path(__file__).parent / "out" / "retrace_whole.json"
L = 30000.0


def route(back_y):
    """East along y = bulge(x) to x = L, then back along y = back_y(x); polyline every 500 m (the coarse route). bulge(x) = 5 km * sin(pi x / L)."""
    xo = np.arange(0.0, L + 1, 500.0)
    xb = xo[::-1][1:]
    x = np.r_[xo, xb]
    y = np.r_[5000.0 * np.sin(np.pi * xo / L), back_y(xb)]
    cs = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    return cs, x, y


def shares(cs, x, y):
    s_far, out, back, O, F = rw.split_route(cs, x, y)
    return s_far, rw.track_shares(out, back, O, F)


def test_split_puts_the_cut_at_the_farthest_point():
    cs, x, y = route(lambda xb: 5000.0 * np.sin(np.pi * xb / L))
    s_far, out, back, O, F = rw.split_route(cs, x, y)
    assert F == pytest.approx([L, 0.0], abs=rw.STEP_M) and O == pytest.approx([0.0, 0.0])
    assert s_far == pytest.approx(cs[len(cs) // 2], abs=rw.STEP_M)
    assert np.allclose(out[0], O) and np.allclose(out[-1], F)
    assert len(back) == pytest.approx((cs[-1] - s_far) / rw.STEP_M, abs=1)  # one point every 100 m, F itself left out


def test_exact_retrace_off_axis_scores_one_and_its_mirror_almost_zero():
    cs, x, y = route(lambda xb: 5000.0 * np.sin(np.pi * xb / L))
    _, (data, null) = shares(cs, x, y)
    assert data == pytest.approx(1.0)
    assert null < 0.15  # the mirrored bulge is 10 km from the way out except within ~1 km of the two ends


def test_way_back_on_the_other_side_has_null_above_data():
    cs, x, y = route(lambda xb: -5000.0 * np.sin(np.pi * xb / L))
    _, (data, null) = shares(cs, x, y)
    assert null == pytest.approx(1.0)  # its mirror is the way out
    assert data < 0.15


def test_straight_out_and_back_on_the_axis_has_data_equal_null():
    n = int(L / 500)
    x = np.r_[np.arange(n + 1) * 500.0, L - np.arange(1, n + 1) * 500.0]
    y = np.zeros(len(x))
    cs = np.r_[0.0, np.cumsum(np.abs(np.diff(x)))]
    _, (data, null) = shares(cs, x, y)
    assert data == null == pytest.approx(1.0)


def test_mirror_is_an_involution_that_keeps_the_distance_from_the_axis():
    rng = np.random.default_rng(3)
    O, F = np.array([1000.0, 2000.0]), np.array([4000.0, 6000.0])
    p = rng.uniform(-5000, 9000, (50, 2))
    m = rw.mirror(p, O, F)
    assert np.allclose(rw.mirror(m, O, F), p)
    u = (F - O) / np.hypot(*(F - O))
    nrm = np.array([-u[1], u[0]])
    assert np.allclose((p - O) @ nrm, -(m - O) @ nrm) and np.allclose((p - O) @ u, (m - O) @ u)


def test_short_or_one_way_routes_are_not_measured():
    x = np.arange(0.0, 3000.0, 100.0)  # straight out, nothing after the farthest point
    assert rw.split_route(x, x, np.zeros_like(x)) is None
    x = np.arange(0.0, 400.0, 100.0)
    assert rw.split_route(x, x, np.zeros_like(x)) is None


def straight_track(n=61):
    s = np.arange(n) * 500.0
    return s, s.copy(), np.zeros(n)  # arc, x, y: a straight way out of 30 km


def test_climbs_on_the_same_places_share_one_and_a_slid_climb_misses_them():
    cs, x, y = straight_track()
    rng = np.random.default_rng(0)
    arc = np.array([10000.0, 31000.0])  # a climb of the way out at 10 km, one on the way back (arc after s_far = 30 km) at the same place
    cx, cy = np.array([10000.0, 10000.0]), np.array([0.0, 0.0])
    nb, na, data, null = rw.climb_shares(cs, x, y, 30000.0, arc, cx, cy, rng)
    assert (nb, na) == (1, 1)
    assert np.allclose(data, 1.0)
    assert np.allclose(null, 0.0)  # slid by 2-10 km, never back within 500 m of 10 km


def test_climbs_in_the_corridor_but_not_in_the_same_place_have_data_zero_null_high():
    cs, x, y = straight_track(201)  # 100 km straight way out
    s_far = 100000.0
    out_arc = np.arange(150.0, s_far, 300.0)
    back_arc = out_arc[:200] + s_far * 2  # arcs after s_far; the positions are what matters
    pos_out = np.column_stack([out_arc, np.zeros_like(out_arc)])
    pos_back = np.column_stack([out_arc[:200] + 150.0, np.zeros(200)])  # on the track, 150 m from a way-out climb
    arc = np.r_[out_arc, back_arc]
    cx, cy = np.r_[pos_out[:, 0], pos_back[:, 0]], np.r_[pos_out[:, 1], pos_back[:, 1]]
    nb, na, data, null = rw.climb_shares(cs, x, y, s_far, arc, cx, cy, np.random.default_rng(1))
    assert np.allclose(data, 1.0)
    assert null[0] > 0.85  # slid climbs stay on the track: the corridor is kept, the null is high where the density is
    cy_off = np.r_[pos_out[:, 1], pos_back[:, 1] + 2000.0]
    _, _, data2, null2 = rw.climb_shares(cs, x, y, s_far, arc, cx, cy_off, np.random.default_rng(1))
    assert np.allclose(data2, 0.0) and np.allclose(null2, 0.0)  # 2 km beside the track: no climb of the way out within 1 km


def test_a_flight_without_climbs_on_a_side_has_no_climb_share():
    cs, x, y = straight_track()
    arc = np.array([5000.0, 8000.0])  # both on the way out
    nb, na, data, null = rw.climb_shares(cs, x, y, 15000.0, arc, np.array([5000.0, 8000.0]), np.zeros(2), np.random.default_rng(0))
    assert (nb, na) == (2, 0) and np.isnan(data).all() and np.isnan(null).all()


# --- the donor null ------------------------------------------------------------------------------------------------------------------------

def test_normalisation_is_exact_and_maps_back():
    rng = np.random.default_rng(7)
    O, F = np.array([1000.0, -2000.0]), np.array([31000.0, 17000.0])
    p = rng.uniform(-5000, 40000, (60, 2))
    z = rw.normalise(p, O, F)
    assert np.allclose(rw.normalise(O[None], O, F), [[0.0, 0.0]]) and np.allclose(rw.normalise(F[None], O, F), [[1.0, 0.0]])
    assert np.allclose(rw.denormalise(z, O, F), p)
    D = np.hypot(*(F - O))
    assert np.allclose(np.hypot(z[:, 0], z[:, 1]) * D, np.hypot(*(p - O).T))  # distances from O scale by 1 / D
    assert np.allclose(rw.denormalise(z, O, F + 0.0)[:, 0], p[:, 0])


def test_normalised_geometry_of_a_flight_maps_back_to_its_split_route():
    cs, x, y = route(lambda xb: 5000.0 * np.sin(np.pi * xb / L))
    s_far, out, back, O, F = rw.split_route(cs, x, y)
    D, out_n, back_n = rw.flight_geom(cs, x, y)
    assert D == pytest.approx(np.hypot(*(F - O)), rel=1e-6)
    assert out_n.dtype == np.float32 and back_n.dtype == np.float32
    assert np.allclose(rw.denormalise(back_n.astype(float), O, F), back, atol=1.0)  # float32 of values of order 1: ~ metres at most
    assert np.allclose(rw.denormalise(out_n[-1:].astype(float), O, F), F, atol=1.0) and np.allclose(out_n[0], [0.0, 0.0])
    assert abs(np.diff(rw.denormalise(out_n.astype(float), O, F)[:-2], axis=0)).max() < 150  # the stored way out is every 100 m (excluding the last piece)


def own_frame(back_y):
    cs, x, y = route(back_y)
    D, out_n, back_n = rw.flight_geom(cs, x, y)
    return D, out_n.astype(float), back_n.astype(float)


def test_a_donor_identical_to_the_flights_own_way_back_gives_null_equal_data():
    D, out_n, back_n = own_frame(lambda xb: 5000.0 * np.sin(np.pi * xb / L))
    data = rw.share_within(out_n, back_n, rw.TOL_M / D)
    assert data == pytest.approx(1.0)
    assert rw.donor_null(out_n, D, [back_n, back_n, back_n], [False, False, False]) == pytest.approx(data)
    D, out_n, back_n = own_frame(lambda xb: 2500.0 * np.sin(np.pi * xb / L))  # a partly overlapping way back: null of itself is still its own data
    data = rw.share_within(out_n, back_n, rw.TOL_M / D)
    assert 0.0 < data < 1.0
    assert rw.donor_null(out_n, D, [back_n], [False]) == pytest.approx(data)


def test_a_donor_far_from_the_way_out_gives_null_near_zero_and_the_flip_matters():
    D, out_n, back_n = own_frame(lambda xb: 5000.0 * np.sin(np.pi * xb / L))
    far = back_n + np.array([0.0, 5000.0 / D])  # 5 km beside the way out, same length and shape
    assert rw.donor_null(out_n, D, [far], [False]) < 0.05
    flipped = back_n * np.array([1.0, -1.0])  # the other side of the axis: 10 km from the way out except near the ends
    assert rw.donor_null(out_n, D, [flipped], [False]) < 0.15
    assert rw.donor_null(out_n, D, [flipped], [True]) == pytest.approx(1.0)  # flipping the flipped donor gives the way out back
    assert rw.donor_null(out_n, D, [back_n, flipped], [False, True]) == pytest.approx(1.0)


def test_the_donor_tolerance_is_in_metres_of_the_flight_not_of_the_donor():
    D, out_n, back_n = own_frame(lambda xb: 5000.0 * np.sin(np.pi * xb / L))
    near = back_n + np.array([0.0, 800.0 / D])  # 800 m beside the way out of the flight: within 1 km
    assert rw.donor_null(out_n, D, [near], [False]) > 0.95
    assert rw.donor_null(out_n, 2.0 * D, [near], [False]) < rw.donor_null(out_n, D, [near], [False])  # the same normalised offset is 1.6 km for a flight twice as long


def test_donors_are_of_the_same_cell_within_the_length_ratio_and_not_the_flight_itself():
    rng = np.random.default_rng(0)
    n = 400
    cells = rng.choice(np.array(["lowland", "high mountains/alps", "high mountains/pyrenees"]), n)
    D = rng.uniform(5000.0, 80000.0, n)
    for i in (0, 5, 77, 399):
        don = rw.pick_donors(cells, D, i, rng=np.random.default_rng(i))
        assert len(don) == rw.N_DONORS == len(set(don.tolist())) and i not in don
        assert (cells[don] == cells[i]).all()
        assert ((D[don] / D[i] >= rw.D_RATIO[0]) & (D[don] / D[i] <= rw.D_RATIO[1])).all()
        again = rw.pick_donors(cells, D, i, rng=np.random.default_rng(i))
        assert np.array_equal(don, again)  # seeded: reproducible


def test_fewer_donors_than_k_are_all_used_and_none_gives_an_empty_list():
    cells = np.array(["a", "a", "a", "b", "a"])
    D = np.array([10.0, 12.0, 9.0, 10.0, 30.0])
    don = rw.pick_donors(cells, D, 0, rng=np.random.default_rng(0))
    assert don.tolist() == [1, 2]  # 3 is another cell, 4 is 3 times longer
    assert len(rw.pick_donors(cells, D, 3, rng=np.random.default_rng(0))) == 0
    assert len(rw.pick_donors(cells, D, 4, rng=np.random.default_rng(0))) == 0
    D2 = np.array([100.0, 75.0, 133.0, 74.9, 133.1])  # the ends of the ratio range are inside
    cells2 = np.array(["a"] * 5)
    assert rw.pick_donors(cells2, D2, 0, rng=np.random.default_rng(0)).tolist() == [1, 2]


def test_weighted_mean_and_the_difference_is_taken_on_the_same_draw():
    rng = np.random.default_rng(5)
    n = 40
    null = rng.uniform(0, 1, n)
    data = null + 0.1  # data - null = 0.1 for every flight
    W = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=200).astype(float)])
    assert rw.weighted_means(W, data)[0] == pytest.approx(data.mean())
    blk = rw.cell_block(W, data, null)
    assert blk["n_flights"] == n
    assert blk["diff"]["value"] == pytest.approx(0.1) and blk["diff"]["band"] == pytest.approx([0.1, 0.1])  # same draw: no spread
    assert blk["data"]["band"][1] - blk["data"]["band"][0] > 0.05  # while the marginal band has one
    assert blk["data"]["value"] == pytest.approx(data.mean())


# --- the cache and the JSON ----------------------------------------------------------------------------------------------------------

disk = pytest.mark.skipif(not rw.CACHE.exists() or not rw.tr.CACHE.exists(), reason="disk or retrace_whole cache not available")


@disk
def test_cache_flights_are_the_returned_flights_of_the_population_and_recomputed_rows_agree():
    fl, cell, sel = rw.flights_table()
    files = sorted(rw.CACHE.glob("rows_chunk_*.npz"))
    X = np.load(files[0])["X"]
    if not len(X):
        pytest.skip("first chunk has no flight")
    gi = X[:, rw.COLS.index("gi")].astype(int)
    assert sel[gi].all()
    import pandas as pd

    from analyses.motion.paper import departure as dp

    rho = pd.read_parquet(dp.RHO, columns=["rho"])["rho"].to_numpy()
    assert (rho[gi] < 0.2).all()
    # recompute three flights from the turn-back cache and the climbs cache
    chunks = rw.rc.chunk_files()
    z = np.load(chunks[0])
    oc = np.r_[0, np.cumsum(z["n_coarse"])]
    cl = np.load(rw.tr.CACHE / f"climbs_{Path(chunks[0]).stem}.npz")
    runs = {int(g): (a, b) for g, a, b in zip(*rw.tr._runs(cl["flight"]))}
    for row in X[:3]:
        g = int(row[0])
        a, b = oc[g], oc[g + 1]
        c = runs.get(g)
        climbs = None if c is None else (cl["arc"][c[0]:c[1]], cl["x"][c[0]:c[1]], cl["y"][c[0]:c[1]])
        again = rw.flight_row(g, z["cs"][a:b].astype(float), z["lx"][a:b], z["ly"][a:b], climbs, np.random.default_rng([rw.SEED, g]))
        assert np.allclose(again, row, equal_nan=True)


@disk
def test_geom_cache_agrees_with_the_rows_and_a_recomputed_flight():
    fl, cell, sel = rw.flights_table()
    z = np.load(sorted(rw.CACHE.glob("geom_chunk_*.npz"))[0])
    X = np.load(sorted(rw.CACHE.glob("rows_chunk_*.npz"))[0])["X"]
    assert np.array_equal(z["gi"], X[:, 0].astype(int))
    assert np.array_equal(z["n_back"], X[:, rw.COLS.index("n_back")].astype(int))  # same way back as the rows
    chunks = rw.rc.chunk_files()
    c = np.load(chunks[0])
    oc = np.r_[0, np.cumsum(c["n_coarse"])]
    g = int(z["gi"][0])
    D, out_n, back_n = rw.flight_geom(c["cs"][oc[g]:oc[g + 1]].astype(float), c["lx"][oc[g]:oc[g + 1]], c["ly"][oc[g]:oc[g + 1]])
    assert D == pytest.approx(z["D"][0]) and np.array_equal(out_n, z["out"][:z["n_out"][0]]) and np.array_equal(back_n, z["back"][:z["n_back"][0]])
    old = X[0, rw.COLS.index("track_data")]
    assert rw.share_within(out_n.astype(float), back_n.astype(float), rw.TOL_M / D) == pytest.approx(old, abs=0.03)  # 100 m instead of 50 m way out and float32: a slight change


@pytest.mark.skipif(not JSON.exists() or not rw.CACHE.exists() or not (rw.CACHE / "donor_null.npz").exists(), reason="retrace_whole.json not built")
def test_json_values_are_the_plain_means_of_the_cache_rows():
    res = json.loads(JSON.read_text())
    X, _, _ = rw.load_rows()
    dn = np.load(rw.CACHE / "donor_null.npz")
    fl, cell, sel = rw.flights_table()
    col = {k: X[:, i] for i, k in enumerate(rw.COLS)}
    gi = col["gi"].astype(int)
    pos = {int(g): k for k, g in enumerate(dn["gi"])}
    p = np.array([pos[g] for g in gi])
    t_data, t_null, n_don = dn["track_data"][p], dn["track_donor"][p], dn["n_donors"][p]
    cells = cell[gi]
    assert res["params"]["flights_measured"] == len(X) and len(X) <= sel.sum()
    assert res["params"]["flights_with_fewer_than_k_donors"] == (n_don < rw.N_DONORS).sum()
    assert (dn["D"] > 0).all() and (t_data >= 0).all() and (t_data <= 1).all()
    for name, members in rw.GROUPS.items():
        m = np.isin(cells, members) & (n_don > 0)
        t = res["track"][name]
        assert t["n_flights"] == m.sum() and t["n_flights"] + t["n_dropped_no_donor"] == np.isin(cells, members).sum()
        assert t["data"]["value"] == pytest.approx(t_data[m].mean()) and t["null"]["value"] == pytest.approx(t_null[m].mean())
        assert t["diff"]["value"] == pytest.approx(t["data"]["value"] - t["null"]["value"])
        mi = res["track_mirror"][name]
        assert mi["data"]["value"] == pytest.approx(col["track_data"][m].mean()) and mi["null"]["value"] == pytest.approx(col["track_null"][m].mean())
        for r, key in ((500, "climbs_500"), (1000, "climbs_1000")):
            ok = np.isin(cells, members) & np.isfinite(col[f"c{r}_data"])
            e = res[key][name]
            assert e["n_flights"] == ok.sum()
            assert e["data"]["value"] == pytest.approx(col[f"c{r}_data"][ok].mean()) and e["null"]["value"] == pytest.approx(col[f"c{r}_null"][ok].mean())
        for key in ("track", "track_mirror", "climbs_500", "climbs_1000"):
            for k in ("data", "null", "diff"):
                lo, hi = res[key][name][k]["band"]
                assert lo <= hi
        assert res["way_out_distance_from_axis_km"][name]["median_over_flights_of_median_abs_y_km"] > 0
    hm = res["track"]["high mountains"]["n_flights"]
    assert hm == res["track"]["high mountains/alps"]["n_flights"] + res["track"]["high mountains/pyrenees"]["n_flights"]
