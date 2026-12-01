from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from analyses.motion.against import crest_clock as cc
from analyses.motion.against import pairing as P


def straight_crests(lengths, step=10.0):
    """Straight crest paths along x, one under the other 100 km apart, points every `step` m."""
    xy, off, path = [], [0], []
    for i, n in enumerate(lengths):
        pts = np.column_stack([step * np.arange(n), np.full(n, 1e5 * i)])
        xy.append(pts)
        off.append(off[-1] + n)
        path.append(np.full(n, i))
    xy, off, path = np.concatenate(xy), np.array(off), np.concatenate(path)
    length = (np.diff(off) - 1) * step
    order = np.argsort(length, kind="stable")
    return SimpleNamespace(xy=xy, off=off, path=path, length=length, tree=cKDTree(xy), tangent=np.tile([1.0, 0.0], (len(xy), 1)),
                           at_least=lambda m: order[np.searchsorted(length[order], m, side="left"):])


def test_pair_signs_the_side_and_names_the_path():
    crests = straight_crests([200, 200])
    route = np.array([[500.0, 50.0], [800.0, -30.0], [500.0, 1e5 + 20.0]])
    d, path = P.pair(crests, route)
    assert np.allclose(d, [50, -30, 20]) and path.tolist() == [0, 0, 1]


def test_holds_absorb_the_short_switches():
    ids = np.r_[np.zeros(30), np.ones(5), np.zeros(30), np.full(40, 2)].astype(int)
    assert P.holds(ids, 20).tolist() == [65, 40]
    assert P.holds(ids, 1).tolist() == [30, 5, 30, 40]
    assert P.holds(np.zeros(7, int), 20).tolist() == [7]


def test_row_of_a_route_parallel_to_a_crest():
    crests = straight_crests([2000])
    route = np.column_stack([10.0 * np.arange(300), np.full(300, 150.0)])
    row = P.route_row(crests, route)
    assert row.shape == (P.COLUMNS,) and row[P.SLICE["hist"]].sum() == 300
    s = row[P.SLICE["scalars"]]
    assert s[0] == 300 and s[1] == 0 and s[2] == 3000.0  # one run, held from end to end
    assert row[P.SLICE["hold"]].sum() == 0
    n, total = row[P.SLICE["pull_n"]], row[P.SLICE["pull_sum"]]
    assert n.sum() == 300 - 100 and n[P.counts([150.0], P.PULL_EDGES).argmax()] == 200 and np.allclose(total, 0)


def test_pull_of_a_route_that_leaves_the_crest():
    crests = straight_crests([2000])
    route = np.column_stack([10.0 * np.arange(300), 2.0 * 10.0 * np.arange(300)])  # |d| grows 20 m per step
    row = P.route_row(crests, route)
    n, total = row[P.SLICE["pull_n"]], row[P.SLICE["pull_sum"]]
    assert np.isclose(total.sum() / n.sum(), 100 * 20.0)


def test_heading_towards_and_along_a_crest():
    crests = straight_crests([2000])
    towards = np.column_stack([np.full(100, 5000.0), 2000.0 - 10.0 * np.arange(100)])  # straight at the crest, from 2 km to 1 km
    along = np.column_stack([10.0 * np.arange(300), np.full(300, 150.0)])
    for route, cos in ((towards, 1.0), (along, 0.0)):
        row = P.route_row(crests, route)
        head = row[P.SLICE["head"]].reshape(P.N_P, P.N_C)
        assert head.sum() == len(route) - 1 and np.isclose(row[P.SLICE["head_sum"]].sum() / head.sum(), cos)
    assert head.sum(0).argmax() == np.digitize(0.0, P.COS_EDGES) - 1


def test_null_route_keeps_the_shape_and_respects_the_mask():
    mask = P.Mask(np.ones((100, 100), bool), 0.0, 100e3, 1000.0)
    route = np.column_stack([10.0 * np.arange(500), 5.0 * np.sin(np.arange(500) / 20)])
    got = P.null_route(route, mask, np.random.default_rng(1))
    assert got is not None and np.allclose(np.diff(got, axis=0) ** 2 @ [1, 1], np.diff(route, axis=0) ** 2 @ [1, 1])
    assert mask.share(got) >= P.MIN_MASK
    small = P.Mask(np.ones((3, 3), bool), 0.0, 3000.0, 1000.0)
    assert P.null_route(route, small, np.random.default_rng(1)) is None  # a 5 km route does not fit 3 km


def test_draw_takes_a_path_long_enough_and_a_start_that_fits():
    crests = straight_crests([100, 300, 1000])  # 990, 2990, 9990 m
    assert cc.draw(crests, 10001.0, np.random.default_rng(0)) is None
    path, start, forward = cc.draw(crests, 2000.0, np.random.default_rng(0), 500)
    assert set(path) == {1, 2} and (start >= 0).all() and (start <= crests.length[path] - 2000.0).all() and set(forward) == {True, False}


def test_crest_clock_on_a_straight_path_is_the_clock():
    crests = straight_crests([1000])
    clock = np.r_[0, np.cumsum(np.full(100, 5.0)), np.full(20, 500.0)]  # 100 s at 5 m/s, then still
    x = cc.crest_clock(crests, clock, np.random.default_rng(3), 4)
    assert x.shape == (4, len(clock), 2)
    run = np.hypot(*(x - x[:, :1]).transpose(2, 0, 1))
    assert np.allclose(run, clock)  # distance from the start is S(t), either way along the path
    assert cc.crest_clock(crests, np.array([0.0, 20000.0]), np.random.default_rng(3)) is None


def test_quantiles_interpolate_inside_a_bin():
    from analyses.motion.against import aggregate_pairing as ap
    c = ap.cdf(np.array([[0.0, 10.0, 10.0]]))  # all the mass in the bins [1, 2) and [2, 3), half each
    assert np.allclose(ap.quantiles(c, np.array([0.0, 1.0, 2.0, 3.0]), (0.25, 0.5, 0.75))[0], [1.5, 2.0, 2.5])


def test_no_path_share_counts_the_pieces_that_enter_each_lag():
    from analyses.motion.against import aggregate_clock as ac
    from analyses.motion.decomposition import sums
    meta = dict(T=np.array([100.0, 100.0, 5000.0, 5000.0]), n_glides=np.array([1, 1, 1, 0]), has_path=np.array([True, False, False, False]))
    enter, missing = ac.no_path_by_lag(meta)
    j = list(sums.LAGS).index(60)
    assert enter[j] == 3 and missing[j] == 2  # the piece without a glide is not counted
    j = list(sums.LAGS).index(2760)
    assert enter[j] == 1 and missing[j] == 1  # only the 5000 s piece with a glide reaches 2760 s (T >= 2760 / 0.8)
