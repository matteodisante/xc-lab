import heapq

import numpy as np
from scipy.spatial import cKDTree

from analyses.motion.against import network as nw

STEP = nw.STEP_M


def chain(points):
    """Network edges along consecutive points."""
    n = len(points)
    return np.c_[np.arange(n - 1), np.arange(1, n)]


def line(n, angle=0.0, start=(0.0, 0.0)):
    t = STEP * np.arange(n)
    return np.c_[start[0] + t * np.cos(angle), start[1] + t * np.sin(angle)]


def run_explore(net, origins, umax=1e5, nbins=400):
    o = np.asarray(origins, np.int64)
    acc = np.zeros((1, nbins + 1, 2))
    nw.explore(net.pos, net.indptr, net.nbr, net.wt, o, np.zeros(len(o), np.int64), umax, STEP, nbins, nw.CHORD, acc)
    return acc[0]


def y_network(arm=100, half_angle=np.radians(30)):
    """A stem along -x ending at the junction (0, 0) and two arms leaving it at +-half_angle from +x, `arm` points each (the junction is point `arm`)."""
    stem = np.c_[-STEP * np.arange(arm, 0, -1), np.zeros(arm)]
    up = np.c_[STEP * np.arange(1, arm + 1) * np.cos(half_angle), STEP * np.arange(1, arm + 1) * np.sin(half_angle)]
    dn = up * [1, -1]
    pos = np.vstack([stem, [[0.0, 0.0]], up, dn])
    j = arm
    edges = np.r_[chain(stem), [[arm - 1, j]], [[j, j + 1]], chain(up) + j + 1, [[j, j + 1 + arm]], chain(dn) + j + 1 + arm]
    return nw.from_edges(pos, edges), j


def naive_pairs(net, o, umax=1e5):
    """The pairs of one origin by an independent Dijkstra: lag bin -> list of cosines (tangents: chord of CHORD hops, oriented along the path)."""
    dist, pred, heap = {o: 0.0}, {o: None}, [(0.0, o)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for e in range(net.indptr[u], net.indptr[u + 1]):
            v = int(net.nbr[e])
            if d + net.wt[e] < dist.get(v, np.inf):
                dist[v], pred[v] = d + net.wt[e], u
                heapq.heappush(heap, (dist[v], v))
    out = {}
    for b, d in dist.items():
        if b == o:
            continue
        path = [b]
        while path[-1] != o:
            path.append(pred[path[-1]])
        path = path[::-1]  # o ... b
        va = net.pos[path[min(nw.CHORD, len(path) - 1)]] - net.pos[o]
        vb = net.pos[b] - net.pos[path[max(len(path) - 1 - nw.CHORD, 0)]]
        out.setdefault(int(round(d / STEP)), []).append(va @ vb / np.hypot(*va) / np.hypot(*vb))
    return out


def test_straight_segment_has_unit_memory_at_every_lag():
    pos = line(300)
    net = nw.from_edges(pos, chain(pos))
    acc = run_explore(net, np.arange(0, 300, 7))
    ok = acc[:, 1] > 0
    assert ok[1:290].all()
    assert np.allclose(acc[ok, 0] / acc[ok, 1], 1.0)


def test_curved_segment_matches_the_circle():
    r = 500.0
    th = STEP * np.arange(200) / r
    pos = np.c_[r * np.sin(th), r * (1 - np.cos(th))]
    net = nw.from_edges(pos, chain(pos))
    acc = run_explore(net, [0], nbins=190)
    k = np.arange(nw.CHORD, 191)  # a chord of CHORD hops has the tangent of its middle: the two chords are (k - CHORD) hops apart
    assert np.allclose(acc[k, 0] / acc[k, 1], np.cos(STEP * (k - nw.CHORD) / r), atol=1e-3)


def test_y_junction_from_the_end_of_the_stem():
    net, j = y_network()
    acc = run_explore(net, [0])  # the end of the stem: 100 points up to the junction, two arms of 100 points beyond
    n, c = acc[:, 1], acc[:, 0]
    assert (n[1:100] == 1).all() and (n[101:200] == 2).all()
    assert np.allclose(c[1:100], 1.0)  # along the stem
    assert np.allclose(c[100 + nw.CHORD:200] / n[100 + nw.CHORD:200], np.cos(np.radians(30)), atol=1e-3)  # (the chord at b straddles the junction for the first CHORD bins) both arms leave at 30 deg from the stem direction


def test_y_junction_across_the_arms_and_pair_weights():
    net, j = y_network()
    ref = naive_pairs(net, 5)
    acc = run_explore(net, [5])
    assert {k: len(v) for k, v in ref.items()} == {k: int(acc[k, 1]) for k in range(1, 401) if acc[k, 1]}
    assert np.allclose([sum(v) for k, v in sorted(ref.items())], [acc[k, 0] for k in sorted(ref)])
    # an origin on the upper arm, a point on the lower arm: the tangent at a points to the junction, the one at b away from it: 120 deg
    a = j + 1 + 99
    far = run_explore(net, [a])
    b = (far[:, 1] == 2)  # beyond the junction: the stem and the other arm
    assert np.isclose(far[199, 0] / far[199, 1], (np.cos(np.radians(30)) + np.cos(np.radians(120))) / 2, atol=1e-3)
    assert b[200]


def test_pair_total_is_the_sum_over_origins():
    net, j = y_network(arm=60)
    origins = [0, 10, 70, 100, 150]
    ref = {}
    for o in origins:
        for k, v in naive_pairs(net, o).items():
            ref.setdefault(k, []).append(sum(v))
            ref[k].append(len(v))
    acc = run_explore(net, origins)
    for k, v in ref.items():
        assert np.isclose(acc[k, 0], sum(v[0::2])) and acc[k, 1] == sum(v[1::2])


def test_cells_separate_the_sums():
    pos = line(100)
    net = nw.from_edges(pos, chain(pos))
    acc = np.zeros((2, 100, 2))
    nw.explore(net.pos, net.indptr, net.nbr, net.wt, np.array([0, 50], np.int64), np.array([0, 1], np.int64), 1e5, STEP, 99, nw.CHORD, acc)
    assert acc[0, 1, 1] == 1 and acc[1, 1, 1] == 2 and acc[0, 60, 1] == 1 and acc[1, 60, 1] == 0 and acc[1, 49, 1] == 2 and acc[1, 50, 1] == 1


def test_walk_follows_the_straight_branch_at_a_junction():
    # a straight line with a side branch at 90 degrees half way: the walk from one end of the line goes straight on
    main = line(200)
    side = line(60, np.pi / 2, start=(STEP * 100, 0.0))[1:]
    pos = np.vstack([main, side])
    edges = np.r_[chain(main), [[100, 200]], chain(side) + 200]
    net = nw.from_edges(pos, edges)
    w = np.zeros((1, 200, 2))
    nw.walks(net.pos, net.indptr, net.nbr, net.wt, np.array([0], np.int64), np.zeros(1, np.int64), np.array([0.5]), 1e5, STEP, 199, nw.CHORD, 50, w)
    assert np.allclose(w[0, 1:199, 0], w[0, 1:199, 1])  # cos = 1 at every lag: the walk never took the side branch
    assert (w[0, 1:190, 1] == 1).all()


def test_walk_stops_at_a_leaf():
    pos = line(50)
    net = nw.from_edges(pos, chain(pos))
    w = np.zeros((1, 200, 2))
    nw.walks(net.pos, net.indptr, net.nbr, net.wt, np.array([0], np.int64), np.zeros(1, np.int64), np.array([0.0]), 1e5, STEP, 199, nw.CHORD, 50, w)
    assert w[0, 49, 1] == 1 and w[0, 50, 1] == 0


def test_msd_of_a_straight_line_is_s_squared():
    c = np.ones((1, 500))
    s = np.array([100.0, 1000.0, 4000.0])
    assert np.allclose(nw.lag_msd(c, s)[0], s ** 2)


def test_msd_of_a_circle():
    r = 300.0
    k = np.arange(2000)
    c = np.cos(STEP * k / r)[None]
    s = np.array([500.0, 1500.0])
    assert np.allclose(nw.lag_msd(c, s)[0], 2 * r ** 2 * (1 - np.cos(s / r)), rtol=1e-3)


def test_route_on_a_segment_is_one_follow_censored_at_both_ends():
    pos = line(500)
    tree = cKDTree(pos)
    route = line(300, start=(500.0, 20.0))  # 20 m beside the segment
    length, censored, followed = nw.follow_runs(tree.query(route)[0], 150.0)
    assert length.tolist() == [300 * STEP] and censored.tolist() == [True] and followed == 300


def test_route_crossing_a_crest_at_right_angles_follows_about_two_delta():
    pos = line(1000)  # the crest along x, y = 0
    tree = cKDTree(pos)
    route = np.c_[np.full(400, 5000.0), STEP * np.arange(-200, 200)]  # crosses it going north
    for delta in nw.DELTAS_M:
        length, censored, _ = nw.follow_runs(tree.query(route)[0], delta)
        assert len(length) == 1 and not censored[0] and abs(length[0] - 2 * delta) <= 2 * STEP


def test_short_gaps_are_bridged_and_long_ones_split():
    n = 80
    d = np.full(n, 10.0)
    d[30:35] = 500.0  # a gap of 50 m
    d[60:90 - 5] = 500.0  # a gap to the end
    length, censored, followed = nw.follow_runs(d, 150.0)
    assert length.tolist() == [60 * STEP] and censored.tolist() == [True] and followed == 60
    d = np.full(100, 500.0)
    d[10:20], d[50:60] = 10.0, 10.0  # a gap of 300 m between two follows
    length, censored, _ = nw.follow_runs(d, 150.0)
    assert length.tolist() == [100.0, 100.0] and not censored.any()
    d[20:50] = 10.0
    d[40:44] = 500.0  # a gap of 40 m bridged: one follow from 10 to 60
    assert nw.follow_runs(d, 150.0)[0].tolist() == [500.0]
    assert nw.follow_runs(np.full(50, 500.0), 150.0)[0].size == 0


def test_a_gap_of_exactly_the_bridge_is_not_bridged():
    d = np.full(100, 500.0)
    d[10:20], d[40:50] = 10.0, 10.0  # a gap of 200 m
    assert len(nw.follow_runs(d, 150.0)[0]) == 2
    d[40:50] = 500.0
    d[39:49] = 10.0  # a gap of 190 m
    assert len(nw.follow_runs(d, 150.0)[0]) == 1


def test_kaplan_meier_without_censoring_is_the_empirical_survival_and_censoring_raises_it():
    complete = np.zeros((1, nw.N_F))
    complete[0, [5, 10, 20, 30]] = [4, 3, 2, 1]
    s = nw.kaplan_meier(complete, np.zeros_like(complete))[0]
    assert np.isclose(s[5], 0.6) and np.isclose(s[10], 0.3) and np.isclose(s[20], 0.1) and np.isclose(s[30], 0.0)
    cens = np.zeros_like(complete)
    cens[0, 40] = 5  # five follows longer than all the others, only seen in part
    s2 = nw.kaplan_meier(complete, cens)[0]
    assert (s2 >= s - 1e-12).all() and s2[30] > 0.0


def test_route_row_counts_follows_and_distances():
    pos = line(1000)
    tree = cKDTree(pos)
    route = np.c_[np.full(400, 5000.0), STEP * np.arange(-200, 200)]
    row = nw.route_row(tree, route)
    assert len(row) == nw.COLUMNS and row[nw.SLICE["points"]][0] == 400 and row[nw.SLICE["hist"]].sum() == 400
    assert row[nw.SLICE["complete150"]].sum() == 1 and row[nw.SLICE["censored150"]].sum() == 0
    assert nw.F_EDGES[np.argmax(row[nw.SLICE["complete150"]])] <= 300 <= nw.F_EDGES[np.argmax(row[nw.SLICE["complete150"]]) + 1]


def test_glue_joins_the_points_of_one_node():
    a = np.c_[np.arange(5) * STEP, np.zeros(5)]
    b = np.c_[np.full(4, 2 * STEP + 1.0), np.arange(0, 4) * STEP]  # starts 1 m from the point 2 of a
    ids_a = np.array([-1, -1, 7, -1, -1])
    ids_b = np.array([7, -1, -1, -1])
    pos, edges = nw.glue([a, b], [ids_a, ids_b])
    net = nw.from_edges(pos, edges)
    assert len(pos) == 8 and net.ncomp == 1 and (net.deg == 3).sum() == 1
