"""The crest NETWORK of a range, and two measures that do not depend on how its trees are cut into paths: the follow of a route
(distance to the network) and the direction memory C_net(u) along the network.

The network is the selected segments (d_d at least DD_MIN_M and HR at least HR_MIN_M; crest_paths.select) with no split into paths, no
U-turn cut and no length drop. Its points are those of the smoothed main-branch paths of crest_paths (same spline, same step), the paths
of a tree being only a way to smooth it; the paths are then glued back at their junctions: the points of the different paths that sit on
one node of the segment graph are one point of the network. Edges join consecutive points, their weight is the distance between them
(about STEP_M). Cycles are kept (the chains that the decomposition cuts as cycle closers are paths of their own and are glued too).

Follow (`follow_runs`): a follow is a maximal run of route points with d < delta (d: distance to the nearest network point), runs of
d >= delta shorter than BRIDGE_M bridged. A run that touches the first or the last point of the route is censored.

C_net(u) (`explore`): the mean of cos(theta_a - theta_b) over the pairs (a, b) of one connected component at geodesic distance u, both
tangents oriented along the path from a to b: the tangent at b is the chord of the last CHORD hops of that path (arriving at b), the
tangent at a is the chord of its first CHORD hops. Pairs enter as reached: the origins are uniform by network length and a pair enters
the lag bin of its geodesic distance (bins of one step). C_walk(u) (`walks`): the same with one path from the origin, the "straightest
continuation": at a junction the branch with the smallest deflection, the direction taken over PROBE_M, until a leaf.
"""

import heapq
import math
from types import SimpleNamespace

import numpy as np
from numba import njit
from scipy.interpolate import make_smoothing_spline
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from analyses.motion.against import pairing
from analyses.motion.crests import crest_paths as cp
from analyses.motion.crests import curves, divides

STEP_M = cp.STEP_M
BRIDGE_M = 200.0  # why: the plan; a thermal turn or a small detour is not leaving the crest
DELTAS_M = (150.0, 250.0)  # why: the plan; both below the null median distance (367 m)
CHORD = 3  # hops (30 m) of the chords that give the tangents; why: a chord of 30 m of a curve smoothed at 100 m
PROBE_M = 500.0  # why: the plan; the direction of a branch at a junction is read over 500 m
U_MAX_M = 40000.0  # why: the plan
N_ORIGINS = 20000  # per range; why: the plan, enough for stable curves
CELL_M = 50000.0  # the block of the bootstrap of the origins; why: the plan


def network_name():
    return f"{divides.network_folder().name}_dd{cp.DD_MIN_M:g}_hr{cp.HR_MIN_M:g}_network_smooth{cp.SMOOTH_M:g}_step{STEP_M:g}"


# --- building the network -------------------------------------------------------------------------------------

def smooth_marks(p, marks, step=STEP_M, smooth=cp.SMOOTH_M):
    """curves.smooth_resample of the polyline p (n, 2), and the index in the resampled points of each vertex in `marks` (the resampled
    point nearest to the arc length, along the smoothed curve, at which the vertex sits)."""
    d = np.hypot(*np.diff(p, axis=0).T)
    assert (d > 0).all(), "repeated vertex"
    t = np.r_[0.0, np.cumsum(d)]
    if len(p) < 5:  # make_smoothing_spline needs five points
        q, u = p, t
    else:
        lam = (smooth / (2 * np.pi)) ** 4
        u = np.r_[np.arange(0.0, t[-1], step), t[-1]]
        q = np.c_[make_smoothing_spline(t, p[:, 0], lam=lam)(u), make_smoothing_spline(t, p[:, 1], lam=lam)(u)]
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    pts = np.arange(0.0, s[-1] + 1e-9, step)
    out = np.c_[np.interp(pts, s, q[:, 0]), np.interp(pts, s, q[:, 1])]
    sv = np.interp(t[marks], u, s)  # arc length of the smoothed curve at the vertices
    return out, np.clip(np.rint(sv / step).astype(int), 0, len(out) - 1)


def whole_paths(e, w, x0, y0):
    """The main-branch paths of the network with sides e (corner pairs of a grid of width w), as crest_paths.decompose but with no split
    at the turns: (xy of the nodes, the node ids of each path, nodes). Every chain is in exactly one path; the chains that close a cycle
    are paths of their own, and so are the closed loops."""
    nodes, inv = np.unique(e, return_inverse=True)
    inv = inv.reshape(-1, 2)
    cv, off, lv, lo = curves.chains_of(inv[:, 0], inv[:, 1], len(nodes))
    ends = np.r_[cv[off[:-1]], cv[off[1:] - 1]].reshape(2, -1)
    ends_node, ends_new = np.unique(ends, return_inverse=True)
    u, v = ends_new.reshape(2, -1)
    length = np.diff(off) - 1
    tree = cp.spanning(u, v, length, len(ends_node))
    pieces = []
    for path in cp.main_branches(u, v, length, tree, len(ends_node)):
        parts = [cv[off[k]:off[k + 1]][:: 1 if fwd else -1] for k, fwd in path]
        pieces.append(np.concatenate([parts[0]] + [q[1:] for q in parts[1:]]))
    pieces += [cv[off[k]:off[k + 1]] for k in np.flatnonzero(~tree)]
    pieces += [lv[a:b] for a, b in zip(lo[:-1], lo[1:])]
    return cp.corner_xy(nodes, w, x0, y0), pieces, nodes


def glue(paths, node_ids):
    """The network from smoothed paths (list of (n, 2) arrays) and the node id of each of their resampled points (-1 where it is not
    a vertex of the path): one network point per node id, and per resampled point of no id its own. Returns (pos, edges (m, 2))."""
    base = np.r_[0, np.cumsum([len(p) for p in paths])]
    pts, ids = np.concatenate(paths), np.concatenate(node_ids)
    point = np.arange(len(pts))
    has = ids >= 0
    # one representative point per node id; the points of the id are one network point
    order = np.flatnonzero(has)[np.argsort(ids[has], kind="stable")]
    first = np.r_[True, ids[order][1:] != ids[order][:-1]]
    group = np.cumsum(first) - 1
    point[order] = order[first][group]
    sums = np.zeros((len(pts), 2))
    cnt = np.zeros(len(pts))
    np.add.at(sums, point, pts)
    np.add.at(cnt, point, 1)
    keep = np.flatnonzero(cnt)
    new = np.full(len(pts), -1)
    new[keep] = np.arange(len(keep))
    pos = sums[keep] / cnt[keep, None]
    a = np.concatenate([point[base[k]:base[k + 1] - 1] for k in range(len(paths))])
    b = np.concatenate([point[base[k] + 1:base[k + 1]] for k in range(len(paths))])
    a, b = new[a], new[b]
    ok = a != b
    e = np.sort(np.c_[a[ok], b[ok]], axis=1)
    return pos, np.unique(e, axis=0)


def from_edges(pos, edges):
    """The network of points pos (n, 2) and edges (m, 2): a Namespace with pos, CSR (indptr, nbr, wt), deg, length (m, total) and the
    connected component of each point."""
    n = len(pos)
    a, b = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    w = np.hypot(*(pos[a] - pos[b]).T)
    order = np.argsort(a, kind="stable")
    a, b, w = a[order], b[order], w[order]
    indptr = np.r_[0, np.cumsum(np.bincount(a, minlength=n))]
    ncomp, comp = connected_components(csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)), directed=False)
    return SimpleNamespace(pos=np.ascontiguousarray(pos, np.float64), indptr=indptr.astype(np.int64), nbr=b.astype(np.int32), wt=w, deg=np.diff(indptr),
                           length=float(w.sum() / 2), comp=comp, ncomp=ncomp)


def seg_components(e):
    """The number of connected components of the graph of the sides e (corner pairs)."""
    nodes, inv = np.unique(e, return_inverse=True)
    inv = inv.reshape(-1, 2)
    return connected_components(csr_matrix((np.ones(len(e)), (inv[:, 0], inv[:, 1])), shape=(len(nodes), len(nodes))), directed=False)[0]


def build(e, w, x0, y0):
    """The network of the sides e (corner pairs of a grid of width w, cell (0, 0) centred at (x0, y0)): (network, diagnostics)."""
    xy, pieces, nodes = whole_paths(e, w, x0, y0)
    paths, ids, miss = [], [], []
    count = np.bincount(np.concatenate(pieces), minlength=len(nodes))
    for q in pieces:
        j = np.arange(len(q))
        p, mark = smooth_marks(xy[q], j)
        ident = np.full(len(p), -1, np.int64)
        shared = count[q] > 1
        # a node shared by several paths (junction, end of a path, closed loop) is glued; an interior node of one path is not
        ident[mark[shared]] = q[shared]
        mm = np.hypot(*(p[mark] - xy[q]).T)
        miss.append(mm[shared])
        paths.append(p)
        ids.append(ident)
    pos, edges = glue(paths, ids)
    net = from_edges(pos, edges)
    miss = np.concatenate(miss) if miss else np.zeros(0)
    diag = dict(paths=len(pieces), points=len(pos), edges=len(edges), km=net.length / 1e3, junctions=int((net.deg >= 3).sum()), leaves=int((net.deg == 1).sum()),
                components=int(net.ncomp), glue_shift_m=dict(median=float(np.median(miss)), p99=float(np.percentile(miss, 99)), max=float(miss.max())),
                segment_components=int(seg_components(e)))
    return net, diag


# --- follows ----------------------------------------------------------------------------------------------------

def follow_runs(d, delta, bridge_m=BRIDGE_M, step=STEP_M):
    """The follows of a route with distances d (n,) to the network: (lengths in m, censored, points followed). A follow is a maximal run
    of d < delta, the runs of d >= delta shorter than bridge_m between two such runs bridged; its length is its points times `step`. It is
    censored when it touches the first or the last point of the route."""
    d = np.asarray(d)
    n = len(d)
    near = np.r_[False, d < delta, False]
    edge = np.flatnonzero(np.diff(near.astype(np.int8)))
    s, t = edge[0::2], edge[1::2]  # runs [s, t) of near points
    if not len(s):
        return np.zeros(0), np.zeros(0, bool), 0
    gap = (s[1:] - t[:-1]) * step
    cut = np.flatnonzero(gap >= bridge_m)
    start, stop = s[np.r_[0, cut + 1]], t[np.r_[cut, len(s) - 1]]
    return (stop - start) * step, (start == 0) | (stop == n), int((stop - start).sum())


F_EDGES = 10 * 10 ** np.arange(0, 5.0001, 1 / 20)  # m; 20 bins per decade of the length of a follow, 10 m to 1000 km
D_EDGES = pairing.D_EDGES
N_F, N_D = len(F_EDGES) - 1, len(pairing.D_EDGES) - 1
N_DELTA = len(DELTAS_M)
COLUMNS = N_D + 1 + N_DELTA * (2 * N_F + 1)
SLICE = {"hist": slice(0, N_D), "points": slice(N_D, N_D + 1)}
for _i, _d in enumerate(DELTAS_M):
    _a = N_D + 1 + _i * (2 * N_F + 1)
    SLICE[f"complete{_d:g}"], SLICE[f"censored{_d:g}"], SLICE[f"followed{_d:g}"] = slice(_a, _a + N_F), slice(_a + N_F, _a + 2 * N_F), slice(_a + 2 * N_F, _a + 2 * N_F + 1)


def route_row(tree, route):
    """The COLUMNS numbers of a route (n, 2), a row of the cache: `hist` the counts of d (distance to the nearest network point, `tree` a
    KD-tree of the network points) on D_EDGES; `points` n; per delta in DELTAS_M the counts of the complete follows and of the censored
    ones on F_EDGES (by length) and the number of points followed (bridged gaps included)."""
    d = tree.query(route)[0]
    row = [pairing.counts(d, D_EDGES), [len(d)]]
    for delta in DELTAS_M:
        length, censored, followed = follow_runs(d, delta)
        row += [pairing.counts(length[~censored], F_EDGES), pairing.counts(length[censored], F_EDGES), [followed]]
    return np.concatenate(row).astype(np.float64)


def kaplan_meier(complete, censored):
    """The Kaplan-Meier survival of the lengths at the right edges of F_EDGES, from the counts per bin (rows, N_F) of the complete follows and
    of the censored ones (a censored follow is at risk through its own bin; the bins are 12% wide)."""
    n = complete + censored
    at_risk = np.cumsum(n[:, ::-1], axis=1)[:, ::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.cumprod(1 - np.where(at_risk > 0, complete / at_risk, 0.0), axis=1)


# --- the direction memory along the network -----------------------------------------------------------------------

@njit(cache=True)
def explore(pos, indptr, nbr, wt, origins, cell, umax, step, nbins, chord, acc):
    """From each origin, Dijkstra up to the geodesic distance umax; every point reached at distance u (bin round(u / step), 1..nbins) adds
    cos(theta_a - theta_b) to acc[cell, bin, 0] and 1 to acc[cell, bin, 1], the tangents oriented along the shortest path from the origin a
    to b: that at b is the chord of the last `chord` hops (arriving), that at a the chord of the first `chord` hops."""
    n = len(pos)
    dist = np.full(n, np.inf)
    a1, a2, a3, first, hop = np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n, np.int32)
    for oi in range(len(origins)):
        o = origins[oi]
        touched = [o]
        dist[o] = 0.0
        a1[o] = a2[o] = a3[o] = first[o] = o
        hop[o] = 0
        heap = [(0.0, o)]
        while len(heap) > 0:
            du, u = heapq.heappop(heap)
            if du > dist[u]:
                continue
            if u != o:
                k = int(du / step + 0.5)
                if 1 <= k <= nbins:
                    f, b = first[u], a3[u]
                    ax, ay, bx, by = pos[f, 0] - pos[o, 0], pos[f, 1] - pos[o, 1], pos[u, 0] - pos[b, 0], pos[u, 1] - pos[b, 1]
                    na, nb = math.sqrt(ax * ax + ay * ay), math.sqrt(bx * bx + by * by)
                    if na > 0 and nb > 0:
                        acc[cell[oi], k, 0] += (ax * bx + ay * by) / (na * nb)
                        acc[cell[oi], k, 1] += 1.0
            for e in range(indptr[u], indptr[u + 1]):
                v = nbr[e]
                nd = du + wt[e]
                if nd <= umax and nd < dist[v]:
                    if dist[v] == np.inf:
                        touched.append(np.int64(v))
                    dist[v] = nd
                    a1[v] = u
                    a2[v] = a1[u]
                    a3[v] = a2[u]
                    hop[v] = hop[u] + 1
                    first[v] = v if hop[v] <= chord else first[u]
                    heapq.heappush(heap, (nd, np.int64(v)))
        for v in touched:
            dist[v] = np.inf


@njit(cache=True)
def _probe(pos, indptr, nbr, cur, nxt, hops):
    """The point reached after `hops` hops from `cur` through its neighbour `nxt`: at a junction on the way, the neighbour whose step is the
    least deflected from the chord of the last (up to 10) hops. Stops at a leaf."""
    path = np.empty(hops + 1, np.int64)
    path[0], path[1] = cur, nxt
    m = 1
    while m < hops:
        c, p = path[m], path[m - 1]
        best, bc = -1, -3.0
        ref = pos[c] - pos[path[max(m - 10, 0)]]
        nr = np.hypot(ref[0], ref[1])
        for e in range(indptr[c], indptr[c + 1]):
            v = nbr[e]
            if v == p:
                continue
            s = pos[v] - pos[c]
            ns = np.hypot(s[0], s[1])
            cs = (s[0] * ref[0] + s[1] * ref[1]) / (ns * nr) if ns > 0 and nr > 0 else -2.0
            if best < 0 or cs > bc:
                best, bc = v, cs
        if best < 0:
            break
        m += 1
        path[m] = best
    return path[m]


@njit(cache=True)
def walks(pos, indptr, nbr, wt, origins, cell, pick, umax, step, nbins, chord, probe_hops, acc):
    """From each origin, the straightest-continuation walk: a random first neighbour (`pick` in [0, 1) per origin), then at each junction the
    neighbour (not the one we came from) whose branch, read over `probe_hops` hops, deviates least from the direction of the last
    `probe_hops` hops; until a leaf or umax. Every point of the walk adds as `explore` does (tangents: chords of `chord` hops)."""
    for oi in range(len(origins)):
        o = origins[oi]
        wk = np.empty(nbins + 200, np.int64)
        wk[0] = o
        s, m = 0.0, 0
        while s <= umax and m < len(wk) - 1:
            c = wk[m]
            deg = indptr[c + 1] - indptr[c]
            nxt, cnt = -1, 0
            if m == 0:
                nxt = nbr[indptr[c] + min(int(pick[oi] * deg), deg - 1)]
                cnt = 1
            else:
                p = wk[m - 1]
                best, bc = -1, -3.0
                din = pos[c] - pos[wk[max(m - probe_hops, 0)]]
                nd = np.hypot(din[0], din[1])
                for e in range(indptr[c], indptr[c + 1]):
                    v = nbr[e]
                    if v == p:
                        continue
                    cnt += 1
                    if deg == 2:
                        best = v
                        continue
                    end = _probe(pos, indptr, nbr, c, v, probe_hops)
                    dout = pos[end] - pos[c]
                    no = np.hypot(dout[0], dout[1])
                    cs = (din[0] * dout[0] + din[1] * dout[1]) / (nd * no) if nd > 0 and no > 0 else -2.0
                    if best < 0 or cs > bc:
                        best, bc = v, cs
                nxt = best
            if nxt < 0:
                break
            for e in range(indptr[c], indptr[c + 1]):
                if nbr[e] == nxt:
                    s += wt[e]
                    break
            m += 1
            wk[m] = nxt
            k = int(s / step + 0.5)
            if 1 <= k <= nbins and s <= umax:
                va = pos[wk[min(chord, m)]] - pos[o]
                vb = pos[nxt] - pos[wk[max(m - chord, 0)]]
                na, nb = np.hypot(va[0], va[1]), np.hypot(vb[0], vb[1])
                if na > 0 and nb > 0:
                    acc[cell[oi], k, 0] += (va[0] * vb[0] + va[1] * vb[1]) / (na * nb)
                    acc[cell[oi], k, 1] += 1.0


def origins(net, n, rng, cell_m=CELL_M):
    """n origins (points of the network) uniform by network length (a point weighs half the length of its edges), their 50 km cell code
    (dense, within this network), and a uniform number per origin for the first direction of the walk."""
    w = np.add.reduceat(net.wt, net.indptr[:-1]) / 2
    o = rng.choice(len(w), n, p=w / w.sum())
    ij = np.floor((net.pos[o] - net.pos.min(0)) / cell_m).astype(np.int64)
    cell = np.unique(ij[:, 0] * 100000 + ij[:, 1], return_inverse=True)[1]
    return o.astype(np.int64), cell.astype(np.int64), rng.random(n)


def lag_msd(c, s, step=STEP_M):
    """MSD(s) = 2 int_0^s (s - u) C(u) du at the lags s (m, multiples of `step`) from C on the grid of `step` (c[0] = C(0) = 1), by the
    trapezoid rule; rows of c (draws, bins) accepted."""
    c = np.atleast_2d(c)
    u = np.arange(c.shape[1]) * step
    out = np.empty((len(c), len(s)))
    for j, sj in enumerate(s):
        k = int(round(sj / step))
        f = (sj - u[:k + 1]) * c[:, :k + 1]
        out[:, j] = 2 * step * (f.sum(1) - 0.5 * (f[:, 0] + f[:, -1]))
    return out
