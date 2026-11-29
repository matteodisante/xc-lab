"""Divide network of Scherler and Schwanghart (2020, Earth Surf. Dynam. 8, 245-259) on the cell sides of a DEM.

Divides are the cell sides between two cells that drain into different stream links, neither downstream of the
other: `ridges.crest_edges` without its cross-section and height tests. Nodes are cell corners (id r * (w + 1) + c).
Each node is classified by Table A1 (endpoint EP, junction J, broken segment BS) and the sides are merged through the
broken-segment nodes into divide segments between endpoints and junctions. The stream column of the table is a drain
direction crossing the node diagonally (in the paper a stream edge): a divide never crosses it. The divide distance d_d of a segment is the
longest distance from an endpoint to its end along the network sorted from the endpoints inwards; the hillslope relief
HR of a side is the mean over its two cells of the height above the stream cell they drain to, that of a segment the
median over its sides (the paper gives HR per divide edge; the median per segment is ours). `select` keeps whole segments.
"""

import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from numba import njit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from analyses.motion.crests import curves, ridges

CACHE = Path("/Volumes/SSD_DATA/xc-lab/motion/crests")
STREAM_KM2 = 0.5  # why: the streams of the old pipeline, stable at x0.5 and x2
DD_MIN_M = 3000.0  # why: the paper's 5 km is a cut for its statistics; 3 km gives the OSM recall of the old curves (0.76) at a similar length
HR_MIN_M = 100.0  # why: half the paper's 200 m anomaly cut; small effect
EDGE_M = 100.0  # why: a divide within 4 cells of a cell without data (or of the border of the mosaic) is cut by it; as curves.EDGE_M
N, E, S, W = range(4)  # the sides at a node, clockwise; side k lies between cells k and k + 1 of (NW, NE, SE, SW)

# (edges, segment termini, stream, crossing) -> class, as in Table A1 (stream: a drain direction crosses the node diagonally)
TABLE_A1 = {
    (1, 1, 0, 0): "EP", (1, 1, 1, 0): "EP",
    (2, 2, 0, 0): "BS", (2, 2, 1, 0): "BS", (2, 2, 1, 1): "EP",
    (3, 1, 0, 0): "EP", (3, 1, 1, 0): "EP",
    (3, 3, 0, 0): "J", (3, 3, 1, 0): "BS", (3, 3, 1, 1): "EP",
    (4, 4, 0, 0): "J", (4, 4, 1, 0): "BS",
    (4, 2, 0, 0): "J", (4, 2, 1, 0): "BS",
}


def node_class(edges, termini, stream, crossing):
    """Class of a node by Table A1: EP, J or BS."""
    return TABLE_A1[(edges, termini, int(stream), int(crossing))]


# --- DEM to sides ---------------------------------------------------------------------------------------------

def side_cells(e, w):
    """Flat indices (a, b) of the two cells of each side e = (v0, v1) of `ridges.crest_edges`; a lies west or north of b."""
    v0 = e[:, 0].astype(np.int64)
    r, c = v0 // (w + 1), v0 % (w + 1)
    vert = (e[:, 1] - e[:, 0]) == w + 1
    a = np.where(vert, r, r - 1) * w + np.where(vert, c - 1, c)
    return a, np.where(vert, a + 1, a + w)


def corner_cells(v, h, w):
    """Flat indices of the four cells around the corners v, in the order NW, NE, SE, SW (-1 outside the grid)."""
    r, c = v // (w + 1), v % (w + 1)
    out = []
    for dr, dc in ((-1, -1), (-1, 0), (0, 0), (0, -1)):
        rr, cc = r + dr, c + dc
        out.append(np.where((rr >= 0) & (rr < h) & (cc >= 0) & (cc < w), rr * w + cc, -1))
    return out


def extract(z, valley_km2=STREAM_KM2, cell=ridges.CELL):
    """Divide sides of a DEM: (e, hr, diag). e: corner pairs of the sides; hr: relief of each side (m); diag: for each node
    of np.unique(e), whether a drain direction crosses it diagonally (NW-SE, NE-SW): a divide must not cross it."""
    h, w = z.shape
    filled, d, order = ridges.route(z)
    lid, down = ridges._links(filled, d, order, w, ridges.valley_cells(valley_km2, cell))  # filled becomes the stream level
    del order
    tin, tout = ridges._euler(down)
    e, _ = ridges.crest_edges(z, lid, filled, tin, tout, xsec=1, drop=-np.inf, hand_min=-np.inf)
    del lid
    a, b = side_cells(e, w)
    zf = z.ravel()
    hr = ((zf[a] - filled[a]) + (zf[b] - filled[b])) / 2
    nw, ne, se, sw = corner_cells(np.unique(e).astype(np.int64), h, w)
    at = lambda c, k: (c >= 0) & (d[np.maximum(c, 0)] == k)  # the cell c drains in direction k
    diag = np.c_[at(nw, 1) | at(se, 5), at(ne, 3) | at(sw, 7)]
    return e, hr.astype(np.float32), diag


# --- nodes to segments ----------------------------------------------------------------------------------------

def _crosses(i, j, diag):
    """Whether joining the sides i < j at a node separates the two cells of a diagonal drain direction."""
    inside = lambda k: i < k <= j
    return bool((diag[0] and inside(0) != inside(2)) or (diag[1] and inside(1) != inside(3)))


def _pairs(key):
    """Pairs of sides joined at a node (key: bits 0-3 the sides present, bit 4 a diagonal drain direction, bits 5-6 which), by
    Table A1 with one segment ending at each side: a node of two sides is a broken segment, joined unless the join
    crosses the drain direction; at such a node of three or four sides the sides are joined by pairs that cross no drain direction
    (the others end there); the other nodes are endpoints or junctions."""
    dirs = [d for d in range(4) if key >> d & 1]
    diag = (key >> 5 & 1, key >> 6 & 1)
    n, stream = len(dirs), key >> 4 & 1
    if n == 2:
        cand = [(tuple(dirs),)]
    elif n == 3 and stream:
        cand = [(p,) for p in sorted(itertools.combinations(dirs, 2), key=lambda p: p[1] - p[0] != 2)]  # straight first
    elif n == 4 and stream:
        cand = [((N, E), (S, W)), ((E, S), (W, N)), ((N, S), (E, W))]
    else:
        return ()
    return next((m for m in cand if not any(_crosses(*sorted(p), diag) for p in m)), ())


@njit(cache=True)
def _peel(a, b, length, nn):
    """d_d at the end of each segment (a, b: end nodes, -1 for a closed chain, which stays NaN). The network is sorted
    from the endpoints: a node with one unsorted segment left passes the longest distance reached to it. Where a cycle
    stops the sorting, its shortest unsorted segment is cut out (the sorting goes on without it) and gets its d_d from
    the two nodes it joins once everything else is sorted."""
    ns = a.size
    deg = np.zeros(nn, np.int64)
    for s in range(ns):
        if a[s] >= 0:
            deg[a[s]] += 1
            deg[b[s]] += 1
    ptr = np.zeros(nn + 1, np.int64)
    for v in range(nn):
        ptr[v + 1] = ptr[v] + deg[v]
    fill = ptr[:-1].copy()
    inc = np.empty(ptr[nn], np.int64)
    for s in range(ns):
        if a[s] >= 0:
            inc[fill[a[s]]] = s
            fill[a[s]] += 1
            inc[fill[b[s]]] = s
            fill[b[s]] += 1
    dd = np.full(ns, np.nan)
    done = np.zeros(ns, np.bool_)
    cut = np.zeros(ns, np.bool_)
    top = np.zeros(nn)
    rem = deg.copy()
    queue = np.empty(nn, np.int64)
    head = tail = 0
    for v in range(nn):
        if rem[v] == 1:
            queue[tail] = v
            tail += 1
    while True:
        while head < tail:
            u = queue[head]
            head += 1
            if rem[u] != 1:
                continue
            s = -1
            for k in range(ptr[u], ptr[u + 1]):
                if not done[inc[k]]:
                    s = inc[k]
                    break
            v = b[s] if a[s] == u else a[s]
            reach = max(top[u], top[v]) if rem[v] == 1 else top[u]  # the last segment of a tree is sorted from both ends
            dd[s] = reach + length[s]
            done[s] = True
            rem[u] -= 1
            rem[v] -= 1
            top[v] = max(top[v], dd[s])
            if rem[v] == 1:
                queue[tail] = v
                tail += 1
        s = -1
        for k in range(ns):
            if a[k] >= 0 and not done[k] and (s < 0 or length[k] < length[s]):
                s = k
        if s < 0:
            break
        done[s] = True
        cut[s] = True
        rem[a[s]] -= 1
        rem[b[s]] -= 1
        for v in (a[s], b[s]):
            if rem[v] == 1:
                queue[tail] = v
                tail += 1
    for s in range(ns):
        if cut[s]:
            dd[s] = max(top[a[s]], top[b[s]]) + length[s]
    return dd


def network(e, w, cell=ridges.CELL, hr=None, diag=None):
    """Divide segments of the sides e. Returns seg (segment of each side), nseg, length (m), ends (corner ids of the two
    end nodes, -1 for a closed chain), dd (d_d at the end of each segment, m; NaN for a closed chain) and, given the
    relief of each side, hr (median per segment)."""
    nodes, inv = np.unique(e, return_inverse=True)
    inv, n, nn = inv.reshape(-1, 2), len(e), len(nodes)
    diag = np.zeros((nn, 2), bool) if diag is None else diag
    vert = (e[:, 1] - e[:, 0]) == w + 1
    slot = np.full((nn, 4), -1, np.int64)
    slot[inv[:, 0], np.where(vert, S, E)] = np.arange(n)
    slot[inv[:, 1], np.where(vert, N, W)] = np.arange(n)
    key = ((slot >= 0) * [1, 2, 4, 8]).sum(1) | diag.any(axis=1) * 16 | diag[:, 0] * 32 | diag[:, 1] * 64
    pa, pb = [np.empty(0, np.int64)], [np.empty(0, np.int64)]
    for k in np.unique(key):
        sel = np.flatnonzero(key == k)
        for d1, d2 in _pairs(int(k)):
            pa.append(slot[sel, d1])
            pb.append(slot[sel, d2])
    pa, pb = np.concatenate(pa), np.concatenate(pb)
    nseg, seg = connected_components(coo_matrix((np.ones(len(pa), bool), (pa, pb)), shape=(n, n)), directed=False)
    seg = seg.astype(np.int64)  # seg * nn below passes 2^31 on large grids
    occ, count = np.unique(np.r_[seg * nn + inv[:, 0], seg * nn + inv[:, 1]], return_counts=True)
    end = occ[count == 1]  # a chain ends at the nodes it visits once
    es, en = end // nn, end % nn
    per = np.bincount(es, minlength=nseg)
    assert set(np.unique(per)) <= {0, 2}, "a chain of sides with other than two ends"
    first = np.cumsum(per) - per
    ends = np.full((nseg, 2), -1, np.int64)
    for k in (0, 1):
        ends[per == 2, k] = en[first[per == 2] + k]
    length = np.bincount(seg, minlength=nseg) * cell
    dd = _peel(np.ascontiguousarray(ends[:, 0]), np.ascontiguousarray(ends[:, 1]), length.astype(np.float64), nn)
    out = SimpleNamespace(seg=seg, nseg=nseg, length=length, ends=np.where(ends >= 0, nodes[np.maximum(ends, 0)], -1), dd=dd)
    if hr is not None:
        out.hr = pd.Series(hr).groupby(seg).median().to_numpy()
    return out


def network_folder():
    """Cache folder of the divide network of the whole range, named by its constant (the stream threshold)."""
    return CACHE / f"bdalti25_stream{STREAM_KM2:g}"


def at_edge(z, e, edge_m=EDGE_M, cell=ridges.CELL):
    """For each side of e (corner pairs of a grid z): whether a corner lies within edge_m of a cell without data or of the
    border of z, where the network is cut and d_d is not reliable."""
    v = e.astype(np.int64)
    w = z.shape[1]
    near = curves.near_nodata(z, v[:, 0] // (w + 1), v[:, 0] % (w + 1), ridges.cells(edge_m, cell))
    return near | curves.near_nodata(z, v[:, 1] // (w + 1), v[:, 1] % (w + 1), ridges.cells(edge_m, cell))


def select(net, dd_min=DD_MIN_M, hr_min=HR_MIN_M):
    """Whole segments with d_d at their end at least dd_min and median relief at least hr_min (m): the segments, and the
    sides they hold."""
    keep = (net.dd >= dd_min) & (net.hr >= hr_min)
    return keep, keep[net.seg]
