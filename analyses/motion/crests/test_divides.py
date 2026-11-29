"""Divide network on synthetic DEMs and graphs: Table A1, sorting, d_d of a ridge and of its spur, relief of a flat divide."""

from types import SimpleNamespace

import numpy as np
import pytest

from analyses.motion.crests import divides

CELL = 25.0
VALLEY_KM2 = 0.1  # 160 cells: only the valley floors of the DEMs below are streams
B = {"N": 1, "E": 2, "S": 4, "W": 8}
DIAG, D02, D13 = 16, 32, 64


def spur_dem(h=400, w=201, s=4.0, fall=1.0, tfall=0.5):
    """Valleys at columns 50 and 150 falling south and a ridge at column 100; two tributaries of the left valley (rows 180
    and 220) leave the ridge and enclose a spur that falls to the left valley."""
    r, c = np.mgrid[0:h, 0:w].astype(np.float64)
    drop = fall * (h - r)
    z = np.minimum(drop + s * np.abs(c - 50), drop + s * np.abs(c - 150))
    for rt in (180, 220):
        zt = fall * (h - rt) + tfall * (c - 50) + s * np.abs(r - rt)
        z = np.where((c >= 50) & (c <= 96), np.minimum(z, zt), z)
    return (100 + z).astype(np.float32)


def network(z):
    e, hr, diag = divides.extract(z, VALLEY_KM2, CELL)
    return e, divides.network(e, z.shape[1], CELL, hr, diag)


def rows_cols(e, net, s, w):
    v = e[net.seg == s, 0]
    return v // (w + 1), v % (w + 1)


# --- Table A1 and the node rules ------------------------------------------------------------------------------

def test_table_a1_has_its_14_rows():
    assert len(divides.TABLE_A1) == 14
    assert divides.node_class(2, 2, 1, 1) == "EP" and divides.node_class(3, 3, 1, 0) == "BS"
    assert divides.node_class(4, 4, 0, 0) == "J" and divides.node_class(1, 1, 1, 0) == "EP"


def test_pairs_follow_table_a1():
    pairs = divides._pairs
    assert pairs(B["N"]) == ()  # EP
    assert pairs(B["N"] | B["S"]) == ((0, 2),)  # BS
    assert pairs(B["N"] | B["E"] | B["S"]) == () and pairs(15) == ()  # J
    assert pairs(B["N"] | B["E"] | DIAG) == ((0, 1),)  # stream, no crossing: BS
    assert pairs(B["N"] | B["S"] | DIAG | D02 | D13) == ()  # joined, the divide would cross the stream: EP
    assert pairs(B["N"] | B["E"] | B["S"] | DIAG) == ((0, 2),)  # three sides at a stream: the straight pair joins
    assert pairs(B["N"] | B["E"] | B["S"] | DIAG | D02 | D13) == ()  # every pair crosses: EP
    assert pairs(15 | DIAG | D02) == ((0, 1), (2, 3)) and pairs(15 | DIAG | D13) == ((1, 2), (3, 0))  # BS twice, kissing
    assert pairs(15 | DIAG | D02 | D13) == ()


# --- sides and sorting ----------------------------------------------------------------------------------------

def test_sides_separate_cells_of_different_links():
    z = spur_dem()
    h, w = z.shape
    e, _, _ = divides.extract(z, VALLEY_KM2, CELL)
    a, b = divides.side_cells(e, w)
    assert ((b - a == 1) | (b - a == w)).all()
    vert = b - a == 1
    assert (a[vert] % w < w - 1).all() and (e[vert, 1] - e[vert, 0] == w + 1).all()
    assert (e[~vert, 1] - e[~vert, 0] == 1).all()


def peel(edges, length, nn):
    return divides._peel(np.array([p[0] for p in edges]), np.array([p[1] for p in edges]), np.array(length, float), nn)


def test_peel_star_chain_and_cycle():
    assert list(peel([(0, 3), (1, 3), (2, 3)], [100, 200, 300], 4)) == [100, 200, 500]  # the last segment from both ends
    assert list(peel([(0, 1), (1, 2)], [100, 50], 3)) == [100, 150]
    d = peel([(0, 1), (1, 2), (2, 1), (2, 3)], [10, 20, 30, 40], 4)  # the shortest segment of the cycle 1-2 is cut out
    assert list(d) == [10, 90, 70, 40]
    assert np.isnan(divides._peel(np.array([-1]), np.array([-1]), np.array([5.0]), 1)).all()  # a closed chain has no d_d


# --- DEMs -----------------------------------------------------------------------------------------------------

def test_spur_has_lower_dd_than_the_main_ridge():
    z = spur_dem()
    w = z.shape[1]
    e, net = network(z)
    assert net.nseg == 5 and not np.isnan(net.dd).any()
    main = [s for s in range(net.nseg) if (rows_cols(e, net, s, w)[1] == 100).all()]
    spur = [s for s in range(net.nseg) if s not in main]
    assert len(main) == 3 and len(spur) == 2
    assert net.dd[spur].max() < net.dd[main].min()
    keep, sides = divides.select(net, dd_min=3000.0, hr_min=100.0)
    assert set(np.flatnonzero(keep)) == set(main) and sides.sum() == np.isin(net.seg, main).sum()
    assert net.hr[main].min() > 150 > net.hr[spur].max() and net.hr[spur].min() > 50


def test_flat_divide_has_low_relief():
    steep, flat = network(spur_dem(s=4.0, tfall=0.5, fall=1.0))[1], network(spur_dem(s=0.2, tfall=0.01, fall=0.05))[1]
    assert np.nanmax(flat.hr) < 20 < 100 < np.nanmax(steep.hr)
    keep, _ = divides.select(flat, dd_min=0.0, hr_min=100.0)
    assert not keep.any()


def test_two_cones_make_a_tree_of_whole_segments():
    h, w = 200, 300
    r, c = np.mgrid[0:h, 0:w].astype(np.float64)
    z = 10 + 0.05 * (h - r)
    for pr, pc in ((100, 90), (100, 210)):
        z = np.maximum(z, 300 - 3.0 * np.hypot(r - pr, c - pc) + 0.05 * (h - r))
    z = z.astype(np.float32)
    e, hr, diag = divides.extract(z, VALLEY_KM2, CELL)
    net = divides.network(e, w, CELL, hr, diag)
    assert net.length.sum() == len(e) * CELL and not np.isnan(net.dd).any()
    nodes = np.unique(e)
    ends = net.ends[net.ends >= 0]
    count = np.bincount(np.searchsorted(nodes, ends), minlength=len(nodes))
    assert (count == 1).any()  # endpoints exist
    assert diag.any(axis=1)[count == 2].all()  # an unjoined node of two segments is crossed by a drain direction
    assert net.dd.max() > 5000  # the divide between the cones passes the saddle


def test_select_never_keeps_a_segment_of_a_cycle():
    net = SimpleNamespace(dd=np.array([np.nan, 6000.0, 6000.0]), hr=np.array([200.0, 200.0, 50.0]), seg=np.array([0, 0, 1, 2]))
    keep, sides = divides.select(net, dd_min=5000.0, hr_min=100.0)
    assert list(keep) == [False, True, False] and list(sides) == [False, False, True, False]
