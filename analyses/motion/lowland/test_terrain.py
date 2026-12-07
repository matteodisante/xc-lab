"""Tests of the route shares over a small synthetic grid and of the half-route point; the disk test skips when not mounted."""

import numpy as np
import pytest

from analyses.motion.lowland import terrain
from analyses.motion.lowland.terrain import Grid, half_point, route_terrain_share

# 10 x 10 cells of 100 m, west 0, north 1000: columns 0-3 at 100 m, 4-6 at 500 m, 7-8 at 900 m, column 9 no data
Z = np.tile(np.array([100, 100, 100, 100, 500, 500, 500, 900, 900, np.nan], np.float32), (10, 1))
NEAR = np.zeros(Z.shape, bool)
NEAR[:, 8:] = True
GRID = Grid(Z, NEAR, 0.0, 1000.0)


def line(x0, x1, y=500.0, n=1001):
    return np.column_stack([np.linspace(x0, x1, n), np.full(n, y)])


def test_known_shares():
    s = route_terrain_share(GRID, line(0, 900))  # 400 m low, 300 m mid, 200 m high
    assert s["lt300"] == pytest.approx(4 / 9, abs=1e-3)
    assert s["mid"] == pytest.approx(3 / 9, abs=1e-3)
    assert s["ge800"] == pytest.approx(2 / 9, abs=1e-3)
    assert s["nodata"] == 0
    assert s["near_nodata"] == pytest.approx(1 / 9, abs=1e-3)  # the last cell of the route lies in column 8: 100 m of 900 m


def test_threshold_crossing():
    s = route_terrain_share(GRID, line(300, 500))  # 100 m low, 100 m mid: the step midpoints decide
    assert s["lt300"] == pytest.approx(0.5, abs=2e-3)
    assert s["mid"] == pytest.approx(0.5, abs=2e-3)


def test_off_grid_and_nodata():
    s = route_terrain_share(GRID, line(800, 1200))  # 100 m high, 100 m no data, 200 m beyond the grid edge
    assert s["ge800"] == pytest.approx(0.25, abs=2e-3)
    assert s["nodata"] == pytest.approx(0.75, abs=2e-3)
    assert s["near_nodata"] == pytest.approx(1.0)
    assert sum(s[k] for k in terrain.CLASSES) == pytest.approx(1.0)


def test_half_point():
    route = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 300.0]])  # length 400: half at 200, 100 m up the second leg
    assert half_point(route) == pytest.approx([100.0, 100.0])
    assert half_point(line(0, 800, n=3)) == pytest.approx([400.0, 500.0])
    # a gap between two parts is not route: steps (0,0)->(100,0) and (500,0)->(700,0) make 300 m, half is 150 m
    p = terrain.half_point_steps(np.array([[0.0, 0], [500, 0]]), np.array([[100.0, 0], [700, 0]]))
    assert p == pytest.approx([550.0, 0.0])


def test_grid_on_disk():
    if not (terrain.GRID_DIR / "dem100.npy").exists():
        pytest.skip("grid not built or disk not mounted")
    g = terrain.load()
    i, j, inside = terrain.cells_at(g, np.array([[826000.0, 6524000.0]]))  # inside tile (825, 6525) of D001
    assert inside[0] and not np.isnan(g.z[i[0], j[0]])
    assert g.z.dtype == np.float32 and g.near.dtype == bool
