"""National terrain grid at 100 m (IGN BD ALTI 25 m tiles of all mainland departments, Lambert-93) and the share of a route
over each terrain class.

Grid files in GRID_DIR: `dem100.npy` (float32, NaN where all sixteen 25 m cells are no data), `near_nodata.npy` (bool, within
NEAR_M of a NaN cell, of a cell at exactly 0 m (sea) or of the grid edge) and `meta.json` (west edge, north edge, cell). Rows go south, columns east; cell (i, j)
covers x in [west + j * cell, west + (j + 1) * cell) and y in (north - (i + 1) * cell, north - i * cell].
A 25 m tile has its first cell centre at x_km * 1000, y_km * 1000 (the file edge sits 12.5 m further out).

Build the grid with `python -m analyses.motion.lowland.terrain` (through memguard).
"""

import json
import time
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

from analyses.motion.crests import geo

GRID_DIR = Path("/Volumes/SSD_DATA/xc-lab/motion/lowland/dem100")
CELL = 100.0
BLOCK = 4  # 25 m cells per 100 m cell side
NEAR_M = 3000.0
LOW_M, HIGH_M = 300.0, 800.0  # plain below LOW_M, hill from LOW_M to HIGH_M, mountain from HIGH_M
CLASSES = ("lt300", "mid", "ge800", "nodata")


class Grid:
    def __init__(self, z, near, west, north, cell=CELL):
        self.z, self.near, self.west, self.north, self.cell = z, near, float(west), float(north), float(cell)


def load(mmap=True):
    meta = json.loads((GRID_DIR / "meta.json").read_text())
    mode = "r" if mmap else None
    return Grid(np.load(GRID_DIR / "dem100.npy", mmap_mode=mode), np.load(GRID_DIR / "near_nodata.npy", mmap_mode=mode),
                meta["west"], meta["north"], meta["cell"])


def block_mean(a):
    """Mean of the BLOCK x BLOCK blocks of a tile (NaN = no data); NaN where the whole block is no data."""
    h, w = a.shape
    b = a.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK)
    ok = ~np.isnan(b)
    n = ok.sum(axis=(1, 3))
    s = np.where(ok, b, 0).sum(axis=(1, 3), dtype=np.float64)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan).astype(np.float32)


def near_flag(z):
    """True within NEAR_M of a cell that is NaN, exactly 0 m (sea inside a tile: the tiles hold sea as 0 m in places and as no
    data in others) or off the grid. Used only to flag coast and border flights; the classes use z as it is."""
    pad = int(NEAR_M / CELL) + 2
    bad = np.pad(np.isnan(z) | (z == 0), pad, constant_values=True)
    return ndimage.distance_transform_edt(~bad)[pad:-pad, pad:-pad] * CELL <= NEAR_M


def build(out=GRID_DIR):
    tiles = geo.tile_index()
    xs, ys = zip(*tiles)
    x0k, x1k, y0k, y1k = min(xs), max(xs) + 25, min(ys) - 25, max(ys)  # tile corners in km
    per = geo.TILE // BLOCK  # 100 m cells per tile side
    nx, ny = (x1k - x0k) // 25 * per, (y1k - y0k) // 25 * per
    z = np.full((ny, nx), np.nan, np.float32)
    for (x, y), files in tiles.items():
        a = None
        for f in files:  # tiles of two departments overlap: the second fills what the first lacks
            with rasterio.open(f) as src:
                b = src.read(1)
                b = np.where(b == src.nodata, np.nan, b).astype(np.float32)
            if a is None:
                a = b
            else:
                np.copyto(a, b, where=np.isnan(a))
        i, j = (y1k - y) // 25 * per, (x - x0k) // 25 * per
        z[i:i + per, j:j + per] = block_mean(a)
    west, north = x0k * 1000.0 - geo.CELL / 2, y1k * 1000.0 + geo.CELL / 2
    near = near_flag(z)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "dem100.npy", z)
    np.save(out / "near_nodata.npy", near)
    (out / "meta.json").write_text(json.dumps(dict(west=west, north=north, cell=CELL, shape=[ny, nx], tiles=len(tiles),
                                                  near_m=NEAR_M, built=time.strftime("%Y-%m-%d %H:%M"))))
    return z, near


def steps(route_xy):
    """Lengths of the steps of a polyline and their midpoints."""
    d = np.diff(route_xy, axis=0)
    return np.hypot(d[:, 0], d[:, 1]), route_xy[:-1] + d / 2


def cells_at(grid, pts):
    """(row, column, inside) of the grid cells of the points (N, 2)."""
    j = np.floor((pts[:, 0] - grid.west) / grid.cell).astype(np.int64)
    i = np.floor((grid.north - pts[:, 1]) / grid.cell).astype(np.int64)
    inside = (i >= 0) & (i < grid.z.shape[0]) & (j >= 0) & (j < grid.z.shape[1])
    return np.where(inside, i, 0), np.where(inside, j, 0), inside


def route_terrain_share(grid, route_xy, w=None, mid=None):
    """Length-weighted shares of the steps of the polyline `route_xy` (N, 2), taken at their midpoints:
    dict(lt300, mid, ge800, nodata, near_nodata). Off the grid counts as no data and as near no data; lt300 + mid + ge800 +
    nodata = 1. `w`, `mid`: the step lengths and midpoints when the caller has them (steps inside segments only)."""
    if w is None:
        w, mid = steps(route_xy)
    total = w.sum()
    i, j, inside = cells_at(grid, mid)
    z = np.where(inside, grid.z[i, j], np.nan)
    near = np.where(inside, grid.near[i, j], True)
    nan = np.isnan(z)
    out = dict(lt300=(~nan) & (z < LOW_M), mid=(~nan) & (z >= LOW_M) & (z < HIGH_M), ge800=(~nan) & (z >= HIGH_M), nodata=nan,
               near_nodata=near)
    return {k: float((w * v).sum() / total) for k, v in out.items()}


def half_point_steps(start, end):
    """The point at half of the total length of steps start[k] -> end[k] taken in order (linear inside the step that holds it)."""
    d = end - start
    w = np.hypot(d[:, 0], d[:, 1])
    c = np.cumsum(w)
    k = min(int(np.searchsorted(c, c[-1] / 2)), len(w) - 1)
    f = (c[-1] / 2 - (c[k] - w[k])) / w[k] if w[k] > 0 else 0.0
    return start[k] + f * d[k]


def half_point(route_xy):
    """The point at half of the length of the polyline."""
    return half_point_steps(route_xy[:-1], route_xy[1:])


if __name__ == "__main__":
    import resource
    t0 = time.time()
    z, near = build()
    print(f"{z.shape} cells, {np.isnan(z).mean():.1%} no data, {near.mean():.1%} near no data, {time.time() - t0:.0f} s, "
          f"peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f} MB")
