"""Climb crossings and flights per summer (1 Jun - 31 Aug, 08-19 Paris) in cell 190/1306."""
from datetime import timedelta
from common import *
store = thermal_store.load_store()
cell = [c for c in store.cells() if (c.ix, c.iy) == (190, 1306)][0]
for y in range(2012, 2026):
    days = [date(y, 6, 1) + timedelta(k) for k in range(92)]
    start, end = local_bounds(days[0])[0], local_bounds(days[-1])[1] - 1e-6
    pts = store.read_plane(cell, start, end, segmentation.current().key).points
    pts = pts.loc[in_windows(pts.utc, wall_windows(days, (8.0, 19.0)))] if len(pts) else pts
    nf = len(pts[["discipline", "flight_id"]].drop_duplicates()) if len(pts) else 0
    print(y, len(pts), "crossings,", nf, "flights")
