import os
os.environ.setdefault("QT_QPA_PLATFORM", os.environ.get("QPA", "offscreen"))
os.environ.setdefault("XC_VIEWER_DATA", "/Volumes/SSD_DATA/xc-viewer-data")
import numpy as np, pandas as pd
from xc_viewer import thermal_store, segmentation
from xc_viewer.thermal_daily import height_levels, local_bounds, wall_windows, in_windows, overlaps_windows
from datetime import date

def load_day(store, cell, day_str, hours=(8.0, 19.0)):
    d = date.fromisoformat(day_str)
    start, end = local_bounds(d)[0], local_bounds(d)[1] - 1e-6
    seg = segmentation.current()
    plane = store.read_plane(cell, start, end, seg.key)
    windows = wall_windows([d], hours)
    pts = plane.points
    pts = pts.loc[in_windows(pts.utc, windows)] if len(pts) else pts
    visits = plane.visits
    nvis = int(overlaps_windows(visits.start, visits.end, windows).sum())
    return pts, plane, nvis
