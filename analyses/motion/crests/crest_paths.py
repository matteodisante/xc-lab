"""Crest paths: the strokes of the selected divide network (Thomson and Richardson 1999, good continuation), smoothed and
resampled every STEP_M of arc length.

At a junction the branches are paired by the least deflection, the straightest pair first, as long as the deflection is at
most `max_deflection`; the others end there. The direction of a branch is measured DIRECTION_M from the junction. Each
stroke is one path, kept whole. The smoothing spline of `curves.smooth_resample` minimises the squared distance to the
vertices plus LAMBDA times the integral of the squared second derivative, per coordinate against arc length, with
LAMBDA = (SMOOTH_M / 2 pi)^4: for the vertices every 25 m of a stroke its gain is 0.5 at a wavelength of about 225 m and
0.04 at 100 m. Paths are in Lambert-93 m.
"""

import numpy as np
from scipy.interpolate import make_smoothing_spline

from analyses.motion.crests import curves, divides, ridges

DEFLECTION = 60  # deg, a path goes on at a junction if it turns by at most this; why: run_paths.py sweep, the smallest deflection within one crest of the best share of OSM crests in one path (about 0.61 from 50 to 90 deg)
DIRECTION_M = 500.0  # why: the 25 m staircase of the cell sides turns every branch by tens of degrees over 100 m; 500 m is 20 sides
SMOOTH_M = curves.SMOOTH_M  # why: the old crest curves; the scale below which the shape is set by the grid
STEP_M = 10.0  # why: the plan, the same step as the routes


def paths_folder():
    """Cache folder of the crest paths, named by its constants after the network folder."""
    return divides.network_folder().with_name(f"{divides.network_folder().name}_defl{DEFLECTION:g}_dir{DIRECTION_M:g}_smooth{SMOOTH_M:g}_step{STEP_M:g}")


def corner_xy(v, w, x0, y0, cell=ridges.CELL):
    """Lambert-93 (x, y) of the corners v of a grid of width w whose cell (0, 0) has its centre at (x0, y0)."""
    v = np.asarray(v, np.int64)
    return np.c_[x0 - cell / 2 + cell * (v % (w + 1)), y0 + cell / 2 - cell * (v // (w + 1))]


def strokes(e, w, x0, y0, max_deflection):
    """Strokes of the sides e (corner pairs): the vertex index of each stroke, its offsets, and the Lambert-93 (x, y) and
    corner id of the vertices."""
    nodes, inv = np.unique(e, return_inverse=True)
    inv = inv.reshape(-1, 2)
    xy = corner_xy(nodes, w, x0, y0)
    cv, so = curves.strokes(inv[:, 0], inv[:, 1], xy, prune_edges=0, max_deflection=max_deflection, direction_m=DIRECTION_M)
    return cv, so, xy, nodes


def spline_gain(wavelength, spacing=ridges.CELL, smooth_m=SMOOTH_M):
    """Gain of the smoothing spline on a sinusoid of the given wavelength (m) sampled every `spacing` m: the amplitude that
    survives, between 0 and 1."""
    t = np.arange(0.0, 200 * wavelength, spacing)
    y = np.sin(2 * np.pi * t / wavelength)
    f = make_smoothing_spline(t, y, lam=(smooth_m / (2 * np.pi)) ** 4)(t)
    return float(2 * np.mean(f * y))


def smooth(cv, so, xy):
    """The strokes as smoothed polylines every STEP_M of arc length: a list of (n, 2) arrays."""
    return [curves.smooth_resample(xy[cv[a:b]], STEP_M, SMOOTH_M) for a, b in zip(so[:-1], so[1:])]


def length(p):
    """Arc length of a path resampled every STEP_M: (n - 1) STEP_M."""
    return (len(p) - 1) * STEP_M


def opening(p):
    """Net displacement over arc length: 1 for a straight path, 0 for a closed one."""
    return float(np.hypot(*(p[-1] - p[0])) / length(p))
