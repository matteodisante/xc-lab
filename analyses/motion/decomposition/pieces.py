"""The pieces of a flight: its pre-processed fixes on a 1 s grid, with the glide labels of the refit.

The fixes are those the labels were built on (xc-dynamics pre-processing of the raw IGC), in Lambert-93 metres.
A piece is a gap-free stretch cut as in methods/phase-labelling/refit.py: a gap longer than
max(MIN_GAP_S, GAP_STEPS x interval) ends it, a stretch under MIN_PIECE_S is left out, a logger slower than 1 s
is put on the 1 s grid with a cubic spline. The labels are the runs of `phase_segments.parquet` (times in the
viewer clock: seconds from `ground_phase_start_s`); a grid second takes the label of the nearest real fix.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import CubicSpline
from xc_dynamics.preprocessing.flight import preprocess

from common.lambert import lambert93

PREPROCESSING = Path(__file__).resolve().parents[3].parent / "xc-dynamics/configs/preprocessing.yaml"
MIN_GAP_S, GAP_STEPS, MIN_PIECE_S = 4.0, 2, 30  # as the labels (refit.py): a piece of the labels is not shorter or gappier
GLIDE = "transition"  # the state of Vilpellet's model that is a glide; climb and search make the breaks


@lru_cache(maxsize=1)
def config():
    return yaml.safe_load(PREPROCESSING.read_text())


def read_fixes(path):
    """(t, xy, segment, row) of the fixes of a paraglider flight after the pre-processing, t in whole seconds from the
    first fix of the file; None if the pre-processing drops it."""
    c = config()
    fixes, row = preprocess(path, c["altitude"], c["speed"]["median_max_kmh"]["para"], c["speed"]["max_kmh"]["para"],
                            c["excursion"]["window_s"], c["vertical"]["max_ms"]["para"], c["airborne"], c["sampling"]["max_s"])
    if not (row["gnss_ok"] and row["speed_ok"] and row.get("airborne_ok", False)):
        return None
    xy = np.column_stack(lambert93(fixes.lat.to_numpy(), fixes.lon.to_numpy()))
    return np.round(fixes.t.to_numpy(float)), xy, fixes.segment.to_numpy(), row


def grid_pieces(t, xy, k):
    """(real fix indices, 1 s grid, positions on it) of each piece of a segment logged every k seconds."""
    dt = np.diff(t)
    if not (dt > 0).any():
        return []
    step = float(np.median(dt[dt > 0]))
    cut = np.flatnonzero(dt > max(MIN_GAP_S, GAP_STEPS * max(k, step))) + 1
    out = []
    for idx in np.split(np.arange(len(t)), cut):
        if len(idx) < 2:
            continue
        grid = np.arange(t[idx[0]], t[idx[-1]] + 0.5, 1.0)
        if len(grid) < MIN_PIECE_S:
            continue
        if step > 1 and len(idx) >= 4:
            pos = CubicSpline(t[idx], xy[idx], axis=0)(grid)
        else:
            pos = np.column_stack([np.interp(grid, t[idx], xy[idx, c]) for c in (0, 1)])
        out.append((idx, grid, pos))
    return out


def fix_states(u, starts, ends, glide):
    """For fixes at the viewer-clock times u: 1 in a glide run, 0 in another run, -1 in none. Runs sorted by start."""
    i = np.searchsorted(starts, u + 0.5, side="right") - 1
    j = np.maximum(i, 0)
    inside = (i >= 0) & (u <= ends[j] + 0.5)
    return np.where(inside, glide[j], -1)


def grid_states(ts, states, grid):
    """The state of the nearest real fix (the earlier one at a tie) for each grid second."""
    j = np.clip(np.searchsorted(ts, grid), 1, len(ts) - 1)
    return states[np.where(grid - ts[j - 1] <= ts[j] - grid, j - 1, j)]


def flight_pieces(path, k, shift, runs):
    """The pieces of one flight and the number of its real fixes that carry a label.

    path: IGC file; k: logger interval (s); shift: seconds from the file clock to the viewer clock, or NaN to use the
    take-off of the pre-processing; runs: rows (segment_id, phase, t_start, t_end) of the flight in the refit.
    Returns ([dict(segment, t0, xy, glide)], n_labelled, n_unlabelled_pieces); a piece with an unlabelled second is dropped."""
    read = read_fixes(path)
    if read is None:
        return [], 0, 0
    t, xy, segment, row = read
    if np.isnan(shift):
        shift = row["t_takeoff"]
    pieces, n_labelled, n_skipped = [], 0, 0
    for seg in np.unique(segment):
        s = segment == seg
        r = runs[runs["segment_id"] == seg].sort_values("t_start")
        starts, ends = r["t_start"].to_numpy(), r["t_end"].to_numpy()
        is_glide = (r["phase"] == GLIDE).to_numpy().astype(int)
        for idx, grid, pos in grid_pieces(t[s], xy[s], k):
            ts = t[s][idx]
            real = fix_states(ts - shift, starts, ends, is_glide) if len(r) else np.full(len(ts), -1)
            n_labelled += int((real >= 0).sum())
            if (real < 0).any():
                n_skipped += 1
                continue
            pieces.append(dict(segment=int(seg), t0=float(grid[0]), xy=pos, glide=grid_states(ts, real, grid) == 1))
    return pieces, n_labelled, n_skipped
