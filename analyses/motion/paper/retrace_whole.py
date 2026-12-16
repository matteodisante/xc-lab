"""Does a returned flight come home over the ground it went out on, and does it climb in the same places? (whole flight, relief80, 3 km departure population)

Replaces the retrace measure of comeback.py (20 km windows around the "return" turn-backs, null over all turn-backs): here the unit is the FLIGHT.

Population: the relief80 flights of the dep3km population (departure.population()) in the four cells (lowland, low mountains, high/Alps, high/Pyrenees; `high mountains` = Alps + Pyrenees),
returned = rho < 0.2 (rho = chord / dmax of opening_rho02_08.parquet, the table of the paper; open = rho > 0.8). Route: the coarse route (500 m, Lambert-93 lx, ly) of the uncut cache, the
object comeback.py and thermal_reuse.py use; the origin is the take-off (first fix), the departure cut only decides which flights are in the population.

Cut at the farthest point F from the take-off O (on a 100 m resampling of the route): way out = O -> F, way back = F -> landing.
  track    share of the way back (resampled every STEP_M = 100 m of arc, the first point F left out) within TOL_M = 1 km of the way out (KD-tree on the way out every 100 m).
           null (donor): "a realistic way back between the same two points, chosen without knowing this flight's way out". Every flight is stored in the frame of its own axis (O at (0, 0),
           F at (1, 0), lengths divided by D = |OF|). For flight i, N_DONORS = 5 other flights j of the same cell (high mountains: the same sub-cell, Alps or Pyrenees) with
           D_j / D_i in [D_RATIO] are drawn (seeded per flight; fewer when fewer qualify; none: the flight is dropped), the normalised way back of j is laid on the frame of i (so scaled by
           D_i), its y sign flipped with p = 0.5, and the null share is the mean over donors of the share of its points within TOL_M / D_i of the way out of i. Same measure, same tolerance.
           The previous null (the way back mirrored across the line O -> F) stays in the JSON as "track_mirror": a narrow route (lowland) comes back near the axis in the data and in the mirror,
           both score near 1, and the mirror only tests "same side of the axis".
  climbs   the climbs of thermal_reuse.py (climbs_*.npz: arc and Lambert-93 position of the centre of every climb phase): share of the way-back climbs (arc > F) within 500 m (1 km) of a
           way-out climb (arc <= F). Null: the way-out climbs slid along the way-out track by 2-10 km of random sign (thermal_reuse.SHIFT_M, reflected at the ends O and F by
           thermal_reuse.fold), N_SHIFT = 5 draws averaged. A flight with no climb on one side has no climb share.
One number per flight; per cell the flight-weighted mean of data, null and data - null, the band is the pigeonhole bootstrap of relief80_common.TwoWay (pilots x days), N_BOOT draws, band
fz.PCT, the difference on the same draw (lab run).

    common/memguard.sh 4 uv run python -m analyses.motion.paper.retrace_whole build --workers 4 [--limit N chunks] [--trial N flights]  # rows_chunk_*.npz: mirror null, climbs
    common/memguard.sh 4 uv run python -m analyses.motion.paper.retrace_whole geom --workers 4 [--limit N chunks] [--trial N flights]   # geom_chunk_*.npz: way out / way back in the axis frame
    common/memguard.sh 3 uv run python -m analyses.motion.paper.retrace_whole donor        # -> donor_null.npz in the cache: data and donor null of every flight, in memory from geom
    common/memguard.sh 3 uv run python -m analyses.motion.paper.retrace_whole aggregate    # -> out/retrace_whole.json, figures/retrace_whole.{pdf,png}
(geom is its own pass so that the climbs of build are not recomputed; the way out is stored every 100 m, float32.)
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import multiprocessing as mp
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from analyses.motion import freeze as fz
from analyses.motion.paper import departure as dp
from analyses.motion.paper import run_comeback as rcb
from analyses.motion.paper import thermal_reuse as tr
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
LAB = HERE.parents[2]
OUT = fz.out("retrace_whole.json")
CACHE = Path("/Volumes/SSD_DISANTE/xc-lab/retrace_whole_rho0.2_r1km_step100")
RHO_MAX = 0.2  # returned: rho < RHO_MAX
STEP_M = 100.0  # way back resampled every STEP_M of arc
OUT_STEP_M = 50.0  # way out resampled every OUT_STEP_M for the distance to its polyline
TOL_M = 1000.0
CLIMB_R_M = (500.0, 1000.0)
N_SHIFT = 5
N_DONORS = 5  # donor way backs per flight
D_RATIO = (0.75, 1.33)  # donors with D_j / D_i in this range
GEOM_OUT_STEP_M = 100.0  # the stored way out (axis frame) every 100 m
CELLS = ["lowland", "low mountains", "high mountains/alps", "high mountains/pyrenees"]
SEED = 20261216
N_BOOT = fz.nboot(200)
MIN_PTS = 3  # a way out or a way back with fewer resampled points is not measured
COLS = ["gi", "s_far", "L", "n_back", "track_data", "track_null", "n_out_climbs", "n_back_climbs", "c500_data", "c500_null", "c1000_data", "c1000_null"]
GROUPS = {"lowland": ("lowland",), "low mountains": ("low mountains",), "high mountains": ("high mountains/alps", "high mountains/pyrenees"),
          "high mountains/alps": ("high mountains/alps",), "high mountains/pyrenees": ("high mountains/pyrenees",)}


# --- the pieces of the method (pure, tested) ---------------------------------------------------------------------------------------------

def at(cs, x, y, g):
    """Points (len(g), 2) of the route (arc cs, positions x, y) at the arcs g."""
    return np.column_stack([np.interp(g, cs, x), np.interp(g, cs, y)])


def split_route(cs, x, y, step=STEP_M, out_step=OUT_STEP_M):
    """(s_far, out (n, 2), back (m, 2), O, F) of a route cut at its farthest point from the take-off. s_far = arc of the farthest point on the `step` resampling of the route, out = way out
    every `out_step`, back = way back every `step` of arc from F (F itself left out). None when the route is too short or either part has fewer than MIN_PTS points."""
    cs = np.asarray(cs, float)
    g = np.arange(0.0, cs[-1] + 1e-6, step)
    if len(g) < 2 * MIN_PTS:
        return None
    P = at(cs, x, y, g)
    d = np.hypot(P[:, 0] - P[0, 0], P[:, 1] - P[0, 1])
    kf = int(np.argmax(d))
    s_far = float(g[kf])
    gb = s_far + np.arange(1, int((cs[-1] - s_far) // step) + 1) * step
    go = np.r_[np.arange(0.0, s_far, out_step), s_far]
    if d[kf] <= 0 or len(gb) < MIN_PTS or len(go) < MIN_PTS:
        return None
    return s_far, at(cs, x, y, go), at(cs, x, y, gb), P[0], P[kf]


def mirror(back, O, F):
    """The points `back` reflected across the straight line through O and F."""
    u = (F - O) / np.hypot(*(F - O))
    q = back - O
    return O + 2.0 * np.outer(q @ u, u) - q


def share_within(poly, pts, tol):
    """Share of the points `pts` (m, 2) within `tol` of a vertex of `poly` (n, 2)."""
    return float((cKDTree(poly).query(pts)[0] < tol).mean())


def track_shares(out, back, O, F, tol=TOL_M):
    """(data, null): share of the way back within tol of the way out, and the same for the way back mirrored across the line O -> F."""
    return share_within(out, back, tol), share_within(out, mirror(back, O, F), tol)


def axis_frame(O, F):
    """(D, u, n): length of the axis O -> F, its unit vector and the unit normal (left of u)."""
    D = float(np.hypot(*(F - O)))
    u = (F - O) / D
    return D, u, np.array([-u[1], u[0]])


def normalise(pts, O, F):
    """pts (m, 2) in the frame of the axis: O at (0, 0), F at (1, 0), all lengths divided by D = |OF|."""
    D, u, n = axis_frame(O, F)
    q = pts - O
    return np.column_stack([q @ u, q @ n]) / D


def denormalise(z, O, F):
    """Inverse of normalise."""
    D, u, n = axis_frame(O, F)
    return O + D * (np.outer(z[:, 0], u) + np.outer(z[:, 1], n))


def pick_donors(cells, D, i, k=N_DONORS, ratio=D_RATIO, rng=None):
    """Indices of up to k donors of flight i: other flights of the same cell with D_j / D_i in ratio, drawn without replacement (all of them when fewer than k, in order). cells, D: arrays over the flights."""
    ok = (cells == cells[i]) & (D >= ratio[0] * D[i]) & (D <= ratio[1] * D[i])
    ok[i] = False
    cand = np.flatnonzero(ok)
    if len(cand) <= k:
        return cand
    return np.sort(rng.choice(cand, k, replace=False))


def donor_null(out_n, D_i, backs, flips, tol=TOL_M):
    """Mean over the donors of the share of their way back (normalised, y sign flipped where flips is True) within tol / D_i of the way out of the flight (normalised, out_n)."""
    tree = cKDTree(out_n)
    r = tol / D_i
    sh = [(tree.query(b * np.array([1.0, -1.0 if f else 1.0]))[0] < r).mean() for b, f in zip(backs, flips)]
    return float(np.mean(sh))


def climb_shares(cs, x, y, s_far, arc, cx, cy, rng, radii=CLIMB_R_M, n_shift=N_SHIFT):
    """(n_out, n_back, data (len(radii),), null (len(radii),)) of the climbs (arcs `arc`, positions cx, cy) of a flight cut at arc s_far. data: share of the way-back climbs within r of a way-out
    climb; null: the way-out climbs slid along the way-out track by SHIFT_M (random sign, reflected at 0 and s_far), shares averaged over n_shift draws. NaN where a side has no climb."""
    b, a = arc <= s_far, arc > s_far
    nb, na = int(b.sum()), int(a.sum())
    data, null = np.full(len(radii), np.nan), np.full(len(radii), np.nan)
    if nb == 0 or na == 0:
        return nb, na, data, null
    pb, pa = np.column_stack([cx[b], cy[b]]), np.column_stack([cx[a], cy[a]])
    ab = arc[b]
    dist = cKDTree(pb).query(pa)[0]
    data = np.array([(dist < r).mean() for r in radii])
    d_own = pb - at(cs, x, y, ab)  # zero up to the interpolation: the climbs lie on the route
    acc = np.zeros(len(radii))
    for _ in range(n_shift):
        delta = rng.uniform(*tr.SHIFT_M, nb) * rng.choice([-1.0, 1.0], nb)
        dist = cKDTree(at(cs, x, y, tr.fold(ab + delta, 0.0, s_far)) + d_own).query(pa)[0]
        acc += np.array([(dist < r).mean() for r in radii])
    return nb, na, data, acc / n_shift


def flight_row(gi, cs, x, y, climbs, rng):
    """Row of COLS of a flight (route cs, x, y; climbs = (arc, x, y) of its climbs or None), None when the route cannot be cut."""
    sp = split_route(cs, x, y)
    if sp is None:
        return None
    s_far, out, back, O, F = sp
    t_d, t_n = track_shares(out, back, O, F)
    nb, na, cd, cn = (0, 0, np.full(2, np.nan), np.full(2, np.nan))
    if climbs is not None and len(climbs[0]):
        nb, na, cd, cn = climb_shares(cs, x, y, s_far, *climbs, rng)
    return [gi, s_far, float(cs[-1]), len(back), t_d, t_n, nb, na, cd[0], cn[0], cd[1], cn[1]]


# --- the flights -----------------------------------------------------------------------------------------------------------------------

def flights_table():
    """(flight table, cell of every flight, mask of the flights to measure): relief80 cache flights of the dep3km population in the four cells with rho < RHO_MAX."""
    fl = rc.load_flights(with_profile90=False)
    op = pd.read_parquet(dp.RHO, columns=["flight_id", "rho"])
    assert (op["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    rho = op["rho"].to_numpy(float)
    cell = rcb.cell_of(fl)
    sel = np.isin(fl["flight_id"].to_numpy(), np.fromiter(dp.population(), np.int64)) & np.array([c is not None for c in cell]) & (rho < RHO_MAX)
    return fl, cell, sel


_SEL = {}


def process_chunk(job):
    """rows_<stem>.npz of one chunk of the turn-back cache: COLS of every selected flight of the chunk."""
    f, base, n_max = job
    stem = Path(f).stem
    out = CACHE / f"rows_{stem}.npz"
    if out.exists() and n_max is None:
        return stem, 0.0, 0, 0
    t0 = time.time()
    z = np.load(f)
    n = len(z["i"])
    oc = np.r_[0, np.cumsum(z["n_coarse"])]
    cs, lx, ly = z["cs"].astype(float), z["lx"], z["ly"]
    cl = np.load(tr.CACHE / f"climbs_{stem}.npz")
    runs = {int(g): (a, b) for g, a, b in zip(*tr._runs(cl["flight"]))}
    rows, errors = [], 0
    for r in np.flatnonzero(_SEL["sel"][base:base + n]):
        gi = base + int(r)
        a, b = oc[r], oc[r + 1]
        if b - a < 2:
            continue
        c = runs.get(gi)
        climbs = None if c is None else (cl["arc"][c[0]:c[1]], cl["x"][c[0]:c[1]], cl["y"][c[0]:c[1]])
        try:
            row = flight_row(gi, cs[a:b], lx[a:b], ly[a:b], climbs, np.random.default_rng([SEED, gi]))
        except Exception as e:  # a flight that fails is counted, not hidden
            errors += 1
            print(f"flight row {gi}: {type(e).__name__}: {e}", flush=True)
            continue
        if row is not None:
            rows.append(row)
        if n_max is not None and len(rows) >= n_max:
            break
    X = np.array(rows, float).reshape(-1, len(COLS))
    if n_max is None:
        tmp = CACHE / f"tmp_{out.name}"
        np.savez(tmp, X=X, stat_errors=errors, stat_selected=int(_SEL["sel"][base:base + n].sum()))
        tmp.rename(out)
    return stem, time.time() - t0, len(X), errors


def flight_geom(cs, x, y):
    """(D, out_n, back_n) of a flight in the frame of its axis (float32), the way out every GEOM_OUT_STEP_M; None when the route cannot be cut (same cut as flight_row)."""
    sp = split_route(cs, x, y)
    if sp is None:
        return None
    s_far, out, back, O, F = sp
    k = int(round(GEOM_OUT_STEP_M / OUT_STEP_M))
    out = np.vstack([out[:-1][::k], out[-1:]])
    return float(np.hypot(*(F - O))), normalise(out, O, F).astype(np.float32), normalise(back, O, F).astype(np.float32)


def geom_chunk(job):
    """geom_<stem>.npz of one chunk: gi, D, n_out, n_back and the concatenated way out / way back (float32, axis frame) of every selected flight that can be cut."""
    f, base, n_max = job
    stem = Path(f).stem
    out = CACHE / f"geom_{stem}.npz"
    if out.exists() and n_max is None:
        return stem, 0.0, 0, 0
    t0 = time.time()
    z = np.load(f)
    n = len(z["i"])
    oc = np.r_[0, np.cumsum(z["n_coarse"])]
    cs, lx, ly = z["cs"].astype(float), z["lx"], z["ly"]
    gis, Ds, outs, backs, errors = [], [], [], [], 0
    for r in np.flatnonzero(_SEL["sel"][base:base + n]):
        a, b = oc[r], oc[r + 1]
        if b - a < 2:
            continue
        try:
            g = flight_geom(cs[a:b], lx[a:b], ly[a:b])
        except Exception as e:
            errors += 1
            print(f"flight geom {base + int(r)}: {type(e).__name__}: {e}", flush=True)
            continue
        if g is not None:
            gis.append(base + int(r)), Ds.append(g[0]), outs.append(g[1]), backs.append(g[2])
        if n_max is not None and len(gis) >= n_max:
            break
    if n_max is None:
        tmp = CACHE / f"tmp_{out.name}"
        np.savez(tmp, gi=np.array(gis, np.int64), D=np.array(Ds, float), n_out=np.array([len(o) for o in outs], np.int64), n_back=np.array([len(b) for b in backs], np.int64),
                 out=np.concatenate(outs) if outs else np.zeros((0, 2), np.float32), back=np.concatenate(backs) if backs else np.zeros((0, 2), np.float32), stat_errors=errors)
        tmp.rename(out)
    else:
        print(f"trial: {len(gis)} flights, {sum(len(o) for o in outs)} out points, {sum(len(b) for b in backs)} back points ({8 * (sum(len(o) for o in outs) + sum(len(b) for b in backs)) / 1e6:.2f} MB float32)")
    return stem, time.time() - t0, len(gis), errors


def git(*args):
    return subprocess.run(["git", "-C", str(LAB), *args], capture_output=True, text=True).stdout.strip()


def write_parameters():
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "PARAMETERS.md").write_text(f"""# retrace_whole (analyses/motion/paper/retrace_whole.py)

Written {time.strftime("%Y-%m-%d %H:%M")}, xc-lab `{git('rev-parse', '--short', 'HEAD')}`. Flights: dep3km population (departure.population()), four cells, rho < {RHO_MAX} (opening_rho02_08.parquet), one file per chunk
of the uncut relief80 turn-back cache (`rc.chunk_files()`); gi = row of the flight in relief80_common.load_flights. Way back every {STEP_M:g} m of arc, track tolerance {TOL_M:g} m.

- `rows_chunk_<n>.npz` (stage build): X (flights, {len(COLS)}) with columns {COLS}. track_null is the MIRROR null (way back mirrored across the line O -> F; way out every {OUT_STEP_M:g} m, kept as
  "track_mirror"); climb radii {CLIMB_R_M} m (thermal_reuse climbs cache {tr.CACHE}), climb null = way-out climbs slid by {tr.SHIFT_M} m, {N_SHIFT} draws, seed {SEED} + flight row.
- `geom_chunk_<n>.npz` (stage geom): gi, D (m, length of the axis take-off -> farthest point), n_out, n_back and the concatenated way out (every {GEOM_OUT_STEP_M:g} m, F included) and way back (every
  {STEP_M:g} m, F left out) of every measured flight, float32, in the frame of its own axis (O = (0, 0), F = (1, 0), lengths divided by D; y = left of O -> F). Same flights as rows_chunk (checked in `donor`).
- `donor_null.npz` (stage donor): gi, cell code (index in CELLS {CELLS}), D, track_data (share of the way back within {TOL_M:g} m of the way out, both from geom), track_donor (donor null), n_donors,
  med_abs_y_km (median |y| of the way out times D). Donors: {N_DONORS} other flights of the same cell with D_j / D_i in {D_RATIO}, seed {SEED} + flight row, y sign flipped with p = 0.5.
""")


def run_chunks(fn, workers, limit, trial, prefix):
    fl, cell, sel = flights_table()
    _SEL["sel"] = sel
    files = rc.chunk_files()
    base, off = [], 0
    for f in files:
        base.append(off)
        off += len(np.load(f)["i"])
    assert off == len(fl)
    write_parameters()
    jobs = [(f, b, trial) for f, b in zip(files, base) if trial or not (CACHE / f"{prefix}_{Path(f).stem}.npz").exists()]
    if trial:
        jobs = jobs[:1]
    elif limit:
        jobs = jobs[:limit]
    print(f"{int(sel.sum())} flights selected, {len(jobs)} chunks to do, {workers} workers -> {CACHE}", flush=True)
    t0 = time.time()
    if workers == 1:
        results = map(fn, jobs)
    else:
        results = mp.get_context("fork").Pool(workers).imap_unordered(fn, jobs)
    for k, (stem, dt, n, err) in enumerate(results, 1):
        print(f"[{k}/{len(jobs)}] {stem}: {n} flights, {err} errors, {dt:.0f} s; elapsed {time.time() - t0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f} MB", flush=True)


def build(workers, limit, trial):
    assert len(rc.chunk_files()) == len(list(tr.CACHE.glob("climbs_chunk_*.npz"))), "the climbs cache of thermal_reuse is incomplete (run its --climbs step)"
    run_chunks(process_chunk, workers, limit, trial, "rows")


def geom(workers, limit, trial):
    run_chunks(geom_chunk, workers, limit, trial, "geom")


# --- the donor null (in memory, from geom) -----------------------------------------------------------------------------------------------

def load_geom():
    """(gi, D, out list, back list) of all geom_chunk files, in chunk order; out/back are (n, 2) float32 views of the concatenated arrays."""
    files = sorted(CACHE.glob("geom_chunk_*.npz"))
    Z = [np.load(f) for f in files]
    gi = np.concatenate([z["gi"] for z in Z])
    D = np.concatenate([z["D"] for z in Z])
    n_out = np.concatenate([z["n_out"] for z in Z])
    n_back = np.concatenate([z["n_back"] for z in Z])
    out, back = np.concatenate([z["out"] for z in Z]), np.concatenate([z["back"] for z in Z])
    oo, ob = np.r_[0, np.cumsum(n_out)], np.r_[0, np.cumsum(n_back)]
    return gi, D, [out[oo[k]:oo[k + 1]] for k in range(len(gi))], [back[ob[k]:ob[k + 1]] for k in range(len(gi))], len(files)


def donor_stage():
    """donor_null.npz: per flight the data share, the donor null, the number of donors and the median distance of the way out from the axis (km), all from the stored geometry."""
    t0 = time.time()
    fl, cell, sel = flights_table()
    gi, D, outs, backs, nfiles = load_geom()
    assert nfiles == len(rc.chunk_files()), "geom is not complete"
    X, _, _ = load_rows()
    assert np.array_equal(np.sort(X[:, 0].astype(int)), np.sort(gi)), "geom and rows do not hold the same flights"
    cells = np.array([CELLS.index(c) for c in cell[gi]])
    n = len(gi)
    data, null, nd, medy = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, int), np.zeros(n)
    for i in range(n):
        rng = np.random.default_rng([SEED, int(gi[i]), 1])
        out_n = outs[i].astype(float)
        data[i] = share_within(out_n, backs[i].astype(float), TOL_M / D[i])
        medy[i] = np.median(np.abs(out_n[:, 1])) * D[i] / 1e3
        don = pick_donors(cells, D, i, rng=rng)
        nd[i] = len(don)
        if len(don):
            null[i] = donor_null(out_n, D[i], [backs[j].astype(float) for j in don], rng.random(len(don)) < 0.5)
    np.savez(CACHE / "donor_null.npz", gi=gi, cell=cells, D=D, track_data=data, track_donor=null, n_donors=nd, med_abs_y_km=medy)
    print(f"donor null of {n} flights in {time.time() - t0:.0f} s; {(nd < N_DONORS).sum()} with < {N_DONORS} donors, {(nd == 0).sum()} with none")


# --- aggregation -----------------------------------------------------------------------------------------------------------------------

def quote(v):
    """{"value", "band"} of a statistic: v[0] data, v[1:] bootstrap draws."""
    lo, hi = np.nanpercentile(v[1:], fz.PCT)
    return {"value": float(v[0]), "band": [float(lo), float(hi)]}


def weighted_means(W, v):
    """Weighted means (rows of W (draws + 1, flights): weights; v (flights,)) of v."""
    return (W @ v) / W.sum(1)


def cell_block(W, data, null):
    """data, null and data - null (quotes) of one cell: weights W (draws + 1, flights), per-flight data and null values (all finite)."""
    d, n = weighted_means(W, data), weighted_means(W, null)
    return {"n_flights": int(W.shape[1]), "data": quote(d), "null": quote(n), "diff": quote(d - n)}


def load_rows():
    files = sorted(CACHE.glob("rows_chunk_*.npz"))
    Z = [np.load(f) for f in files]
    return np.concatenate([z["X"] for z in Z]), sum(int(z["stat_errors"]) for z in Z), len(files)


def aggregate(n_boot=N_BOOT):
    t0 = time.time()
    fl, cell, sel = flights_table()
    X, errors, nfiles = load_rows()
    assert nfiles == len(rc.chunk_files()), "build is not complete"
    col = {k: X[:, i] for i, k in enumerate(COLS)}
    gi = col["gi"].astype(int)
    dn = np.load(CACHE / "donor_null.npz")
    assert np.array_equal(np.sort(dn["gi"]), np.sort(gi)), "donor_null.npz does not hold the flights of rows (run geom and donor)"
    pos = np.empty(len(fl), int)
    pos[dn["gi"]] = np.arange(len(dn["gi"]))
    p = pos[gi]  # donor-file row of every row of X
    t_data, t_null, n_don, medy = dn["track_data"][p], dn["track_donor"][p], dn["n_donors"][p], dn["med_abs_y_km"][p]
    tw = rc.TwoWay(fl, n_boot=n_boot)
    W_all = np.vstack([np.ones(len(fl))] + [tw.w(b) for b in range(n_boot)])  # (draws + 1, flights of the table)
    cells = cell[gi]
    res = {"params": {"population": "relief80, dep3km population (departure.population()), four cells, rho < 0.2 (returned), origin = take-off", "route": "coarse route 500 m, Lambert-93",
                      "cut": "farthest point from the take-off on the 100 m resampling", "track_tol_m": TOL_M, "step_m": STEP_M, "out_step_m": GEOM_OUT_STEP_M, "climb_radii_m": list(CLIMB_R_M),
                      "track_null": f"donor: {N_DONORS} other flights of the same cell (high mountains: same sub-cell) with D_j / D_i in {list(D_RATIO)}, their normalised way back laid on the frame of the flight (scaled by D_i), "
                                    "y sign flipped with p = 0.5, tolerance 1 km / D_i; flights with no donor dropped from track and track_mirror",
                      "track_mirror_null": "way back mirrored across the line take-off -> farthest point (previous null, way out every 50 m, same flights as track)",
                      "climb_null": f"way-out climbs slid along the way out by {tr.SHIFT_M[0] / 1e3:g}-{tr.SHIFT_M[1] / 1e3:g} km of random sign, {N_SHIFT} draws",
                      "bootstrap": fz.label("pilots x days (relief80_common.TwoWay), 90% band, difference on the same draw"), "n_boot": n_boot, "git_sha": git("rev-parse", "--short", "HEAD"),
                      "n_donors": N_DONORS, "d_ratio": list(D_RATIO), "flights_selected": int(sel.sum()), "flights_measured": int(len(X)), "flights_with_a_donor": int((n_don > 0).sum()),
                      "flights_with_fewer_than_k_donors": int((n_don < N_DONORS).sum()), "errors": errors, "chunks": nfiles},
           "track": {}, "track_mirror": {}, "climbs_500": {}, "climbs_1000": {}, "farthest_point": {}, "way_out_distance_from_axis_km": {}}
    for name, members in GROUPS.items():
        m = np.isin(cells, members)
        mt = m & (n_don > 0)
        res["track"][name] = cell_block(W_all[:, gi[mt]], t_data[mt], t_null[mt])
        res["track"][name]["n_selected"] = int(np.isin(cell[sel.nonzero()[0]], members).sum())
        res["track"][name]["n_dropped_no_donor"] = int(m.sum() - mt.sum())
        res["track"][name]["n_fewer_than_k_donors"] = int((m & (n_don < N_DONORS)).sum())
        res["track"][name]["mean_abs_diff_data_100m_vs_50m_out"] = float(np.abs(t_data[mt] - col["track_data"][mt]).mean())
        res["track_mirror"][name] = cell_block(W_all[:, gi[mt]], col["track_data"][mt], col["track_null"][mt])
        res["way_out_distance_from_axis_km"][name] = {"median_over_flights_of_median_abs_y_km": float(np.median(medy[m])), "quartiles": [float(q) for q in np.percentile(medy[m], [25, 75])]}
        for r, key in ((500, "climbs_500"), (1000, "climbs_1000")):
            ok = m & np.isfinite(col[f"c{r}_data"])
            res[key][name] = cell_block(W_all[:, gi[ok]], col[f"c{r}_data"][ok], col[f"c{r}_null"][ok])
            res[key][name]["n_without_climbs_on_a_side"] = int(m.sum() - ok.sum())
        back_frac = 1.0 - col["s_far"][m] / col["L"][m]
        res["farthest_point"][name] = {"median_share_of_length_after_far_point": float(np.median(back_frac)), "share_of_flights_with_less_than_10pct_after": float((back_frac < 0.1).mean()),
                                       "share_of_flights_with_less_than_25pct_after": float((back_frac < 0.25).mean()), "median_way_back_km": float(np.median(col["n_back"][m]) * STEP_M / 1e3)}
    res["seconds"] = time.time() - t0
    OUT.write_text(json.dumps(res, indent=1))
    return res


# --- figure ----------------------------------------------------------------------------------------------------------------------------

def figure(res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from common import palette

    col = {"lowland": palette.TERRAIN["lowland"], "low mountains": palette.TERRAIN["low"], "high mountains": palette.TERRAIN["high"],
           "high mountains/alps": palette.TERRAIN["high"], "high mountains/pyrenees": palette.TERRAIN["high"]}
    lab = {"lowland": "lowland", "low mountains": "low", "high mountains": "high", "high mountains/alps": "Alps", "high mountains/pyrenees": "Pyr."}
    xs = {"lowland": 0.0, "low mountains": 1.6, "high mountains": 3.2}  # the Alps / Pyrenees split is in the JSON
    panels = (("track", "(a) track (null: donor way backs)", "way back within 1 km\nof the way out (share of length)"), ("climbs_500", "(b) climbs", "way-back climbs within 500 m\nof a way-out climb (share)"))
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.5), sharey=False)
    for ax, (key, title, ylab) in zip(axs, panels):
        for c, x0 in xs.items():
            r = res[key][c]
            for dx, k, filled in ((-0.2, "data", True), (0.2, "null", False)):
                v, (lo, hi) = r[k]["value"], r[k]["band"]
                ax.errorbar(x0 + dx, v, [[v - lo], [hi - v]], fmt="o", ms=6, color=col[c] if filled else "w", mec=col[c] if not filled else "k", mew=1.4 if not filled else 0.8,
                            ecolor="0.2", capsize=2, lw=1.1, label=("donor null" if (k == "null" and key == "track") else k) if c == "lowland" else None)
        ax.set_xticks([xs[c] for c in xs], [f"{lab[c]}\nn={res[key][c]['n_flights']}" for c in xs], fontsize=9)
        ax.tick_params(axis="y", labelsize=9)
        ax.set_ylabel(ylab, fontsize=9)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylim(0, None)
        ax.set_xlim(-0.8, 4.0)
    axs[0].legend(fontsize=9, loc="lower left", frameon=False, handletextpad=0.2)
    fig.tight_layout()
    fz.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(fz.FIGURES / "retrace_whole.pdf")
    fig.savefig(fz.FIGURES / "retrace_whole.png", dpi=150)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("build", "geom", "donor", "aggregate", "figure"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, help="build, geom: only this many chunks")
    p.add_argument("--trial", type=int, help="build, geom: measure this many flights of the first chunk, write nothing")
    a = p.parse_args()
    if a.stage == "build":
        build(a.workers, a.limit, a.trial)
    elif a.stage == "geom":
        geom(a.workers, a.limit, a.trial)
    elif a.stage == "donor":
        donor_stage()
    elif a.stage == "aggregate":
        res = aggregate()
        figure(res)
        print(json.dumps({k: {c: {m: (v[m]["value"], v[m]["band"]) for m in ("data", "null", "diff")} | {"n": v["n_flights"]} for c, v in res[k].items()} for k in ("track", "track_mirror", "climbs_500", "climbs_1000")}, indent=1))
        print(json.dumps(res["way_out_distance_from_axis_km"], indent=1))
    else:
        figure(json.loads(OUT.read_text()))


if __name__ == "__main__":
    main()
