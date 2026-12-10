"""Do pilots reuse their own thermals on the way back, or do thermals sit at fixed places along the corridor? (relief80, returning turn-backs with 20 km on both sides)

For every returning turn-back (outcome `return` of turnbacks_events, kept by comeback.py: SPAN_M of route on both sides), the climbs of the SPAN_M after the turn
(return climbs) are compared with four sets of climbs:
  own        the climbs of the same flight in the SPAN_M before the turn;
  same day   climbs of OTHER pilots, same date, that lie in the corridor (within CORR_M of the outward route), subsampled to the number of own outward climbs;
  other days the same for other pilots on other dates;
  null       the return climbs turned about the turn point by a random angle, against the own outward climbs (geometric null, as comeback.py).
Share = return climbs within r (500 m, 1 km) of a climb of the set / return climbs. `in` shares: only the return climbs that are themselves in the corridor
(within CORR_M of the outward route), which removes the advantage of the own climbs lying on the route.
Positions of the climbs: the coarse route (500 m) of the flight interpolated at the centre time of the climb (as comeback.py), in Lambert-93 (a common frame).
Pool of a cell: all climbs of the flights of the cell (lowland, low mountains, high/Alps, high/Pyrenees). A matched turn-back has, in both pools, at least as many
corridor climbs as the own outward route has (then the density is matched exactly); `all` uses min(pool, own) (a sparser corridor lowers its share).

    common/memguard.sh 3 uv run python -m analyses.motion.paper.thermal_reuse --climbs            # step 1: climbs of every flight (chunks, resumable)
    common/memguard.sh 3 uv run python -m analyses.motion.paper.thermal_reuse --rows --workers 3  # step 2: per turn-back statistics (chunks, resumable)
    common/memguard.sh 3 uv run python -m analyses.motion.paper.thermal_reuse --shift --workers 3 # step 2b: corridor-keeping null (climbs moved along the outward track by 2-10 km)
    common/memguard.sh 3 uv run python -m analyses.motion.paper.thermal_reuse --exclusion --workers 3 # step 2c: rows and corridor null with the zone around the turn-back point ignored (2 and 5 km)
    common/memguard.sh 3 uv run python -m analyses.motion.paper.thermal_reuse --aggregate         # step 3: bootstrap bands, JSON, figure
Output: CACHE (climbs_*.npz, reuse_*.npz), out/relief80_thermals.json, figures/thermal_reuse.pdf/png.
"""

import argparse
import glob
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from analyses.motion import freeze as fz
from analyses.motion.model import noturn_memory as nm
from analyses.motion.paper import comeback as cb

HERE = Path(__file__).parent
OUT = fz.out("relief80_thermals.json")
FIG = HERE / "figures"
CACHE = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80_extra/thermal_reuse_span20_corr1km_r500-1000_sub10")
EVENTS = "/Volumes/SSD_DATA/xc-lab/motion/relief80/turnbacks_events.parquet"
SPAN_M = cb.SPAN_M
CORR_M = 1000.0  # half-width of the corridor around the outward route
STEP_M = 100.0  # spacing of the samples of the outward route
R_M = cb.TH_R_M  # 500 m, 1 km
N_SUB = 10  # density-matched subsamples per turn-back and pool
N_ROT = cb.N_ROT
CELLS = ("lowland", "low mountains", "high mountains/alps", "high mountains/pyrenees")
N_BOOT = fz.nboot(200)
SETS = ("matched", "other_day_matched", "all")
# corridor-keeping null (2026-12-10): every climb of the own outward route (and of the same-day pool) is moved ALONG the outward track by an arc-length offset of random sign and
# magnitude uniform in SHIFT_M (reflected at the ends of the SPAN_M window, so it stays on the track and the lateral corridor is kept); N_SHIFT shifts per turn-back are averaged
SHIFT_M = (2000.0, 10000.0)
N_SHIFT = 20
# exclusion zone (2026-12-10, referee attack): the return climbs and the outward climbs within D_EX_M of the turn-back point ALONG THE TRACK are ignored (they are adjacent by construction: pilots
# often turn back in or just after a climb, and the corridor-shifted null moves the outward climbs away from the turn-back point). Rows of an exclusion live in CACHE/ex<D>m/ (D_EX_M is set by
# `build_exclusion`; 0 = the rows in CACHE, no exclusion); the corridor, the own outward window, the shifted null and the pools are restricted to the outward arc [s - SPAN_M, s - D_EX_M] and the return
# climbs to the arc (s + D_EX_M, s + SPAN_M]; the rotation null turns about the turn-back point itself.
EXCLUSIONS_M = (2000.0, 5000.0)
D_EX_M = 0.0
SH_COLS = ["sh_own500", "sh_own1000", "sh_sd500", "sh_sd1000"]  # mean (over the N_SHIFT shifts) number of return climbs within r of a shifted own / same-day climb
TERRAIN = {"LL": ("lowland",), "LM": ("low mountains",), "HM": ("high mountains/alps", "high mountains/pyrenees"), "all": CELLS}  # pooled groups of the cells

def rows_dir(d_ex=None):
    """Folder of the per-turn-back rows (reuse_*.npz, shift_*.npz) of an exclusion zone (default: the current D_EX_M); the climbs_*.npz are always in CACHE."""
    d = D_EX_M if d_ex is None else d_ex
    return CACHE if not d else CACHE / f"ex{int(d)}m"


# per turn-back columns
COLS = ["n_before", "n_after", "own500", "own1000", "rot500", "rot1000", "n_in", "own_in500", "own_in1000"]
for _p in ("sd", "od"):  # same day, other days
    COLS += [f"{_p}_pool", f"{_p}500", f"{_p}1000", f"{_p}_in500", f"{_p}_in1000"]


# --- step 1: climbs of every flight --------------------------------------------------------------------------------------------------------

def build_climbs():
    """climbs_<chunk>.npz for every chunk of the turn-back cache: flight (row of the flights table), arc (m), x, y (Lambert-93, m) of every climb of the flights of the four cells."""
    from analyses.motion.paper import run_comeback as rcb
    from analyses.motion.unified import relief80_common as rc

    CACHE.mkdir(parents=True, exist_ok=True)
    cb.load_climbs()
    fl = rc.load_flights(with_profile90=False)
    ids = fl["flight_id"].to_numpy()
    incell = np.array([c is not None for c in rcb.cell_of(fl)])
    off = 0
    t0 = time.time()
    for f in rc.chunk_files():
        z = np.load(f)
        n = len(z["i"])
        out = CACHE / f"climbs_{Path(f).stem}.npz"
        if not out.exists():
            oc = np.r_[0, np.cumsum(z["n_coarse"])]
            cs, ct, lx, ly = z["cs"].astype(float), z["ct"].astype(float), z["lx"], z["ly"]
            G, A, X, Y = [], [], [], []
            for r in range(n):
                gi = off + r
                t = cb.CLIMBS.get(int(ids[gi]))
                if not incell[gi] or t is None or len(t) == 0:
                    continue
                a, b = oc[r], oc[r + 1]
                G.append(np.full(len(t), gi, np.int32))
                A.append(np.interp(t, ct[a:b], cs[a:b]))
                X.append(np.interp(t, ct[a:b], lx[a:b]))
                Y.append(np.interp(t, ct[a:b], ly[a:b]))
            cat = lambda L, dt: np.concatenate(L).astype(dt) if L else np.zeros(0, dt)
            tmp = CACHE / f"tmp_{out.name}"
            np.savez(tmp, flight=cat(G, np.int32), arc=cat(A, np.float64), x=cat(X, np.float64), y=cat(Y, np.float64))
            tmp.rename(out)
        off += n
    print(f"climbs done in {time.time() - t0:.0f} s", flush=True)


# --- step 2: statistics of a turn-back -------------------------------------------------------------------------------------------------------

class Pool:
    """All climbs of a cell: KD-tree on (x, y) and, per climb, flight row, pilot code, day code."""

    def __init__(self, x, y, flight, pilot, day):
        self.tree = cKDTree(np.column_stack([x, y]))
        self.flight, self.pilot, self.day = flight, pilot, day


def hits(tree_pts, q, radii=R_M):
    """Number of points of q (n, 2) within each radius of a point of tree_pts (m, 2)."""
    if len(tree_pts) == 0 or len(q) == 0:
        return np.zeros(len(radii))
    d = cKDTree(tree_pts).query(q)[0]
    return np.array([(d < r).sum() for r in radii], float)


def route_samples(cs, rx, ry, a0, a1):
    a = np.arange(a0, a1 + 1e-6, STEP_M)
    return np.column_stack([np.interp(a, cs, rx), np.interp(a, cs, ry)])


def corridor(pool, samples, fl_row, pil, day):
    """(same-day, other-day) indices of the pool climbs within CORR_M of the samples, of other flights of other pilots."""
    coarse = samples[::5]  # every 500 m; a radius of sqrt(CORR_M^2 + 250^2) around them covers the corridor, then the exact distance to the 100 m samples is applied
    cand = np.unique(np.concatenate(pool.tree.query_ball_point(coarse, np.hypot(CORR_M, 250.0), return_sorted=False))).astype(np.int64)
    cand = cand[(pool.flight[cand] != fl_row) & (pool.pilot[cand] != pil)]
    cand = cand[cKDTree(samples).query(pool.tree.data[cand])[0] < CORR_M]
    same = pool.day[cand] == day
    return cand[same], cand[~same]


def matched(pool, idx, n, q, qin, rng):
    """Mean over N_SUB draws of n corridor climbs (all of them when fewer) of: [hits(r) of the return climbs q] + [hits(r) of the in-corridor return climbs qin]."""
    out = np.zeros(2 * len(R_M))
    if len(idx) == 0 or n == 0:
        return out
    m = min(n, len(idx))
    for _ in range(N_SUB):
        sub = idx if m == len(idx) else rng.choice(idx, m, replace=False)
        pts = pool.tree.data[sub]
        out += np.r_[hits(pts, q), hits(pts, qin)] / N_SUB
    return out


def reuse_one(cs, rx, ry, s, own, pool, fl_row, pil, day, rng, d_ex=0.0):
    """Vector COLS of the turn-back at arc s of the route (cs, rx, ry) of a flight; `own` = (arc, x, y) of its climbs; None when SPAN_M of route is missing. d_ex (m): exclusion zone, the
    outward climbs of the arc (s - d_ex, s] and the return climbs of [s, s + d_ex] are ignored (and the corridor is taken around the outward route up to s - d_ex only)."""
    if s < SPAN_M or s + SPAN_M > cs[-1]:
        return None
    arc, cx, cy = own
    b = (arc >= s - SPAN_M) & (arc <= s - d_ex)
    a = (arc > s + d_ex) & (arc <= s + SPAN_M)
    pb, pa = np.column_stack([cx[b], cy[b]]), np.column_stack([cx[a], cy[a]])
    out = {k: 0.0 for k in COLS}
    out["n_before"], out["n_after"] = len(pb), len(pa)
    if len(pb) == 0 or len(pa) == 0:
        return np.array([out[k] for k in COLS])
    samples = route_samples(cs, rx, ry, s - SPAN_M, s - d_ex)
    dr = cKDTree(samples).query(pa)[0]
    inn = dr < CORR_M  # return climbs that are in the corridor
    out["n_in"] = inn.sum()
    out["own500"], out["own1000"] = hits(pb, pa)
    out["own_in500"], out["own_in1000"] = hits(pb, pa[inn])
    p = samples[-1] if not d_ex else np.array([np.interp(s, cs, rx), np.interp(s, cs, ry)])  # the turn-back point
    tree = cKDTree(pb)
    for th in rng.uniform(0, 2 * np.pi, N_ROT):
        c, sn = np.cos(th), np.sin(th)
        d = tree.query(p + (pa - p) @ np.array([[c, sn], [-sn, c]]))[0]
        out["rot500"] += (d < R_M[0]).sum() / N_ROT
        out["rot1000"] += (d < R_M[1]).sum() / N_ROT
    same, other = corridor(pool, samples, fl_row, pil, day)
    for p_, idx in (("sd", same), ("od", other)):
        out[f"{p_}_pool"] = len(idx)
        h = matched(pool, idx, len(pb), pa, pa[inn], rng)
        out[f"{p_}500"], out[f"{p_}1000"], out[f"{p_}_in500"], out[f"{p_}_in1000"] = h
    return np.array([out[k] for k in COLS])


def fold(a, lo, hi):
    """Reflect the arcs a at the ends lo and hi (billiard fold: stays inside [lo, hi])."""
    w = hi - lo
    u = np.mod(np.asarray(a, float) - lo, 2 * w)
    return lo + np.where(u > w, 2 * w - u, u)


def shifted_one(cs, rx, ry, s, own, pool, fl_row, pil, day, rng, d_ex=0.0):
    """Vector SH_COLS of the turn-back at arc s: the corridor-keeping null. Own outward climbs (arc in [s - SPAN_M, s]) are moved along the outward track by a random arc offset
    (sign random, magnitude uniform in SHIFT_M, reflected at the ends of the window); the same-day corridor climbs of other pilots (density matched: n_before drawn out of the pool) are moved the
    same way (their arc is the one of the nearest track sample, their lateral offset to the track is kept). The shares are hits of the (unshifted) return climbs within r, averaged over N_SHIFT
    independent shifts of every climb. None when SPAN_M of route is missing. d_ex (m): exclusion zone as in `reuse_one`; the shifts are reflected inside [s - SPAN_M, s - d_ex], so a shifted
    climb never enters the zone."""
    if s < SPAN_M or s + SPAN_M > cs[-1]:
        return None
    arc, cx, cy = own
    b = (arc >= s - SPAN_M) & (arc <= s - d_ex)
    a = (arc > s + d_ex) & (arc <= s + SPAN_M)
    out = np.zeros(len(SH_COLS))
    if not b.any() or not a.any():
        return out
    lo, hi = s - SPAN_M, s - d_ex
    at = lambda g: np.column_stack([np.interp(g, cs, rx), np.interp(g, cs, ry)])
    pb, pa, ab = np.column_stack([cx[b], cy[b]]), np.column_stack([cx[a], cy[a]]), arc[b]
    d_own = pb - at(ab)  # zero up to the interpolation: the climbs lie on the route
    samples = route_samples(cs, rx, ry, lo, hi)
    sarc = np.arange(lo, hi + 1e-6, STEP_M)
    same, _ = corridor(pool, samples, fl_row, pil, day)
    n = len(pb)
    m = min(n, len(same))
    if m:
        pp = pool.tree.data[same]
        j = cKDTree(samples).query(pp)[1]
        ap, d_pool = sarc[j], pp - samples[j]
    for _ in range(N_SHIFT):
        delta = rng.uniform(*SHIFT_M, n) * rng.choice([-1.0, 1.0], n)
        out[:2] += hits(at(fold(ab + delta, lo, hi)) + d_own, pa)
        if m:
            k = np.arange(len(same)) if m == len(same) else rng.choice(len(same), m, replace=False)
            delta = rng.uniform(*SHIFT_M, m) * rng.choice([-1.0, 1.0], m)
            out[2:] += hits(at(fold(ap[k] + delta, lo, hi)) + d_pool[k], pa)
    return out / N_SHIFT


# state shared by the workers (fork)
POOLS = {}
FL = {}


def load_state():
    """POOLS (per cell), FL (flight table arrays) and the keys (flight_id * 1000 + k) of the returning turn-backs."""
    import pandas as pd

    from analyses.motion.paper import run_comeback as rcb
    from analyses.motion.unified import relief80_common as rc

    fl = rc.load_flights(with_profile90=False)
    cell = rcb.cell_of(fl)
    dates = fl["date"].fillna("").to_numpy().astype(object)
    dates = np.where(dates == "", ["flight %d" % i for i in range(len(dates))], dates)  # a flight without a date is its own day
    FL.update(ids=fl["flight_id"].to_numpy(), cell=cell, pil=fl["pcode"].to_numpy(), day=np.unique(dates, return_inverse=True)[1])
    ev = pd.read_parquet(EVENTS, columns=["flight_id", "k", "outcome"])
    ev = ev[ev["outcome"] == "return"]
    FL["ret"] = np.sort(ev["flight_id"].to_numpy().astype(np.int64) * 1000 + ev["k"].to_numpy())
    files = sorted(glob.glob(str(CACHE / "climbs_chunk_*.npz")))
    Z = [np.load(f) for f in files]
    fr, x, y = (np.concatenate([z[k] for z in Z]) for k in ("flight", "x", "y"))
    for c in CELLS:
        m = cell[fr] == c
        POOLS[c] = Pool(x[m], y[m], fr[m], FL["pil"][fr[m]], FL["day"][fr[m]])
    return files


def _work(a):
    """Rows of one chunk: the returning turn-backs of the comeback cache (data rows)."""
    f, base = a
    stem = Path(f).stem
    RD = rows_dir()
    RD.mkdir(exist_ok=True)
    out = RD / f"reuse_{stem}.npz"
    if out.exists():
        return stem, 0.0
    t0 = time.time()
    z = np.load(f)
    cbz = np.load(cb.CACHE / f"comeback_{stem}.npz")
    cl = np.load(CACHE / f"climbs_{stem}.npz")
    oc = np.r_[0, np.cumsum(z["n_coarse"])]
    cs, lx, ly = z["cs"].astype(float), z["lx"], z["ly"]
    fg = cl["flight"]
    cut = {g: (a_, b_) for g, a_, b_ in zip(*_runs(fg))}
    rows, meta = [], []
    sel = cbz["src"] == 0
    for gi, k, s in zip(cbz["flight"][sel], cbz["k"][sel], cbz["s"][sel]):
        if FL["cell"][gi] is None or int(FL["ids"][gi]) * 1000 + int(k) not in _RETSET():
            continue
        r = gi - base
        a_, b_ = oc[r], oc[r + 1]
        if gi not in cut:
            continue
        c0, c1 = cut[gi]
        own = (cl["arc"][c0:c1], cl["x"][c0:c1], cl["y"][c0:c1])
        rng = np.random.default_rng(nm.SEED + int(gi) * 1000 + int(k) + 11)
        v = reuse_one(cs[a_:b_], lx[a_:b_], ly[a_:b_], float(s), own, POOLS[FL["cell"][gi]], int(gi), FL["pil"][gi], FL["day"][gi], rng, D_EX_M)
        if v is not None:
            rows.append(v)
            meta.append((gi, k, s))
    meta = np.array(meta, float).reshape(-1, 3)
    tmp = RD / f"tmp_reuse_{stem}.npz"
    np.savez(tmp, X=np.array(rows).reshape(-1, len(COLS)), flight=meta[:, 0].astype(np.int64), k=meta[:, 1].astype(np.int64), s=meta[:, 2])
    tmp.rename(out)
    return stem, time.time() - t0


_RET = {}


def _RETSET():
    if "s" not in _RET:
        _RET["s"] = set(FL["ret"].tolist())
    return _RET["s"]


def _runs(fg):
    """(flight, start, end) of the runs of equal flight in the sorted array fg."""
    if len(fg) == 0:
        return [], [], []
    cut = np.r_[0, np.flatnonzero(np.diff(fg)) + 1, len(fg)]
    return fg[cut[:-1]], cut[:-1], cut[1:]


def build_rows(workers, limit):
    from analyses.motion.unified import relief80_common as rc

    files = load_state()  # climbs files (checks that step 1 is done)
    chunks = rc.chunk_files()
    assert len(files) == len(chunks), "run --climbs first"
    base, off = [], 0
    for f in chunks:
        base.append(off)
        off += len(np.load(f)["i"])
    todo = [(f, b) for f, b in zip(chunks, base) if not (rows_dir() / f"reuse_{Path(f).stem}.npz").exists() and (cb.CACHE / f"comeback_{Path(f).stem}.npz").exists()]
    todo = todo[:limit] if limit else todo
    print(f"{len(chunks)} chunks, {len(todo)} to do", flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        for n, (stem, dt) in enumerate(pool.imap_unordered(_work, todo)):
            print(f"[{n + 1}/{len(todo)}] {stem} {dt:.0f} s; elapsed {time.time() - t0:.0f} s", flush=True)


def _work_shift(a):
    """shift_<chunk>.npz: SH_COLS for the rows of reuse_<chunk>.npz (same order)."""
    f, base = a
    stem = Path(f).stem
    RD = rows_dir()
    out = RD / f"shift_{stem}.npz"
    if out.exists():
        return stem, 0.0
    t0 = time.time()
    z = np.load(f)
    rz = np.load(RD / f"reuse_{stem}.npz")
    cl = np.load(CACHE / f"climbs_{stem}.npz")
    oc = np.r_[0, np.cumsum(z["n_coarse"])]
    cs, lx, ly = z["cs"].astype(float), z["lx"], z["ly"]
    cut = {g: (a_, b_) for g, a_, b_ in zip(*_runs(cl["flight"]))}
    rows = []
    for gi, k, s in zip(rz["flight"], rz["k"], rz["s"]):
        r = gi - base
        a_, b_ = oc[r], oc[r + 1]
        c0, c1 = cut[gi]
        own = (cl["arc"][c0:c1], cl["x"][c0:c1], cl["y"][c0:c1])
        rng = np.random.default_rng(nm.SEED + int(gi) * 1000 + int(k) + 29)
        v = shifted_one(cs[a_:b_], lx[a_:b_], ly[a_:b_], float(s), own, POOLS[FL["cell"][gi]], int(gi), FL["pil"][gi], FL["day"][gi], rng, D_EX_M)
        assert v is not None
        rows.append(v)
    tmp = RD / f"tmp_shift_{stem}.npz"
    np.savez(tmp, X=np.array(rows).reshape(-1, len(SH_COLS)), flight=rz["flight"], k=rz["k"], s=rz["s"])
    tmp.rename(out)
    return stem, time.time() - t0


def build_shift(workers, limit=None):
    """Step 2b: the corridor-keeping null for every row of step 2 (chunks, resumable)."""
    from analyses.motion.unified import relief80_common as rc

    if not POOLS:
        load_state()
    chunks = rc.chunk_files()
    base, off = [], 0
    for f in chunks:
        base.append(off)
        off += len(np.load(f)["i"])
    todo = [(f, b) for f, b in zip(chunks, base) if (rows_dir() / f"reuse_{Path(f).stem}.npz").exists() and not (rows_dir() / f"shift_{Path(f).stem}.npz").exists()]
    todo = todo[:limit] if limit else todo
    print(f"{len(chunks)} chunks, {len(todo)} shift chunks to do", flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        for n, (stem, dt) in enumerate(pool.imap_unordered(_work_shift, todo)):
            print(f"[{n + 1}/{len(todo)}] shift {stem} {dt:.0f} s; elapsed {time.time() - t0:.0f} s", flush=True)


def build_exclusion(workers, limit=None, zones=None):
    """Step 2c: rows and corridor-keeping null of every exclusion zone of EXCLUSIONS_M (folders CACHE/ex<D>m, resumable)."""
    global D_EX_M
    for d in (zones or EXCLUSIONS_M):
        D_EX_M = float(d)
        try:
            print(f"exclusion zone {d:.0f} m", flush=True)
            build_rows(workers, limit)
            build_shift(workers, limit)
        finally:
            D_EX_M = 0.0


# --- step 3: aggregation -----------------------------------------------------------------------------------------------------------------------

def band(x):
    return [float(np.nanpercentile(x, fz.PCT[0])), float(np.nanpercentile(x, fz.PCT[1]))]


def masks(X):
    """Row masks of the three turn-back sets (all have own outward and return climbs)."""
    c = {k: X[:, COLS.index(k)] for k in COLS}
    base = (c["n_before"] > 0) & (c["n_after"] > 0)
    return {"all": base, "other_day_matched": base & (c["od_pool"] >= c["n_before"]), "matched": base & (c["od_pool"] >= c["n_before"]) & (c["sd_pool"] >= c["n_before"])}


# (name, numerator column, denominator column)
SHARES = {"own500": ("own500", "n_after"), "own1000": ("own1000", "n_after"), "null500": ("rot500", "n_after"), "null1000": ("rot1000", "n_after"),
          "same_day500": ("sd500", "n_after"), "same_day1000": ("sd1000", "n_after"), "other_day500": ("od500", "n_after"), "other_day1000": ("od1000", "n_after"),
          "own_in500": ("own_in500", "n_in"), "own_in1000": ("own_in1000", "n_in"), "same_day_in500": ("sd_in500", "n_in"), "same_day_in1000": ("sd_in1000", "n_in"),
          "other_day_in500": ("od_in500", "n_in"), "other_day_in1000": ("od_in1000", "n_in")}


SHIFT_SHARES = {"shift_own500": ("sh_own500", "n_after"), "shift_own1000": ("sh_own1000", "n_after"), "shift_same_day500": ("sh_sd500", "n_after"), "shift_same_day1000": ("sh_sd1000", "n_after")}
DIFFS = (("own500", "other_day500"), ("own500", "same_day500"), ("same_day500", "other_day500"), ("own1000", "other_day1000"), ("own1000", "same_day1000"),
         ("same_day1000", "other_day1000"), ("own_in500", "other_day_in500"), ("own_in500", "same_day_in500"), ("same_day_in500", "other_day_in500"),
         ("own_in1000", "other_day_in1000"), ("own_in1000", "same_day_in1000"), ("same_day_in1000", "other_day_in1000"), ("own500", "null500"))
SHIFT_DIFFS = (("own500", "shift_own500"), ("own1000", "shift_own1000"), ("same_day500", "shift_same_day500"), ("own500", "shift_same_day500"))


def load_rows(rd):
    """(X (rows, columns), columns, flight row of every row, the loaded reuse files, shifted?, chunks) of the per-turn-back rows in folder rd (reuse_chunk_*.npz + shift_chunk_*.npz)."""
    files = sorted(glob.glob(str(rd / "reuse_chunk_*.npz")))
    Z = [np.load(f) for f in files]
    X = np.concatenate([z["X"] for z in Z])
    fr = np.concatenate([z["flight"] for z in Z])
    cols = list(COLS)
    sfiles = sorted(glob.glob(str(rd / "shift_chunk_*.npz")))
    shifted = len(sfiles) == len(files)
    if shifted:  # the corridor-keeping null, row by row the same turn-backs as the reuse rows
        S = [np.load(f) for f in sfiles]
        assert all(np.array_equal(z["flight"], s["flight"]) and np.array_equal(z["k"], s["k"]) and np.array_equal(z["s"], s["s"]) for z, s in zip(Z, S)), "shift rows do not match the reuse rows"
        X = np.hstack([X, np.concatenate([s["X"] for s in S])])
        cols += SH_COLS
    return X, cols, fr, Z, shifted, len(files)


def blocks(X, cols, shifted, fr, cell, W, inv):
    """{"cells": {cell: {set: stats}}, "terrain": {...}} of the rows X (columns `cols`; flight rows fr; bootstrap weights W (n_boot + 1, flights with rows) and the index inv of every row in them)."""
    M = masks(X)
    col = lambda k: X[:, cols.index(k)]
    shares = dict(SHARES)
    diffs = list(DIFFS)
    if shifted:
        shares.update(SHIFT_SHARES)
        diffs += SHIFT_DIFFS

    def block(fm):
        r = {}
        for sname, sm in M.items():
            m = fm & sm
            w = W[:, inv[m]]  # (n_boot + 1, rows)
            e = {"n_turnbacks": int(m.sum()), "n_flights": int(len(np.unique(fr[m]))), "n_return_climbs": int(col("n_after")[m].sum()), "n_own_outward_climbs": int(col("n_before")[m].sum()),
                 "mean_corridor_pool_same_day": float(col("sd_pool")[m].mean()) if m.any() else None, "mean_corridor_pool_other_day": float(col("od_pool")[m].mean()) if m.any() else None}
            share = {}
            for name, (nu, de) in shares.items():
                num, den = w @ col(nu)[m], w @ col(de)[m]
                share[name] = num / np.where(den > 0, den, np.nan)
            for name, v in share.items():
                e[name] = [float(v[0]), band(v[1:])]
            for a, b in diffs:
                d = share[a] - share[b]
                e[f"diff_{a}_minus_{b}"] = [float(d[0]), band(d[1:])]
            r[sname] = e
        return r

    res = {"cells": {c: block(cell[fr] == c) for c in CELLS}}
    res["terrain"] = {t: block(np.isin(cell[fr], cs_)) for t, cs_ in TERRAIN.items()}  # LL, LM, HM (Alps + Pyrenees) and all four cells pooled
    return res


def aggregate(n_boot=N_BOOT, zones=()):
    """The JSON of the shares. `zones` (m, from EXCLUSIONS_M; their rows built by `build_exclusion`) adds the key "exclusion": {"<D>": {"cells", "terrain", ...}}: the same statistics with the
    outward and the return climbs within D of the turn-back point along the track ignored, on the same turn-backs and the same bootstrap draws."""
    from analyses.motion.paper import run_comeback as rcb
    from analyses.motion.unified import relief80_common as rc

    fl = rc.load_flights()
    cell = rcb.cell_of(fl)
    X, cols, fr, Z, shifted, nfiles = load_rows(CACHE)
    tw = rc.TwoWay(fl, n_boot=n_boot)
    uf, inv = np.unique(fr, return_inverse=True)  # the weights of the flights that have a row only (memory)
    W = np.vstack([np.ones(len(uf))] + [tw.w(b)[uf] for b in range(n_boot)])  # (n_boot + 1, flights with rows)
    res = {"params": {"span_km": SPAN_M / 1e3, "corridor_km": CORR_M / 1e3, "radii_km": [r / 1e3 for r in R_M], "n_sub": N_SUB, "n_rot": N_ROT, "n_boot": n_boot, "chunks": nfiles,
                      "corridor_null": {"shifted": shifted, "shift_km": [SHIFT_M[0] / 1e3, SHIFT_M[1] / 1e3], "n_shift": N_SHIFT,
                                        "text": "every own outward climb (and every same-day corridor climb of the density-matched draw) is moved along the outward track by an arc offset of random sign and magnitude uniform in 2-10 km, reflected at the ends of the 20 km window (the lateral position is kept); the return climbs stay; shares averaged over N_SHIFT independent shifts per turn-back, bands from the same bootstrap draws"},
                      "bootstrap": fz.label("pilots x days (relief80_common.TwoWay), 90% band, differences on the same draw"),
                      "sets": {"matched": "turn-backs whose same-day and other-day corridor pools have at least as many climbs as the own outward route (density matched exactly)",
                               "other_day_matched": "only the other-day pool is required to have at least that many (more turn-backs; same-day column is then sparser)",
                               "all": "every returning turn-back with climbs on both sides; a pool with fewer climbs than the own route is used whole"},
                      "share": "return climbs within r of a climb of the set / return climbs; *_in: among the return climbs lying within the corridor of the outward route"},
           }
    res.update(blocks(X, cols, shifted, fr, cell, W, inv))
    if zones:
        res["exclusion"] = {}
        for d in zones:
            Xd, cd, frd, _, shd, nd = load_rows(rows_dir(d))
            assert nd == nfiles and shd == shifted and np.array_equal(frd, fr), f"exclusion rows of {d:.0f} m are incomplete or not the rows of the main run: run build_exclusion"
            e = {"zone_m": float(d), "text": f"the outward climbs of the {d / 1e3:g} km before the turn-back point (along the track) and the return climbs of the {d / 1e3:g} km after it are ignored, for the data, "
                 "the rotated null, the same-day and other-day pools (the corridor is the outward route up to the zone) and the corridor null (shifts reflected inside the outward arc outside the zone); "
                 "same turn-backs (rows), same bootstrap draws; n_before / n_after count the climbs outside the zone"}
            e.update(blocks(Xd, cd, shd, frd, cell, W, inv))
            res["exclusion"][str(int(d))] = e
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    return res


def figure(res, sname="matched"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from common import palette

    tc = {"lowland": palette.TERRAIN["lowland"], "low mountains": palette.TERRAIN["low"], "high mountains/alps": palette.TERRAIN["high"], "high mountains/pyrenees": palette.TERRAIN["high"]}
    lab = {"lowland": "lowland", "low mountains": "low", "high mountains/alps": "high/Alps", "high mountains/pyrenees": "high/Pyr."}
    kinds = [("own", "o", "own way out"), ("same_day", "s", "same-day corridor"), ("other_day", "D", "other-day corridor"), ("null", "^", "geometric null")]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for ci, c in enumerate(CELLS):
        e = res["cells"][c][sname]
        for ki, (k, mk, lb) in enumerate(kinds):
            v, (lo, hi) = e[f"{k}500"]
            x = ci * 5 + ki
            filled = k != "null"
            ax.errorbar(x, v, [[v - lo], [hi - v]], fmt=mk, color=tc[c] if filled else "w", mfc=tc[c] if k in ("own", "same_day", "other_day") else "w", mec="k" if k != "null" else "0.3",
                        ecolor="k", capsize=2, ms=7, label=lb if ci == 0 else None)
    ax.set_xticks([ci * 5 + 1.5 for ci in range(len(CELLS))], [f"{lab[c]}\n(n={res['cells'][c][sname]['n_turnbacks']})" for c in CELLS])
    ax.set_ylabel("share of the return climbs within 500 m\nof a climb of the set")
    ax.set_ylim(0, None)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False)
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "thermal_reuse.pdf")
    fig.savefig(FIG / "thermal_reuse.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--climbs", action="store_true")
    ap.add_argument("--rows", action="store_true")
    ap.add_argument("--shift", action="store_true")
    ap.add_argument("--exclusion", action="store_true", help="step 2c: rows and corridor null of the exclusion zones; with --aggregate the JSON gets the key exclusion")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--figure-only", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.climbs:
        build_climbs()
    if a.rows:
        build_rows(a.workers, a.limit)
    if a.shift:
        build_shift(a.workers, a.limit)
    if a.exclusion:
        build_exclusion(a.workers, a.limit)
    if a.aggregate or a.figure_only:
        figure(json.loads(OUT.read_text()) if a.figure_only else aggregate(zones=EXCLUSIONS_M if a.exclusion else ()))
