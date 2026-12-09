"""Does the way back retrace the way out? Per-turn-back statistics of the relief80 coarse routes (step 1 and 2 of the come-back question).

For every turn-back (arc position s of the coarse route of 500 m, detector of unified/turnbacks.py) with at least SPAN_M of route on both sides:
  idx1, idx3   share of the route in the SPAN_M after the turn (sampled every STEP_M) lying within 1 km / 3 km of the route in the SPAN_M before it
  prof1        the same share (1 km) in the four 5 km slices of distance after the turn
  rot1, rot3   null A: the after-segment turned about the turn point by a uniform random angle (mean of N_ROT draws)
  C            mean heading cosines cos(heading at x1 before, heading at x2 after), x1, x2 in X_KM (heading = direction of the route between a - 1 km and a + 1 km)
The same numbers are computed on the detector null (relief80_legs.rejoin_random_sign: the legs keep shape and length and are re-joined with random-sign headings,
the detector is run again on the new route; the seed of a flight is the one of the legs null), rows with src = 1.

    common/memguard.sh 4 uv run python -m analyses.motion.paper.comeback --build [--workers 4] [--limit N]
Output: one comeback_<chunk>.npz per chunk in CACHE (resumable).
"""

import argparse
import glob
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from analyses.motion.model import noturn_memory as nm
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import relief80_legs as rl
from analyses.motion.unified import turnbacks as tbm

CACHE = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80_extra/comeback_span20_tol1-3km_x4-15")
SPAN_M = 20000.0
STEP_M = 250.0
TOL_M = (1000.0, 3000.0)
X_KM = (4, 6, 10, 15)
HALF_M = 1000.0  # heading = direction between a - HALF_M and a + HALF_M
N_ROT = 4
SLICES = 4
TH_R_M = (500.0, 1000.0)  # thermal reuse radii
PHASES = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80/durations/refit_declared_dt5_relief80_glide1/phases.parquet")
COLS = ["src", "flight", "k", "s", "L", "idx1", "idx3", "prof1", "rot1", "rot3", "C", "th"]
CLIMBS = {}  # flight_id -> centre times (s since the first fix) of its climb phases


def load_climbs():
    """CLIMBS: centre time t_start + duration / 2 of every climb of the phases cache, per flight."""
    import pandas as pd

    p = pd.read_parquet(PHASES, columns=["flight_id", "kind", "t_start", "duration"], filters=[("kind", "==", "climb")])
    p["t"] = p["t_start"].to_numpy(float) + p["duration"].to_numpy(float) / 2
    p = p.sort_values(["flight_id", "t"])
    f = p["flight_id"].to_numpy()
    cut = np.r_[0, np.flatnonzero(np.diff(f)) + 1, len(f)]
    t = p["t"].to_numpy()
    CLIMBS.update({int(f[a]): t[a:b] for a, b in zip(cut[:-1], cut[1:])})


def thermal_reuse(cs, cx, cy, s, carc, rng, p):
    """[n_after, hits(500 m), hits(1 km), rotated hits(500 m), rotated hits(1 km), n_before]: climbs (arcs carc) in the 20 km after the turn within r of a climb of the 20 km
    before (hits), and the same with the after-climbs turned about the turn point p by a random angle (mean of N_ROT draws)."""
    b = carc[(carc >= s - SPAN_M) & (carc <= s)]
    a = carc[(carc > s) & (carc <= s + SPAN_M)]
    out = np.zeros(6)
    out[0], out[5] = len(a), len(b)
    if len(a) == 0 or len(b) == 0:
        return out
    pb = np.column_stack([np.interp(b, cs, cx), np.interp(b, cs, cy)])
    pa = np.column_stack([np.interp(a, cs, cx), np.interp(a, cs, cy)])
    tree = cKDTree(pb)
    d = tree.query(pa)[0]
    out[1:3] = [(d < r).sum() for r in TH_R_M]
    for th in rng.uniform(0, 2 * np.pi, N_ROT):
        c, sn = np.cos(th), np.sin(th)
        dr = tree.query(p + (pa - p) @ np.array([[c, sn], [-sn, c]]))[0]
        out[3:5] += [(dr < r).sum() / N_ROT for r in TH_R_M]
    return out


def heading(cs, cx, cy, a):
    """Unit direction of the route between arc a - HALF_M and a + HALF_M (a array); (n, 2)."""
    d = np.column_stack([np.interp(a + HALF_M, cs, cx) - np.interp(a - HALF_M, cs, cx), np.interp(a + HALF_M, cs, cy) - np.interp(a - HALF_M, cs, cy)])
    n = np.hypot(d[:, 0], d[:, 1])
    return d / np.where(n > 0, n, 1.0)[:, None]


def retrace_one(cs, cx, cy, s, rng, carc=None):
    """(idx1, idx3, prof1 (SLICES,), rot1, rot3, C (len(X)^2,)) of the turn-back at arc s, or None when SPAN_M of route is missing on a side."""
    if s < SPAN_M or s + SPAN_M > cs[-1]:
        return None
    a_b = np.arange(s - SPAN_M, s + 1e-6, STEP_M)
    a_a = np.arange(s + STEP_M, s + SPAN_M + 1e-6, STEP_M)
    bef = np.column_stack([np.interp(a_b, cs, cx), np.interp(a_b, cs, cy)])
    aft = np.column_stack([np.interp(a_a, cs, cx), np.interp(a_a, cs, cy)])
    tree = cKDTree(bef)
    d = tree.query(aft)[0]
    p = bef[-1]
    rot = np.zeros(len(TOL_M))
    for th in rng.uniform(0, 2 * np.pi, N_ROT):
        c, sn = np.cos(th), np.sin(th)
        r = p + (aft - p) @ np.array([[c, sn], [-sn, c]])
        dr = tree.query(r)[0]
        rot += [(dr < t).mean() for t in TOL_M]
    rot /= N_ROT
    sl = len(a_a) // SLICES
    prof = np.array([(d[i * sl:(i + 1) * sl] < TOL_M[0]).mean() for i in range(SLICES)])
    x = np.array(X_KM) * 1e3
    hb, ha = heading(cs, cx, cy, s - x), heading(cs, cx, cy, s + x)
    C = (hb @ ha.T).ravel()  # [i, j]: x1 = X[i] before, x2 = X[j] after
    th = thermal_reuse(cs, cx, cy, s, carc, rng, p) if carc is not None else np.zeros(6)
    return [(d < TOL_M[0]).mean(), (d < TOL_M[1]).mean(), prof, rot[0], rot[1], C, th]


def chunk_rows(z, base, flight_ids=None):
    """Rows (data and detector null) of one chunk npz, as dict of arrays."""
    oc, ot = np.r_[0, np.cumsum(z["n_coarse"])], np.r_[0, np.cumsum(z["n_tb"])]
    cs, cx, cy, tbs, ct = (z[k].astype(float) for k in ("cs", "cx", "cy", "tb_s", "ct"))
    out = {k: [] for k in COLS}

    def add(src, flight, k, s, L, r):
        out["src"].append(src), out["flight"].append(flight), out["k"].append(k), out["s"].append(s), out["L"].append(L)
        for name, v in zip(COLS[5:], r):
            out[name].append(v)

    for r_ in range(len(z["i"])):
        a, b, c, e = oc[r_], oc[r_ + 1], ot[r_], ot[r_ + 1]
        if e == c:
            continue
        gi = base + r_
        rng = np.random.default_rng(nm.SEED + int(gi) + 7)
        fcs, fx, fy = cs[a:b], cx[a:b], cy[a:b]
        tb = np.sort(tbs[c:e])
        carc = None
        if flight_ids is not None:  # arcs of the climbs: the clock of the phases is the time since the first fix
            carc = np.interp(CLIMBS.get(int(flight_ids[gi]), np.zeros(0)), ct[a:b], fcs)
        for k, s in enumerate(tb):
            res = retrace_one(fcs, fx, fy, s, rng, carc)
            if res is not None:
                add(0, gi, k, s, fcs[-1], res)
        nx, ny = rl.rejoin_random_sign(fx, fy, tb, np.random.default_rng(nm.SEED + int(gi)))
        ncs = tbm.arc(nx, ny)
        nts, _, _ = tbm.turnbacks(nx, ny)
        for k, s in enumerate(np.sort(nts)):
            res = retrace_one(ncs, nx, ny, s, rng, carc)
            if res is not None:
                add(1, gi, k, s, ncs[-1], res)
    n = len(out["src"])
    d = {k: np.asarray(out[k]) for k in COLS[:5]}
    for k in COLS[5:]:
        d[k] = np.asarray(out[k], float).reshape(n, -1) if n else np.zeros((0, 1))
    return d


FLIGHT_IDS = None


def _work(a):
    f, base = a
    out = CACHE / f"comeback_{Path(f).stem}.npz"
    if out.exists():
        return f, 0.0
    t0 = time.time()
    d = chunk_rows(np.load(f), base, FLIGHT_IDS)
    tmp = CACHE / f"tmp_{Path(f).stem}.npz"
    np.savez(tmp, **d)
    tmp.rename(out)
    return f, time.time() - t0


def build(workers, limit):
    global FLIGHT_IDS
    CACHE.mkdir(parents=True, exist_ok=True)
    load_climbs()
    FLIGHT_IDS = rc.load_flights(with_profile90=False)["flight_id"].to_numpy()
    files = rc.chunk_files()
    base, off = [], 0
    for f in files:
        base.append(off)
        off += len(np.load(f)["i"])
    todo = [(f, b) for f, b in zip(files, base) if not (CACHE / f"comeback_{Path(f).stem}.npz").exists()]
    todo = todo[:limit] if limit else todo
    print(f"{len(files)} chunks, {len(todo)} to do", flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        for n, (f, dt) in enumerate(pool.imap_unordered(_work, todo)):
            print(f"[{n + 1}/{len(todo)}] {Path(f).name} {dt:.0f} s; elapsed {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.build:
        build(a.workers, a.limit)
