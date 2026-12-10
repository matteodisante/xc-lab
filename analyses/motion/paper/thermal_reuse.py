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


def reuse_one(cs, rx, ry, s, own, pool, fl_row, pil, day, rng):
    """Vector COLS of the turn-back at arc s of the route (cs, rx, ry) of a flight; `own` = (arc, x, y) of its climbs; None when SPAN_M of route is missing."""
    if s < SPAN_M or s + SPAN_M > cs[-1]:
        return None
    arc, cx, cy = own
    b = (arc >= s - SPAN_M) & (arc <= s)
    a = (arc > s) & (arc <= s + SPAN_M)
    pb, pa = np.column_stack([cx[b], cy[b]]), np.column_stack([cx[a], cy[a]])
    out = {k: 0.0 for k in COLS}
    out["n_before"], out["n_after"] = len(pb), len(pa)
    if len(pb) == 0 or len(pa) == 0:
        return np.array([out[k] for k in COLS])
    samples = route_samples(cs, rx, ry, s - SPAN_M, s)
    dr = cKDTree(samples).query(pa)[0]
    inn = dr < CORR_M  # return climbs that are in the corridor
    out["n_in"] = inn.sum()
    out["own500"], out["own1000"] = hits(pb, pa)
    out["own_in500"], out["own_in1000"] = hits(pb, pa[inn])
    p = samples[-1]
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
    out = CACHE / f"reuse_{stem}.npz"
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
        v = reuse_one(cs[a_:b_], lx[a_:b_], ly[a_:b_], float(s), own, POOLS[FL["cell"][gi]], int(gi), FL["pil"][gi], FL["day"][gi], rng)
        if v is not None:
            rows.append(v)
            meta.append((gi, k, s))
    meta = np.array(meta, float).reshape(-1, 3)
    tmp = CACHE / f"tmp_reuse_{stem}.npz"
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
    todo = [(f, b) for f, b in zip(chunks, base) if not (CACHE / f"reuse_{Path(f).stem}.npz").exists() and (cb.CACHE / f"comeback_{Path(f).stem}.npz").exists()]
    todo = todo[:limit] if limit else todo
    print(f"{len(chunks)} chunks, {len(todo)} to do", flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        for n, (stem, dt) in enumerate(pool.imap_unordered(_work, todo)):
            print(f"[{n + 1}/{len(todo)}] {stem} {dt:.0f} s; elapsed {time.time() - t0:.0f} s", flush=True)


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


def aggregate(n_boot=N_BOOT):
    from analyses.motion.paper import run_comeback as rcb
    from analyses.motion.unified import relief80_common as rc

    fl = rc.load_flights()
    cell = rcb.cell_of(fl)
    files = sorted(glob.glob(str(CACHE / "reuse_chunk_*.npz")))
    Z = [np.load(f) for f in files]
    X = np.concatenate([z["X"] for z in Z])
    fr = np.concatenate([z["flight"] for z in Z])
    tw = rc.TwoWay(fl, n_boot=n_boot)
    W = np.vstack([np.ones(len(fl))] + [tw.w(b) for b in range(n_boot)])  # (n_boot + 1, flights)
    M = masks(X)
    col = lambda k: X[:, COLS.index(k)]
    res = {"params": {"span_km": SPAN_M / 1e3, "corridor_km": CORR_M / 1e3, "radii_km": [r / 1e3 for r in R_M], "n_sub": N_SUB, "n_rot": N_ROT, "n_boot": n_boot, "chunks": len(files),
                      "bootstrap": fz.label("pilots x days (relief80_common.TwoWay), 90% band, differences on the same draw"),
                      "sets": {"matched": "turn-backs whose same-day and other-day corridor pools have at least as many climbs as the own outward route (density matched exactly)",
                               "other_day_matched": "only the other-day pool is required to have at least that many (more turn-backs; same-day column is then sparser)",
                               "all": "every returning turn-back with climbs on both sides; a pool with fewer climbs than the own route is used whole"},
                      "share": "return climbs within r of a climb of the set / return climbs; *_in: among the return climbs lying within the corridor of the outward route"},
           "cells": {}}
    for c in CELLS:
        fm = (cell[fr] == c)
        r = {}
        for sname, sm in M.items():
            m = fm & sm
            w = W[:, fr[m]]  # (n_boot + 1, rows)
            e = {"n_turnbacks": int(m.sum()), "n_flights": int(len(np.unique(fr[m]))), "n_return_climbs": int(col("n_after")[m].sum()), "n_own_outward_climbs": int(col("n_before")[m].sum()),
                 "mean_corridor_pool_same_day": float(col("sd_pool")[m].mean()) if m.any() else None, "mean_corridor_pool_other_day": float(col("od_pool")[m].mean()) if m.any() else None}
            share = {}
            for name, (nu, de) in SHARES.items():
                num, den = w @ col(nu)[m], w @ col(de)[m]
                share[name] = num / np.where(den > 0, den, np.nan)
            for name, v in share.items():
                e[name] = [float(v[0]), band(v[1:])]
            for a, b in (("own500", "other_day500"), ("own500", "same_day500"), ("same_day500", "other_day500"), ("own1000", "other_day1000"), ("own1000", "same_day1000"),
                         ("same_day1000", "other_day1000"), ("own_in500", "other_day_in500"), ("own_in500", "same_day_in500"), ("same_day_in500", "other_day_in500"),
                         ("own_in1000", "other_day_in1000"), ("own_in1000", "same_day_in1000"), ("same_day_in1000", "other_day_in1000"), ("own500", "null500")):
                d = share[a] - share[b]
                e[f"diff_{a}_minus_{b}"] = [float(d[0]), band(d[1:])]
            r[sname] = e
        res["cells"][c] = r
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
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--figure-only", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.climbs:
        build_climbs()
    if a.rows:
        build_rows(a.workers, a.limit)
    if a.aggregate or a.figure_only:
        figure(json.loads(OUT.read_text()) if a.figure_only else aggregate())
