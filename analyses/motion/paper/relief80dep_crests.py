"""The crests on the frozen sample of the motion paper: how close the routes of the high-mountain flights run to the crest lines of the Alps and Pyrenees, and how much of
their direction memory C(u) the crest paths share.

Sample: the relief80 high-mountain (HM) flights, every route cut at its departure (first exit beyond 3 km from the first fix; paper/departure.py), the same pieces and the
same route as the decomposition of the paper (pieces.py, objects.py: glides as flown, thermal pauses replaced by their chord, resampled every 10 m of arc;
paper/run_dep3km.py), kept when at least one glide and at least 90% of the route (selection.MIN_MASK) lie in the Alps or Pyrenees mask (where the crests exist). The crest network
(against/network.py, built from the BD ALTI 25 m DEM: segments with d_d >= 3 km and HR >= 100 m) and the crest paths (crests/crest_paths.py, main branches of at least 2 km) are
those of the earlier uncut pipeline, unchanged. Null: each route turned by a random angle about its centroid and moved to a random place of the mask (pairing.null_route, the
same seeds as against/run_pairing.py), N_NULL = 2 per route.

Two stages, the first resumable by chunk of 200 flights (cache on SSD_DATA, folder named by the parameters, PARAMETERS.md):

    common/memguard.sh 1.5 uv run python -m analyses.motion.paper.relief80dep_crests build --workers 2     # per piece: distances to the network, cos of the tangents
    XC_FREEZE=1 common/memguard.sh 3 uv run python -m analyses.motion.paper.relief80dep_crests json       # bootstrap bands -> out/freeze/relief80dep_crests.json

`build` measures the distance of every PROBE_M-th point (50 m) of a route to the nearest network point (the share of length is read on that sample of the route).
`json` weights the pieces by the pigeonhole bootstrap of relief80_common.TwoWay (pilots x calendar days, 1000 draws, 95% percentile band under XC_FREEZE=1).

JSON keys (out/freeze/relief80dep_crests.json; a quote is {"value", "band": [lo, hi]}, a curve {"value": [...], "band": [[lo...], [hi...]]}):
  params                 deltas, bridge, null count, probe step, lag grid, band level, draws, sources
  counts                 hm_flights (HM flights of the sample with a departure, coarse route), hm_in_mask (coarse route at least 90% in the mask), flights / pieces / pilots / days
                         of the kept routes, route_km, per range; `open`: the same for the open flights (rho > 0.8)
  share.<set>            set = all, open. deltas_m; within_{real,null,diff} and follow_{real,null,diff}: curves over deltas_m of the share of route length within delta of the
                         network (within: every sampled point with d < delta; follow: the runs of d < delta with gaps shorter than 200 m bridged, the share of the earlier
                         uncut pipeline); real: the routes that have a null; null: the two nulls pooled; diff = real - null; ratio_real_over_null
  share.<set>.at_250     the same at 250 m as quotes: within_real, within_null, within_diff, within_ratio, follow_real, follow_null, follow_diff
  memory.<set>           u_m (the lags of the grid kept by both), route (C(u) of the routes) and paths (C(u) of the crest paths) as curves, diff = route - paths
  memory.<set>.at        {"1000", "3000", "10000"}: route, paths, diff, ratio (route / paths) as quotes at u (log-linear interpolation of the lags)
  memory.paths_n         crest paths per range and the paths that enter each lag; memory.routes_n: the flights that enter each lag (set all)
Crest paths: one weight per path, bootstrap over the 50 km cells of the first point of the path (the paths of a network are not independent).
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"  # why: one thread per worker, the pool is the parallelism

import argparse
import json
import resource
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from analyses.motion import freeze as fz
from analyses.motion.against import network as nw, pairing, route_cache
from analyses.motion.crests import crest_geometry as cg, crest_paths as cp
from analyses.motion.decomposition import selection, run_objects as ro
from analyses.motion.decomposition.objects import piece_objects
from analyses.motion.model import corr
from analyses.motion.paper import departure as dp
from analyses.motion.paper import relief80dep_chunks as rcc
from analyses.motion.paper.departure_sample import read_flight
from analyses.motion.unified import relief80_common as rc

assert selection.MODE == "relief80" and selection.DEP == "dep3km", "run with MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km"

HERE = Path(__file__).parent
LAB = HERE.parents[2]
CACHE_ROOT = Path("/Volumes/SSD_DATA/xc-lab/motion/crests_relief80")
NET = route_cache.CACHE / nw.network_name()
REGIONS = selection.REGIONS
TERRAIN = "high"  # first part of the relief80 label
MIN_GLIDES = 1  # as route_cache and the model cache of the paper
N_NULL = 2  # as against/run_pairing.py
PROBE_M = 50.0  # the share of length is read every 50 m of route; why: 5 times fewer distance queries than every 10 m, a thousand points per 50 km, and the thresholds are 100 m and more
SUB = int(round(PROBE_M / corr.H_M))
DELTAS_M = (100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0)
AT_250 = DELTAS_M.index(250.0)
U_AT_M = (1000.0, 3000.0, 10000.0)
PRE_MASK = 0.8  # the coarse (500 m) cut route must have this share in a mask for the flight to be measured; the fine route then has to reach selection.MIN_MASK. why: a flight whose coarse route is far from the mask is far from 0.9 on the fine one
CELL_M = nw.CELL_M  # 50 km cells of the bootstrap of the crest paths
COLS = 1 + 2 * len(DELTAS_M)  # points, then per delta the points within and the points followed (bridged)
NAME = f"hm_dep3km_mask{selection.MIN_MASK:.0%}_glide{MIN_GLIDES}_step{corr.H_M:g}m_probe{PROBE_M:g}m_null{N_NULL}"
CACHE = CACHE_ROOT / NAME
PAPER_JSON = fz.PAPER_OUT / "freeze" / "relief80dep_crests.json"  # the paper reads the freeze run
OUT = fz.out("relief80dep_crests.json")
_STATE = {}


# --- the lag grid -------------------------------------------------------------------------------------------------

def crest_paths():
    """The crest paths of both ranges: (list of (n, 2) arrays, lengths, range index)."""
    paths, length, region = [], [], []
    for r, name in enumerate(REGIONS):
        p, z = cg.load(name)
        paths += p
        length.append(z["length"])
        region.append(np.full(len(p), r))
    return paths, np.concatenate(length), np.concatenate(region)


def lag_grid():
    """(ks, s): the lags of the direction memory in steps and metres, up to the longest crest path (as against/run_against.py)."""
    return cg.lags_m(max(float(np.load(cp.paths_folder() / f"paths_{r}.npz")["length"].max()) for r in REGIONS))


# --- selection ------------------------------------------------------------------------------------------------------

def coarse_candidates(masks):
    """The HM flights with a departure and their coarse cut route's best mask share: a DataFrame flight_id, share, range (the cut chunks of relief80dep_chunks.py in the order
    of the flights of the turn-back cache)."""
    fl = rc.load_flights(with_profile90=False)
    hm = (fl["profile_80"] == "high mountains").to_numpy()
    rows, i0 = [], 0
    for f in sorted(rcc.CUT_CHUNKS.glob("chunk_*.npz")):
        z = np.load(f)
        n = len(z["i"])
        oc = np.r_[0, np.cumsum(z["n_coarse"])]
        lx, ly = z["lx"], z["ly"]
        for r in range(n):
            a, b = oc[r], oc[r + 1]
            if hm[i0 + r] and b - a >= 2:
                share = selection.route_share(masks, np.column_stack([lx[a:b], ly[a:b]]))
                best = max(share, key=share.get)
                rows.append((int(fl["flight_id"].iat[i0 + r]), share[best], best))
        i0 += n
    assert i0 == len(fl)
    return pd.DataFrame(rows, columns=["flight_id", "share", "range"])


def sample_table(masks):
    """(the flights to measure, counts): the HM flights of selection.selected() whose coarse cut route has at least PRE_MASK of its length in a mask."""
    table, _ = selection.selected()
    table = table[table["label"].str.startswith(TERRAIN + "/")]
    cand = coarse_candidates(masks)
    keep = cand[cand["share"] >= PRE_MASK]
    counts = dict(hm_selected=int(len(table)), hm_flights=int(len(cand)), hm_in_mask=int((cand["share"] >= selection.MIN_MASK).sum()), measured=int(table["flight_id"].isin(keep["flight_id"]).sum()))
    return table[table["flight_id"].isin(keep["flight_id"])].sort_values("flight_id").reset_index(drop=True), counts


# --- build ----------------------------------------------------------------------------------------------------------

def init():
    _STATE["masks"] = selection.load_masks()
    _STATE["pmask"] = {r: pairing.Mask(*m) for r, m in _STATE["masks"].items()}
    _STATE["pos"], _STATE["tree"] = {}, {}
    _STATE["ks"] = lag_grid()[0]


def tree(region):
    if region not in _STATE["tree"]:
        pos = np.load(NET / f"net_{region}.npz")["pos"]
        _STATE["tree"][region] = cKDTree(pos)
    return _STATE["tree"][region]


def route_row(tr, route):
    """The COLS numbers of a route (n, 2) at 10 m: the number of probed points (every SUB-th), and per delta of DELTAS_M the probed points with d < delta and the probed points
    followed (runs of d < delta, gaps under nw.BRIDGE_M bridged)."""
    d, _ = tr.query(route[::SUB])
    row = [len(d)]
    for delta in DELTAS_M:
        a, b = nw.follow_spans(d, delta, nw.BRIDGE_M, PROBE_M)
        row += [int((d < delta).sum()), int((b - a).sum())]
    return np.array(row, np.float64)


def measure_pieces(row, runs, want_routes=False):
    """The kept pieces of one flight: (records, counters). A record: piece, range, L, T, centroid, `real` row, `null` rows, has_null, cos at the lags of the grid (NaN where there
    are no pairs); with want_routes the 10 m route too."""
    got = read_flight(row, runs)
    c = dict(flights=1, departed=0, pieces_cut=0, pieces_made=0, pieces_kept=0)
    if got is None:
        return [], c
    plist, _, t_dep, _, _ = got
    if np.isnan(t_dep):
        return [], c
    c["departed"] = 1
    out = []
    for j, p in enumerate(plist):
        cut = dp.cut_piece(p["t0"], p["xy"], p["glide"], t_dep)
        if cut is None:
            continue
        c["pieces_cut"] += 1
        made = piece_objects(cut[1], cut[2])
        if made is None:
            continue
        objects, info = made
        if info["n_glides"] < MIN_GLIDES:
            continue
        c["pieces_made"] += 1
        share = selection.route_share(_STATE["masks"], objects["route_clock"])
        best = max(share, key=share.get)
        if share[best] < selection.MIN_MASK:
            continue
        c["pieces_kept"] += 1
        r = corr.arc_resample(objects["route_clock"], objects["clock"])
        tr = tree(best)
        nulls = [pairing.null_route(r, _STATE["pmask"][best], np.random.default_rng([ro.SEED, int(row.flight_id), j, k])) for k in range(N_NULL)]
        has = all(x is not None for x in nulls)
        t = np.diff(r, axis=0)
        t = t / np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-12)[:, None]
        cos = np.full(len(_STATE["ks"]), np.nan)
        for q, k in enumerate(_STATE["ks"]):
            if k < len(t):
                cos[q] = np.einsum("ij,ij->", t[:-k], t[k:]) / (len(t) - k)
        rec = dict(flight_id=int(row.flight_id), piece=j, range=best, L=float((len(r) - 1) * corr.H_M), T=float(info["T"]), cx=float(r[:, 0].mean()), cy=float(r[:, 1].mean()),
                   has_null=has, real=route_row(tr, r), null=np.array([route_row(tr, x) for x in nulls]) if has else np.zeros((N_NULL, COLS)), cos=cos)
        if want_routes:
            rec["route"] = r
        out.append(rec)
    c["pieces_kept"] = len(out)
    return out, c


def process_chunk(job):
    path, rows = job
    start = time.time()
    runs = ro.read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    recs, tot = [], dict(flights=0, departed=0, pieces_cut=0, pieces_made=0, pieces_kept=0, errors=0, flights_kept=0)
    for row in rows.itertuples():
        try:
            got, c = measure_pieces(row, runs.get(row.flight_id, empty))
        except Exception as e:  # a flight that fails is counted and named, the chunk goes on
            tot["errors"] += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            continue
        recs += got
        for k, v in c.items():
            tot[k] += v
        tot["flights_kept"] += int(len(got) > 0)
    tot["seconds"] = time.time() - start
    tot["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    by = {k: np.array([r[k] for r in recs]) for k in ("flight_id", "piece", "range", "L", "T", "cx", "cy", "has_null")}
    by["pilot"] = rows.set_index("flight_id").loc[by["flight_id"], "pilot"].to_numpy().astype(str)
    by["date"] = rows.set_index("flight_id").loc[by["flight_id"], "date"].to_numpy().astype(str)
    by["real"] = np.array([r["real"] for r in recs]).reshape(-1, COLS)
    by["null"] = np.array([r["null"] for r in recs]).reshape(-1, N_NULL, COLS)
    by["cos"] = np.array([r["cos"] for r in recs], np.float32).reshape(-1, len(_STATE["ks"]))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **by, **{f"stat_{k}": np.array(v) for k, v in tot.items()})
    tmp.replace(path)
    return path.name, tot


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout.strip()


def totals(folder):
    t, files = {}, sorted(folder.glob("chunk_*.npz"))
    for f in files:
        z = np.load(f)
        for k in z.files:
            if k.startswith("stat_"):
                t[k[5:]] = max(t.get(k[5:], 0.0), float(z[k])) if k == "stat_maxrss_mb" else t.get(k[5:], 0.0) + float(z[k])
    return dict(chunks=len(files), **t)


def write_parameters(counts, tot):
    dirty = " (uncommitted changes)" if git(LAB, "status", "--porcelain", "--untracked-files=no") else ""
    (CACHE / "PARAMETERS.md").write_text(f"""# Crests on the frozen sample: routes of the high-mountain flights against the crest network (motion paper, crest figure)

Written by `xc-lab/analyses/motion/paper/relief80dep_crests.py` on {time.strftime("%Y-%m-%d %H:%M")}; xc-lab `{git(LAB, 'rev-parse', '--short', 'HEAD')}`{dirty}, xc-dynamics `{git(LAB / '../xc-dynamics', 'rev-parse', '--short', 'HEAD')}`.

- **Flights.** relief80 high-mountain flights (`selection.selected()`, label `high/...`) whose coarse cut route (`relief80dep_chunks.py`) has at least {PRE_MASK:.0%} in the Alps or Pyrenees mask; {json.dumps(counts)}.
- **Routes.** As `run_dep3km.py`: pieces cut at the departure (first exit beyond 3 km, `departure.cut_piece`), `piece_objects` route with the thermal pauses replaced by their chord,
  resampled every {corr.H_M:g} m; kept with at least {MIN_GLIDES} glide and {selection.MIN_MASK:.0%} of the route in the mask of its range.
- **Network.** `{NET}` (unchanged), distance of every {SUB}-th point ({PROBE_M:g} m) to the nearest network point; per delta of {list(DELTAS_M)} m the points within and the points followed (gaps under {nw.BRIDGE_M:g} m bridged).
- **Null.** {N_NULL} per route, `pairing.null_route`, seeds [{ro.SEED}, flight_id, piece, k] (as `against/run_pairing.py`).
- **Direction memory.** Per piece the mean of t_i . t_(i+k) over the 10 m tangents at the lags of `crest_geometry.lags_m` (up to the longest crest path).
- **Files.** `chunk_<n>.npz` (200 flights each): flight_id, piece, range, L, T, cx, cy, has_null, pilot, date, `real` (P, {COLS}), `null` (P, {N_NULL}, {COLS}), `cos` (P, K), `stat_*`.
- **Run.** {json.dumps(tot)}.
""")


def build(args):
    masks = selection.load_masks()
    table, counts = sample_table(masks)
    print(json.dumps(counts), flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "counts.json").write_text(json.dumps(counts))
    jobs = [(CACHE / f"chunk_{i:05d}.npz", table.iloc[a:a + ro.CHUNK]) for i, a in enumerate(range(0, len(table), ro.CHUNK))]
    todo = [j for j in jobs if not j[0].exists()]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(table)} flights, {len(jobs)} chunks, {len(todo)} to do, {args.workers} workers -> {CACHE}", flush=True)
    t0 = time.time()
    if args.workers == 1:
        init()
        results, pool = map(process_chunk, todo), None
    else:
        pool = Pool(args.workers, initializer=init)
        results = pool.imap_unordered(process_chunk, todo)
    for k, (name, c) in enumerate(results, 1):
        print(f"{name}: {int(c['flights'])} flights, {int(c['pieces_kept'])} pieces kept, {int(c['errors'])} errors, {c['seconds']:.0f} s, peak {c['maxrss_mb']:.0f} MB; {k}/{len(todo)}, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()
    tot = totals(CACHE)
    if len(list(CACHE.glob("chunk_*.npz"))) == len(jobs):
        write_parameters(counts, tot)
    print(json.dumps(tot), flush=True)


# --- the bands ------------------------------------------------------------------------------------------------------

def load_cache():
    """The pieces of the cache as arrays (dict), the counts of the build and the totals."""
    files = sorted(CACHE.glob("chunk_*.npz"))
    z = [np.load(f) for f in files]
    keys = ("flight_id", "piece", "range", "L", "T", "cx", "cy", "has_null", "pilot", "date", "real", "null", "cos")
    d = {k: np.concatenate([x[k] for x in z]) for k in keys}
    keep = d["L"] > 0  # a piece of zero length has no mask share (route_share divides by 0): left out
    d = {k: v[keep] for k, v in d.items()}
    return d, json.loads((CACHE / "counts.json").read_text()), totals(CACHE)


def quote(x, axis=0):
    """{"value": row 0, "band": percentile band of the other rows} of x (draws + 1, ...)."""
    lo, hi = fz.band(x[1:], axis=0)
    return {"value": np.asarray(x[0]).tolist(), "band": [np.asarray(lo).tolist(), np.asarray(hi).tolist()]}


def scalar(x):
    """{"value", "band"} of a 1-D array of draws, row 0 the data."""
    return {"value": float(x[0]), "band": [float(np.nanpercentile(x[1:], fz.PCT[0])), float(np.nanpercentile(x[1:], fz.PCT[1]))]}


def draws(tw, n_pieces, chunk=50):
    """Yield the weight matrices (rows, pieces): row 0 all ones, then the draws of the pigeonhole bootstrap in chunks of `chunk`."""
    yield np.ones((1, n_pieces))
    for a in range(0, tw.n_boot, chunk):
        yield np.vstack([tw.w(b) for b in range(a, min(a + chunk, tw.n_boot))])


def weighted(tw, X):
    """The weighted sums of the columns of X (pieces, columns) for row 0 (the data) and every draw: (1 + draws, columns)."""
    return np.vstack([W @ X for W in draws(tw, len(X))])


def share_curves(d, tw, mask):
    """The shares of length within delta and followed, real and null (the pieces `mask` that have a null), and their difference and ratio, over DELTAS_M (quotes of curves)."""
    m = mask & d["has_null"]
    real, null = d["real"][m], d["null"][m].sum(1)  # the two nulls pooled
    n_null = d["null"].shape[1]
    S = weighted(tw_sub(tw, m), np.hstack([real, null]))
    P = S[:, 0:1], S[:, COLS:COLS + 1]
    out = {"deltas_m": list(DELTAS_M)}
    for name, off in (("within", 1), ("follow", 2)):
        sel = np.arange(len(DELTAS_M)) * 2 + off
        r = S[:, sel] / P[0]
        n = S[:, COLS + sel] / P[1]
        out[f"{name}_real"], out[f"{name}_null"] = quote(r), quote(n)
        out[f"{name}_diff"] = quote(r - n)
        out[f"{name}_ratio"] = quote(r / n)
    out["n_pieces"] = int(m.sum())
    out["n_null_pooled"] = n_null
    return out


class _Sub:
    """A TwoWay restricted to the pieces `m`: the weights of its pieces under the same draws."""

    def __init__(self, tw, m):
        self.tw, self.m, self.n_boot = tw, m, tw.n_boot

    def w(self, b):
        return self.tw.w(b)[self.m]


def tw_sub(tw, m):
    return _Sub(tw, m)


def at_250(sh):
    """The quotes at 250 m of the curves of share_curves."""
    out = {}
    for k in ("within_real", "within_null", "within_diff", "within_ratio", "follow_real", "follow_null", "follow_diff", "follow_ratio"):
        q = sh[k]
        out[k] = {"value": q["value"][AT_250], "band": [q["band"][0][AT_250], q["band"][1][AT_250]]}
    return out


def interp_rows(C, s, u):
    """C (rows, lags) at the lag u by linear interpolation of C in log s, row by row (NaN where u is outside the lags)."""
    x = np.log(s)
    i = np.clip(np.searchsorted(x, np.log(u)) - 1, 0, len(s) - 2)
    w = (np.log(u) - x[i]) / (x[i + 1] - x[i])
    return (1 - w) * C[:, i] + w * C[:, i + 1]


def route_memory(d, tw, mask, ks, s):
    """C(u) of the pieces `mask`: rows (data + draws), lags; and the number of flights entering each lag."""
    L, cos = d["L"][mask], d["cos"][mask]
    ok = (L[:, None] >= s[None, :] / cg.SUPPORT) & np.isfinite(cos)
    X = np.hstack([np.where(ok, cos, 0.0), ok.astype(float)])
    S = weighted(tw_sub(tw, mask), X)
    K = len(s)
    flights = np.array([np.unique(d["flight_id"][mask][ok[:, j]]).size for j in range(K)])
    with np.errstate(divide="ignore", invalid="ignore"):
        return S[:, :K] / S[:, K:], flights


def path_memory(ks, s, size, seed):
    """C(u) of the crest paths: rows (data + draws of the 50 km cells of their first point), lags; and the number of paths entering each lag."""
    paths, length, region = crest_paths()
    off = np.r_[0, np.cumsum([len(p) for p in paths])].astype(np.int64)
    _, cos = cg.per_path(np.ascontiguousarray(np.concatenate(paths)), off, ks)
    ok = cg.enters(length, s) & np.isfinite(cos)
    first = np.array([p[0] for p in paths])
    cell = np.unique(np.floor(first / CELL_M).astype(int), axis=0, return_inverse=True)[1].ravel()
    n = cell.max() + 1
    counts = np.vstack([np.ones((1, n)), np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=size).astype(float)])
    X = np.hstack([np.where(ok, cos, 0.0), ok.astype(float)])
    S = np.vstack([counts[a:a + 50][:, cell] @ X for a in range(0, len(counts), 50)])
    K = len(s)
    with np.errstate(divide="ignore", invalid="ignore"):
        return S[:, :K] / S[:, K:], ok.sum(0), {r: int((region == i).sum()) for i, r in enumerate(REGIONS)}, int(n)


def keep_lags(enter, k=cg.MIN_PATHS):
    """Number of lags kept: up to the first entered by fewer than k pieces."""
    return len(enter) if (enter >= k).all() else int(np.argmin(enter >= k))


def memory_block(Cr, Cp, s, nk):
    """The quotes of the memory of the routes (rows Cr), the paths (rows Cp; draw i of one with draw i of the other) over the first nk lags, and at U_AT_M."""
    Cr, Cp, s = Cr[:, :nk], Cp[:, :nk], s[:nk]
    n = min(len(Cr), len(Cp))
    out = {"u_m": s.tolist(), "route": quote(Cr), "paths": quote(Cp), "diff": quote(Cr[:n] - Cp[:n])}
    out["at"] = {}
    for u in U_AT_M:
        a, b = interp_rows(Cr[:n], s, u), interp_rows(Cp[:n], s, u)
        out["at"][f"{u:g}"] = {"route": scalar(a), "paths": scalar(b), "diff": scalar(a - b), "ratio": scalar(a / b)}
    return out


def counts_block(d, mask):
    k = np.flatnonzero(mask)
    f = np.unique(d["flight_id"][k])
    return {"pieces": int(len(k)), "flights": int(len(f)), "pilots": int(np.unique(d["pilot"][k]).size), "days": int(np.unique(d["date"][k]).size),
            "route_km": float(d["L"][k].sum() / 1e3), "by_range": {r: int(len(np.unique(d["flight_id"][k][d["range"][k] == r]))) for r in REGIONS}}


def make_json():
    t0 = time.time()
    d, counts, tot = load_cache()
    ks, s = lag_grid()
    rho = pd.read_parquet(dp.RHO, columns=["flight_id", "opening_class"]).set_index("flight_id")["opening_class"]
    is_open = (pd.Series(d["flight_id"]).map(rho) == "open").to_numpy()
    tw = rc.TwoWay(pd.DataFrame({"pilot": d["pilot"], "date": d["date"], "flight_id": d["flight_id"]}), n_boot=fz.nboot(rc.N_BOOT))
    Cp, enter_p, n_paths, n_cells = path_memory(ks, s, tw.n_boot, 20261210)
    sets = {"all": np.ones(len(d["L"]), bool), "open": is_open}
    out = {"params": {"deltas_m": list(DELTAS_M), "bridge_m": nw.BRIDGE_M, "probe_m": PROBE_M, "n_null": N_NULL, "n_boot": tw.n_boot, "band_percent": fz.LEVEL, "min_mask": selection.MIN_MASK,
                      "pre_mask": PRE_MASK, "support": cg.SUPPORT, "min_pieces_per_lag": cg.MIN_PATHS, "u_at_m": list(U_AT_M), "network": str(NET), "cache": str(CACHE),
                      "open": "opening_class == open, rho = chord / dmax > 0.8 (paper/opening.py)", "crest_bootstrap_cells_m": CELL_M, "crest_cells": n_cells},
           "counts": {**counts, **counts_block(d, sets["all"]), "open": counts_block(d, sets["open"]), "build": tot}, "share": {}, "memory": {}}
    for name, m in sets.items():
        sh = share_curves(d, tw, m)
        sh["at_250"] = at_250(sh)
        out["share"][name] = sh
        Cr, fl = route_memory(d, tw, m, ks, s)
        nk = min(keep_lags(fl), keep_lags(enter_p))
        out["memory"][name] = memory_block(Cr, Cp, s, nk)
        if name == "all":
            out["memory"]["routes_n"], out["memory"]["paths_n"] = fl[:nk].tolist(), enter_p[:nk].tolist()
            out["memory"]["paths_by_range"] = n_paths
    out["seconds"], out["peak_rss_mb"] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    OUT.write_text(json.dumps(fz.stamp(out, "relief80, high-mountain routes after the departure cut (dep3km) against the crest network"), indent=1))
    print(f"{OUT}: {out['seconds']:.0f} s, peak {out['peak_rss_mb']:.0f} MB", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("build", "json"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, help="build: only this many chunks (a trial)")
    args = p.parse_args()
    {"build": build, "json": lambda a: make_json()}[args.stage](args)


if __name__ == "__main__":
    main()
