"""Heading memory C(u) per LEG of the returned high-mountain flights, against the open routes and the crest paths (motion deck: does a returned route bend like a crest path
between two turn-backs?).

Why per leg: the whole route of a returned flight turns back, cos ~ -1 for the pairs of tangents that straddle a turn-back; C(u) of the whole route measures the turn-backs, not the
bend of the route between them. So the route is cut at its turn-backs and C(u) is the mean over LEGS.

Sample: that of paper/relief80dep_crests.py (the HM flights of the relief80 sample, routes cut at the departure, kept pieces: at least one glide and 90% of the route in the Alps or
Pyrenees mask; `sample_table`, `lag_grid` and the piece/route recipe are copied or imported from it), split by the opening class (paper/opening.py): returned rho < 0.2 (cut into legs),
open rho > 0.8 (the pieces uncut: the check that this code reproduces memory.open.route of the frozen relief80dep_crests.json).

Turn-backs: those of the cut turn-back cache (relief80dep_chunks.CUT_CHUNKS; W = 3 km, 120 deg on the 500 m coarse route, arc positions tb_s from the departure, as leg_correlation.py).
Mapping onto the 10 m route of a piece: by POSITION, in order. The arc positions of the coarse and the 10 m route differ (the 500 m route cuts corners) and the clock of the coarse
cache (`ct`) is not the clock of the fixes read here (it is off by up to an hour on some flights), so neither is carried over. The turn-back is the point (Lambert-93 lx, ly) of the
coarse route at tb_s; on the 10 m route of a piece the candidates are the points within BAND_M = 150 m of the nearest one, grouped in passes (runs of points less than 500 m apart in
arc), and turn-backs are taken in the order of the flight, each at the first pass that lies at least 2 margins after the previous cut (a returned flight passes the same place twice).
A turn-back is given to the piece whose route comes closest to it (so a turn-back near the ends of two pieces is cut once); one farther than TOL_M = 500 m from every kept
piece cuts nothing (a gap, a thermal-only piece, outside the mask). The distance of the
chosen point is stored (`tb_dist`, space check).

Legs: the 10 m route of a piece is cut at its mapped turn-backs, MARGIN_M = 500 m are dropped on each side of each turn-back (the turn itself); the ends that are not turn-backs (the
departure, the landing, the end of a piece) have no margin. So a flight with n turn-backs in its piece has n + 1 legs: way out, complete legs, last leg (all used). A leg gives, per
lag k of the grid of the open memory (crest_geometry.lags_m), the mean of t_i . t_(i+k) over its own 10 m tangents (tangents are taken inside the leg: a reversal never enters a lag);
a leg enters a lag s only if its length is at least s / SUPPORT (0.8) and it has pairs (k < number of tangents), exactly as a piece in relief80dep_crests.route_memory.

Aggregation (the choice): exactly as memory.open.route: C(u) = sum_w(cos) / sum_w(entered), one row per piece (open) or per LEG (returned), i.e. every leg counts once whatever its
length (a leg is the analogue of a route piece), and its weight is that of its flight in the pigeonhole bootstrap, pilots x calendar days (relief80_common.TwoWay, lab factors
pilot, day), 200 draws, 95% percentile band (2.5-97.5). The variant weighted by the number of pairs of each leg at the lag (long legs count more) is written as returned_legs_pairs.

    common/memguard.sh 3 uv run python -m analyses.motion.paper.crest_memory_legs build --workers 3 [--limit N]     # resumable, chunks on SSD_DISANTE
    common/memguard.sh 3 uv run python -m analyses.motion.paper.crest_memory_legs json                              # -> out/crest_memory_legs.json
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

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

from analyses.motion import freeze as fz
from analyses.motion.crests import crest_geometry as cg
from analyses.motion.decomposition import selection, run_objects as ro
from analyses.motion.decomposition.objects import piece_objects
from analyses.motion.model import corr
from analyses.motion.paper import departure as dp
from analyses.motion.paper import opening
from analyses.motion.paper import relief80dep_chunks as rcc
from analyses.motion.paper import relief80dep_crests as rcr
from analyses.motion.paper.departure_sample import read_flight
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import turnbacks as tbk

HERE = Path(__file__).parent
LAB = HERE.parents[2]
MARGIN_M = 500.0  # dropped on each side of a turn-back
MARGIN_PTS = int(round(MARGIN_M / corr.H_M))
N_BOOT = 200
PCT = (2.5, 97.5)  # 95% band
U_AT_M = (1000.0, 3000.0, 10000.0, 20000.0)
CHECK_M = (1000.0, 3000.0, 10000.0)
CHECK_TOL = 0.01
MIN_LEGS = cg.MIN_PATHS  # a lag is quoted where at least this many legs enter it (as the lags kept by the open curve)
CACHE = Path("/Volumes/SSD_DISANTE/xc-lab/motion") / f"crest_memory_legs_v2_margin{MARGIN_M:g}m_step{corr.H_M:g}m"
OUT = HERE / "out" / "crest_memory_legs.json"
FROZEN = HERE / "out" / "freeze" / "relief80dep_crests.json"
CLASSES = {"open": 1, "returned": 0}  # code stored per record
_STATE = {}


# --- the pieces of the method (pure, tested) -------------------------------------------------------------------------------------

TOL_M = 500.0  # a turn-back farther than this from the 10 m route of a piece is not in that piece (the coarse route is within 200 m of the track for 90% of them)
BAND_M = 150.0  # the candidates are the points this close to the nearest one


def locate_turnbacks(r, xy_tb, tol=TOL_M, band=BAND_M, margin=MARGIN_PTS):
    """(cuts, dists): the index on the 10 m route r (n, 2) of each turn-back of xy_tb (m, 2, in the order of the flight) that lies within `tol` of it, and its distance. A turn-back
    is put at the first pass of the route within `band` of its nearest point that is at least 2 * margin points after the previous cut."""
    cuts, dists, prev = [], [], -10 ** 9
    for xy in xy_tb:
        d = np.hypot(r[:, 0] - xy[0], r[:, 1] - xy[1])
        dmin = d.min()
        if dmin > tol:
            continue
        idx = np.flatnonzero(d <= dmin + band)
        passes = np.split(idx, np.flatnonzero(np.diff(idx) >= margin) + 1)
        for p in passes:
            if p[-1] >= prev + 2 * margin:
                p = p[p >= prev + 2 * margin]
                c = int(p[np.argmin(d[p])])
                cuts.append(c)
                dists.append(float(d[c]))
                prev = c
                break
    return cuts, dists


def leg_bounds(n_points, cuts, margin=MARGIN_PTS):
    """Legs of a route of n_points points (indices 0..n_points - 1) cut at the point indices `cuts` (turn-backs), `margin` points dropped on each side of a cut: a list of
    (a, b), the leg is r[a:b + 1], with at least 2 points (one tangent)."""
    cuts = sorted(int(c) for c in cuts)
    starts = [0] + [c + margin for c in cuts]
    ends = [c - margin for c in cuts] + [n_points - 1]
    return [(a, b) for a, b in zip(starts, ends) if b - a >= 1 and a >= 0 and b <= n_points - 1]


def lag_cos(r, ks):
    """Mean of t_i . t_(i+k) over the 10 m tangents of the route r (n, 2) at the lags ks (steps): NaN where k is not smaller than the number of tangents
    (as relief80dep_crests.measure_pieces)."""
    t = np.diff(r, axis=0)
    t = t / np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-12)[:, None]
    cos = np.full(len(ks), np.nan)
    for q, k in enumerate(ks):
        if k < len(t):
            cos[q] = np.einsum("ij,ij->", t[:-k], t[k:]) / (len(t) - k)
    return cos


def legs_cos(r, cuts, ks, margin=MARGIN_PTS):
    """[(length m, cos at the lags ks)] of the legs of the route r cut at the point indices `cuts`."""
    return [((b - a) * corr.H_M, lag_cos(r[a:b + 1], ks)) for a, b in leg_bounds(len(r), cuts, margin)]


# --- the flights ---------------------------------------------------------------------------------------------------------------

def sample_flights(masks):
    """(table of the flights to measure with their opening class, counts): the sample of relief80dep_crests restricted to open and returned flights."""
    table, counts = rcr.sample_table(masks)
    rho = pd.read_parquet(dp.RHO, columns=["flight_id", "rho", "opening_class"]).set_index("flight_id")
    table = table.assign(opening_class=table["flight_id"].map(rho["opening_class"]).to_numpy(), rho=table["flight_id"].map(rho["rho"]).to_numpy())
    counts["by_class"] = {c: int((table["opening_class"] == c).sum()) for c in (*opening.CLASSES,)}
    return table[table["opening_class"].isin(CLASSES)].reset_index(drop=True), counts


def turnback_times(ids):
    """{flight_id: (t_tb (s since the first fix), xy (n, 2) Lambert-93)} of the turn-backs after the departure of the flights `ids`, from the cut turn-back chunks."""
    fl = rc.load_flights(with_profile90=False)
    want = set(int(i) for i in ids)
    out, i0 = {}, 0
    for f in sorted(rcc.CUT_CHUNKS.glob("chunk_*.npz")):
        z = np.load(f)
        n = len(z["i"])
        oc, ot = np.r_[0, np.cumsum(z["n_coarse"])], np.r_[0, np.cumsum(z["n_tb"])]
        for r in range(n):
            fid = int(fl["flight_id"].iat[i0 + r])
            if fid not in want:
                continue
            a, b, c, e = oc[r], oc[r + 1], ot[r], ot[r + 1]
            if b - a < 2:
                out[fid] = (np.zeros(0), np.zeros((0, 2)))
                continue
            cs = z["cs"][a:b].astype(float)
            s = z["tb_s"][c:e].astype(float)
            t = np.interp(s, cs, z["ct"][a:b].astype(float))
            xy = np.column_stack([np.interp(s, cs, z["lx"][a:b]), np.interp(s, cs, z["ly"][a:b])])
            out[fid] = (t, xy)
        i0 += n
    assert i0 == len(fl)
    return out


def init():
    _STATE["masks"] = selection.load_masks()
    _STATE["ks"] = rcr.lag_grid()[0]


def kept_routes(row, runs):
    """[(piece index, 10 m route (n, 2))] of the kept pieces of a flight, as relief80dep_crests.measure_pieces (cut at the departure, >= 1 glide, >= 90% in a mask)."""
    got = read_flight(row, runs)
    if got is None or np.isnan(got[2]):
        return []
    out = []
    for j, p in enumerate(got[0]):
        cut = dp.cut_piece(p["t0"], p["xy"], p["glide"], got[2])
        made = None if cut is None else piece_objects(cut[1], cut[2])
        if made is None or made[1]["n_glides"] < rcr.MIN_GLIDES:
            continue
        objects = made[0]
        if max(selection.route_share(_STATE["masks"], objects["route_clock"]).values()) < selection.MIN_MASK:
            continue
        out.append((j, corr.arc_resample(objects["route_clock"], objects["clock"])))
    return out


def assign_turnbacks(routes, xy_tb, tol=TOL_M):
    """{piece index: turn-backs (m, 2) in flight order}: each turn-back goes to the piece whose route comes closest to it (within `tol`; none if none does), so that a turn-back near
    the ends of two pieces is cut once."""
    best, owner = np.full(len(xy_tb), np.inf), np.full(len(xy_tb), -1)
    for j, r in routes:
        for q, xy in enumerate(xy_tb):
            d = np.hypot(r[:, 0] - xy[0], r[:, 1] - xy[1]).min()
            if d < best[q]:
                best[q], owner[q] = d, j
    return {j: xy_tb[(owner == j) & (best <= tol)] for j, _ in routes}


def measure_flight(row, runs, tb):
    """(records, dists, n_mapped) of a flight. Per kept piece the turn-backs are located and the route cut into legs: a record per leg (code 0 for a returned flight, 2 for an
    open one), and for an OPEN flight also one record of the uncut piece (code 1, leg -1) whose `ncut` is the number of turn-backs in the piece. A record: flight_id, piece, leg,
    L (m), cos (K), code, ncut."""
    ks, recs, dists, n_mapped = _STATE["ks"], [], [], 0
    routes = kept_routes(row, runs)
    is_open = row.opening_class == "open"
    mine = assign_turnbacks(routes, tb[1])
    for j, r in routes:
        cuts, d = locate_turnbacks(r, mine[j])
        dists += d
        n_mapped += len(cuts)
        if is_open:
            recs.append((int(row.flight_id), j, -1, float((len(r) - 1) * corr.H_M), lag_cos(r, ks), 1, len(cuts)))
        for m, (a, b) in enumerate(leg_bounds(len(r), cuts)):
            recs.append((int(row.flight_id), j, m, float((b - a) * corr.H_M), lag_cos(r[a:b + 1], ks), 2 if is_open else 0, len(cuts)))
    return recs, dists, n_mapped


def process_chunk(job):
    path, rows, tbs = job
    start = time.time()
    runs = ro.read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    recs, dists, tot = [], [], dict(flights=0, errors=0, tb_listed=0, tb_mapped=0)
    for row in rows.itertuples():
        try:
            got, d, nm = measure_flight(row, runs.get(row.flight_id, empty), tbs[int(row.flight_id)])
        except Exception as e:
            tot["errors"] += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            continue
        tot["flights"] += 1
        if row.opening_class == "returned":
            tot["tb_listed"] += len(tbs[int(row.flight_id)][0])
            tot["tb_mapped"] += nm
        recs += got
        dists += d
    tot["seconds"] = time.time() - start
    tot["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    rw = rows.set_index("flight_id")
    fid = np.array([r[0] for r in recs], np.int64)
    by = dict(flight_id=fid, piece=np.array([r[1] for r in recs]), leg=np.array([r[2] for r in recs]), L=np.array([r[3] for r in recs]),
              cos=np.array([r[4] for r in recs], np.float32).reshape(-1, len(_STATE["ks"])), tb_dist=np.array(dists),
              cls=np.array([r[5] for r in recs], np.int8), ncut=np.array([r[6] for r in recs], np.int16),
              pilot=rw.loc[fid, "pilot"].to_numpy().astype(str) if len(fid) else np.zeros(0, str),
              date=rw.loc[fid, "date"].to_numpy().astype(str) if len(fid) else np.zeros(0, str))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **by, **{f"stat_{k}": np.array(v) for k, v in tot.items()})
    tmp.replace(path)
    return path.name, tot


def git(*args):
    return subprocess.run(["git", "-C", str(LAB), *args], capture_output=True, text=True).stdout.strip()


def build(args):
    masks = selection.load_masks()
    table, counts = sample_flights(masks)
    print(json.dumps(counts), flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "counts.json").write_text(json.dumps(counts))
    jobs = [(CACHE / f"chunk_{i:05d}.npz", table.iloc[a:a + ro.CHUNK]) for i, a in enumerate(range(0, len(table), ro.CHUNK))]
    todo = [j for j in jobs if not j[0].exists()]
    if args.limit:
        todo = todo[:args.limit]
    tbs = turnback_times(np.concatenate([j[1]["flight_id"].to_numpy() for j in todo])) if todo else {}
    jobs = [(p, rows, {int(f): tbs.get(int(f), (np.zeros(0), np.zeros((0, 2)))) for f in rows["flight_id"]}) for p, rows in todo]
    print(f"{len(table)} flights, {len(jobs)} chunks to do, {args.workers} workers -> {CACHE}", flush=True)
    (CACHE / "PARAMETERS.md").write_text(f"""# Heading memory per leg of the returned HM flights (crest_memory_legs.py)

Written {time.strftime("%Y-%m-%d %H:%M")}, xc-lab `{git('rev-parse', '--short', 'HEAD')}`. Sample of relief80dep_crests.py (HM, dep3km, 90% in mask), open and returned flights; margin {MARGIN_M:g} m
around each turn-back, 10 m route, lags of the open memory curve. Files `chunk_<n>.npz` (200 flights): flight_id, piece, leg (-1: uncut piece of an open flight), L (m), cos (K), tb_dist (m,
space check of the time mapping), cls (1 uncut piece of an open flight, 2 leg of an open flight, 0 leg of a returned flight), ncut (turn-backs in the piece), pilot, date, stat_*. counts: {json.dumps(counts)}
""")
    t0 = time.time()
    if args.workers == 1:
        init()
        results, pool = map(process_chunk, jobs), None
    else:
        pool = Pool(args.workers, initializer=init)
        results = pool.imap_unordered(process_chunk, jobs)
    for k, (name, c) in enumerate(results, 1):
        print(f"{name}: {int(c['flights'])} flights, {int(c['errors'])} errors, tb {int(c['tb_mapped'])}/{int(c['tb_listed'])}, {c['seconds']:.0f} s, peak {c['maxrss_mb']:.0f} MB; "
              f"{k}/{len(jobs)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()


# --- the crest paths cut the same way --------------------------------------------------------------------------------------------

def path_cuts(p):
    """Point indices of the turn-backs of a crest path p (n, 2) every 10 m: the detector of the routes (unified/turnbacks.py, W = 3 km, 120 deg) on the 500 m Lagrangian coarse
    resampling of the path (as the coarse routes), the turn-back put at the 10 m point of its coarse point."""
    k = tbk.coarse(None, p[:, 0], p[:, 1])
    if len(k) < 3:
        return []
    _, _, idx = tbk.turnbacks(p[k, 0], p[k, 1])
    return [int(k[i]) for i in idx]


def crest_rows(paths, ks, cut=True):
    """(parent, L, cos, ncut): per leg of every crest path (cut at its turn-backs, margin as the routes) or, with cut=False, per whole path. parent = index of the path."""
    parent, L, cos, ncut = [], [], [], []
    for i, p in enumerate(paths):
        cuts = path_cuts(p) if cut else []
        ncut.append(len(cuts))
        for a, b in leg_bounds(len(p), cuts):
            parent.append(i)
            L.append((b - a) * corr.H_M)
            cos.append(lag_cos(p[a:b + 1], ks))
    return np.array(parent), np.array(L), np.array(cos), np.array(ncut)


def cell_curve(cell, L, cos, s, size, seed):
    """C(u) of rows (legs) with one weight each, bootstrapped over the 50 km cells of the first point of the parent path (`cell`: cell index of each row), as rcr.path_memory:
    rows (data + draws), lags; and the number of rows entering each lag."""
    ok = (L[:, None] >= s[None, :] / cg.SUPPORT) & np.isfinite(cos)
    X = np.hstack([np.where(ok, cos, 0.0), ok.astype(float)])
    n = cell.max() + 1
    counts = np.vstack([np.ones((1, n)), np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=size).astype(float)])
    S = np.vstack([counts[a:a + 50][:, cell] @ X for a in range(0, len(counts), 50)])
    K = len(s)
    with np.errstate(divide="ignore", invalid="ignore"):
        return S[:, :K] / S[:, K:], ok.sum(0)


# --- the curves ----------------------------------------------------------------------------------------------------------------

def load_cache():
    files = sorted(CACHE.glob("chunk_*.npz"))
    z = [np.load(f) for f in files]
    d = {k: np.concatenate([x[k] for x in z]) for k in ("flight_id", "piece", "leg", "L", "cos", "cls", "ncut", "pilot", "date", "tb_dist")}
    stats = {}
    for x in z:
        for k in x.files:
            if k.startswith("stat_"):
                stats[k[5:]] = max(stats.get(k[5:], 0.0), float(x[k])) if k == "stat_maxrss_mb" else stats.get(k[5:], 0.0) + float(x[k])
    return d, stats, len(files)


def pair_memory(d, tw, mask, s, ks):
    """As rcr.route_memory, but every (leg, lag) weighs its number of pairs (tangents of the leg minus k): long legs count more."""
    L, cos = d["L"][mask], d["cos"][mask]
    ok = (L[:, None] >= s[None, :] / cg.SUPPORT) & np.isfinite(cos)
    npairs = np.where(ok, np.maximum(L[:, None] / corr.H_M - ks[None, :], 0.0), 0.0)
    X = np.hstack([np.where(ok, cos, 0.0) * npairs, npairs])
    S = rcr.weighted(rcr.tw_sub(tw, mask), X)
    K = len(s)
    with np.errstate(divide="ignore", invalid="ignore"):
        return S[:, :K] / S[:, K:]


def band(x):
    lo, hi = np.nanpercentile(x[1:], PCT, axis=0)
    return {"value": x[0].tolist(), "band": [lo.tolist(), hi.tolist()]}


def at(C, s, u):
    a = rcr.interp_rows(C, s, u)
    lo, hi = np.nanpercentile(a[1:], PCT)
    return {"value": float(a[0]), "band": [float(lo), float(hi)]}


def make_json():
    t0 = time.time()
    d, stats, n_chunks = load_cache()
    ks, s = rcr.lag_grid()
    frozen = json.loads(FROZEN.read_text())["memory"]
    fo, u_open = frozen["open"], np.array(frozen["open"]["u_m"])
    assert np.allclose(s[:len(u_open)], u_open), "lag grid differs from memory.open.u_m"
    K = len(u_open)
    ks, s = ks[:K], s[:K]
    d["cos"] = d["cos"][:, :K]
    m_open, m_ret = d["cls"] == 1, d["cls"] == 0
    # open check: uncut open pieces, the same weighting unit (piece) as memory.open.route
    tw_o = rc.TwoWay(pd.DataFrame({"pilot": d["pilot"], "date": d["date"], "flight_id": d["flight_id"]}), n_boot=N_BOOT)
    Co, fl_o = rcr.route_memory(d, tw_o, m_open, ks, s)
    check = {}
    for u in CHECK_M:
        mine, ref = float(rcr.interp_rows(Co[:1], s, u)[0]), fo["at"][f"{u:g}"]["route"]["value"]
        check[f"{u:g}"] = {"mine": mine, "frozen": ref, "diff": mine - ref}
    lag_diff = float(np.nanmax(np.abs(Co[0] - np.array(fo["route"]["value"])[:K])))
    # returned legs
    tw_r = rc.TwoWay(pd.DataFrame({"pilot": d["pilot"], "date": d["date"], "flight_id": d["flight_id"]}), n_boot=N_BOOT)
    Cr, fl_r = rcr.route_memory(d, tw_r, m_ret, ks, s)
    Cp = pair_memory(d, tw_r, m_ret, s, ks)
    legs_n = ((d["L"][m_ret][:, None] >= s[None, :] / cg.SUPPORT) & np.isfinite(d["cos"][m_ret])).sum(0)
    paths_frozen = fo["paths"]
    paths_frozen_value = paths_frozen["value"][:K]
    pv, plo, phi = (np.array(paths_frozen["value"])[:K], np.array(paths_frozen["band"][0])[:K], np.array(paths_frozen["band"][1])[:K])
    res = {"u_m": u_open.tolist(),
           "returned_legs": band(Cr), "returned_legs_pairs": band(Cp),
           "legs_n": legs_n.tolist(), "flights_entering": fl_r.tolist(),
           "open_check": {"at": check, "max_abs_diff_over_lags": lag_diff, "tolerance": CHECK_TOL, "open_pieces_n": int(m_open.sum()), "open_flights_n": int(len(np.unique(d["flight_id"][m_open]))),
                          "route_value": Co[0].tolist(), "frozen_route_value": fo["route"]["value"][:K]},
           "crest_paths_frozen": {"value": pv.tolist(), "band": [plo.tolist(), phi.tolist()], "source": str(FROZEN) + " memory.open.paths"},
           "at": {f"{u:g}": {"returned_legs": at(Cr, s, u), "returned_legs_pairs": at(Cp, s, u), "crest_paths": {
               "value": float(rcr.interp_rows(pv[None], s, u)[0]), "band": [float(rcr.interp_rows(plo[None], s, u)[0]), float(rcr.interp_rows(phi[None], s, u)[0])]},
               "legs_n": int(np.interp(np.log(u), np.log(s), legs_n))} for u in U_AT_M},
           "flights_n": {"returned": int(len(np.unique(d["flight_id"][m_ret]))), "open": int(len(np.unique(d["flight_id"][m_open]))), "returned_legs": int(m_ret.sum())},
           "turnbacks": {"listed": stats["tb_listed"], "mapped_into_kept_pieces": stats["tb_mapped"], "space_check_m": {q: float(np.percentile(d["tb_dist"], q)) for q in (50, 90, 99, 100)}},
           "lags_with_at_least_min_legs": int(np.argmin(legs_n >= MIN_LEGS)) if not (legs_n >= MIN_LEGS).all() else K, "min_legs": MIN_LEGS,
           "params": {"git_sha": git("rev-parse", "--short", "HEAD"), "run": "lab run", "margin_m": MARGIN_M, "n_boot": N_BOOT, "band": "95% percentile (2.5, 97.5)",
                      "bootstrap": "pigeonhole pilots x calendar days (relief80_common.TwoWay, lab factors), weight of a leg = weight of its flight",
                      "aggregation": "mean over legs of the leg-mean cos, each leg once (as memory.open.route per piece); returned_legs_pairs: weighted by pairs", "returned": "rho < 0.2",
                      "leg_enters_lag": "L_leg >= u / 0.8 and k < tangents", "chunks": n_chunks, "build_stats": stats, "cache": str(CACHE)}}
    # open routes cut at their own turn-backs
    m_ol = d["cls"] == 2
    Col, _ = rcr.route_memory(d, tw_o, m_ol, ks, s)
    ol_n = ((d["L"][m_ol][:, None] >= s[None, :] / cg.SUPPORT) & np.isfinite(d["cos"][m_ol])).sum(0)
    # crest paths: uncut (check against memory.open.paths) and cut
    paths, length, _ = rcr.crest_paths()
    first = np.array([p[0] for p in paths])
    cell = np.unique(np.floor(first / rcr.CELL_M).astype(int), axis=0, return_inverse=True)[1].ravel()
    seed = 20261210
    par, Lu, cu, _ = crest_rows(paths, ks, cut=False)
    Cu, _ = cell_curve(cell, length, cu, s, N_BOOT, seed)  # rows are the whole paths in path order; the file's length decides the entry, as rcr.path_memory
    crest_check = {}
    for u in CHECK_M:
        mine, ref = float(rcr.interp_rows(Cu[:1], s, u)[0]), fo["at"][f"{u:g}"]["paths"]["value"]
        crest_check[f"{u:g}"] = {"mine": mine, "frozen": ref, "diff": mine - ref}
    pc, Lc, cc, nc = crest_rows(paths, ks, cut=True)
    Ccl, cl_n = cell_curve(cell[pc], Lc, cc, s, N_BOOT, seed)
    shares = {"crest_paths": {"with_turnback": int((nc > 0).sum()), "paths": int(len(paths)), "share": float((nc > 0).mean()), "share_of_length": float(length[nc > 0].sum() / length.sum())},
              "open_pieces": {"with_turnback": int(((d["ncut"] > 0) & (d["cls"] == 1)).sum()), "pieces": int(m_open.sum()), "share": float(((d["ncut"] > 0)[m_open]).mean()),
                              "share_of_length": float(d["L"][m_open & (d["ncut"] > 0)].sum() / d["L"][m_open].sum())},
              "crest_legs_n": int(len(Lc)), "open_legs_n": int(m_ol.sum())}
    res.update({"crest_legs": {**band(Ccl), "legs_n": cl_n.tolist(), "bootstrap": "50 km cells of the first point of the parent path, as memory.open.paths; one weight per leg"},
                "open_legs": {**band(Col), "legs_n": ol_n.tolist()}, "crest_uncut_check": {"at": crest_check, "max_abs_diff_over_lags": float(np.nanmax(np.abs(Cu[0] - np.array(paths_frozen_value)))),
                "tolerance": CHECK_TOL}, "turnback_share": shares})
    for u in U_AT_M:
        res["at"][f"{u:g}"].update({"open_legs": at(Col, s, u), "crest_legs": at(Ccl, s, u), "open_legs_n": int(np.interp(np.log(u), np.log(s), ol_n)),
                                    "crest_legs_n": int(np.interp(np.log(u), np.log(s), cl_n))})
    res["seconds_json"], res["peak_rss_mb_json"] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({"open_check": check, "max_abs_diff_over_lags": lag_diff}, indent=1))
    print(json.dumps({"crest_uncut_check": crest_check, "shares": shares}, indent=1))
    for u in U_AT_M:
        a = res["at"][f"{u:g}"]
        print(f"u={u:g}: open_legs {a['open_legs']['value']:.3f} {np.round(a['open_legs']['band'], 3)} n {a['open_legs_n']} | crest_legs {a['crest_legs']['value']:.3f} {np.round(a['crest_legs']['band'], 3)} n {a['crest_legs_n']}")
        print(f"u={u:g}: legs {a['returned_legs']['value']:.3f} {np.round(a['returned_legs']['band'], 3)} pairs {a['returned_legs_pairs']['value']:.3f} | paths {a['crest_paths']['value']:.3f} "
              f"{np.round(a['crest_paths']['band'], 3)} | legs_n {a['legs_n']}", flush=True)
    print(f"{OUT}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("build", "json"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, help="build: only this many chunks (a trial)")
    args = p.parse_args()
    {"build": build, "json": lambda a: make_json()}[args.stage](args)


if __name__ == "__main__":
    main()
