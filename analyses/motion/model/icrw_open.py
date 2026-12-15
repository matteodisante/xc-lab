"""Does an intermittent correlated random walk (ICRW) with measured turn-backs, the measured clock and the wind as a drift reproduce alpha*(tau) of OPEN flights, once the initial course is
the real one relative to the wind? Ground frame (with wind) and air frame (wind removed), per terrain (LL, LM, HM) and per wind class of the day (0-2, 2-3, 3-4, > 4 m/s).

The only ingredient added to the ladder rung `loo_home` (bend + reversals + paired legs + wind + clock, no homing) is the initial course: phi0 = direction of the wind at the departure + beta,
beta drawn from the empirical distribution (same terrain x wind class, open flights) of the angle between the AIR route over the first 5 km after the departure and the flight's wind at the
departure. No parameter is fitted to alpha*.

Stages (each resumable, chunks of 100 / 200 flights in CACHE):
  data      every open flight (rho > 0.8, `opening.classify`) with a departure (dep3km): its real 1 s pieces cut at the departure (`departure_sample.read_flight`, `departure.cut_piece`) in the
            ground frame and, for the flights with a wind estimate, in the air frame (positions minus the cumulative window wind, `wind_air.air_positions`, glide flags kept); the sums of
            |increment|^2 per piece (`estimate.piece_sum2`) and beta of the flight.
  sim       each of those flights simulated once from its departure, with its own duration, terrain and window winds (`ladder.population`, no wind estimate: the donor flight of the ladder):
            A0 = loo_home (uniform initial course), A1 = A0 + initial course from beta, B = A1 without wind (air frame of the model). Same seed for the three rungs (common random numbers, the
            seed of the ladder rung loo_home). The tracks are read by `estimate.flight_stats` (same code as the data).
  analysis  out/icrw_open/icrw_open.json: alpha*(tau) per cell and frame with the lab bootstrap (pilots x days, 200 draws, 90%) and the heading memory C(u).
  figure    out/icrw_open/icrw_open.{pdf,png} (alpha*) and icrw_open_C.{pdf,png} (C(u)).

    MOTION_POPULATION=relief80 common/memguard.sh 6 python -m analyses.motion.model.icrw_open --stage data --workers 4
"""

import argparse
import json
import os
import shutil
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import aggregate as agg
from analyses.motion.decomposition import objects as ob
from analyses.motion.decomposition import run_objects as ro
from analyses.motion.decomposition import selection
from analyses.motion.model import estimate as es
from analyses.motion.model import ladder as ld
from analyses.motion.model import simulate as sm
from analyses.motion.paper import departure as dp
from analyses.motion.paper import wind_air as wa
from analyses.motion.paper import wind_terrain as wt
from analyses.motion.paper.departure_sample import read_flight
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import relief80_legs as rl
from analyses.motion.unified import turnbacks as tb

HERE = Path(__file__).parent
OUT = HERE / "out" / "icrw_open"
NAME = "icrw_open_dep3km_relief80_beta5km_seed20261211"
ROOTS = (Path("/Volumes/SSD_DISANTE/xc-lab/motion"), Path("/Volumes/SSD_DATA/xc-lab/motion"))
AIR_C0 = ld.nb.SHARED / "air_c0.json"
SEED0 = ld.SEED0
SEED_BETA = 77
BETA_M = 5000.0  # length of the air route after the departure that gives its direction
POOL_MIN = 30  # flights of a (terrain, wind class) pool; fewer: the pool of the terrain
LAG = 9350
MIN_FLIGHTS = 100  # flights a lag must keep for a terrain (as the macros)
MIN_FLIGHTS_WIND = 30  # and for a wind class (as wind_terrain.MIN_FLIGHTS)
N_BOOT = fz.nboot(200)
TERR = es.TERR
TERR_LONG = {"lowland": 0, "low mountains": 1, "high mountains": 2}
WIND_NAMES = ("0-2", "2-3", "3-4", ">4")
RUNGS = ("A0", "A1", "B")
RUNGS_S = ("A1s", "Bs")  # A1 and B with the fitted glide and break duration laws (clock_fit.py)
SETS = {"base": (RUNGS, "sim"), "s": (RUNGS_S, "sim_s")}
ALL_RUNGS = RUNGS + RUNGS_S
LAG_SHORT = 500
BATCH_DATA, BATCH_SIM = 100, 200
KM_AT = (1, 3, 10, 30)
NOBJ, K = es.NOBJ, len(es.LAGS)
J_LAG = int(np.searchsorted(es.LAGS, LAG))
J_SHORT = int(np.argmin(np.abs(es.LAGS - LAG_SHORT)))
G = {}
NOTAB = np.full((1, 1), np.nan)


def cache_dir():
    """The cache folder: the one that exists, else the first disk with 3 GB free (SSD_DISANTE, else SSD_DATA)."""
    for r in ROOTS:
        if (r / NAME).exists():
            return r / NAME
    for r in ROOTS:
        if r.parent.exists() and shutil.disk_usage(r.parent).free > 3e9:
            return r / NAME
    raise RuntimeError("no disk with free space for the cache")


# ------------------------------------------------------------------------------------------------------------ pieces of the method
def wrap(a):
    """Angle wrapped to (-pi, pi]."""
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


def route_heading(t, x, y, length_m=BETA_M):
    """Direction (rad) of the chord from the first point of the route to the first point of its coarse route (500 m Lagrangian) whose arc length reaches `length_m`; NaN if the route is shorter."""
    if len(t) < 2:
        return float("nan")
    k = tb.coarse(np.asarray(t, float), np.asarray(x, float), np.asarray(y, float))
    px, py = np.asarray(x, float)[k], np.asarray(y, float)[k]
    s = tb.arc(px, py)
    j = int(np.searchsorted(s, length_m))
    if j >= len(s):
        return float("nan")
    return float(np.arctan2(py[j] - py[0], px[j] - px[0]))


def beta_of(t, x, y, wind_xy, length_m=BETA_M):
    """beta = direction of the air route over its first `length_m` (route_heading) minus the direction of the wind vector `wind_xy`, wrapped to (-pi, pi]."""
    h = route_heading(t, x, y, length_m)
    return float(wrap(h - np.arctan2(wind_xy[1], wind_xy[0])))


def wind_at(wx, wy, k0, shift, fx, fy, t):
    """Wind vector of the window of the time t (simulator convention: window floor((t + shift) / 3600) - k0; no estimate: fallback)."""
    k = int(np.floor((t + shift) / 3600.0)) - k0
    if 0 <= k < len(wx) and not np.isnan(wx[k]):
        return float(wx[k]), float(wy[k])
    return float(fx), float(fy)


def pack_to_wins(w):
    """{window: (wx, wy)}, fallback and shift of a packed wind (ladder.population)."""
    wx, wy, k0, shift, fx, fy = w
    return {k0 + j: (float(a), float(b)) for j, (a, b) in enumerate(zip(wx, wy)) if np.isfinite(a)}, (float(fx), float(fy)), float(shift)


# ------------------------------------------------------------------------------------------------------------ the flights
def setup():
    """G: the open flights with a departure: DataFrame `fl` (flight_id, ti, wcls, own, pilot, date, row_group, ...) in the table order, `pop` the ladder population restricted to them (the
    flights with a departure and a duration beyond it), `rows` the selection table rows of the flights."""
    d = pd.read_parquet(dp.TABLE, columns=["flight_id", "terrain", "t_dep", "duration", "opening_class"])
    d = d[(d["opening_class"] == "open") & d["t_dep"].notna()]
    pop = ld.population()
    keep = np.flatnonzero(np.isin(pop["fid"], d["flight_id"].to_numpy()))
    sub = {k: pop[k][keep] for k in ("fid", "ti", "T", "t_dep", "wcls", "own")}
    sub["wind"] = [pop["wind"][i] for i in keep]
    table, _ = selection.selected()
    table = table[table["flight_id"].isin(d["flight_id"])].sort_values(["row_group", "flight_id"]).reset_index(drop=True)
    fl = table[["flight_id", "pilot", "date", "row_group"]].copy()
    fl["ti"] = d.set_index("flight_id")["terrain"].map(TERR_LONG).reindex(fl["flight_id"]).to_numpy()
    where = pd.Series(np.arange(len(sub["fid"])), index=sub["fid"])
    pos = where.reindex(fl["flight_id"]).to_numpy()
    fl["in_pop"] = np.isfinite(pos)
    p = np.nan_to_num(pos, nan=0).astype(int)
    fl["own"] = np.where(fl["in_pop"], sub["own"][p], False)
    fl["wcls"] = np.where(fl["in_pop"], sub["wcls"][p], -1)
    G.update(fl=fl, table=table, pop=sub, popidx=dict(zip(sub["fid"].tolist(), range(len(sub["fid"])))))
    return fl


# ------------------------------------------------------------------------------------------------------------ stage data
def air_pieces(plist, t_first, wins, fb, shift):
    """The positions of the pieces `plist` (time order) in the air frame: fixes minus the cumulative window wind of the whole flight (`wind_air.air_positions` on the pieces put one after the other)."""
    t = np.concatenate([p["t0"] + np.arange(len(p["xy"])) for p in plist])
    xy = np.vstack([p["xy"] for p in plist])
    xa, ya = wa.air_positions(t - t_first, xy[:, 0], xy[:, 1], wins, fb, shift)
    out, a = [], 0
    for p in plist:
        n = len(p["xy"])
        out.append(np.column_stack([xa[a:a + n], ya[a:a + n]]))
        a += n
    return out


def cut_sums(t0s, xys, glides, t_dep):
    """[(n, sum2, T)] of the pieces cut at t_dep, and the cut pieces (t0, xy, glide)."""
    sums, cuts = [], []
    for t0, xy, g in zip(t0s, xys, glides):
        c = dp.cut_piece(t0, xy, g, t_dep)
        if c is None:
            continue
        r = es.piece_sum2(c[1], c[2])
        if r is not None:
            sums.append(r)
            cuts.append(c)
    return sums, cuts


def flight_record(row, runs, wins, fb, shift_w):
    """dict of one real flight: ground piece sums, air piece sums (None without a wind estimate), beta and the wind at the departure; None if the flight has no departure."""
    got = read_flight(row, runs)
    if got is None:
        return None
    plist, t_first, t_dep, _, shift = got
    if np.isnan(t_dep) or not plist:
        return None
    plist = sorted(plist, key=lambda p: p["t0"])
    rec = {"fid": int(row.flight_id), "g": cut_sums([p["t0"] for p in plist], [p["xy"] for p in plist], [p["glide"] for p in plist], t_dep)[0], "a": None, "beta": np.nan, "wdep": np.nan}
    if wins is not None:
        xa = air_pieces(plist, t_first, wins, fb, shift_w)
        sums, cuts = cut_sums([p["t0"] for p in plist], xa, [p["glide"] for p in plist], t_dep)
        rec["a"] = sums
        if cuts:
            w = wins.get(int(np.floor((t_dep - t_first + shift_w) / 3600.0)), fb)
            t = np.concatenate([c[0] + np.arange(len(c[1])) for c in cuts])
            xy = np.vstack([c[1] for c in cuts])
            rec["beta"] = beta_of(t, xy[:, 0], xy[:, 1], w)
            rec["wdep"] = float(np.hypot(*w))
    return rec


def pack_pieces(lst):
    """{fid, n, s2, T} arrays of [(fid, (n, s2, T))]."""
    if not lst:
        return {"fid": np.zeros(0, int), "n": np.zeros((0, K), int), "s2": np.zeros((0, NOBJ, K)), "T": np.zeros(0)}
    return {"fid": np.array([f for f, _ in lst]), "n": np.array([r[0] for _, r in lst]), "s2": np.array([r[1] for _, r in lst]), "T": np.array([r[2] for _, r in lst])}


def data_chunk(job):
    k, rows = job
    out = G["cache"] / "data" / f"chunk_{k:05d}.npz"
    if out.exists():
        return k, 0
    runs = ro.read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    recs = []
    for row in rows.itertuples():
        fid = int(row.flight_id)
        i = G["popidx"].get(fid)
        wins = fb = shift_w = None
        if i is not None and G["pop"]["own"][i]:
            wins, fb, shift_w = pack_to_wins(G["pop"]["wind"][i])
        try:
            r = flight_record(row, runs.get(fid, empty), wins, fb, shift_w)
        except Exception as e:  # a flight that fails is left out of both frames
            print(f"flight {fid}: {type(e).__name__}: {e}", flush=True)
            continue
        if r is not None:
            recs.append(r)
    g = pack_pieces([(r["fid"], p) for r in recs for p in r["g"]])
    a = pack_pieces([(r["fid"], p) for r in recs if r["a"] is not None for p in r["a"]])
    tmp = out.with_name(out.stem + "_tmp.npz")
    np.savez_compressed(tmp, fid=np.array([r["fid"] for r in recs]), has_air=np.array([r["a"] is not None for r in recs]), beta=np.array([r["beta"] for r in recs]),
                        wdep=np.array([r["wdep"] for r in recs]), **{f"g_{k_}": v for k_, v in g.items()}, **{f"a_{k_}": v for k_, v in a.items()})
    tmp.rename(out)
    return k, len(recs)


def run_pool(fn, jobs, workers, label):
    t0 = time.time()
    if workers <= 1:
        for n, j in enumerate(jobs, 1):
            r = fn(j)
            if n % 10 == 0 or n == len(jobs):
                print(f"{label} [{n}/{len(jobs)}] {(time.time() - t0) / 60:.1f} min", flush=True)
        return
    with get_context("fork").Pool(workers) as pool:
        for n, _ in enumerate(pool.imap_unordered(fn, jobs), 1):
            if n % 10 == 0 or n == len(jobs):
                print(f"{label} [{n}/{len(jobs)}] {(time.time() - t0) / 60:.1f} min", flush=True)


def stage_data(workers, limit=None):
    setup()
    cache = G["cache"] = cache_dir()
    (cache / "data").mkdir(parents=True, exist_ok=True)
    write_parameters(cache)
    table = G["table"]
    jobs = [(k, table.iloc[a:a + BATCH_DATA]) for k, a in enumerate(range(0, len(table), BATCH_DATA))]
    jobs = [j for j in jobs if not (cache / "data" / f"chunk_{j[0]:05d}.npz").exists()]
    jobs = jobs[:limit] if limit else jobs
    print(f"{len(table)} open flights with a departure, {len(jobs)} chunks to do, cache {cache}", flush=True)
    run_pool(data_chunk, jobs, workers, "data")


def read_data(cache):
    """DataFrame of the flights read (flight_id, has_air, beta, wdep) and the piece arrays g, a."""
    fs = sorted((cache / "data").glob("chunk_?????.npz"))
    zs = [np.load(f) for f in fs]
    fl = pd.DataFrame({k: np.concatenate([z[k] for z in zs]) for k in ("fid", "has_air", "beta", "wdep")})
    pc = {fr: {k: np.concatenate([z[f"{fr}_{k}"] for z in zs]) for k in ("fid", "n", "s2", "T")} for fr in ("g", "a")}
    return fl, pc


def beta_pools(fl, ti, wcls):
    """{(terrain, wind class): betas of the open flights with a wind estimate}; wind class -1: the whole terrain."""
    ok = np.asarray(fl["has_air"]) & np.isfinite(np.asarray(fl["beta"]))
    b = np.asarray(fl["beta"])
    pools = {}
    for t in range(3):
        m = ok & (ti == t)
        pools[(t, -1)] = b[m]
        for c in range(4):
            pools[(t, c)] = b[m & (wcls == c)]
    return pools


def draw_beta(pools, ti, wcls, own, fid):
    """beta of a simulated flight: from its (terrain, wind class) pool (the pool of the terrain when it has no wind estimate or the pool has fewer than POOL_MIN flights)."""
    pool = pools[(ti, wcls)] if own and wcls >= 0 and len(pools[(ti, wcls)]) >= POOL_MIN else pools[(ti, -1)]
    return float(np.random.default_rng(np.random.SeedSequence([SEED0, SEED_BETA, fid])).choice(pool))


# ------------------------------------------------------------------------------------------------------------ stage sim
def rung_flags():
    B, R, W, C, PR = ld.B, ld.R, ld.W, ld.C, ld.PR
    a, b = ld.flags(B, R, W, C, PR), ld.flags(B, R, C, PR)
    return {"A0": a, "A1": a, "B": b, "A1s": a, "Bs": b}


def sim_flight(i, rung, beta):
    """(cls, alpha piece or None, flight vector or None) of simulated flight i of G['pop'] under the rung; `beta` None: uniform initial course."""
    pop = G["pop"]
    ti, fid, T, t_dep = int(pop["ti"][i]), int(pop["fid"][i]), float(pop["T"][i]), float(pop["t_dep"][i])
    t = ld.G["inputs"]["E"][TERR[ti]]
    P = t["P"].copy()
    P[sm.T_H] = -1.0
    wx, wy, k0, shift, fx, fy = pop["wind"][i]
    phi0 = np.nan
    if beta is not None:
        w = wind_at(wx, wy, k0, shift, fx, fy, max(int(t_dep), 1))
        phi0 = float(np.arctan2(w[1], w[0]) + beta)
    seed = int(np.random.SeedSequence([SEED0, ld.RUNGS["loo_home"][0], fid]).generate_state(1)[0])
    qtab = G["qtabs"][TERR[ti]] if rung in RUNGS_S else NOTAB
    x, y, g, n = sm.simulate_dur(seed, T, t_dep, P, rung_flags()[rung], t["legx"], t["legS"], wx, wy, k0, shift, fx, fy, phi0, qtab)
    st = es.flight_stats(x, y, g, n, t_dep, comeback=False)
    return st["cls"], st["alpha"], st["V"]


def sim_chunk(job):
    k, idx = job
    rungs, sub = G["rungs"], G["subdir"]
    out = G["cache"] / sub / f"chunk_{k:05d}.npz"
    if out.exists():
        return k, 0
    pop = G["pop"]
    res = {r: [] for r in rungs}
    Vs = np.zeros((len(rungs), 3, 2, 3, rl.NFEAT))
    for i in idx:
        ti, fid, own, wc = int(pop["ti"][i]), int(pop["fid"][i]), bool(pop["own"][i]), int(pop["wcls"][i])
        beta = draw_beta(G["pools"], ti, wc, own, fid)
        for ri, r in enumerate(rungs):
            cls, alpha, V = sim_flight(i, r, None if r == "A0" else beta)
            res[r].append((fid, cls, alpha))
            if V is not None and cls >= 0:
                Vs[ri, ti, int(own), cls] += V
    arr = {"V": Vs}
    for r in rungs:
        has = [x for x in res[r] if x[2] is not None]
        arr[f"{r}_fid"] = np.array([x[0] for x in res[r]])
        arr[f"{r}_cls"] = np.array([x[1] for x in res[r]])
        p = pack_pieces([(x[0], x[2]) for x in has])
        arr.update({f"{r}_p{k_}": v for k_, v in p.items()})
    tmp = out.with_name(out.stem + "_tmp.npz")
    np.savez_compressed(tmp, **arr)
    tmp.rename(out)
    return k, len(idx)


def stage_sim(workers, limit=None, which="base"):
    setup()
    cache = G["cache"] = cache_dir()
    G["rungs"], G["subdir"] = SETS[which]
    if which == "s":
        z = np.load(cache / "clock_tables.npz")
        G["qtabs"] = {c: np.vstack([z[f"{c}_glide_q"], z[f"{c}_break_q"], z[f"{c}_glide_r"], z[f"{c}_break_r"]]) for c in TERR}
    fl, _ = read_data(cache)
    pop = G["pop"]
    m = fl.merge(G["fl"][["flight_id", "ti", "wcls"]], left_on="fid", right_on="flight_id")
    G["pools"] = beta_pools(m, m["ti"].to_numpy(), m["wcls"].to_numpy())
    ld.load_inputs()
    (cache / G["subdir"]).mkdir(exist_ok=True)
    order = np.argsort(pop["fid"])
    jobs = [(k, order[a:a + BATCH_SIM]) for k, a in enumerate(range(0, len(order), BATCH_SIM))]
    jobs = [j for j in jobs if not (cache / G["subdir"] / f"chunk_{j[0]:05d}.npz").exists()]
    jobs = jobs[:limit] if limit else jobs
    print(f"{G['rungs']}: {len(order)} flights to simulate, {len(jobs)} chunks, pools {{(t, c): n}} {({k: len(v) for k, v in G['pools'].items()})}", flush=True)
    run_pool(sim_chunk, jobs, workers, "sim")


def read_sim(cache):
    """{rung: DataFrame fid, cls}, {rung: piece arrays} and {rung: flight-vector sums V (terrain, own, class, NFEAT)} of the rungs whose chunks exist."""
    flights, pieces, Vs = {}, {}, {}
    for rungs, sub in SETS.values():
        fs = sorted((cache / sub).glob("chunk_?????.npz"))
        if not fs:
            continue
        zs = [np.load(f) for f in fs]
        for ri, r in enumerate(rungs):
            flights[r] = pd.DataFrame({"fid": np.concatenate([z[f"{r}_fid"] for z in zs]), "cls": np.concatenate([z[f"{r}_cls"] for z in zs])})
            pieces[r] = {k: np.concatenate([z[f"{r}_p{k}"] for z in zs]) for k in ("fid", "n", "s2", "T")}
            Vs[r] = sum(z["V"][ri] for z in zs)
    return flights, pieces, Vs


# ------------------------------------------------------------------------------------------------------------ stage analysis
def alpha_rows(P, cell, W, n_cells, min_flights):
    """alpha*(tau) of the object flight: row 0 the point, then one row per weight vector of W (draws, cells). P: piece arrays (fid, n, s2, T); cell: the cell of each piece.
    Returns (lags used, (1 + draws, lags), flights per lag)."""
    chunk = {"flight_id": P["fid"], "n": P["n"], "sum2": P["s2"], "T": P["T"]}
    M, _, _, _, _ = agg.stream([chunk], cell, np.empty(0, int), np.inf, agg.SUPPORT, n_cells, n_objects=NOBJ, load=lambda f: f)
    rows = np.vstack([np.ones((1, n_cells)) @ M] + [W[i:i + 100].astype(np.float64) @ M for i in range(0, len(W), 100)])
    ok = (P["n"] > 0) & (P["T"][:, None] >= es.LAGS / agg.SUPPORT)
    fl = np.array([np.unique(P["fid"][ok[:, j]]).size for j in range(K)])
    logs = agg.chain(rows, fl, min_flights, NOBJ)
    al = agg.alpha_of(logs)[:, :, ob.OBJECTS.index("flight")]
    return es.LAGS[:logs.shape[1]], al, fl[:logs.shape[1]]


def curve(P, fids, Wfull, rowpos, min_flights):
    """Curve dict of the pieces of the flights `fids` (sorted, unique): alpha*(tau) point, band (lab bootstrap, weights of the same flights in Wfull via rowpos: fid -> row), value at LAG."""
    fids = np.unique(fids)
    sel = np.isin(P["fid"], fids)
    Q = {k: v[sel] for k, v in P.items()}
    if len(Q["fid"]) == 0 or len(fids) < min_flights:
        return None
    cell = np.searchsorted(fids, Q["fid"])
    W = Wfull[:, [rowpos[f] for f in fids]]
    lags, al, nfl = alpha_rows(Q, cell, W, len(fids), min_flights)
    lo, hi = fz.band(al[1:])
    out = {"flights": int(len(fids)), "lags": lags.tolist(), "alpha": _l(al[0]), "lo": _l(lo), "hi": _l(hi), "flights_at_lag": nfl.tolist(), "at_lag": None}
    if len(lags) > J_LAG and lags[J_LAG] == LAG:
        out["at_lag"] = {"lag_s": LAG, "value": float(al[0, J_LAG]), "lo": float(lo[J_LAG]), "hi": float(hi[J_LAG])}
    if len(lags) > J_SHORT:
        out["at_short"] = {"lag_s": int(es.LAGS[J_SHORT]), "value": float(al[0, J_SHORT]), "lo": float(lo[J_SHORT]), "hi": float(hi[J_SHORT])}
    return out


def _l(a):
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(a, float)]


def inside(c, band):
    """True when the model value at LAG of curve c lies inside the data band at LAG."""
    if not c or not band or not c["at_lag"] or not band["at_lag"]:
        return None
    return bool(band["at_lag"]["lo"] <= c["at_lag"]["value"] <= band["at_lag"]["hi"])


def heading_summary(V):
    """(u_m, C_all) of the flight vectors summed in V (as air_c0.summary: three identical rows, min flights 100), or None."""
    rl._STATE["minf"] = MIN_FLIGHTS
    d = rl.safe(rl.decomp_summary, np.vstack([V, V, V]), True)
    return None if d is None else (d["u_m"], d["curves"]["C_all"]["value"], int(rl.feat(np.vstack([V, V, V]), "flights")[0, 0]))


def c_at(u, c, km):
    return float(np.interp(km * 1e3, u, c)) if km * 1e3 <= u[-1] else None


def c_block(u, c, n):
    return {"flights": n, "u_m": [float(x) for x in u], "C": _l(c), "at_km": {str(k): c_at(u, c, k) for k in KM_AT}}


def stage_analysis():
    setup()
    cache = cache_dir()
    fl_d, pc = read_data(cache)
    flights, pieces, Vs = read_sim(cache)
    fl = G["fl"][G["fl"]["flight_id"].isin(fl_d["fid"])].reset_index(drop=True)
    rowpos = {int(f): i for i, f in enumerate(fl["flight_id"])}
    tw = rc.TwoWay(fl.assign(date=fl["date"]), n_boot=N_BOOT, seed=rc.SEED)
    Wfull = np.stack([tw.w(b) for b in range(N_BOOT)]).astype(np.float32)
    fid_of = lambda m: fl["flight_id"].to_numpy()[m]
    ti, own, wc = fl["ti"].to_numpy(), fl["own"].to_numpy(), fl["wcls"].to_numpy()
    has_air = set(fl_d["fid"][fl_d["has_air"]].tolist())
    in_air = np.array([f in has_air for f in fl["flight_id"]])
    done = [r for r in ALL_RUNGS if r in flights]
    open_sim = {r: set(flights[r]["fid"][flights[r]["cls"] == 0].tolist()) for r in done}
    all_sim = {r: set(flights[r]["fid"].tolist()) for r in done}
    res = {"definition": __doc__.split("\n\n")[0], "lags_s": es.LAGS.tolist(), "lag_s": LAG, "terrains": {}}

    def cell(cm, min_f):
        """Curves of one cell (boolean mask cm over `fl`)."""
        base = fid_of(cm)
        out = {"flights_open_data": int(cm.sum()), "flights_with_wind": int((cm & in_air).sum())}
        g_all = curve(pc["g"], base, Wfull, rowpos, min_f)
        own_ids = fid_of(cm & in_air)
        def sim(r, ids, pool=open_sim):
            return curve(pieces[r], np.array(sorted(pool[r] & set(ids.tolist()))), Wfull, rowpos, min_f)

        out["g"] = {"data": g_all, **{r: sim(r, base) for r in ("A0", "A1", "A1s") if r in done}, "A1_all_sim": sim("A1", base, all_sim)}
        out["g_own"] = {"data": curve(pc["g"], own_ids, Wfull, rowpos, min_f), **{r: sim(r, own_ids) for r in ("A0", "A1", "A1s") if r in done}}
        out["a"] = {"data": curve(pc["a"], own_ids, Wfull, rowpos, min_f), **{r: sim(r, own_ids) for r in ("B", "Bs") if r in done}, "B_all_sim": sim("B", own_ids, all_sim)}
        out["pass"] = {f"g_{r}": inside(out["g"].get(r), out["g"]["data"]) for r in ("A0", "A1", "A1s")}
        out["pass"].update({f"a_{r}": inside(out["a"].get(r), out["a"]["data"]) for r in ("B", "Bs")})
        out["pass"]["g_own_A1"] = inside(out["g_own"]["A1"], out["g_own"]["data"])
        out["sim_open_share"] = {r: float(len(open_sim[r] & set(base.tolist())) / max(len(base), 1)) for r in done}
        return out

    for t, code in enumerate(TERR):
        mt = ti == t
        res["terrains"][code] = {"all": cell(mt, MIN_FLIGHTS), "wind": {}}
        for c, name in enumerate(WIND_NAMES):
            m = mt & own & (wc == c)
            if (m & in_air).sum() >= MIN_FLIGHTS_WIND:
                res["terrains"][code]["wind"][name] = cell(m, MIN_FLIGHTS_WIND)
        res["terrains"][code]["beta"] = beta_table(fl_d, fl, t)
    res["C_u"] = c_u_block(Vs, fl)
    res["params"] = {"n_boot": N_BOOT, "level": fz.LEVEL / 100, "bootstrap": "pilots x days, flights of the cell, weights shared by data and model (the model flights are the real flights)",
                     "min_flights": MIN_FLIGHTS, "min_flights_wind_class": MIN_FLIGHTS_WIND, "beta_length_m": BETA_M, "pool_min": POOL_MIN, "wind_classes_ms": list(WIND_NAMES), "seed": SEED0,
                     "cache": str(cache)}
    fz.stamp(res, "relief80, open flights (rho > 0.8) with a departure (dep3km); model: each of them simulated once", n_boot=N_BOOT)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "icrw_open.json").write_text(json.dumps(res, indent=1))
    return res


def beta_table(fl_d, fl, t):
    """Median |beta| (deg) and count per wind class of the terrain t (flights with a wind estimate and a beta), and all classes."""
    d = fl_d.merge(fl[["flight_id", "ti", "wcls"]], left_on="fid", right_on="flight_id")
    d = d[(d["ti"] == t) & d["has_air"] & np.isfinite(d["beta"])]
    out = {"all": {"n": int(len(d)), "median_abs_deg": float(np.degrees(np.abs(d["beta"])).median()), "median_deg": float(np.degrees(d["beta"]).median())}}
    for c, name in enumerate(WIND_NAMES):
        x = d[d["wcls"] == c]
        out[name] = {"n": int(len(x)), "median_abs_deg": float(np.degrees(np.abs(x["beta"])).median()) if len(x) else None, "median_deg": float(np.degrees(x["beta"]).median()) if len(x) else None}
    return out


def c_u_block(Vs, fl):
    """C(u) of the open flights with a wind estimate per terrain: data ground and air (air_c0.json, same cohort), A1 on its ground track and B (flight vectors of the simulated open flights)."""
    z = json.loads(AIR_C0.read_text())["cells"]
    names = {0: "lowland", 1: "low mountains", 2: "high mountains"}
    out = {"source_data": str(AIR_C0), "km": list(KM_AT)}
    for t, code in enumerate(TERR):
        b = {}
        for lab, key in (("data_g", f"{names[t]}|open|g"), ("data_a", f"{names[t]}|open|a")):
            c = z[key]
            b[lab] = c_block(np.array(c["u_m"]), np.array(c["C_all"], float), c["flights"])
        for lab, ri in (("A1_g", "A1"), ("B_a", "B"), ("A1s_g", "A1s"), ("Bs_a", "Bs")):
            if ri not in Vs:
                continue
            s = heading_summary(Vs[ri][t, 1, 0])  # open flights with a wind estimate (the cohort of the data)
            b[lab] = c_block(np.array(s[0]), np.array(s[1], float), s[2]) if s else None
            s = heading_summary(Vs[ri][t, 0, 0] + Vs[ri][t, 1, 0])
            b[lab + "_allflights"] = c_block(np.array(s[0]), np.array(s[1], float), s[2]) if s else None
        out[code] = b
    return out


# ------------------------------------------------------------------------------------------------------------ stage figure
def stage_figure(res=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from common import palette as pal

    res = res or json.loads((OUT / "icrw_open.json").read_text())
    tcol = (pal.TERRAIN["lowland"], pal.TERRAIN["low"], pal.TERRAIN["high"])
    names = ("lowland", "low mountains", "high mountains")

    def put(ax, c, **kw):
        if c:
            ax.plot(c["lags"], [np.nan if v is None else v for v in c["alpha"]], **kw)

    fig, axs = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True, sharey=True)
    for j, code in enumerate(TERR):
        T = res["terrains"][code]["all"]
        for i, (fr, mod) in enumerate((("g", ("A1", "A1s")), ("a", ("B", "Bs")))):
            ax = axs[i, j]
            d = T[fr]["data"]
            lags = np.array(d["lags"])
            ax.fill_between(lags, [np.nan if v is None else v for v in d["lo"]], [np.nan if v is None else v for v in d["hi"]], color=tcol[j], alpha=0.35, lw=0)
            put(ax, d, color=tcol[j], lw=2.2, label="data")
            for m in mod:
                fit = m.endswith("s")
                put(ax, T[fr].get(m), color="#b0303a" if fit else "0.15", lw=1.6, ls="-",
                    label={"A1": "ICRW + start from beta", "B": "same, no wind", "A1s": "+ fitted durations", "Bs": "+ fitted durations"}[m])
            ax.axhline(1.0, color=pal.REF["ballistic"], lw=0.6, ls=":")
            ax.axhline(0.5, color=pal.REF["diffusive"], lw=0.6, ls=":")
            ax.set_xscale("log")
            ax.set_ylim(0.3, 1.05)
            if i == 0:
                ax.set_title(f"{names[j]}")
            if j == 0:
                ax.set_ylabel(r"$\alpha^*$, ground (with wind)" if i == 0 else r"$\alpha^*$, air frame")
            if i == 1:
                ax.set_xlabel(r"$\tau$ (s)")
            ax.axvline(LAG, color="0.8", lw=0.6)
            if j == 0:
                ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"icrw_open.{ext}", dpi=160)
    plt.close(fig)

    fig, axs = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True, sharey=True)
    for j, code in enumerate(TERR):
        C = res["C_u"][code]
        for i, (dl, mods) in enumerate((("data_g", (("A1_g", "ICRW A1", "0.15"), ("A1s_g", "+ fitted durations", "#b0303a"))), ("data_a", (("B_a", "ICRW B", "0.15"), ("Bs_a", "+ fitted durations", "#b0303a"))))):
            ax = axs[i, j]
            ax.plot(np.array(C[dl]["u_m"]) / 1e3, [np.nan if v is None else v for v in C[dl]["C"]], color=tcol[j], lw=2.2, label="data, " + ("ground" if i == 0 else "air"))
            for lab, text, col in mods:
                if C.get(lab):
                    ax.plot(np.array(C[lab]["u_m"]) / 1e3, [np.nan if v is None else v for v in C[lab]["C"]], color=col, lw=1.5, label=text)
            ax.set_xscale("log")
            ax.axhline(0, color="0.6", lw=0.5)
            if i == 0:
                ax.set_title(names[j])
            if i == 1:
                ax.set_xlabel(r"$u$ (km)")
            if j == 0:
                ax.set_ylabel(r"$C(u)$, ground" if i == 0 else r"$C(u)$, air frame")
                ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"icrw_open_C.{ext}", dpi=160)
    plt.close(fig)


def write_parameters(cache):
    (cache / "PARAMETERS.md").write_text(
        f"# {NAME}\n\nWritten by `analyses/motion/model/icrw_open.py` (2026-12-15). Open flights (rho > 0.8) of the relief80 population with a departure (dep3km), real and simulated.\n\n"
        "- data/chunk_<k>.npz: per chunk of 100 flights (selection table sorted by refit row group): fid, has_air, beta (rad, air route over the first 5 km after the departure minus wind at the departure), "
        "wdep (m/s), and the piece sums (n, sum2, T of `estimate.piece_sum2`, pieces cut at the departure) of the ground frame (g_*) and the air frame (a_*, flights with a wind estimate).\n"
        "- sim/chunk_<k>.npz: per chunk of 200 flights (by flight id): per rung A0 (loo_home, uniform start), A1 (initial course = wind direction at the departure + beta), B (A1 without wind): "
        "fid, cls (0 open), piece sums, and the summed flight vectors V (rung, terrain, own wind, class).\n"
        f"- seed {SEED0} (ladder), beta draws SeedSequence([seed, {SEED_BETA}, flight id]); pools of beta per (terrain, wind class) with at least {POOL_MIN} flights, else the terrain.\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("data", "sim", "analysis", "figure"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="chunks to do (benchmark)")
    ap.add_argument("--rungs", choices=tuple(SETS), default="base", help="sim: base (A0, A1, B) or s (A1s, Bs: fitted duration laws, needs clock_fit.py --stage fit)")
    a = ap.parse_args()
    t0 = time.time()
    if a.stage == "data":
        stage_data(a.workers, a.limit)
    elif a.stage == "sim":
        stage_sim(a.workers, a.limit, a.rungs)
    elif a.stage == "analysis":
        stage_analysis()
    else:
        stage_figure()
    print(f"{a.stage} done {(time.time() - t0) / 60:.1f} min", file=sys.stdout, flush=True)


if __name__ == "__main__":
    main()
