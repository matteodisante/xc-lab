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
  sim -c    the rungs C1 and C2 (calibrate_c.py: a persistent downwind bias of the course, calibrated input to input in the air frame; C2 adds the break-direction jumps of the data), each in
            the ground frame (with wind: C1, C2) and in the air frame (no wind: C1a, C2a), on the same flights and seeds as A1s / Bs.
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
RUNGS_C = ("C1", "C1a", "C2", "C2a")  # A1s / Bs + downwind bias of the course (C1), + break jumps (C2); "a": air frame (no wind)
SETS = {"base": (RUNGS, "sim"), "s": (RUNGS_S, "sim_s"), "c": (RUNGS_C, "sim_c")}
ALL_RUNGS = RUNGS + RUNGS_S + RUNGS_C
ANG_EDGES = np.arange(120.0, 181.0, 10.0)  # bins of the detected turn-back angle |theta| (deg)
_LC = "paper/out/freeze/relief80dep_leg_correlation.json"
_ROOT = Path(__file__).resolve().parents[3]  # the repository (or worktree) root
# the frozen file is git-ignored: in a worktree it is read from the main checkout
LEG_CORR = next((p for p in (_ROOT / "analyses" / "motion" / _LC, *(a / "analyses" / "motion" / _LC for a in _ROOT.parents if (a / ".git").is_dir())) if p.exists()), _ROOT / "analyses" / "motion" / _LC)
AIR_RUNGS = ("B", "Bs", "C1a", "C2a")
GROUND_PAIR = {"C1": "C1a", "C2": "C2a"}
CAL_FILE = "calibration_c_{}.json"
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
    return {"A0": a, "A1": a, "B": b, "A1s": a, "Bs": b, "C1": a, "C2": a, "C1a": b, "C2a": b}


def load_cal_c():
    """{code: {"C1": params, "C2": params}} of the calibrations of calibrate_c.py (the files out/icrw_open/calibration_c_<code>.json)."""
    return {c: {r: v["params"] for r, v in json.loads((OUT / CAL_FILE.format(c)).read_text()).items() if r in ("C1", "C2")} for c in TERR}


def jump_table(code):
    """(1, nq + 1) quantile function (rad) of the signed break air-chord angle against the preceding glide (diag_air.json, hist, main sample of the terrain)."""
    q = json.loads((OUT / "diag_air.json").read_text())["hist"][code]["jump_quantiles_deg"]
    return np.radians(np.asarray(q, float))[None, :]


def wind_class_of(i):
    """Wind class (0-3) of simulated flight i: its own class when it has a wind estimate, else the class of the mean speed of its donor windows."""
    pop = G["pop"]
    if pop["own"][i] and pop["wcls"][i] >= 0:
        return int(pop["wcls"][i])
    wx, wy = pop["wind"][i][0], pop["wind"][i][1]
    sp = np.hypot(wx, wy)
    sp = sp[np.isfinite(sp)]
    return int(wt.wind_class(np.array([sp.mean() if len(sp) else np.hypot(pop["wind"][i][4], pop["wind"][i][5])]))[0])


def c_params(rung, ti, i):
    """(P vector with 21 entries, jtab) of the rung C1 / C2 (and their air versions) for the terrain index ti and the flight i of G['pop']."""
    base = rung[:2]
    q = G["cal_c"][TERR[ti]][base]
    P = ld.G["inputs"]["E"][TERR[ti]]["P"].copy()
    P = np.r_[P, np.zeros(5)]
    P[sm.KAPPA], P[sm.ELL_D], P[sm.ELL_PHI], P[sm.EPS], P[sm.T_H] = q["kappa"], q["ell_d_m"], q["ell_phi_m"], q["eps_scale_rad"], -1.0
    P[sm.HAZ], P[sm.L_W] = q["haz"], q["l_w_m"][wind_class_of(i)]
    P[sm.JUMP_RESET], P[sm.JUMP_MIN_S] = 1.0, 60.0
    return P, (G["jtab"][TERR[ti]] if base == "C2" else NOTAB)


def sim_flight(i, rung, beta):
    """dict of simulated flight i of G['pop'] under the rung (`beta` None: uniform initial course): cls, alpha piece, flight vector V, n_after and L_after (detected turn-backs after the departure and
    route length after it), and for the air rungs `diag` = (sum of duration x cos of the glides with the downwind direction, glide time, turn-backs, turn-backs whose window is mostly in breaks)."""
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
    qtab = G["qtabs"][TERR[ti]] if rung in RUNGS_S + RUNGS_C else NOTAB
    if rung in RUNGS_C:
        P, jtab = c_params(rung, ti, i)
        x, y, g, n = sm.simulate_c(seed, T, t_dep, P, rung_flags()[rung], t["legx"], t["legS"], wx, wy, k0, shift, fx, fy, phi0, qtab, jtab)
    else:
        x, y, g, n = sm.simulate_dur(seed, T, t_dep, P, rung_flags()[rung], t["legx"], t["legS"], wx, wy, k0, shift, fx, fy, phi0, qtab)
    st = es.flight_stats(x, y, g, n, t_dep, comeback=False)
    ang = st["ang_after"]
    out = {"cls": st["cls"], "alpha": st["alpha"], "V": st["V"], "n_after": st["n_after"], "L_after": st["L_after"], "diag": None,
           "ang": np.r_[np.histogram(ang, bins=ANG_EDGES)[0], ang.sum(), len(ang)]}
    if rung in AIR_RUNGS and pop["own"][i]:
        from analyses.motion.model import diag_air as da  # lazy: diag_air imports this module

        r = da.analyse_track([(0.0, np.column_stack([x[:n + 1], y[:n + 1]]), g[:n + 1])], t_dep, lambda t_, w_=pop["wind"][i]: wind_at(*w_, t_))
        tw = r["tb_win"][np.isfinite(r["tb_win"])]
        out["diag"] = (float((r["g_dur"] * r["g_cos"]).sum()), float(r["g_dur"].sum()), float(len(tw)), float((tw > 0.5).sum()))
    return out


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
            o = sim_flight(i, r, None if r == "A0" else beta)
            res[r].append((fid, o["cls"], o["alpha"], o["n_after"], o["L_after"], o["diag"], o["ang"]))
            if o["V"] is not None and o["cls"] >= 0:
                Vs[ri, ti, int(own), o["cls"]] += o["V"]
    arr = {"V": Vs}
    for r in rungs:
        has = [x for x in res[r] if x[2] is not None]
        arr[f"{r}_fid"] = np.array([x[0] for x in res[r]])
        arr[f"{r}_cls"] = np.array([x[1] for x in res[r]])
        arr[f"{r}_na"] = np.array([x[3] for x in res[r]])
        arr[f"{r}_La"] = np.array([x[4] for x in res[r]])
        arr[f"{r}_ang"] = np.array([x[6] for x in res[r]]).reshape(-1, len(ANG_EDGES) + 1)
        arr[f"{r}_diag"] = np.array([x[5] if x[5] is not None else (np.nan,) * 4 for x in res[r]]).reshape(-1, 4)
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
    if which in ("s", "c"):
        z = np.load(cache / "clock_tables.npz")
        G["qtabs"] = {c: np.vstack([z[f"{c}_glide_q"], z[f"{c}_break_q"], z[f"{c}_glide_r"], z[f"{c}_break_r"]]) for c in TERR}
    if which == "c":
        G["cal_c"] = load_cal_c()
        G["jtab"] = {c: jump_table(c) for c in TERR}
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
    flights, pieces, Vs, extra = {}, {}, {}, {}
    for rungs, sub in SETS.values():
        fs = sorted((cache / sub).glob("chunk_?????.npz"))
        if not fs:
            continue
        zs = [np.load(f) for f in fs]
        for ri, r in enumerate(rungs):
            flights[r] = pd.DataFrame({"fid": np.concatenate([z[f"{r}_fid"] for z in zs]), "cls": np.concatenate([z[f"{r}_cls"] for z in zs])})
            if f"{r}_na" in zs[0]:
                d = np.concatenate([z[f"{r}_diag"] for z in zs])
                ang = np.concatenate([z[f"{r}_ang"] for z in zs])
                flights[r] = flights[r].assign(**{f"ang{j}": ang[:, j] for j in range(ang.shape[1])})
                flights[r] = flights[r].assign(n_after=np.concatenate([z[f"{r}_na"] for z in zs]), L_after=np.concatenate([z[f"{r}_La"] for z in zs]),
                                               g_sum=d[:, 0], g_time=d[:, 1], tb_n=d[:, 2], tb_break=d[:, 3])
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


def inside_short(c, band):
    """True when the model value at the short lag (470 s) of curve c lies inside the data band at that lag."""
    if not c or not band or not c.get("at_short") or not band.get("at_short"):
        return None
    return bool(band["at_short"]["lo"] <= c["at_short"]["value"] <= band["at_short"]["hi"])


def ratio_band(num, den, rng, n_boot=N_BOOT):
    """sum(num) / sum(den) of the flights and its 90% band over flights (resampled with replacement); None for an empty set."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if len(num) == 0 or den.sum() <= 0:
        return None
    b = []
    for _ in range(n_boot):
        k = rng.integers(0, len(num), len(num))
        b.append(num[k].sum() / den[k].sum() if den[k].sum() > 0 else np.nan)
    lo, hi = np.nanpercentile(b, [(100 - fz.LEVEL) / 2, 100 - (100 - fz.LEVEL) / 2])
    return {"value": float(num.sum() / den.sum()), "lo": float(lo), "hi": float(hi), "flights": int(len(num))}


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

        GR, AR = ("A0", "A1", "A1s", "C1", "C2"), ("B", "Bs", "C1a", "C2a")
        out["g"] = {"data": g_all, **{r: sim(r, base) for r in GR if r in done}, "A1_all_sim": sim("A1", base, all_sim)}
        out["g_own"] = {"data": curve(pc["g"], own_ids, Wfull, rowpos, min_f), **{r: sim(r, own_ids) for r in GR if r in done}}
        out["a"] = {"data": curve(pc["a"], own_ids, Wfull, rowpos, min_f), **{r: sim(r, own_ids) for r in AR if r in done}, "B_all_sim": sim("B", own_ids, all_sim)}
        out["pass"] = {f"g_{r}": inside(out["g"].get(r), out["g"]["data"]) for r in GR}
        out["pass"].update({f"a_{r}": inside(out["a"].get(r), out["a"]["data"]) for r in AR})
        out["pass_short"] = {f"g_{r}": inside_short(out["g"].get(r), out["g"]["data"]) for r in GR}
        out["pass_short"].update({f"a_{r}": inside_short(out["a"].get(r), out["a"]["data"]) for r in AR})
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
        res["terrains"][code]["rates"] = rates_block(code, t, flights, fl)
        res["terrains"][code]["air_diag"] = air_diag_block(code, t, flights, fl)
        res["terrains"][code]["tb_angle"] = angle_block(code, t, flights, fl)
    res["calibration_c"] = {c: json.loads((OUT / CAL_FILE.format(c)).read_text()) for c in TERR if (OUT / CAL_FILE.format(c)).exists()}
    res["C_u"] = c_u_block(Vs, fl)
    res["params"] = {"n_boot": N_BOOT, "level": fz.LEVEL / 100, "bootstrap": "pilots x days, flights of the cell, weights shared by data and model (the model flights are the real flights)",
                     "min_flights": MIN_FLIGHTS, "min_flights_wind_class": MIN_FLIGHTS_WIND, "beta_length_m": BETA_M, "pool_min": POOL_MIN, "wind_classes_ms": list(WIND_NAMES), "seed": SEED0,
                     "cache": str(cache)}
    fz.stamp(res, "relief80, open flights (rho > 0.8) with a departure (dep3km); model: each of them simulated once", n_boot=N_BOOT)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "icrw_open.json").write_text(json.dumps(res, indent=1))
    return res


RATE_RUNGS = {"ground": ("A1s", "C1", "C2"), "air": ("Bs", "C1a", "C2a")}


def rates_block(code, t, flights, fl):
    """Detected turn-back rate (per 100 km of route after the departure) of the open flights of the terrain: data (macros RateTbOpen: ground; AirLegRateAir: air) and the simulated flights of each rung:
    the real open flights of the terrain simulated (the cohort of the data; air rungs: those with a wind estimate) under the key of the rung, and only those that are also open in the simulation
    (rho > 0.8) under '<rung>_simopen'. Band over flights (200 draws, 90%)."""
    M = ld.nb.macros()
    out = {"ground": {"data": {"value": M[f"RateTbOpen{code}"], "lo": M[f"RateTbOpen{code}Lo"], "hi": M[f"RateTbOpen{code}Hi"]}},
           "air": {"data": {"value": M[f"AirLegRateAir{code}"], "lo": M[f"AirLegRateAir{code}Lo"], "hi": M[f"AirLegRateAir{code}Hi"]}}}
    info = fl.set_index("flight_id")
    for fr, rungs in RATE_RUNGS.items():
        for r in rungs:
            if r not in flights or "n_after" not in flights[r]:
                continue
            for suffix, only_open in (("", False), ("_simopen", True)):
                d = flights[r][flights[r]["cls"] == 0] if only_open else flights[r]
                d = d[d["fid"].map(info["ti"]) == t]
                if fr == "air":
                    d = d[d["fid"].map(info["own"]).astype(bool)]
                out[fr][r + suffix] = ratio_band(d["n_after"], d["L_after"] / 1e5, np.random.default_rng(np.random.SeedSequence([SEED0, 5, t])))
    return out


def angle_block(code, t, flights, fl):
    """Detected turn-back angle |theta| (deg) on the GROUND route after the departure: share per 10 deg bin of 120-180, mean |theta| and share within 10 deg of 180, data (relief80dep_leg_correlation.json,
    cells '<terrain>/all' and '<terrain>/open') and the ground rungs on the simulated real open flights of the terrain (turn-backs pooled, band over flights; '<rung>_simopen': only those open in the simulation)."""
    names = {"LL": "lowland", "LM": "low mountains", "HM": "high mountains"}
    cells = json.loads(LEG_CORR.read_text())["cells"]
    out = {"edges_deg": ANG_EDGES.tolist(), "data": {}}
    for sel in ("all", "open"):
        r = cells[f"{names[code]}/{sel}"]["reversal"]
        out["data"][sel] = {"hist_share": r["hist_share"], "hist_band": r["hist_band"], "mean_abs_deg": r["mean_abs_deg"], "share_within_10deg_of_180": r["hist_share"][-1]}
    info = fl.set_index("flight_id")
    nb_ = len(ANG_EDGES) - 1
    for r in RATE_RUNGS["ground"]:
        if r not in flights or "ang0" not in flights[r]:
            continue
        for suffix, only_open in (("", False), ("_simopen", True)):
            d = flights[r][flights[r]["cls"] == 0] if only_open else flights[r]
            d = d[d["fid"].map(info["ti"]) == t]
            n = d[f"ang{nb_ + 1}"].to_numpy()
            rng = np.random.default_rng(np.random.SeedSequence([SEED0, 7, t]))
            out[r + suffix] = {"hist_share": [ratio_band(d[f"ang{j}"], n, rng) for j in range(nb_)], "mean_abs_deg": ratio_band(d[f"ang{nb_}"], n, rng), "n_turnbacks": int(n.sum())}
            out[r + suffix]["share_within_10deg_of_180"] = out[r + suffix]["hist_share"][-1]
    return out


def air_diag_block(code, t, flights, fl):
    """Glide heading cos with the downwind direction (time-weighted) and share of the air turn-backs whose window is mostly in breaks: data (diag_air.json) and the air rungs, per terrain and wind class
    (simulated flights with a wind estimate; '<rung>_simopen': only those open in the simulation)."""
    dj = json.loads((OUT / "diag_air.json").read_text())["terrains"][code]
    info = fl.set_index("flight_id")
    out = {}
    for name in ("all",) + WIND_NAMES:
        d0 = dj.get(name, {}).get("data", {})
        cell = {"data": {"glide_cos": _v(d0.get("glide_cos_downwind_timeweighted")), "tb_share_in_break": _v(d0.get("tb_share_window_mostly_break")), "n_flights": d0.get("n_flights")}}
        for r in RATE_RUNGS["air"]:
            if r not in flights or "tb_n" not in flights[r]:
                continue
            for suffix, only_open in (("", False), ("_simopen", True)):
                d = flights[r][flights[r]["g_time"].notna()]
                d = d[d["cls"] == 0] if only_open else d
                d = d[d["fid"].map(info["ti"]) == t]
                if name != "all":
                    d = d[d["fid"].map(info["wcls"]) == WIND_NAMES.index(name)]
                rng = np.random.default_rng(np.random.SeedSequence([SEED0, 6, t]))
                cell[r + suffix] = {"glide_cos": ratio_band(d["g_sum"], d["g_time"], rng), "tb_share_in_break": ratio_band(d["tb_break"], d["tb_n"], rng)}
        out[name] = cell
    return out


def _v(x):
    return x["value"] if isinstance(x, dict) else x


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
        for lab, ri in (("A1_g", "A1"), ("B_a", "B"), ("A1s_g", "A1s"), ("Bs_a", "Bs"), ("C1_g", "C1"), ("C1a_a", "C1a"), ("C2_g", "C2"), ("C2a_a", "C2a")):
            if ri not in Vs:
                continue
            s = heading_summary(Vs[ri][t, 1, 0])  # open flights with a wind estimate (the cohort of the data)
            b[lab] = c_block(np.array(s[0]), np.array(s[1], float), s[2]) if s else None
            s = heading_summary(Vs[ri][t, 0, 0] + Vs[ri][t, 1, 0])
            b[lab + "_allflights"] = c_block(np.array(s[0]), np.array(s[1], float), s[2]) if s else None
        out[code] = b
    return out


# ------------------------------------------------------------------------------------------------------------ stage figure
STYLE = {"A1s": ("0.6", 1.3, "--", "ICRW (fitted durations)"), "Bs": ("0.6", 1.3, "--", "ICRW (fitted durations)"), "C1": ("#b0303a", 1.7, "-", "C1: + downwind bias"),
         "C1a": ("#b0303a", 1.7, "-", "C1: + downwind bias"), "C2": ("#1f5fa8", 1.7, "-", "C2: + break jumps"), "C2a": ("#1f5fa8", 1.7, "-", "C2: + break jumps")}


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
        for i, (fr, mod) in enumerate((("g", ("A1s", "C1", "C2")), ("a", ("Bs", "C1a", "C2a")))):
            ax = axs[i, j]
            d = T[fr]["data"]
            lags = np.array(d["lags"])
            ax.fill_between(lags, [np.nan if v is None else v for v in d["lo"]], [np.nan if v is None else v for v in d["hi"]], color=tcol[j], alpha=0.35, lw=0)
            put(ax, d, color=tcol[j], lw=2.2, label="data")
            for m in mod:
                st = STYLE[m]
                put(ax, T[fr].get(m), color=st[0], lw=st[1], ls=st[2], label=st[3])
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
        for i, (dl, mods) in enumerate((("data_g", (("A1s_g", "A1s"), ("C1_g", "C1"), ("C2_g", "C2"))), ("data_a", (("Bs_a", "Bs"), ("C1a_a", "C1a"), ("C2a_a", "C2a"))))):
            ax = axs[i, j]
            ax.plot(np.array(C[dl]["u_m"]) / 1e3, [np.nan if v is None else v for v in C[dl]["C"]], color=tcol[j], lw=2.2, label="data, " + ("ground" if i == 0 else "air"))
            for lab, m in mods:
                if C.get(lab):
                    st = STYLE[m]
                    ax.plot(np.array(C[lab]["u_m"]) / 1e3, [np.nan if v is None else v for v in C[lab]["C"]], color=st[0], lw=st[1], ls=st[2], label=st[3])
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
        "- sim_s/chunk_<k>.npz: A1s, Bs (fitted duration laws, clock_fit.py); sim_c/chunk_<k>.npz: C1, C1a, C2, C2a (calibrate_c.py; a = air frame). Since 2026-12-15 every chunk also holds per rung n_after, "
        "L_after (detected turn-backs and route length after the departure) and diag (glide cos x time, glide time, turn-backs, turn-backs mostly in breaks; air rungs, flights with a wind estimate).\n"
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
