"""The minimal stochastic walk of soaring flights: does a clock, straight glides and breaks, heading diffusion, turn-backs, the way home and the wind reproduce alpha*(tau) in six cells (three
reliefs x all flights / open flights)? Nothing is fitted to alpha*: speeds and the downwind bias are measured, D and lambda are calibrated on two heading statistics of the open flights.

Model (1 s steps, position (x, y), heading theta, state glide / break), per terrain:
  1 clock    glides and breaks alternate (start: a glide), durations by inverse cdf from the measured quantile tables (clock_fit.py, break = everything between two glides);
  2 glide    speed v_g (median speed in glides) along theta, d theta = sqrt(2 D ds) xi, ds = arc length in km;
  3 break    a straight chord at the break net speed v_b along theta (no circling), theta unchanged;
  4 turn-back in glides at rate lambda per km: theta -> theta + pi;
  5 way home from t_turn (time of the farthest point of the coarse route): glides head to the take-off, theta = bearing + the same noise (independent per step), no turn-backs; the
    flight ends when its distance to the take-off falls to rho * d_max (d_max so far), else at its real duration T. (t_turn / T, rho) are drawn jointly from the terrain's real flights
    (M3d, the main rung) or are the flight's own (M3, upper reference); a draw with rho >= 0.8 (open) has no home phase;
  W wind     a constant drift = the flight's mean wind vector added to every second (glides and breaks); then the AIR speeds v_g, v_b are used (ground = air + drift);
  b bias     (with W) heading bias toward downwind: d delta = -(sin delta / l_b) ds + sqrt(2 D ds) xi, theta = phi_W + delta; l_b from the measured glide mean cosine m with the downwind
             direction: von Mises kappa = 1 / (D l_b), m = I1(kappa) / I0(kappa).
Rungs: M0 (clock + straight glides) | M1 + D | M2 + lambda | M2+W | M2+W+b | M3d (M2 + way home, joint draw) | M3d+W+b | M3+W+b (own t_turn, rho). Same flights, same seeds, same random
stream (common random numbers where the ingredients allow it). D and lambda are calibrated per family, input to input, on the ground statistics of the open flights:
A no wind (M0 has none; M1, M2, M3d use A, calibrated on M3d), B wind (M2+W, calibrated on it), C wind + bias (M2+W+b, M3d+W+b, M3+W+b, calibrated on M3d+W+b).

Stages (each resumable, cache folder named by the parameters):
  measure    v_g, v_b (ground and air; 500 real flights per terrain, 1 s pieces after the departure), the route table (t_turn, rho of every flight, from the coarse-route cache) and
             the downwind cosine m (diag_air.json)
  calibrate  D, lambda per terrain and family: 4 x 4 grid then Levenberg-Marquardt on a 5% subsample; targets C(3 km) and the detected turn-back rate of the OPEN flights after the
             departure (ground, input to input)
  sim        every rung on a stratified 20% subsample of ladder.population(), chunks of 200 flights; the simulated returned flights (rho < 0.2) also give the trimmed way out / way back
  analysis   out/minimal/minimal.json: alpha*(tau) per rung and cell, against the data band; scored on tau >= 300 s
  figure     out/minimal/minimal_alpha.{pdf,png}

    MOTION_POPULATION=relief80 common/memguard.sh 8 .venv/bin/python -m analyses.motion.model.minimal.minimal --stage measure --workers 6
"""

import argparse
import json
import os
import resource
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
from numba import njit
from scipy import optimize, special

from analyses.motion.decomposition import aggregate as agg
from analyses.motion.decomposition import objects as ob
from analyses.motion.decomposition import run_objects as ro
from analyses.motion.decomposition import selection
from analyses.motion.model import estimate as es
from analyses.motion.model import ladder as ld
from analyses.motion.paper import departure as dp
from analyses.motion.paper import opening
from analyses.motion.paper import out_back_turns as obt
from analyses.motion.paper.departure_sample import read_flight
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import relief80_legs as rl
from analyses.motion.unified import turnbacks as tb

HERE = Path(__file__).parent
OUT = HERE / "out" / "minimal"
NAME = "model_minimal_dep3km_relief80_f20_seed20261216"
ROOTS = (Path("/Volumes/SSD_DISANTE/xc-lab/motion"), Path("/Volumes/SSD_DATA/xc-lab/motion"))
CLOCK = Path("/Volumes/SSD_DATA/xc-lab/motion/icrw_open_dep3km_relief80_beta5km_seed20261211/clock_tables.npz")
DATA_ALL = Path(__file__).parents[2] / "decomposition" / "out" / "relief80dep3km_freeze"
DATA_OPEN = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80_extra/opening_decomposition_dep3km_freeze")
MODEL_OUT = Path(__file__).parents[1] / "out"
ICRW_OPEN = MODEL_OUT / "icrw_open" / "icrw_open.json"  # C(u) and turn-back rate of the open flights (C_u.<code>.data_g.at_km['3'], terrains.<code>.rates.ground.data.value)
DIAG_AIR = MODEL_OUT / "icrw_open" / "diag_air.json"  # terrains.<code>.all.data.glide_cos_downwind_timeweighted (the downwind slide of the motion deck)
BREAK_SPEED = MODEL_OUT / "freeze" / "break_speed.json"  # cross-check of v_b only
OUT_BACK = Path(__file__).parents[2] / "paper" / "out" / "freeze" / "relief80dep_out_back_turns.json"  # data way out / way back, trimmed 10 km (terrains.<name>.alpha.<part>.at['9350'])
TERR = es.TERR
TERR_DIR = {"LL": "lowland", "LM": "low", "HM": "high"}
TERR_LONG = {"LL": "lowland", "LM": "low mountains", "HM": "high mountains"}
SEED0 = ld.SEED0
FRAC, FRAC_CAL, N_MEASURE = 0.20, 0.05, 500
BATCH = 200
MIN_BREAK_S = 60  # breaks counted in the net speed (as break_speed.py)
EARLY_S = 60  # a simulated flight ends early when n < T - EARLY_S
LAG_HI = 9350  # 2.6 h
TAU_MIN = 300.0  # the scored regime: intermediate and asymptotic
RHO_OPEN = opening.HIGH  # a draw with rho >= RHO_OPEN has no home phase
TRIM_M = obt.TRIM_KM * 1e3
# name: (D on, lambda on, home, home law, wind (+ air speeds), bias, family)
RUNGS = {"M0": (0, 0, 0, "own", 0, 0, "A"), "M1": (1, 0, 0, "own", 0, 0, "A"), "M2": (1, 1, 0, "own", 0, 0, "A"), "M2+W": (1, 1, 0, "own", 1, 0, "B"), "M2+W+b": (1, 1, 0, "own", 1, 1, "C"),
         "M3d": (1, 1, 1, "joint", 0, 0, "A"), "M3d+W+b": (1, 1, 1, "joint", 1, 1, "C"), "M3+W+b": (1, 1, 1, "own", 1, 1, "C")}
FAMILIES = {"A": "M3d", "B": "M2+W", "C": "M3d+W+b"}  # the rung each family is calibrated on
G = {}


# ------------------------------------------------------------------------------------------------------------ the simulator
@njit(cache=True)
def draw_q(q, u):
    """Duration (s) with cdf value u from the tabulated quantile function q (values at u = k / (len - 1)), linear between the knots."""
    n = len(q) - 1
    x = min(max(u, 0.0), 1.0) * n
    k = min(int(x), n - 1)
    return q[k] + (x - k) * (q[k + 1] - q[k])


@njit(cache=True)
def kmc(seed, T, vg, vb, D, lam, lb, qg, qb, t_turn, rho, wx, wy):
    """One flight, 1 s steps from the take-off (0, 0) at t = 0. T: real duration (s); vg, vb: glide speed and break net speed (m/s); D (rad^2 / km), lam (per km); lb > 0 (km): downwind bias
    toward the direction of (wx, wy); qg, qb: quantile tables of the glide and break durations; t_turn < 0: no way home, else the way home from t_turn, ending at distance rho * d_max;
    wx, wy: drift (m/s per axis). The same random numbers are drawn every second whatever the rung. Returns x, y (m), glide flags at t = 0 .. n and n."""
    np.random.seed(seed)
    N = int(T)
    x = np.zeros(N + 1)
    y = np.zeros(N + 1)
    glide = np.ones(N + 1, np.bool_)
    th = np.random.uniform(0.0, 2 * np.pi)
    phiw = np.arctan2(wy, wx)
    if lb > 0 and D > 0:
        th = phiw + np.random.vonmises(0.0, 1.0 / (D * lb))
    in_glide = True
    t_switch = draw_q(qg, np.random.uniform())
    dmax = 0.0
    n = N
    for i in range(1, N + 1):
        if i > t_switch:
            in_glide = not in_glide
            t_switch += draw_q(qg if in_glide else qb, np.random.uniform())
        xi = np.random.normal()
        u = np.random.uniform()
        home = t_turn >= 0 and i >= t_turn
        glide[i] = in_glide
        v = vb
        if in_glide:
            v = vg
            ds = vg / 1000.0
            if home:
                th = np.arctan2(-y[i - 1], -x[i - 1]) + np.sqrt(2.0 * D * ds) * xi
            else:
                if lb > 0:
                    th += -np.sin(th - phiw) / lb * ds
                th += np.sqrt(2.0 * D * ds) * xi
                if u < 1.0 - np.exp(-lam * ds):
                    th += np.pi
        x[i] = x[i - 1] + v * np.cos(th) + wx
        y[i] = y[i - 1] + v * np.sin(th) + wy
        d = np.sqrt(x[i] * x[i] + y[i] * y[i])
        if d > dmax:
            dmax = d
        if home and d <= rho * dmax:
            n = i
            break
    return x, y, glide, n


def kappa_of(m):
    """von Mises concentration kappa with I1(kappa) / I0(kappa) = m (0 < m < 1)."""
    return float(optimize.brentq(lambda k: special.ive(1, k) / special.ive(0, k) - m, 1e-6, 500.0))


# ------------------------------------------------------------------------------------------------------------ inputs
def cache_dir():
    """The cache folder: the one that exists, else the first disk with 3 GB free (SSD_DISANTE, else SSD_DATA)."""
    for r in ROOTS:
        if (r / NAME).exists():
            return r / NAME
    for r in ROOTS:
        if r.parent.exists() and shutil.disk_usage(r.parent).free > 3e9:
            return r / NAME
    raise RuntimeError("no disk with free space for the cache")


def write_parameters(cache):
    (cache / "PARAMETERS.md").write_text(
        f"""# {NAME}

Cache of analyses/motion/model/minimal/minimal.py (minimal stochastic walk; see its docstring and README.md).

- population: relief80, flights with a departure (dep3km), `ladder.population()`; subsample: stratified {FRAC:.0%} (sim), {FRAC_CAL:.0%} (calibration), seed {SEED0}
- route_table.npz: t_turn, rho, dmax of every flight (coarse-route cache); measured.json: speeds from {N_MEASURE} real flights per terrain (1 s pieces after the departure, breaks >= {MIN_BREAK_S} s) and the downwind cosine m
- calibration.json: D and lambda per terrain and family (4 x 4 grid + least squares); sim/<rung>/chunk_*.npz: `estimate.Acc` sums per chunk of {BATCH} flights (+ way out / way back sums)
- clock tables: {CLOCK}
- rungs: {', '.join(RUNGS)}; seed of a flight: SeedSequence([{SEED0}, flight id])
"""
    )


def clock_tables():
    z = np.load(CLOCK)
    return {c: (z[f"{c}_glide_q"].astype(float), z[f"{c}_break_q"].astype(float)) for c in TERR}


def load_pop():
    """G['pop'] (ladder.population) with the route table (t_turn, rho of the real flights) aligned to it, when it exists."""
    if "pop" in G:
        return G["pop"]
    pop = ld.population()
    f = cache_dir() / "route_table.npz"
    if f.exists():
        rt = np.load(f)
        w = pd.Series(np.arange(len(rt["fid"])), index=rt["fid"]).reindex(pop["fid"]).to_numpy()
        ok = np.isfinite(w)
        wi = np.nan_to_num(w, nan=0).astype(int)
        pop["t_turn"] = np.where(ok, rt["t_turn"][wi], np.nan)
        pop["rho"] = np.where(ok, rt["rho"][wi], np.nan)
    G["pop"] = pop
    return pop


# ------------------------------------------------------------------------------------------------------------ stage measure
def route_table():
    """fid, t_turn (s, farthest point of the coarse route from the take-off), rho = min(chord / dmax, 1) and dmax of every flight of the coarse-route cache, in the cache order."""
    fl = rc.load_flights(with_profile90=False)
    fid, tt, rho, dm = [], [], [], []
    k = 0
    for f in rc.chunk_files():
        z = np.load(f)
        oc = np.r_[0, np.cumsum(z["n_coarse"])]
        cx, cy, ct = (z[a].astype(float) for a in ("cx", "cy", "ct"))
        for a, b in zip(oc[:-1], oc[1:]):
            d = np.hypot(cx[a:b] - cx[a], cy[a:b] - cy[a])
            j = int(np.argmax(d))
            dmax = float(d[j])
            fid.append(int(fl["flight_id"].iloc[k]))
            tt.append(float(ct[a + j] - ct[a]))
            rho.append(min(float(d[-1]) / dmax, 1.0) if dmax > 0 else np.nan)
            dm.append(dmax)
            k += 1
    assert k == len(fl)
    return {"fid": np.array(fid), "t_turn": np.array(tt), "rho": np.array(rho), "dmax": np.array(dm)}


def measure_chunk(job):
    """Per flight: sample of glide-second speeds (ground, air) and the sums over its interior breaks >= MIN_BREAK_S: duration, ground chord, air chord, count."""
    rows, wind = job
    runs = ro.read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    out = []
    for row in rows.itertuples():
        fid = int(row.flight_id)
        try:
            got = read_flight(row, runs.get(fid, empty))
            if got is None:
                continue
            plist, _, t_dep, _, _ = got
            if np.isnan(t_dep) or not plist:
                continue
            W = np.array(wind[fid])
            vg, va, b = [], [], np.zeros(4)
            for p in plist:
                c = dp.cut_piece(p["t0"], p["xy"], p["glide"], t_dep)
                if c is None:
                    continue
                _, xy, g = c
                st = np.diff(xy, axis=0)
                m = g[1:] & g[:-1]
                vg.append(np.hypot(*st[m].T))
                va.append(np.hypot(*(st[m] - W).T))
                for a_, b_, isg in ob.legs(g)[1:-1]:
                    if not isg and b_ - a_ >= MIN_BREAK_S:
                        ch = xy[b_] - xy[a_]
                        b += (b_ - a_, np.hypot(*ch), np.hypot(*(ch - W * (b_ - a_))), 1)
            if vg:
                vg, va = np.concatenate(vg), np.concatenate(va)
                s = np.random.default_rng(fid).choice(len(vg), min(300, len(vg)), replace=False)
                out.append((fid, vg[s], va[s], b))
        except Exception as e:  # a flight that fails is counted out
            print(f"flight {fid}: {type(e).__name__}: {e}", flush=True)
    return out


def stage_measure(workers):
    cache = cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    write_parameters(cache)
    t0 = time.time()
    if not (cache / "route_table.npz").exists():
        rt = route_table()
        np.savez(cache / "route_table.npz", **rt)
        print(f"route table: {len(rt['fid'])} flights, {time.time() - t0:.0f} s", flush=True)
    G.pop("pop", None)
    pop = load_pop()
    table, _ = selection.selected()
    table = table[table["flight_id"].isin(pop["fid"])].set_index("flight_id", drop=False)
    rng = np.random.default_rng(SEED0 + 1)
    dj = json.loads(DIAG_AIR.read_text())["terrains"]
    res = {"definition": f"v_g: median speed over the glide seconds after the departure; v_b: sum of the chords / sum of the durations of the interior breaks >= {MIN_BREAK_S} s; "
                         f"air = ground minus the flight's mean wind vector; {N_MEASURE} flights per terrain with their own wind estimate; m: {DIAG_AIR} terrains.<code>.all.data."
                         "glide_cos_downwind_timeweighted", "terrains": {}}
    jobs, meta = [], []
    for t, code in enumerate(TERR):
        ok = np.flatnonzero((pop["ti"] == t) & pop["own"] & np.isin(pop["fid"], table.index))
        pick = rng.choice(ok, N_MEASURE, replace=False)
        rows = table.loc[pop["fid"][pick]].reset_index(drop=True).sort_values(["row_group", "flight_id"])
        wind = {int(pop["fid"][i]): (pop["wind"][i][4], pop["wind"][i][5]) for i in pick}
        for a in range(0, len(rows), 25):
            jobs.append((rows.iloc[a:a + 25], wind))
            meta.append(t)
    with get_context("fork").Pool(workers) as pool:
        got = pool.map(measure_chunk, jobs, chunksize=1)
    for t, code in enumerate(TERR):
        recs = [r for g, m in zip(got, meta) if m == t for r in g]
        vg = np.concatenate([r[1] for r in recs])
        va = np.concatenate([r[2] for r in recs])
        b = np.sum([r[3] for r in recs], axis=0)
        m = float(dj[code]["all"]["data"]["glide_cos_downwind_timeweighted"]["value"])
        res["terrains"][code] = {"flights": len(recs), "v_g": float(np.median(vg)), "v_g_air": float(np.median(va)), "v_g_mean": float(vg.mean()), "breaks": int(b[3]),
                                 "v_b": float(b[1] / b[0]), "v_b_air": float(b[2] / b[0]), "mean_break_s": float(b[0] / b[3]), "m_downwind": m, "kappa_b": kappa_of(m)}
        if BREAK_SPEED.exists():
            bs = json.loads(BREAK_SPEED.read_text())["terrains"][TERR_LONG[code]]
            res["terrains"][code]["v_b_break_speed_json"] = {"ground": bs["v_ground_mean"]["value"], "air": bs["v_s_mean_air"]["value"], "file": str(BREAK_SPEED),
                                                             "keys": "terrains.<name>.v_ground_mean.value / v_s_mean_air.value"}
        print(code, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["terrains"][code].items() if k != "v_b_break_speed_json"}, flush=True)
    res["seconds"] = time.time() - t0
    (cache / "measured.json").write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------------------ one simulated flight
def sim_flight(i, rung, par):
    """(x, y, glide, n) of flight i of the population under the rung; par[code] = {D, lam} of the family of the rung."""
    pop = G["pop"]
    ti, fid, T = int(pop["ti"][i]), int(pop["fid"][i]), float(pop["T"][i])
    code = TERR[ti]
    d_on, l_on, home, law, wind, bias, _ = RUNGS[rung]
    m = G["measured"][code]
    qg, qb = G["clock"][code]
    D = par[code]["D"] if d_on else 0.0
    lam = par[code]["lam"] if l_on else 0.0
    vg, vb = (m["v_g_air"], m["v_b_air"]) if wind else (m["v_g"], m["v_b"])
    lb = 1.0 / (D * m["kappa_b"]) if bias else 0.0
    t_turn, rho = -1.0, 1.0
    if home:
        if law == "own":
            t_turn, rho = float(pop["t_turn"][i]), float(pop["rho"][i])
        else:
            pool = G["joint"][ti]
            j = pool[int(np.random.default_rng(np.random.SeedSequence([SEED0, 55, fid])).integers(len(pool)))]
            t_turn, rho = float(pop["t_turn"][j] / pop["T"][j] * T), float(pop["rho"][j])
        if not (np.isfinite(t_turn) and np.isfinite(rho)) or rho >= RHO_OPEN:
            t_turn, rho = -1.0, 1.0
    wx, wy = (pop["wind"][i][4], pop["wind"][i][5]) if wind else (0.0, 0.0)
    seed = int(np.random.SeedSequence([SEED0, fid]).generate_state(1)[0])
    return kmc(seed, T, vg, vb, D, lam, lb, qg, qb, t_turn, rho, wx, wy)


# ------------------------------------------------------------------------------------------------------------ stage calibrate
KM_C = 3.0
TOL = {"C": 0.02, "rate": 0.05}  # the residuals are scaled by these (as calibrate_c.TOL): C absolute, the rate relative (log)


def light_stats(x, y, n, t_dep):
    """cls, flight vector V (heading memory), turn-backs and route length after the departure of a simulated track: the steps of `estimate.flight_stats` without the alpha pieces."""
    t = np.arange(n + 1, dtype=float)
    k = tb.coarse(t, x[:n + 1], y[:n + 1])
    px, py, pt = x[:n + 1][k], y[:n + 1][k], t[k]
    s = tb.arc(px, py)
    s_tb, ang, idx = tb.turnbacks(px, py)
    d = np.hypot(px - px[0], py - py[0])
    dmax = float(d.max())
    rho = min(float(d[-1]) / dmax, 1.0) if dmax > 0 else np.nan
    cls = int(es.CLS.index(str(opening.classify(rho)))) if np.isfinite(rho) else -1
    out = {"cls": cls, "V": None, "n_after": 0, "L_after": 0.0}
    i = int(np.searchsorted(pt, t_dep, side="right"))
    if 0 < i < len(pt):
        f = (t_dep - pt[i - 1]) / (pt[i] - pt[i - 1]) if pt[i] > pt[i - 1] else 0.0
        s_dep = s[i - 1] + f * (s[i] - s[i - 1])
        out["n_after"] = int((pt[idx] >= t_dep).sum())
        out["L_after"] = float(s[-1] - s_dep)
        cut = rl.cut_route(s, px, py, s_tb, ang, s_dep)
        if cut is not None:
            out["V"] = rl.flight_vector(*cut)
    return out


def heading_c(V, km=KM_C):
    """C(km) (heading memory of the coarse route after the departure, as icrw_open.heading_summary) of the summed flight vectors V; None if too few flights."""
    rl._STATE["minf"] = 100
    d = rl.safe(rl.decomp_summary, np.vstack([V, V, V]), True)
    if d is None:
        return None
    u, c = np.array(d["u_m"]), np.array(d["curves"]["C_all"]["value"], float)
    return float(np.interp(km * 1e3, u, c)) if km * 1e3 <= u[-1] else None


def cal_chunk(job):
    """Open-class sums of a batch of flights under (rung, par): (V sum, n_after sum, L_after sum, flights open, flights)."""
    rung, idx, par = job
    V = np.zeros(rl.NFEAT)
    na = La = 0.0
    nopen = 0
    for i in idx:
        x, y, g, n = sim_flight(i, rung, par)
        st = light_stats(x, y, n, float(G["pop"]["t_dep"][i]))
        if st["cls"] == 0:
            nopen += 1
            na += st["n_after"]
            La += st["L_after"]
            if st["V"] is not None:
                V += st["V"]
    return V, na, La, nopen, len(idx)


def cal_eval(pool, code, D, lam, rung):
    """(C(3 km), detected turn-backs per 100 km, open flights, flights) of the simulated open flights of the terrain on the calibration sample."""
    idx = G["cal_idx"][code]
    par = {code: {"D": float(D), "lam": float(lam)}}
    jobs = [(rung, idx[a:a + 100], par) for a in range(0, len(idx), 100)]
    r = pool.map(cal_chunk, jobs, chunksize=1)
    V = sum(x[0] for x in r)
    na, La = sum(x[1] for x in r), sum(x[2] for x in r)
    c = heading_c(V)
    return (np.nan if c is None else c), (1e5 * na / La if La > 0 else np.nan), int(sum(x[3] for x in r)), int(sum(x[4] for x in r))


def data_targets():
    """{code: {C3, rate}}: C(3 km) of the open flights after the departure and the detected turn-back rate per 100 km (ground), from icrw_open.json."""
    z = json.loads(ICRW_OPEN.read_text())
    out = {}
    for c in TERR:
        r = z["terrains"][c]["rates"]["ground"]["data"]
        out[c] = {"C3": z["C_u"][c]["data_g"]["at_km"]["3"], "rate": r["value"], "rate_band": [r["lo"], r["hi"]], "flights": z["C_u"][c]["data_g"]["flights"]}
    return out


def residuals(c, r, tg):
    return [(c - tg["C3"]) / TOL["C"], (np.log(max(r, 1e-9)) - np.log(tg["rate"])) / TOL["rate"]]


def stage_calibrate(workers, families=tuple(FAMILIES)):
    cache = cache_dir()
    for name in ("route_table.npz", "measured.json"):
        assert (cache / name).exists(), f"run --stage measure first ({name})"
    t0 = time.time()
    G["measured"] = json.loads((cache / "measured.json").read_text())["terrains"]
    G["clock"] = clock_tables()
    pop = load_pop()
    G["joint"] = [np.flatnonzero((pop["ti"] == t) & np.isfinite(pop["t_turn"]) & np.isfinite(pop["rho"])) for t in range(3)]
    sub = ld.subsample(pop, FRAC_CAL, seed=SEED0 + 2)
    G["cal_idx"] = {code: sub[pop["ti"][sub] == t] for t, code in enumerate(TERR)}
    tg = data_targets()
    f = cache / "calibration.json"
    res = json.loads(f.read_text()) if f.exists() else {"families": {}}
    res.update({"targets": tg, "source": {"C3": f"{ICRW_OPEN} C_u.<code>.data_g.at_km['3']", "rate": f"{ICRW_OPEN} terrains.<code>.rates.ground.data.value (per 100 km)"},
                "rule": "open simulated flights (rho > 0.8) after the departure; the rung of each family: " + json.dumps(FAMILIES)})
    kmc(1, 100.0, 10.0, 2.0, 0.1, 0.01, 1.0, G["clock"]["LL"][0], G["clock"]["LL"][1], -1.0, 1.0, 1.0, 0.0)  # compile before the fork
    with get_context("fork").Pool(workers) as pool:
        for fam in families:
            if fam in res["families"]:
                continue
            rung = FAMILIES[fam]
            res["families"][fam] = {"rung": rung, "terrains": {}}
            for code in TERR:
                rate0 = tg[code]["rate"] / 100.0  # detected turn-backs per km: first guess of lambda
                grid = []
                for D in (0.02, 0.05, 0.12, 0.3):
                    for lam in rate0 * np.array([0.5, 1.0, 2.0, 4.0]):
                        c, r, no, nf = cal_eval(pool, code, D, lam, rung)
                        grid.append({"D": float(D), "lam": float(lam), "C3": c, "rate": r, "open": no, "flights": nf})
                ok = [g for g in grid if np.isfinite(g["C3"]) and np.isfinite(g["rate"])]
                best = min(ok, key=lambda g: sum(v * v for v in residuals(g["C3"], g["rate"], tg[code])))

                def resid(p):
                    c, r, _, _ = cal_eval(pool, code, np.exp(p[0]), np.exp(p[1]), rung)
                    return residuals(c if np.isfinite(c) else 0.0, r if np.isfinite(r) else 1e-9, tg[code])

                sol = optimize.least_squares(resid, np.log([best["D"], best["lam"]]), bounds=(np.log([1e-4, 1e-6]), np.log([5.0, 1.0])), diff_step=0.05, max_nfev=12)
                D, lam = float(np.exp(sol.x[0])), float(np.exp(sol.x[1]))
                c, r, no, nf = cal_eval(pool, code, D, lam, rung)
                res["families"][fam]["terrains"][code] = {"D": D, "lam": lam, "C3_sim": c, "rate_sim": r, "C3_data": tg[code]["C3"], "rate_data": tg[code]["rate"], "open_flights": no,
                                                          "flights": nf, "nfev": int(sol.nfev), "grid": grid, "grid_best": best}
                print(fam, code, f"D {D:.4f}/km  lambda {lam:.5f}/km  C3 {c:.3f} (data {tg[code]['C3']:.3f})  rate {r:.2f} (data {tg[code]['rate']:.2f}) /100 km  {time.time() - t0:.0f} s", flush=True)
                f.write_text(json.dumps(res, indent=1))
    res["seconds"] = time.time() - t0
    f.write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------------------ stage sim
def back_out_pieces(x, y, g, n, t_dep):
    """(way out, way back) pieces (n, sum2, T) of a simulated returned flight, trimmed by TRIM_M of route as out_back_turns.py: out = departure -> farthest fix without its last 10 km, back =
    farthest fix -> landing without its first 10 km (arc along the 1 s fixes); None for a part that does not move or is shorter than 30 fixes."""
    xy = np.column_stack([x[:n + 1], y[:n + 1]])
    k = int(np.argmax(np.hypot(xy[:, 0], xy[:, 1])))
    out = []
    for part in ("out", "back"):
        if part == "out":
            pl = obt.trim_end([{"t0": 0.0, "xy": xy[:k + 1], "glide": g[:k + 1]}], TRIM_M)
        else:
            pl = obt.trim_start([{"t0": float(k), "xy": xy[k:], "glide": g[k:n + 1]}], TRIM_M)
        pc = None
        if pl:
            c = dp.cut_piece(pl[0]["t0"], pl[0]["xy"], pl[0]["glide"], t_dep)
            pc = None if c is None else es.piece_sum2(c[1], c[2])
        out.append(pc)
    return out


def sim_chunk(job):
    rung, k, idx = job
    out = G["cache"] / "sim" / rung / f"chunk_{k:05d}.npz"
    if out.exists():
        return k, 0
    acc, ob_acc = es.Acc(), {"out": es.Acc(), "back": es.Acc()}
    pop = G["pop"]
    par = G["par"][RUNGS[rung][6]]
    ratio, ti_l, cls_l = [], [], []
    stub = {"cls": 0, "V": None, "n_after": 0, "L_after": 0.0, "reach50": False, "comeback": None}
    for i in idx:
        x, y, g, n = sim_flight(i, rung, par)
        t_dep = float(pop["t_dep"][i])
        st = es.flight_stats(x, y, g, n, t_dep)
        ti = int(pop["ti"][i])
        acc.add_flight(ti, st, -1, False)
        if st["cls"] == 2:
            for name, pc in zip(("out", "back"), back_out_pieces(x, y, g, n, t_dep)):
                if pc is not None:
                    ob_acc[name].add_flight(ti, dict(stub, alpha=pc), -1, False)
        ratio.append(n / float(pop["T"][i]))
        ti_l.append(ti)
        cls_l.append(st["cls"])
    for a in (acc, *ob_acc.values()):
        a.close()
    tmp = out.with_name(out.stem + "_tmp.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tmp, M=acc.M, F=acc.F, cnt=acc.cnt, rate=acc.rate, V=acc.V, ratio=np.array(ratio), ti=np.array(ti_l), cls=np.array(cls_l), T=pop["T"][idx],
                        M_out=ob_acc["out"].M, F_out=ob_acc["out"].F, cnt_out=ob_acc["out"].cnt, M_back=ob_acc["back"].M, F_back=ob_acc["back"].F, cnt_back=ob_acc["back"].cnt)
    tmp.rename(out)
    return k, len(idx)


def stage_sim(workers, rungs, frac=FRAC, limit=None):
    cache = G["cache"] = cache_dir()
    for name in ("route_table.npz", "measured.json", "calibration.json"):
        assert (cache / name).exists(), f"run the previous stage first ({name})"
    G["measured"] = json.loads((cache / "measured.json").read_text())["terrains"]
    cal = json.loads((cache / "calibration.json").read_text())["families"]
    G["par"] = {fam: {c: {"D": v["terrains"][c]["D"], "lam": v["terrains"][c]["lam"]} for c in TERR} for fam, v in cal.items()}
    G["clock"] = clock_tables()
    pop = load_pop()
    G["joint"] = [np.flatnonzero((pop["ti"] == t) & np.isfinite(pop["t_turn"]) & np.isfinite(pop["rho"])) for t in range(3)]
    sub = ld.subsample(pop, frac)
    jobs = [(r, k, sub[a:a + BATCH]) for r in rungs for k, a in enumerate(range(0, len(sub), BATCH))]
    jobs = [j for j in jobs if not (cache / "sim" / j[0] / f"chunk_{j[1]:05d}.npz").exists()]
    jobs = jobs[:limit] if limit else jobs
    print(f"{len(sub)} flights ({frac:.0%}), rungs {rungs}, {len(jobs)} chunks to do, cache {cache}", flush=True)
    kmc(1, 100.0, 10.0, 2.0, 0.1, 0.01, 1.0, G["clock"]["LL"][0], G["clock"]["LL"][1], -1.0, 1.0, 1.0, 0.0)  # compile before the fork
    t0 = time.time()
    with get_context("fork").Pool(workers) as pool:
        for n, _ in enumerate(pool.imap_unordered(sim_chunk, jobs), 1):
            if n % 10 == 0 or n == len(jobs):
                print(f"sim [{n}/{len(jobs)}] {(time.time() - t0) / 60:.1f} min", flush=True)
    f = cache / "sim_seconds.json"
    prev = json.loads(f.read_text()) if f.exists() else {"seconds": 0.0, "chunks": 0}
    f.write_text(json.dumps({"seconds": prev["seconds"] + time.time() - t0, "chunks": prev["chunks"] + len(jobs), "workers": workers, "frac": frac}))


# ------------------------------------------------------------------------------------------------------------ stage analysis
def data_curve(terr, which):
    p = (DATA_ALL / TERR_DIR[terr] / "decomposition.json") if which == "all" else (DATA_OPEN / f"{TERR_DIR[terr]}_open.json")
    c = json.loads(p.read_text())["chain"]
    a = c["alpha"]["flight"]
    return {"lags": np.array(c["lags"], float), "alpha": np.array(a["value"], float), "lo": np.array(a["band"][0], float), "hi": np.array(a["band"][1], float), "file": str(p)}


def alpha_flight(M, F, rows, min_flights):
    """alpha*(tau) of the object flight for the cells `rows` pooled (the estimator of estimate.alpha_series with a minimum number of flights per lag scaled to the subsample)."""
    R = M[rows].sum(0, keepdims=True)
    logs = agg.chain(R, F[rows].sum(0), min_flights, es.NOBJ)
    return es.LAGS[:logs.shape[1]], agg.alpha_of(logs)[0][:, ob.OBJECTS.index("flight")]


def compare(lags, a, d):
    """Metrics of a simulated curve against the data curve d: max |delta| and share of the lags inside the band for tau >= TAU_MIN (primary) and for all lags up to 2.6 h (secondary), value at 9350 s."""
    out = {}
    have = {float(t): float(v) for t, v in zip(lags, a)}
    arr = np.array([(t, have[t], d["alpha"][j], d["lo"][j], d["hi"][j]) for j, t in enumerate(d["lags"]) if t in have])
    for name, lo in (("tau_ge_300", TAU_MIN), ("tau_all", 0.0)):
        m = (arr[:, 0] >= lo) & (arr[:, 0] <= LAG_HI) & np.isfinite(arr[:, 1])
        s = arr[m]
        out[name] = {"max_abs_delta": float(np.abs(s[:, 1] - s[:, 2]).max()), "share_inside": float(((s[:, 1] >= s[:, 3]) & (s[:, 1] <= s[:, 4])).mean()), "lags": int(m.sum()),
                     "mean_signed_delta": float((s[:, 1] - s[:, 2]).mean())}
    for t in (LAG_HI, 14030):
        j = np.flatnonzero(arr[:, 0] == t)
        out[f"alpha_{t}"] = {"sim": float(arr[j[0], 1]), "data": float(arr[j[0], 2]), "lo": float(arr[j[0], 3]), "hi": float(arr[j[0], 4])} if len(j) else None
    return out


def read_rung(cache, rung):
    fs = sorted((cache / "sim" / rung).glob("chunk_?????.npz"))
    if not fs:
        return None
    zs = [np.load(f) for f in fs]
    r = {k: sum(z[k] for z in zs) for k in ("M", "F", "cnt", "M_out", "F_out", "cnt_out", "M_back", "F_back", "cnt_back")}
    r.update({k: np.concatenate([z[k] for z in zs]) for k in ("ratio", "ti", "cls", "T")})
    r["chunks"] = len(fs)
    return r


def out_back_data():
    z = json.loads(OUT_BACK.read_text())["terrains"]
    return {c: {p: ((z[TERR_LONG[c]]["alpha"][p]["at"] or {}).get("9350") or {}).get("value") for p in ("open", "way_out", "way_back")} for c in TERR}


def stage_analysis(frac=FRAC):
    cache = cache_dir()
    min_f = int(round(agg.MIN_FLIGHTS * frac))
    res = {"definition": __doc__.split("\n\n")[0], "tau_min_s": TAU_MIN, "lag_max_s": LAG_HI, "min_flights_per_lag": min_f, "data": {}, "rungs": {}, "early": {}, "out_back": {}}
    cal = json.loads((cache / "calibration.json").read_text())
    res["measured"] = json.loads((cache / "measured.json").read_text())["terrains"]
    res["calibration"] = {fam: {"rung": v["rung"], "terrains": {c: {k: x for k, x in v["terrains"][c].items() if k != "grid"} for c in TERR}} for fam, v in cal["families"].items()}
    res["calibration_source"] = cal["source"]
    data = {(c, w): data_curve(c, w) for c in TERR for w in ("all", "open")}
    for (c, w), d in data.items():
        res["data"][f"{c}/{w}"] = {"lags": d["lags"].tolist(), "alpha": d["alpha"].tolist(), "lo": d["lo"].tolist(), "hi": d["hi"].tolist(), "file": d["file"]}
    res["out_back_data_9350"] = out_back_data()
    res["out_back_source"] = str(OUT_BACK)
    for rung in RUNGS:
        r = read_rung(cache, rung)
        if r is None:
            continue
        res["rungs"][rung] = {"flights": int(r["cnt"].sum()), "chunks": r["chunks"], "cells": {}}
        for t, c in enumerate(TERR):
            for w, rows in (("all", [es.cell(t, 0), es.cell(t, 1), es.cell(t, 2)]), ("open", [es.cell(t, 0)])):
                lags, a = alpha_flight(r["M"], r["F"], rows, min_f)
                res["rungs"][rung]["cells"][f"{c}/{w}"] = {"flights": int(r["cnt"][rows].sum()), "lags": lags.tolist(), "alpha": [None if not np.isfinite(v) else float(v) for v in a],
                                                           "vs_data": compare(lags, a, data[(c, w)])}
            m = r["ti"] == t
            res["early"].setdefault(rung, {})[c] = {"flights": int(m.sum()), "share_early": float((r["ratio"][m] * r["T"][m] < r["T"][m] - EARLY_S).mean()),
                                                    "median_n_over_T": float(np.median(r["ratio"][m])), "share_open": float((r["cls"][m] == 0).mean()), "share_returned": float((r["cls"][m] == 2).mean())}
            ob_ = {}
            for part in ("out", "back"):
                lg, a = alpha_flight(r[f"M_{part}"], r[f"F_{part}"], [es.cell(t, 0)], max(min_f // 2, 10))
                j = list(lg).index(LAG_HI) if LAG_HI in set(lg.tolist()) else None
                ob_[part] = {"flights": int(r[f"cnt_{part}"][es.cell(t, 0)]), "alpha_9350": None if j is None else float(a[j]), "lags": lg.tolist(), "alpha": [float(v) for v in a]}
            res["out_back"].setdefault(rung, {})[c] = ob_
    res["params"] = {"frac": frac, "seed": SEED0, "cache": str(cache), "population": "relief80, dep3km", "rungs": list(RUNGS)}
    sec = cache / "sim_seconds.json"
    if sec.exists():
        res["params"]["sim_wall"] = json.loads(sec.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "minimal.json").write_text(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------------------------------------------------ stage figure
SHOW = {"M2": ("0.55", "--", "M2"), "M3d": ("#b0303a", "-", "M3d: + way home (joint draw)"), "M2+W+b": ("#2a8a4a", "-.", "M2+W+b"), "M3d+W+b": ("#1f5fa8", "-", "M3d+W+b")}


def stage_figure(res=None, show=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from common import palette as pal

    res = res or json.loads((OUT / "minimal.json").read_text())
    show = [r for r in (show or ("M2", "M3d", "M3d+W+b")) if r in res["rungs"]]
    tcol = (pal.TERRAIN["lowland"], pal.TERRAIN["low"], pal.TERRAIN["high"])
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True, sharey=True)
    for j, c in enumerate(TERR):
        for i, w in enumerate(("all", "open")):
            ax = axs[i, j]
            d = res["data"][f"{c}/{w}"]
            lags = np.array(d["lags"])
            ax.fill_between(lags, d["lo"], d["hi"], color=tcol[j], alpha=0.35, lw=0)
            ax.plot(lags, d["alpha"], color=tcol[j], lw=2.2, label="data (90% band)")
            for r in show:
                cell = res["rungs"][r]["cells"][f"{c}/{w}"]
                col, ls, lab = SHOW.get(r, ("k", ":", r))
                ax.plot(cell["lags"], [np.nan if v is None else v for v in cell["alpha"]], color=col, ls=ls, lw=1.6, label=lab)
            ax.axvline(TAU_MIN, color="0.75", lw=0.8, ls=":")
            ax.set_xscale("log")
            ax.set_ylim(0.0, 1.05)
            ax.grid(alpha=0.25)
            if i == 0:
                ax.set_title(TERR_LONG[c])
            if i == 1:
                ax.set_xlabel(r"$\tau$ (s)")
            if j == 0:
                ax.set_ylabel(r"$\alpha^*$ " + ("all flights" if w == "all" else "open flights"))
    axs[0, 0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"minimal_alpha.{ext}", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("measure", "calibrate", "sim", "analysis", "figure"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--rungs", default=",".join(RUNGS))
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--frac", type=float, default=FRAC)
    ap.add_argument("--limit", type=int, default=0, help="sim: chunks (test)")
    ap.add_argument("--show", default="")
    a = ap.parse_args()
    t0 = time.time()
    if a.stage == "measure":
        stage_measure(a.workers)
    elif a.stage == "calibrate":
        stage_calibrate(a.workers, tuple(a.families.split(",")))
    elif a.stage == "sim":
        stage_sim(a.workers, a.rungs.split(","), a.frac, a.limit or None)
    elif a.stage == "analysis":
        stage_analysis(a.frac)
    else:
        stage_figure(show=a.show.split(",") if a.show else None)
    print(f"{a.stage} done, {time.time() - t0:.0f} s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f} MB", flush=True)


if __name__ == "__main__":
    sys.exit(main())
