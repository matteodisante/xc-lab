"""Kinetic Monte Carlo of the fitted route + clock model of the unified model of motion, one population at a time.

One synthetic piece: (L, K) drawn from the real pieces of the population (model caches; K from the declared FFVL type).
Route at steps h = corr.H_M = 10 m in arc length, heading theta = phi + delta.
  delta: Euler-Maruyama of d delta = -kappa D sin(delta) ds + sqrt(2 D) dW, D = 1 / (kappa ell_d), delta(0) von Mises(kappa) (stationary).
         Substeps: each step of h is cut into n_sub = ceil(100 h / ell_d) pieces (at most MAX_SUB), so the substep is <= ell_d / 100 and the
         Euler error of the relaxation rate is <= 0.5%; no linearisation (kappa can be < 1).
  phi:   uniform start, free wander with increments N(0, 2 h / (c L)) per step, and K turn points at the fractions of the Dirichlet(a, ..., a)
         legs; each is a turn-back with probability p: phi jumps by +-|psi|, |psi| from the pooled histogram of detected turn-backs
         (out/turnbacks.json, angle/pooled), random sign.
Clock: alternating fast (glide, arc-length speed v_f) and slow (search + climb, v_s) phases with the fitted duration laws (common/laws.Law,
  integer seconds); the first phase is fast with probability f_m and its duration is the stationary residual law of that phase (so the piece
  starts at a random instant of a stationary alternating renewal, no burn-in); the piece ends when the route length is used up (T = ceil of
  that time, S(T) = L). Sampled at 1 s: route_clock R(S(t)), route R(v t) with v = L / T, clock S(t). Flight = route_clock (the motion inside
  the slow phases is not modelled; compare from 60 s on).
Estimator: the data's. decomposition/sums.piece_sums on (route_clock, route) per piece (flight = route_clock), then aggregate.stream / weighted /
  chain / alpha_of with one cell (= one synthetic flight) per piece, so the bootstrap blocks are the pieces; chunks hold n, T, sum2, flight_id
  (the columns stream reads with cohort_s = inf; no sumq or histograms). C(u) of the route: corr.direction_sums on the unit tangents (the
  headings are the tangents of the 10 m steps). Turn-backs: turnbacks.coarse (d0 = 500 m) and turnbacks.turnbacks (W = 3 km, 120 deg) on the
  1 s route_clock positions.
Pieces: all the real pieces of the population, or a random subsample of MAX_PIECES (20 000), fixed seed. A synthetic piece is a flight (the
  real flights hold several pieces; the K turn points refer to the piece, as in the fit of the route).

    common/memguard.sh 6 uv run python -m analyses.motion.unified.kinetic_mc --pops alps pyrenees plain hill [--workers 8]
Chunks go to /Volumes/SSD_DATA/xc-lab/motion/unified/mc_<pop>_<hash>/ (resumable), results to out/mc/<pop>.json.
"""

import os

for _v in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # why: workers are processes

import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import resource
import time
from pathlib import Path

import numba
import numpy as np
import pandas as pd

from analyses.motion.decomposition import aggregate as ag
from analyses.motion.decomposition import sums
from analyses.motion.model import corr
from analyses.motion.unified import route_model as rm
from analyses.motion.unified import turnbacks as tb
from common.laws import Law

HERE = Path(__file__).parent
OUT = HERE / "out" / "mc"
FITS = HERE / "out" / "fits.json"
TURNBACKS = HERE / "out" / "turnbacks.json"
BIG = Path("/Volumes/SSD_DATA/xc-lab/motion/unified")
MOUNTAIN = "/Volumes/SSD_DISANTE/xc-lab/motion/model/refit_declared_dt5_mask90_glide1_h10m_u15_v1-300s_clock3600"
LOWLAND = "/Volumes/SSD_DATA/xc-lab/motion/lowland/model/refit_declared_dt5_lowland90_glide1_h10m_u15_v1-300s_clock3600"
POPS = ("alps", "pyrenees", "plain", "hill")
H = corr.H_M
SUB_EPS = 0.01  # substep <= SUB_EPS ell_d
MAX_SUB = 200
MAX_PIECES = 20000
SEED = 20261208
CHUNK = 250  # pieces per chunk (and per task)
N_BOOT = 100  # flight (piece) bootstrap draws of the model's own band
NAMES = ("route_clock", "route")  # the objects of piece_sums; flight = route_clock
U_M = corr.KS * corr.H_M
POOLED_KM = (1, 10, 29, 63)


# ---- inputs ----------------------------------------------------------------------------------------------------------------------------

def piece_table(path=OUT / "pieces.parquet"):
    """One row per real piece of the four populations: population, flight_id, L (m), K (declared type)."""
    if path.exists():
        return pd.read_parquet(path)
    from analyses.motion.model.turnback_facts import flight_types
    rows = []
    for folder in (MOUNTAIN, LOWLAND):
        for c in sorted(glob.glob(f"{folder}/chunk_*.npz")):
            z = np.load(c)
            rows.append(pd.DataFrame({k: z[k] for k in ("flight_id", "range", "L")}))
    d = pd.concat(rows, ignore_index=True)
    d["population"] = d["range"].str.split("/").str[0]
    d = d[d["population"].isin(POPS)].reset_index(drop=True)
    d["K"] = [rm.TYPE_K[t] for t in flight_types(d["flight_id"].to_numpy())]
    d = d[["population", "flight_id", "L", "K"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(path)
    return d


def psi_law(path=TURNBACKS):
    """(bin edges in deg, probabilities) of |psi| of the pooled detected turn-backs."""
    a = json.loads(Path(path).read_text())["angle"]["pooled"]
    h = np.asarray(a["hist"], float)
    return np.asarray(a["edges_deg"], float), h / h.sum()


def clock_laws(clk):
    """The two Laws, speeds and f_m of a clock block of fits.json (fits.json clock/<pop>)."""
    laws = {r: Law(clk["laws"][r]["law"], clk["laws"][r]["params"], clk["laws"][r]["x0"] + 0.5) for r in ("fast", "slow")}
    return {"fast": laws["fast"], "slow": laws["slow"], "v_f": clk["speeds"]["v_f"]["value"], "v_s": clk["speeds"]["v_s"]["value"], "f_m": clk["f_m"]}


def load_params(pop, fits=FITS):
    f = json.loads(Path(fits).read_text())
    r = f["route"]["populations"][pop]["params"]
    route = {k: float(r[k]["value"]) for k in ("kappa", "ell_d", "c", "p", "a")}
    return route, f["clock"][pop]


# ---- one piece ---------------------------------------------------------------------------------------------------------------------------

@numba.njit(cache=True)
def delta_walk(d0, z, rate, sigma, nsub, n):
    """delta at the n points of the route: Euler-Maruyama with nsub substeps per step; z the standard normals ((n - 1) nsub of them),
    rate = h_sub / ell_d (= kappa D h_sub), sigma = sqrt(2 D h_sub)."""
    out = np.empty(n)
    d = d0
    out[0] = d
    k = 0
    for i in range(1, n):
        for _ in range(nsub):
            d += -rate * np.sin(d) + sigma * z[k]
            k += 1
        out[i] = d
    return out


def delta_process(rng, n, kappa, ell_d, h=H):
    """One stationary delta path at n points spaced h along the route."""
    nsub = int(min(MAX_SUB, max(1, np.ceil(h / (SUB_EPS * ell_d)))))
    hs = h / nsub
    z = rng.standard_normal((n - 1) * nsub)
    return delta_walk(rng.vonmises(0.0, kappa), z, hs / ell_d, np.sqrt(2.0 * hs / (kappa * ell_d)), nsub, n)


def route_heading(rng, L, K, par, psi, h=H):
    """Headings theta (n,) of the n = round(L / h) steps of a route of length L with K turn points."""
    n = max(int(round(L / h)), 3)
    theta = delta_process(rng, n, par["kappa"], par["ell_d"], h)
    phi = np.zeros(n)
    if np.isfinite(par["c"]):
        phi[1:] = np.cumsum(rng.normal(0.0, np.sqrt(2.0 * h / (par["c"] * n * h)), n - 1))
    if K > 0:
        pos = np.cumsum(rng.dirichlet(np.full(K + 1, par["a"])))[:K]
        idx = np.clip((pos * n).astype(int), 0, n - 1)
        turn = rng.random(K) < par["p"]
        edges, prob = psi
        b = rng.choice(len(prob), size=K, p=prob)
        mag = np.deg2rad(rng.uniform(edges[b], edges[b + 1]))
        jump = np.zeros(n)
        np.add.at(jump, idx, np.where(turn, rng.choice([-1.0, 1.0], K) * mag, 0.0))
        phi += np.cumsum(jump)
    return rng.uniform(0, 2 * np.pi) + phi + theta


def route_points(theta, h=H):
    """The n + 1 points of the route: x, y."""
    return (np.r_[0.0, np.cumsum(h * np.cos(theta))], np.r_[0.0, np.cumsum(h * np.sin(theta))])


def clock_path(rng, L, clk):
    """S(t) at t = 0, 1, ..., T (m): alternating fast and slow phases until the arc length L is used up; S(T) = L."""
    ef, es = clk["fast"].mean(), clk["slow"].mean()
    vbar = clk["f_m"] * clk["v_f"] + (1 - clk["f_m"]) * clk["v_s"]
    m = int(1.3 * L / (vbar * (ef + es))) + 5
    fast = rng.random() < clk["f_m"]
    first = clk["fast" if fast else "slow"].residual(rng)
    dur, speed = [np.array([max(1.0, np.ceil(first))])], [np.array([clk["v_f"] if fast else clk["v_s"]])]
    s_end = dur[0][0] * speed[0][0]
    a, b = ("slow", "fast") if fast else ("fast", "slow")  # the phases after the first alternate a, b, a, b, ...; every block of 2 m starts with a
    while s_end < L:
        d = np.empty(2 * m)
        d[0::2], d[1::2] = clk[a].sample(rng, m), clk[b].sample(rng, m)
        sp = np.empty(2 * m)
        sp[0::2], sp[1::2] = clk["v_" + a[0]], clk["v_" + b[0]]
        dur.append(d)
        speed.append(sp)
        s_end += (d * sp).sum()
    dur, speed = np.concatenate(dur), np.concatenate(speed)
    tb_, sb_ = np.r_[0.0, np.cumsum(dur)], np.r_[0.0, np.cumsum(dur * speed)]
    T = int(np.ceil(np.interp(L, sb_, tb_)))
    S = np.minimum(np.interp(np.arange(T + 1), tb_, sb_), L)
    S[-1] = L
    return S


def simulate_piece(rng, L, K, par, clk, psi):
    """One synthetic piece: dict(theta, S, route_clock (T + 1, 2), route (T + 1, 2), L, T)."""
    theta = route_heading(rng, L, K, par, psi)
    x, y = route_points(theta)
    arc = H * np.arange(len(x))
    L = arc[-1]
    S = clock_path(rng, L, clk)
    T = len(S) - 1
    v = L / T
    s_route = np.minimum(v * np.arange(T + 1), L)
    rc = np.column_stack([np.interp(S, arc, x), np.interp(S, arc, y)])
    ro = np.column_stack([np.interp(s_route, arc, x), np.interp(s_route, arc, y)])
    return dict(theta=theta, S=S, route_clock=rc, route=ro, L=L, T=T, v=v)


def piece_record(piece, with_tb=True):
    """The sums of a piece: sum2 (3, lags) of (flight = route_clock, route_clock, route), n, direction sums of the route, turn-backs."""
    n, s2, _, _ = sums.piece_sums({k: piece[k] for k in NAMES}, piece["v"], names=NAMES)
    t = np.column_stack([np.cos(piece["theta"]), np.sin(piece["theta"])])
    dn, dc = corr.direction_sums(t)
    if not with_tb:
        return dict(n=n, sum2=np.stack([s2[0], s2[0], s2[1]]), dir_num=dn, dir_cnt=dc)
    rc = piece["route_clock"]
    k = tb.coarse(None, rc[:, 0], rc[:, 1])
    px, py = rc[k, 0], rc[k, 1]
    s = tb.arc(px, py)
    ts, ang, _ = tb.turnbacks(px, py)
    return dict(n=n, sum2=np.stack([s2[0], s2[0], s2[1]]), dir_num=dn, dir_cnt=dc, L_c=s[-1], tb_s=ts, tb_ang=ang)


# ---- the run -----------------------------------------------------------------------------------------------------------------------------

_CTX = {}


def do_chunk(a):
    """Pieces a .. a + CHUNK of the table of the population: written to <folder>/chunk_<a>.npz (atomically; skipped when present)."""
    c = _CTX
    out = c["folder"] / f"chunk_{a:06d}.npz"
    if out.exists():
        return a, 0.0
    t0 = time.time()
    rows = c["pieces"].iloc[a:a + CHUNK]
    keys = ("n", "sum2", "dir_num", "dir_cnt", "L_c")
    acc = {k: [] for k in keys}
    meta = {k: [] for k in ("T", "L", "K", "piece")}
    tb_s, tb_ang, tb_n = [], [], []
    for i, r in zip(range(a, a + len(rows)), rows.itertuples()):
        rng = np.random.default_rng([c["seed"], i])
        p = simulate_piece(rng, float(r.L), int(r.K), c["par"], c["clk"], c["psi"])
        rec = piece_record(p)
        for k in keys:
            acc[k].append(rec[k])
        meta["T"].append(p["T"]), meta["L"].append(p["L"]), meta["K"].append(int(r.K)), meta["piece"].append(i)
        tb_s.append(rec["tb_s"]), tb_ang.append(rec["tb_ang"]), tb_n.append(len(rec["tb_s"]))
    z = {k: np.array(v) for k, v in acc.items()}
    z.update({k: np.array(v) for k, v in meta.items()})
    z["flight_id"] = z["piece"]
    z["tb_n"] = np.array(tb_n)
    z["tb_s"] = np.concatenate(tb_s) if tb_s else np.zeros(0)
    z["tb_ang"] = np.concatenate(tb_ang) if tb_ang else np.zeros(0)
    z["seconds"] = np.float64(time.time() - t0)
    z["maxrss_mb"] = np.float64(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    tmp = c["folder"] / f"tmp_{a:06d}.npz"
    np.savez(tmp, **z)
    tmp.rename(out)
    return a, time.time() - t0


def select_pieces(pop, max_pieces=MAX_PIECES, seed=SEED):
    d = piece_table()
    d = d[d["population"] == pop].reset_index(drop=True)
    if len(d) > max_pieces:
        d = d.iloc[np.sort(np.random.default_rng(seed).choice(len(d), max_pieces, replace=False))].reset_index(drop=True)
    return d


def run_name(pop, route, clk, psi, pieces, seed):
    blob = json.dumps([route, clk["f_m"], clk["v_f"], clk["v_s"], [(clk[r].name, clk[r].p, clk[r].x0) for r in ("fast", "slow")],
                       psi[1].tolist(), len(pieces), float(pieces["L"].sum()), seed, SUB_EPS], sort_keys=True)
    return f"mc_{pop}_n{len(pieces)}_{hashlib.md5(blob.encode()).hexdigest()[:8]}"


def simulate(pop, route, clk, psi, pieces, seed=SEED, workers=8, root=BIG):
    """Run (or resume) the chunks of the population; returns the folder."""
    folder = root / run_name(pop, route, clk, psi, pieces, seed)
    folder.mkdir(parents=True, exist_ok=True)
    delta_walk(0.0, np.zeros(2), 0.1, 0.1, 1, 3)  # compile before the fork
    _CTX.update(folder=folder, pieces=pieces, par=route, clk=clk, psi=psi, seed=seed)
    starts = [a for a in range(0, len(pieces), CHUNK) if not (folder / f"chunk_{a:06d}.npz").exists()]
    t0 = time.time()
    print(f"{pop}: {len(pieces)} pieces, {len(starts)} chunks to do in {folder}", flush=True)
    if workers <= 1 or len(starts) <= 1:
        for a in starts:
            do_chunk(a)
    else:
        with mp.get_context("fork").Pool(workers) as pool:
            for k, (a, dt) in enumerate(pool.imap_unordered(do_chunk, starts)):
                if k % 10 == 0:
                    print(f"  [{k + 1}/{len(starts)}] chunk {a}, {dt:.0f} s, elapsed {time.time() - t0:.0f} s", flush=True)
    write_parameters(folder, pop, route, clk, pieces, seed, time.time() - t0, workers)
    return folder


def write_parameters(folder, pop, route, clk, pieces, seed, elapsed, workers):
    files = sorted(folder.glob("chunk_*.npz"))
    rss = max(float(np.load(f)["maxrss_mb"]) for f in files)
    (folder / "PARAMETERS.md").write_text(f"""# {folder.name}

Kinetic Monte Carlo of the fitted route + clock model, population {pop} (analyses/motion/unified/kinetic_mc.py).
{len(pieces)} synthetic pieces with (L, K) of the real pieces of the population (all of them, or a random subsample of {MAX_PIECES}), seed {seed},
{len(files)} chunks of {CHUNK} (npz: n, T, L, K, sum2 (flight, route_clock, route), dir_num/dir_cnt at corr.KS, L_c, turn-backs tb_n/tb_s/tb_ang).
Route parameters: {json.dumps(route)}.
Clock: f_m {clk['f_m']:.4f}, v_f {clk['v_f']:.3f}, v_s {clk['v_s']:.3f} m/s, laws fast {clk['fast'].name}{clk['fast'].p} slow {clk['slow'].name}{clk['slow'].p}.
Euler-Maruyama substep <= {SUB_EPS} ell_d. Last run: {elapsed:.0f} s wall with {workers} workers, peak RSS of a worker {rss:.0f} MB.
""")


# ---- analysis of the chunks -----------------------------------------------------------------------------------------------------------

def load_chunks(folder):
    fs = sorted(folder.glob("chunk_*.npz"))
    zs = [np.load(f) for f in fs]
    cat = lambda k: np.concatenate([z[k] for z in zs])
    out = {k: cat(k) for k in ("T", "L", "K", "n", "sum2", "dir_num", "dir_cnt", "L_c", "tb_n", "tb_s", "tb_ang")}
    out["files"] = fs
    return out


def alpha_chain(files, n_pieces, n_boot=N_BOOT, seed=SEED, min_flights=ag.MIN_FLIGHTS, cell=None):
    """Chained alpha* and log10 MSD* of (flight, route_clock, route) as aggregate.py does (one cell per piece, or the `cell` of each piece in the
    chunks' order: one per flight in v3), the point estimate and a 90% band over bootstrap draws of the cells."""
    cell = np.arange(n_pieces) if cell is None else cell
    n_pieces = int(cell.max()) + 1
    M, Mc, _, pieces, flights = ag.stream(files, cell, np.empty(0, int), np.inf, ag.SUPPORT, n_pieces, n_objects=3)
    counts = np.vstack([np.ones((1, n_pieces)), np.random.default_rng(seed).multinomial(n_pieces, np.full(n_pieces, 1 / n_pieces), size=n_boot)])
    R = counts @ M  # row 0 the sum over the cells; ag.weighted does the same
    logs = ag.chain(R, flights, min_flights, n_objects=3)
    lags = sums.LAGS[:logs.shape[1]]
    alpha = ag.alpha_of(logs)
    window = lags >= ag.H_START_S
    Hh = 0.5 * np.einsum("l,rlo->ro", ag.fit_weights(lags, window), logs)
    q = lambda x: {"value": x[0].tolist(), "band": np.percentile(x[1:], [5, 95], axis=0).tolist()}
    names = ("flight", "route_clock", "route")
    return {"lags": lags.tolist(), "pieces": pieces[:len(lags)].tolist(), "flights": flights[:len(lags)].tolist(),
            "alpha": {k: q(alpha[:, :, i]) for i, k in enumerate(names)}, "log10_msd": {k: logs[0, :, i].tolist() for i, k in enumerate(names)},
            "H": {k: q(Hh[:, i]) for i, k in enumerate(names)}}


def pooled_C(dn, dc, L):
    """The data's pooled C(u) (model/autocorr.route_columns): mean over the pieces entering the lag (L >= u / SUPPORT) of their own mean."""
    ok = (dc > 0) & (L[:, None] >= U_M / ag.SUPPORT)
    c = dn / np.maximum(dc, 1)
    n = ok.sum(0)
    keep = n >= ag.MIN_FLIGHTS
    return {"u_m": U_M[keep].tolist(), "value": ((c * ok).sum(0)[keep] / n[keep]).tolist(), "pieces": n[keep].tolist()}


def cohorts(dn, dc, L, classes_km=((20, 40), (40, 80), (80, 160)), min_pieces=100):
    from analyses.motion.model.turnback_facts import cohort_C
    out = {}
    for a, b in classes_km:
        s = (L >= a * 1e3) & (L < b * 1e3)
        if s.sum() >= min_pieces:
            lags, C = cohort_C(dn[s], dc[s], L[s], U_M, a * 1e3)
            out[f"{a}-{b}"] = {"pieces": int(s.sum()), "u_m": U_M[lags].tolist(), "C": C.tolist()}
    return out


def turnback_stats(d):
    """Turn-back rate per 100 km of coarse route, share of pieces with one, mean per piece, histogram of u / L (20 bins), by K and for all."""
    piece_of_tb = np.repeat(np.arange(len(d["tb_n"])), d["tb_n"])
    u = d["tb_s"] / d["L_c"][piece_of_tb]
    out = {}
    for key, sel in (("all", np.ones(len(d["K"]), bool)), ("0", d["K"] == 0), ("1", d["K"] == 1), ("2", d["K"] == 2), ("3", d["K"] == 3),
                     ("all_L20km", d["L"] >= 20e3)):
        if not sel.any():
            continue
        c, Lc = d["tb_n"][sel].sum(), d["L_c"][sel].sum()
        t = sel[piece_of_tb]
        out[key] = {"n_pieces": int(sel.sum()), "n_turnbacks": int(c), "length_km": float(Lc / 1e3), "per_100km": float(1e5 * c / Lc),
                    "share_with_turnback": float((d["tb_n"][sel] > 0).mean()), "mean_per_piece": float(d["tb_n"][sel].mean()),
                    "hist_u": np.histogram(u[t], bins=20, range=(0, 1))[0].tolist(), "median_u": float(np.median(u[t])) if t.any() else None}
    return out


def analyse(folder, pop, route, clk, elapsed=None):
    d = load_chunks(folder)
    n = len(d["T"])
    res = {"pop": pop, "folder": str(folder), "n_pieces": int(n), "route_params": route,
           "clock": {"f_m": clk["f_m"], "v_f": clk["v_f"], "v_s": clk["v_s"]},
           "T_mean_s": float(d["T"].mean()), "L_mean_m": float(d["L"].mean()),
           "chain": alpha_chain(d["files"], n), "C_pooled": pooled_C(d["dir_num"], d["dir_cnt"], d["L"]),
           "C_cohort": cohorts(d["dir_num"], d["dir_cnt"], d["L"]), "turnbacks": turnback_stats(d),
           "seconds_sim": float(sum(float(np.load(f)["seconds"]) for f in d["files"])),
           "peak_rss_mb_analysis": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{pop}.json").write_text(json.dumps(res))
    return res


# ---- v3: whole flights, cut into the real pieces -------------------------------------------------------------------------------------------
# Round 2 (out/mc_v3/). A real flight (L_F, K, its pieces at fractions [f0, f1] of L_F from out/piece_fractions.parquet) is simulated as ONE route:
#   delta: kappa = kappa_0 (L_F / 40 km)^b, ell_d; phi: uniform start, wander with memory ell_phi = ell_0 + c L_F (increments N(0, 2 h / ell_phi)),
#   K turn points at Dirichlet(a) leg fractions of the flight, each a turn-back with probability p. The route is cut into the real pieces
#   ([f0 L_F, f1 L_F], length of the real piece); each piece gets its own clock (as round 1). The turn-back detector runs on the whole flight flown
#   with a clock of its own (route_clock of the whole flight), as the data. Random numbers are streams per flight (delta, wander, turns, flight
#   clock) and per piece (clock), so that the models of the ladder share them (common random numbers).
# Ladder (fits_v3.json ladder.<M>): M1 straight line at the two-speed clock; M2 + detours (kappa_0, ell_d, b); M3 + course wander; M4 + turn-backs (p, a);
# M4_b0 the full model with b = 0; M5 = M4 with the turn-back probability of each flight from its length, p(L_F) (fits_v4.json, alps and pyrenees only). M0 (straight line at the mean speed, alpha* = 1) is not simulated.

FRACTIONS = HERE / "out" / "piece_fractions.parquet"
FITS3 = HERE / "out" / "fits_v3.json"
FITS4 = HERE / "out" / "fits_v4.json"  # M5: the fit with p(L_F), ladder.M5.<pop>.par
OUT3 = HERE / "out" / "mc_v3"
MODELS = ("M1", "M2", "M3", "M4", "M4_b0", "M5")
FCHUNK = 100  # flights per chunk
LREF = 4e4  # m; kappa_0 is kappa at L_F = 40 km
CLASSES_V3 = ((5, 10), (10, 20), (20, 40), (40, 80), (80, 160), (160, 320))


def num(x):
    """A parameter value: the number of {"value": ...}, None for null, inf for the strings 'inf'."""
    if isinstance(x, dict):
        x = x.get("value")
    if x is None:
        return None
    return float(x)


def find_params(fits, pop, model):
    """The parameter dict (numbers or None) of (pop, model) in fits_v3.json: route.populations.<pop>.params for M4, ladder.<M>[.populations].<pop>[.params]."""
    if model == "M4" and "M4" not in fits.get("ladder", {}):
        node = fits["route"]["populations"][pop]
    else:
        node = fits["ladder"][model]
        node = node.get("populations", node)[pop]
    node = node.get("params") or node.get("par") or node
    out = {k: num(v) for k, v in node.items() if k in ("kappa", "ell_d", "c", "ell0", "p", "a", "b", "p0", "g", "p_hi", "L_star")}
    if model == "M5":
        out["form"] = node["form"] if "form" in node else node["par"]["form"]
    return out


def effective(par, model):
    """The parameters the model uses: M2 no wander and no turn-backs, M3 no turn-backs; None = off."""
    out = dict(par)
    out["b"] = out.get("b") or 0.0
    if model in ("M2",):
        out["c"] = out["ell0"] = None
    if model in ("M2", "M3"):
        out["p"] = 0.0
    if model == "M4_b0":
        out["b"] = 0.0
    return out


def wander_length(par, L_F):
    """ell_phi = ell_0 + c L_F (m); inf when the wander is off."""
    c, e0 = par.get("c"), par.get("ell0")
    if (c is None or not np.isfinite(c)) and (e0 is None or not np.isfinite(e0)):
        return np.inf
    ell = (e0 if e0 is not None and np.isfinite(e0) else 0.0) + (c if c is not None and np.isfinite(c) else 0.0) * L_F
    return ell if ell > 0 else np.inf


def flight_route(ss, L_F, K, par, psi, line=False, h=H):
    """Headings (n,) of the whole route of a flight of route length L_F with K turn points; ss: 4 SeedSequences (delta, wander, turns)."""
    n = max(int(round(L_F / h)), 3)
    r_d, r_w, r_t = (np.random.default_rng(s) for s in ss[:3])
    phi0 = r_t.uniform(0, 2 * np.pi)
    if line:
        return np.full(n, phi0)
    theta = delta_process(r_d, n, par["kappa"] * (L_F / LREF) ** par["b"], par["ell_d"], h)
    phi = np.zeros(n)
    ell = wander_length(par, L_F)
    z = r_w.standard_normal(n - 1)
    if np.isfinite(ell):
        phi[1:] = np.cumsum(z * np.sqrt(2.0 * h / ell))
    if K > 0 and (par.get("p") is not None or par.get("form") is not None):
        pos = np.cumsum(r_t.dirichlet(np.full(K + 1, par["a"])))[:K]
        idx = np.clip((pos * n).astype(int), 0, n - 1)
        p = par["p"] if par.get("form") is None else float(rm.p_of_LF(L_F, par))  # M5: p of this flight from its length
        turn = r_t.random(K) < p
        edges, prob = psi
        b = r_t.choice(len(prob), size=K, p=prob)
        mag = np.deg2rad(r_t.uniform(edges[b], edges[b + 1]))
        jump = np.zeros(n)
        np.add.at(jump, idx, np.where(turn, r_t.choice([-1.0, 1.0], K) * mag, 0.0))
        phi += np.cumsum(jump)
    return phi0 + phi + theta


def piece_of_route(theta, rng, clk):
    """A piece from the headings of its steps: dict as simulate_piece."""
    x, y = route_points(theta)
    arc = H * np.arange(len(x))
    L = arc[-1]
    S = clock_path(rng, L, clk)
    T = len(S) - 1
    v = L / T
    s_route = np.minimum(v * np.arange(T + 1), L)
    rc = np.column_stack([np.interp(S, arc, x), np.interp(S, arc, y)])
    ro = np.column_stack([np.interp(s_route, arc, x), np.interp(s_route, arc, y)])
    return dict(theta=theta, S=S, route_clock=rc, route=ro, L=L, T=T, v=v)


def flight_table(pop, max_pieces=None, seed=SEED, path=FRACTIONS):
    """The pieces of the flights of the population (piece_fractions.parquet), sorted by (flight_id, piece); with max_pieces, random flights are taken
    until their pieces number about max_pieces."""
    d = pd.read_parquet(path)
    d = d[d["population"] == pop].sort_values(["flight_id", "piece"]).reset_index(drop=True)
    if max_pieces and len(d) > max_pieces:
        ids, count = np.unique(d["flight_id"].to_numpy(), return_counts=True)
        order = np.random.default_rng(seed).permutation(len(ids))
        keep = ids[order[np.cumsum(count[order]) <= max_pieces]]
        d = d[d["flight_id"].isin(keep)].reset_index(drop=True)
    return d


def do_chunk_v3(a):
    c = _CTX
    out = c["folder"] / f"chunk_{a:06d}.npz"
    if out.exists():
        return a, 0.0
    t0 = time.time()
    fl = c["flights"][a:a + FCHUNK]  # list of (flight_id, K, L_F, rows of its pieces)
    keys = ("n", "sum2", "dir_num", "dir_cnt")
    acc = {k: [] for k in keys}
    meta = {k: [] for k in ("T", "L", "K", "piece", "flight_id")}
    F = {k: [] for k in ("F_flight_id", "F_K", "F_L", "L_c", "tb_n")}
    tb_s, tb_ang = [], []
    for fid, K, L_F, rows in fl:
        ss = np.random.SeedSequence([c["seed"], int(fid)]).spawn(4)
        theta = flight_route(ss, L_F, K, c["par"], c["psi"], line=c["line"])
        n = len(theta)
        for r in rows.itertuples():
            n_p = max(int(round(r.L / H)), 3)
            i0 = min(int(round(r.f0 * n)), n - 3)
            i1 = min(n, i0 + n_p)
            p = piece_of_route(theta[i0:i1], np.random.default_rng(np.random.SeedSequence([c["seed"], int(fid), 1 + int(r.piece)])), c["clk"])
            rec = piece_record(p, with_tb=False)
            for k in keys:
                acc[k].append(rec[k])
            meta["T"].append(p["T"]), meta["L"].append(p["L"]), meta["K"].append(K), meta["piece"].append(int(r.piece)), meta["flight_id"].append(int(fid))
        x, y = route_points(theta)  # the whole flight with a clock of its own
        arc = H * np.arange(len(x))
        S = clock_path(np.random.default_rng(ss[3]), arc[-1], c["clk"])
        px, py = np.interp(S, arc, x), np.interp(S, arc, y)
        k = tb.coarse(None, px, py)
        s = tb.arc(px[k], py[k])
        ts, ang, _ = tb.turnbacks(px[k], py[k])
        F["F_flight_id"].append(int(fid)), F["F_K"].append(K), F["F_L"].append(arc[-1]), F["L_c"].append(s[-1]), F["tb_n"].append(len(ts))
        tb_s.append(ts), tb_ang.append(ang)
    z = {k: np.array(v) for k, v in acc.items()}
    z.update({k: np.array(v) for k, v in meta.items()})
    z.update({k: np.array(v) for k, v in F.items()})
    z["tb_s"] = np.concatenate(tb_s) if tb_s else np.zeros(0)
    z["tb_ang"] = np.concatenate(tb_ang) if tb_ang else np.zeros(0)
    z["seconds"] = np.float64(time.time() - t0)
    z["maxrss_mb"] = np.float64(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    tmp = c["folder"] / f"tmp_{a:06d}.npz"
    np.savez(tmp, **z)
    tmp.rename(out)
    return a, time.time() - t0


def simulate_v3(pop, model, par, clk, psi, table, seed=SEED, workers=8, root=BIG):
    """Run (or resume) the chunks of (population, model); returns the folder. `par`: effective parameters (None for M1)."""
    blob = json.dumps([model, par, clk["f_m"], clk["v_f"], clk["v_s"], [(clk[r].name, clk[r].p, clk[r].x0) for r in ("fast", "slow")], psi[1].tolist(),
                       len(table), float(table["L"].sum()), seed, SUB_EPS], sort_keys=True, default=str)
    folder = root / f"mc3_{pop}_{model}_n{len(table)}_{hashlib.md5(blob.encode()).hexdigest()[:8]}"
    folder.mkdir(parents=True, exist_ok=True)
    delta_walk(0.0, np.zeros(2), 0.1, 0.1, 1, 3)
    flights = [(int(f), int(g["K"].iloc[0]), float(g["L_F"].iloc[0]), g) for f, g in table.groupby("flight_id", sort=True)]
    _CTX.update(folder=folder, flights=flights, par=par, clk=clk, psi=psi, seed=seed, line=(model == "M1"))
    starts = [a for a in range(0, len(flights), FCHUNK) if not (folder / f"chunk_{a:06d}.npz").exists()]
    t0 = time.time()
    print(f"{pop} {model}: {len(table)} pieces of {len(flights)} flights, {len(starts)} chunks to do in {folder}", flush=True)
    if workers <= 1 or len(starts) <= 1:
        for a in starts:
            do_chunk_v3(a)
    else:
        with mp.get_context("fork").Pool(workers) as pool:
            for _ in pool.imap_unordered(do_chunk_v3, starts):
                pass
    files = sorted(folder.glob("chunk_*.npz"))
    (folder / "PARAMETERS.md").write_text(f"""# {folder.name}

Round 2 (whole flights cut into the real pieces) of kinetic_mc.py, population {pop}, model {model}. {len(table)} pieces of {len(flights)} flights from
out/piece_fractions.parquet, seed {seed}, {len(files)} chunks of {FCHUNK} flights. Parameters: {json.dumps(par, default=str)}.
Clock: f_m {clk['f_m']:.4f}, v_f {clk['v_f']:.3f}, v_s {clk['v_s']:.3f} m/s. Last run: {time.time() - t0:.0f} s wall with {workers} workers.
""")
    return folder


def analyse_v3(folder, pop, model, par):
    files = sorted(folder.glob("chunk_*.npz"))
    zs = [np.load(f) for f in files]
    cat = lambda k: np.concatenate([z[k] for z in zs])
    d = {k: cat(k) for k in ("T", "L", "K", "flight_id", "n", "sum2", "dir_num", "dir_cnt")}
    fl = {"K": cat("F_K"), "L": cat("F_L"), "L_c": cat("L_c"), "tb_n": cat("tb_n"), "tb_s": cat("tb_s")}
    cell = np.unique(d["flight_id"], return_inverse=True)[1].ravel()
    res = {"pop": pop, "model": model, "folder": str(folder), "params": par, "n_pieces": int(len(d["T"])), "n_flights": int(len(fl["K"])),
           "chain": alpha_chain(files, len(d["T"]), cell=cell), "C_pooled": pooled_C(d["dir_num"], d["dir_cnt"], d["L"]),
           "C_cohort": cohorts(d["dir_num"], d["dir_cnt"], d["L"], classes_km=CLASSES_V3, min_pieces=20), "turnbacks": turnback_stats(fl),
           "seconds_sim": float(sum(float(z["seconds"]) for z in zs)), "peak_rss_mb_analysis": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}
    OUT3.mkdir(parents=True, exist_ok=True)
    (OUT3 / f"{pop}_{model}.json").write_text(json.dumps(res))
    return res


def load_clock_v3():
    f3 = json.loads(FITS3.read_text())
    block = f3.get("clock") or json.loads((HERE / "out" / "fits_v2.json").read_text())["clock"]
    return f3, block


def run_v3(pops, models, workers, max_pieces, seed, fits4=FITS4):
    psi = psi_law()
    f3, clock_block = load_clock_v3()
    f4 = json.loads(Path(fits4).read_text()) if "M5" in models else None
    for pop in pops:
        clk = clock_laws(clock_block[pop])
        table = flight_table(pop, max_pieces, seed)
        for model in models:
            t0 = time.time()
            par = None if model == "M1" else effective(find_params(f4 if model == "M5" else f3, pop, model), model)
            folder = simulate_v3(pop, model, par, clk, psi, table, seed, workers)
            res = analyse_v3(folder, pop, model, par)
            print(f"{pop} {model}: {time.time() - t0:.0f} s, turn-backs {res['turnbacks']['all']['per_100km']:.2f}/100 km", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pops", nargs="+", default=list(POPS))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-pieces", type=int, default=MAX_PIECES)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--fits", default=str(FITS))
    p.add_argument("--v3", action="store_true", help="round 2: whole flights cut into pieces, the ladder models (out/mc_v3/)")
    p.add_argument("--fits4", default=str(FITS4), help="M5: the fit with p(L_F)")
    p.add_argument("--models", nargs="+", default=list(MODELS))
    a = p.parse_args()
    if a.v3:
        run_v3(a.pops, a.models, a.workers, a.max_pieces if a.max_pieces != MAX_PIECES else None, a.seed, a.fits4)
        return
    psi = psi_law()
    for pop in a.pops:
        t0 = time.time()
        route, clk_block = load_params(pop, a.fits)
        clk = clock_laws(clk_block)
        pieces = select_pieces(pop, a.max_pieces, a.seed)
        folder = simulate(pop, route, clk, psi, pieces, a.seed, a.workers)
        res = analyse(folder, pop, route, clk)
        print(f"{pop}: done in {time.time() - t0:.0f} s, T mean {res['T_mean_s']:.0f} s, turn-backs {res['turnbacks']['all']['per_100km']:.2f}/100 km", flush=True)


if __name__ == "__main__":
    main()
