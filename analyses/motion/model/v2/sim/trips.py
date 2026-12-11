"""Model v2, step 2c: whole HM trips in time (glides, climbs, searches, landing, clock) and the step-0 turn-home hazard estimator run on them.

Why: the step-0 hazard is a hazard of reaching the farthest point, which is not a stopping time. Two runs from the real starts of all HM flights:
  N  no-homing null: the trip never switches home, landing is clock-driven (k_L(hour) of step 0); the estimator gives the part of the clock effect that the definition alone produces.
  H  a known home switch k_h(hour) (the step-0 1D hazard, used as an input): in mode h the goal term is replaced by a pull to the base (a_h = 1 per km), the trip ends when it enters the 3 km disc
     around the take-off moving inward, or lands. The estimator should return the k_h that was put in.

Simulator (semi-Markov, dt = 10 s, vectorised over trips, one trip per real start): states M (glide, moves v dt along theta; theta by `heading_step`, the step-2a arc-length walker with dl = v dt),
C (climb) and Q (search) (move with the flight wind; at the exit theta += von Mises with the item-5 mean cosine of the stop type and duration), dwells from the empirical pools of HM
(glide, climb, search), landing at rate k_L(solar hour) in every state and forced at h = 20. The clock is h(t) = h0 + t. Positions are kept every 60 s; the person-period / Poisson estimator is that of
`home.home` (nothing re-implemented but the call), with the bins and the reference bin of step 0.

    common/memguard.sh 4 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.sim.trips --stage starts
    common/memguard.sh 4 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.sim.trips --stage inputs
    common/memguard.sh 4 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.sim.trips --stage sim --run N [--n 1000] [--workers 4]
    common/memguard.sh 4 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.sim.trips --stage summary
    common/memguard.sh 3 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.sim.trips --stage figure
"""

import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from analyses.motion.model.v2.heading import axis_field as af
from analyses.motion.model.v2.heading import heading as hd
from analyses.motion.model.v2.heading import inputs as ip
from analyses.motion.model.v2.home import home as hm
from analyses.motion.model.v2.sim import axis_test as at
from analyses.motion.model.v2.sim import guide as gd
from analyses.motion.model.v2.sim import traffic as tr
from analyses.motion.model import numbers as nm

HERE = Path(__file__).parent
OUT = HERE / "out" / "step2c"
CACHE = Path("/Volumes/SSD_DATA/xc-lab/model_v2/sim_trips_HM")  # SSD_DISANTE is full: never write there
STEP0 = HERE.parent / "home" / "out" / "step0" / "step0_home.json"
INPUTS = HERE.parent / "heading" / "out" / "step1b" / "inputs.json"
TERRAIN = "HM"
DT = 10.0  # s, simulation step
REC_EVERY = 6  # positions every 60 s
H_END = 20.0  # solar hour of the end of the soaring day (forced landing)
R0_M = 3000.0  # base disc
A_H = 1.0  # per km, pull to the base in mode h
JUMP_SPREAD = np.radians(30.0)  # turn-back jump: pi + U(-30, 30) deg, as step 2a
KINDS = ("glide", "climb", "search", "break")  # states M, C, Q, B
STOP_EDGES_S = np.array([120.0, 300.0, 600.0])  # stop duration bins of item 5: <2, 2-5, 5-10, >10 min
BATCH = 2000
N_BOOT = 100
SEED = 20261215
G = {}


# ------------------------------------------------------------------------------------------------------------ stage 1: starts
def start_chunk(f):
    """One chunk of the relief80 cache -> CACHE/starts/<name>.npz: per kept HM flight, base (take-off), departure point, heading of the first 500 m, wind, real outcome."""
    name = Path(f).name
    out = CACHE / "starts" / name
    if out.exists():
        return name, 0
    z = np.load(f)
    oc, ot = np.r_[0, np.cumsum(z["n_coarse"])], np.r_[0, np.cumsum(z["n_tb"])]
    cs, cx, cy, ct = (z[k].astype(float) for k in ("cs", "cx", "cy", "ct"))
    tbs = z["tb_s"].astype(float)
    rec = []
    for r in range(len(z["i"])):
        i = G["base"][f] + r
        if G["terr"][i] != TERRAIN or np.isnan(G["s_dep"][i]) or G["cls"][i] < 0:
            continue
        a, b = oc[r], oc[r + 1]
        k = hm.far_index(cx[a:b], cy[a:b])
        t_far, t_end, t_dep = ct[a:b][k], ct[b - 1], G["t_dep"][i]
        if not (cs[a:b][k] > G["s_dep"][i] and t_end > t_dep):
            continue
        if np.isnan(G["utc0"][i]) or np.isnan(G["lon0"][i]):
            continue
        home = G["cls"][i] > 0
        if (t_far if home else t_end) <= t_dep:
            continue
        s_dep = G["s_dep"][i]
        xd, yd = np.interp(t_dep, ct[a:b], cx[a:b]), np.interp(t_dep, ct[a:b], cy[a:b])
        xb, yb = cx[a], cy[a]
        s_end = cs[b - 1]
        p = min(s_dep + 500.0, s_end)
        if p > s_dep + 1.0:
            th0 = np.arctan2(np.interp(p, cs[a:b], cy[a:b]) - yd, np.interp(p, cs[a:b], cx[a:b]) - xd)
        else:
            th0 = np.arctan2(yd - yb, xd - xb)
        wn = G["wind"].get(int(G["fid"][i]))
        wx, wy, ncl = hd.flight_wind(None if wn is None else (wn["w"], wn["n"], wn["wx"], wn["wy"]))
        ntb = int(((tbs[ot[r]:ot[r + 1]] >= s_dep) & (tbs[ot[r]:ot[r + 1]] <= s_end)).sum())
        d_all = np.hypot(cx[a:b] - xb, cy[a:b] - yb)
        rec.append((i, G["fid"][i], xb, yb, xd, yd, th0, wx, wy, ncl, G["cls"][i], t_dep, t_far, t_end, hm.solar_hour(G["utc0"][i], t_dep, G["lon0"][i]),
                    hm.solar_hour(G["utc0"][i], t_end, G["lon0"][i]), hm.solar_hour(G["utc0"][i], t_far, G["lon0"][i]), d_all.max(), ntb, s_end - s_dep))
    tmp = CACHE / "starts" / ("tmp_" + name)
    np.savez(tmp, rec=np.array(rec, float).reshape(-1, len(START_COLS)))
    tmp.rename(out)
    return name, len(rec)


START_COLS = ("row", "flight_id", "xb", "yb", "x0", "y0", "theta0", "wx", "wy", "ncl", "cls_real", "t_dep", "t_far_real", "t_end_real", "h0", "h_end_real", "h_far_real", "dmax_real", "ntb", "L_arc")


def setup_globals():
    hm.setup_globals(0.0)  # the relief80 flights table, departure table, clock and longitude, chunk bases (home.G); nothing written
    fl = rc_flights()
    G["fid"] = fl["flight_id"].to_numpy(np.int64)
    G["terr"] = fl["profile_80"].map({v: k for k, v in hm.TERR.items()}).to_numpy()
    for k in ("s_dep", "t_dep", "cls", "utc0", "lon0", "base"):
        G[k] = hm.G[k]


def rc_flights():
    return hm.rc.load_flights(with_profile90=False)


def run_starts(workers):
    t0 = time.time()
    setup_globals()
    G["wind"] = hd.load_wind()
    (CACHE / "starts").mkdir(parents=True, exist_ok=True)
    todo = [f for f in hm.rc.chunk_files() if not (CACHE / "starts" / Path(f).name).exists()]
    print(len(todo), "chunks to do", flush=True)
    with get_context("fork").Pool(workers) as pool:
        for n, (name, nr) in enumerate(pool.imap_unordered(start_chunk, todo), 1):
            if n % 40 == 0 or n == len(todo):
                print(f"[{n}/{len(todo)}] {name}: {nr} flights; {(time.time() - t0) / 60:.1f} min", flush=True)
    zs = [np.load(CACHE / "starts" / Path(f).name)["rec"] for f in hm.rc.chunk_files()]
    rec = np.vstack(zs)
    cols = dict(zip(START_COLS, rec.T))
    op = cols["cls_real"] == 0
    lam = float(cols["ntb"][op].sum() / (cols["L_arc"][op].sum() / 1e3))
    np.savez(CACHE / "starts.npz", lam_per_km=lam, **cols)
    d0 = np.hypot(cols["x0"] - cols["xb"], cols["y0"] - cols["yb"])
    print(f"{len(rec)} flights; lam (open class, own) {lam:.4f} per km; departure distance from base: median {np.median(d0):.0f} m, 5-95% {np.percentile(d0, [5, 95])}", flush=True)
    (CACHE / "PARAMETERS.md").write_text(
        "# sim_trips_HM (model v2, step 2c)\n\nWritten by `analyses/motion/model/v2/sim/trips.py`. SSD_DISANTE is full, so everything is here.\n\n"
        "- `starts/chunk_<k>.npz`, `starts.npz`: one row per kept HM flight of home step 0 (relief80, terrain high mountains, 3 km departure, with a clock; same status logic as `home.home.chunk`). "
        f"Columns {', '.join(START_COLS)}: row (index in the relief80 flights table), base = take-off (Lambert-93 m), x0 y0 = departure point (first 3 km), theta0 = chord of the first 500 m of arc after the departure, "
        "wx wy ncl = flight mean climb wind (m/s, windows with >= 2 climbs; 0 without), cls_real (0 open, 1 between, 2 returned), t_dep t_far_real t_end_real (s since the first fix), h0 = solar hour of the departure, "
        "h_end_real h_far_real = solar hours of landing and of the farthest point, dmax_real (m from the take-off), ntb and L_arc (turn-backs in the route after the departure, arc m). `lam_per_km` = turn-backs per km of the open-class flights.\n"
        "- `pools.npz`: empirical dwell pools (s) of the glides, climbs and searches of the HM flights after their departure (non-censored); `time_inputs.json` of out/step2c has their summary.\n"
        f"- `runN/`, `runH/`: `batch_<k>.npz` of {BATCH} trips each (resumable): per trip meta and the sparse person-period triplets (trow, tcol, texp, tev_h, tev_l) of the step-0 estimator. dt = {DT:g} s, positions every {DT * REC_EVERY:g} s.\n")


def load_starts(n=None):
    z = np.load(CACHE / "starts.npz")
    st = {k: z[k] for k in z.files if k != "lam_per_km"}
    if n is not None:
        st = {k: v[:n] for k, v in st.items()}
    return st, float(z["lam_per_km"])


# ------------------------------------------------------------------------------------------------------------ stage 2: time inputs
def hourly(labels, rates):
    """Per fine hour bin (24) of the rates of the merged hour bins of step 0 (labels 'a-b')."""
    out = np.full(hm.NH, np.nan)
    for lab, r in zip(labels, rates):
        a, b = lab.split("-")
        out[int(a):int(b)] = np.nan if r is None else r
    assert np.isfinite(out).all()
    return out


def step0_data():
    return json.loads(STEP0.read_text())["terrain"][TERRAIN]


def run_inputs():
    st, lam = load_starts()
    ids = st["flight_id"].astype(np.int64)
    o = np.argsort(ids)
    ids_s, tdep_s = ids[o], st["t_dep"][o]
    p = pd.read_parquet(hd.PHASES, columns=["flight_id", "kind", "duration", "censored", "t_start"])
    pos = np.minimum(np.searchsorted(ids_s, p["flight_id"].to_numpy()), len(ids_s) - 1)
    ok = ids_s[pos] == p["flight_id"].to_numpy()
    p, pos = p[ok], pos[ok]
    p = p[p["t_start"].to_numpy() >= tdep_s[pos]]  # after the departure
    # first-order transition matrix among the 4 kinds (consecutive phases of a flight, all phases after the departure) and the time share of each kind
    ps = p.sort_values(["flight_id", "t_start"])
    kc = pd.Categorical(ps["kind"].astype(str), list(KINDS)).codes
    same = ps["flight_id"].to_numpy()[1:] == ps["flight_id"].to_numpy()[:-1]
    cnt = np.zeros((4, 4))
    np.add.at(cnt, (kc[:-1][same], kc[1:][same]), 1)
    time_share = (ps.groupby("kind", observed=True)["duration"].sum() / ps["duration"].sum()).reindex(list(KINDS)).to_numpy()
    p = p[~p["censored"]]
    kind = p["kind"].astype(str).to_numpy()
    dur = p["duration"].to_numpy(float)
    pools = {k: dur[kind == k] for k in KINDS}
    n_stop = len(pools["climb"]) + len(pools["search"])
    q = len(pools["search"]) / n_stop
    # glide ground speed: arc of the coarse route over the glide phases (the phase clock and the route clock are taken as equal, as heading.load_glide)
    g = p[kind == "glide"]
    csr = hd.Csr(g["flight_id"].to_numpy(np.int64), a=g["t_start"].to_numpy(float), b=(g["t_start"] + g["duration"]).to_numpy(float))
    setup_globals()
    arc_sum = dur_sum = 0.0
    ratios = []
    rows_all = st["row"].astype(np.int64)
    for f in hm.rc.chunk_files():
        z = np.load(f)
        base = G["base"][f]
        lo, hi = np.searchsorted(rows_all, base), np.searchsorted(rows_all, base + len(z["i"]))
        if lo == hi:
            continue
        oc = np.r_[0, np.cumsum(z["n_coarse"])]
        cs, ct = z["cs"].astype(float), z["ct"].astype(float)
        for j in range(lo, hi):
            r = int(rows_all[j] - base)
            gl = csr.get(int(st["flight_id"][j]))
            if gl is None:
                continue
            a, b = oc[r], oc[r + 1]
            arc = np.interp(gl["b"], ct[a:b], cs[a:b]) - np.interp(gl["a"], ct[a:b], cs[a:b])
            d = gl["b"] - gl["a"]
            arc_sum += arc.sum()
            dur_sum += d.sum()
            ratios.append(arc[d >= 60] / d[d >= 60])
    ratios = np.concatenate(ratios)
    v = arc_sum / dur_sum
    # landing and home hazards of step 0, per fine hour
    s0 = step0_data()
    kL = hourly(s0["bins"]["hour"]["labels"], s0["oned_landing"]["hour"]["rate_per_h"])
    kh = hourly(s0["bins"]["hour"]["labels"], s0["oned_home"]["hour"]["rate_per_h"])
    # reset kernel of item 5
    inp = json.loads(INPUTS.read_text())["item5"][TERRAIN]
    labels = ("<2 min", "2-5 min", "5-10 min", ">10 min")
    cosr = np.array([[inp[k][lab]["cos"]["value"] for lab in labels] for k in ("climb", "search")])
    kap = np.vectorize(ip.kappa_from_order)(cosr)
    np.savez(CACHE / "pools.npz", **pools)
    vs = nm.frozen("break_speed.json")["terrains"]["high mountains"]["v_s_mean_air"]["value"]
    q_ = lambda a: [float(x) for x in np.percentile(a, [10, 50, 90])]
    res = {"population": f"{len(ids)} kept HM flights of home step 0; phases after the departure (t_start >= t_dep), non-censored, kind glide / climb / search (break dropped)",
           "pools": {k: {"n": int(len(a)), "mean_s": float(a.mean()), "q10_50_90_s": q_(a)} for k, a in pools.items()},
           "share_search_of_stops": q, "kinds": list(KINDS), "transition_counts": cnt.tolist(), "transition_P": (cnt / cnt.sum(1, keepdims=True)).tolist(),
           "time_share_data_MCQB": time_share.tolist(), "v_break_ms": {"value": float(vs), "source": "break_speed.json, high mountains, v_s_mean_air (mean air speed of breaks); the break also drifts with the flight wind"},
           "break_share_of_phase_time": float(pd.read_parquet(hd.PHASES, columns=["kind", "duration"]).groupby("kind", observed=True)["duration"].sum().pipe(lambda s: s["break"] / s.sum())),
           "v_glide_ms": {"value": float(v), "source": "computed: sum of coarse-route (500 m) arc over the glide phases / sum of glide durations, HM flights after the departure; no frozen HM glide ground speed exists "
                          "(MeanSpeedHM = 6.6 m/s is the whole-flight clock speed)", "glides_ge60s_median_ratio_ms": float(np.median(ratios)), "mean_ratio_ms": float(ratios.mean()), "n_glides_ge60s": int(len(ratios))},
           "kL_per_h_by_hour": kL.tolist(), "kh_per_h_by_hour": kh.tolist(), "h_end": H_END,
           "hour_bins_step0": s0["bins"]["hour"]["labels"], "kL_per_h_merged": s0["oned_landing"]["hour"]["rate_per_h"], "kh_per_h_merged": s0["oned_home"]["hour"]["rate_per_h"],
           "reset_cos_item5": {"stop_bins": labels, "climb": cosr[0].tolist(), "search": cosr[1].tolist(), "kappa_climb": kap[0].tolist(), "kappa_search": kap[1].tolist()},
           "lam_per_km_own": lam}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "time_inputs.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("pools", "transition_P", "time_share_data_MCQB", "v_break_ms", "v_glide_ms")}, indent=1))


# ------------------------------------------------------------------------------------------------------------ the simulator
def lock_of(c, an_bins):
    """A_n per walker from the coherence c by bin (0 where c is NaN)."""
    ok = np.isfinite(c)
    b = np.clip(np.searchsorted(hd.COH_EDGES, np.where(ok, c, 0), side="right") - 1, 0, 3)
    return np.where(ok, np.asarray(an_bins)[b], 0.0)


def heading_step(th, x, y, dl, M, tg, ag, rng, home=None):
    """One heading step of arc length dl (km), as step 2a: d theta = - a_g sin(theta - theta_g) dl - A_n(c) sin 2 (theta - phi(x)) dl + sqrt(2 D dl) xi + turn-back jumps (rate lam per km, pi + U(-30, 30) deg).
    home = (mask, xb, yb): where mask, the goal term is replaced by the pull to the base, - a_h sin(theta - theta_b(x)) dl (process.md section 2, U_h); the axial lock is kept. Swap this function for the version with the crest term."""
    ph, c = M["F"].at(x, y)
    p0 = np.where(np.isfinite(ph), ph, 0.0)
    pull = ag * np.sin(th - tg)
    if home is not None:
        hmask, xb, yb = home
        pull = np.where(hmask, M["a_h"] * np.sin(th - np.arctan2(yb - y, xb - x)), pull)
    n = len(th)
    jump = rng.random(n) < M["lam"] * dl
    ja = np.pi + rng.uniform(-JUMP_SPREAD, JUMP_SPREAD, n)
    return th - pull * dl - lock_of(c, M["A_n"]) * np.sin(2 * (th - p0)) * dl + np.sqrt(2 * M["D"] * dl) * rng.normal(size=n) + np.where(jump, ja, 0.0)


def draw_steps(pool, n, rng, dt=DT):
    """Dwell of n draws from an empirical pool, in steps of dt with stochastic rounding (mean preserved; at least one step), and the dwell in s."""
    d = pool[rng.integers(0, len(pool), n)]
    q = d / dt
    k = np.floor(q) + (rng.random(n) < q - np.floor(q))
    return np.maximum(k, 1).astype(np.int32), d


def simulate(st, M, seed, dt=DT, h_end=H_END, rec=REC_EVERY):
    """All trips of `st` (x0, y0, xb, yb, theta0, wx, wy, tg, a_g, h0) at once. M: dict v, D, lam, A_n, F, a_h, kappa (2 x 4), v_s, P (4 x 4 transition matrix among M, C, Q, B), pools (glide, climb, search, break), kL (24), kh (24 or None for the null).
    Returns dict: t_land (s), outcome (0 landed, 1 reached the base disc, 2 end of the soaring day), t_sw (s, NaN: none), xf, yf, xs, ys (n, samples every `rec` steps, NaN beyond), state_time (s in M, C, Q, B)."""
    rng = np.random.default_rng(seed)
    B = len(st["x0"])
    x, y, th = st["x0"].astype(float).copy(), st["y0"].astype(float).copy(), st["theta0"].astype(float).copy()
    xb, yb, wx, wy, tg, ag, h0 = (np.asarray(st[k], float) for k in ("xb", "yb", "wx", "wy", "tg", "a_g", "h0"))
    s = np.zeros(B, np.int8)
    rem, _ = draw_steps(M["pools"]["glide"], B, rng, dt)
    dur_stop = np.zeros(B)
    mode = np.zeros(B, np.int8)
    dprev = np.zeros(B)
    t_land, t_sw = np.full(B, np.nan), np.full(B, np.nan)
    outcome = np.zeros(B, np.int8)
    xf, yf = np.zeros(B), np.zeros(B)
    nmax = int(np.ceil(max(h_end - h0.min(), 0) * 3600 / dt)) + 2
    ns = nmax // rec + 2
    xs, ys = np.full((B, ns), np.nan, np.float32), np.full((B, ns), np.nan, np.float32)
    state_time = np.zeros(4)
    act = np.arange(B)
    cumP = np.cumsum(M["P"], 1)
    for i in range(nmax):
        if not len(act):
            break
        if i % rec == 0:
            xs[act, i // rec], ys[act, i // rec] = x[act], y[act]
        sa = s[act]
        state_time += np.bincount(sa, minlength=4) * dt
        h1 = np.where(mode[act] == 1)[0]
        if len(h1):
            dprev[act[h1]] = np.hypot(x[act[h1]] - xb[act[h1]], y[act[h1]] - yb[act[h1]])
        hom = M["kh"] is not None
        for state, speed in ((0, M["v"]), (3, M["v_s"])):  # glide at v, break at the break air speed v_s (plus the wind); heading step with dl = speed dt
            mv = act[sa == state]
            if not len(mv):
                continue
            hmask = mode[mv] == 1
            if M.get("corr") is None:
                th[mv] = heading_step(th[mv], x[mv], y[mv], speed * dt / 1e3, M, tg[mv], ag[mv], rng, home=(hmask, xb[mv], yb[mv]) if hom else None)
                x[mv] += speed * dt * np.cos(th[mv]) + (wx[mv] * dt if state == 3 else 0.0)
                y[mv] += speed * dt * np.sin(th[mv]) + (wy[mv] * dt if state == 3 else 0.0)
            else:  # step 2c-ter: guide.heading_step / position_step, form "corridor"; in mode h the goal is the pull to the base (a_h), lock and drift kept
                tgm, agm = tg[mv], ag[mv]
                if hom:
                    tgm = np.where(hmask, np.arctan2(yb[mv] - y[mv], xb[mv] - x[mv]), tgm)
                    agm = np.where(hmask, M["a_h"], agm)
                th[mv] = gd.heading_step(th[mv], x[mv], y[mv], speed * dt / 1e3, {**M["corr"], "tg": tgm, "a_g": agm}, rng)
                dx, dy = gd.position_step(th[mv], x[mv], y[mv], speed * dt / 1e3, M["corr"])
                x[mv] += dx + (wx[mv] * dt if state == 3 else 0.0)
                y[mv] += dy + (wy[mv] * dt if state == 3 else 0.0)
        cq = act[(sa == 1) | (sa == 2)]
        x[cq] += wx[cq] * dt
        y[cq] += wy[cq] * dt
        # end of dwell
        rem[act] -= 1
        done = act[rem[act] <= 0]
        if len(done):
            s0 = s[done]
            stop = (s0 == 1) | (s0 == 2)
            if stop.any():  # leave a climb or a search: reorientation (not after a glide or a break)
                d_s = done[stop]
                b = np.searchsorted(STOP_EDGES_S, dur_stop[d_s], side="right")
                th[d_s] += rng.vonmises(0.0, M["kappa"][s[d_s] - 1, b])
            nxt = np.minimum((rng.random(len(done))[:, None] > cumP[s0]).sum(1), 3)  # next kind from the transition row of the one just left
            s[done] = nxt
            for k, name in enumerate(KINDS):
                idx = done[nxt == k]
                if len(idx):
                    rem[idx], dur_stop[idx] = draw_steps(M["pools"][name], len(idx), rng, dt)
        # end of trip: landing (rate k_L of the hour at the start of the step), end of the day, base disc
        t = (i + 1) * dt
        hs = h0[act] + i * dt / 3600
        kl = M["kL"][np.floor(hs).astype(int) % 24]
        land = rng.random(len(act)) < 1 - np.exp(-kl * dt / 3600)
        forced = hs + dt / 3600 >= h_end
        arrived = np.zeros(len(act), bool)
        if M["kh"] is not None:
            was_h = mode[act] == 1
            if was_h.any():
                dn = np.hypot(x[act[was_h]] - xb[act[was_h]], y[act[was_h]] - yb[act[was_h]])
                arrived[was_h] = (dn < R0_M) & (dn < dprev[act[was_h]])
        end = land | forced | arrived
        out_c = np.where(arrived, 1, np.where(forced & ~land, 2, np.where(land, 0, 2)))
        ie = act[end]
        t_land[ie], outcome[ie], xf[ie], yf[ie] = t, out_c[end], x[ie], y[ie]
        keep = ~end
        act = act[keep]
        if M["kh"] is not None and len(act):  # switch o -> h among the survivors
            sw = (mode[act] == 0) & (rng.random(len(act)) < 1 - np.exp(-M["kh"][np.floor(h0[act] + i * dt / 3600).astype(int) % 24] * dt / 3600))
            mode[act[sw]] = 1
            t_sw[act[sw]] = t
    assert not len(act)
    return {"t_land": t_land, "outcome": outcome, "t_sw": t_sw, "xf": xf, "yf": yf, "xs": xs, "ys": ys, "state_time": state_time}


# ------------------------------------------------------------------------------------------------------------ one trip -> class and person-periods
CLASS_LOW, CLASS_HIGH = 0.2, 0.8


def trip_path(xs_row, ys_row, t_land, xf, yf, xb, yb):
    """(ct, cx, cy) of a trip as the step-0 estimator reads a route: the base first (t = -1 s, so that d is the distance from the take-off, home.person_period reads it from the first point), the samples every 60 s
    from the departure (t = 0) strictly before the landing, and the landing point."""
    K = int(np.ceil(t_land / (DT * REC_EVERY) - 1e-9))
    ct = np.r_[-1.0, DT * REC_EVERY * np.arange(K), t_land]
    return ct, np.r_[xb, xs_row[:K], xf], np.r_[yb, ys_row[:K], yf]


def trip_class(ct, cx, cy):
    """(dmax m, t_far s, chord m, rho, class 0 open / 1 between / 2 returned) of a path whose first point is the take-off: rho = |end - take-off| / dmax, open > 0.8, returned < 0.2 (paper/opening.py)."""
    d = np.hypot(cx - cx[0], cy - cy[0])
    k = hm.far_index(cx, cy)
    dmax, chord = d[k], d[-1]
    rho = min(chord / dmax, 1.0) if dmax > 0 else np.nan
    c = 0 if rho > CLASS_HIGH else (2 if rho < CLASS_LOW else 1)
    return dmax, ct[k], chord, rho, c


def trip_cells(ct, cx, cy, h0):
    """Class and person-period cells of one simulated trip, as home.chunk does for a flight: (meta dict, cols, exposure, events home, events landing) or meta with status 3 (no outward part) and no cells.
    Departure at t = 0, clock h0 + t (home.solar_hour with utc0 = 3600 h0, lon0 = 0)."""
    dmax, t_far, chord, rho, cls = trip_class(ct, cx, cy)
    meta = {"dmax_m": dmax, "t_far": t_far, "chord_m": chord, "rho": rho, "cls": cls}
    home = cls > 0
    t_stop = t_far if home else ct[-1]
    if not (np.isfinite(rho) and t_far > 0 and t_stop > 0):
        return {**meta, "status": 3, "event": 0}, None
    cells = hm.flight_cells(0.0, t_stop, int(home), int(not home), ct, cx, cy, h0 * 3600.0, 0.0)
    return {**meta, "status": 0, "event": int(home)}, cells


META = ("status", "cls", "event", "outcome", "t_land", "t_sw", "dmax_m", "t_far", "chord_m", "rho")


def run_batch(args):
    run, name, b, lo, hi = args
    out = CACHE / f"run{name}" / f"batch_{b:04d}.npz"
    if out.exists():
        return b, 0.0
    t0 = time.time()
    M = G["M"]
    st = {k: v[lo:hi] for k, v in G["starts"].items()}
    seed = SEED + 1000 * (run == "H") + b
    goals = at.flight_goals({"L": np.zeros(hi - lo), "wx": st["wx"], "wy": st["wy"], "ncl": st["ncl"]}, G["p"], G["cls_w"], seed)
    st["tg"], st["a_g"] = goals[0], goals[1]
    Mr = {**M, "kh": G["kh"] if run == "H" else None}
    r = simulate(st, Mr, seed + 7)
    rows, tr, tc, te, th_, tl = [], [], [], [], [], []
    for j in range(hi - lo):
        ct, cx, cy = trip_path(r["xs"][j], r["ys"][j], r["t_land"][j], r["xf"][j], r["yf"][j], st["xb"][j], st["yb"][j])
        meta, cells = trip_cells(ct, cx, cy, st["h0"][j])
        rows.append([meta["status"], meta["cls"], meta["event"], r["outcome"][j], r["t_land"][j], r["t_sw"][j], meta["dmax_m"], meta["t_far"], meta["chord_m"], meta["rho"]])
        if cells is not None:
            u, e, evh, evl = cells
            tr.append(np.full(len(u), lo + j)), tc.append(u), te.append(e), th_.append(evh), tl.append(evl)
    cat = lambda x, dt_: np.concatenate(x).astype(dt_) if x else np.zeros(0, dt_)
    tmp = out.parent / ("tmp_" + out.name)
    np.savez(tmp, lo=lo, meta=np.array(rows, float), state_time=r["state_time"], trow=cat(tr, np.int64), tcol=cat(tc, np.int32), texp=cat(te, np.float32), tev_h=cat(th_, np.float32), tev_l=cat(tl, np.float32))
    tmp.rename(out)
    return b, time.time() - t0


def load_model():
    """Everything the simulator needs, from out/step2c/time_inputs.json, the pools, inputs.json (items 1-3, 5)."""
    ti = json.loads((OUT / "time_inputs.json").read_text())
    z = np.load(CACHE / "pools.npz")
    inp = json.loads(INPUTS.read_text())
    lam = ti["lam_per_km_own"]
    p, cls_w = at.read_params(inp, lam)
    M = {"v": ti["v_glide_ms"]["value"], "D": p["D"], "lam": lam, "A_n": np.array(p["A_n"]), "F": af.AxisField(hd.SIGMAS[hd.MAIN]), "a_h": A_H,
         "kappa": np.array([ti["reset_cos_item5"]["kappa_climb"], ti["reset_cos_item5"]["kappa_search"]]), "v_s": ti["v_break_ms"]["value"], "P": np.array(ti["transition_P"]),
         "pools": {k: z[k].astype(float) for k in KINDS}, "kL": np.array(ti["kL_per_h_by_hour"]), "kh": np.array(ti["kh_per_h_by_hour"])}
    if G.get("corridor"):
        M["corr"] = corridor_params(p)
    return M, p, cls_w


CORR_FILE = HERE / "out" / "step2d" / "corridor.json"
CORR_U0 = 0.4  # the step-2d-bis point (brief of step 2c-ter); the calibrated u0 of corridor.json is 1.31
CORR_SIGMA_KM = 2.0  # traffic field of the odd years, sigma_t = 2 km


def corridor_params(p):
    """P of guide.heading_step / position_step, form "corridor": traffic field sigma_t 2 km (odd years), lock A_T = 1.52 x 2 D kappa_T (corridor.json), u0 = 0.4, g_med of corridor.json, D and lam of the step-2a parameters p."""
    cj = json.loads(CORR_FILE.read_text())["params"]
    return {"form": "corridor", "T": tr.TrafficField(CORR_SIGMA_KM), "A_T": np.array(cj["A_T"]), "u0": CORR_U0, "g_med": cj["g_med_per_m"], "D": p["D"], "lam": p["lam"], "sign": 1.0}


def run_sim(run, n, workers, name=None, kh=None, corridor=False):
    """Simulate run N (no homing) or H (home switch at kh, 24 values per fine hour; default the step-0 1D hazard) into CACHE/run<name> (default: the run letter, + _n<n> for a test with the first n starts)."""
    t0 = time.time()
    st, _ = load_starts(n)
    G["starts"] = st
    G["corridor"] = corridor
    G["M"], G["p"], G["cls_w"] = load_model()
    G["kh"] = G["M"]["kh"] if kh is None else np.asarray(kh, float)
    name = name or (("C" if corridor else "") + run + (f"_n{n}" if n else ""))
    (CACHE / f"run{name}").mkdir(parents=True, exist_ok=True)
    N = len(st["x0"])
    jobs = [(run, name, b, lo, min(lo + BATCH, N)) for b, lo in enumerate(range(0, N, BATCH))]
    print(f"run {name}: {N} trips in {len(jobs)} batches", flush=True)
    with get_context("fork").Pool(workers) as pool:
        for k, (b, sec) in enumerate(pool.imap_unordered(run_batch, jobs), 1):
            if k % 12 == 0 or k == len(jobs):
                print(f"[{k}/{len(jobs)}] {(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------------------------------------------------ the estimator on the simulated trips
def edges_of(f):
    return {"hour": [str(i) for i in range(hm.NH + 1)], "tau": ["%g" % (i * hm.TAU_BIN / 3600) for i in range(hm.NT + 1)], "d": ["0"] + ["%g" % e for e in hm.D_EDGES_KM] + ["inf"]}[f]


def maps_from_labels(bins):
    """Merged-bin map of every fine bin from the labels 'a-b' of step 0 (the same bins for the data and the simulations)."""
    out = {}
    for f in hm.FACTORS:
        e = edges_of(f)
        m = np.full(len(e) - 1, -1)
        for k, lab in enumerate(bins[f]["labels"]):
            a, b = lab.split("-")
            m[e.index(a):e.index(b)] = k
        assert (m >= 0).all() and (np.diff(m) >= 0).all()
        out[f] = m
    return out


class FixedBinning(hm.Binning):
    """home.Binning with given maps instead of maps built from the events (same body, so the design matrix and the reference bins are those of step 0)."""

    def __init__(self, maps):
        self.map = {f: np.asarray(maps[f]) for f in hm.FACTORS}
        self.nb = {f: int(self.map[f].max()) + 1 for f in hm.FACTORS}
        self.ref = {f: self.map[f][hm.REF[f]] for f in hm.FACTORS}
        h, t, d = self.map["hour"][self._fine("hour")], self.map["tau"][self._fine("tau")], self.map["d"][self._fine("d")]
        self.cell = (h * self.nb["tau"] + t) * self.nb["d"] + d
        self.ncell = self.nb["hour"] * self.nb["tau"] * self.nb["d"]
        h_, t_, d_ = np.unravel_index(np.arange(self.ncell), (self.nb["hour"], self.nb["tau"], self.nb["d"]))
        self.idx = {"hour": h_, "tau": t_, "d": d_}
        cols, self.slice = [np.ones(self.ncell)], {}
        n = 1
        for f in hm.FACTORS:
            keep = [k for k in range(self.nb[f]) if k != self.ref[f]]
            cols += [(self.idx[f] == k).astype(float) for k in keep]
            self.slice[f] = np.arange(n, n + len(keep), dtype=int)
            self.slice[f + "_bins"] = np.array(keep, int)
            n += len(keep)
        self.X = np.column_stack(cols)


class SimData:
    """Per-trip sparse matrices (exposure s, events home, events landing) over the fine columns, and plain bootstrap weights over trips (row 0 = the data)."""

    def __init__(self, trow, tcol, texp, tev_h, tev_l, n, n_boot=N_BOOT, seed=SEED):
        mk = lambda v: sp.csr_matrix((v.astype(float), (trow, tcol)), shape=(n, hm.NCOL))
        self.EX, self.EVH, self.EVL = mk(texp), mk(tev_h), mk(tev_l)
        r = np.random.default_rng(seed)
        self.W = np.vstack([np.ones(n, np.int32), r.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.int32)])

    def sums(self, b, mask=None):
        w = self.W[b].astype(float)
        if mask is not None:
            w = w * mask
        return self.EX.T @ w, self.EVH.T @ w, self.EVL.T @ w


def analyse(sd, bn, n_boot=N_BOOT, with_fit=True):
    """The step-0 analysis of one set of simulated trips: 1D hazards by merged bin (home, landing), joint Poisson (hour + tau + d) hazard ratios, drop-one and one-factor shares, with 95% percentile bands of
    a plain bootstrap over trips. Same functions as home.analyse_set (oned, joint_fit, deviance_shares), with fixed bins."""
    x, h, l = sd.sums(0)
    res = {"events_home": float(h.sum()), "events_landing": float(l.sum()), "exposure_h": float(x.sum() / 3600)}
    d1 = {"home": hm.oned(bn, h, x), "landing": hm.oned(bn, l, x)}
    fit0 = hm.joint_fit(bn, h, x) if with_fit else None
    boot = {"d1": {k: {f: [] for f in hm.FACTORS} for k in d1}, "hr": {f: [] for f in hm.FACTORS}, "drop": {f: [] for f in hm.FACTORS}, "only": {f: [] for f in hm.FACTORS}}
    for b in range(1, n_boot + 1):
        xb_, hb, lb = sd.sums(b)
        for k, v in (("home", hb), ("landing", lb)):
            o = hm.oned(bn, v, xb_)
            for f in hm.FACTORS:
                boot["d1"][k][f].append(o[f][2])
        if with_fit:
            fb = hm.joint_fit(bn, hb, xb_)
            dr, on = hm.deviance_shares(fb)
            for f in hm.FACTORS:
                boot["hr"][f].append(np.exp(fb["coef"][f]))
                boot["drop"][f].append(dr[f])
                boot["only"][f].append(on[f])
    expo = {f: hm.oned(bn, h, x)[f][1] for f in hm.FACTORS}
    for k in d1:
        res[f"oned_{k}"] = {f: {"events": d1[k][f][0].tolist(), "exposure_h": (d1[k][f][1] / 3600).tolist(), "rate_per_h": d1[k][f][2].tolist(),
                                "band": hm.band(np.array(boot["d1"][k][f])).tolist()} for f in hm.FACTORS}
    if with_fit:
        dr, on = hm.deviance_shares(fit0)
        hr = {}
        for f in hm.FACTORS:
            v = np.exp(fit0["coef"][f])
            bd = hm.band(np.array(boot["hr"][f]))
            empty = expo[f] <= 0
            v[empty], bd[:, empty] = np.nan, np.nan
            hr[f] = {"value": v.tolist(), "band": bd.tolist(), "ref_bin": int(bn.ref[f])}
        res["joint"] = {"hr": hr, "drop_one_share": {f: {"value": dr[f], "band": hm.band(np.array(boot["drop"][f])).tolist()} for f in hm.FACTORS},
                        "one_factor_share": {f: {"value": on[f], "band": hm.band(np.array(boot["only"][f])).tolist()} for f in hm.FACTORS}, "ll_full_minus_null": fit0["ll_full"] - fit0["ll_null"]}
    return res


def load_run(name, n_trips):
    fs = sorted((CACHE / f"run{name}").glob("batch_*.npz"))
    zs = [np.load(f) for f in fs]
    cat = lambda k: np.concatenate([z[k] for z in zs])
    meta = pd.DataFrame(cat("meta"), columns=META)
    assert len(meta) == n_trips, (len(meta), n_trips)
    return meta, SimData(cat("trow"), cat("tcol"), cat("texp"), cat("tev_h"), cat("tev_l"), n_trips), np.sum([z["state_time"] for z in zs], 0)


def qs(a, q=(10, 25, 50, 75, 90)):
    a = np.asarray(a, float)
    return [float(v) for v in np.nanpercentile(a, q)]


def sanity(st, meta, run_has_home):
    """Real against simulated: landing hour, duration from the departure (h), d_max from the take-off (km); quantiles 10, 25, 50, 75, 90."""
    sim_h = st["h0"] + meta["t_land"].to_numpy() / 3600
    return {"landing_hour": {"real": qs(st["h_end_real"]), "sim": qs(sim_h)},
            "duration_h": {"real": qs((st["t_end_real"] - st["t_dep"]) / 3600), "sim": qs(meta["t_land"].to_numpy() / 3600)},
            "dmax_km": {"real": qs(st["dmax_real"] / 1e3), "sim": qs(meta["dmax_m"].to_numpy() / 1e3)}}


# ------------------------------------------------------------------------------------------------------------ indirect inference of k_h
def update_kh(kh, hr_data, hr_sim, bmap, use, events, target, damp=0.7):
    """One round: k_h (24 values per fine hour, constant inside a merged hour bin) times (HR_data / HR_sim)^damp per merged bin (only bins in `use`), then the global rescale target / events."""
    f = np.ones(len(hr_data))
    f[use] = (np.asarray(hr_data)[use] / np.asarray(hr_sim)[use]) ** damp
    return kh * f[bmap] * (target / events), f


def infer_kh(sim_fn, kh0, hr_data, bmap, use, target, max_updates=5, tol=0.05, ev_tol=0.03, damp=0.7):
    """Rounds of indirect inference. sim_fn(kh, round) -> (hr_sim per merged hour bin, simulated events). Round 0 is the simulation at kh0. A round stops the loop when the max |log HR_sim - log HR_data| over `use`
    is < tol and the events are within ev_tol of the target; else k_h is updated (at most max_updates updates). Returns (rounds, converged); each round dict has kh (the k_h simulated in it)."""
    kh = np.asarray(kh0, float).copy()
    rounds = []
    for r in range(max_updates + 1):
        hr_sim, ev = sim_fn(kh, r)
        mis = float(np.max(np.abs(np.log(np.asarray(hr_sim)[use]) - np.log(np.asarray(hr_data)[use]))))
        rd = {"round": r, "max_log_misfit": mis, "events": float(ev), "event_ratio": float(ev / target), "scale_applied_next": float(target / ev), "hr_sim": [float(v) for v in hr_sim], "kh": kh.tolist()}
        rounds.append(rd)
        if mis < tol and abs(ev / target - 1) < ev_tol:
            return rounds, True
        if r == max_updates:
            break
        kh, f = update_kh(kh, hr_data, hr_sim, bmap, use, ev, target, damp)
        rd["hr_factor_next"] = f.tolist()
    return rounds, False


def run_infer(workers, corridor=False):
    s0 = step0_data()
    st, _ = load_starts()
    n = len(st["x0"])
    ti = json.loads((OUT / "time_inputs.json").read_text())
    bn = FixedBinning(maps_from_labels(s0["bins"]))
    hr_data = np.array(s0["joint"]["hr"]["hour"]["value"])
    ev_bin = np.array(s0["oned_home"]["hour"]["events"])
    use = np.flatnonzero((ev_bin >= 250) & (np.arange(len(ev_bin)) != bn.ref["hour"]))

    import shutil

    pre = "C" if corridor else ""  # corridor run (step 2c-ter): own cache folders, starts from the final k_h of the non-corridor inference, own rounds file
    kh0 = ti["kh_per_h_by_hour"]
    if corridor:
        kh0 = json.loads((OUT / "inference_rounds.json").read_text())["rounds"][-1]["kh"]
    for d in CACHE.glob(f"run{pre}Hinf_r*"):  # a rerun must not pick up the batches of an earlier one
        shutil.rmtree(d)

    def sim_fn(kh, r):
        run_sim("H", None, workers, name=f"{pre}Hinf_r{r}", kh=kh, corridor=corridor)
        _, sd, _ = load_run(f"{pre}Hinf_r{r}", n)
        x, h, l = sd.sums(0)
        fit = hm.joint_fit(bn, h, x)
        print(f"round {r}: events {h.sum():.0f} (data {s0['events_home']:.0f})", flush=True)
        return np.exp(fit["coef"]["hour"]), h.sum()

    rounds, conv = infer_kh(sim_fn, kh0, hr_data, bn.map["hour"], use, s0["events_home"])
    for rd in rounds:
        print(f"round {rd['round']}: max log misfit {rd['max_log_misfit']:.3f}, events/data {rd['event_ratio']:.3f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("inference_rounds_corridor.json" if corridor else "inference_rounds.json")).write_text(json.dumps(hd.tolist({"rounds": rounds, "converged": conv, "final_name": f"{pre}Hinf_r{rounds[-1]['round']}", "bins_used": use.tolist()}), indent=1))


def switch_check(st, meta, kh):
    """Check of the simulator, not of the estimator: the realised switch hazard of run H by solar hour, events = switches at their step hour, exposure = time in mode o (from the departure to the switch or to the end),
    against the input k_h. Per fine hour (24)."""
    sw = meta["t_sw"].to_numpy()
    end = np.where(np.isnan(sw), meta["t_land"].to_numpy(), sw)
    lo, hi = st["h0"], st["h0"] + end / 3600
    hsw = st["h0"] + (sw - DT) / 3600
    expo = np.array([np.clip(np.minimum(hi, b + 1) - np.maximum(lo, b), 0, None).sum() for b in range(hm.NH)])
    ev = np.bincount(np.floor(hsw[~np.isnan(sw)]).astype(int) % hm.NH, minlength=hm.NH)
    return {"events": ev.tolist(), "exposure_h": expo.tolist(), "rate_per_h": np.where(expo > 0, ev / np.maximum(expo, 1e-9), np.nan).tolist(), "input_per_h": list(map(float, kh))}


def summary(n_boot=N_BOOT):
    t0 = time.time()
    s0 = step0_data()
    st, lam = load_starts()
    n = len(st["x0"])
    bn = FixedBinning(maps_from_labels(s0["bins"]))
    for f in hm.FACTORS:
        assert bn.ref[f] == s0["joint"]["hr"][f]["ref_bin"], f
    ti = json.loads((OUT / "time_inputs.json").read_text())
    kept_real = np.ones(n, bool)
    shares = lambda c: {k: float((c == i).mean()) for k, i in (("open", 0), ("between", 1), ("returned", 2))}
    res = {"definition": "Step-0 turn-home hazard estimator (home.home: person-period 10 min, hour 1 h x tau 30 min x d 5 km, joint Poisson hour + tau + d, merged bins and reference bin of step 0) on simulated HM trips. "
                         "Class rho = |end - take-off| / d_max of the path sampled every 60 s (open > 0.8, returned < 0.2); event at the farthest point for between / returned, open censored at landing. "
                         f"Bands 95%, plain bootstrap over trips, {n_boot} draws.",
           "params": {"dt_s": DT, "rec_every_steps": REC_EVERY, "n_trips": n, "h_end": H_END, "r0_m": R0_M, "a_h_per_km": A_H, "lam_per_km": lam, "seed": SEED, "n_boot": n_boot, "v_glide_ms": ti["v_glide_ms"]["value"],
                      "v_break_ms": ti["v_break_ms"]["value"], "transition_P": ti["transition_P"], "kinds": ti["kinds"], "time_share_data_MCQB": ti["time_share_data_MCQB"], "batch": BATCH},
           "bins": {f: {"labels": s0["bins"][f]["labels"], "x": s0["bins"][f]["x"]} for f in hm.FACTORS},
           "data": {"n_flights": s0["n_flights"], "events_home": s0["events_home"], "events_landing": s0["events_landing"], "exposure_h": s0["exposure_h"],
                    "class_shares": shares(st["cls_real"]), "oned_home": {"hour": s0["oned_home"]["hour"]}, "oned_landing": {"hour": s0["oned_landing"]["hour"]}, "joint": s0["joint"]},
           "input_kh": {"hour_bins": s0["bins"]["hour"]["labels"], "per_h_merged": ti["kh_per_h_merged"], "per_h_by_hour": ti["kh_per_h_by_hour"]},
           "input_kL": {"per_h_merged": ti["kL_per_h_merged"], "per_h_by_hour": ti["kL_per_h_by_hour"]}, "runs": {}}
    inf_file = OUT / "inference_rounds.json"
    inf = json.loads(inf_file.read_text()) if inf_file.exists() else None
    todo = [("N", "N", "N", None), ("H", "H", "H", ti["kh_per_h_by_hour"])]
    if inf:
        todo.append(("Hinf", inf["final_name"], "H", inf["rounds"][-1]["kh"]))
    for key, name, run, kh in todo:
        meta, sd, state_time = load_run(name, n)
        kept = meta["status"].to_numpy() == 0
        r = analyse(sd, bn, n_boot)
        r["n_trips"] = n
        r["kept"] = int(kept.sum())
        r["class_shares"] = shares(meta.loc[kept, "cls"].to_numpy())
        r["class_shares_all_trips"] = shares(meta["cls"].to_numpy())
        r["outcome_shares"] = {k: float((meta["outcome"] == i).mean()) for k, i in (("landed", 0), ("reached_base", 1), ("end_of_day", 2))}
        r["switched_share"] = float(meta["t_sw"].notna().mean())
        r["state_time_share_MCQB"] = (state_time / state_time.sum()).tolist()
        r["sanity"] = sanity(st, meta, run == "H")
        if run == "H":
            r["switch_check"] = switch_check(st, meta, kh)
        res["runs"][key] = r
        print(key, f"{time.time() - t0:.0f} s", flush=True)
    if inf:
        bm = bn.map["hour"]
        first = [int(np.flatnonzero(bm == k)[0]) for k in range(bn.nb["hour"])]
        k0 = np.array(ti["kh_per_h_by_hour"])[first]
        kf = np.array(inf["rounds"][-1]["kh"])[first]
        res["inference"] = {"definition": "Indirect inference of k_h (declared: the step-0 hour HR is a target used only to correct an input). kh <- kh * (HR_data / HR_sim)^0.7 per merged hour bin (bins with >= 250 data events, reference bin fixed), "
                                          "then a global rescale by (data events / simulated events); up to 5 updates, stop when max |log HR_sim - log HR_data| < 0.05 and events within 3% of the data.",
                            "rounds": [{k: v for k, v in rd.items() if k != "kh"} for rd in inf["rounds"]], "final_round": inf["rounds"][-1]["round"], "converged": inf["converged"],
                            "kh0_merged": k0.tolist(), "kh_final_merged": kf.tolist(), "ratio_final_over_kh0": (kf / k0).tolist(), "hr_data": s0["joint"]["hr"]["hour"]["value"], "hr_final": res["runs"]["Hinf"]["joint"]["hr"]["hour"]["value"],
                            "events_data": s0["events_home"], "events_final": res["runs"]["Hinf"]["events_home"]}
    OUT.mkdir(parents=True, exist_ok=True)
    old = json.loads((OUT / "trips.json").read_text()) if (OUT / "trips.json").exists() else {}
    if "corridor" in old:  # written by summary_corridor (step 2c-ter), kept
        res["corridor"] = old["corridor"]
    (OUT / "trips.json").write_text(json.dumps(hd.tolist(res), indent=1))
    print("wrote", OUT / "trips.json")


# ------------------------------------------------------------------------------------------------------------ figure
def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle
    from common import palette

    figstyle.apply(8)
    R = json.loads((OUT / "trips.json").read_text())
    f_ = lambda a: np.array([np.nan if v is None else v for v in a], float)
    xh = f_(R["bins"]["hour"]["x"])
    col = {"data": palette.TERRAIN["high"], "N": palette.TERM["topology"], "H": palette.TERM["intermittency"], "input": "#777777"}
    lab = {"data": "data", "N": "N: no homing", "H": "H: known k_h"}
    fig, ax = plt.subplots(1, 4, figsize=(figstyle.TEXT_WIDTH_IN * 1.45, 2.5), gridspec_kw={"width_ratios": [1, 1, 0.9, 0.9]})
    sets = {"data": R["data"], "N": R["runs"]["N"], "H": R["runs"]["H"]}
    for k, d in sets.items():
        j = d["joint"]["hr"]["hour"]
        ax[0].plot(xh, f_(j["value"]), color=col[k], lw=1.3, marker="o", ms=2.5, label=lab[k])
        ax[0].fill_between(xh, f_(j["band"][0]), f_(j["band"][1]), color=col[k], alpha=0.2, lw=0)
    ax[0].set_yscale("log")
    ax[0].axhline(1, color=figstyle.GUIDE, lw=0.6)
    ax[0].set_xlabel("solar hour (h)")
    ax[0].set_ylabel("hazard ratio, joint model")
    ax[0].legend(frameon=False, fontsize=6)
    for k, d in sets.items():
        o = d["oned_home"]["hour"]
        ax[1].plot(xh, f_(o["rate_per_h"]), color=col[k], lw=1.3, marker="o", ms=2.5, label=("1D estimate, " + lab[k]) if k != "data" else "data = input k_h of H")
        ax[1].fill_between(xh, f_(o["band"][0]), f_(o["band"][1]), color=col[k], alpha=0.2, lw=0)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("solar hour (h)")
    ax[1].set_ylabel("turn-home hazard (per h)")
    ax[1].legend(frameon=False, fontsize=5)
    w = 0.26
    for a, key, title in ((ax[2], "drop_one_share", "drop-one share"), (ax[3], "one_factor_share", "one-factor share")):
        for m, (k, d) in enumerate(sets.items()):
            v = np.array([d["joint"][key][f]["value"] for f in hm.FACTORS])
            lo = np.array([d["joint"][key][f]["band"][0] for f in hm.FACTORS])
            hi = np.array([d["joint"][key][f]["band"][1] for f in hm.FACTORS])
            a.bar(np.arange(3) + (m - 1) * w, v, w, yerr=[np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)], color=col[k], error_kw={"lw": 0.7}, label=lab[k])
        a.set_xticks(np.arange(3), list(hm.FACTORS))
        a.set_ylabel(title + " of the deviance")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"c1_home_hazard_sim.{ext}", dpi=150)
    print("figure in", OUT)


def figure_c2():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle
    from common import palette

    figstyle.apply(8)
    R = json.loads((OUT / "trips.json").read_text())
    I = R["inference"]
    f_ = lambda a: np.array([np.nan if v is None else v for v in a], float)
    xh = f_(R["bins"]["hour"]["x"])
    fig, ax = plt.subplots(1, 2, figsize=(figstyle.TEXT_WIDTH_IN, 2.6))
    ax[0].plot(xh, f_(I["kh0_merged"]), color="#777777", ls="--", lw=1.3, marker="o", ms=2.5, label="k_h0 (step-0 1D hazard)")
    ax[0].plot(xh, f_(I["kh_final_merged"]), color=palette.TERM["intermittency"], lw=1.3, marker="o", ms=2.5, label=f"k_h inferred (round {I['final_round']})")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("solar hour (h)")
    ax[0].set_ylabel("home-switch rate k_h (per h)")
    ax[0].legend(frameon=False, fontsize=6)
    d = R["data"]["joint"]["hr"]["hour"]
    s_ = R["runs"]["Hinf"]["joint"]["hr"]["hour"]
    for v, c, lab in ((d, palette.TERRAIN["high"], "data"), (s_, palette.TERM["intermittency"], "sim at inferred k_h")):
        ax[1].plot(xh, f_(v["value"]), color=c, lw=1.3, marker="o", ms=2.5, label=lab)
        ax[1].fill_between(xh, f_(v["band"][0]), f_(v["band"][1]), color=c, alpha=0.2, lw=0)
    ax[1].set_yscale("log")
    ax[1].axhline(1, color=figstyle.GUIDE, lw=0.6)
    ax[1].set_xlabel("solar hour (h)")
    ax[1].set_ylabel("hazard ratio, joint model")
    ax[1].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"c2_kh_inferred.{ext}", dpi=150)


# ------------------------------------------------------------------------------------------------------------ step 2c-ter: robustness to the heading model
def summary_corridor(n_boot=N_BOOT):
    """Add the key "corridor" to trips.json: the null run CN and the inferred run CHinf (heading and position step of guide.py, form corridor; see `corridor_params`), the same tables as the non-corridor runs, and k_h by hour
    against the non-corridor inference."""
    s0 = step0_data()
    st, lam = load_starts()
    n = len(st["x0"])
    bn = FixedBinning(maps_from_labels(s0["bins"]))
    inf = json.loads((OUT / "inference_rounds_corridor.json").read_text())
    inf0 = json.loads((OUT / "inference_rounds.json").read_text())
    shares = lambda c: {k: float((c == i).mean()) for k, i in (("open", 0), ("between", 1), ("returned", 2))}
    p = {"form": "corridor", "traffic_field": f"traffic_axis_HM_odd_s{CORR_SIGMA_KM:g} (sigma_t {CORR_SIGMA_KM:g} km, odd years)", "A_T": json.loads(CORR_FILE.read_text())["params"]["A_T"], "A_T_note": "1.52 x 2 D kappa_T",
         "u0": CORR_U0, "goal_multiplier": 1.0, "g_med_per_m": json.loads(CORR_FILE.read_text())["params"]["g_med_per_m"],
         "note": "heading_step form corridor (as in step 2d-bis; the code treats it as the tilt form with k = 0, lock - A_T sin(theta - t), t the axis branch nearer to theta) and position_step with drift; break state, stops, landing, "
                 "a_h = 1 per km toward the base in mode h (lock and drift kept) as step 2c"}
    res = {"params": p, "runs": {}}
    for key, name, run, kh in (("N", "CN", "N", None), ("Hinf", inf["final_name"], "H", inf["rounds"][-1]["kh"])):
        meta, sd, state_time = load_run(name, n)
        kept = meta["status"].to_numpy() == 0
        r = analyse(sd, bn, n_boot)
        r["n_trips"], r["kept"] = n, int(kept.sum())
        r["class_shares"] = shares(meta.loc[kept, "cls"].to_numpy())
        r["outcome_shares"] = {k: float((meta["outcome"] == i).mean()) for k, i in (("landed", 0), ("reached_base", 1), ("end_of_day", 2))}
        r["switched_share"] = float(meta["t_sw"].notna().mean())
        r["state_time_share_MCQB"] = (state_time / state_time.sum()).tolist()
        r["sanity"] = sanity(st, meta, run == "H")
        if run == "H":
            r["switch_check"] = switch_check(st, meta, kh)
        res["runs"][key] = r
    bm = bn.map["hour"]
    first = [int(np.flatnonzero(bm == k)[0]) for k in range(bn.nb["hour"])]
    k_old, k_new = np.array(inf0["rounds"][-1]["kh"])[first], np.array(inf["rounds"][-1]["kh"])[first]
    res["inference"] = {"rounds": [{k: v for k, v in rd.items() if k != "kh"} for rd in inf["rounds"]], "final_round": inf["rounds"][-1]["round"], "converged": inf["converged"], "start": "kh of round 5 of the non-corridor inference",
                        "kh_noncorridor_merged": k_old.tolist(), "kh_corridor_merged": k_new.tolist(), "ratio_corridor_over_noncorridor": (k_new / k_old).tolist(), "hr_data": s0["joint"]["hr"]["hour"]["value"],
                        "hr_corridor": res["runs"]["Hinf"]["joint"]["hr"]["hour"]["value"], "events_data": s0["events_home"], "events_corridor": res["runs"]["Hinf"]["events_home"]}
    old = json.loads((OUT / "trips.json").read_text())
    old["corridor"] = res
    (OUT / "trips.json").write_text(json.dumps(hd.tolist(old), indent=1))
    print("added corridor to", OUT / "trips.json")


def figure_c3():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle
    from common import palette

    figstyle.apply(8)
    R = json.loads((OUT / "trips.json").read_text())
    C = R["corridor"]
    f_ = lambda a: np.array([np.nan if v is None else v for v in a], float)
    xh = f_(R["bins"]["hour"]["x"])
    fig, ax = plt.subplots(1, 2, figsize=(figstyle.TEXT_WIDTH_IN, 2.6))
    I, I0 = C["inference"], R["inference"]
    ax[0].plot(xh, f_(I0["kh_final_merged"]), color=palette.TERM["intermittency"], lw=1.3, marker="o", ms=2.5, label="k_h, step-2a heading")
    ax[0].plot(xh, f_(I["kh_corridor_merged"]), color=palette.TERM["topology"], lw=1.3, marker="o", ms=2.5, label="k_h, corridor heading")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("solar hour (h)")
    ax[0].set_ylabel("home-switch rate k_h (per h)")
    ax[0].legend(frameon=False, fontsize=6)
    for v, c, lab in ((R["data"]["joint"]["hr"]["hour"], palette.TERRAIN["high"], "data"), (R["runs"]["Hinf"]["joint"]["hr"]["hour"], palette.TERM["intermittency"], "sim, step-2a heading"),
                      (C["runs"]["Hinf"]["joint"]["hr"]["hour"], palette.TERM["topology"], "sim, corridor heading")):
        ax[1].plot(xh, f_(v["value"]), color=c, lw=1.3, marker="o", ms=2.5, label=lab)
        ax[1].fill_between(xh, f_(v["band"][0]), f_(v["band"][1]), color=c, alpha=0.15, lw=0)
    ax[1].set_yscale("log")
    ax[1].axhline(1, color=figstyle.GUIDE, lw=0.6)
    ax[1].set_xlabel("solar hour (h)")
    ax[1].set_ylabel("hazard ratio, joint model")
    ax[1].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"c3_corridor.{ext}", dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("starts", "inputs", "sim", "infer", "summary", "figure", "corridor", "figure_c3"), required=True)
    ap.add_argument("--corridor", action="store_true", help="sim / infer: heading and position step of guide.py, form corridor (step 2c-ter); runs in CC<run>, C Hinf_r<k>")
    ap.add_argument("--run", choices=("N", "H"), default="N")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n", type=int, default=None, help="sim: first n starts only (output in run<R>_n<n>)")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    if a.stage == "starts":
        run_starts(a.workers)
    elif a.stage == "inputs":
        run_inputs()
    elif a.stage == "sim":
        run_sim(a.run, a.n, a.workers, corridor=a.corridor)
    elif a.stage == "infer":
        run_infer(a.workers, a.corridor)
    elif a.stage == "summary":
        summary(a.boot)
    elif a.stage == "corridor":
        summary_corridor(a.boot)
    elif a.stage == "figure_c3":
        figure_c3()
    else:
        figure()
        if "inference" in json.loads((OUT / "trips.json").read_text()):
            figure_c2()


if __name__ == "__main__":
    main()
