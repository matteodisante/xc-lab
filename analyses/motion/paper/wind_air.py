"""Air-frame version of the paper's route (referee points: the air-frame C(u) of wind_terrain.py used the glides only, and turn-backs were not detected in the air frame).

The route of the headline is the coarse route of the cleaned fixes (Lagrangian coarse graining, 500 m, `unified/turnbacks.coarse`; glides and the chords of the climbs and breaks),
cut at the departure (first exit beyond 3 km from the take-off; ground-frame time t_dep of `departure_3km.parquet`). Here the same pipeline runs twice per flight, on the
ground route and on the air route: every fix minus the cumulative wind displacement D(t) = sum of W(window) * dt (the wind of the 60 min window of climb drift of
`wind_climb60_win60`, window k = floor((t + shift) / 3600), t = seconds since the first cleaned fix, shift = clock of that fix in the file; a window without a wind estimate takes the
flight's mean wind vector). On each route: the turn-back detector of the headline (3 km chords, >= 120 deg, merge within 3 km) run on the whole route, those at or after t_dep counted;
C(u) tangent sums of the cut route (500 m resampling, lags 2, 5, 10, 20, 30 km); route length after departure.

Stage `calibrated` (2026-12-10): the same air route of the open flights of 40-80 km after departure with the wind multiplied by k* of the flight's terrain (the glide-airspeed
calibration of deciding_wind_calibration.json: LL 1.099, LM 1.057, HM 0.899), cache AIR_CAL/<k*>/chunk_<a>.parquet with n_after_c and L_after_c; `analysis` adds it as the key "calibrated".
Stage `calibrated_f` (speed-to-fly sensitivity, F_SPEED = 0.1 ... 0.5): the same with the scale k* (1 + f) per terrain; `analysis` adds the keys calibrated_f0.1 ... to calibrated/rate and calibrated/ratios.

Stage `build`: cache AIR_ROUTE = relief80_extra/wind_airframe_route_dep3km/chunk_<a>.parquet (one row per flight of the cohort: open or returned, with departure and a wind estimate;
resumable; <a> = first row group of the chunk of `unified/run_turnbacks`). Stage `controls`: cache AIR_CTRL (null: wind of the same speed, random direction per flight; noisy: real wind + N(0, 1 m/s) per window) for the open 40-80 km flights; `analysis` adds them to the JSON under
`controls`. Stage `analysis`: out/relief80_wind_air.json. Stage `figure`: figures/wind_terrain.{pdf,png} (wind_terrain.figure).

    common/memguard.sh 1.2 uv run python -m analyses.motion.paper.wind_air --stage build --workers 2
    common/memguard.sh 2 uv run python -m analyses.motion.paper.wind_air --stage analysis
"""

import argparse
import glob
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.paper import extra_features as ef
from analyses.motion.paper import wind_terrain as wt
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import turnbacks as tb

HERE = Path(__file__).parent
AIR_ROUTE = wt.EXTRA / "wind_airframe_route_dep3km"
OUT = fz.out("relief80_wind_air.json")
U_KM = (2, 5, 10, 20, 30)
FRAMES = ("g", "a")  # ground, air
COHORT_KM = {"40-80km": (40e3, 80e3), "all": (0.0, np.inf)}  # of the route after departure, ground frame
TERRAINS = ("LL", "LM", "HM")
N_BOOT = fz.nboot(200)
SUPPORT = wt.SUPPORT
MIN_FLIGHTS = wt.MIN_FLIGHTS
WINDOW_S = wt.WINDOW_S


# ------------------------------------------------------------------------------------------------------------ 1. one flight
def air_positions(t, x, y, wins, fallback, shift):
    """Positions (x, y) of the fixes with the cumulative wind displacement removed. t: seconds since the first cleaned fix; wins {window: (wx, wy)}; the step j (from fix j to
    j + 1) takes the wind of the window floor((t_j + shift) / 3600), or `fallback`."""
    t, x, y = np.asarray(t, float), np.asarray(x, float), np.asarray(y, float)
    k = np.floor((t[:-1] + shift) / WINDOW_S).astype(int)
    uk = np.unique(k)
    table = {int(j): np.asarray(wins.get(int(j), fallback), float) for j in uk}
    W = np.stack([table[int(j)] for j in k]) if len(k) else np.zeros((0, 2))
    dt = np.diff(t)
    D = np.vstack([np.zeros((1, 2)), np.cumsum(W * dt[:, None], axis=0)])
    return x - D[:, 0], y - D[:, 1]


NOISE_MS = 1.0  # sd per component of the noise added to the wind of every window in the noisy-wind control (a window mean of >= 2 climbs of sd 1.4 m/s is good to ~1 m/s)


def control_winds(kind, wins, fallback, shift, t_end, seed):
    """(windows, fallback) of a control frame. kind "null": every wind vector (windows and fallback) turned by one random angle of the flight (same speeds, random direction);
    kind "noisy": the real wind of every window of the flight (the fallback where it has no estimate) plus N(0, NOISE_MS) per component, one draw per window."""
    if kind == "null":
        a = np.random.default_rng(seed).uniform(0, 2 * np.pi)
        R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        return {k: tuple(np.asarray(v, float) @ R) for k, v in wins.items()}, tuple(np.asarray(fallback, float) @ R)
    rng = np.random.default_rng(seed + 1)
    ks = range(int(np.floor(shift / WINDOW_S)), int(np.floor((t_end + shift) / WINDOW_S)) + 1)
    return {k: tuple(np.asarray(wins.get(k, fallback), float) + rng.normal(0.0, NOISE_MS, 2)) for k in ks}, tuple(fallback)


def route_numbers(t, x, y, t_dep, with_c=True):
    """Headline numbers of a route (fix times t since the first fix, positions x, y) cut at the time t_dep: dict n_after (turn-backs at or after t_dep, detected on the whole route),
    n_tot, L_after (m, coarse route after t_dep), L_tot, cn_<u>, cc_<u> (tangent sums of the cut route at the lags U_KM)."""
    k = tb.coarse(t, x, y)
    px, py, pt = np.asarray(x, float)[k], np.asarray(y, float)[k], np.asarray(t, float)[k]
    s = tb.arc(px, py)
    _, _, idx = tb.turnbacks(px, py)
    out = {"n_tot": float(len(idx)), "n_after": float((pt[idx] >= t_dep).sum()), "L_tot": float(s[-1])}
    i = int(np.searchsorted(pt, t_dep, side="right"))
    cn, cc = np.zeros(len(U_KM)), np.zeros(len(U_KM))
    if i >= len(pt) or t_dep < pt[0]:
        out["L_after"] = 0.0
    else:
        f = (t_dep - pt[i - 1]) / (pt[i] - pt[i - 1]) if i > 0 and pt[i] > pt[i - 1] else 0.0
        x0, y0 = (px[i - 1] + f * (px[i] - px[i - 1]), py[i - 1] + f * (py[i] - py[i - 1])) if i > 0 else (px[0], py[0])
        cx, cy = np.r_[x0, px[i:]] - x0, np.r_[y0, py[i:]] - y0
        out["L_after"] = float(s[-1] - (s[i - 1] + f * (s[i] - s[i - 1]) if i > 0 else 0.0))
        if with_c and len(cx) >= 2 and out["L_after"] >= 2 * ef.H_M:
            cn, cc = ef.tangent_sums(cx, cy, ks=[int(u * 1e3 // ef.H_M) for u in U_KM])
    if with_c:
        for u, a, b in zip(U_KM, cn, cc):
            out[f"cn_{u}"], out[f"cc_{u}"] = float(a), float(b)
    return out


def flight_row(t, x, y, wins, fallback, shift, t_dep):
    """One row of the cache: flight numbers in the ground frame (suffix _g) and in the air frame (_a)."""
    t = np.asarray(t, float) - t[0]
    xa, ya = air_positions(t, x, y, wins, fallback, shift)
    row = {}
    for f, (px, py) in (("g", (x, y)), ("a", (xa, ya))):
        for k, v in route_numbers(t, px, py, t_dep).items():
            row[f"{k}_{f}"] = v
    return row


def control_row(t, x, y, wins, fallback, shift, t_dep, seed):
    """Row of the control cache: the numbers of the null (suffix _n) and noisy-wind (_p) air routes of one flight."""
    t = np.asarray(t, float) - t[0]
    row = {}
    for f, kind in (("n", "null"), ("p", "noisy")):
        w2, fb2 = control_winds(kind, wins, fallback, shift, t[-1], seed)
        xa, ya = air_positions(t, x, y, w2, fb2, shift)
        for k, v in route_numbers(t, xa, ya, t_dep).items():
            row[f"{k}_{f}"] = v
    return row


# ------------------------------------------------------------------------------------------------------------ 2. the cache
G = {}  # filled before the Pool forks: ids, shift, t_dep, fallback, winds


def cohort_table(t, w, wind):
    """Flights of the cohort (open or returned, with departure and a wind estimate): DataFrame flight_id, shift, t_dep; and the dicts of windows and fallbacks."""
    ls = [pd.read_parquet(wt.CACHE_WIND / f, columns=["flight_id", "shift"]) for f in ("sample.parquet", "sample_rest.parquet", "sample_rest2.parquet") if (wt.CACHE_WIND / f).exists()]
    sh = pd.concat(ls).drop_duplicates("flight_id").set_index("flight_id")["shift"]
    m = (t["wcls"].to_numpy() >= 0) & t["cls"].isin(["open", "returned"]).to_numpy() & t["t_dep"].notna().to_numpy()
    c = t.loc[m, ["flight_id", "t_dep"]].copy()
    c["shift"] = sh.reindex(c["flight_id"].to_numpy()).to_numpy(float)
    assert c["shift"].notna().all()
    wv = wt.window_vectors(w[w["flight_id"].isin(set(c["flight_id"]))])
    fb = {int(f): (float(r.wx), float(r.wy)) for f, r in wind.loc[c["flight_id"].to_numpy()].iterrows()}
    return c.reset_index(drop=True), wv, fb


def chunk(a):
    """One chunk (first row group a) of the cohort, skipped if done: chunk_<a>.parquet."""
    from analyses.motion.decomposition import cleaned as cl
    from analyses.motion.unified import run_turnbacks as rt
    out = AIR_ROUTE / f"chunk_{a:05d}.parquet"
    if out.exists():
        return a, 0
    rows = []
    for item in cl.stream(rt.DISCIPLINE, G["ids"], a, a + rt.CHUNK):
        fid = int(item["flight"])
        rows.append(dict(flight_id=fid, **flight_row(item["t"], item["E"], item["N"], G["wins"].get(fid, {}), G["fb"][fid], G["shift"][fid], G["t_dep"][fid])))
    df = pd.DataFrame(rows)
    tmp = AIR_ROUTE / f"tmp_{a:05d}.parquet"
    df.to_parquet(tmp)
    tmp.rename(out)
    return a, len(df)


def write_parameters(n):
    (AIR_ROUTE / "PARAMETERS.md").write_text(
        "# wind_airframe_route_dep3km\n\nWritten by `analyses/motion/paper/wind_air.py --stage build` (2026-12-10). One row per flight of the cohort "
        f"({n} flights: rho class open or returned, a departure (3 km), a climb-wind estimate in `../wind_climb60_win60`), chunks = the chunks of `unified/run_turnbacks` (chunk_<first row group>.parquet).\n\n"
        "- route: coarse route (500 m Lagrangian) of the cleaned fixes (`decomposition/cleaned.stream`), ground = as flown, air = every fix minus the cumulative wind displacement "
        "(wind of the 60 min window floor((t + shift) / 3600) x dt; no estimate: the flight's mean vector).\n"
        "- columns, suffix _g (ground) / _a (air): n_after (turn-backs of the headline detector, 3 km chords, >= 120 deg, merge 3 km, run on the whole route, counted at or after the "
        "ground departure time), n_tot, L_after (m, route after departure), L_tot, cn_<u> / cc_<u> (sums and pair counts of the tangents of the cut route resampled every 500 m, lags u = 2, 5, 10, 20, 30 km).\n")


def run_build(workers, limit=None):
    from analyses.motion.decomposition import cleaned as cl
    from analyses.motion.unified import run_turnbacks as rt
    w = wt.read_windows()
    wind = wt.flight_wind(w)
    t = wt.load_table(wind)
    c, wv, fb = cohort_table(t, w, wind)
    G.update(ids={str(f) for f in c["flight_id"]}, wins=wv, fb=fb, shift=dict(zip(c["flight_id"].astype(int), c["shift"])), t_dep=dict(zip(c["flight_id"].astype(int), c["t_dep"])))
    AIR_ROUTE.mkdir(parents=True, exist_ok=True)
    write_parameters(len(c))
    starts = list(range(0, cl.n_row_groups(rt.DISCIPLINE), rt.CHUNK))
    todo = [a for a in starts if not (AIR_ROUTE / f"chunk_{a:05d}.parquet").exists()]
    todo = todo[:limit] if limit else todo
    print(len(c), "flights;", len(starts), "chunks,", len(todo), "to do", flush=True)
    t0 = time.time()
    if workers <= 1:
        for n, a in enumerate(todo, 1):
            print(f"[{n}/{len(todo)}] chunk {a}: {chunk(a)[1]} flights {(time.time() - t0) / 60:.1f} min", flush=True)
    else:
        with get_context("fork").Pool(workers) as pool:
            for n, (a, nf) in enumerate(pool.imap_unordered(chunk, todo), 1):
                print(f"[{n}/{len(todo)}] chunk {a}: {nf} flights {(time.time() - t0) / 60:.1f} min", flush=True)


AIR_CTRL = wt.EXTRA / "wind_airframe_route_dep3km_controls"
AIR_CAL = wt.EXTRA / "wind_airframe_route_dep3km_calibrated"
CAL_JSON = "deciding_wind_calibration.json"
F_SPEED = (0.1, 0.2, 0.3, 0.4, 0.5)  # speed-to-fly bias scenarios: the true wind scale is k* (1 + f) per terrain (the bias can only raise it; deciding_wind_calibration.speed_to_fly_f gives f = 0.52 at a climb of 1 m/s,
# 0.47 at 0.5, 0.39 at 1.5, 0.05 at 2 m/s, as an ADDITIVE shift of the scale, k_true = k* + f; here the relative form k* (1 + f), which differs by a factor k* of 0.9-1.1)


def f_tag(f):
    """Key of the speed-to-fly scenario f in the "calibrated" block: calibrated_f0.1."""
    return f"calibrated_f{f:g}"


def control_chunk(a):
    """One chunk of the control cohort, skipped if done: chunk_<a>.parquet with the null and noisy-wind numbers."""
    from analyses.motion.decomposition import cleaned as cl
    from analyses.motion.unified import run_turnbacks as rt
    out = AIR_CTRL / f"chunk_{a:05d}.parquet"
    if out.exists():
        return a, 0
    rows = []
    for item in cl.stream(rt.DISCIPLINE, G["ids"], a, a + rt.CHUNK):
        fid = int(item["flight"])
        rows.append(dict(flight_id=fid, **control_row(item["t"], item["E"], item["N"], G["wins"].get(fid, {}), G["fb"][fid], G["shift"][fid], G["t_dep"][fid], fid)))
    df = pd.DataFrame(rows)
    tmp = AIR_CTRL / f"tmp_{a:05d}.parquet"
    df.to_parquet(tmp)
    tmp.rename(out)
    return a, len(df)


def run_controls(workers, limit=None):
    """Resumable control run on the flights of the main cohort that are open (rho > 0.8) and 40-80 km after departure (ground), needs the main cache."""
    from analyses.motion.decomposition import cleaned as cl
    from analyses.motion.unified import run_turnbacks as rt
    w = wt.read_windows()
    wind = wt.flight_wind(w)
    t = wt.load_table(wind)
    c, wv, fb = cohort_table(t, w, wind)
    air = read_air()
    lo, hi = COHORT_KM["40-80km"]
    keep = air.loc[(air["L_after_g"] >= lo) & (air["L_after_g"] < hi), "flight_id"]
    keep = set(keep) & set(t.loc[t["cls"] == "open", "flight_id"])
    c = c[c["flight_id"].isin(keep)].reset_index(drop=True)
    G.update(ids={str(f) for f in c["flight_id"]}, wins=wv, fb=fb, shift=dict(zip(c["flight_id"].astype(int), c["shift"])), t_dep=dict(zip(c["flight_id"].astype(int), c["t_dep"])))
    AIR_CTRL.mkdir(parents=True, exist_ok=True)
    (AIR_CTRL / "PARAMETERS.md").write_text(
        "# wind_airframe_route_dep3km_controls\n\nWritten by `analyses/motion/paper/wind_air.py --stage controls` (2026-12-10). Controls of the air frame of `../wind_airframe_route_dep3km`, same route, "
        f"departure cut and detector, on the {len(c)} flights that are open (rho > 0.8) and 40-80 km after departure (ground).\n\n"
        "- suffix _n (null): every wind vector of the flight (windows and fallback) turned by one random angle, seed = flight_id: same speeds, random direction.\n"
        f"- suffix _p (noisy): the real wind of every window of the flight plus N(0, {NOISE_MS:g} m/s) per component, one draw per window, seed = flight_id + 1.\n"
        "- columns as the main cache (n_after, n_tot, L_after, L_tot, cn_<u>, cc_<u>).\n")
    starts = list(range(0, cl.n_row_groups(rt.DISCIPLINE), rt.CHUNK))
    todo = [a for a in starts if not (AIR_CTRL / f"chunk_{a:05d}.parquet").exists()]
    todo = todo[:limit] if limit else todo
    print(len(c), "flights;", len(todo), "chunks to do", flush=True)
    t0 = time.time()
    if workers <= 1:
        for n, a in enumerate(todo, 1):
            print(f"[{n}/{len(todo)}] chunk {a}: {control_chunk(a)[1]} flights {(time.time() - t0) / 60:.1f} min", flush=True)
    else:
        with get_context("fork").Pool(workers) as pool:
            for n, (a, nf) in enumerate(pool.imap_unordered(control_chunk, todo), 1):
                print(f"[{n}/{len(todo)}] chunk {a}: {nf} flights {(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------------------------------------------------ 2b. the calibrated air frame
def calibrated_k(path=None, f=0.0):
    """{terrain: k* (1 + f)} of cohort A (open, 40-80 km, all wind classes) of deciding_wind_calibration.json (the point values; the bootstrap does not move them). f = 0 is the calibrated
    scale; f > 0 the speed-to-fly scenario (pilots fly faster into a headwind, which can only bias the calibrated scale DOWN, so the true scale is k* (1 + f))."""
    j = json.loads((path or fz.PAPER_OUT / "freeze" / CAL_JSON).read_text())["cells"]["A_open_40-80km"]
    return {tt: float(j[tt]["all"]["k_star"]["value"]) * (1.0 + f) for tt in TERRAINS}


def cal_dir(k):
    """The cache folder of a set of scales (named by the rounded scales)."""
    return AIR_CAL / "_".join(f"{tt}{k[tt]:.4f}" for tt in TERRAINS)


def calibrated_row(t, x, y, wins, fallback, shift, t_dep, scale):
    """Turn-backs at or after t_dep (n_after_c) and route length after t_dep (L_after_c) of the air route with every wind (windows and fallback) multiplied by `scale`: the headline
    detector as `route_numbers`, without the C(u) sums."""
    t = np.asarray(t, float) - t[0]
    w2 = {k: (v[0] * scale, v[1] * scale) for k, v in wins.items()}
    xa, ya = air_positions(t, x, y, w2, (fallback[0] * scale, fallback[1] * scale), shift)
    r = route_numbers(t, xa, ya, t_dep, with_c=False)
    return {"n_after_c": r["n_after"], "L_after_c": r["L_after"]}


def cal_cohort(t, w, wind, k):
    """(DataFrame flight_id, shift, t_dep, scale of the cohort A: open flights of 40-80 km after departure with a wind estimate, in a terrain; windows; fallbacks)."""
    c, wv, fb = cohort_table(t, w, wind)
    air = read_air()
    c = c[c["flight_id"].isin(t.loc[t["cls"] == "open", "flight_id"])]
    lo, hi = COHORT_KM["40-80km"]
    L = air.set_index("flight_id")["L_after_g"].reindex(c["flight_id"].to_numpy()).to_numpy()
    c = c[(L >= lo) & (L < hi)].reset_index(drop=True)
    tm = wt.terrain_masks(t)
    pos = pd.Series(np.arange(len(t)), index=t["flight_id"].to_numpy()).reindex(c["flight_id"].to_numpy()).to_numpy().astype(int)
    scale = np.full(len(c), np.nan)
    for tt in TERRAINS:
        scale[tm[tt][pos]] = k[tt]
    c["scale"] = scale
    return c[np.isfinite(scale)].reset_index(drop=True), wv, fb


def cal_chunk(job):
    """One chunk (first row group a) of the calibrated cache of the folder `d`, skipped if done."""
    from analyses.motion.decomposition import cleaned as cl
    from analyses.motion.unified import run_turnbacks as rt
    a, d = job
    out = d / f"chunk_{a:05d}.parquet"
    if out.exists():
        return a, 0
    rows = []
    for item in cl.stream(rt.DISCIPLINE, G["ids"], a, a + rt.CHUNK):
        fid = int(item["flight"])
        rows.append(dict(flight_id=fid, **calibrated_row(item["t"], item["E"], item["N"], G["wins"].get(fid, {}), G["fb"][fid], G["shift"][fid], G["t_dep"][fid], G["scale"][fid])))
    df = pd.DataFrame(rows)
    tmp = d / f"tmp_{a:05d}.parquet"
    df.to_parquet(tmp)
    tmp.rename(out)
    return a, len(df)


def cal_starts():
    from analyses.motion.decomposition import cleaned as cl
    from analyses.motion.unified import run_turnbacks as rt
    return list(range(0, cl.n_row_groups(rt.DISCIPLINE), rt.CHUNK))


def run_calibrated(workers, limit=None, f=0.0):
    """Resumable build of the calibrated air-frame cache (needs the main cache, for the 40-80 km cohort, and deciding_wind_calibration.json). f = the speed-to-fly scenario (scale k* (1 + f))."""
    k = calibrated_k(f=f)
    w = wt.read_windows()
    wind = wt.flight_wind(w)
    t = wt.load_table(wind)
    c, wv, fb = cal_cohort(t, w, wind, k)
    G.update(ids={str(f) for f in c["flight_id"]}, wins=wv, fb=fb, shift=dict(zip(c["flight_id"].astype(int), c["shift"])), t_dep=dict(zip(c["flight_id"].astype(int), c["t_dep"])),
             scale=dict(zip(c["flight_id"].astype(int), c["scale"])))
    d = cal_dir(k)
    d.mkdir(parents=True, exist_ok=True)
    (d / "PARAMETERS.md").write_text(
        "# wind_airframe_route_dep3km_calibrated\n\nWritten by `analyses/motion/paper/wind_air.py --stage calibrated` (2026-12-10). The air route of the "
        f"{len(c)} open flights of 40-80 km after departure (ground) with a wind estimate, with the wind (windows and fallback) multiplied by k* of the flight's terrain "
        f"({', '.join(f'{tt} {k[tt]:.4f}' for tt in TERRAINS)}; k* (1 + f) with f = {f:g}, k* = point value of cohort A, all wind classes, in out/freeze/{CAL_JSON}).\n\n"
        "- columns: n_after_c (turn-backs of the headline detector, 3 km chords, >= 120 deg, merge 3 km, run on the whole route, counted at or after the ground departure time), "
        "L_after_c (m of the coarse route after departure). Route and detector as `../wind_airframe_route_dep3km`.\n")
    starts = cal_starts()
    todo = [a for a in starts if not (d / f"chunk_{a:05d}.parquet").exists()]
    todo = todo[:limit] if limit else todo
    print(len(c), "flights;", len(starts), "chunks,", len(todo), "to do", flush=True)
    t0 = time.time()
    jobs = [(a, d) for a in todo]
    if workers <= 1:
        for n, j in enumerate(jobs, 1):
            print(f"[{n}/{len(jobs)}] chunk {j[0]}: {cal_chunk(j)[1]} flights {(time.time() - t0) / 60:.1f} min", flush=True)
    else:
        with get_context("fork").Pool(workers) as pool:
            for n, (a, nf) in enumerate(pool.imap_unordered(cal_chunk, jobs), 1):
                print(f"[{n}/{len(jobs)}] chunk {a}: {nf} flights {(time.time() - t0) / 60:.1f} min", flush=True)


def read_calibrated(k):
    d = cal_dir(k)
    missing = [a for a in cal_starts() if not (d / f"chunk_{a:05d}.parquet").exists()]
    if missing:
        raise RuntimeError(f"calibrated air-frame cache incomplete ({len(missing)} chunks missing in {d}): run wind_air --stage calibrated")
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(d / "chunk_*.parquet")))], ignore_index=True)


def calibrated_json(t, air, cal, k, n_boot=N_BOOT, extra=None):
    """Open turn-back rate in the air per terrain with the wind scaled by k* of the terrain ("calibrated") against the nominal wind (same flights, "nominal"): rate per 100 km of the air
    route after departure, covered (all wind classes) and per class; HM/LL and LM/LL ratios, covered and standardised at the wind classes of HM (`standardised`). Cohort A (open, 40-80 km
    after departure, wind estimate), same draws as the other cells (rc.TwoWay, same seed).
    `extra` = {f: (cache, scales)} adds the speed-to-fly scenarios (wind scale k* (1 + f) per terrain, caches built by `run_calibrated(f=f)`) as the keys calibrated_f<f> of "rate" and "ratios"
    and the scales as "speed_to_fly_scales"."""
    m = air[["flight_id", "L_after_g", "n_after_a", "L_after_a"]].merge(cal, on="flight_id", how="inner")
    for f, (cf, _) in (extra or {}).items():
        m = m.merge(cf.rename(columns={"n_after_c": f"n_after_{f_tag(f)}", "L_after_c": f"L_after_{f_tag(f)}"}), on="flight_id", how="inner")
    rows = rows_in(t, m)
    S = {"nominal": (1e5 * m["n_after_a"].to_numpy(float), m["L_after_a"].to_numpy(float), "ratio"), "calibrated": (1e5 * m["n_after_c"].to_numpy(float), m["L_after_c"].to_numpy(float), "ratio")}
    for f in (extra or {}):
        S[f_tag(f)] = (1e5 * m[f"n_after_{f_tag(f)}"].to_numpy(float), m[f"L_after_{f_tag(f)}"].to_numpy(float), "ratio")
    cells = build_cells(t, m, rows, courses=("open",), cohorts={"40-80km": COHORT_KM["40-80km"]})
    point, draws = draw_stats(S, cells, rc.TwoWay(t, n_boot=n_boot), rows, n_boot)
    out = {"definition": calibrated_json.__doc__.split("\n")[0] + " k* = point value of cohort A, all wind classes, of deciding_wind_calibration.json.", "k_star": k,
           "flights": {tt: int(len(cells[(tt, "open", "40-80km", "covered")])) for tt in TERRAINS}, "rate": {}, "ratios": {}}
    if extra:
        out["speed_to_fly_scales"] = {f_tag(f): {"f": f, "scales": sc} for f, (_, sc) in extra.items()}
    for s in S:
        out["rate"][s] = {tt: {(wt.CLASS_NAMES[int(c)] if c != "covered" else "covered"): pband(draws[s][(tt, "open", "40-80km", c)], point[s][(tt, "open", "40-80km", c)])
                               for c in [str(i) for i in range(len(wt.WIND_CLASSES))] + ["covered"] if (tt, "open", "40-80km", c) in point[s]} for tt in TERRAINS}
        out["ratios"][s] = {}
        for terr in ("LM", "HM"):
            r = {}
            a, b = (terr, "open", "40-80km", "covered"), ("LL", "open", "40-80km", "covered")
            r["covered"] = pband(draws[s][a] / draws[s][b], point[s][a] / point[s][b])
            use, pt, dr = standardised(S, s, point, draws, cells, terr, "open", "40-80km", "HM")
            if pt is not None:
                r["at_HM_wind"] = pband(dr[0] / dr[1], pt[0] / pt[1]) | {"classes": [wt.CLASS_NAMES[i] for i in use]}
            out["ratios"][s][f"{terr}/LL"] = r
    return out


def read_controls():
    files = sorted(glob.glob(str(AIR_CTRL / "chunk_*.parquet")))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def read_air():
    files = sorted(glob.glob(str(AIR_ROUTE / "chunk_*.parquet")))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


# ------------------------------------------------------------------------------------------------------------ 3. statistics
# name: (kind of contrast to lowland, frame). Rates per 100 km: own = km of the route in the frame, gkm = km of the ground route (same turn-backs, same denominator in both frames).
def stat_arrays(air, frames=FRAMES):
    """{name: (numerator, denominator, kind)} over the flights of `air` (row order), for the frames in `frames` (g ground, a air, n null, p noisy wind). C(u) uses the flights whose
    ground route after departure is >= u / SUPPORT long and that have pairs in every frame."""
    S = {}
    Lg, La = air["L_after_g"].to_numpy(float), air["L_after_a"].to_numpy(float) if "L_after_a" in air else None
    for f in frames:
        n, L = 1e5 * air[f"n_after_{f}"].to_numpy(float), air[f"L_after_{f}"].to_numpy(float)
        S[f"{f}_rate_per_100km"] = (n, L, "ratio")
        if f != "g":
            S[f"{f}_rate_per_100km_groundkm"] = (n, Lg, "ratio")
        for u in (10, 30):
            ok = Lg >= u * 1e3 / SUPPORT
            for g in frames:
                ok = ok & (air[f"cc_{u}_{g}"].to_numpy() > 0)
            S[f"{f}_C_{u}km"] = (np.where(ok, air[f"cn_{u}_{f}"].to_numpy(), 0.0), np.where(ok, air[f"cc_{u}_{f}"].to_numpy(), 0.0), "difference")
    if "a" in frames:
        S["route_length_air_over_ground"] = (La, Lg, "ratio")
    return S


def rows_in(t, air):
    pos = pd.Series(np.arange(len(t)), index=t["flight_id"].to_numpy())
    return pos.reindex(air["flight_id"].to_numpy()).to_numpy().astype(int)


def build_cells(t, air, rows, courses=wt.COURSES, cohorts=COHORT_KM):
    """{(terrain, course, cohort, class): indices into air}; class 0..3 or "covered"."""
    tm = wt.terrain_masks(t)
    cls = t["cls"].to_numpy()[rows]
    wc = t["wcls"].to_numpy()[rows]
    Lg = air["L_after_g"].to_numpy(float)
    cells = {}
    for terr in TERRAINS:
        mt = tm[terr][rows]
        for course in courses:
            mc = mt & (cls == course)
            for cohort, (lo, hi) in cohorts.items():
                m = mc & (Lg >= lo) & (Lg < hi)
                for k in range(len(wt.WIND_CLASSES)):
                    cells[(terr, course, cohort, str(k))] = np.flatnonzero(m & (wc == k))
                cells[(terr, course, cohort, "covered")] = np.flatnonzero(m)
    return cells


def ratio(w, n, d):
    s = w @ d
    return float(w @ n) / s if s > 0 else np.nan


def draw_stats(S, cells, tw, rows, n_boot):
    """Point values {stat: {cell: value}} and draws {stat: {cell: array(n_boot)}}."""
    names = list(S)
    one = np.ones(len(rows))
    point = {s: {c: ratio(one[i], S[s][0][i], S[s][1][i]) for c, i in cells.items() if len(i)} for s in names}
    draws = {s: {c: np.empty(n_boot) for c in point[s]} for s in names}
    for b in range(n_boot):
        w = tw.w(b)[rows]
        for s in names:
            n, d = S[s][0], S[s][1]
            for c in point[s]:
                i = cells[c]
                draws[s][c][b] = ratio(w[i], n[i], d[i])
    return point, draws


def pband(draws, value):
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return {"value": wt.num(value), "band": [float(np.percentile(d, fz.PCT[0])), float(np.percentile(d, fz.PCT[1]))] if len(d) else [None, None]}


def contrast(kind, a, b):
    return a / b if kind == "ratio" else a - b


def standardised(S, s, point, draws, cells, terr, course, cohort, ref):
    """Statistic s of `terr` and of LL at the wind distribution of terrain `ref`: classes with >= MIN_FLIGHTS flights in LL, terr and ref, weighted by the denominator of the ref flights
    of the class (km after departure for the rates, pairs for C). Returns (classes used, point (terr, LL), draws (terr, LL))."""
    n, d, kind = S[s]
    use, wts = [], []
    for k in range(len(wt.WIND_CLASSES)):
        cs = [(g, course, cohort, str(k)) for g in (terr, "LL", ref)]
        if all(len(cells.get(c, [])) >= MIN_FLIGHTS for c in cs) and all(c in point[s] for c in cs):
            use.append(k)
            wts.append(d[cells[(ref, course, cohort, str(k))]].sum())
    if not use or sum(wts) == 0:
        return use, None, None
    p = np.array(wts) / sum(wts)
    pt = [sum(p[j] * point[s][(g, course, cohort, str(k))] for j, k in enumerate(use)) for g in (terr, "LL")]
    dr = [np.stack([draws[s][(g, course, cohort, str(k))] for k in use], axis=1) @ p for g in (terr, "LL")]
    return use, pt, dr


def analysis_json(t, air, n_boot=N_BOOT, frames=FRAMES, courses=wt.COURSES, cohorts=COHORT_KM):
    rows = rows_in(t, air)
    tw = rc.TwoWay(t, n_boot=n_boot)
    S = stat_arrays(air, frames)
    cells = build_cells(t, air, rows, courses, cohorts)
    point, draws = draw_stats(S, cells, tw, rows, n_boot)
    pil = t["pilot"].to_numpy()[rows]
    out = {"definition": fz.label("route = coarse route (500 m) of the cleaned fixes cut at the departure (3 km); air = fixes minus the cumulative wind displacement (60 min window winds of the climb drift); "
                         "turn-backs: headline detector (3 km chords, >= 120 deg, merge 3 km) on the whole route, counted at or after the ground departure; rates per 100 km of the route after "
                         "departure in the frame (`rate_per_100km`; `_groundkm`: air-frame turn-backs per 100 km of the ground route); C(u) = sum of tangent products / pairs of the cut route; "
                         "cohort 40-80 km / all = length of the ground route after departure; cells under 30 flights are not reported; bands 90%, two-way bootstrap pilots x days, "
                         f"{n_boot} draws; classes (m/s): {list(wt.CLASS_NAMES)}"),
           "stats": list(S), "cells": {}, "ratios_vs_lowland": {}}
    for c, i in cells.items():
        if not len(i):
            continue
        terr, course, cohort, k = c
        cell = {"flights": int(len(i)), "pilots": int(len(set(pil[i]))), "km_after_ground": float(air["L_after_g"].to_numpy()[i].sum() / 1e3),
                "turnbacks_after": {f: int(air[f"n_after_{f}"].to_numpy()[i].sum()) for f in frames}}
        for s in S:
            cell[s] = pband(draws[s][c], point[s][c])
        out["cells"].setdefault(terr, {}).setdefault(course, {}).setdefault(cohort, {})[wt.CLASS_NAMES[int(k)] if k != "covered" else "covered"] = cell
    enough = lambda a, b: len(cells[a]) >= MIN_FLIGHTS and len(cells[b]) >= MIN_FLIGHTS and a in point[next(iter(S))] and b in point[next(iter(S))]  # noqa: E731
    for terr in ("LM", "HM"):
        for course in courses:
            for cohort in cohorts:
                res = {"per_class": {}}
                for s, (_, _, kind) in S.items():
                    for k in range(len(wt.WIND_CLASSES)):
                        a, b = (terr, course, cohort, str(k)), ("LL", course, cohort, str(k))
                        if enough(a, b):
                            res["per_class"].setdefault(wt.CLASS_NAMES[k], {})[s] = pband(contrast(kind, draws[s][a], draws[s][b]), contrast(kind, point[s][a], point[s][b]))
                    for ref in ("HM", "LL"):
                        use, pt, dr = standardised(S, s, point, draws, cells, terr, course, cohort, ref)
                        if pt is not None:
                            d = res.setdefault(f"at_{ref}_wind", {"classes": [wt.CLASS_NAMES[k] for k in use]})
                            d[s] = pband(contrast(kind, dr[0], dr[1]), contrast(kind, pt[0], pt[1]))
                            d[f"{s}_terrain"], d[f"{s}_lowland"] = wt.num(pt[0]), wt.num(pt[1])
                out["ratios_vs_lowland"].setdefault(terr, {}).setdefault(course, {})[cohort] = res
    # the wind dependence of every statistic: class > 4 m/s against class 0-2 (ratio for the rates, difference for C), per terrain
    out["high_vs_calm_wind"] = {}
    for terr in TERRAINS:
        for course in courses:
            for cohort in cohorts:
                hi, lo = (terr, course, cohort, "3"), (terr, course, cohort, "0")
                if len(cells[hi]) >= MIN_FLIGHTS and len(cells[lo]) >= MIN_FLIGHTS:
                    out["high_vs_calm_wind"].setdefault(terr, {}).setdefault(course, {})[cohort] = {
                        s: pband(contrast(kind, draws[s][hi], draws[s][lo]), contrast(kind, point[s][hi], point[s][lo])) | {"flights": [len(cells[hi]), len(cells[lo])]} for s, (_, _, kind) in S.items()}
    # returned flights (rho < 0.2): turn-backs per 100 km after departure in the ground frame by wind class (flights, value, band), for the outline's "4-5 everywhere" check
    out["returned_ground_rates"] = {terr: {cohort: {k: {"flights": c["flights"], **c["g_rate_per_100km"]} for k, c in cl.items()} for cohort, cl in out["cells"][terr].get("returned", {}).items()}
                                    for terr in TERRAINS}
    out["params"] = {"boots": n_boot, "seed": rc.SEED, "min_flights": MIN_FLIGHTS, "support": SUPPORT, "flights": int(len(air)), "u_km": list(U_KM)}
    return out


def coverage_json(t, air):
    """Share of the flights with a wind estimate, per terrain, on the cohort of the text: `open` = open flights with a departure (any route length after it), `open_40-80km` = those whose
    ground route after departure is 40-80 km (the cohort of every wind cell); `flights` counts them in the flight table, `with_wind` those of the air-frame cache `air` (a wind estimate), `share` =
    with_wind / flights. The route length is that after departure (t["L_after"]; the air cache's L_after_g is the same quantity), not the whole route as in relief80_wind.json."""
    tm = wt.terrain_masks(t)
    open_dep = (t["cls"] == "open").to_numpy() & t["t_dep"].notna().to_numpy()
    L = t["L_after"].to_numpy(float)
    lo, hi = COHORT_KM["40-80km"]
    rows = rows_in(t, air)
    have = np.zeros(len(t), bool)
    have[rows] = True
    out = {}
    for terr in TERRAINS:
        out[terr] = {}
        for name, m in (("open", open_dep), ("open_40-80km", open_dep & (L >= lo) & (L < hi))):
            mm = tm[terr] & m
            out[terr][name] = {"flights": int(mm.sum()), "with_wind": int((mm & have).sum()), "share": float((mm & have).sum() / max(mm.sum(), 1))}
    return out


def controls_json(t, air, ctrl, n_boot=N_BOOT):
    """Ground, air, null (random wind direction) and noisy-wind (+ N(0, 1 m/s) per window) frames on the same flights (open, 40-80 km after departure), all with the layout of
    `analysis_json` (cells, ratios_vs_lowland, high_vs_calm_wind); C(u) on the flights with pairs in all four frames."""
    m = air.merge(ctrl, on="flight_id", how="inner")
    out = analysis_json(t, m, n_boot, frames=("g", "a", "n", "p"), courses=("open",), cohorts={"40-80km": COHORT_KM["40-80km"]})
    out["definition"] = ("controls of the air frame, open flights of 40-80 km after departure: g ground, a air (real wind), n null = the wind vectors of each flight turned by one random angle "
                         f"(same speeds, seed = flight_id), p = real wind + N(0, {NOISE_MS:g} m/s) per component and window; C(u) on the flights with pairs in all four frames. " + out["definition"])
    return out


def analysis(n_boot=N_BOOT):
    w = wt.read_windows()
    t = wt.load_table(wt.flight_wind(w))
    air = read_air()
    out = analysis_json(t, air, n_boot)
    out["coverage"] = coverage_json(t, air)
    if glob.glob(str(AIR_CTRL / "chunk_*.parquet")):
        out["controls"] = controls_json(t, air, read_controls(), n_boot)
    k = calibrated_k()
    extra = {f: (read_calibrated(calibrated_k(f=f)), calibrated_k(f=f)) for f in F_SPEED}  # raises when a cache is missing: run --stage calibrated_f
    out["calibrated"] = calibrated_json(t, air, read_calibrated(k), k, n_boot, extra)
    fz.stamp(out, "relief80, routes after the departure cut (dep3km), open and returned flights with a wind estimate")
    OUT.write_text(json.dumps(out, indent=1))
    print(OUT)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("build", "controls", "calibrated", "calibrated_f", "analysis", "figure"), required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit-chunks", type=int)
    p.add_argument("--boots", type=int, default=N_BOOT)
    a = p.parse_args()
    if a.stage == "build":
        run_build(a.workers, a.limit_chunks)
    elif a.stage == "controls":
        run_controls(a.workers, a.limit_chunks)
    elif a.stage == "calibrated":
        run_calibrated(a.workers, a.limit_chunks)
    elif a.stage == "calibrated_f":
        for f in F_SPEED:
            run_calibrated(a.workers, a.limit_chunks, f)
    elif a.stage == "analysis":
        analysis(a.boots)
    else:
        wt.figure()


if __name__ == "__main__":
    main()
