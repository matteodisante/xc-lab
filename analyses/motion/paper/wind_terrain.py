"""Terrain contrast at equal wind (motion paper; referee point: is the relief effect in the turn-backs just wind?).

Stage `wind`: the climb-drift wind of EVERY flight of the relief80 population (the estimator of lowland/wind.py through lowland/run_wind.process_chunk: climbs of at
least 60 s, windows of 60 min, at least 2 climbs per window), cached in resumable chunks of 100 flights (CACHE_WIND + PARAMETERS.md). The older cache
(lowland/wind_climb60_win60) held the lowland plan's flights only (plain/hill labels, 3000 Alps flights, Pyrenees mask): high mountains were covered at 15%.
Stage `analysis`: per terrain (LL, LM, HM, HM-Alps, HM-Pyr) x course (open rho > 0.8, returned rho < 0.2) x cohort (40-80 km, all lengths) x wind class (0-2, 2-3, 3-4,
> 4 m/s): flights, turn-backs per 100 km after departure (first exit beyond 3 km from the take-off), C(10 km); two-way bootstrap (pilots x days, 200 draws, 90% band);
ratios to lowland per class and at the lowland wind distribution (direct standardisation by the lowland km after departure in each class); the air frame:
C(u) of the route of the glides (refit state glide) with the wind of each 60 min window subtracted from every step (open 40-80 km flights), against the same route in the ground frame
and a null (wind of the same speed, random direction).
Wind of a flight = median |W| of its windows with >= 2 climbs. Output: out/relief80_wind.json. Stage `figure`: figures/wind_terrain.{pdf,png}.

    common/memguard.sh 3 uv run python -m analyses.motion.paper.wind_terrain --stage wind [--workers 5]
    common/memguard.sh 3 uv run python -m analyses.motion.paper.wind_terrain --stage air [--workers 5]   # air-frame cohort, after the wind stage
    common/memguard.sh 3 uv run python -m analyses.motion.paper.wind_terrain --stage analysis
    common/memguard.sh 1 uv run python -m analyses.motion.paper.wind_terrain --stage figure
"""

import argparse
import glob
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.paper import departure as dep
from analyses.motion.paper import extra_features as ef
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
EXTRA = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80_extra")
CACHE_WIND = EXTRA / "wind_climb60_win60"
EVENTS = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80/turnbacks_events.parquet")
OUT = fz.out("relief80_wind.json")
AIR_JSON = fz.out("relief80_wind_air.json")
FIG = fz.FIGURES
CHUNK = 100
WIND_CLASSES = ((0, 2), (2, 3), (3, 4), (4, np.inf))
CLASS_NAMES = ("0-2", "2-3", "3-4", ">4")
MIN_CLIMBS = 2  # a window gives a wind with at least two climbs
WINDOW_S = 3600.0
COHORTS = {"40-80km": (40e3, 80e3), "all": (0.0, np.inf)}
COURSES = ("open", "returned")  # rho > 0.8 / rho < 0.2
SUPPORT = 0.8  # a flight enters C(u) when its route is >= u / SUPPORT long (as run_extra)
MIN_FLIGHTS = 30  # a cell with fewer flights is not reported
N_BOOT = fz.nboot(200)
U_KM = (2, 5, 10, 20, 30)
H_M = ef.H_M
TERRAIN_KEYS = ("LL", "LM", "HM", "HM-Alps", "HM-Pyr")
VS_LL = ("LM", "HM", "HM-Alps", "HM-Pyr")
SEED = 20261209


# ------------------------------------------------------------------------------------------------------------ 1. the wind cache
def build_listing():
    """Flights of the relief80 population joined to the pre-processed candidates: the columns run_wind.process_chunk wants (flight_id, group = terrain, pilot,
    path, sampling_s, shift, row_group, date, chunk), sorted by refit row group so a chunk reads few row groups."""
    from analyses.motion.decomposition import selection
    op = pd.read_parquet(EXTRA / "opening_rho02_08.parquet", columns=["flight_id", "profile_80", "type", "pilot"])
    cand, _ = selection.candidates(types=set(op["type"].dropna().unique()))
    m = op.merge(cand[["flight_id", "path", "sampling_s", "shift", "row_group", "date"]], on="flight_id", how="inner").rename(columns={"profile_80": "group"})
    m = m.sort_values(["row_group", "flight_id"]).reset_index(drop=True)
    m["chunk"] = np.arange(len(m)) // CHUNK
    return m[["flight_id", "group", "pilot", "path", "sampling_s", "shift", "row_group", "date", "chunk"]]


def write_parameters(n_flights, n_chunks):
    CACHE_WIND.mkdir(parents=True, exist_ok=True)
    (CACHE_WIND / "PARAMETERS.md").write_text(
        "# wind_climb60_win60 (relief80)\n\nWritten by `analyses/motion/paper/wind_terrain.py --stage wind` (2026-12-09). Same estimator and parameters as "
        "`/Volumes/SSD_DATA/xc-lab/motion/lowland/wind_climb60_win60`, but for EVERY flight of the relief80 population (lowland / low mountains / high mountains, open and closed).\n\n"
        "- climb wind: whole turns of climbs of at least 60 s (`analyses/motion/lowland/wind.py`); window: 60 min of flight time; window wind = vector mean of the climb winds (>= 2 climbs).\n"
        "- flights: `opening_rho02_08.parquet` (126798 flights) found among `selection.candidates(types = all declared)` (all of them), sorted by refit row group, chunks of "
        f"{CHUNK} flights (`group` = profile_80); the listing in use when this file was written has {n_flights} flights in {n_chunks} chunks (see CUT).\n"
        "- chunks/chunk_<k>_{climbs,windows,flights}.parquet + chunk_<k>.done.json: resumable, a finished chunk is skipped. windows carry disp_dx/dy, gl_gx/gy/T (glide vector and time "
        "of the window); flights carry far_dx/dy, gl_gx/gy/T.\n- built with `lowland/run_wind.process_chunk`.\n"
        "- CUT: the first run (sample.parquet, every flight, chunks 0..) was stopped after ~190 chunks because the machine was overloaded; the rest (sample_rest.parquet, chunks from 10000) "
        "holds only the flights of the classes the analysis uses (rho open > 0.8, returned < 0.2) that had no finished chunk; a second cut (sample_rest2.parquet, chunks from 20000) put the 40-80 km flights first. `between` flights (0.2 <= rho <= 0.8) are therefore present only "
        "in chunks < 10000. Readers take finished chunks only (done-file) and count a flight once.\n")


REST_FIRST = 10000  # chunk numbers of the second listing


def rest_listing(smp, first=REST_FIRST, cohort_first=False):
    """The flights of `smp` (a listing) without a finished chunk and with a rho class open or returned (the two the analysis uses; `between` flights are kept only in the
    chunks that were finished before the first run was cut to these two classes, to save time), in chunks of CHUNK numbered from `first`; with cohort_first the flights of
    the 40-80 km cohort come first (the primary result needs them)."""
    folder = CACHE_WIND / "chunks"
    done = {int(f.name[6:11]) for f in folder.glob("chunk_?????.done.json")}
    op = pd.read_parquet(EXTRA / "opening_rho02_08.parquet", columns=["flight_id", "opening_class", "L_c"]).set_index("flight_id")
    r = smp[~smp["chunk"].isin(done) & smp["flight_id"].map(op["opening_class"]).isin(["open", "returned"])].copy()
    L = r["flight_id"].map(op["L_c"]).to_numpy(float)
    r["late"] = ~((L >= COHORTS["40-80km"][0]) & (L < COHORTS["40-80km"][1])) if cohort_first else False
    r = r.sort_values(["late", "row_group", "flight_id"]).drop(columns="late").reset_index(drop=True)
    r["chunk"] = first + np.arange(len(r)) // CHUNK
    return r


def run_wind(workers, limit_chunks=None, only=None, reverse=False):
    """Resumable. Listings: sample.parquet (every flight, chunk numbers 0..); once cut (file CUT), sample_rest.parquet (numbers from 10000); once cut again (CUT2: 40-80 km
    flights first), sample_rest2.parquet (numbers from 20000). The last listing that exists is the one run."""
    from analyses.motion.lowland import run_wind as rw
    (CACHE_WIND / "chunks").mkdir(parents=True, exist_ok=True)
    listing, rest, rest2 = (CACHE_WIND / f for f in ("sample.parquet", "sample_rest.parquet", "sample_rest2.parquet"))
    if listing.exists():
        smp = pd.read_parquet(listing)
    else:
        smp = build_listing()
        smp.to_parquet(listing)
    if not rest.exists() and (CACHE_WIND / "CUT").exists():
        rest_listing(smp).to_parquet(rest)
    if rest.exists():
        smp = pd.read_parquet(rest)
    if not rest2.exists() and (CACHE_WIND / "CUT2").exists():
        rest_listing(smp, 20000, cohort_first=True).to_parquet(rest2)
    if rest2.exists():
        smp = pd.read_parquet(rest2)
    write_parameters(len(smp), smp["chunk"].nunique())
    folder = CACHE_WIND / "chunks"
    todo = [(k, part, folder) for k, part in smp.groupby("chunk") if not (folder / f"chunk_{k:05d}.done.json").exists()]
    if only is not None:
        todo = [t for t in todo if t[0] in only]
    if limit_chunks:
        todo = todo[:limit_chunks]
    print(len(smp), "flights", smp["chunk"].nunique(), "chunks;", len(todo), "to do", flush=True)
    t0 = time.time()
    with Pool(workers) as pool:
        for i, k in enumerate(pool.imap_unordered(rw.process_chunk, todo), 1):
            print(f"{i}/{len(todo)} (chunk {k}) {(time.time() - t0) / 60:.1f} min", flush=True)


def read_windows(folder=None):
    """Windows with a climb wind (>= MIN_CLIMBS climbs): DataFrame flight_id, window, wx, wy (m/s)."""
    folder = folder or CACHE_WIND / "chunks"
    files = sorted(f for f in glob.glob(str(folder / "chunk_*_windows.parquet")) if Path(f.replace("_windows.parquet", ".done.json")).exists())
    parts = [pd.read_parquet(f, columns=["flight_id", "window", "n_climbs", "climb_wx", "climb_wy"]) for f in files]
    parts = [p for p in parts if len(p)]
    w = pd.concat(parts, ignore_index=True).drop_duplicates(["flight_id", "window"])  # a flight finished in two chunks (the cut) counts once
    w = w[(w["n_climbs"] >= MIN_CLIMBS) & w["climb_wx"].notna()]
    return w.rename(columns={"climb_wx": "wx", "climb_wy": "wy"})[["flight_id", "window", "wx", "wy"]]


def flight_wind(w):
    """Per flight with a wind: DataFrame indexed by flight_id with W (median |W| of its windows, m/s), wx, wy (mean vector of the windows), n_win."""
    sp = pd.Series(np.hypot(w["wx"], w["wy"]).to_numpy(), index=w["flight_id"].to_numpy())
    g = w.groupby("flight_id")
    return pd.DataFrame({"W": sp.groupby(level=0).median(), "wx": g["wx"].mean(), "wy": g["wy"].mean(), "n_win": g.size()})


def wind_class(W):
    """Index of the class WIND_CLASSES of each wind speed (-1 where W is NaN)."""
    W = np.asarray(W, float)
    k = np.full(len(W), -1)
    for i, (lo, hi) in enumerate(WIND_CLASSES):
        k[np.isfinite(W) & (W >= lo) & (W < hi)] = i
    return k


# ------------------------------------------------------------------------------------------------------------ 2. the flight table
def load_table(wind=None):
    """One row per flight of the relief80 cache (cache order): pilot, date, terrain, region, rho class, route length L, turn-backs after departure (n_after; n_before: before it, all of them for a flight without departure) and route
    after departure (L_after, 0 without departure), C(10 km) sums (cn10, cc10; 0 where the route is shorter than 10 / SUPPORT km), wind W and its class (-1: none)."""
    fl = rc.load_flights(with_profile90=False)[["flight_id", "pilot", "date", "profile_80", "region", "closed", "L_c"]]
    d = pd.read_parquet(dep.TABLE, columns=["flight_id", "t_dep", "s_dep", "rho", "opening_class"])
    f = pd.read_parquet(EXTRA / "features.parquet", columns=["flight_id", "cn_10", "cc_10"])
    assert (d["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all() and (f["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    ev = pd.read_parquet(EVENTS, columns=["flight_id", "t_since_start_s"])
    t = fl.copy()
    t["t_dep"], t["s_dep"], t["rho"], t["cls"] = d["t_dep"].to_numpy(), d["s_dep"].to_numpy(), d["rho"].to_numpy(), d["opening_class"].to_numpy()
    nb, na = dep.tb_counts(t, ev)  # turn-backs before departure (all of them for a flight without departure) and after
    has = t["t_dep"].notna().to_numpy()
    L = t["L_c"].to_numpy(float)
    t["n_after"], t["n_before"] = na.astype(float), nb.astype(float)
    t["L_after"] = np.where(has, L - np.nan_to_num(t["s_dep"].to_numpy(float)), 0.0)
    ok = (L >= 10e3 / SUPPORT) & (f["cc_10"].to_numpy() > 0)
    t["cn10"], t["cc10"] = np.where(ok, f["cn_10"].to_numpy(), 0.0), np.where(ok, f["cc_10"].to_numpy(), 0.0)
    if wind is None:
        wind = flight_wind(read_windows())
    t["W"] = t["flight_id"].map(wind["W"]).to_numpy(float)
    t["wcls"] = wind_class(t["W"].to_numpy())
    return t


def terrain_masks(t):
    """{key: mask}: LL, LM, HM, HM-Alps, HM-Pyr (profile_80 and, in high mountains, region)."""
    p, r = t["profile_80"].to_numpy(), t["region"].to_numpy()
    hm = p == "high mountains"
    return {"LL": p == "lowland", "LM": p == "low mountains", "HM": hm, "HM-Alps": hm & (r == "alps"), "HM-Pyr": hm & (r == "pyrenees")}


def cohort_mask(t, cohort):
    lo, hi = COHORTS[cohort]
    L = t["L_c"].to_numpy(float)
    return (L >= lo) & (L < hi)


def course_mask(t, course):
    return (t["cls"] == course).to_numpy()


# ------------------------------------------------------------------------------------------------------------ 3. cells and bootstrap
def ratio(w, num, den):
    """w @ num / w @ den (NaN for an empty denominator)."""
    d = w @ den
    return float(w @ num) / d if d > 0 else np.nan


# the three statistics of a cell: (name, kind of contrast to lowland): turn-backs per 100 km of the route after departure, C(10 km), turn-backs per 100 km of the whole route
STATS = (("rate_per_100km", "ratio"), ("C_10km", "difference"), ("rate_whole_per_100km", "ratio"))
CONTRAST_KEY = {"rate_per_100km": "rate_ratio", "C_10km": "C_difference", "rate_whole_per_100km": "rate_whole_ratio"}  # key of the contrast of each statistic to lowland


def columns(t):
    """(numerators, denominators) of the three statistics, arrays over the flights of t."""
    n_after, L_after = 1e5 * t["n_after"].to_numpy(float), t["L_after"].to_numpy(float)
    n_all, L = 1e5 * (t["n_after"].to_numpy(float) + t["n_before"].to_numpy(float)), t["L_c"].to_numpy(float)
    return (n_after, t["cn10"].to_numpy(float), n_all), (L_after, t["cc10"].to_numpy(float), L)


def stats_of(idx, num_, den, w):
    """Values of the three STATS of the flights idx under the weights w (ratio of weighted sums, NaN for an empty denominator)."""
    return np.array([ratio(w[idx], n[idx], d[idx]) for n, d in zip(num_, den)])


def build_cells(t):
    """{(terrain, course, cohort, class): index array}; class is 0..3 (wind class), "covered" (any wind) or "none" (no wind estimate)."""
    cells = {}
    tm = terrain_masks(t)
    for terr, m_t in tm.items():
        for course in COURSES:
            m_c = m_t & course_mask(t, course)
            for cohort in COHORTS:
                m = m_c & cohort_mask(t, cohort)
                wc = t["wcls"].to_numpy()
                for k in range(len(WIND_CLASSES)):
                    cells[(terr, course, cohort, str(k))] = np.flatnonzero(m & (wc == k))
                cells[(terr, course, cohort, "covered")] = np.flatnonzero(m & (wc >= 0))
                cells[(terr, course, cohort, "none")] = np.flatnonzero(m & (wc < 0))
    return cells


def cell_stats(t, cells, tw, n_boot):
    """Point values and bootstrap draws (n_boot, 3) of the STATS for every cell with at least one flight."""
    num_, den = columns(t)
    one = np.ones(len(t))
    point = {k: stats_of(i, num_, den, one) for k, i in cells.items() if len(i)}
    draws = {k: np.empty((n_boot, len(STATS))) for k in point}
    for b in range(n_boot):
        w = tw.w(b)
        for k in point:
            draws[k][b] = stats_of(cells[k], num_, den, w)
    return point, draws


def band(draws, value=None):
    d = np.asarray(draws, float)
    d = np.where(np.isfinite(d), d, np.nan)  # an empty class in a draw (0 / 0, x / 0) is not a value
    if not np.isfinite(d).any():
        return {"value": value, "band": [None, None]}
    lo, hi = np.nanpercentile(d, list(fz.PCT))
    return {"value": value, "band": [float(lo), float(hi)]}


def num(x):
    return None if x is None or not np.isfinite(x) else float(x)


def contrast(kind, a, b):
    """Ratio or difference of two values or draw arrays."""
    return a / b if kind == "ratio" else a - b


def standardised(point, draws, t, cells, terr, course, cohort, j, weights="lowland"):
    """Statistic j of terrain `terr` and of lowland at one wind distribution: the classes with >= MIN_FLIGHTS flights in both, weighted by the km after departure (rates after
    departure), the C pairs (C) or the km of the route (whole-route rate) of the lowland flights of the class (weights = "lowland") or of the terrain's own flights ("terrain").
    Returns (classes used, point (terrain, lowland), draws (terrain, lowland))."""
    use, wts = [], []
    col = {0: t["L_after"], 1: t["cc10"], 2: t["L_c"]}[j].to_numpy(float)
    ref = "LL" if weights == "lowland" else terr
    for k in range(len(WIND_CLASSES)):
        a, b = (terr, course, cohort, str(k)), ("LL", course, cohort, str(k))
        if len(cells.get(a, [])) >= MIN_FLIGHTS and len(cells.get(b, [])) >= MIN_FLIGHTS and a in point and b in point:
            use.append(k)
            wts.append(col[cells[(ref, course, cohort, str(k))]].sum())
    if not use or sum(wts) == 0:
        return use, None, None
    p = np.array(wts) / sum(wts)
    pt = [sum(p[i] * point[(g, course, cohort, str(k))][j] for i, k in enumerate(use)) for g in (terr, "LL")]
    dr = [np.stack([draws[(g, course, cohort, str(k))][:, j] for k in use], axis=1) @ p for g in (terr, "LL")]
    return use, pt, dr


def cells_json(t, point, draws, cells):
    out = {}
    W = t["W"].to_numpy()
    for k, v in point.items():
        i = cells[k]
        terr, course, cohort, cls = k
        d = out.setdefault(terr, {}).setdefault(course, {}).setdefault(cohort, {})
        d[cls] = {"flights": int(len(i)), "pilots": int(len(set(t["pilot"].to_numpy()[i]))), "median_W": num(np.nanmedian(W[i])) if np.isfinite(W[i]).any() else None,
                  "km_after": float(t["L_after"].to_numpy()[i].sum() / 1e3), "turnbacks_after": int(t["n_after"].to_numpy()[i].sum()),
                  **{name: band(draws[k][:, j], num(v[j])) for j, (name, _) in enumerate(STATS)}}
    return out


def ratios_json(t, point, draws, cells):
    """Ratios of the rates (differences of C(10 km)) of LM, HM, HM-Alps, HM-Pyr to lowland: per wind class, over all covered flights (unadjusted), and at one wind distribution
    (the lowland's, and the terrain's own), per course and cohort."""
    out = {}
    enough = lambda a, b: a in point and b in point and len(cells[a]) >= MIN_FLIGHTS and len(cells[b]) >= MIN_FLIGHTS  # noqa: E731
    for terr in VS_LL:
        for course in COURSES:
            for cohort in COHORTS:
                res = {"per_class": {}}
                for k in range(len(WIND_CLASSES)):
                    a, b = (terr, course, cohort, str(k)), ("LL", course, cohort, str(k))
                    if enough(a, b):
                        res["per_class"][CLASS_NAMES[k]] = {CONTRAST_KEY[name]: band(contrast(kind, draws[a][:, j], draws[b][:, j]), num(contrast(kind, point[a][j], point[b][j])))
                                                            for j, (name, kind) in enumerate(STATS)} | {"flights": [len(cells[a]), len(cells[b])]}
                a, b = (terr, course, cohort, "covered"), ("LL", course, cohort, "covered")
                if enough(a, b):
                    res["covered_unadjusted"] = {CONTRAST_KEY[name]: band(contrast(kind, draws[a][:, j], draws[b][:, j]), num(contrast(kind, point[a][j], point[b][j])))
                                                 for j, (name, kind) in enumerate(STATS)}
                for tag, weights in (("at_lowland_wind", "lowland"), ("at_terrain_wind", "terrain")):
                    for j, (name, kind) in enumerate(STATS):
                        use, pt, dr = standardised(point, draws, t, cells, terr, course, cohort, j, weights)
                        if pt is not None:
                            d = res.setdefault(tag, {"classes": [CLASS_NAMES[k] for k in use]})
                            d[CONTRAST_KEY[name]] = band(contrast(kind, dr[0], dr[1]), num(contrast(kind, pt[0], pt[1])))
                            d[f"{name}_terrain"], d[f"{name}_lowland"] = num(pt[0]), num(pt[1])
                out.setdefault(terr, {}).setdefault(course, {})[cohort] = res
    return out


def coverage_json(t):
    """Flights, flights with a wind estimate, per terrain: all, open, open 40-80 km, and the share (the old cache: run_extra.json wind.coverage)."""
    out = {}
    tm = terrain_masks(t)
    has = (t["wcls"].to_numpy() >= 0)
    for terr, m in tm.items():
        row = {}
        for name, mm in (("all", m), ("open", m & course_mask(t, "open")), ("returned", m & course_mask(t, "returned")), ("open_40-80km", m & course_mask(t, "open") & cohort_mask(t, "40-80km")),
                         ("all_40-80km", m & cohort_mask(t, "40-80km"))):
            row[name] = {"flights": int(mm.sum()), "with_wind": int((mm & has).sum()), "share": num((mm & has).sum() / max(mm.sum(), 1))}
        out[terr] = row
    return out


# ------------------------------------------------------------------------------------------------------------ 4. the air frame
# The route of the glides only (the climbs add no air displacement; their ground drift is the wind itself): the 1 s steps of the glide state, concatenated. Three routes
# per flight: ground (the steps as flown), air (each step minus the wind of its 60 min window times its duration), null (the same with the wind vectors turned by one
# random angle). C(u) of each: sums of t_i . t_{i+k} of the unit tangents of the route resampled every 500 m of its own arc (ef.tangent_sums).
AIR_CACHE = EXTRA / "wind_airframe_glides_u2-30"
NOISE_MS = 1.0  # sd per component of the wind noise of the sensitivity frame (a window mean of >= 2 climbs of sd 1.4 m/s each is good to <= 1 m/s)
AIR_COLS = [f"{k}_{f}_{u}" for f in ("g", "a", "n", "p") for k in ("n", "c") for u in U_KM]


def route_sums(x, y, ks):
    """Sums (numerators, counts) of t_i . t_{i+k} of the route at the lags ks (steps of H_M), zeros for a route shorter than 2 steps."""
    if len(x) < 2 or np.hypot(np.diff(x), np.diff(y)).sum() < 2 * H_M:
        return np.zeros(len(ks)), np.zeros(len(ks))
    return ef.tangent_sums(np.asarray(x, float), np.asarray(y, float), ks=ks)


def glide_steps(pcs, wins, fallback, rot=0.0):
    """(ground steps, air steps, durations) of the glide seconds of a flight: `pcs` = [(grid, pos, st)] of lowland/run_wind.flight_pieces, wins = {window: (wx, wy)},
    fallback = (wx, wy) for the windows without an estimate; the wind vectors are turned by `rot` (rad). A step starts at a fix of state 0 (glide)."""
    c, s = np.cos(rot), np.sin(rot)
    g, a, dts = [], [], []
    for grid, pos, st in pcs:
        if len(grid) < 2:
            continue
        grid = np.asarray(grid, float)
        d, dt = np.diff(pos, axis=0), np.diff(grid)
        m = (np.asarray(st)[:-1] == 0) & (dt > 0)
        k = (grid[:-1] // WINDOW_S).astype(int)
        W = np.array([wins.get(int(j), fallback) for j in k]).reshape(-1, 2) @ np.array([[c, s], [-s, c]])
        g.append(d[m])
        a.append((d - W * dt[:, None])[m])
        dts.append(dt[m])
    if not g:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    return np.concatenate(g), np.concatenate(a), np.concatenate(dts)


def polyline(steps):
    """Positions (n + 1, 2) of the route made of the steps, starting at the origin."""
    return np.vstack([np.zeros((1, 2)), np.cumsum(steps, axis=0)])


def air_flight(pcs, wins, fallback, seed):
    """dict of the 30 sums (AIR_COLS) and the check numbers of one flight: glide time, mean ground speed and mean air speed (m/s, time-weighted) of the glides."""
    ks = [int(u * 1e3 // H_M) for u in U_KM]
    rot = np.random.default_rng(seed).uniform(0, 2 * np.pi)
    out = {}
    rng = np.random.default_rng(seed + 1)
    K = int(max((np.asarray(g_)[-1] for g_, _, _ in pcs if len(g_)), default=0) // WINDOW_S) + 1
    noisy = {k: tuple(np.asarray(wins.get(k, fallback), float) + rng.normal(0.0, NOISE_MS, 2)) for k in range(K)}
    for f, r in (("g", 0), ("a", 0), ("n", 1), ("p", 0)):
        g, a, dts = glide_steps(pcs, noisy if f == "p" else wins, fallback, rot if r else 0.0)
        steps = g if f == "g" else a  # ground steps for g, air steps (wind subtracted) for the others
        n_, c_ = route_sums(*polyline(steps).T, ks) if len(steps) else (np.zeros(len(ks)), np.zeros(len(ks)))
        for u, x, y in zip(U_KM, n_, c_):
            out[f"n_{f}_{u}"], out[f"c_{f}_{u}"] = float(x), float(y)
        if f == "g":
            out["glide_s"] = float(dts.sum())
            out["speed_ground"] = float(np.hypot(*g.T).sum() / max(dts.sum(), 1e-9)) if len(g) else np.nan
        if f == "a":
            out["speed_air"] = float(np.hypot(*a.T).sum() / max(dts.sum(), 1e-9)) if len(a) else np.nan
    return out


def air_listing(t, wind):
    """Flights of the air-frame cohort (open rho > 0.8, 40-80 km, a wind estimate) of the three terrains, as the rows of the wind listing (sample.parquet), with `chunk`
    numbered over this cohort."""
    sel = course_mask(t, "open") & cohort_mask(t, "40-80km") & (t["wcls"].to_numpy() >= 0)
    smp = pd.read_parquet(CACHE_WIND / "sample.parquet")
    smp = smp[smp["flight_id"].isin(set(t["flight_id"].to_numpy()[sel]))].sort_values(["row_group", "flight_id"]).reset_index(drop=True)
    smp["chunk"] = np.arange(len(smp)) // CHUNK
    return smp


def air_chunk(job):
    """One chunk of the air-frame cohort (skipped if done): chunk_<k>.parquet with one row per flight (flight_id and the sums of AIR_COLS)."""
    import sys
    from analyses.motion.decomposition import selection
    from analyses.motion.lowland import run_wind as rw
    import pyarrow.parquet as pq
    k, rows, wv, fb = job
    out = AIR_CACHE / f"chunk_{k:05d}.parquet"
    if out.exists():
        return k
    pf = pq.ParquetFile(selection.REFIT / "phase_segments.parquet")
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    res = []
    for gidx, part in rows.groupby("row_group"):
        tab = pf.read_row_group(int(gidx), columns=["flight_id", "segment_id", "phase", "t_start", "t_end"]).to_pandas()
        tab = tab[tab["flight_id"].isin(set(part["flight_id"].astype(str)))]
        runs = {int(f): r for f, r in tab.groupby(tab["flight_id"].astype(np.int64))}
        for row in part.itertuples():
            try:
                pcs = rw.flight_pieces(row, runs.get(row.flight_id, empty))
                if pcs is None:
                    continue
                res.append(dict(flight_id=int(row.flight_id), **air_flight(pcs, wv.get(row.flight_id, {}), fb[row.flight_id], int(row.flight_id))))
            except Exception as e:
                print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    pd.DataFrame(res).to_parquet(out)
    return k


def run_air(workers, w, wind, t, limit_chunks=None):
    """Resumable run of the air-frame cohort; PARAMETERS.md in AIR_CACHE."""
    AIR_CACHE.mkdir(parents=True, exist_ok=True)
    smp = air_listing(t, wind)
    smp.to_parquet(AIR_CACHE / "sample.parquet")
    (AIR_CACHE / "PARAMETERS.md").write_text(
        "# wind_airframe_glides_u2-30\n\nWritten by `analyses/motion/paper/wind_terrain.py` (2026-12-09). One row per flight of the cohort: open (rho > 0.8), 40-80 km, with a climb-wind "
        f"estimate (`../wind_climb60_win60`), {len(smp)} flights of the three terrains, chunks of {CHUNK} flights (chunk_<k>.parquet, resumable).\n\n"
        "- route of the glides only (refit state glide), 1 s steps concatenated; ground = as flown; air = each step minus the wind of its 60 min window x duration (windows without an "
        "estimate: the flight's mean vector); null = the same with the wind vectors turned by one random angle per flight (seed = flight_id); p = air with N(0, 1 m/s) noise per component added to the wind of every window.\n"
        f"- columns: n_<f>_<u>, c_<f>_<u> = sums and counts of t_i . t_(i+k) of the unit tangents of the route resampled every {H_M:g} m of arc, at lags u = {U_KM} km; "
        "f = g (ground), a (air), n (null), p (noisy wind); glide_s, speed_ground, speed_air (time-weighted, m/s).\n")
    wv, fb = window_vectors(w), {int(f): (float(r.wx), float(r.wy)) for f, r in wind.iterrows()}
    todo = []
    for k, part in smp.groupby("chunk"):
        if (AIR_CACHE / f"chunk_{k:05d}.parquet").exists():
            continue
        ids = part["flight_id"].astype(int).tolist()
        todo.append((k, part, {i: wv.get(i, {}) for i in ids}, {i: fb[i] for i in ids}))
    if limit_chunks:
        todo = todo[:limit_chunks]
    print(len(smp), "air-frame flights", len(todo), "chunks to do", flush=True)
    t0 = time.time()
    with Pool(workers) as pool:
        for i, k in enumerate(pool.imap_unordered(air_chunk, todo), 1):
            print(f"{i}/{len(todo)} (chunk {k}) {(time.time() - t0) / 60:.1f} min", flush=True)


def window_vectors(w):
    """{flight_id: {window: (wx, wy)}} from the windows table."""
    out = {}
    for fid, k, x, y in zip(w["flight_id"].to_numpy(), w["window"].to_numpy(), w["wx"].to_numpy(), w["wy"].to_numpy()):
        out.setdefault(int(fid), {})[int(k)] = (float(x), float(y))
    return out


def read_air():
    files = sorted(glob.glob(str(AIR_CACHE / "chunk_*.parquet")))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def air_json(t, air, tw, n_boot):
    """C(u) of the ground, air and null routes of the glides, per terrain and wind class, with the two-way bootstrap band (pilots x days). Flights whose route is shorter than
    u / SUPPORT are left out of the lag u in the three frames alike. Also the real route (whole track, cn_<u>, cc_<u> of the cache features) of the same flights."""
    pos = pd.Series(np.arange(len(t)), index=t["flight_id"].to_numpy())
    rows = pos.reindex(air["flight_id"].to_numpy()).to_numpy().astype(int)
    L = t["L_c"].to_numpy(float)[rows]
    W = t["wcls"].to_numpy()[rows]
    ok = np.stack([L >= u * 1e3 / SUPPORT for u in U_KM], axis=1)
    feat = pd.read_parquet(EXTRA / "features.parquet", columns=["flight_id"] + [f"{k}_{u}" for k in ("cn", "cc") for u in U_KM]).set_index("flight_id").loc[air["flight_id"].to_numpy()]
    sums = {f: (np.where(ok, air[[f"n_{f}_{u}" for u in U_KM]].to_numpy(), 0.0), np.where(ok, air[[f"c_{f}_{u}" for u in U_KM]].to_numpy(), 0.0)) for f in ("g", "a", "n", "p")}
    sums["r"] = (np.where(ok, feat[[f"cn_{u}" for u in U_KM]].to_numpy(), 0.0), np.where(ok, feat[[f"cc_{u}" for u in U_KM]].to_numpy(), 0.0))
    names = {"r": "route_ground_all_track", "g": "glides_ground", "a": "glides_air", "n": "glides_air_null_random_wind_direction", "p": "glides_air_noisy_wind"}
    terr_all = terrain_masks(t)
    w_all = [tw.w(b)[rows] for b in range(n_boot)]
    pil = t["pilot"].to_numpy()[rows]
    out = {"u_km": list(U_KM), "cohort": "open (rho > 0.8), 40-80 km, with a wind estimate", "frames": names, "terrains": {}}
    for terr in ("LL", "LM", "HM"):
        m_t = terr_all[terr][rows]
        groups = {"covered": m_t, **{CLASS_NAMES[k]: m_t & (W == k) for k in range(len(WIND_CLASSES))}, "windy_>=3": m_t & (W >= 2), "calm_<3": m_t & (W <= 1)}
        res = {}
        for g, m in groups.items():
            if m.sum() < MIN_FLIGHTS:
                continue
            idx = np.flatnonzero(m)
            cell = {"flights": int(len(idx)), "pilots": int(len(set(pil[idx]))), "median_speed_ground_ms": num(np.nanmedian(air["speed_ground"].to_numpy()[idx])),
                    "median_speed_air_ms": num(np.nanmedian(air["speed_air"].to_numpy()[idx]))}
            pt, dr = {}, {}
            for f in ("r", "g", "a", "n", "p"):
                n_, c_ = sums[f]
                pt[f] = n_[idx].sum(0) / np.maximum(c_[idx].sum(0), 1)
                dr[f] = np.stack([(w[idx] @ n_[idx]) / np.maximum(w[idx] @ c_[idx], 1e-12) for w in w_all])
                cell[names[f]] = {"value": pt[f].tolist(), "band": [np.percentile(dr[f], fz.PCT[0], axis=0).tolist(), np.percentile(dr[f], fz.PCT[1], axis=0).tolist()]}
            for a_, b_, nm in (("a", "g", "air_minus_ground_glides"), ("n", "g", "null_minus_ground_glides"), ("p", "a", "noisy_minus_air_glides"), ("g", "r", "ground_glides_minus_route")):
                cell[nm] = {"value": (pt[a_] - pt[b_]).tolist(), "band": [np.percentile(dr[a_] - dr[b_], fz.PCT[0], axis=0).tolist(), np.percentile(dr[a_] - dr[b_], fz.PCT[1], axis=0).tolist()]}
            res[g] = cell
        out["terrains"][terr] = res
    return out


# ------------------------------------------------------------------------------------------------------------ 5. figure
def figure(cohort="40-80km"):
    """figures/wind_terrain.{pdf,png}: (a) turn-backs per 100 km after departure and (b) C(10 km) against the wind class, one curve per terrain, open solid, returned dashed;
    (c), when out/relief80_wind_air.json exists (wind_air.py): turn-backs per 100 km of the air-frame route after departure (solid, 90% band) and of the ground route of the same
    flights (dotted), open flights of 40-80 km after departure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analyses.motion import figstyle as fs
    from common import palette
    J = json.loads(OUT.read_text())
    fs.apply()
    key = {"LL": "lowland", "LM": "low", "HM": "high"}
    label = {"LL": "lowland", "LM": "low mountains", "HM": "high mountains"}
    AIRJ = json.loads(AIR_JSON.read_text()) if AIR_JSON.exists() else None
    fig, axes = plt.subplots(1, 3 if AIRJ else 2, figsize=(fs.TEXT_WIDTH_IN * (1.25 if AIRJ else 0.85), 2.6), gridspec_kw=dict(wspace=0.38))
    # (a), (b): the cohort of panel c when relief80_wind_air.json exists (40-80 km of ground route after departure, ground frame: g_rate_per_100km, g_C_10km), else the whole-route cohort of relief80_wind.json
    src = {"rate_per_100km": "g_rate_per_100km", "C_10km": "g_C_10km"}
    for ax, stat, yl in ((axes[0], "rate_per_100km", "turn-backs per 100 km"), (axes[1], "C_10km", "C(10 km)")):
        for terr in ("LL", "LM", "HM"):
            for course, ls in zip(COURSES, ("-", "--")):
                if AIRJ:
                    cl = {str(k): c for k, c in enumerate(AIRJ["cells"].get(terr, {}).get(course, {}).get(cohort, {}).get(n) for n in CLASS_NAMES) if c}
                    stat_ = src[stat]
                else:
                    cl, stat_ = J["cells"].get(terr, {}).get(course, {}).get(cohort, {}), stat
                use = [k for k in range(len(CLASS_NAMES)) if str(k) in cl and cl[str(k)]["flights"] >= MIN_FLIGHTS and cl[str(k)][stat_]["band"][0] is not None]
                if not use:
                    continue
                v = np.array([cl[str(k)][stat_]["value"] for k in use], float)
                lo = np.array([cl[str(k)][stat_]["band"][0] for k in use], float)
                hi = np.array([cl[str(k)][stat_]["band"][1] for k in use], float)
                col = palette.TERRAIN[key[terr]]
                ax.fill_between(use, lo, hi, color=col, alpha=0.25, lw=0)
                ax.plot(use, v, color=col, ls=ls, lw=fs.LW + 0.4, marker="o", ms=3)
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES)
        ax.set(xlabel="wind of the day (m/s)", ylabel=yl, xlim=(-0.2, len(CLASS_NAMES) - 0.8))
        if stat == "rate_per_100km":
            ax.set_yscale("log")
            ax.set_yticks([0.05, 0.1, 0.3, 1, 3, 8])
            ax.set_yticklabels(["0.05", "0.1", "0.3", "1", "3", "8"])
            ax.minorticks_off()
    fs.letter(axes[0], "a")
    fs.letter(axes[1], "b")
    if AIRJ:
        ax = axes[2]
        for terr in ("LL", "LM", "HM"):
            cl = AIRJ["cells"].get(terr, {}).get("open", {}).get("40-80km", {})
            use = [k for k in range(len(CLASS_NAMES)) if CLASS_NAMES[k] in cl and cl[CLASS_NAMES[k]]["flights"] >= MIN_FLIGHTS]
            col = palette.TERRAIN[key[terr]]
            for stat, ls, lw, band in (("a_rate_per_100km", "-", fs.LW + 0.4, True), ("g_rate_per_100km", ":", fs.LW, False)):
                v = np.array([cl[CLASS_NAMES[k]][stat]["value"] for k in use], float)
                if band:
                    ax.fill_between(use, [cl[CLASS_NAMES[k]][stat]["band"][0] for k in use], [cl[CLASS_NAMES[k]][stat]["band"][1] for k in use], color=col, alpha=0.25, lw=0)
                ax.plot(use, v, color=col, ls=ls, lw=lw, marker="o" if band else None, ms=3)
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES)
        ax.set(xlabel="wind of the day (m/s)", ylabel="turn-backs per 100 km", xlim=(-0.2, len(CLASS_NAMES) - 0.8), ylim=axes[0].get_ylim())
        ax.set_yscale("log")
        ax.set_yticks([0.05, 0.1, 0.3, 1, 3, 8])
        ax.set_yticklabels(["0.05", "0.1", "0.3", "1", "3", "8"])
        ax.minorticks_off()
        ax.legend(handles=[plt.Line2D([], [], color="#555555", ls="-", lw=1.4, label="air frame"), plt.Line2D([], [], color="#555555", ls=":", lw=1.4, label="ground, same flights")],
                  loc="lower left", frameon=False, fontsize=6.5, handlelength=1.6, borderaxespad=0.2)
        ax.text(0.5, 1.02, "open flights", transform=ax.transAxes, ha="center", va="bottom", fontsize=7)
        fs.letter(ax, "c")
    h = [plt.Line2D([], [], color=palette.TERRAIN[key[t]], lw=fs.LW + 0.4, label=label[t]) for t in ("LL", "LM", "HM")]
    h += [plt.Line2D([], [], color="#555555", ls="-", lw=1.2, label="open (rho > 0.8)"), plt.Line2D([], [], color="#555555", ls="--", lw=1.2, label="returned (rho < 0.2)")]  # (a, b); c has its own legend
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.17), columnspacing=1.0, handlelength=1.6)
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"wind_terrain.{ext}", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------ main
def analysis(n_boot=N_BOOT):
    w = read_windows()
    wind = flight_wind(w)
    t = load_table(wind)
    tw = rc.TwoWay(t, n_boot=n_boot)
    cells = build_cells(t)
    point, draws = cell_stats(t, cells, tw, n_boot)
    res = {"definition": fz.label("turn-backs per 100 km after departure (first exit beyond 3 km from the take-off; route after departure); C(10 km) over the whole route; wind of a flight = median |W| of "
                         "its 60 min windows with >= 2 climbs (climb drift); classes in m/s: 0-2, 2-3, 3-4, >4; course open rho > 0.8, returned rho < 0.2; cells under "
                         f"{MIN_FLIGHTS} flights are not reported; bands 90%, two-way bootstrap pilots x days, {n_boot} draws"),
           "wind_source": str(CACHE_WIND / "chunks"), "classes_ms": [[lo, None if hi == np.inf else hi] for lo, hi in WIND_CLASSES], "class_names": list(CLASS_NAMES),
           "coverage": coverage_json(t), "cells": cells_json(t, point, draws, cells), "ratios_vs_lowland": ratios_json(t, point, draws, cells)}
    if glob.glob(str(AIR_CACHE / "chunk_*.parquet")):
        res["air_frame"] = air_json(t, read_air(), tw, n_boot)
    res["params"] = {"boots": n_boot, "seed": rc.SEED, "min_flights": MIN_FLIGHTS, "support": SUPPORT, "n_flights": int(len(t)), "cohort_km": [COHORTS["40-80km"][0] / 1e3, COHORTS["40-80km"][1] / 1e3]}
    fz.stamp(res, "relief80, routes after the departure cut (dep3km), flights with a wind estimate")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(OUT)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("wind", "air", "analysis", "figure", "all"), default="all")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit-chunks", type=int)
    p.add_argument("--only", type=int, nargs="*")
    p.add_argument("--boots", type=int, default=N_BOOT)
    a = p.parse_args()
    if a.stage in ("wind", "all"):
        run_wind(a.workers, a.limit_chunks, a.only)
    if a.stage in ("air", "all"):
        w = read_windows()
        wind = flight_wind(w)
        run_air(a.workers, w, wind, load_table(wind), a.limit_chunks)
    if a.stage in ("analysis", "all"):
        analysis(a.boots)
    if a.stage in ("figure", "all"):
        figure()


if __name__ == "__main__":
    main()
