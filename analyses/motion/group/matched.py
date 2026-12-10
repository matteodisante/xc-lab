"""Is the A - S gap of alpha* an artefact of cutting flights into stretches? A length- and position-matched control.

A = the alone stretches of flights that also have group time are pieces of flights, S = whole solo flights, so a chained MSD on a piece can miss the way back of a
returned flight (which alone raises alpha*, paper/selection_tests.py). The control takes a window of the control population with the same duration T and the same
position in the flight as each target stretch, and runs the same chain and bootstrap on the windows:

  S*  one window of a stretch of S of the same terrain x opening class for each A stretch (the cell of the window is the pilot x block of its S flight)
  A*  one window of a stretch of A for each G stretch: of the same flight when one of its A stretches is long enough (the nearest in time, the window as near to the G
      stretch as the A stretch allows), else of a stretch of A of another flight of the same terrain x class, positioned as for S*

Position = (start - first start) / (last end - first start) over the stretches of the flight in the cache, i.e. the post-departure span; a window is cut at the same
fraction of the span of its flight, clipped inside its stretch. For a stretch of another flight: TRIES random eligible stretches (T large enough) are tried, the first
whose clipped position is within TOL_F of the target is taken, else the closest. Seeded, one draw per target.

Stages (all resumable; the heavy one reads the tracks again, since the cache holds sums of whole stretches only):
  plan      the draws -> <MATCHED>/plan.npz, and the list of flights to read
  windows   per flight: the sums of its windows (n, sum2, sum2_flight, sum2_route of the cache) and the time of its farthest point from the first fix (t_dmax, for the
            flights with A or G stretches in low and high mountains) -> <MATCHED>/chunk_*.npz
  analyze   alpha* with the 90% pilot x block band of S, A, G, S*, A* and of A, G before / after the farthest point, the gaps, out/relief80_groups_matched.json

    common/memguard.sh 1 uv run python -m analyses.motion.group.matched --stage plan
    common/memguard.sh 3 uv run python -m analyses.motion.group.matched --stage windows --workers 6
    common/memguard.sh 3 uv run python -m analyses.motion.group.matched --stage analyze
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.decomposition import aggregate, pieces, selection, sums, twoway
from analyses.motion.decomposition.objects import piece_objects
from analyses.motion.decomposition.run_objects import git, read_runs
from analyses.motion.group import load, run_group, summary_sag
from analyses.motion.group import populations as pop
from analyses.motion.paper import departure as dp

HERE = Path(__file__).parent
SEED = 20261210
TOL_F = 0.1  # a window is as well placed as this (fraction of the span of its flight) when it is taken at once
TRIES = 40  # random eligible stretches tried for each target
CHUNK = 200  # flights per file of the window cache
TERRAINS = ("lowland", "low", "high")
CLASSES = ("returned", "between", "open", "unknown")  # of paper/opening.py
SUBSET_CLASSES = ("all", "returned", "open")  # the subsets of the report: each terrain, and each terrain x class
HALF_TERRAINS = ("low", "high")  # the flights whose farthest point is measured
NAME = run_group.NAME
MATCHED = run_group.CACHE / f"matched_{NAME}_seed{SEED}_tolf{TOL_F:g}_tries{TRIES}"
PLAN = MATCHED / "plan.npz"
OUT = HERE / "out" / "relief80_groups_matched.json"
OBJECTS = (("route_clock", "sum2"), ("flight", "sum2_flight"), ("route", "sum2_route"))  # object of alpha.OBJECTS, array of the cache
KINDS = ("S*", "A*")  # kind 0: windows of S for the stretches of A; kind 1: windows of A for the stretches of G
OBJECT_SUFFIX = {"route_clock": "", "flight": "_flight", "route": "_route"}
_JOB = {}


# --- the stretches --------------------------------------------------------------------------------------------------------------------

def read_stretches(files=None):
    """Arrays over the stretches of the cache in their order: flight_id, pilot, block, piece, t0, T, population, and the terrain (lowland, low, high) and the
    opening class (returned, between, open, unknown) of the flight, with the span (a, b) of the flight in the cache."""
    files = files or load.files()
    meta = load.read_meta(files)
    m = {k: meta[k] for k in ("flight_id", "pilot", "date", "block", "piece", "T", "population")}
    m["t0"] = np.concatenate([np.load(f)["t0"] for f in files]).astype(float)
    ranges = selection.piece_ranges(load.STEP1 / load.STEP1_NAME)
    label = pd.Series(ranges["range"].to_numpy(), index=ranges["flight_id"].to_numpy(np.int64) * load.PIECE_KEY + ranges["piece"].to_numpy(np.int64))
    key = m["flight_id"].astype(np.int64) * load.PIECE_KEY + m["piece"].astype(np.int64)
    m["terrain"] = pd.Series(label.reindex(key).to_numpy()).str.split("/").str[0].to_numpy()
    rho = pd.read_parquet(load.OPENING_TABLE, columns=["flight_id", "opening_class"]).set_index("flight_id")["opening_class"]
    m["cls"] = rho.reindex(m["flight_id"]).fillna("unknown").to_numpy()
    m["in_population"] = load.in_population(m["flight_id"])  # motion's flights only (the manifest); a flight is inside or outside whole, so the span (a, b) below is not affected
    m["a"], m["b"] = spans(m["flight_id"], m["t0"], m["T"])
    return m


def spans(flight_id, t0, T):
    """(a, b) per stretch: the first start and the last end of the stretches of its flight (the post-departure span, in the cache)."""
    ids, inv = np.unique(flight_id, return_inverse=True)
    inv = inv.ravel()
    a = np.full(len(ids), np.inf)
    b = np.full(len(ids), -np.inf)
    np.minimum.at(a, inv, t0)
    np.maximum.at(b, inv, t0 + T)
    return a[inv], b[inv]


# --- the draws ------------------------------------------------------------------------------------------------------------------------

def clip_window(start, t0, T_stretch, T):
    """Start of a window of T s as near as possible to `start` inside the stretches [t0, t0 + T_stretch] (whole seconds)."""
    return np.rint(np.clip(start, t0, t0 + T_stretch - T))


def pick(rng, pool, targets, m, f):
    """For each row of `targets` a stretch of `pool` (rows of m) that is at least as long, and the start of the window of its length in it: among TRIES
    random eligible stretches the first whose clipped position is within TOL_F of the target position f, else the closest. Returns (source row or -1 if none is
    long enough, window start, distance of the position)."""
    pool = pool[np.argsort(m["T"][pool], kind="stable")]
    pT = m["T"][pool]
    n = len(targets)
    T, ft = m["T"][targets], f[targets]
    lo = np.searchsorted(pT, T, side="left")
    src, w0, dev = np.full(n, -1), np.zeros(n), np.full(n, np.inf)
    todo = np.flatnonzero(lo < len(pool))
    for _ in range(TRIES):
        if not len(todo):
            break
        cand = pool[lo[todo] + (rng.random(len(todo)) * (len(pool) - lo[todo])).astype(int)]
        a, b = m["a"][cand], m["b"][cand]
        w = clip_window(a + ft[todo] * (b - a), m["t0"][cand], m["T"][cand], T[todo])
        d = np.abs((w - a) / (b - a) - ft[todo])
        better = d < dev[todo]
        j = todo[better]
        src[j], w0[j], dev[j] = cand[better], w[better], d[better]
        todo = todo[dev[todo] > TOL_F]
    return src, w0, dev


def same_flight(g_rows, a_by_flight, m):
    """For each G stretch the A stretch of its own flight that is at least as long and whose window nearest to the G stretch is the closest in time:
    (source row or -1, window start, distance in fractions of the span)."""
    src, w0, dev = np.full(len(g_rows), -1), np.zeros(len(g_rows)), np.full(len(g_rows), np.inf)
    for i, g in enumerate(g_rows):
        rows = a_by_flight.get(m["flight_id"][g])
        if rows is None:
            continue
        rows = rows[m["T"][rows] >= m["T"][g]]
        if not len(rows):
            continue
        w = clip_window(m["t0"][g], m["t0"][rows], m["T"][rows], m["T"][g])
        d = np.abs(w - m["t0"][g])
        j = int(np.argmin(d))
        src[i], w0[i], dev[i] = rows[j], w[j], d[j] / (m["b"][g] - m["a"][g])
    return src, w0, dev


def group_rows(key, rows):
    """(keys, list of the rows of each key) for the rows with that key."""
    order = np.argsort(key, kind="stable")
    keys, start = np.unique(key[order], return_index=True)
    return keys, np.split(rows[order], start[1:])


def make_plan(m, seed=SEED):
    """The windows: arrays kind (0 S* of an A stretch, 1 A* of a G stretch), target (row of the stretch), source (row of the stretch it is cut from), start, T,
    deviation of the position, same_flight. Targets with no stretch long enough in their terrain x class have no window (counted in `unmatched`)."""
    rng = np.random.default_rng(seed)
    f = (m["t0"] - m["a"]) / (m["b"] - m["a"])
    P = m["population"]
    out = {k: [] for k in ("kind", "target", "source", "start", "T", "dev", "same_flight")}
    unmatched = {}
    a_rows = np.flatnonzero(P == 1)
    a_by_flight = {int(k): v for k, v in zip(*group_rows(m["flight_id"][a_rows], a_rows))}
    for terr in TERRAINS:
        for cl in CLASSES:
            cell = (m["terrain"] == terr) & (m["cls"] == cl)
            for kind, (tp, pp) in enumerate(((1, 0), (2, 1))):
                targets, pool = np.flatnonzero(cell & (P == tp)), np.flatnonzero(cell & (P == pp))
                if not len(targets):
                    continue
                if kind == 1:  # A* of a G stretch: its own flight first
                    src, w0, dev = same_flight(targets, a_by_flight, m)
                    same = src >= 0
                    rest = np.flatnonzero(~same)
                    s2, w2, d2 = pick(rng, pool, targets[rest], m, f) if len(rest) and len(pool) else (np.full(len(rest), -1), np.zeros(len(rest)), np.full(len(rest), np.inf))
                    src[rest], w0[rest], dev[rest] = s2, w2, d2
                else:
                    same = np.zeros(len(targets), bool)
                    src, w0, dev = pick(rng, pool, targets, m, f) if len(pool) else (np.full(len(targets), -1), np.zeros(len(targets)), np.full(len(targets), np.inf))
                ok = src >= 0
                unmatched[f"{KINDS[kind]}/{terr}/{cl}"] = int((~ok).sum())
                for k, v in (("kind", np.full(ok.sum(), kind)), ("target", targets[ok]), ("source", src[ok]), ("start", w0[ok]), ("T", m["T"][targets[ok]]),
                             ("dev", dev[ok]), ("same_flight", same[ok])):
                    out[k].append(v)
    plan = {k: np.concatenate(v) for k, v in out.items()}
    plan["win_id"] = np.arange(len(plan["kind"]))
    plan["flight"] = m["flight_id"][plan["source"]]
    return plan, unmatched


def dmax_flights(m):
    """The flights whose farthest point is measured: those with a stretch of A or G in low or high mountains."""
    keep = (m["population"] > 0) & np.isin(m["terrain"], HALF_TERRAINS)
    return np.unique(m["flight_id"][keep])


# --- the windows ----------------------------------------------------------------------------------------------------------------------

def window_sums(xy, glide):
    """(n, sum2, sum2_flight, sum2_route, n_glides) of the window of fixes xy with glide flags, as run_group.route_sums; None if the window has no route or no glide."""
    made = piece_objects(xy, glide)
    if made is None or made[1]["n_glides"] < run_group.MIN_GLIDES:
        return None
    objects, info = made
    n = np.where(sums.LAGS <= len(xy) - 1, len(xy) - sums.LAGS, 0)
    two = []
    for name in ("route_clock", "flight", "route"):
        s = np.zeros(len(sums.LAGS))
        for j in np.flatnonzero(n > 0):
            d = sums.increments(objects[name], int(sums.LAGS[j]))
            s[j] = (d * d).sum()
        two.append(s)
    return n, two[0], two[1], two[2], info["n_glides"]


def read_flight(row, runs):
    """As run_group.read_flight (copied), and the time of the fix farthest from the first one: (pieces, t_dmax); None if the pre-processing drops the flight."""
    read = pieces.read_fixes(selection.TRACKS / row.path)
    if read is None:
        return None
    t, xy, segment, info = read
    shift = info["t_takeoff"] if np.isnan(row.shift) else row.shift
    t_dmax = float(t[int(np.argmax(np.hypot(*(xy - xy[0]).T)))])
    out = []
    for seg in np.unique(segment):
        s = segment == seg
        r = runs[runs["segment_id"] == seg].sort_values("t_start")
        starts, ends = r["t_start"].to_numpy(), r["t_end"].to_numpy()
        is_glide = (r["phase"] == pieces.GLIDE).to_numpy().astype(int)
        for idx, grid, pos in pieces.grid_pieces(t[s], xy[s], row.sampling_s):
            ts = t[s][idx]
            real = pieces.fix_states(ts - shift, starts, ends, is_glide) if len(r) else np.full(len(ts), -1)
            if (real < 0).any():
                continue
            out.append(dict(t0=float(grid[0]), xy=pos, glide=pieces.grid_states(ts, real, grid) == 1))
    return out, t_dmax


def cut_window(found, start, T):
    """(xy, glide) of the window [start, start + T] of the pieces `found`, or None if no piece holds it."""
    for p in found:
        i = int(round(start - p["t0"]))
        if i >= 0 and i + T < len(p["xy"]):
            return p["xy"][i:i + T + 1], p["glide"][i:i + T + 1]
    return None


def process_job(job):
    """One file of the window cache: for the flights of `rows` the sums of their windows (`wins`: win_id, start, T) and their t_dmax."""
    path, rows, wins = job
    t0 = time.time()
    runs = read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    K = len(sums.LAGS)
    rec, fl_id, fl_dmax, errors = [], [], [], 0
    for row in rows.itertuples():
        try:
            got = read_flight(row, runs.get(row.flight_id, empty))
        except Exception as e:
            errors += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            continue
        if got is None:
            continue
        found, t_dmax = got
        fl_id.append(row.flight_id)
        fl_dmax.append(t_dmax)
        for w, s, T in wins.get(row.flight_id, ()):
            win = cut_window(found, s, int(T))
            res = window_sums(*win) if win else None
            if res is not None:
                rec.append((w, row.flight_id, T, *res))
    z = {"win_id": np.array([r[0] for r in rec], np.int64), "flight_id": np.array([r[1] for r in rec], np.int64), "T": np.array([r[2] for r in rec], float),
         "n": np.array([r[3] for r in rec], np.int32).reshape(-1, K), "sum2": np.array([r[4] for r in rec]).reshape(-1, K),
         "sum2_flight": np.array([r[5] for r in rec]).reshape(-1, K), "sum2_route": np.array([r[6] for r in rec]).reshape(-1, K),
         "n_glides": np.array([r[7] for r in rec], np.int32), "fl_id": np.array(fl_id, np.int64), "fl_t_dmax": np.array(fl_dmax, float),
         "stat_errors": np.array(errors), "stat_flights": np.array(len(rows)), "stat_seconds": np.array(time.time() - t0)}
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **z)
    tmp.replace(path)
    return path.name, len(rows), len(rec), time.time() - t0


def stage_plan():
    m = read_stretches()
    plan, unmatched = make_plan(m)
    MATCHED.mkdir(parents=True, exist_ok=True)
    flights = np.unique(np.r_[plan["flight"], dmax_flights(m)])
    np.savez_compressed(PLAN, **plan, read_flights=flights)
    q = match_quality(m, plan)
    print(json.dumps({"windows": len(plan["kind"]), "flights_to_read": len(flights), "unmatched": {k: v for k, v in unmatched.items() if v}, **q}, default=float))
    (MATCHED / "unmatched.json").write_text(json.dumps(unmatched))


def match_quality(m, plan):
    """The medians of T and of the position of the targets and of their windows, the share of A* from the flight of the G stretch, and the mean distance of position."""
    f = (m["t0"] - m["a"]) / (m["b"] - m["a"])
    out = {}
    for k, name in enumerate(KINDS):
        s = plan["kind"] == k
        pos = (plan["start"][s] - m["a"][plan["source"][s]]) / (m["b"][plan["source"][s]] - m["a"][plan["source"][s]])
        out[name] = {"windows": int(s.sum()), "median_T_target": float(np.median(plan["T"][s])), "median_T_source_stretch": float(np.median(m["T"][plan["source"][s]])),
                     "mean_position_target": float(f[plan["target"][s]].mean()), "mean_position_window": float(pos.mean()),
                     "median_position_distance": float(np.median(plan["dev"][s])), "share_within_tol": float((plan["dev"][s] <= TOL_F).mean()),
                     "share_same_flight": float(plan["same_flight"][s].mean())}
    return out


def write_parameters(tot):
    dirty = " (uncommitted changes)" if git(run_group.LAB, "status", "--porcelain", "--untracked-files=no") else ""
    (MATCHED / "PARAMETERS.md").write_text(f"""# Matched windows for the S* and A* controls of the groups paper

Written by `xc-lab/analyses/motion/group/matched.py --stage windows` on {time.strftime("%Y-%m-%d %H:%M")}; xc-lab `{git(run_group.LAB, "rev-parse", "--short", "HEAD")}`{dirty}.

- **Source.** The group cache `{run_group.CACHE / NAME}` (stretches S, A, G of the departure-cut pieces); this cache is its controls, not a replacement.
- **Plan.** `plan.npz` (seed {SEED}, TOL_F {TOL_F}, TRIES {TRIES}): one window of S for each A stretch (S*, kind 0) and one window of A for each G stretch (A*, kind 1) of the
  same terrain x opening class, of the same duration T and at the same fraction of the post-departure span of its flight; A* from the A stretches of the same flight when one
  is long enough. See the docstring of `matched.py`.
- **Files.** `chunk_<n>.npz`, {CHUNK} flights each (sorted by id, the flights of `read_flights`): win_id (row of the plan), flight_id of the source, T, n, sum2 (route + clock),
  sum2_flight, sum2_route (as run_group.py: windows x lags of `sums.LAGS`), n_glides, and per flight fl_id, fl_t_dmax (file clock, time of the fix farthest from the first fix,
  all flights read). A window with no route or no glide is absent.
- **Run.** {json.dumps(tot)}.
""")


def stage_windows(workers, sample):
    plan = dict(np.load(PLAN))
    table, _ = selection.selected()
    table = table.set_index("flight_id", drop=False)
    flights = plan["read_flights"]
    flights = flights[np.isin(flights, table.index)]
    by_flight = {}
    for w, fl, s, T in zip(plan["win_id"], plan["flight"], plan["start"], plan["T"]):
        by_flight.setdefault(int(fl), []).append((int(w), float(s), float(T)))
    jobs = []
    for i, a in enumerate(range(0, len(flights), CHUNK)):
        ids = flights[a:a + CHUNK]
        jobs.append((MATCHED / f"chunk_{i:05d}.npz", table.loc[ids].reset_index(drop=True), {int(f): by_flight.get(int(f), []) for f in ids}))
    todo = [j for j in jobs if not j[0].exists()]
    if sample:
        todo = todo[:sample]
    print(f"{len(flights)} flights, {len(jobs)} chunks, {len(todo)} to do, {workers} workers -> {MATCHED}", flush=True)
    t0 = time.time()
    if workers == 1:
        results, pool = map(process_job, todo), None
    else:
        pool = Pool(workers)
        results = pool.imap_unordered(process_job, todo)
    for k, (name, nf, nw, s) in enumerate(results, 1):
        print(f"{name}: {nf} flights, {nw} windows, {s:.0f} s; {k}/{len(todo)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()
    files = sorted(MATCHED.glob("chunk_*.npz"))
    if len(files) == len(jobs):
        z = [np.load(f) for f in files]
        write_parameters({"chunks": len(files), "windows": int(sum(len(x["win_id"]) for x in z)), "flights_read": int(sum(len(x["fl_id"]) for x in z)),
                          "errors": int(sum(x["stat_errors"] for x in z)), "cpu_hours": float(sum(x["stat_seconds"] for x in z) / 3600)})


# --- the analysis ---------------------------------------------------------------------------------------------------------------------

def read_windows(plan):
    """The windows of the cache as arrays over the rows of the plan (the ones with no sums have ok False) and the t_dmax of the flights read (Series by flight id)."""
    P, K = len(plan["kind"]), len(sums.LAGS)
    d = {"flight_id": np.zeros(P, np.int64), "T": np.zeros(P), "n": np.zeros((P, K), np.int32), "sum2": np.zeros((P, len(OBJECTS), K)), "ok": np.zeros(P, bool)}
    fl_id, fl_dmax = [], []
    for f in sorted(MATCHED.glob("chunk_*.npz")):
        z = np.load(f)
        w = z["win_id"]
        d["flight_id"][w], d["T"][w], d["n"][w], d["ok"][w] = z["flight_id"], z["T"], z["n"], True
        d["sum2"][w] = np.stack([z[a] for _, a in OBJECTS], 1)
        fl_id.append(z["fl_id"])
        fl_dmax.append(z["fl_t_dmax"])
    return d, pd.Series(np.concatenate(fl_dmax), index=np.concatenate(fl_id))


def read_main(files):
    """The sums of every stretch of the cache as aggregate.stream reads them (one dict, in memory)."""
    parts = [{"flight_id": z["flight_id"], "n": z["n"], "T": z["T"], "sum2": np.stack([z[a] for _, a in OBJECTS], 1)} for z in map(np.load, files)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def chain(data, cell, counts, n_cells):
    """alpha* (draws, lags, objects) and the stretches and flights entering each lag of the stretches of `data` with cell >= 0 (alpha.chain, data in memory)."""
    M, Mc, _, pieces_, flights = aggregate.stream(["memory"], cell, np.empty(0, int), np.inf, load.SUPPORT, n_cells, len(OBJECTS), lambda f: data)
    R, _ = aggregate.weighted(counts, M, Mc, np.empty(0, int))
    logs = aggregate.chain(R, flights, load.MIN_FLIGHTS, len(OBJECTS))
    return aggregate.alpha_of(logs), pieces_, flights


def subset_masks(m):
    """{name: boolean mask of the stretches}: each terrain, and each terrain x class of SUBSET_CLASSES (as the folders of out/relief80)."""
    out = {}
    for t in TERRAINS:
        for c in SUBSET_CLASSES:
            out[t if c == "all" else f"{t}_{c}"] = (m["terrain"] == t) & ((m["cls"] == c) | (c == "all")) & m["in_population"]
    return out


def gap_quote(draws, a, b, suffix=""):
    K = min(draws[a].shape[1], draws[b].shape[1])
    return K, twoway.quote(draws[a][:, :K] - draws[b][:, :K])


def run_subset(name, inside, m, main, win, plan, t_dmax, meta):
    """The alpha* of every population and the gaps of one subset."""
    meta = {**meta, "inside": inside}
    cell, pilot, block, counts = load.cells(meta)
    n_cells = len(pilot)
    P = m["population"]
    pops = {}  # name -> (data, cell)
    for i, k in enumerate(pop.NAMES):
        pops[k] = (main, np.where(P == i, cell, -1))
    for kind, k in enumerate(KINDS):
        sel = (plan["kind"] == kind) & win["ok"] & inside[plan["target"]]
        pops[k] = (win, np.where(sel, cell[plan["source"]], -1))
    half = {}
    if name.split("_")[0] in HALF_TERRAINS:
        mid = m["t0"] + m["T"] / 2
        d = t_dmax.reindex(m["flight_id"]).to_numpy()
        for h, side in (("before", mid < d), ("after", mid >= d)):
            for i, k in ((1, "A"), (2, "G")):
                pops[f"{k}_{h}"] = (main, np.where((P == i) & side & ~np.isnan(d), cell, -1))
        half = {"stretches_straddling_dmax": int((inside & (P > 0) & (m["t0"] < d) & (m["t0"] + m["T"] > d)).sum()),
                "stretches_without_dmax": int((inside & (P > 0) & np.isnan(d)).sum())}
    per, draws = {}, {}
    for k, (data, c) in pops.items():
        alpha, pieces_, flights = chain(data, c, counts, n_cells)
        K = alpha.shape[1]
        per[k] = {"stretches": int((c >= 0).sum()), "lags": sums.LAGS[:K].tolist(), "last_lag": int(sums.LAGS[K - 1]), "flights_at_last_lag": int(flights[K - 1]),
                  "median_T_s": float(np.median(data["T"][c >= 0])) if (c >= 0).any() else None}
        for o, (obj, _) in enumerate(OBJECTS):
            draws[k, obj] = alpha[:, :, o]
            per[k].setdefault("alpha", {})[obj] = twoway.quote(alpha[:, :, o])
    pairs = [("A", "S"), ("A", "S*"), ("S*", "S"), ("G", "A"), ("G", "A*"), ("A*", "A")]
    if half:
        pairs += [("G_before", "A_before"), ("G_after", "A_after")]
    gaps = {}
    for obj, _ in OBJECTS:
        gaps[obj] = {}
        for a, b in pairs:
            K = min(draws[a, obj].shape[1], draws[b, obj].shape[1])
            q = twoway.quote(draws[a, obj][:, :K] - draws[b, obj][:, :K])
            gaps[obj][f"{a}-{b}"] = summary_sag.gap_summary(sums.LAGS[:K], q)
    return {"stretches": {k: v["stretches"] for k, v in per.items()}, "population": per, "gap": gaps, **half}


def stage_analyze():
    files = load.files()
    m = read_stretches(files)
    meta = {k: m[k] for k in ("flight_id", "pilot", "block", "T", "population", "piece")}
    plan = dict(np.load(PLAN))
    win, t_dmax = read_windows(plan)
    main = read_main(files)
    quality = match_quality(m, plan)
    res = {"params": {"seed": SEED, "tol_f": TOL_F, "tries": TRIES, "min_flights": load.MIN_FLIGHTS, "n_boot": load.N_BOOT, "support": load.SUPPORT,
                      "cache": str(MATCHED), "group_cache": str(run_group.CACHE / NAME), "objects": [o for o, _ in OBJECTS], "at_lags": list(summary_sag.AT_LAGS),
                      "dmax": "a stretch is before the farthest point of its flight from the first fix when its middle is, after otherwise"},
           "matching": {"quality": quality, "unmatched": json.loads((MATCHED / "unmatched.json").read_text()),
                        "windows_without_sums": {k: int(((plan["kind"] == i) & ~win["ok"]).sum()) for i, k in enumerate(KINDS)}},
           "subsets": {}}
    for name, inside in subset_masks(m).items():
        t0 = time.time()
        res["subsets"][name] = run_subset(name, inside, m, main, win, plan, t_dmax, meta)
        g = res["subsets"][name]["gap"]["flight"]
        print(name, {k: (None if not v["at"]["3000"] else round(v["at"]["3000"]["value"], 3)) for k, v in g.items()}, f"{time.time() - t0:.0f} s", flush=True)
    OUT.write_text(json.dumps(res))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=("plan", "windows", "analyze"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--sample", type=int, help="windows stage: only this many chunks")
    args = p.parse_args()
    if args.stage == "plan":
        stage_plan()
    elif args.stage == "windows":
        stage_windows(args.workers, args.sample)
    else:
        stage_analyze()


if __name__ == "__main__":
    main()
