"""Windows for the groups outline v3: carry-over windows around the G stretches, and the direction memory and the turn-backs of the equal windows.

Only the flights that have at least one G stretch are read (the others cannot be paired). One plan, four kinds of window of L seconds, all cut from stretches of the
group cache (equal_windows.py machinery: same grid, same cut, same sums):

  kind 0  the equal windows of equal_windows.py (plan.npz, one per stretch with T >= L, seeded position) of the A and G stretches of these flights, all L in equal_windows.LS
  kind 1  "before": the A window of L s that ends where a G stretch starts, in the A stretch that is its immediate predecessor (same flight and piece), if it lasts L s or more
  kind 2  "after": the A window of L s that starts where a G stretch ends, in its immediate successor
  kind 3  "far": a window of an A stretch at least FAR_S from every G stretch of its flight (the window and the G stretch are FAR_S apart), one per A stretch that has room,
          its start uniform over the room (seeded)
  kinds 1-3 for L in CARRY_LS.

For every window: the sums of the squared increments of the flight, route + clock and route at uniform speed (as matched.window_sums, so kind 0 repeats the
sums of the equal cache), the sums of the heading memory of the route in arc length (corr.direction_sums) with the route length of the window, and the turn-backs of
its track (unified/turnbacks.py: coarse route d0 = 500 m, chords W = 3 km, >= 120 deg, merge within W; the count of turn-backs inside the window and the length of its
coarse route).

    common/memguard.sh 1 uv run python -m analyses.motion.group.v3_windows --stage plan
    common/memguard.sh 4 uv run python -m analyses.motion.group.v3_windows --stage windows --workers 4
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("MOTION_POPULATION", "relief80")

import argparse
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from analyses.motion.decomposition import selection, sums
from analyses.motion.decomposition.objects import piece_objects
from analyses.motion.decomposition.run_objects import read_runs
from analyses.motion.group import equal_windows as ew
from analyses.motion.group import matched, run_group
from analyses.motion.model import corr
from analyses.motion.unified import turnbacks as tb

SEED = 20261212
CARRY_LS = (1000, 2000)
FAR_S = 3600.0  # s; a far window is at least this far from every G stretch of its flight
ADJACENT_S = 1.0  # s; two stretches are consecutive when the second starts within this of the end of the first
KINDS = ("equal", "before", "after", "far")
V3 = run_group.CACHE / f"v3_{run_group.NAME}_seed{SEED}_L{'-'.join(map(str, CARRY_LS))}_far{int(FAR_S)}"
PLAN = V3 / "plan.npz"
CHUNK = matched.CHUNK
NAMES_2 = ("sum2", "sum2_flight", "sum2_route")


# --- the plan -------------------------------------------------------------------------------------------------------------------------

def adjacent(m):
    """Boolean over the rows i of the stretches (sorted by flight, piece, t0): row i + 1 follows row i in the same flight and piece, with no gap (length len - 1)."""
    return ((m["flight_id"][1:] == m["flight_id"][:-1]) & (m["piece"][1:] == m["piece"][:-1])
            & (np.abs(m["t0"][1:] - (m["t0"][:-1] + m["T"][:-1])) <= ADJACENT_S))


def near_windows(m, Ls):
    """The kinds 1 and 2: dict kind -> arrays L, row (the A stretch it is cut from), start, g_row (the G stretch it touches)."""
    P, T, t0 = m["population"], m["T"], m["t0"]
    adj = adjacent(m)
    out = {1: {k: [] for k in ("L", "row", "start", "g_row")}, 2: {k: [] for k in ("L", "row", "start", "g_row")}}
    g = np.flatnonzero(P == 2)
    before = g[(g > 0)]
    before = before[adj[before - 1] & (P[before - 1] == 1)]
    after = g[g < len(P) - 1]
    after = after[adj[after] & (P[after + 1] == 1)]
    for L in Ls:
        b = before[T[before - 1] >= L]
        a = after[T[after + 1] >= L]
        for kind, rows, a_row, start in ((1, b, b - 1, t0[b] - L), (2, a, a + 1, t0[a + 1])):
            o = out[kind]
            o["L"].append(np.full(len(rows), L))
            o["row"].append(a_row)
            o["start"].append(np.rint(start))
            o["g_row"].append(rows)
    return {k: {c: np.concatenate(v) for c, v in d.items()} for k, d in out.items()}


def far_start(lo, hi, g0, g1, L, far, u):
    """Start of a far window: `u` (0..1) of the way along the part of [lo, hi] (the starts that keep the window inside its stretch) where the window [s, s + L] is at least
    `far` from every G stretch [g0_i, g1_i] (arrays): s + L <= g0 - far or s >= g1 + far. None when that part is empty (shorter than 1 s)."""
    cut = sorted(zip(g0 - far - L, g1 + far))  # forbidden open intervals of starts
    segs, cursor = [], lo
    for a, b in cut:
        if a > cursor:
            segs.append((cursor, min(a, hi)))
        cursor = max(cursor, b)
        if cursor > hi:
            break
    if cursor <= hi:
        segs.append((cursor, hi))
    segs = [(a, b) for a, b in segs if b - a >= 1]
    if not segs:
        return None
    room = np.array([b - a for a, b in segs])
    x = u * room.sum()
    j = int(np.searchsorted(np.cumsum(room), x, side="right"))
    j = min(j, len(segs) - 1)
    return segs[j][0] + (x - (np.cumsum(room)[j] - room[j]))


def far_windows(m, Ls, seed=SEED, far=FAR_S):
    """The kind 3: arrays L, row (the A stretch), start; one per A stretch with room, for each L."""
    P, T, t0 = m["population"], m["T"], m["t0"]
    fl = m["flight_id"]
    g_by_flight = {}
    for r in np.flatnonzero(P == 2):
        g_by_flight.setdefault(int(fl[r]), []).append(r)
    out = {k: [] for k in ("L", "row", "start")}
    for L in Ls:
        rng = np.random.default_rng([seed, L])
        rows = np.flatnonzero((P == 1) & (T >= L))
        u = rng.random(len(rows))
        for r, ui in zip(rows, u):
            gs = g_by_flight.get(int(fl[r]))
            if not gs:
                continue
            gs = np.array(gs)
            s = far_start(t0[r], t0[r] + T[r] - L, t0[gs], t0[gs] + T[gs], L, far, ui)
            if s is not None:
                out["L"].append(L)
                out["row"].append(r)
                out["start"].append(np.rint(s))
    return {"L": np.array(out["L"], np.int64), "row": np.array(out["row"], np.int64), "start": np.array(out["start"], float)}


def make_plan(m, eq):
    """The plan of the module: arrays kind, L, start, row, g_row (-1 for kinds 0 and 3), eq_win (row of the equal plan for kind 0, else -1), flight, win_id."""
    P = m["population"]
    has_g = np.isin(m["flight_id"], np.unique(m["flight_id"][P == 2]))
    k0 = has_g[eq["row"]] & (P[eq["row"]] > 0)
    parts = [dict(kind=0, L=eq["L"][k0], start=eq["start"][k0], row=eq["row"][k0], g_row=-1, eq_win=eq["win_id"][k0])]
    near = near_windows(m, CARRY_LS)
    for k in (1, 2):
        parts.append(dict(kind=k, **near[k], eq_win=-1))
    f = far_windows(m, CARRY_LS)
    parts.append(dict(kind=3, **f, g_row=-1, eq_win=-1))
    plan = {}
    for c in ("kind", "L", "start", "row", "g_row", "eq_win"):
        plan[c] = np.concatenate([np.broadcast_to(np.asarray(p[c]), len(p["row"])) for p in parts])
    plan["win_id"] = np.arange(len(plan["kind"]))
    plan["flight"] = m["flight_id"][plan["row"]]
    return plan


def stage_plan():
    m = ew.read_stretches()
    eq = dict(np.load(ew.PLAN))
    plan = make_plan(m, eq)
    V3.mkdir(parents=True, exist_ok=True)
    flights = np.unique(plan["flight"])
    np.savez_compressed(PLAN, **plan, read_flights=flights)
    print(json.dumps({"flights_to_read": len(flights), "windows": {KINDS[k]: {int(L): int(((plan["kind"] == k) & (plan["L"] == L)).sum()) for L in ew.LS} for k in range(4)}}))


# --- the windows ----------------------------------------------------------------------------------------------------------------------

def window_v3(xy, glide):
    """The record of one window of fixes xy with glide flags: (n, sum2, sum2_flight, sum2_route, dir_num, dir_cnt, route length, n turn-backs, coarse length, n_glides),
    or None if it has no route or no glide (as matched.window_sums)."""
    made = piece_objects(xy, glide)
    if made is None or made[1]["n_glides"] < run_group.MIN_GLIDES:
        return None
    objects, info = made
    n, two, num, cnt = run_group.route_sums(objects)
    x, y = np.ascontiguousarray(xy[:, 0], float), np.ascontiguousarray(xy[:, 1], float)
    k = tb.coarse(None, x, y)
    px, py = x[k], y[k]
    n_tb = len(tb.turnbacks(px, py)[0]) if len(k) >= 3 else 0
    clen = float(tb.arc(px, py)[-1]) if len(k) >= 2 else 0.0
    return n, two["sum2"], two["sum2_flight"], two["sum2_route"], num, cnt, info["L"], n_tb, clen, info["n_glides"]


def process_job(job):
    """One file of the cache: the records of the windows (`wins`: win_id, start, L per flight) of the flights of `rows`."""
    path, rows, wins = job
    t0 = time.time()
    runs = read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    K, Kd = len(sums.LAGS), len(corr.KS)
    rec, errors = [], 0
    for row in rows.itertuples():
        try:
            got = matched.read_flight(row, runs.get(row.flight_id, empty))
        except Exception as e:
            errors += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            continue
        if got is None:
            continue
        found, _ = got
        for w, s, L in wins.get(row.flight_id, ()):
            win = matched.cut_window(found, s, int(L))
            res = window_v3(*win) if win else None
            if res is not None:
                rec.append((w, row.flight_id, L, *res))
    z = {"win_id": np.array([r[0] for r in rec], np.int64), "flight_id": np.array([r[1] for r in rec], np.int64), "T": np.array([r[2] for r in rec], float),
         "n": np.array([r[3] for r in rec], np.int32).reshape(-1, K), "sum2": np.array([r[4] for r in rec]).reshape(-1, K),
         "sum2_flight": np.array([r[5] for r in rec]).reshape(-1, K), "sum2_route": np.array([r[6] for r in rec]).reshape(-1, K),
         "dir_num": np.array([r[7] for r in rec]).reshape(-1, Kd), "dir_cnt": np.array([r[8] for r in rec], np.int32).reshape(-1, Kd),
         "route_L": np.array([r[9] for r in rec], float), "n_tb": np.array([r[10] for r in rec], np.int16), "coarse_len": np.array([r[11] for r in rec], np.float32),
         "n_glides": np.array([r[12] for r in rec], np.int32), "stat_errors": np.array(errors), "stat_flights": np.array(len(rows)), "stat_seconds": np.array(time.time() - t0)}
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **z)
    tmp.replace(path)
    return path.name, len(rows), len(rec), time.time() - t0


def stage_windows(workers, sample):
    plan = dict(np.load(PLAN))
    table, _ = selection.selected()
    table = table.set_index("flight_id", drop=False)
    flights = plan["read_flights"]
    flights = flights[np.isin(flights, table.index)]
    by_flight = {}
    for w, fl, s, L in zip(plan["win_id"], plan["flight"], plan["start"], plan["L"]):
        by_flight.setdefault(int(fl), []).append((int(w), float(s), float(L)))
    jobs = []
    for i, a in enumerate(range(0, len(flights), CHUNK)):
        ids = flights[a:a + CHUNK]
        jobs.append((V3 / f"chunk_{i:05d}.npz", table.loc[ids].reset_index(drop=True), {int(f): by_flight.get(int(f), []) for f in ids}))
    todo = [j for j in jobs if not j[0].exists()]
    if sample:
        todo = todo[:sample]
    print(f"{len(flights)} flights, {len(jobs)} chunks, {len(todo)} to do, {workers} workers -> {V3}", flush=True)
    t0 = time.time()
    if workers == 1:
        results, pool = map(process_job, todo), None
    else:
        pool = Pool(workers, maxtasksperchild=20)
        results = pool.imap_unordered(process_job, todo)
    for k, (name, nf, nw, s) in enumerate(results, 1):
        print(f"{name}: {nf} flights, {nw} windows, {s:.0f} s; {k}/{len(todo)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()
    files = sorted(V3.glob("chunk_*.npz"))
    if len(files) == len(jobs):
        z = [np.load(f) for f in files]
        write_parameters({"chunks": len(files), "windows": int(sum(len(x["win_id"]) for x in z)), "errors": int(sum(x["stat_errors"] for x in z)),
                          "cpu_hours": float(sum(x["stat_seconds"] for x in z) / 3600)})


def write_parameters(tot):
    dirty = " (uncommitted changes)" if matched.git(run_group.LAB, "status", "--porcelain", "--untracked-files=no") else ""
    (V3 / "PARAMETERS.md").write_text(f"""# Windows of the groups outline v3: carry-over around the G stretches, direction memory and turn-backs of the equal windows

Written by `xc-lab/analyses/motion/group/v3_windows.py --stage windows` on {time.strftime("%Y-%m-%d %H:%M")}; xc-lab `{matched.git(run_group.LAB, "rev-parse", "--short", "HEAD")}`{dirty}.

- **Source.** The group cache `{run_group.CACHE / run_group.NAME}` and the equal plan `{ew.EQUAL}` (kind 0); only the flights with at least one G stretch.
- **Plan.** `plan.npz` (seed {SEED}): kind 0 equal windows (L in {ew.LS}); kind 1 before, 2 after (A window of L s ending at the start / starting at the end of a G stretch, in the
  immediately adjacent A stretch), 3 far (A window at least {FAR_S:g} s from every G stretch of its flight) for L in {CARRY_LS}. See the docstring of `v3_windows.py`.
- **Files.** `chunk_<n>.npz`, {CHUNK} flights each: win_id (row of the plan), flight_id, T (= L), n, sum2, sum2_flight, sum2_route (windows x lags of `sums.LAGS`), dir_num, dir_cnt (heading memory
  of the route at `corr.KS`), route_L (route length of the window, m), n_tb (turn-backs of the window: coarse route 500 m, chords 3 km, 120 deg, merge 3 km), coarse_len (m), n_glides.
  A window with no route or no glide is absent.
- **Run.** {json.dumps(tot)}.
""")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=("plan", "windows"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--sample", type=int, help="windows stage: only this many chunks")
    args = p.parse_args()
    stage_plan() if args.stage == "plan" else stage_windows(args.workers, args.sample)


if __name__ == "__main__":
    main()
