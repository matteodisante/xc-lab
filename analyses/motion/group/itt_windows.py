"""Windows of the intent-to-treat design (groups outline, round-2 referee tests): start points every 5 min along each flight after its departure, whatever the state afterwards.

The equal windows of equal_windows.py are cut from inside one stretch (G or A), so a G window cannot contain a turn that the partner does not follow (it would end the
stretch) and the A windows come from shorter parent stretches. Here the start points are a clock grid, T_START_S apart from the departure (first exit beyond 3 km), and the
label of a start point is the state of the pilot AT THAT INSTANT, in the stretches of the run (populations.stretches: a leg goes whole to the state of its first second; S, G
of the run, and A = S of a flight that has a group); the window [t, t + L] is whatever follows, in one piece of the flight (a window that does not fit in the piece, i.e. a
flight that does not last to t + L, is absent). The windows are cut for all start points whose label is A or G in at least one of the runs RUNS (q = 0.1 the headline, 0.05 and
0.2 the contact checks), so the sums of a window are read once and each run only gives its labels.

Pieces: those of the group cache (the kept pieces of step 1, departure cut; the pair (flight, piece) is read from the cache chunks); the flight is read as run_group.read_flight.
Position of a window: its middle in the span [first kept second after the departure, last kept second] of the flight, stored as `fl_a`, `fl_b` per flight.

Per window: flight_id, piece (as the cache), start (file clock, s), L, label (windows x runs: 0 none or S, 1 A, 2 G), sum2, sum2_flight, sum2_route at the first K lags (those up to 0.8 L
of the longest L; a window of L s has n = L + 1 - lag pairs), dir_num / dir_cnt at the lags U_TARGET_M of the heading memory (the nearest of corr.KS), route_L, n_tb, coarse_len, n_glides
(v3_windows.window_v3). A window with no route or no glide is absent. Per flight: fl_id, fl_shift, fl_a, fl_b, fl_t_dep (file clock).

    common/memguard.sh 4 uv run python -m analyses.motion.group.itt_windows --stage windows --workers 3
    ITT_LS=4000 common/memguard.sh 4 uv run python -m analyses.motion.group.itt_windows --stage windows --workers 3     (L = 4000 s only, own cache)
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
from analyses.motion.decomposition.run_objects import read_runs
from analyses.motion.group import load, matched, run_group
from analyses.motion.group import populations as pop
from analyses.motion.group import v3_windows as vw
from analyses.motion.model import corr
from analyses.motion.paper import departure as dp

T_START_S = 300  # s, between two start points of a flight
LS = tuple(int(x) for x in os.environ.get("ITT_LS", "1000,2000").split(","))  # s, window lengths; ITT_LS=4000 builds the extra-length cache of the number freeze (its own folder)
RUNS = {"q0.1": selection.RUN, "q0.05": selection.RUN.parent / "d120_eh500_ez300_th45_g120_q0.05", "q0.2": selection.RUN.parent / "d120_eh500_ez300_th45_g120_q0.2"}
RUN_ORDER = tuple(RUNS)  # label column of the windows
U_TARGET_M = (1000, 3000, 10000)  # m, lags of the heading memory kept
K_LAGS = int((sums.LAGS <= 0.8 * max(LS)).sum())  # lags kept of the sums (up to 0.8 L of the longest window)
SUPPORT = load.SUPPORT


def cache_for(Ls):
    """The ITT cache folder of the window lengths `Ls`."""
    return run_group.CACHE / f"itt_{run_group.NAME}_step{T_START_S}_L{'-'.join(map(str, Ls))}"


ITT = cache_for(LS)
CHUNK = matched.CHUNK


def u_columns():
    """Indices of corr.KS of the lags nearest to U_TARGET_M."""
    U = corr.KS * corr.H_M
    return np.array([int(np.argmin(np.abs(np.log(U / u)))) for u in U_TARGET_M])


# --- the states of a run -------------------------------------------------------------------------------------------------------------

def load_run(run):
    """pop.load() for the grouping run `run` (a folder): ({flight_id: (a, b, code)}, set of flight ids that have a group, {flight_id: utc0})."""
    flights = pd.read_parquet(run / "flights.parquet", columns=["discipline", "flight_id", "utc0", "flight"])
    flights = flights[flights["discipline"] == "para"].astype({"flight_id": np.int64}).set_index("flight")
    member = pd.read_parquet(run / "membership.parquet", columns=["flight", "t_start", "t_end", "state"])
    member = member[member["state"] != "L"]
    utc0 = flights["utc0"].reindex(member["flight"]).to_numpy()
    member = member.assign(a=member["t_start"].to_numpy() - utc0, b=member["t_end"].to_numpy() - utc0,
                           code=member["state"].map(pop._CODE).to_numpy(np.int8)).sort_values(["flight", "a"], kind="stable")
    member = member[member["flight"].isin(flights.index)]
    ends = np.flatnonzero(np.r_[member["flight"].to_numpy()[1:] != member["flight"].to_numpy()[:-1], True])
    a, b, code, index = member["a"].to_numpy(), member["b"].to_numpy(), member["code"].to_numpy(), member["flight"].to_numpy()
    by_id = flights["flight_id"]
    states = {int(by_id[index[e]]): (a[s:e + 1], b[s:e + 1], code[s:e + 1]) for s, e in zip(np.r_[0, ends[:-1] + 1], ends)}
    summary = pd.read_parquet(run / "flight_summary.parquet", columns=["flight", "n_entries"]).set_index("flight")["n_entries"]
    grouped = set(by_id[summary.reindex(flights.index).to_numpy() > 0].tolist())
    return states, grouped, flights.set_index("flight_id")["utc0"].to_dict()


def label_at(cuts, idx, has_group):
    """Label (0 none or S, 1 A, 2 G) of the fix `idx` of a piece whose stretches are `cuts` (populations.stretches: [(state, i, j, mask)], sorted, legs sharing their end fix):
    the state of the stretch that starts at or before idx and ends at or after it (the later one at a shared fix)."""
    if not cuts:
        return np.zeros(len(idx), np.int8)
    starts = np.array([c[1] for c in cuts])
    ends = np.array([c[2] for c in cuts])
    states = np.array([c[0] for c in cuts])
    k = np.searchsorted(starts, idx, side="right") - 1
    inside = (k >= 0) & (idx <= ends[np.maximum(k, 0)])
    s = np.where(inside, states[np.maximum(k, 0)], pop.NONE)
    return np.where(s == pop.GROUP, 2, np.where((s == pop.SOLO) & has_group, 1, 0)).astype(np.int8)


def start_points(a, b, step=T_START_S):
    """Start points a, a + step, ... up to b (file clock)."""
    return a + step * np.arange(int(np.floor((b - a) / step)) + 1)


def flight_windows(found, kept, shift, t_dep, states, Ls=LS, step=T_START_S):
    """The windows of one flight: `found` the pieces (run_group.read_flight), `kept` the set of the piece numbers of the cache, `states` {run: (a, b, code, has_group)}.
    Returns (list of (piece, start, L, labels (len RUNS), xy, glide), (a, b)) with a, b the span of the kept cut pieces, or (None, None) if none is kept."""
    cut = []
    for j, p in enumerate(found):
        if j not in kept:
            continue
        c = dp.cut_piece(p["t0"], p["xy"], p["glide"], t_dep)
        if c is not None:
            cut.append((j, *c))
    if not cut:
        return None, None
    a = min(c[1] for c in cut)
    b = max(c[1] + len(c[2]) - 1 for c in cut)
    stretches = {r: [pop.stretches(c[3], c[1] - shift, st[0], st[1], st[2]) for c in cut] for r, st in states.items()}
    out = []
    for L in Ls:
        for t in (start_points(a, b - L, step) if b - L >= a else ()):
            for n, (j, s0, xy, glide) in enumerate(cut):
                idx = int(round(t - s0))
                if idx < 0 or idx + L > len(xy) - 1:
                    continue
                lab = np.array([label_at(stretches[r][n], np.array([idx]), states[r][3])[0] for r in RUN_ORDER], np.int8)
                if (lab > 0).any():
                    out.append((j, s0 + idx, L, lab, xy[idx:idx + L + 1], glide[idx:idx + L + 1]))
                break  # the pieces do not overlap: the first one that holds the window is the one
    return out, (a, b)


# --- the cache ------------------------------------------------------------------------------------------------------------------------

def process_job(job):
    """One file of the cache: the windows of the flights of `rows`. job = (path, rows, kept {flight: set of pieces}, states {flight: {run: (a, b, code, has_group)}})."""
    path, rows, kept, states = job
    t0 = time.time()
    runs = read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    ucol = u_columns()
    K = K_LAGS
    rec, fl, errors = [], [], 0
    for row in rows.itertuples():
        try:
            got = run_group.read_flight(row, runs.get(row.flight_id, empty))
            if got is None or np.isnan(got[2]):
                continue
            found, shift, t_dep = got
            wins, span = flight_windows(found, kept[row.flight_id], shift, t_dep, states[row.flight_id])
            if wins is None:
                continue
            fl.append((row.flight_id, shift, span[0], span[1], t_dep))
            for j, start, L, lab, xy, glide in wins:
                res = vw.window_v3(xy, glide)
                if res is not None:
                    n, s2, sf, sr, num, cnt, rl, ntb, clen, ng = res
                    rec.append((row.flight_id, j, start, L, lab, s2[:K], sf[:K], sr[:K], num[ucol], cnt[ucol], rl, ntb, clen, ng))
        except Exception as e:
            errors += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    c = list(zip(*rec)) if rec else [[]] * 14
    z = {"flight_id": np.array(c[0], np.int64), "piece": np.array(c[1], np.int32), "start": np.array(c[2], float), "L": np.array(c[3], np.int32),
         "label": np.array(c[4], np.int8).reshape(-1, len(RUN_ORDER)), "sum2": np.array(c[5]).reshape(-1, K), "sum2_flight": np.array(c[6]).reshape(-1, K),
         "sum2_route": np.array(c[7]).reshape(-1, K), "dir_num": np.array(c[8]).reshape(-1, len(ucol)), "dir_cnt": np.array(c[9], np.int32).reshape(-1, len(ucol)),
         "route_L": np.array(c[10], float), "n_tb": np.array(c[11], np.int16), "coarse_len": np.array(c[12], np.float32), "n_glides": np.array(c[13], np.int32),
         "fl_id": np.array([f[0] for f in fl], np.int64), "fl_shift": np.array([f[1] for f in fl], float), "fl_a": np.array([f[2] for f in fl], float),
         "fl_b": np.array([f[3] for f in fl], float), "fl_t_dep": np.array([f[4] for f in fl], float),
         "stat_errors": np.array(errors), "stat_flights": np.array(len(rows)), "stat_seconds": np.array(time.time() - t0)}
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **z)
    tmp.replace(path)
    return path.name, len(rows), len(rec), time.time() - t0


def kept_pieces():
    """{flight_id: set of piece numbers} of the pieces of the group cache (any population), and the flights' ids."""
    out = {}
    for f in load.files():
        z = np.load(f)
        for fid, pc in zip(z["flight_id"], z["piece"]):
            out.setdefault(int(fid), set()).add(int(pc))
    return out


def stage_windows(workers, chunks):
    kept = kept_pieces()
    runs = {r: load_run(p) for r, p in RUNS.items()}
    table, _ = selection.selected()
    table = table.set_index("flight_id", drop=False)
    grouped = set().union(*(runs[r][1] for r in RUN_ORDER))
    flights = np.array(sorted(f for f in kept if f in grouped and f in table.index))
    jobs = []
    for i, a in enumerate(range(0, len(flights), CHUNK)):
        ids = flights[a:a + CHUNK]
        st = {int(f): {r: (*runs[r][0][int(f)], int(f) in runs[r][1]) for r in RUN_ORDER if int(f) in runs[r][0]} for f in ids}
        for f, d in st.items():
            for r in RUN_ORDER:  # a flight outside a run has no state in it: all none
                d.setdefault(r, (np.zeros(0), np.zeros(0), np.zeros(0, np.int8), False))
        jobs.append((ITT / f"chunk_{i:05d}.npz", table.loc[ids].reset_index(drop=True), {int(f): kept[int(f)] for f in ids}, st))
    ITT.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not j[0].exists()]
    if chunks:
        todo = todo[:chunks]
    print(f"{len(flights)} flights, {len(jobs)} chunks, {len(todo)} to do, {workers} workers -> {ITT}", flush=True)
    t0 = time.time()
    if workers == 1:
        results, pool = map(process_job, todo), None
    else:
        pool = Pool(workers, maxtasksperchild=10)
        results = pool.imap_unordered(process_job, todo)
    for k, (name, nf, nw, s) in enumerate(results, 1):
        print(f"{name}: {nf} flights, {nw} windows, {s:.0f} s; {k}/{len(todo)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()
    files = sorted(ITT.glob("chunk_*.npz"))
    if len(files) == len(jobs):
        z = [np.load(f) for f in files]
        write_parameters({"chunks": len(files), "windows": int(sum(len(x["flight_id"]) for x in z)), "flights": int(sum(len(x["fl_id"]) for x in z)),
                          "errors": int(sum(x["stat_errors"] for x in z)), "cpu_hours": float(sum(x["stat_seconds"] for x in z) / 3600)})


def write_parameters(tot):
    dirty = " (uncommitted changes)" if matched.git(run_group.LAB, "status", "--porcelain", "--untracked-files=no") else ""
    (ITT / "PARAMETERS.md").write_text(f"""# Intent-to-treat windows of the groups outline (round-2 referee tests)

Written by `xc-lab/analyses/motion/group/itt_windows.py --stage windows` on {time.strftime("%Y-%m-%d %H:%M")}; xc-lab `{matched.git(run_group.LAB, "rev-parse", "--short", "HEAD")}`{dirty}.

- **Source.** The group cache `{run_group.CACHE / run_group.NAME}` (kept pieces, departure cut) and the grouping runs {json.dumps({r: str(p) for r, p in RUNS.items()})} (labels).
- **Windows.** Start points every {T_START_S} s from the departure of each flight that has a group in at least one run; windows of L in {LS} s, whatever the state after the start point, inside one
  piece; the label of the start point (0 none or S, 1 A, 2 G) for each run in {RUN_ORDER}. See the docstring of `itt_windows.py`.
- **Files.** `chunk_<n>.npz`, {CHUNK} flights each: per window flight_id, piece, start (file clock), L, label, sum2, sum2_flight, sum2_route (first {K_LAGS} lags of `sums.LAGS`), dir_num, dir_cnt at the
  lags {U_TARGET_M} m (nearest of `corr.KS`), route_L, n_tb, coarse_len, n_glides; per flight fl_id, fl_shift, fl_a, fl_b, fl_t_dep.
- **Run.** {json.dumps(tot)}.
""")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=("windows",))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--chunks", type=int, help="only this many chunks")
    args = p.parse_args()
    stage_windows(args.workers, args.chunks)


if __name__ == "__main__":
    main()
