"""The per-piece cache of the group step: the pieces of step 1 cut into the populations S, A and G (populations.py), and for each
stretch the sums the analysis needs: the squared increments of route + clock at the lags of step 1, the direction memory of the
route in arc length (as model/corr.py), and, for A and G, the 1 s speeds of the clock.

Departure (as the motion paper, paper/departure.py): the cross-country of a flight starts at its first exit beyond 3 km from the take-off; the part of
each piece before it is dropped (dp.cut_piece, as paper/departure_sample.py) and a flight without a departure has no stretch. The chunks also hold, per
flight, `fl_t_dep` (departure on the viewer clock) and `fl_seconds` (seconds of kept pieces in S, A, G before / after the departure, the group time at launch).

Flights: those of step 1 (paragliders, declared open, logger up to 5 s, labelled by the refit) that are in the grouping run; a
piece of step 1 is kept when at least 90% of its route lies in the masks, and a stretch of it when it holds at least one glide.

Cache: CACHE / NAME, one `chunk_<n>.npz` per CHUNK flights (the chunks of decomposition/run_objects.py, written whole then renamed; a
chunk that exists is skipped) and PARAMETERS.md. Trials go to CACHE / NAME / sample.

    common/memguard.sh 1.5 uv run python -m analyses.motion.group.run_group --sample 450 --workers 1
    common/memguard.sh 3 uv run python -m analyses.motion.group.run_group --workers 6
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"  # why: one thread per worker, the pool is the parallelism

import argparse
import json
import resource
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.decomposition import pieces, selection, sums
from analyses.motion.decomposition.objects import piece_objects
from analyses.motion.decomposition.run_objects import CHUNK, SEED, git, read_runs
from analyses.motion.group import populations as pop
from analyses.motion.model import corr
from analyses.motion.paper import departure as dp

LAB = Path(__file__).resolve().parents[3]
CACHE = selection.cache_root("group")  # mountain: SSD_DISANTE (6.6 GB free when chosen, the cache is under 1 GB), lowland: SSD_DATA/xc-lab/motion/lowland
NAME = selection.cache_name(f"refit_declared_dt5_mask90_glide1_{selection.RUN.name}_legstate_dep3km")  # dep3km: pieces cut at the departure (first exit beyond 3 km)
GROUP_POPULATIONS = ("plain", "hill")  # lowland mode: coast flights are ridge soaring and have no group analysis
MIN_GLIDES = 1  # why: as step 1, with none there is no route
STATS = ("flights", "outside_run", "errors", "no_departure", "pieces", "kept_pieces", "dropped_by_cut", "stretches", "dropped_no_glide",
         "dropped_no_state", "t_prep", "t_sums", "maxrss_mb")
COLUMNS = ("flight_id", "pilot", "date", "block", "population", "piece", "t0", "T", "L", "v", "n_glides", "n_breaks")
_STATE = {}


def init():
    _STATE["masks"] = selection.load_masks()
    _STATE["states"], _STATE["grouped"] = pop.load()


def route_sums(objects):
    """n and the sums of the squared increments at the lags of step 1 of route + clock (sum2), of the real flight (sum2_flight) and of the
    route at uniform speed (sum2_route), and the sums of the direction memory of the route in arc length (num, count) at corr.KS."""
    n = np.where(sums.LAGS <= len(objects["route_clock"]) - 1, len(objects["route_clock"]) - sums.LAGS, 0)
    two = {}
    for key, name in (("sum2", "route_clock"), ("sum2_flight", "flight"), ("sum2_route", "route")):
        x = objects[name]
        two[key] = np.zeros(len(sums.LAGS))
        for j in np.flatnonzero(n > 0):
            d = sums.increments(x, int(sums.LAGS[j]))
            two[key][j] = (d * d).sum()
    num, cnt = corr.direction_sums(corr.tangents(corr.arc_resample(objects["route_clock"], objects["clock"])))
    return n, two, num, cnt


def read_flight(row, runs):
    """As pieces.flight_pieces (copied, as paper/departure_sample.py does), and also the departure: (pieces, shift, t_dep) with t_dep the first time
    (file clock) at which the pre-processed fixes are 3 km from the first one, NaN if never; None if the pre-processing drops the flight."""
    read = pieces.read_fixes(selection.TRACKS / row.path)
    if read is None:
        return None
    t, xy, segment, info = read
    shift = info["t_takeoff"] if np.isnan(row.shift) else row.shift
    t_dep = dp.crossing(t, np.hypot(*(xy - xy[0]).T))[0]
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
            out.append(dict(segment=int(seg), t0=float(grid[0]), xy=pos, glide=pieces.grid_states(ts, real, grid) == 1))
    return out, float(shift), t_dep


def seconds_by_population(t0, n, shift, t_dep, a, b, code, has_group):
    """Seconds of a piece (first second t0 on the file clock, n seconds) in each population (rows S, A, G) before / at or after t_dep (columns)."""
    u = np.arange(n)
    state = pop.state_at(t0 - shift + u, a, b, code)
    index = np.where(state == pop.GROUP, 2, np.where(state == pop.SOLO, 1 if has_group else 0, -1))
    after = ~(t0 + u < t_dep) if not np.isnan(t_dep) else np.zeros(n, bool)
    out = np.zeros((3, 2))
    for k in range(3):
        out[k] = [((index == k) & ~after).sum(), ((index == k) & after).sum()]
    return out


def measure_flight(row, runs):
    """Records of the stretches of one flight, its counters and its row of the flight table (departure on the viewer clock, seconds by
    population before / after departure). A flight without a departure has no stretch."""
    t0 = time.time()
    c = dict.fromkeys(STATS, 0.0)
    a, b, code = _STATE["states"][row.flight_id]
    has_group = row.flight_id in _STATE["grouped"]
    got = read_flight(row, runs)
    records, seconds = [], np.zeros((3, 2))
    if got is None:
        return records, c, None
    found, shift, t_dep = got
    c["no_departure"] += np.isnan(t_dep)
    for j, p in enumerate(found):
        made = piece_objects(p["xy"], p["glide"])
        if made is None:
            continue
        c["pieces"] += 1
        best, _ = selection.piece_label(_STATE["masks"], made[0]["route_clock"], getattr(row, "label", None))
        if best is None or made[1]["n_glides"] < MIN_GLIDES:
            continue
        seconds += seconds_by_population(p["t0"], len(p["xy"]), shift, t_dep, a, b, code, has_group)
        c["kept_pieces"] += 1
        cut = None if np.isnan(t_dep) else dp.cut_piece(p["t0"], p["xy"], p["glide"], t_dep)
        if cut is None:
            c["dropped_by_cut"] += 1
            continue
        s0, xy, glide = cut
        cuts = pop.stretches(glide, s0 - shift, a, b, code)
        c["dropped_no_state"] += len(cuts) == 0
        for state, i, k, mask in cuts:
            c["stretches"] += 1
            objects_info = piece_objects(xy[i:k + 1], mask)
            if objects_info is None or objects_info[1]["n_glides"] < MIN_GLIDES:
                c["dropped_no_glide"] += 1
                continue
            objects, info = objects_info
            t1 = time.time()
            n, two, num, cnt = route_sums(objects)
            c["t_sums"] += time.time() - t1
            population = pop.population(state, has_group)
            rec = dict(flight_id=row.flight_id, pilot=row.pilot, date=row.date, block=row.block, population=population, piece=j,
                       t0=s0 + i, T=info["T"], L=info["L"], v=info["v"], n_glides=info["n_glides"], n_breaks=info["n_breaks"],
                       n=n, **two, dir_num=num, dir_cnt=cnt)
            if population > 0:
                rec["clock_speed"] = np.diff(objects["clock"]).astype(np.float16)
            records.append(rec)
    c["t_prep"] = time.time() - t0 - c["t_sums"]
    return records, c, dict(flight_id=row.flight_id, label=str(getattr(row, "label", "")), t_dep=t_dep - shift, seconds=seconds)


def process_chunk(job):
    """One file of the cache: the stretches of the flights of `rows`. Returns the counters of the file."""
    path, rows = job
    start = time.time()
    records, flights, total = [], [], dict.fromkeys(STATS, 0.0)
    inside = rows["flight_id"].isin(_STATE["states"])
    total["outside_run"] = int((~inside).sum())
    rows = rows[inside]
    runs = read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    for row in rows.itertuples():
        try:
            got, c, fl = measure_flight(row, runs.get(row.flight_id, empty))
        except Exception as e:  # a flight that fails is counted and named, the chunk goes on
            total["errors"] += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            continue
        records += got
        if fl is not None:
            flights.append(fl)
        total["flights"] += 1
        for k, v in c.items():
            total[k] += v
    total["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS
    save(path, records, total, flights)
    return path.name, total, time.time() - start


def save(path, records, total, flights):
    """Write the chunk atomically: one array per column, the sums stacked, the clock speeds of A and G in one array
    (clock_start: where each stretch starts in it, -1 for a stretch of S; the stretch lasts T seconds)."""
    K, Kd = len(sums.LAGS), len(corr.KS)
    shapes = dict(n=((K,), np.int32), sum2=((K,), np.float64), sum2_flight=((K,), np.float64), sum2_route=((K,), np.float64), dir_num=((Kd,), np.float64), dir_cnt=((Kd,), np.int32))
    out = {k: np.array([r[k] for r in records]) for k in COLUMNS}
    out["population"] = out["population"].astype(np.int8)
    for k, (shape, dtype) in shapes.items():
        out[k] = np.stack([r[k] for r in records]).astype(dtype) if records else np.zeros((0,) + shape, dtype)
    speeds = [r.get("clock_speed") for r in records]
    start = np.cumsum([0] + [len(s) for s in speeds if s is not None])
    out["clock_speed"] = np.concatenate([s for s in speeds if s is not None]) if len(start) > 1 else np.zeros(0, np.float16)
    out["clock_start"] = np.full(len(records), -1, np.int64)
    out["clock_start"][[i for i, s in enumerate(speeds) if s is not None]] = start[:-1]
    out["fl_flight_id"] = np.array([f["flight_id"] for f in flights], np.int64)
    out["fl_label"] = np.array([f["label"] for f in flights], str)
    out["fl_t_dep"] = np.array([f["t_dep"] for f in flights], float)  # departure on the viewer clock (seconds from the start of the flight), NaN if none
    out["fl_seconds"] = np.stack([f["seconds"] for f in flights]) if flights else np.zeros((0, 3, 2))  # (flights, S/A/G, before / after departure)
    out.update({f"stat_{k}": np.array(v) for k, v in total.items()})
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **out)
    tmp.replace(path)


def totals(folder):
    """The counters of every chunk of the folder, added; the largest peak of memory; the stretches of each population."""
    t, files = dict.fromkeys(STATS, 0.0), sorted(folder.glob("chunk_*.npz"))
    by = {k: 0 for k in pop.NAMES}
    for f in files:
        z = np.load(f)
        for k in STATS:
            t[k] = max(t[k], float(z[f"stat_{k}"])) if k == "maxrss_mb" else t[k] + float(z[f"stat_{k}"])
        for i, k in enumerate(pop.NAMES):
            by[k] += int((z["population"] == i).sum())
    return dict(chunks=len(files), pieces_by_population=by, **t)


def write_parameters(folder, tot):
    dirty = " (uncommitted changes)" if git(LAB, "status", "--porcelain", "--untracked-files=no") else ""
    (folder / "PARAMETERS.md").write_text(f"""# Per-piece sums of the populations S, A, G (motion plan, step "Group")

Written by `xc-lab/analyses/motion/group/run_group.py` on {time.strftime("%Y-%m-%d %H:%M")}.
Code: xc-lab `{git(LAB, "rev-parse", "--short", "HEAD")}`{dirty}, xc-dynamics `{git(pieces.PREPROCESSING.parents[1], "rev-parse", "--short", "HEAD")}` (pre-processing).

- **Mode.** {selection.describe()}{"; only the populations " + ", ".join(GROUP_POPULATIONS) + " (no coast)" if selection.MODE == "lowland" else ""}.
- **What.** The pieces of step 1 (`decomposition/run_objects.py`: paragliders, declared open, logger up to {selection.MAX_DT_S:g} s, at least
  {selection.MIN_MASK:.0%} of the route in the Alps or Pyrenees mask, at least {MIN_GLIDES} glide) of the flights that are in the grouping run
  `{selection.RUN.name}`, cut into stretches of one state of the run (`populations.py`): S the stretches of flights never in a group, A the
  solo stretches of flights with a group, G their group stretches. The state L (before the departure) is left out. A stretch holds at
  least {MIN_GLIDES} glide.
- **Departure.** The cross-country of a flight starts at its first exit beyond 3 km from the first pre-processed fix (`paper/departure.py`, `crossing`); the part of each
  piece before it is dropped (`cut_piece`: fewer than 30 s left, the piece goes), a flight that never gets 3 km away has no stretch. Per flight the chunks keep `fl_flight_id`,
  `fl_label`, `fl_t_dep` (viewer clock, NaN: none) and `fl_seconds` (flights, S/A/G, before / after departure: seconds of the kept pieces of the whole flight in each state).
  An earlier cache of the same name without `_dep3km` (stretches from take-off, partial, stopped on 2026-12-09) is superseded and kept only for reference.
- **Cuts.** At the legs of `objects.legs` (glides and breaks); a leg goes whole to the state of its first second.
- **Sums.** `n` (stretches, lags) and `sum2` the sum of the squared increments of route + clock at the lags of `sums.LAGS` (the step-1 grid);
  `sum2_flight`, `sum2_route` the same for the real flight and for the route at uniform speed (`objects.piece_objects`: each break a chord at the
  speed v = L / T of the stretch); `dir_num`, `dir_cnt` the sums of t_i . t_(i+k) of the route in arc length and the pairs, at the steps k of `corr.KS` (u = k x {corr.H_M:g} m).
- **Clocks.** The 1 s speeds dS/dt (float16) of the stretches of A and G, joined in `clock_speed`; `clock_start` is where each stretch starts in
  it, -1 for a stretch of S; the stretch lasts T seconds.
- **Files.** `chunk_<n>.npz`, {CHUNK} flights each in order of flight id (flights outside the run give no row); per stretch: {", ".join(COLUMNS)}
  (population 0, 1, 2 for S, A, G; piece the number of the piece of step 1 in the flight; t0 the file clock of its first second); `stat_*` counters.
- **Run.** {json.dumps(tot)}.
""")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", type=int, help="trial on this many candidate flights, into sample/")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    table, counts = selection.selected()
    if selection.MODE == "lowland":
        table = table[table["label"].str.split("/").str[0].isin(GROUP_POPULATIONS)].reset_index(drop=True)
        counts["lowland plain and hill"] = len(table)
    print(json.dumps(counts), flush=True)
    if args.sample:
        table = table.sample(min(args.sample, len(table)), random_state=SEED).sort_values("flight_id").reset_index(drop=True)
    folder = CACHE / NAME / ("sample" if args.sample else "")
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(folder / f"chunk_{i:05d}.npz", table.iloc[a:a + CHUNK]) for i, a in enumerate(range(0, len(table), CHUNK))]
    todo = [j for j in jobs if not j[0].exists()]
    print(f"{len(table)} flights, {len(jobs)} chunks, {len(todo)} to do, {args.workers} workers -> {folder}", flush=True)
    t0 = time.time()
    if args.workers == 1:
        init()
        results, pool = map(process_chunk, todo), None
    else:
        pool = Pool(args.workers, initializer=init)
        results = pool.imap_unordered(process_chunk, todo)
    for k, (name, c, seconds) in enumerate(results, 1):
        print(f"{name}: {int(c['flights'])} flights, {int(c['stretches'])} stretches, {int(c['errors'])} errors, {seconds:.0f} s, "
              f"peak {c['maxrss_mb']:.0f} MB; {k}/{len(todo)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()
    tot = totals(folder)
    write_parameters(folder, tot)
    print(json.dumps(tot), flush=True)


if __name__ == "__main__":
    main()
