"""The per-piece cache of the group step: the pieces of step 1 cut into the populations S, A and G (populations.py), and for each
stretch the sums the analysis needs: the squared increments of route + clock at the lags of step 1, the direction memory of the
route in arc length (as model/corr.py), and, for A and G, the 1 s speeds of the clock.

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

LAB = Path(__file__).resolve().parents[3]
CACHE = selection.cache_root("group")  # mountain: SSD_DISANTE (6.6 GB free when chosen, the cache is under 1 GB), lowland: SSD_DATA/xc-lab/motion/lowland
NAME = selection.cache_name(f"refit_declared_dt5_mask90_glide1_{selection.RUN.name}_legstate")
GROUP_POPULATIONS = ("plain", "hill")  # lowland mode: coast flights are ridge soaring and have no group analysis
MIN_GLIDES = 1  # why: as step 1, with none there is no route
STATS = ("flights", "outside_run", "errors", "pieces", "kept_pieces", "stretches", "dropped_no_glide", "dropped_no_state", "t_prep",
         "t_sums", "maxrss_mb")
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


def measure_flight(row, runs):
    """Records of the stretches of one flight, and its counters."""
    t0 = time.time()
    c = dict.fromkeys(STATS, 0.0)
    a, b, code = _STATE["states"][row.flight_id]
    has_group = row.flight_id in _STATE["grouped"]
    found, _, _ = pieces.flight_pieces(selection.TRACKS / row.path, row.sampling_s, row.shift, runs)
    records = []
    for j, p in enumerate(found):
        made = piece_objects(p["xy"], p["glide"])
        if made is None:
            continue
        c["pieces"] += 1
        best, _ = selection.piece_label(_STATE["masks"], made[0]["route_clock"], getattr(row, "label", None))
        if best is None or made[1]["n_glides"] < MIN_GLIDES:
            continue
        c["kept_pieces"] += 1
        cuts = pop.stretches(p["glide"], p["t0"] - row.shift, a, b, code)
        c["dropped_no_state"] += len(cuts) == 0
        for state, i, k, mask in cuts:
            c["stretches"] += 1
            objects_info = piece_objects(p["xy"][i:k + 1], mask)
            if objects_info is None or objects_info[1]["n_glides"] < MIN_GLIDES:
                c["dropped_no_glide"] += 1
                continue
            objects, info = objects_info
            t1 = time.time()
            n, two, num, cnt = route_sums(objects)
            c["t_sums"] += time.time() - t1
            population = pop.population(state, has_group)
            rec = dict(flight_id=row.flight_id, pilot=row.pilot, date=row.date, block=row.block, population=population, piece=j,
                       t0=p["t0"] + i, T=info["T"], L=info["L"], v=info["v"], n_glides=info["n_glides"], n_breaks=info["n_breaks"],
                       n=n, **two, dir_num=num, dir_cnt=cnt)
            if population > 0:
                rec["clock_speed"] = np.diff(objects["clock"]).astype(np.float16)
            records.append(rec)
    c["t_prep"] = time.time() - t0 - c["t_sums"]
    return records, c


def process_chunk(job):
    """One file of the cache: the stretches of the flights of `rows`. Returns the counters of the file."""
    path, rows = job
    start = time.time()
    records, total = [], dict.fromkeys(STATS, 0.0)
    inside = rows["flight_id"].isin(_STATE["states"])
    total["outside_run"] = int((~inside).sum())
    rows = rows[inside]
    runs = read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    for row in rows.itertuples():
        try:
            got, c = measure_flight(row, runs.get(row.flight_id, empty))
        except Exception as e:  # a flight that fails is counted and named, the chunk goes on
            total["errors"] += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            continue
        records += got
        total["flights"] += 1
        for k, v in c.items():
            total[k] += v
    total["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS
    save(path, records, total)
    return path.name, total, time.time() - start


def save(path, records, total):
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
