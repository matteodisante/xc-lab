"""The per-piece cache of the object route + own clock rolled: the route of a piece flown with its OWN clock, whose 1 s speeds are rolled
circularly by a random offset (other_clock.rolled_clock). The clock keeps its statistics exactly (the speeds, their order up to the cut,
the length); only the alignment between the route and its own clock is broken. The comparison with route + other clock (run_other.py)
separates the effect of the alignment from that of the donor (donors matched on duration only).

Same flights, chunks and pieces as run_other.py (one file per CHUNK flights, written whole then renamed; a chunk that exists is skipped).
Per piece, one offset in [0, T) drawn from (ROLL_SEED, flight, piece), saved in the chunk, and the sums of sums.py of two objects:
the rolled route (`rolled_route_clock`) and the rolled clock alone on a line (`rolled_clock`). Mountain mode only.
Cache: CACHE / NAME, trials in CACHE / NAME / sample, with PARAMETERS.md.

    common/memguard.sh 3 uv run python -m analyses.motion.model.run_rolled --sample 600 --workers 1
    common/memguard.sh 3 uv run python -m analyses.motion.model.run_rolled --workers 4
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

from analyses.motion.decomposition import pieces, selection, sums
from analyses.motion.decomposition.aggregate import MIN_GLIDES
from analyses.motion.decomposition.run_objects import CHUNK, SEED, git, read_runs
from analyses.motion.model import other_clock as oc
from analyses.motion.model.run_other import EMPTY, STATS, kept_pieces, init, write_atomic

assert selection.MODE == "mountain", "the rolled clock is run on the mountain pieces only"
LAB = Path(__file__).resolve().parents[3]
CACHE = Path("/Volumes/SSD_DATA/xc-lab/motion/model")  # why: SSD_DISANTE is full
NAME = "refit_declared_dt5_mask90_glide1_rolledclock_seed20261207"
ROLL_SEED = 20261207
OBJECTS = ("rolled_route_clock", "rolled_clock")


def piece_sums(objects, info, offset):
    """The sums of one piece for the two rolled objects."""
    clock = oc.rolled_clock(objects["clock"], offset)
    x = oc.other_clock_route(objects["route_clock"], objects["clock"], np.diff(clock))
    return sums.piece_sums({OBJECTS[0]: x, OBJECTS[1]: clock}, info["v"], OBJECTS)


def process_chunk(job):
    """One file of the cache, for the flights `rows`."""
    folder, n, rows = job
    start = time.time()
    runs = read_runs(rows)
    records, total = [], dict.fromkeys(STATS, 0.0)
    for row in rows.itertuples():
        t0 = time.time()
        try:
            for j, objects, info in kept_pieces(row, runs.get(row.flight_id, EMPTY)):
                t1 = time.time()
                offset = oc.roll_offset(ROLL_SEED, row.flight_id, j, len(objects["clock"]) - 1)
                records.append((row.flight_id, j, offset, info["T"], *piece_sums(objects, info, offset)))
                total["pieces"] += 1
                total["t_sums"] += time.time() - t1
        except Exception as e:  # a flight that fails is counted and named, the chunk goes on
            total["errors"] += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            continue
        total["flights"] += 1
        total["t_prep"] += time.time() - t0
    total["t_prep"] -= total["t_sums"]
    total["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS
    stats = {f"stat_{k}": np.array(v) for k, v in total.items()}
    cols = list(zip(*records)) if records else [[]] * 8
    out = dict(flight_id=np.array(cols[0], np.int64), piece=np.array(cols[1], np.int64), offset=np.array(cols[2], np.int64),
               T=np.array(cols[3]), n=np.array(cols[4], np.int32).reshape(-1, len(sums.LAGS)),
               sum2=np.array(cols[5]).reshape(-1, len(OBJECTS), len(sums.LAGS)),
               sumq=np.array(cols[6]).reshape(-1, len(OBJECTS), len(sums.Q), len(sums.LAGS)),
               hist=np.array(cols[7] if records else [], np.int32).reshape(-1, len(OBJECTS), len(sums.HIST_TAUS), sums.N_BINS), **stats)
    write_atomic(folder / f"chunk_{n:05d}.npz", lambda f: np.savez_compressed(f, **out))
    return f"chunk {n:05d}", total, time.time() - start


def totals(folder):
    """The counters of every chunk, added; the largest peak of memory."""
    t, files = dict.fromkeys(STATS, 0.0), sorted(folder.glob("chunk_*.npz"))
    for f in files:
        z = np.load(f)
        for k in STATS:
            t[k] = max(t[k], float(z[f"stat_{k}"])) if k == "maxrss_mb" else t[k] + float(z[f"stat_{k}"])
    return dict(chunks=len(files), **t)


def write_parameters(folder):
    dirty = " (uncommitted changes)" if git(LAB, "status", "--porcelain", "--untracked-files=no") else ""
    (folder / "PARAMETERS.md").write_text(f"""# Route + own clock rolled (motion plan, step "Model": the alignment of route and clock)

Written by `xc-lab/analyses/motion/model/run_rolled.py` on {time.strftime("%Y-%m-%d %H:%M")}.
Code: xc-lab `{git(LAB, "rev-parse", "--short", "HEAD")}`{dirty}, xc-dynamics `{git(pieces.PREPROCESSING.parents[1], "rev-parse", "--short", "HEAD")}` (pre-processing).

- **Mode.** {selection.describe()}.
- **What.** For every piece of the decomposition with at least {MIN_GLIDES} glide (same selection as `decomposition/run_objects.py` and `run_other.py`), the
  sums of `decomposition/sums.py` of two objects: `rolled_route_clock`, the route flown with its own clock whose 1 s speeds are rolled
  circularly (`other_clock.rolled_clock`), and `rolled_clock`, that clock alone on a line.
- **Offset.** One per piece, uniform integer in [0, T) drawn from (seed {ROLL_SEED}, flight id, piece index); saved as `offset` in the chunk.
- **Files.** `chunk_<n>.npz`, {CHUNK} flights each (the chunks of `decomposition/run_objects.py`): flight_id, piece, offset, T, and the sums `n` (P, lags),
  `sum2` (P, 2, lags), `sumq` (P, 2, q, lags), `hist` (P, 2, taus, bins) as in `decomposition/PARAMETERS.md`. Run: {json.dumps(totals(folder))}.
""")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", type=int, help="trial on this many candidate flights, into sample/")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    table, counts = selection.selected()
    print(json.dumps(counts), flush=True)
    if args.sample:
        table = table.sample(min(args.sample, len(table)), random_state=SEED).sort_values("flight_id").reset_index(drop=True)
    folder = CACHE / NAME / ("sample" if args.sample else "")
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(folder, i, table.iloc[a:a + CHUNK]) for i, a in enumerate(range(0, len(table), CHUNK))]
    todo = [j for j in jobs if not (folder / f"chunk_{j[1]:05d}.npz").exists()]
    print(f"{len(table)} flights, {len(jobs)} chunks, {len(todo)} to do, {args.workers} workers -> {folder}", flush=True)
    t0 = time.time()
    if args.workers == 1:
        init()
        results, pool = map(process_chunk, todo), None
    else:
        pool = Pool(args.workers, initializer=init)
        results = pool.imap_unordered(process_chunk, todo)
    for k, (name, c, seconds) in enumerate(results, 1):
        print(f"{name}: {int(c['flights'])} flights, {int(c['pieces'])} pieces, {int(c['errors'])} errors, {seconds:.0f} s, "
              f"peak {c['maxrss_mb']:.0f} MB; {k}/{len(todo)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()
    write_parameters(folder)
    print(json.dumps(totals(folder)), flush=True)


if __name__ == "__main__":
    main()
