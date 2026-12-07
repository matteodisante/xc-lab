"""The per-piece cache of the model: for every piece of the decomposition (declared open, logger up to 5 s, at least 90% of
the route in the mask, at least one glide) the sums of corr.py: direction memory of the route and of the flight path in
arc length, MSD of the route in arc length, velocity autocorrelations in time, and the 1 s clock speeds of the pieces that
cover CLOCK_MIN_S.

Cache: CACHE / NAME, one `chunk_<n>.npz` per CHUNK flights (the chunks of decomposition/run_objects.py, same flights, written
whole then renamed; a chunk that exists is skipped) and PARAMETERS.md. Trials go to CACHE / NAME / sample.

    common/memguard.sh 1.5 uv run python -m analyses.motion.model.run_model --sample 600 --workers 1
    common/memguard.sh 3 uv run python -m analyses.motion.model.run_model --workers 5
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

from analyses.motion.decomposition import pieces, selection
from analyses.motion.decomposition.objects import piece_objects
from analyses.motion.decomposition.run_objects import CHUNK, SEED, git, read_runs
from analyses.motion.model import corr

LAB = Path(__file__).resolve().parents[3]
CACHE = selection.cache_root("model")  # mountain: SSD_DISANTE, lowland: SSD_DATA/xc-lab/motion/lowland
NAME = selection.cache_name("refit_declared_dt5_mask90_glide1_h10m_u15_v1-300s_clock3600")
MIN_GLIDES = 1  # why: as decomposition/aggregate.py, with none there is no route
STATS = ("flights", "errors", "pieces", "kept", "t_prep", "t_sums", "maxrss_mb")
COLUMNS = ("flight_id", "pilot", "date", "block", "range", "piece", "t0", "L", "T", "v", "n_glides", "L_path")
_STATE = {}


def init():
    _STATE["masks"] = selection.load_masks()


def measure_flight(row, runs):
    """Records of the kept pieces of one flight, and its counters."""
    t0 = time.time()
    found, _, _ = pieces.flight_pieces(selection.TRACKS / row.path, row.sampling_s, row.shift, runs)
    c = dict(pieces=0, kept=0, t_sums=0.0)
    records = []
    for j, p in enumerate(found):
        made = piece_objects(p["xy"], p["glide"])
        if made is None:
            continue
        objects, info = made
        c["pieces"] += 1
        best, _ = selection.piece_label(_STATE["masks"], objects["route_clock"], getattr(row, "label", None))
        if best is None or info["n_glides"] < MIN_GLIDES:
            continue
        c["kept"] += 1
        t1 = time.time()
        got = corr.piece_sums(objects, info["v"], info["T"] >= corr.CLOCK_MIN_S)
        c["t_sums"] += time.time() - t1
        records.append(dict(flight_id=row.flight_id, pilot=row.pilot, date=row.date, block=row.block, range=best, piece=j,
                            t0=p["t0"], L=info["L"], T=info["T"], v=info["v"], n_glides=info["n_glides"], **got))
    c["t_prep"] = time.time() - t0 - c["t_sums"]
    return records, c


def process_chunk(job):
    """One file of the cache: the kept pieces of the flights of `rows`. Returns the counters of the file."""
    path, rows = job
    start = time.time()
    runs = read_runs(rows)
    records, total = [], dict.fromkeys(STATS, 0.0)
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
    """Write the chunk atomically: one array per column, the sums stacked, the clock speeds of the long pieces in one array
    (clock_start: where each piece starts in it, -1 for a piece that covers less than CLOCK_MIN_S)."""
    K, V, C = len(corr.KS), len(corr.V_LAGS), len(corr.VELOCITIES)
    shapes = dict(dir_num=((2, K), np.float64), dir_cnt=((2, K), np.int32), msd_num=((K,), np.float64),
                  vel_num=((C, V), np.float32), vel_ssq=((C,), np.float32))
    out = {k: np.array([r[k] for r in records]) for k in COLUMNS}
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
    """The counters of every chunk of the folder, added; the largest peak of memory."""
    t, files = dict.fromkeys(STATS, 0.0), sorted(folder.glob("chunk_*.npz"))
    for f in files:
        z = np.load(f)
        for k in STATS:
            t[k] = max(t[k], float(z[f"stat_{k}"])) if k == "maxrss_mb" else t[k] + float(z[f"stat_{k}"])
    return dict(chunks=len(files), **t)


def write_parameters(folder, tot):
    lags = ", ".join(str(int(x)) for x in corr.V_LAGS)
    ks = ", ".join(str(int(x)) for x in corr.KS)
    dirty = " (uncommitted changes)" if git(LAB, "status", "--porcelain", "--untracked-files=no") else ""
    (folder / "PARAMETERS.md").write_text(f"""# Per-piece sums of the autocorrelations (motion plan, step "Model")

Written by `xc-lab/analyses/motion/model/run_model.py` on {time.strftime("%Y-%m-%d %H:%M")}.
Code: xc-lab `{git(LAB, "rev-parse", "--short", "HEAD")}`{dirty}, xc-dynamics `{git(pieces.PREPROCESSING.parents[1], "rev-parse", "--short", "HEAD")}` (pre-processing).

- **Mode.** {selection.describe()}.
- **What.** The pieces of `decomposition/run_objects.py` (same flights per chunk, same piece index) with at least {MIN_GLIDES} glide:
  paragliders, declared open, logger up to {selection.MAX_DT_S:g} s, at least {selection.MIN_MASK:.0%} of the route in the Alps or Pyrenees mask.
- **Direction memory.** Route (glides as flown, breaks along their chord) and flight path (real track, spirals included), each
  resampled every {corr.H_M:g} m of arc length; lags in steps k = {ks} (u = k x {corr.H_M:g} m). `dir_num` (P, 2 paths, k): sum of
  t_i . t_(i+k), `dir_cnt` the pairs; paths in the order route, flight path. `msd_num` (P, k): sum of |R_(i+k) - R_i|^2 of the route
  (pairs = `dir_cnt` of the route + 1). `L` route length, `L_path` flight path length.
- **Velocity autocorrelation.** Lags (s) {lags}. `vel_num` (P, 4, lag): sum of v(t) . v(t + tau) for {", ".join(corr.VELOCITIES)}
  (1 s velocities; for the clock the speed dS/dt minus the piece mean v); `vel_ssq` (P, 4): sum of |v|^2; pairs T - tau, T velocities.
- **Clocks.** The 1 s speeds dS/dt (float16) of the pieces with T >= {corr.CLOCK_MIN_S} s, joined in `clock_speed`; `clock_start` (P) is
  where each piece starts in it, -1 for the others; the piece lasts T seconds.
- **Files.** `chunk_<n>.npz`, {CHUNK} flights each in order of flight id; per piece: {", ".join(COLUMNS)}; `stat_*` counters.
- **Run.** {json.dumps(tot)}.
""")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", type=int, help="trial on this many candidate flights, into sample/")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    table, counts = selection.selected()
    print(json.dumps(counts), flush=True)
    print(f"main process peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f} MB", flush=True)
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
        print(f"{name}: {int(c['flights'])} flights, {int(c['kept'])}/{int(c['pieces'])} pieces kept, {int(c['errors'])} errors, "
              f"{seconds:.0f} s ({seconds / max(c['flights'], 1) * 1000:.0f} ms/flight, sums {c['t_sums'] / max(c['flights'], 1) * 1000:.0f}), "
              f"peak {c['maxrss_mb']:.0f} MB; {k}/{len(todo)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()
    tot = totals(folder)
    write_parameters(folder, tot)
    print(json.dumps(tot), flush=True)


if __name__ == "__main__":
    main()
