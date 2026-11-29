"""The route cache: for every kept piece of the decomposition (declared open, logger up to 5 s, at least 90% of the route in the
mask, at least one glide) the route R(s) resampled every STEP_M of arc length, in Lambert-93.

Cache: CACHE / NAME, one `chunk_<n>.npz` per CHUNK flights (the chunks of decomposition/run_objects.py, same flights, written whole
then renamed; a chunk that exists is skipped) and PARAMETERS.md. Per piece: flight_id, pilot, date, block, range, piece, L, T; the
points of all the pieces in `xy` (float32 offsets from the first point of the piece), `off` (the start of each piece in `xy`, one
more at the end), `origin` (the first point, float64). Trials go to CACHE / NAME / sample.

    common/memguard.sh 1.5 uv run python -m analyses.motion.against.route_cache --sample 600 --workers 1
    common/memguard.sh 3 uv run python -m analyses.motion.against.route_cache --workers 5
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
CACHE = Path("/Volumes/SSD_DATA/xc-lab/motion/against")
NAME = "refit_declared_dt5_mask90_glide1_step10m"
STEP_M = corr.H_M  # why: the plan, routes and crest paths resampled with one step
MIN_GLIDES = 1  # why: as the decomposition, with no glide there is no route, only one chord
STATS = ("flights", "errors", "pieces", "kept", "seconds", "maxrss_mb")
COLUMNS = ("flight_id", "pilot", "date", "block", "range", "piece", "L", "T")
_STATE = {}


def init():
    _STATE["masks"] = selection.load_masks()


def measure_flight(row, runs):
    """Records of the kept pieces of one flight (the columns, and `route`: the points relative to the first, and `origin`) and its counters."""
    found, _, _ = pieces.flight_pieces(selection.TRACKS / row.path, row.sampling_s, row.shift, runs)
    c = dict(pieces=0, kept=0)
    records = []
    for j, p in enumerate(found):
        made = piece_objects(p["xy"], p["glide"])
        if made is None:
            continue
        objects, info = made
        c["pieces"] += 1
        share = selection.route_share(_STATE["masks"], objects["route_clock"])
        best = max(share, key=share.get)
        if share[best] < selection.MIN_MASK or info["n_glides"] < MIN_GLIDES:
            continue
        c["kept"] += 1
        r = corr.arc_resample(objects["route_clock"], objects["clock"])
        records.append(dict(flight_id=row.flight_id, pilot=row.pilot, date=row.date, block=row.block, range=best, piece=j,
                            L=info["L"], T=info["T"], origin=r[0], route=(r - r[0]).astype(np.float32)))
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
    total["seconds"] = time.time() - start
    total["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS
    save(path, records, total)
    return path.name, total


def save(path, records, total):
    """Write the chunk atomically."""
    out = {k: np.array([r[k] for r in records]) for k in COLUMNS}
    sizes = [len(r["route"]) for r in records]
    out["off"] = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    out["xy"] = np.concatenate([r["route"] for r in records]) if records else np.zeros((0, 2), np.float32)
    out["origin"] = np.array([r["origin"] for r in records]).reshape(-1, 2)
    out.update({f"stat_{k}": np.array(v) for k, v in total.items()})
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **out)
    tmp.replace(path)


def read(path):
    """(columns, xy, off) of a chunk: the columns of the pieces (dict of arrays), the points of every piece in Lambert-93 as float64
    (N, 2) and the start of each piece in them (one more at the end)."""
    z = np.load(path)
    off = z["off"]
    xy = z["xy"].astype(np.float64) + np.repeat(z["origin"], np.diff(off), axis=0)
    return {k: z[k] for k in COLUMNS}, xy, off


def totals(folder):
    """The counters of every chunk of the folder, added; the largest peak of memory."""
    t, files = dict.fromkeys(STATS, 0.0), sorted(folder.glob("chunk_*.npz"))
    for f in files:
        z = np.load(f)
        for k in STATS:
            t[k] = max(t[k], float(z[f"stat_{k}"])) if k == "maxrss_mb" else t[k] + float(z[f"stat_{k}"])
    return dict(chunks=len(files), **t)


def write_parameters(folder, tot):
    dirty = " (uncommitted changes)" if git(LAB, "status", "--porcelain", "--untracked-files=no") else ""
    (folder / "PARAMETERS.md").write_text(f"""# Routes resampled in arc length (motion plan, step "Flights against crests")

Written by `xc-lab/analyses/motion/against/route_cache.py` on {time.strftime("%Y-%m-%d %H:%M")}.
Code: xc-lab `{git(LAB, "rev-parse", "--short", "HEAD")}`{dirty}, xc-dynamics `{git(pieces.PREPROCESSING.parents[1], "rev-parse", "--short", "HEAD")}` (pre-processing).

- **What.** The pieces of `decomposition/run_objects.py` (same flights per chunk, same piece index) with at least {MIN_GLIDES} glide:
  paragliders, declared open, logger up to {selection.MAX_DT_S:g} s, at least {selection.MIN_MASK:.0%} of the route in the Alps or Pyrenees mask.
- **Route.** Glides as flown and breaks along their chord, resampled every {STEP_M:g} m of arc length (`model/corr.arc_resample`), in
  Lambert-93 (EPSG:2154) metres. Piece p holds the points `xy[off[p]:off[p + 1]]` (float32, offsets from its first point, so
  point i is at arc length {STEP_M:g} i m) and `origin[p]` (float64, its first point): the position is `xy + origin`.
- **Per piece.** {", ".join(COLUMNS)}: `range` the mask with the larger share of the route, `piece` the index in the flight
  (as in the other caches), `L` the route length (m), `T` the duration (s), `block` -1 for a flight outside the grouping run.
- **Files.** `chunk_<n>.npz`, {CHUNK} flights each in order of flight id; `stat_*` counters.
- **Run.** {json.dumps(tot)}.
""")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", type=int, help="trial on this many candidate flights, into sample/")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    table, counts = selection.candidates()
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
    for k, (name, c) in enumerate(results, 1):
        print(f"{name}: {int(c['flights'])} flights, {int(c['kept'])}/{int(c['pieces'])} pieces kept, {int(c['errors'])} errors, "
              f"{c['seconds']:.0f} s, peak {c['maxrss_mb']:.0f} MB; {k}/{len(todo)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()
    tot = totals(folder)
    write_parameters(folder, tot)
    print(json.dumps(tot), flush=True)


if __name__ == "__main__":
    main()
