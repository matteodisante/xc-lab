"""The per-piece cache of the object crest + clock (crest_clock.py), for the pieces of the decomposition that hold a glide (same flights,
chunks and piece indices as decomposition/run_objects.py): the sums of sums.py of the DRAWS draws of a piece, averaged over them.

Cache: CACHE / NAME, one `chunk_<n>.npz` per CHUNK flights (written whole, then renamed; a chunk that exists is skipped) and
PARAMETERS.md. Per piece: flight_id, piece, range, T, L, has_path (a path as long as the route exists; if not the sums are 0) and the
sums n (P, lags), sum2 (P, 1, lags), sumq (P, 1, q, lags), hist (P, 1, taus, bins). A trial (--sample N) runs N chunks chosen at
random into the same folder, which the full run then skips.

    common/memguard.sh 3 uv run python -m analyses.motion.against.run_clock --sample 3 --workers 1
    common/memguard.sh 3 uv run python -m analyses.motion.against.run_clock --workers 4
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

from analyses.motion.against import route_cache
from analyses.motion.against.crest_clock import DRAWS, crest_clock
from analyses.motion.against.crest_set import Crests
from analyses.motion.crests import crest_paths as cp
from analyses.motion.decomposition import pieces, selection, sums
from analyses.motion.decomposition.objects import piece_objects
from analyses.motion.decomposition.run_objects import CHUNK, SEED, git, read_runs

LAB = Path(__file__).resolve().parents[3]
CACHE = route_cache.CACHE
NAME = f"{cp.paths_folder().name}_clock{DRAWS}"
MIN_GLIDES = route_cache.MIN_GLIDES
SAMPLE_SEED = 20261201
STATS = ("flights", "errors", "pieces", "no_path", "seconds", "maxrss_mb")
EMPTY = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
_STATE = {}


def init():
    _STATE["masks"] = selection.load_masks()
    _STATE["crests"] = {r: Crests(r) for r in selection.REGIONS}


def piece_record(flight_id, j, objects, info, best):
    """The row of one piece: the sums of its draws of crest + clock averaged over the draws (zeros if no path is as long as the route)."""
    x = crest_clock(_STATE["crests"][best], objects["clock"], np.random.default_rng([SEED, flight_id, j]))
    names = tuple(range(DRAWS))
    if x is None:
        n = np.where(sums.LAGS <= info["T"], info["T"] + 1 - sums.LAGS, 0)
        got = (n, np.zeros((1, len(sums.LAGS))), np.zeros((1, len(sums.Q), len(sums.LAGS))), np.zeros((1, len(sums.HIST_TAUS), sums.N_BINS)))
    else:
        n, s2, sq, h = sums.piece_sums(dict(enumerate(x)), info["v"], names)
        got = (n, s2.mean(0, keepdims=True), sq.mean(0, keepdims=True), h.sum(0, keepdims=True))
    return dict(flight_id=flight_id, piece=j, range=best, T=info["T"], L=info["L"], has_path=x is not None,
                n=got[0], sum2=got[1], sumq=got[2], hist=got[3])


def measure_flight(row, runs):
    """Records of the pieces of one flight that the decomposition keeps with a glide."""
    found, _, _ = pieces.flight_pieces(selection.TRACKS / row.path, row.sampling_s, row.shift, runs)
    out = []
    for j, p in enumerate(found):
        made = piece_objects(p["xy"], p["glide"])
        if made is None or made[1]["n_glides"] < MIN_GLIDES:
            continue
        share = selection.route_share(_STATE["masks"], made[0]["route_clock"])
        best = max(share, key=share.get)
        if share[best] >= selection.MIN_MASK:
            out.append(piece_record(row.flight_id, j, *made, best))
    return out


def process_chunk(job):
    """One file of the cache: the pieces of the flights of `rows`. Returns its name and counters."""
    path, rows = job
    start = time.time()
    runs = read_runs(rows)
    records, total = [], dict.fromkeys(STATS, 0.0)
    for row in rows.itertuples():
        try:
            got = measure_flight(row, runs.get(row.flight_id, EMPTY))
        except Exception as e:  # a flight that fails is counted and named, the chunk goes on
            total["errors"] += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            continue
        records += got
        total["flights"] += 1
    total["pieces"], total["no_path"] = len(records), sum(not r["has_path"] for r in records)
    total["seconds"] = time.time() - start
    total["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS
    save(path, records, total)
    return path.name, total


def save(path, records, total):
    """Write the chunk atomically."""
    out = {k: np.array([r[k] for r in records]) for k in ("flight_id", "piece", "range", "T", "L", "has_path")}
    for k, shape in (("n", (len(sums.LAGS),)), ("sum2", (1, len(sums.LAGS))), ("sumq", (1, len(sums.Q), len(sums.LAGS))),
                     ("hist", (1, len(sums.HIST_TAUS), sums.N_BINS))):
        out[k] = np.stack([r[k] for r in records]).astype(np.int32 if k in ("n", "hist") else np.float64) if records \
            else np.zeros((0,) + shape, np.float64)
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
    dirty = " (uncommitted changes)" if git(LAB, "status", "--porcelain", "--untracked-files=no") else ""
    (folder / "PARAMETERS.md").write_text(f"""# Crest + clock (motion plan, step "Flights against crests", Q7)

Written by `xc-lab/analyses/motion/against/run_clock.py` on {time.strftime("%Y-%m-%d %H:%M")}.
Code: xc-lab `{git(LAB, "rev-parse", "--short", "HEAD")}`{dirty}, xc-dynamics `{git(pieces.PREPROCESSING.parents[1], "rev-parse", "--short", "HEAD")}` (pre-processing).

- **What.** For every piece of the decomposition with at least {MIN_GLIDES} glide (same selection as `decomposition/run_objects.py`), the sums of
  `decomposition/sums.py` of the object X_c(t) = P(S(t)): the clock S(t) of the piece (glides at their real speed, breaks along their chord)
  on a crest path P of the same range (the mask with the larger share of the route) at least as long as the route L = S(T).
- **Draws.** {DRAWS} per piece: a path uniform among the paths of at least L, a start uniform on [0, length - L], a direction at random;
  the sums are averaged over the draws (`n` is the count of origins of one draw). Seed `[{SEED}, flight_id, piece index]`.
  Crest paths: `{cp.paths_folder()}`.
- **No path.** A piece with no path of its range as long as its route has `has_path` False and sums 0.
- **Files.** `chunk_<n>.npz`, {CHUNK} flights each in order of flight id (the chunks of the decomposition). Per piece: flight_id, piece, range, T, L,
  has_path; sums `n` (P, lags), `sum2` (P, 1, lags), `sumq` (P, 1, q, lags), `hist` (P, 1, taus, bins; the sum over the draws) as in
  `decomposition/PARAMETERS.md`; `stat_*` counters. Lags, q and histograms are those of `sums.py`.
- **Run.** {json.dumps(tot)}.
""")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", type=int, help="run only this many chunks, chosen at random")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    table, counts = selection.candidates()
    print(json.dumps(counts), flush=True)
    folder = CACHE / NAME
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(folder / f"chunk_{i:05d}.npz", table.iloc[a:a + CHUNK]) for i, a in enumerate(range(0, len(table), CHUNK))]
    if args.sample:
        jobs = [jobs[i] for i in sorted(np.random.default_rng(SAMPLE_SEED).choice(len(jobs), args.sample, replace=False))]
    todo = [j for j in jobs if not j[0].exists()]
    print(f"{len(jobs)} chunks, {len(todo)} to do, {args.workers} workers -> {folder}", flush=True)
    t0 = time.time()
    if args.workers == 1:
        init()
        results, pool = map(process_chunk, todo), None
    else:
        pool = Pool(args.workers, initializer=init)
        results = pool.imap_unordered(process_chunk, todo)
    for k, (name, c) in enumerate(results, 1):
        print(f"{name}: {int(c['flights'])} flights, {int(c['pieces'])} pieces ({int(c['no_path'])} without a path), {int(c['errors'])} errors, "
              f"{c['seconds']:.0f} s, peak {c['maxrss_mb']:.0f} MB; {k}/{len(todo)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()
    tot = totals(folder)
    write_parameters(folder, tot)
    print(json.dumps(tot), flush=True)


if __name__ == "__main__":
    main()
