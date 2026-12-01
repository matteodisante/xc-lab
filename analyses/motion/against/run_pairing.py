"""The per-piece cache of the pairing of the routes with the crest paths (pairing.py), for the pieces of the route cache (route_cache.py;
same chunks, same order): the row of numbers of the route, and of N_NULL null routes.

A null route is the route turned by a random angle about its centroid and moved to a random place of the mask of its range (pairing.null_route);
a route with no such place has no null (`has_null` False, its null rows are 0).

Cache: CACHE / NAME, one `chunk_<n>.npz` per chunk of the route cache (written whole, then renamed; a chunk that exists is skipped) and
PARAMETERS.md. Per piece: flight_id, piece, range, L, has_null, `real` (P, COLUMNS) and `null` (P, N_NULL, COLUMNS). A trial (--sample N) runs N
chunks chosen at random into the same folder, which the full run then skips.

    common/memguard.sh 3 uv run python -m analyses.motion.against.run_pairing --sample 3 --workers 1
    common/memguard.sh 3 uv run python -m analyses.motion.against.run_pairing --workers 4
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

from analyses.motion.against import pairing, route_cache
from analyses.motion.against.crest_set import Crests
from analyses.motion.crests import crest_paths as cp
from analyses.motion.decomposition import pieces, selection
from analyses.motion.decomposition.run_objects import SEED, git

LAB = Path(__file__).resolve().parents[3]
CACHE = route_cache.CACHE
N_NULL = 2  # why: one null per route, a second to see whether the first is enough
NAME = f"{cp.paths_folder().name}_pairing_hold{pairing.HOLD_MIN_M:g}_pull{pairing.PULL_DS_M:g}_null{N_NULL}_cos{pairing.N_C}"
ROUTES = CACHE / route_cache.NAME
SAMPLE_SEED = 20261201
STATS = ("pieces", "no_null", "points", "seconds", "maxrss_mb")
_STATE = {}


def init():
    _STATE["masks"] = {r: pairing.Mask(*m) for r, m in selection.load_masks().items()}
    _STATE["crests"] = {r: Crests(r) for r in selection.REGIONS}


def piece_rows(crests, mask, flight_id, piece, route):
    """(real row, null rows (N_NULL, COLUMNS), has_null) of a route."""
    nulls = [pairing.null_route(route, mask, np.random.default_rng([SEED, flight_id, piece, k])) for k in range(N_NULL)]
    has = all(x is not None for x in nulls)
    rows = np.array([pairing.route_row(crests, x) for x in nulls]) if has else np.zeros((N_NULL, pairing.COLUMNS))
    return pairing.route_row(crests, route), rows, has


def process_chunk(job):
    """One file of the cache, from a chunk of the route cache. Returns its name and counters."""
    path, source = job
    start = time.time()
    m, xy, off = route_cache.read(source)
    real, null, has = [], [], []
    for p in range(len(m["L"])):
        r = str(m["range"][p])
        a, b, h = piece_rows(_STATE["crests"][r], _STATE["masks"][r], int(m["flight_id"][p]), int(m["piece"][p]), xy[off[p]:off[p + 1]])
        real.append(a)
        null.append(b)
        has.append(h)
    total = dict(pieces=len(has), no_null=len(has) - sum(has), points=float(off[-1]), seconds=time.time() - start,
                 maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)  # bytes on macOS
    out = {k: m[k] for k in ("flight_id", "piece", "range", "L")}
    out.update(has_null=np.array(has, bool), real=np.array(real).reshape(-1, pairing.COLUMNS),
               null=np.array(null).reshape(-1, N_NULL, pairing.COLUMNS), **{f"stat_{k}": np.array(v) for k, v in total.items()})
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **out)
    tmp.replace(path)
    return path.name, total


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
    P = pairing
    (folder / "PARAMETERS.md").write_text(f"""# Routes paired with the crest paths (motion plan, step "Flights against crests", Q6)

Written by `xc-lab/analyses/motion/against/run_pairing.py` on {time.strftime("%Y-%m-%d %H:%M")}.
Code: xc-lab `{git(LAB, "rev-parse", "--short", "HEAD")}`{dirty}, xc-dynamics `{git(pieces.PREPROCESSING.parents[1], "rev-parse", "--short", "HEAD")}` (pre-processing).

- **What.** For every piece of the route cache `{ROUTES}` (same chunks and order), each point of the route (every {P.STEP_M:g} m of arc length)
  paired with the nearest point of the crest paths of its range (`{cp.paths_folder()}`): signed horizontal distance d, path.
- **Row.** {P.COLUMNS} numbers per route (`pairing.route_row`): `hist` {P.N_D} counts of |d| on the edges {np.round(P.D_EDGES, 1).tolist()} m; `hold` {P.N_H} counts of
  the complete holds on the edges {np.round(P.HOLD_EDGES).tolist()} m; 3 scalars (points, points whose path is at least {P.LONG_PATH_M:g} m long, length in the
  first and last run, m); `pull_n`, `pull_sum` {P.N_P} bins each of |d| ({P.PULL_EDGES.tolist()} m): the origins and the sum of |d(s + {P.PULL_DS_M:g} m)| - |d(s)|;
  `head` {P.N_P} x {P.N_C} counts of cos phi = -(|d(s + {P.STEP_M:g} m)| - |d(s)|) / {P.STEP_M:g} m on the edges {P.COS_EDGES.round(2).tolist()} per bin of |d(s)|, and
  `head_sum` the sum of cos phi per bin (phi: the angle between the route and the direction to the nearest crest point).
- **Holds.** Runs of one nearest path; a run shorter than {P.HOLD_MIN_M:g} m joins the run before it; the first and the last run are not holds.
- **Null.** {N_NULL} per route: turned by a random angle about its centroid, centroid a random point of a random cell of the mask of its range,
  accepted when at least {P.MIN_MASK:.0%} of the route (read every {P.SUB} points) is inside the mask, up to {P.MAX_TRIES} tries; else no null. Seed `[{SEED}, flight_id, piece, k]`.
- **Files.** `chunk_<n>.npz`: flight_id, piece, range, L, has_null, `real` (P, {P.COLUMNS}), `null` (P, {N_NULL}, {P.COLUMNS}); `stat_*` counters.
- **Run.** {json.dumps(tot)}.
""")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", type=int, help="run only this many chunks, chosen at random")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    folder = CACHE / NAME
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(folder / f.name, f) for f in sorted(ROUTES.glob("chunk_*.npz")) if not f.name.startswith("._")]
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
        print(f"{name}: {int(c['pieces'])} pieces ({int(c['no_null'])} without a null), {c['points'] / 1e6:.1f} M points, {c['seconds']:.0f} s, "
              f"peak {c['maxrss_mb']:.0f} MB; {k}/{len(todo)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()
    tot = totals(folder)
    write_parameters(folder, tot)
    print(json.dumps(tot), flush=True)


if __name__ == "__main__":
    main()
