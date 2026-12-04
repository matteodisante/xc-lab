"""Flights against the crest NETWORK (network.py): the network, the follows of the routes and of the null routes, and the direction memory
along the network. Three stages, each resumable by chunk; the aggregation is aggregate_network.py.

    common/memguard.sh 3 uv run python -m analyses.motion.against.run_network build
    common/memguard.sh 10 uv run python -m analyses.motion.against.run_network follow --workers 8 [--sample N]
    common/memguard.sh 8 uv run python -m analyses.motion.against.run_network geom --workers 8

build: the network of each range (network.build) -> NET/net_<region>.npz, diagnostics in NET/network_<region>.json.
follow: per chunk of the route cache (route_cache.py; same chunks, same order), the row of numbers (network.route_row: the distance to the
  network, the follows with their along-length, the gaps between follows as jumps or same crest) of every route and of its N_NULL null routes,
  the same null routes as run_pairing.py (same seeds) -> FOLLOW/chunk_<n>.npz.
geom: per range N_ORIGINS origins uniform by network length (seeded), in chunks of CHUNK_ORIGINS: sums of cos by 50 km cell of the origin and
  lag bin of one step, for C_net (explore) and C_walk (walks) -> GEOM/<region>_<n>.npz.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"  # why: one thread per worker, the pool is the parallelism

import argparse
import json
import resource
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from analyses.motion.against import network as nw, pairing, route_cache, run_pairing
from analyses.motion.crests import crest_paths as cp, run_paths
from analyses.motion.decomposition import selection
from analyses.motion.decomposition.run_objects import SEED, git

LAB = Path(__file__).resolve().parents[3]
CACHE = route_cache.CACHE
NET = CACHE / nw.network_name()
N_NULL = run_pairing.N_NULL
FOLLOW = CACHE / (f"{nw.network_name()}_follow_delta{'-'.join(f'{d:g}' for d in nw.DELTAS_M)}_bridge{nw.BRIDGE_M:g}_null{N_NULL}"
                  f"_along{nw.ALONG_FACTOR:g}x+{nw.ALONG_EXTRA:g}d_cross{nw.CROSS_DELTAS:g}d_jump{nw.JUMP_DELTAS:g}d")
CHUNK_ORIGINS = 1000
SEED_ORIGINS = 20261204
GEOM = CACHE / f"{nw.network_name()}_cnet_origins{nw.N_ORIGINS}_umax{nw.U_MAX_M:g}_cell{nw.CELL_M / 1e3:g}km_chord{nw.CHORD}_probe{nw.PROBE_M:g}"
REGIONS = selection.REGIONS
N_BINS = int(round(nw.U_MAX_M / nw.STEP_M))
_STATE = {}


# --- build ------------------------------------------------------------------------------------------------------

def build(region):
    t0 = time.time()
    d = run_paths.load(region)
    keep = cp.select(d["dd"], d["hr"])[d["seg"]]
    net, diag = nw.build(d["e"][keep], int(d["w"]), float(d["x0"]), float(d["y0"]))
    edges = np.repeat(np.arange(len(net.pos), dtype=np.int32), net.deg)
    sel = edges < net.nbr
    NET.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(NET / f"net_{region}.npz", pos=net.pos, edges=np.c_[edges[sel], net.nbr[sel]])
    diag.update(region=region, seconds=time.time() - t0, peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30)
    (NET / f"network_{region}.json").write_text(json.dumps(diag, indent=1))
    print(json.dumps(diag), flush=True)


def load(region):
    """The network of a range (network.from_edges of the saved points and edges)."""
    z = np.load(NET / f"net_{region}.npz")
    return nw.from_edges(z["pos"], z["edges"].astype(np.int64))


def write_parameters(path, text):
    dirty = " (uncommitted changes)" if git(LAB, "status", "--porcelain", "--untracked-files=no") else ""
    path.write_text(f"{text}\nWritten on {time.strftime('%Y-%m-%d %H:%M')} by `xc-lab/analyses/motion/against/run_network.py`, xc-lab "
                    f"`{git(LAB, 'rev-parse', '--short', 'HEAD')}`{dirty}.\n")


def parameters_net():
    d = {r: json.loads((NET / f"network_{r}.json").read_text()) for r in REGIONS}
    write_parameters(NET / "PARAMETERS.md", f"""# The crest network of the two ranges (motion plan, flights against crests: the network instead of the paths)

Code: `xc-lab/analyses/motion/against/network.py`. Input: the divide network of the whole range `{cp.divides.network_folder().name}` (`crests/run_divides.py`).

- **Segments.** d_d at least {cp.DD_MIN_M:g} m and HR at least {cp.HR_MIN_M:g} m (`crest_paths.select`); no split into paths, no U-turn cut, no length drop.
- **Points.** Those of the main-branch paths of `crest_paths` (smoothing spline with SMOOTH_M = {cp.SMOOTH_M:g} m, a point every {nw.STEP_M:g} m of arc length),
  with the points that sit on one node of the segment graph (junction, end of a path, closed loop) glued into one. Edges join consecutive points, weight =
  distance. Cycles kept.
- **Files.** `net_<region>.npz` (`pos` Lambert-93 m, `edges` pairs of point ids), `network_<region>.json` (the counts, the shift of a point by the gluing).
- **Result.** {json.dumps({r: {k: d[r][k] for k in ('km', 'points', 'junctions', 'leaves', 'components', 'segment_components')} for r in REGIONS})}.
""")


# --- follow -----------------------------------------------------------------------------------------------------

def init_follow():
    _STATE["masks"] = {r: pairing.Mask(*m) for r, m in selection.load_masks().items()}
    _STATE["net"] = {r: load(r) for r in REGIONS}
    _STATE["tree"] = {r: cKDTree(_STATE["net"][r].pos) for r in REGIONS}


def follow_chunk(job):
    """One chunk of the route cache: the rows of its routes and of their null routes (as run_pairing.piece_rows). Returns its name and counters."""
    path, source = job
    start = time.time()
    m, xy, off = route_cache.read(source)
    real, null, has = [], [], []
    for p in range(len(m["L"])):
        r, route = str(m["range"][p]), xy[off[p]:off[p + 1]]
        flight_id, piece = int(m["flight_id"][p]), int(m["piece"][p])
        nulls = [pairing.null_route(route, _STATE["masks"][r], np.random.default_rng([SEED, flight_id, piece, k])) for k in range(N_NULL)]
        ok = all(x is not None for x in nulls)
        tree, net = _STATE["tree"][r], _STATE["net"][r]
        real.append(nw.route_row(tree, net, route))
        null.append(np.array([nw.route_row(tree, net, x) for x in nulls]) if ok else np.zeros((N_NULL, nw.COLUMNS)))
        has.append(ok)
    total = dict(pieces=len(has), no_null=len(has) - sum(has), points=float(off[-1]), seconds=time.time() - start,
                 maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    out = {k: m[k] for k in ("flight_id", "piece", "range", "L")}
    out.update(has_null=np.array(has, bool), real=np.array(real).reshape(-1, nw.COLUMNS), null=np.array(null).reshape(-1, N_NULL, nw.COLUMNS),
               **{f"stat_{k}": np.array(v) for k, v in total.items()})
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **out)
    tmp.replace(path)
    return path.name, total


def totals(folder, stats=("pieces", "no_null", "points", "seconds", "maxrss_mb")):
    t, files = dict.fromkeys(stats, 0.0), sorted(folder.glob("chunk_*.npz"))
    for f in files:
        z = np.load(f)
        for k in stats:
            t[k] = max(t[k], float(z[f"stat_{k}"])) if k == "maxrss_mb" else t[k] + float(z[f"stat_{k}"])
    return dict(chunks=len(files), **t)


def pool_run(fn, todo, workers, init, label):
    t0 = time.time()
    if workers == 1:
        init()
        results, pool = map(fn, todo), None
    else:
        pool = Pool(workers, initializer=init)
        results = pool.imap_unordered(fn, todo)
    for k, (name, c) in enumerate(results, 1):
        print(f"{name}: {label(c)}; {k}/{len(todo)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()


def follow(args):
    FOLLOW.mkdir(parents=True, exist_ok=True)
    jobs = [(FOLLOW / f.name, f) for f in sorted(run_pairing.ROUTES.glob("chunk_*.npz")) if not f.name.startswith("._")]
    if args.sample:
        jobs = [jobs[i] for i in sorted(np.random.default_rng(run_pairing.SAMPLE_SEED).choice(len(jobs), args.sample, replace=False))]
    todo = [j for j in jobs if not j[0].exists()]
    print(f"{len(jobs)} chunks, {len(todo)} to do, {args.workers} workers -> {FOLLOW}", flush=True)
    pool_run(follow_chunk, todo, args.workers, init_follow,
             lambda c: f"{int(c['pieces'])} pieces, {c['points'] / 1e6:.1f} M points, {c['seconds']:.0f} s, peak {c['maxrss_mb']:.0f} MB")
    tot = totals(FOLLOW)
    write_parameters(FOLLOW / "PARAMETERS.md", f"""# Routes against the crest network: follows, along-lengths and jumps (motion plan, flights against crests)

Network: `{NET}` (`network.py`). Routes: `{run_pairing.ROUTES}`, same chunks and order; null routes as `run_pairing.py` (same seeds, {N_NULL} per route).

- **Row.** {nw.COLUMNS} numbers per route (`network.route_row`): `hist` {nw.N_D} counts of d (distance to the nearest network point) on the edges
  {np.round(nw.D_EDGES, 1).tolist()} m; `points`; per delta in {list(nw.DELTAS_M)} m, on {nw.N_F} bins of length ({np.round(nw.F_EDGES).tolist()} m), the counts of the
  complete and of the censored follows by length, by along-length, then of the gaps g between consecutive follows that are jumps and of those that stay on
  one crest; then the points followed, the number of crossings and the number of follows whose along-length is the bound.
- **Follow.** A maximal run of points with d < delta, runs of d >= delta shorter than {nw.BRIDGE_M:g} m between two such runs bridged; censored when it touches the first or the last point of the route.
- **Along-length.** The geodesic distance on the {nw.STEP_M:g} m network graph (A*) between the nearest network points of the first and the last point of a follow; where the
  two are in different components or farther than {nw.ALONG_FACTOR:g} follow lengths + {nw.ALONG_EXTRA:g} delta along the network, the bound is used and the follow is counted in `far`.
  A crossing is a follow of along-length below {nw.CROSS_DELTAS:g} delta.
- **Gaps.** g = the route arc length between the last point of a follow and the first of the next; n = the geodesic distance between their nearest network points
  (infinite in two components). `same` (same crest) when n <= g + {nw.JUMP_DELTAS:g} delta, `jump` otherwise.
- **Files.** `chunk_<n>.npz`: flight_id, piece, range, L, has_null, `real` (P, {nw.COLUMNS}), `null` (P, {N_NULL}, {nw.COLUMNS}), `stat_*`.
- **Run.** {json.dumps(tot)}.
""")
    print(json.dumps(tot), flush=True)


# --- geometry ---------------------------------------------------------------------------------------------------

def region_origins(region, net):
    """The N_ORIGINS origins of a range (ids, 50 km cell codes, first-direction numbers): seeded, the same in every chunk."""
    return nw.origins(net, nw.N_ORIGINS, np.random.default_rng([SEED_ORIGINS, REGIONS.index(region)]))


def init_geom():
    _STATE["net"], _STATE["orig"] = {}, {}
    for r in REGIONS:
        _STATE["net"][r] = load(r)
        _STATE["orig"][r] = region_origins(r, _STATE["net"][r])


def geom_chunk(job):
    path, region, k = job
    start = time.time()
    net, (o, cell, pick) = _STATE["net"][region], _STATE["orig"][region]
    sl = slice(k * CHUNK_ORIGINS, (k + 1) * CHUNK_ORIGINS)
    n_cells = int(cell.max()) + 1
    a, w = np.zeros((n_cells, N_BINS + 1, 2)), np.zeros((n_cells, N_BINS + 1, 2))
    nw.explore(net.pos, net.indptr, net.nbr, net.wt, o[sl], cell[sl], nw.U_MAX_M, nw.STEP_M, N_BINS, nw.CHORD, a)
    nw.walks(net.pos, net.indptr, net.nbr, net.wt, o[sl], cell[sl], pick[sl], nw.U_MAX_M, nw.STEP_M, N_BINS, nw.CHORD, round(nw.PROBE_M / nw.STEP_M), w)
    total = dict(origins=int(len(o[sl])), seconds=time.time() - start, maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, net=a, walk=w, **{f"stat_{k}": np.array(v) for k, v in total.items()})
    tmp.replace(path)
    return path.name, total


def geom(args):
    GEOM.mkdir(parents=True, exist_ok=True)
    jobs = [(GEOM / f"{r}_{k:03d}.npz", r, k) for r in REGIONS for k in range(nw.N_ORIGINS // CHUNK_ORIGINS)]
    if args.sample:
        jobs = jobs[:args.sample]
    todo = [j for j in jobs if not j[0].exists()]
    print(f"{len(jobs)} chunks, {len(todo)} to do, {args.workers} workers -> {GEOM}", flush=True)
    pool_run(geom_chunk, todo, args.workers, init_geom, lambda c: f"{int(c['origins'])} origins, {c['seconds']:.0f} s, peak {c['maxrss_mb']:.0f} MB")
    files = [f for f in sorted(GEOM.glob("*_*.npz")) if not f.name.startswith("._")]
    tot = dict(chunks=len(files), seconds=sum(float(np.load(f)["stat_seconds"]) for f in files),
               maxrss_mb=max(float(np.load(f)["stat_maxrss_mb"]) for f in files))
    write_parameters(GEOM / "PARAMETERS.md", f"""# Direction memory along the crest network (motion plan, flights against crests)

Network: `{NET}` (`network.py`).

- **Origins.** {nw.N_ORIGINS} per range, uniform by network length (a point weighs half the length of its edges), seed `[{SEED_ORIGINS}, region index]`, in chunks of {CHUNK_ORIGINS}.
- **C_net.** From each origin, Dijkstra on the {nw.STEP_M:g} m graph up to {nw.U_MAX_M:g} m; each point reached at geodesic distance u adds the cosine between the tangent
  at the origin and the tangent at the point, both oriented along the shortest path (chords of {nw.CHORD} hops), to the bin round(u / {nw.STEP_M:g}).
- **C_walk.** One walk per origin: a random first neighbour, then at each junction the branch of least deflection (its direction over {nw.PROBE_M:g} m against the
  direction of the last {nw.PROBE_M:g} m), until a leaf or {nw.U_MAX_M:g} m.
- **Files.** `<region>_<n>.npz`: `net`, `walk` (cells of {nw.CELL_M / 1e3:g} km of the origin, {N_BINS + 1} bins, [sum of cos, pairs]), `stat_*`.
- **Run.** {json.dumps(tot)}.
""")
    print(json.dumps(tot), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("build", "follow", "geom"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--sample", type=int, help="follow: this many chunks chosen at random; geom: the first N chunks")
    args = p.parse_args()
    if args.stage == "build":
        for r in REGIONS:
            build(r)
        parameters_net()
    else:
        {"follow": follow, "geom": geom}[args.stage](args)


if __name__ == "__main__":
    main()
