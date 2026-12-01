"""The per-piece cache of turnback.py: for every piece kept by run_model.py (same flights, same selection) the split, home and edge
sums of turnback.piece_sums.

Cache: CACHE / NAME, one `chunk_<n>.npz` per CHUNK flights (those of run_model.py; written whole, then renamed; a chunk that exists is
skipped) and PARAMETERS.md. Trials go to CACHE / NAME / sample.

    common/memguard.sh 1.5 uv run python -m analyses.motion.model.run_turnback --sample 600 --workers 1
    common/memguard.sh 3 uv run python -m analyses.motion.model.run_turnback --workers 4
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

import numpy as np
import pandas as pd

from analyses.motion.decomposition import pieces, selection
from analyses.motion.decomposition.objects import piece_objects
from analyses.motion.decomposition.run_objects import CHUNK, SEED, git, read_runs
from analyses.motion.model import corr, turnback
from analyses.motion.model.run_model import CACHE, COLUMNS, LAB, MIN_GLIDES, STATS, totals
from analyses.motion.model.turnback import NAME

META = [c for c in COLUMNS if c != "L_path"]
_STATE = {}


def init():
    _STATE["masks"] = selection.load_masks()
    _STATE["fields"] = {r: turnback.distance_field(*m) for r, m in _STATE["masks"].items()}


def measure_flight(row, runs):
    """Records of the kept pieces of one flight (the selection of run_model.measure_flight), and its counters."""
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
        share = selection.route_share(_STATE["masks"], objects["route_clock"])
        best = max(share, key=share.get)
        if share[best] < selection.MIN_MASK or info["n_glides"] < MIN_GLIDES:
            continue
        t1 = time.time()
        got = turnback.piece_sums(objects, _STATE["fields"][best])
        c["t_sums"] += time.time() - t1
        if got is None:
            continue
        c["kept"] += 1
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
    out = {k: np.array([r[k] for r in records]) for k in META}
    for k in ("split_num", "split_cnt", "home_num", "home_cnt", "edge_num", "edge_cnt"):
        out[k] = np.stack([r[k] for r in records]) if records else np.zeros((0, 2, 1))
    out.update({f"stat_{k}": np.array(v) for k, v in total.items()})
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **out)
    tmp.replace(path)
    return path.name, total, time.time() - start


def write_parameters(folder, tot):
    dirty = " (uncommitted changes)" if git(LAB, "status", "--porcelain", "--untracked-files=no") else ""
    ks = ", ".join(str(int(x)) for x in corr.KS)
    (folder / "PARAMETERS.md").write_text(f"""# Per-piece sums of the turn back (motion plan, second round, step 1)

Written by `xc-lab/analyses/motion/model/run_turnback.py` on {time.strftime("%Y-%m-%d %H:%M")}.
Code: xc-lab `{git(LAB, "rev-parse", "--short", "HEAD")}`{dirty}, xc-dynamics `{git(pieces.PREPROCESSING.parents[1], "rev-parse", "--short", "HEAD")}` (pre-processing).

- **What.** The pieces of `model/run_model.py` (same flights, same chunks, same selection: paragliders, declared open, logger up to
  {selection.MAX_DT_S:g} s, at least {selection.MIN_MASK:.0%} of the route in the mask, at least {MIN_GLIDES} glide), with at least one 10 m step.
- **Route.** `route_clock` resampled every {corr.H_M:g} m of arc length (as `corr.py`), unit tangents, n steps, position of step j p = (j + 1/2) / n.
- **Split** (`split_num`, `split_cnt`: P, 2 = early p <= 1/2 then late, lag k = {ks}; only for L >= {turnback.COHORT_MIN_M / 1e3:g} km, 0 else):
  sum of t_(j-k) . t_j over the pairs whose later step j is in the class, and the pairs.
- **Home** (`home_num`, `home_cnt`: P, 2, {turnback.HOME_BINS}): sum of t . e_home in bins of p, e_home the unit vector from the midpoint of the
  step to the start of the route; row 0 all steps, row 1 the steps at least {turnback.FAR_M:g} m from the start.
- **Edge** (`edge_num`, `edge_cnt`: P, 2, {turnback.N_EDGE}): sum of cos psi = (d_(j+1) - d_j) / |r_(j+1) - r_j|, d the signed distance to the
  edge of the 1 km mask of the region (positive inside, bilinear between cell centres, `{selection.MASKS.name}`), in bins of the mean d of the
  step, edges {turnback.EDGE_M.tolist()} m; row 0 early half (p <= 1/2), row 1 late half.
- **Files.** `chunk_<n>.npz`, {CHUNK} flights each in order of flight id; per piece: {", ".join(META)}; `stat_*` counters.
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
    for k, (name, c, seconds) in enumerate(results, 1):
        print(f"{name}: {int(c['flights'])} flights, {int(c['kept'])}/{int(c['pieces'])} pieces kept, {int(c['errors'])} errors, "
              f"{seconds:.0f} s, peak {c['maxrss_mb']:.0f} MB; {k}/{len(todo)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()
    tot = totals(folder)
    write_parameters(folder, tot)
    print(json.dumps(tot), flush=True)


if __name__ == "__main__":
    main()
