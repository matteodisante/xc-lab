"""The per-flight cache of the declared course: for every flight of run_model.py's selection, the turn points of its course (course.py) for the K
of its FFVL type, and the direction sums of the route stretches between them.

Cache: CACHE / NAME, one `chunk_<n>.npz` per CHUNK flights (those of run_model.py; written whole, then renamed; a chunk that exists is skipped)
and PARAMETERS.md. Trials go to CACHE / NAME / sample. Per chunk three groups of arrays:
  segments (no prefix, the keys of run_model.py so that route_memory.stream reads them): the stretches of the kept pieces of at least MIN_SEGMENT_M
      between turn points, with flight_id, pilot, date, block, piece, T, n_glides, L, dir_num, dir_cnt, msd_num;
  pieces (`pc_`): every kept piece with flight_id, piece, L and tp (3, the arc length of each turn point inside it, NaN if none);
  flights (`fl_`): every flight with a kept piece: flight_id, k, angle (3), frac (4), total (route length of its pieces), n_points.

    common/memguard.sh 1.5 uv run python -m analyses.motion.model.run_legs --sample 600 --workers 1
    common/memguard.sh 3 uv run python -m analyses.motion.model.run_legs --workers 4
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
from analyses.motion.model import corr, course
from analyses.motion.model.route_types import TURNS
from analyses.motion.model.run_model import CACHE, LAB, MIN_GLIDES, STATS, totals

NAME = "legs_declared_dt5_mask90_glide1_h10m_dp500m_window2km_seg1km"
MIN_SEGMENT_M = 1000.0  # m; why: the classes of route_memory start at 1 km
MAX_TP = 3
SEG_META = ("flight_id", "pilot", "date", "block", "piece", "T", "n_glides", "L")
_STATE = {}


def init():
    _STATE["masks"] = selection.load_masks()
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "flight_type"], dtype=str).drop_duplicates("flight_id")
    _STATE["turns"] = dict(zip(cat["flight_id"].astype(np.int64), cat["flight_type"].map(TURNS).fillna(-1).astype(int)))


def measure_flight(row, runs):
    """(segment records, piece records, the flight record or None, counters) of one flight."""
    t0 = time.time()
    found, _, _ = pieces.flight_pieces(selection.TRACKS / row.path, row.sampling_s, row.shift, runs)
    c = dict(pieces=0, kept=0, t_sums=0.0)
    valid = []
    for j, p in sorted(enumerate(found), key=lambda x: x[1]["t0"]):
        made = piece_objects(p["xy"], p["glide"])
        if made is None:
            continue
        objects, info = made
        c["pieces"] += 1
        share = selection.route_share(_STATE["masks"], objects["route_clock"])
        keep = max(share.values()) >= selection.MIN_MASK and info["n_glides"] >= MIN_GLIDES
        valid.append((j, objects, info, keep))
    c["kept"] = sum(v[3] for v in valid)
    k = _STATE["turns"].get(row.flight_id, -1)
    if not c["kept"]:
        return [], [], None, c
    t1 = time.time()
    tp = np.full((len(valid), MAX_TP), np.nan)
    flight = dict(flight_id=row.flight_id, k=k, angle=np.full(MAX_TP, np.nan), frac=np.full(MAX_TP + 1, np.nan), total=0.0, n_points=0)
    if k >= 0:
        pts, piece, arc, S, total = course.flight_points([(o["route_clock"], o["clock"]) for _, o, _, _ in valid])
        flight.update(total=total, n_points=len(pts))
        idx = course.best_course(pts, k) if k > 0 else np.zeros(0, int)
        if idx is not None and k > 0:
            flight["angle"][:k] = course.turn_angles(pts, idx)
            flight["frac"][:k + 1] = course.leg_fractions(S, idx, total)
            for n, i in enumerate(idx):
                tp[piece[i], n] = arc[i]
    segs, pcs = [], []
    for v, (j, objects, info, keep) in enumerate(valid):
        if not keep:
            continue
        cuts = tp[v][~np.isnan(tp[v])]
        pcs.append(dict(flight_id=row.flight_id, piece=j, L=info["L"], tp=tp[v]))
        for s in course.segment_sums(objects["route_clock"], objects["clock"], cuts, MIN_SEGMENT_M):
            segs.append(dict(flight_id=row.flight_id, pilot=row.pilot, date=row.date, block=row.block, piece=j, T=info["T"],
                             n_glides=info["n_glides"], **s))
    c["t_sums"] = time.time() - t1
    c["t_prep"] = time.time() - t0 - c["t_sums"]
    return segs, pcs, flight, c


def process_chunk(job):
    """One file of the cache. Returns its name, the counters and the time."""
    path, rows = job
    start = time.time()
    runs = read_runs(rows)
    segs, pcs, flights, total = [], [], [], dict.fromkeys(STATS, 0.0)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    for row in rows.itertuples():
        try:
            s, p, f, c = measure_flight(row, runs.get(row.flight_id, empty))
        except Exception as e:  # a flight that fails is counted and named, the chunk goes on
            total["errors"] += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            continue
        segs += s
        pcs += p
        if f is not None:
            flights.append(f)
        total["flights"] += 1
        for key, v in c.items():
            total[key] += v
    total["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    K = len(corr.KS)
    out = {k: np.array([r[k] for r in segs]) for k in SEG_META}
    out["dir_num"] = np.stack([r["dir_num"] for r in segs]) if segs else np.zeros((0, 2, K))
    out["dir_cnt"] = np.stack([r["dir_cnt"] for r in segs]).astype(np.int32) if segs else np.zeros((0, 2, K), np.int32)
    out["msd_num"] = np.stack([r["msd_num"] for r in segs]) if segs else np.zeros((0, K))
    out["pc_flight_id"], out["pc_piece"] = np.array([r["flight_id"] for r in pcs], np.int64), np.array([r["piece"] for r in pcs], np.int64)
    out["pc_L"], out["pc_tp"] = np.array([r["L"] for r in pcs]), np.array([r["tp"] for r in pcs]).reshape(len(pcs), MAX_TP)
    out["fl_flight_id"], out["fl_k"] = np.array([r["flight_id"] for r in flights], np.int64), np.array([r["k"] for r in flights], int)
    out["fl_angle"], out["fl_frac"] = np.array([r["angle"] for r in flights]).reshape(len(flights), MAX_TP), np.array([r["frac"] for r in flights]).reshape(len(flights), MAX_TP + 1)
    out["fl_total"], out["fl_n_points"] = np.array([r["total"] for r in flights]), np.array([r["n_points"] for r in flights], int)
    out.update({f"stat_{k}": np.array(v) for k, v in total.items()})
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **out)
    tmp.replace(path)
    return path.name, total, time.time() - start


def write_parameters(folder, tot):
    dirty = " (uncommitted changes)" if git(LAB, "status", "--porcelain", "--untracked-files=no") else ""
    (folder / "PARAMETERS.md").write_text(f"""# The declared course of the flights and the route stretches between its turn points (motion plan, second round, step 3)

Written by `xc-lab/analyses/motion/model/run_legs.py` on {time.strftime("%Y-%m-%d %H:%M")}.
Code: xc-lab `{git(LAB, "rev-parse", "--short", "HEAD")}`{dirty}, xc-dynamics `{git(pieces.PREPROCESSING.parents[1], "rev-parse", "--short", "HEAD")}` (pre-processing).

- **What.** The flights and pieces of `model/run_model.py` (same selection). The K of a flight is that of its FFVL type (Dist libre 0, Dist 1 pt 1, Dist 2 pts 2,
  Dist 3 pts 3; K = -1 for another type: no course).
- **Course.** The routes (route + clock) of all the pieces of the flight, in time order, resampled every {course.STEP_M:g} m of arc length (the end of each piece included) and joined;
  the K turn points maximise start -> TP1 -> ... -> TPK -> end (`course.best_course`). `fl_angle`: signed turn angle at each turn point between the chords of
  {course.WINDOW_M:g} m before and after (NaN if a window leaves the points); `fl_frac`: the K + 1 legs along the routes over the route length of all the pieces `fl_total`.
- **Pieces** (`pc_`): the kept pieces with the arc length `pc_tp` of the turn points they hold.
- **Segments**: the stretches of a kept piece between its turn points of at least {MIN_SEGMENT_M:g} m, resampled every {corr.H_M:g} m; `dir_num` (S, 2, k), `dir_cnt`, `msd_num` as `run_model.py`
  (the second row of the direction sums is 0); `L` the length of the stretch. The columns: {", ".join(SEG_META)}.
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
