"""The per-piece cache of the decomposition: for every piece of a selected flight, the five objects of objects.py
reduced to the sums of sums.py (the objects themselves are not stored).

Selected flights: paragliders, declared open, logger up to selection.MAX_DT_S, labelled by the refit. A piece is
kept when at least selection.MIN_MASK of its route length lies inside the Alps or the Pyrenees mask.

Cache: CACHE / NAME, one `chunk_<n>.npz` per CHUNK flights (written whole, then renamed; a chunk that exists is
skipped), and PARAMETERS.md. Trials go to CACHE / NAME / sample, counts to CACHE / NAME / count.

    uv run python -m analyses.motion.decomposition.run_objects --stages            # counts up to the labelled flights
    uv run python -m analyses.motion.decomposition.run_objects --count --workers 4  # pieces and masks, no sums
    uv run python -m analyses.motion.decomposition.run_objects --sample 450 --workers 1
    uv run python -m analyses.motion.decomposition.run_objects --workers 4          # the full run
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"  # why: one thread per worker, the pool is the parallelism

import argparse
import json
import resource
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analyses.motion.decomposition import pieces, selection, sums
from analyses.motion.decomposition.objects import OBJECTS, piece_objects

LAB = Path(__file__).resolve().parents[3]
CACHE = selection.cache_root("decomposition")  # mountain: SSD_DISANTE, lowland: SSD_DATA/xc-lab/motion/lowland
NAME = selection.cache_name("refit_declared_dt5_mask90_q05-4")  # refit labels, declared open, logger up to 5 s, mask 90%, q 0.5 to 4
CHUNK = 200  # flights per file; why: a few minutes of work per file, so a stop loses little
SEED = 2026
STATS = ("flights", "errors", "pieces", "unlabelled_pieces", "kept", "label_mismatch", "t_prep", "t_sums", "maxrss_mb")
_STATE = {}


def init():
    _STATE["masks"] = selection.load_masks()


def read_runs(rows):
    """The label runs of the flights of `rows` (sorted by id, so one or two row groups of the refit file)."""
    pf = pq.ParquetFile(selection.REFIT / "phase_segments.parquet")
    ids = set(rows["flight_id"].astype(str))
    parts = []
    for g in sorted(set(rows["row_group"])):
        t = pf.read_row_group(int(g), columns=["flight_id", "segment_id", "phase", "t_start", "t_end"]).to_pandas()
        parts.append(t[t["flight_id"].isin(ids)])
    runs = pd.concat(parts)
    return {int(f): r for f, r in runs.groupby(runs["flight_id"].astype(np.int64))}


def measure_flight(row, runs, build):
    """Records of the kept pieces of one flight, and its counters."""
    t0 = time.time()
    found, n_labelled, n_skipped = pieces.flight_pieces(selection.TRACKS / row.path, row.sampling_s, row.shift, runs)
    c = dict(pieces=0, unlabelled_pieces=n_skipped, kept=0, label_mismatch=int(n_labelled != row.n_labelled), t_sums=0.0)
    records = []
    for j, p in enumerate(found):
        made = piece_objects(p["xy"], p["glide"])
        if made is None:
            continue
        objects, info = made
        c["pieces"] += 1
        best, share = selection.piece_label(_STATE["masks"], objects["route_clock"], getattr(row, "label", None))
        if best is None:
            continue
        c["kept"] += 1
        rec = dict(flight_id=row.flight_id, pilot=row.pilot, date=row.date, block=row.block, range=best, piece=j,
                   segment=p["segment"], t0=p["t0"], dt=row.sampling_s, frac_alps=share["alps"], frac_pyrenees=share["pyrenees"],
                   **info)
        if build:
            t1 = time.time()
            rec["n"], rec["sum2"], rec["sumq"], rec["hist"] = sums.piece_sums(objects, info["v"])
            c["t_sums"] += time.time() - t1
        records.append(rec)
    c["t_prep"] = time.time() - t0 - c["t_sums"]
    return records, c


def process_chunk(job):
    """One file of the cache: the kept pieces of the flights of `rows`. Returns the counters of the file."""
    path, rows, build = job
    start = time.time()
    runs = read_runs(rows)
    records, total = [], dict.fromkeys(STATS, 0.0)
    for row in rows.itertuples():
        try:
            got, c = measure_flight(row, runs.get(row.flight_id, pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])), build)
        except Exception as e:  # a flight that fails is counted and named, the chunk goes on
            total["errors"] += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            continue
        records += got
        total["flights"] += 1
        for k, v in c.items():
            total[k] += v
    total["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS
    save(path, records, total, build)
    return path.name, total, time.time() - start


def save(path, records, total, build):
    """Write the chunk atomically: one array per column of the pieces, the sums stacked, the counters."""
    cols = {k: np.array([r[k] for r in records]) for k in ("flight_id", "pilot", "date", "block", "range", "piece", "segment", "t0", "dt",
                                                              "frac_alps", "frac_pyrenees", "L", "T", "v", "n_glides", "n_breaks", "break_share")}
    out = dict(cols, **{f"stat_{k}": np.array(v) for k, v in total.items()})
    if build:
        P = len(records)
        shapes = dict(n=(len(sums.LAGS),), sum2=(len(OBJECTS), len(sums.LAGS)), sumq=(len(OBJECTS), len(sums.Q), len(sums.LAGS)),
                      hist=(len(OBJECTS), len(sums.HIST_TAUS), sums.N_BINS))
        dtypes = dict(n=np.int32, sum2=np.float64, sumq=np.float64, hist=np.int32)
        for k, shape in shapes.items():
            out[k] = np.stack([r[k] for r in records]).astype(dtypes[k]) if P else np.zeros((0,) + shape, dtypes[k])
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **out)
    tmp.replace(path)


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout.strip()


def totals(folder):
    """The counters of every chunk of the folder, added; the largest peak of memory."""
    t = dict.fromkeys(STATS, 0.0)
    ranges = {"alps": 0, "pyrenees": 0} if selection.MODE == "mountain" else {}
    flights_kept, files = set(), sorted(folder.glob("chunk_*.npz"))
    for f in files:
        z = np.load(f)
        for k in STATS:
            t[k] = max(t[k], float(z[f"stat_{k}"])) if k == "maxrss_mb" else t[k] + float(z[f"stat_{k}"])
        for r in np.unique(z["range"]):
            ranges[str(r)] = ranges.get(str(r), 0) + int((z["range"] == r).sum())
        flights_kept.update(z["flight_id"].tolist())
    return dict(chunks=len(files), flights_with_pieces=len(flights_kept), ranges=ranges, **t)


def write_parameters(folder, counts, tot, build):
    lags = ", ".join(str(int(x)) for x in sums.LAGS)
    text = f"""# Per-piece sums of the decomposition (motion plan, step 1)

Written by `xc-lab/analyses/motion/decomposition/run_objects.py` on {time.strftime("%Y-%m-%d %H:%M")}.
Code: xc-lab `{git(LAB, "rev-parse", "--short", "HEAD")}`{" (uncommitted changes)" if git(LAB, "status", "--porcelain", "--untracked-files=no") else ""}, xc-dynamics `{git(pieces.PREPROCESSING.parents[1], "rev-parse", "--short", "HEAD")}` (pre-processing).

- **What.** For every piece of a selected flight (a gap-free stretch of the 1 s track of the refit labels), the sums over the
  increments of five objects: flight, route + clock, route, clock, stasis + jump (`objects.py`), at the lags below, with
  v = L / T of the piece. {"The objects are not stored." if build else "Counts only: no sums."}
- **Mode.** {selection.describe()}.
- **Selection.** Paragliders, declared open (`{sorted(selection.DECLARED_OPEN)}`; no opening criterion), pre-processing passed,
  logger up to {selection.MAX_DT_S:g} s, labelled by the refit; in mountain mode a piece is kept with at least {selection.MIN_MASK:.0%} of its route length
  (steps of route + clock at their midpoints) in the Alps or Pyrenees mask, the range with the larger share is recorded; in lowland mode the
  flight must have a label (see Mode) and all its pieces are kept, the label is recorded in `range`.
  Masks: `{selection.MASKS}` (BD ALTI 25 m, 1 km cells, Lambert-93).
- **Positions.** The fixes of the xc-dynamics pre-processing in Lambert-93 metres; a segment is cut into pieces and put on a 1 s grid
  as the labels (`pieces.py`): gap above max({pieces.MIN_GAP_S:g} s, {pieces.GAP_STEPS} x interval), pieces of at least {pieces.MIN_PIECE_S} s,
  cubic spline above 1 s.
- **Labels.** `{selection.REFIT}/phase_segments.parquet`; a glide is the state `{pieces.GLIDE}`; each grid second takes the state of the nearest real fix.
- **Block and pilot.** As `groups/twoway.py`: block of the declared open flights of the run `{selection.RUN.name}` (-1: flight not in the run);
  pilot the catalogue name (`flight <id>` when empty).
- **Lags (s).** {lags}. The groups grid (`longlags.LONG_LAGS`).
- **Moments.** q = {", ".join(f"{q:g}" for q in sums.Q)} of |d| / v.
- **Histograms.** log10(|d| / v) at tau = {", ".join(map(str, sums.HIST_TAUS))} s, {sums.N_BINS} bins of {sums.HIST_W} from {sums.HIST_LO:g}; the end bins hold what lies beyond.
- **Files.** `chunk_<n>.npz`, {CHUNK} flights each in order of flight id. Per piece: flight_id, pilot, date, block, range, piece, segment, t0 (file clock), dt,
  frac_alps, frac_pyrenees, L, T, v, n_glides, n_breaks, break_share; sums `n` (P, lags), `sum2` (P, objects, lags),
  `sumq` (P, objects, q, lags), `hist` (P, objects, taus, bins); objects in the order {", ".join(OBJECTS)}; `stat_*` counters of the file.
- **Counts.** {json.dumps(counts)}; run: {json.dumps(tot)}.
"""
    (folder / "PARAMETERS.md").write_text(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stages", action="store_true", help="print the counts up to the labelled flights and stop")
    p.add_argument("--count", action="store_true", help="measure pieces and masks, no sums, into count/")
    p.add_argument("--sample", type=int, help="trial on this many candidate flights, into sample/")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    table, counts = selection.selected()
    print(json.dumps(counts), flush=True)
    print(f"main process peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f} MB", flush=True)
    if args.stages:
        return
    if args.sample:
        table = table.sample(min(args.sample, len(table)), random_state=SEED).sort_values("flight_id").reset_index(drop=True)
    folder = CACHE / NAME / ("sample" if args.sample else "count" if args.count else "")
    folder.mkdir(parents=True, exist_ok=True)
    build = not args.count
    jobs = [(folder / f"chunk_{i:05d}.npz", table.iloc[a:a + CHUNK], build) for i, a in enumerate(range(0, len(table), CHUNK))]
    todo = [j for j in jobs if not j[0].exists()]
    print(f"{len(table)} flights, {len(jobs)} chunks, {len(todo)} to do, {args.workers} workers -> {folder}", flush=True)
    t0 = time.time()
    if args.workers == 1:
        init()
        results = map(process_chunk, todo)
        pool = None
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
    write_parameters(folder, counts, tot, build)
    print(json.dumps(tot), flush=True)


if __name__ == "__main__":
    main()
