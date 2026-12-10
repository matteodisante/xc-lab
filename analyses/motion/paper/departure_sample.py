"""The decomposition sums of a random sample of flights, with and without the departure cut (departure.py), through the same code path as
decomposition/run_objects.py (pieces.py, objects.py, sums.py), so alpha* and the route / clock split can be compared on identical flights.

Sample: SAMPLE_FRACTION of the flights of each terrain (random, seed SEED) of the relief80 selection. For each flight, one pass over its pieces gives three caches
(chunk_<n>.npz as run_objects, CHUNK flights each, the cut one written last so a stopped run resumes):
  uncut      every piece as in the full run;
  uncut_dep  the same pieces of the flights that have a departure (the cut leaves the others out: no cross-country);
  cut        the pieces trimmed to t >= t_dep (a piece that starts before t_dep loses its first seconds, one that ends before it is dropped, fewer than 30 s left: dropped).
Departure (file clock): first time the pre-processed fixes (raw fixes, not the pieces) are at least 3 km from the first fix, interpolated (departure.crossing).
meta/chunk_<n>.parquet: per flight flight_id, label, shift, t_first (file clock of the first fix), t_dep_file, duration (last - first fix); t_dep_file - shift - t_first
should equal the t_dep of departure_3km.parquet (coarse route) within a coarse step.

    MOTION_POPULATION=relief80 common/memguard.sh 2.5 uv run python -m analyses.motion.paper.departure_sample --workers 4 [--limit-chunks N]
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import resource
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.decomposition import pieces, run_objects as ro, selection, sums
from analyses.motion.decomposition.objects import piece_objects
from analyses.motion.paper import departure as dp

assert selection.MODE == "relief80", "run with MOTION_POPULATION=relief80"
ROOT = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80_extra/departure_3km_sample")
SEED = 20261209
SAMPLE_FRACTION = {"lowland": 0.5, "low": 0.5, "high": 0.2}  # first part of the relief80 label; why: 10 s per 100 flights per worker, so a fifth to a half of the flights fits in the time
CHUNK = 100  # flights per file
VARIANTS = ("uncut", "uncut_dep", "cut")
_STATE = {}


def sample_table(table):
    """The sampled flights (random per terrain), sorted by flight id."""
    terr = table["label"].str.split("/").str[0]
    parts = [table[terr == t].sample(frac=f, random_state=SEED) for t, f in SAMPLE_FRACTION.items()]
    return pd.concat(parts).sort_values("flight_id").reset_index(drop=True)


def read_flight(row, runs):
    """As pieces.flight_pieces (copied: it also returns the raw fixes' take-off and departure): (pieces, t_first, t_dep_file, duration, shift), or None."""
    read = pieces.read_fixes(selection.TRACKS / row.path)
    if read is None:
        return None
    t, xy, segment, info = read
    shift = info["t_takeoff"] if np.isnan(row.shift) else row.shift
    d = np.hypot(*(xy - xy[0]).T)
    t_dep = dp.crossing(t, d)[0]
    if selection.DEP and int(row.flight_id) not in dp.population():  # MOTION_DEPARTURE=dep3km: a flight enters only if both departures exist (departure.population)
        t_dep = np.nan
    out = []
    for seg in np.unique(segment):
        s = segment == seg
        r = runs[runs["segment_id"] == seg].sort_values("t_start")
        starts, ends = r["t_start"].to_numpy(), r["t_end"].to_numpy()
        is_glide = (r["phase"] == pieces.GLIDE).to_numpy().astype(int)
        for idx, grid, pos in pieces.grid_pieces(t[s], xy[s], row.sampling_s):
            ts = t[s][idx]
            real = pieces.fix_states(ts - shift, starts, ends, is_glide) if len(r) else np.full(len(ts), -1)
            if (real < 0).any():
                continue
            out.append(dict(segment=int(seg), t0=float(grid[0]), xy=pos, glide=pieces.grid_states(ts, real, grid) == 1))
    return out, float(t[0]), t_dep, float(t[-1] - t[0]), float(shift)


def make_records(row, plist, build):
    """Records (as run_objects.measure_flight) of the pieces of `plist` = [(j, t0, xy, glide)]."""
    records = []
    for j, t0, xy, glide, seg in plist:
        made = piece_objects(xy, glide)
        if made is None:
            continue
        objects, info = made
        best, share = selection.piece_label(_STATE["masks"], objects["route_clock"], getattr(row, "label", None))
        if best is None:
            continue
        rec = dict(flight_id=row.flight_id, pilot=row.pilot, date=row.date, block=row.block, range=best, piece=j, segment=seg, t0=t0, dt=row.sampling_s,
                   frac_alps=share["alps"], frac_pyrenees=share["pyrenees"], **info)
        if build:
            rec["n"], rec["sum2"], rec["sumq"], rec["hist"] = sums.piece_sums(objects, info["v"])
        records.append(rec)
    return records


def process_chunk(job):
    name, rows = job
    start = time.time()
    runs = ro.read_runs(rows)
    rec = {v: [] for v in VARIANTS}
    meta, n_err = [], 0
    for row in rows.itertuples():
        try:
            got = read_flight(row, runs.get(row.flight_id, pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])))
            if got is None:
                continue
            plist, t_first, t_dep, duration, shift = got
            full = [(j, p["t0"], p["xy"], p["glide"], p["segment"]) for j, p in enumerate(plist)]
            uncut = make_records(row, full, True)
            cut = []
            if not np.isnan(t_dep):
                cuts = [(j, *c, seg) for j, t0, xy, g, seg in full if (c := dp.cut_piece(t0, xy, g, t_dep)) is not None]
                cut = make_records(row, cuts, True)
            rec["uncut"] += uncut
            rec["uncut_dep"] += uncut if not np.isnan(t_dep) else []
            rec["cut"] += cut
            meta.append(dict(flight_id=row.flight_id, label=row.label, shift=shift, t_first=t_first, t_dep_file=t_dep, duration=duration,
                             pieces=len(full), pieces_cut=len(cut)))
        except Exception as e:
            n_err += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    stat = dict.fromkeys(ro.STATS, 0.0)
    stat.update(flights=len(rows), errors=n_err, maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    for v in VARIANTS[:2]:
        ro.save(ROOT / v / name, rec[v], stat, True)
    (ROOT / "meta").mkdir(exist_ok=True)
    pd.DataFrame(meta).to_parquet(ROOT / "meta" / name.replace(".npz", ".parquet"))
    ro.save(ROOT / "cut" / name, rec["cut"], stat, True)  # last: its existence marks the chunk as done
    return name, len(rows), time.time() - start, {v: len(rec[v]) for v in VARIANTS}, stat["maxrss_mb"]


def init():
    _STATE["masks"] = selection.load_masks()


def write_parameters(table, sample):
    text = f"""# departure_3km_sample (relief80)

Written by `analyses/motion/paper/departure_sample.py` on {time.strftime("%Y-%m-%d %H:%M")}. Same code path as `decomposition/run_objects.py` (pieces, objects, sums; refit labels,
pieces of at least 30 s, logger up to 5 s), run on a random sample of the relief80 flights: fraction per terrain {SAMPLE_FRACTION} (seed {SEED}; {len(sample)} of {len(table)} flights).

- `uncut/`: every piece, as the full run. `uncut_dep/`: the same pieces of the flights with a departure. `cut/`: the pieces trimmed to t >= t_dep (the time the pre-processed fixes
  first are 3 km from the first fix, interpolated); a piece that ends before it is dropped, one that straddles it loses its first seconds (< 30 s left: dropped); flights without a
  departure have no pieces. Files `chunk_<n>.npz` of {CHUNK} flights (columns as the run_objects cache). `meta/chunk_<n>.parquet`: per flight shift, t_first, t_dep_file,
  duration, pieces, pieces_cut.
- Aggregation: `departure_json.py` (decomposition/aggregate.py on each folder, subsets by terrain and open / closed).
"""
    (ROOT / "PARAMETERS.md").write_text(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit-chunks", type=int)
    a = p.parse_args()
    table, _ = selection.selected()
    sample = sample_table(table)
    jobs = [(f"chunk_{i:05d}.npz", sample.iloc[k:k + CHUNK]) for i, k in enumerate(range(0, len(sample), CHUNK))]
    for v in (*VARIANTS, "meta"):
        (ROOT / v).mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (ROOT / "cut" / j[0]).exists()][:a.limit_chunks]
    print(f"{len(sample)} sampled flights of {len(table)}, {len(jobs)} chunks, {len(todo)} to do, {a.workers} workers -> {ROOT}", flush=True)
    write_parameters(table, sample)
    t0 = time.time()
    if a.workers == 1:
        init()
        results = map(process_chunk, todo)
    else:
        results = Pool(a.workers, initializer=init).imap_unordered(process_chunk, todo)
    for k, (name, n, sec, nrec, rss) in enumerate(results, 1):
        print(f"{name}: {n} flights, pieces {nrec}, {sec:.0f} s, peak {rss:.0f} MB; {k}/{len(todo)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
