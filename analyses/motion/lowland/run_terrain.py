"""Terrain under every candidate flight of the mountain run: share of the route over ground below 300 m, 300 to 800 m and above
800 m (BD ALTI at 100 m, terrain.py), share in the Alps and Pyrenees masks, the point at half the route length, the takeoff.

Flights: `selection.candidates()` (as the mountain run). Route: the fixes of the xc-dynamics pre-processing in Lambert-93, steps
inside a segment only (a step across a split is not route), each step taken at its midpoint. Class: plain if at least 90% of the
route lies below 300 m, hill if at least 90% lies in [300, 800) m, else none.

Cache: CACHE / `chunk_<n>.parquet` (CHUNK flights, written whole then renamed, a chunk that exists is skipped), `chunk_<n>.json`
(counters), the merged `flights.parquet` and `PARAMETERS.md`. A trial goes to CACHE / sample.

    python -m analyses.motion.lowland.run_terrain --sample 200 --workers 1
    python -m analyses.motion.lowland.run_terrain --workers 8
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
from pyproj import Transformer

from analyses.motion.decomposition import pieces, selection
from analyses.motion.lowland import terrain

LAB = Path(__file__).resolve().parents[3]
CACHE = Path("/Volumes/SSD_DATA/xc-lab/motion/lowland/terrain_dem100_dt5")  # SSD_DISANTE is full
CHUNK = 500
SEED = 2026
PLAIN_MIN = 0.9  # why: the 90% rule of the mountain masks
_STATE = {}
_TO_WGS = Transformer.from_crs(2154, 4326, always_xy=True)


def init():
    _STATE["grid"] = terrain.load()
    _STATE["masks"] = selection.load_masks()


def classify(lt300, mid):
    """plain / hill / none from the shares of the route below 300 m and in [300, 800) m."""
    return np.where(np.asarray(lt300) >= PLAIN_MIN, "plain", np.where(np.asarray(mid) >= PLAIN_MIN, "hill", "none"))


def measure_flight(row):
    """The record of one flight, or None when the pre-processing drops it or it has no route."""
    got = pieces.read_fixes(selection.TRACKS / row.path)
    if got is None:
        return None
    t, xy, seg, _ = got
    ok = seg[1:] == seg[:-1]
    start, end = xy[:-1][ok], xy[1:][ok]
    d = end - start
    w = np.hypot(d[:, 0], d[:, 1])
    if len(w) == 0 or w.sum() <= 0:
        return None
    share = terrain.route_terrain_share(_STATE["grid"], None, w, start + d / 2)
    mask = dict.fromkeys(selection.REGIONS, 0.0)  # per segment, weighted by its length
    for s in np.unique(seg):
        r = xy[seg == s]
        if len(r) < 2:
            continue
        ls = np.hypot(*np.diff(r, axis=0).T).sum()
        for k, v in selection.route_share(_STATE["masks"], r).items():
            mask[k] += v * ls / w.sum() if ls > 0 else 0.0
    mid = terrain.half_point_steps(start, end)
    return dict(flight_id=row.flight_id, pilot=row.pilot, date=row.date, block=row.block, lt300=share["lt300"], mid300_800=share["mid"],
                ge800=share["ge800"], nodata=share["nodata"], near_nodata=share["near_nodata"], alps=mask["alps"],
                pyrenees=mask["pyrenees"], L_km=w.sum() / 1000, T_s=float(np.diff(t)[ok].sum()), mid_x=mid[0], mid_y=mid[1],
                to_x=xy[0, 0], to_y=xy[0, 1])


def process_chunk(job):
    path, rows = job
    start = time.time()
    records, errors, dropped = [], 0, 0
    for row in rows.itertuples():
        try:
            rec = measure_flight(row)
        except Exception as e:  # a flight that fails is counted and named, the chunk goes on
            errors += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            continue
        if rec is None:
            dropped += 1
        else:
            records.append(rec)
    df = pd.DataFrame(records)
    if len(df):
        for p in ("mid", "to"):
            df[f"{p}_lon"], df[f"{p}_lat"] = _TO_WGS.transform(df[f"{p}_x"].to_numpy(), df[f"{p}_y"].to_numpy())
        df["cls"] = classify(df["lt300"], df["mid300_800"])
        extra = rows[["flight_id", "takeoff", "dept", "flight_type"]]
        df = df.merge(extra, on="flight_id", how="left")
    stats = dict(flights=len(rows), kept=len(df), dropped=dropped, errors=errors, seconds=time.time() - start,
                 maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)  # bytes on macOS
    path.with_suffix(".json").write_text(json.dumps(stats))
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return path.name, stats


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout.strip()


def write_parameters(folder, counts, flights, tot):
    cls = flights["cls"].value_counts().to_dict()
    dirty = " (uncommitted changes)" if git(LAB, "status", "--porcelain", "--untracked-files=no") else ""
    text = f"""# Terrain under the flights of the mountain run (lowland, step 2)

Written by `xc-lab/analyses/motion/lowland/run_terrain.py` on {time.strftime("%Y-%m-%d %H:%M")}.
Code: xc-lab `{git(LAB, "rev-parse", "--short", "HEAD")}`{dirty}, xc-dynamics `{git(pieces.PREPROCESSING.parents[1], "rev-parse", "--short", "HEAD")}` (pre-processing).

- **What.** Per flight: share of the route length over ground below 300 m (`lt300`), in [300, 800) m (`mid300_800`), from 800 m (`ge800`),
  over no data or off the grid (`nodata`), within {terrain.NEAR_M / 1000:g} km of no data (`near_nodata`, coast and border flag), in the Alps and
  Pyrenees masks (`alps`, `pyrenees`); route length `L_km`, `T_s` (time of the steps inside segments); the point at half the route length
  (`mid_x`, `mid_y` Lambert-93 m, `mid_lat`, `mid_lon`) and the takeoff (`to_*`); flight_id, pilot, date, block, takeoff name, dept, flight_type
  from the catalogue.
- **Selection.** `selection.candidates()` as the mountain run: paragliders, declared open, pre-processing passed, logger up to {selection.MAX_DT_S:g} s,
  labelled by the refit. Counts: {json.dumps(counts)}.
- **Route.** Fixes of the pre-processing in Lambert-93 (`pieces.read_fixes`), steps inside a segment, each step at its midpoint.
- **DEM.** IGN BD ALTI 25 m, all mainland departments, mean of 4 x 4 blocks to 100 m, NaN where all sixteen cells are no data
  (`{terrain.GRID_DIR}`). Masks: `{selection.MASKS}`.
- **Rule.** `cls` = plain if `lt300` >= {PLAIN_MIN:g}; hill if `mid300_800` >= {PLAIN_MIN:g}; else none.
- **Result.** Classes {json.dumps(cls)}; flights kept {len(flights)}; run: {json.dumps(tot)}.
- **Files.** `chunk_<n>.parquet` of {CHUNK} candidate flights, `chunk_<n>.json` counters, merged `flights.parquet`.
"""
    (folder / "PARAMETERS.md").write_text(text)


def catalogue_columns(table):
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff", "dept", "flight_type"],
                      dtype={"dept": str, "takeoff": str, "flight_type": str})
    cat["flight_id"] = cat["flight_id"].astype(np.int64)
    return table.merge(cat, on="flight_id", how="left", suffixes=("_x", ""))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", type=int, help="trial on this many candidate flights, into sample/")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    table, counts = selection.candidates()
    table = catalogue_columns(table.drop(columns=["flight_type"]))
    print(json.dumps(counts), flush=True)
    if args.sample:
        table = table.sample(min(args.sample, len(table)), random_state=SEED).sort_values("flight_id").reset_index(drop=True)
    folder = CACHE / ("sample" if args.sample else "")
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(folder / f"chunk_{i:05d}.parquet", table.iloc[a:a + CHUNK]) for i, a in enumerate(range(0, len(table), CHUNK))]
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
    for k, (name, c) in enumerate(results, 1):
        print(f"{name}: {c['kept']}/{c['flights']} kept, {c['dropped']} dropped, {c['errors']} errors, {c['seconds']:.0f} s, "
              f"peak {c['maxrss_mb']:.0f} MB; {k}/{len(todo)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()
    stats = [json.loads(f.read_text()) for f in sorted(folder.glob("chunk_*.json"))]
    tot = {k: sum(s[k] for s in stats) for k in ("flights", "kept", "dropped", "errors", "seconds")}
    tot["maxrss_mb_worker"] = max(s["maxrss_mb"] for s in stats)
    flights = pd.concat([pd.read_parquet(f) for f in sorted(folder.glob("chunk_*.parquet"))], ignore_index=True)
    flights.to_parquet(folder / "flights.parquet", index=False)
    write_parameters(folder, counts, flights, tot)
    print(json.dumps(tot), flush=True)


if __name__ == "__main__":
    main()
