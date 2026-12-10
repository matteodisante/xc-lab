"""Drop from the cut caches the flights outside the departure population (departure.population: a departure in the coarse route AND in the raw fixes).

run_dep3km.py first wrote its caches with the raw-fix departure only, so 298 flights (279 after the minimum-glide cut) that never get 3 km away on the coarse route
(departure_3km.parquet) were in the decomposition but not in the routes, turn-backs, rho and C(u). `departure_sample.read_flight` now gives them no departure, so a fresh
run never writes them; this script makes the caches already on disk equal to what that run writes (the flights are independent, so dropping their records is the same
as not measuring them). Idempotent: a chunk without such a flight is not touched; everything is written atomically.

Caches (MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km):
  decomposition  chunk_<n>.npz (per-piece columns; stat_pieces/stat_kept = the pieces left; stat_flights, the flights read, unchanged as in a fresh run) and meta/chunk_<n>.parquet
  model          chunk_<n>.npz (per-piece columns and the flat clock_speed with its clock_start)
  pieces         the outward-piece caches of relief80dep_selection.py and the rolled pieces of referee_rolled.py (per-piece columns)
  radius pieces  departure_radius_sample/pieces_R<r>km (flights without a coarse-route departure at r km)
  phases         durations/.../phases.parquet

    MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 2 uv run python -m analyses.motion.paper.prune_no_departure [--workers 2] [--dry]
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.paper import departure as dp

BASE = Path("/Volumes/SSD_DATA/xc-lab/motion")
DEC = BASE / "relief80/decomposition/refit_declared_dt5_relief80_dep3km_q05-4"
MOD = BASE / "relief80/model/refit_declared_dt5_relief80_dep3km_glide1_h10m_u15_v1-300s_clock3600"
EXTRA = BASE / "relief80_extra"
PIECES = [EXTRA / "outward_dmax_dep3km_pieces_refit_declared_dt5_relief80_dep3km_q05-4",
          EXTRA / "outward_dmax_dep3km_pieces_refit_declared_dt5_relief80_dep3km_q05-4_lowland-low_returned-between_all_flights",
          EXTRA / "rolled_dep3km_sample"]
RADIUS = EXTRA / "departure_radius_sample"  # departure_radius.py: pieces_R<r>km, kept for the flights with a coarse-route departure at r km (departures.parquet)
RADII_KM = (3, 5, 10)
PHASES = BASE / "relief80/durations/refit_declared_dt5_relief80_dep3km_glide1/phases.parquet"
NOTE = "Flights outside the departure population (departure.population) removed by prune_no_departure.py on "


_POPS = {}


def population(key):
    """The flight ids to keep: departure.population() for "dep", the coarse-route departures at `key` km for a radius."""
    if key not in _POPS:
        if key == "dep":
            _POPS[key] = dp.population()
        else:
            d = pd.read_parquet(RADIUS / "departures.parquet", columns=["flight_id", f"t_dep_{key}"])
            _POPS[key] = set(d.loc[d[f"t_dep_{key}"].notna(), "flight_id"].astype(np.int64).tolist())
    return _POPS[key]


def keep_mask(flight_id, key="dep"):
    pop = population(key)
    return np.fromiter((int(f) in pop for f in flight_id), bool, len(flight_id))


def prune_chunk(job):
    """(path, pieces dropped, flights dropped) after rewriting the chunk without the pieces of the flights outside the population."""
    path, kind, key = job
    z = np.load(path)
    data = {k: z[k] for k in z.files}
    ok = keep_mask(data["flight_id"], key)
    if ok.all():
        return str(path), 0, 0
    P = len(ok)
    gone = len(np.unique(data["flight_id"][~ok]))
    out = {}
    if kind == "model":
        start = data["clock_start"]
        has = np.flatnonzero(start >= 0)
        ends = np.r_[start[has][1:], len(data["clock_speed"])]
        seg = {int(i): (int(a), int(b)) for i, a, b in zip(has, start[has], ends)}
        pieces = [data["clock_speed"][seg[i][0]:seg[i][1]] for i in np.flatnonzero(ok) if i in seg]
        new_start = np.full(int(ok.sum()), -1, np.int64)
        offs = np.cumsum([0] + [len(p) for p in pieces])
        new_start[[j for j, i in enumerate(np.flatnonzero(ok)) if i in seg]] = offs[:-1]
        out["clock_speed"] = np.concatenate(pieces) if pieces else np.zeros(0, data["clock_speed"].dtype)
        out["clock_start"] = new_start
    for k, v in data.items():
        if k in out or k.startswith("stat_"):
            continue
        out[k] = v[ok] if v.ndim >= 1 and v.shape[0] == P else v
    for k, v in data.items():
        if k.startswith("stat_"):
            out[k] = v
    if "stat_pieces" in out and kind != "model":  # the model chunk's stat_pieces counts the decomposition pieces: left as written
        out["stat_pieces"] = np.array(float(len(out["flight_id"])))
    if "stat_kept" in out:
        out["stat_kept"] = np.array(float(len(out["flight_id"])))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **out)
    tmp.replace(path)
    return str(path), int((~ok).sum()), gone


def prune_meta(folder):
    n = 0
    for f in sorted((folder / "meta").glob("chunk_*.parquet")):
        m = pd.read_parquet(f)
        ok = keep_mask(m["flight_id"].to_numpy())
        if not ok.all():
            n += int((~ok).sum())
            m[ok].reset_index(drop=True).to_parquet(f)
    return n


def note(folder):
    p = folder / "PARAMETERS.md"
    if p.exists() and NOTE not in p.read_text():
        p.write_text(p.read_text() + f"\n- **Population.** {NOTE}{time.strftime('%Y-%m-%d')}: only the flights with a departure in the coarse route (`departure_3km.parquet`) and in the raw fixes are kept.\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry", action="store_true", help="count only")
    ap.add_argument("--only-radius", action="store_true", help="only the pieces of departure_radius.py")
    a = ap.parse_args()
    jobs = [(f, "decomposition", "dep") for f in sorted(DEC.glob("chunk_*.npz"))] + [(f, "model", "dep") for f in sorted(MOD.glob("chunk_*.npz"))]
    jobs += [(f, "pieces", "dep") for d in PIECES for f in sorted(d.glob("chunk_*.npz"))]
    jobs += [(f, "pieces", r) for r in RADII_KM for f in sorted((RADIUS / f"pieces_R{r}km").glob("chunk_*.npz"))]
    if a.only_radius:
        jobs = [j for j in jobs if j[2] != "dep"]
    if a.dry:
        tot = {}
        for f, kind, key in jobs:
            ok = keep_mask(np.load(f)["flight_id"], key)
            tot[(kind, key)] = tot.get((kind, key), 0) + int((~ok).sum())
        print("pieces to drop", tot)
        return
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(prune_chunk, jobs, chunksize=4)
    for kind in ("decomposition", "model", "pieces"):
        sel = [r for r, (_, k, _) in zip(res, jobs) if k == kind]
        print(kind, "chunks", len(sel), "pieces dropped", sum(r[1] for r in sel), "flights dropped", sum(r[2] for r in sel), flush=True)
    if a.only_radius:
        print("done")
        return
    print("meta rows dropped", prune_meta(DEC))
    ph = pd.read_parquet(PHASES)
    ok = keep_mask(ph["flight_id"].to_numpy())
    print("phase rows dropped", int((~ok).sum()))
    if not ok.all():
        ph[ok].reset_index(drop=True).to_parquet(PHASES)
    for d in (DEC, MOD, PHASES.parent, *PIECES):
        note(d)
    print(f"done {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
