"""Rolled-clock test of the factorization error on the departure-cut relief80 population (item 3 of the referee round, 2026-12-10).

The test (model/run_rolled.py, model/aggregate_rolled.py, which ran on the old mountain sample only): the route of a piece is flown with its OWN clock whose 1 s speeds
are rolled circularly by a random offset (other_clock.rolled_clock). The clock keeps its statistics exactly (the speeds, their order up to the cut, the length); only the
alignment between the route and its own clock is broken. The factorization error of the identity of the paper,
    e = ln alpha*_route + ln alpha*_clock - ln alpha*_(route + clock),
is recomputed with the rolled clock (e_rolled); the part of e that comes from the alignment is e - e_rolled. Same pieces, same draws, so that the difference has its own band.

Basis: the 20% sample of the chunks of the dep3km decomposition cache (every 5th chunk, selection_tests.EVERY), the pieces cut at the departure exactly as run_dep3km.py
(departure.cut_piece), one offset per piece from (ROLL_SEED, flight, piece). Per terrain (lowland, low, high). Bands: pigeonhole pilot x day, 1000 draws, 95% under XC_FREEZE
(decomposition/aggregate.py, twoway.py).

  pieces   per-piece sums of the two rolled objects -> relief80_extra/rolled_dep3km_sample/chunk_*.npz (resumable)
  json     out/freeze/relief80dep_rolled_clock.json: per terrain the alpha* of the five objects, e and e_rolled, at 1000 and 9350 s (and the series)

    MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 1.5 uv run python -m analyses.motion.paper.referee_rolled --stage pieces --workers 3
    XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 2.5 uv run python -m analyses.motion.paper.referee_rolled --stage json
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import resource
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import aggregate, selection, sums, twoway
from analyses.motion.decomposition import run_objects as ro
from analyses.motion.decomposition.objects import piece_objects
from analyses.motion.model import other_clock as oc
from analyses.motion.paper import departure as dp
from analyses.motion.paper import opening
from analyses.motion.paper import run_dep3km as rd
from analyses.motion.paper import selection_tests as st
from analyses.motion.paper.departure_sample import read_flight

assert selection.MODE == "relief80" and selection.DEP == "dep3km", "run with MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km"
FOLDER = opening.EXTRA / "rolled_dep3km_sample"
OUT = fz.out("relief80dep_rolled_clock.json")
ROLL_SEED = 20261207
OBJECTS = ("rolled_route_clock", "rolled_clock")
MAIN = ("route_clock", "route", "clock")
ALL_OBJECTS = MAIN + OBJECTS
LAGS_S = (1000, 9350)
TERR = st.TERR
MIN_GLIDES = aggregate.MIN_GLIDES


def init():
    rd.init(False)


def piece_records(row, got):
    """Rolled sums of the pieces of one flight (read_flight output) that the dep3km decomposition keeps with a glide: (flight, piece, offset, T, n, sum2, sumq, hist)."""
    plist, t_first, t_dep_file, duration, shift = got
    recs = []
    if np.isnan(t_dep_file):
        return recs
    for j, p in enumerate(plist):
        c = dp.cut_piece(p["t0"], p["xy"], p["glide"], t_dep_file)
        if c is None:
            continue
        made = piece_objects(c[1], c[2])
        if made is None:
            continue
        objects, info = made
        if info["n_glides"] < MIN_GLIDES or selection.piece_label(rd._STATE["masks"], objects["route_clock"], row.label)[0] is None:
            continue
        offset = oc.roll_offset(ROLL_SEED, row.flight_id, j, len(objects["clock"]) - 1)
        clock = oc.rolled_clock(objects["clock"], offset)
        x = oc.other_clock_route(objects["route_clock"], objects["clock"], np.diff(clock))
        recs.append((row.flight_id, j, offset, info["T"], *sums.piece_sums({OBJECTS[0]: x, OBJECTS[1]: clock}, info["v"], OBJECTS)))
    return recs


def process_chunk(job):
    name, rows = job
    start = time.time()
    runs = ro.read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    records, n_err = [], 0
    for row in rows.itertuples():
        try:
            got = read_flight(row, runs.get(row.flight_id, empty))
            if got is not None:
                records += piece_records(row, got)
        except Exception as e:
            n_err += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    cols = list(zip(*records)) if records else [[]] * 8
    out = dict(flight_id=np.array(cols[0], np.int64), piece=np.array(cols[1], np.int64), offset=np.array(cols[2], np.int64), T=np.array(cols[3]),
               n=np.array(cols[4], np.int32).reshape(-1, len(sums.LAGS)), sum2=np.array(cols[5]).reshape(-1, len(OBJECTS), len(sums.LAGS)),
               sumq=np.array(cols[6]).reshape(-1, len(OBJECTS), len(sums.Q), len(sums.LAGS)),
               hist=np.array(cols[7] if records else [], np.int32).reshape(-1, len(OBJECTS), len(sums.HIST_TAUS), sums.N_BINS))
    tmp = FOLDER / (name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **out)
    tmp.replace(FOLDER / name)
    return name, len(rows), len(records), n_err, time.time() - start, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def sample_jobs():
    table, _ = selection.selected()
    jobs = [(f"chunk_{i:05d}.npz", table.iloc[a:a + ro.CHUNK]) for i, a in enumerate(range(0, len(table), ro.CHUNK))]
    return [j for i, j in enumerate(jobs) if i % st.EVERY == 0]


def stage_pieces(workers, limit=None):
    FOLDER.mkdir(parents=True, exist_ok=True)
    jobs = sample_jobs()
    todo = [j for j in jobs if not (FOLDER / j[0]).exists()][:limit]
    print(f"{len(jobs)} chunks, {len(todo)} to do, {workers} workers -> {FOLDER}", flush=True)
    t0 = time.time()
    with Pool(workers, initializer=init) as pool:
        for k, (name, n, p, e, sec, rss) in enumerate(pool.imap_unordered(process_chunk, todo), 1):
            print(f"{name}: {n} flights, {p} pieces, {e} errors, {sec:.0f} s, peak {rss:.0f} MB; {k}/{len(todo)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    if not limit:
        (FOLDER / "PARAMETERS.md").write_text(
            f"# {FOLDER.name}\n\nWritten by `analyses/motion/paper/referee_rolled.py --stage pieces` ({time.strftime('%Y-%m-%d')}). Every 5th chunk (20% of the flights) of the dep3km "
            f"decomposition cache `{ro.CACHE / ro.NAME}` (same flights, chunks, cut at the departure as `run_dep3km.py`), pieces with at least {MIN_GLIDES} glide and a label. Per piece the sums of "
            "`decomposition/sums.py` of two objects: `rolled_route_clock` (the route flown with its own clock whose 1 s speeds are rolled circularly by an offset, `other_clock.rolled_clock`) and "
            f"`rolled_clock` (that clock alone on a line). Offset: uniform in [0, T) from (seed {ROLL_SEED}, flight, piece), saved as `offset`. Files `chunk_<n>.npz` as `model/run_rolled.py`.\n")


def load_pair(pair):
    """The pieces with a glide of a main chunk (route + clock, route, clock) and of its rolled chunk, stacked as five objects (sums of the squares only)."""
    a, b = np.load(pair[0]), np.load(pair[1])
    keep = a["n_glides"] >= MIN_GLIDES
    for k in ("flight_id", "piece", "T"):
        assert (a[k][keep] == b[k]).all(), f"the caches disagree on {k} in {pair[1].name}"
    assert (a["n"][keep] == b["n"]).all()
    idx = [aggregate.INDEX[k] for k in MAIN]
    return dict(flight_id=b["flight_id"], T=b["T"], n=b["n"], sum2=np.concatenate([a["sum2"][keep][:, idx], b["sum2"]], 1))


def rolled_logs(alpha):
    """alpha: (rows, lags, 5 objects of ALL_OBJECTS). The factorization error of the own clock, of the rolled one, and their difference, in ln alpha* (rows, lags)."""
    rc, route, clock, rrc, rclock = (alpha[:, :, i] for i in range(5))
    with np.errstate(divide="ignore", invalid="ignore"):
        own = np.log(route) + np.log(clock) - np.log(rc)
        rolled = np.log(route) + np.log(rclock) - np.log(rrc)
        return own, rolled, own - rolled, np.log(rclock) - np.log(clock)


def compare(main_files, rolled_files, takeoff, subset, size=None):
    t0 = time.time()
    size = size or fz.nboot(200)
    meta = aggregate.read_meta(main_files, ("range",))
    g = meta["n_glides"] >= MIN_GLIDES
    meta = {k: v[g] for k, v in meta.items()}
    inside = selection.in_subset(meta["range"], subset)
    block, _ = aggregate.fill_blocks(meta, takeoff)
    cell, pilot, blk = aggregate.cells_inside(meta, block, inside)
    day = aggregate.cell_days({k: v[inside] for k, v in meta.items()}, cell[inside]) if fz.FREEZE else None
    counts = twoway.counts(pilot, blk, np.random.default_rng(twoway.SEED), size, day=day)
    M, Mc, _, pieces, flights = aggregate.stream(list(zip(main_files, rolled_files)), cell, np.empty(0, int), np.inf, aggregate.SUPPORT, n_objects=len(ALL_OBJECTS), load=load_pair)
    R, _ = aggregate.weighted(counts, M, Mc, np.empty(0, int))
    del M, Mc
    logs = aggregate.chain(R, flights, n_objects=len(ALL_OBJECTS))
    lags = aggregate.LAGS[:logs.shape[1]]
    alpha = aggregate.alpha_of(logs)
    own, rolled, diff, clock_gap = rolled_logs(alpha)
    return {"lags": lags.tolist(), "flights": flights[:len(lags)].tolist(), "pieces": pieces[:len(lags)].tolist(),
            "counts": {"pieces": int(inside.sum()), "flights": int(np.unique(meta["flight_id"][inside]).size)},
            "params": {"n_boot": size, "level": fz.LEVEL / 100, "seed": twoway.SEED, "roll_seed": ROLL_SEED, "bootstrap": "pigeonhole pilot x day" if fz.FREEZE else "pilot x block (lab)"},
            "alpha": {k: twoway.quote(alpha[:, :, i]) for i, k in enumerate(ALL_OBJECTS)},
            "factorization_error_own": twoway.quote(own), "factorization_error_rolled": twoway.quote(rolled), "alignment_part": twoway.quote(diff),
            "rolled_clock_vs_clock_ln": twoway.quote(clock_gap), "seconds": time.time() - t0}


def at(q, lags, lag):
    i = lags.index(lag)
    return {"value": q["value"][i], "band": [q["band"][0][i], q["band"][1][i]]}


def stage_json():
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    main_files = st.sample_files(ro.CACHE / ro.NAME)
    rolled = [FOLDER / f.name for f in main_files]
    missing = [f.name for f in rolled if not f.exists()]
    assert not missing, f"{len(missing)} rolled chunks missing (run --stage pieces)"
    res = {"basis": "20% sample of the dep3km decomposition cache (every 5th chunk), rolled clock", "terrains": {}}
    for t in TERR:
        d = compare(main_files, rolled, takeoff, t)
        lags = d["lags"]
        d["at"] = {k: {str(l): at(d[k], lags, l) for l in LAGS_S if l in lags} for k in ("factorization_error_own", "factorization_error_rolled", "alignment_part", "rolled_clock_vs_clock_ln")}
        d["at"]["alpha"] = {k: {str(l): at(d["alpha"][k], lags, l) for l in LAGS_S if l in lags} for k in ALL_OBJECTS}
        res["terrains"][t] = d
        print(t, d["counts"], {k: {l: round(v["value"], 4) for l, v in d["at"][k].items()} for k in ("factorization_error_own", "factorization_error_rolled", "alignment_part")}, flush=True)
    fz.stamp(res, "relief80, rolled-clock factorization after the departure cut (dep3km)")
    OUT.write_text(json.dumps(res))
    print("->", OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("pieces", "json"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    stage_pieces(a.workers, a.limit) if a.stage == "pieces" else stage_json()


if __name__ == "__main__":
    main()
