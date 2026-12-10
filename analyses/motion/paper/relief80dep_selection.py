"""Selection test 1 ("before the farthest point") of selection_tests.py on the flights cut at departure: alpha* of the outward part against the whole flight, per terrain x rho class.

Both are cut at the departure (first exit beyond 3 km from the first fix, departure_3km.parquet): `whole` is the decomposition cache after departure (run_dep3km.py), `outward` the
pieces of the same flights from the departure to the fix farthest from the take-off (selection_tests.cut_pieces, then departure.cut_piece, as run_dep3km.flight_records). The class
(returned / between / open) is that of the whole flight. Basis as selection_tests.py: the returned and between flights of lowland and low mountains (thin cells) on every flight
(`--which low`), all the other cells on the 20% sample (every 5th chunk, `--which sample`); the whole-flight reference is on the same flights.

  pieces   per-piece sums of the outward part -> relief80_extra/outward_dmax_dep3km_pieces_<cache>[_low]/chunk_*.npz   (resumable)
  alpha    opening_alpha.run_one per terrain x class on those chunks (outward) and on the same chunks of the cut cache or, for the thin cells, relief80_extra/opening_decomposition_dep3km (whole)
  json     out/relief80dep_selection.json: alpha* of the flight at 1000, 2760 (the lag of the 3000 s target), 9350 s, whole and outward, cut and (value) uncut from relief80_selection.json

    MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 1.5 uv run python -m analyses.motion.paper.relief80dep_selection --stage pieces --workers 4 [--which low]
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

from analyses.motion.decomposition import run_objects as ro, selection
from analyses.motion import freeze as fz
from analyses.motion.paper import departure as dp
from analyses.motion.paper import opening, opening_alpha
from analyses.motion.paper import run_dep3km as rd
from analyses.motion.paper import selection_tests as st
from analyses.motion.paper.departure_sample import read_flight

assert selection.MODE == "relief80" and selection.DEP == "dep3km", "run with MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km"
HERE = Path(__file__).parent
EXTRA = opening.EXTRA
PIECES = EXTRA / f"outward_dmax_dep3km_pieces_{ro.NAME}"
PIECES_LOW = EXTRA / f"outward_dmax_dep3km_pieces_{ro.NAME}_lowland-low_returned-between_all_flights"
FZ = "_freeze" if fz.FREEZE else ""  # the number freeze (XC_FREEZE=1) has its own result folders (bootstrap draws differ); the pieces are shared
WHOLE_LOW = EXTRA / f"opening_decomposition_dep3km{FZ}"
OUT = fz.out("relief80dep_selection.json")
UNCUT = HERE / "out" / "relief80_selection.json"
EVERY = st.EVERY
TERR, CLASSES, LONG = st.TERR, st.CLASSES, st.LONG


def outward_records(row, got):
    """Decomposition records of the pieces of a flight (read_flight output) from its departure to its farthest fix from the take-off."""
    plist, t_first, t_dep_file, duration, shift = got
    rec_d, _, n_cut = rd.flight_records(row, st.cut_pieces(plist), t_dep_file)
    return rec_d


def process_chunk(job):
    name, rows, folder = job
    start = time.time()
    runs = ro.read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    recs, n_err = [], 0
    for row in rows.itertuples():
        try:
            got = read_flight(row, runs.get(row.flight_id, empty))
            if got is not None:
                recs += outward_records(row, got)
        except Exception as e:
            n_err += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    sd = dict.fromkeys(ro.STATS, 0.0)
    sd.update(flights=len(rows), errors=n_err, pieces=len(recs), kept=len(recs), maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    ro.save(folder / name, recs, sd, True)
    return name, len(rows), len(recs), n_err, time.time() - start


def init():
    rd.init(False)


def jobs(which):
    table, _ = selection.selected()
    folder = PIECES if which == "sample" else PIECES_LOW
    folder.mkdir(parents=True, exist_ok=True)
    out = [(f"chunk_{i:05d}.npz", table.iloc[a:a + ro.CHUNK], folder) for i, a in enumerate(range(0, len(table), ro.CHUNK))]
    if which == "sample":
        out = [j for i, j in enumerate(out) if i % EVERY == 0]
    else:
        op = pd.read_parquet(opening.TABLE, columns=["flight_id", "profile_80", "opening_class"]).set_index("flight_id")
        want = op.index[op["profile_80"].isin(["lowland", "low mountains"]) & op["opening_class"].isin(["returned", "between"])]
        out = [(n, r[r["flight_id"].isin(want)], f) for n, r, f in out]
        out = [j for j in out if len(j[1])]
    return out, folder


def stage_pieces(workers, which, limit=None):
    allj, folder = jobs(which)
    todo = [j for j in allj if not (folder / j[0]).exists()][:limit]
    print(f"{len(allj)} chunks ({which}), {len(todo)} to do, {workers} workers -> {folder}", flush=True)
    t0 = time.time()
    with Pool(workers, initializer=init) as pool:
        for k, (name, n, p, e, sec) in enumerate(pool.imap_unordered(process_chunk, todo), 1):
            print(f"{name}: {n} flights, {p} pieces, {e} errors, {sec:.0f} s; {k}/{len(todo)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    if not limit:
        (folder / "PARAMETERS.md").write_text(
            f"# {folder.name}\n\nWritten by `analyses/motion/paper/relief80dep_selection.py --stage pieces --which {which}` ({time.strftime('%Y-%m-%d')}). "
            + ("Every 5th chunk (20% of the flights)" if which == "sample" else "Every chunk, only the returned and between flights of lowland and low mountains")
            + f" of the dep3km decomposition cache `{ro.CACHE / ro.NAME}` (same flights, chunks, sums), but every flight is cut at the departure (3 km) and at the fix farthest from its "
              "take-off: `selection_tests.cut_pieces` then `departure.cut_piece` (pieces under 30 fixes dropped).\n")


def stage_alpha():
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    labels = opening_alpha.class_labels()
    runs = [(PIECES_LOW / f"opening_decomposition{FZ}", sorted(PIECES_LOW.glob("chunk_*.npz")), ("lowland", "low"), ("returned", "between")),
            (PIECES / f"opening_decomposition{FZ}", st.sample_files(PIECES), TERR, CLASSES),
            (PIECES / f"opening_decomposition_whole_sample{FZ}", st.sample_files(ro.CACHE / ro.NAME), TERR, CLASSES)]
    for folder, chunks, terrains, classes in runs:
        if not chunks:
            continue
        folder.mkdir(exist_ok=True)
        for t in terrains:
            for c in classes:
                f = folder / f"{t}_{c}.json"
                if f.exists():
                    continue
                res = opening_alpha.run_one(f"{t}/{c}", labels, chunks, takeoff)
                f.write_text(json.dumps(res))
                print(f"{folder.name} {t}/{c}: {len(chunks)} chunks, {res['counts']['flights']} flights, {res['counts']['pieces']} pieces, {res['seconds']:.0f} s", flush=True)


def alpha_files(t, c):
    """(whole json, outward json, basis) of one terrain x class, as selection_tests.alpha_files but on the cut caches."""
    if t == "high" or c == "open":
        return PIECES / f"opening_decomposition_whole_sample{FZ}" / f"{t}_{c}.json", PIECES / f"opening_decomposition{FZ}" / f"{t}_{c}.json", "20% sample (every 5th chunk)"
    return WHOLE_LOW / f"{t}_{c}.json", PIECES_LOW / f"opening_decomposition{FZ}" / f"{t}_{c}.json", "all flights"


def stage_json():
    unc = json.loads(UNCUT.read_text())["test1"]["alpha"]
    res = {"params": {"cut": "departure (3 km) to the farthest fix from the take-off (outward) / to the landing (whole); class of the whole flight", "lag_s": "2760 = the lag of the 3000 s target",
                      "basis": "thin cells (lowland and low mountains returned / between) all flights, the others the 20% sample (every 5th chunk), as relief80_selection.json"},
           "alpha": {}}
    for t in TERR:
        for c in CLASSES:
            fw, fo, basis = alpha_files(t, c)
            if not (fw.exists() and fo.exists()):
                continue
            key = f"{LONG[t]}/{c}"
            cut = {"basis": basis, "whole": st.alpha_block(json.loads(fw.read_text())), "outward": st.alpha_block(json.loads(fo.read_text()))}
            u = unc.get(key)
            res["alpha"][key] = {"cut": cut, "uncut": u}
    fz.stamp(res, "relief80, routes after the departure cut (dep3km), to the farthest fix (outward) and to the landing (whole)")
    OUT.write_text(json.dumps(res, indent=1))
    print("->", OUT, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("pieces", "alpha", "json"))
    ap.add_argument("--which", default="sample", choices=("sample", "low"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    {"pieces": lambda: stage_pieces(a.workers, a.which, a.limit), "alpha": stage_alpha, "json": stage_json}[a.stage]()


if __name__ == "__main__":
    main()
