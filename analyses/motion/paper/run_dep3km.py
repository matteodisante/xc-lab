"""The decomposition and model caches of the whole relief80 population with every flight cut at its departure (first exit beyond 3 km from the first fix).

One pass over the flights (the chunks of decomposition/run_objects.py: same table, same 200 flights per chunk, so chunk n here is chunk n there) writes two caches:
  decomposition/refit_declared_dt5_relief80_dep3km_q05-4/   chunk_<n>.npz  as run_objects.py (per-piece sums of the five objects), pieces cut at t >= t_dep
  model/refit_declared_dt5_relief80_dep3km_glide1_h10m_u15_v1-300s_clock3600/   chunk_<n>.npz  as run_model.py (direction memory, MSD, velocity autocorrelations, clock speeds)
plus meta/chunk_<n>.parquet in the decomposition folder (flight_id, shift, t_first, t_dep_file, t_dep_viewer, duration, pieces, pieces_cut) that durations/phases.py
(MOTION_DEPARTURE=dep3km) reads to cut the phases.
Cut (departure_sample.py, departure.cut_piece): t_dep = first time the pre-processed fixes are 3 km from the first fix (interpolated); a piece that starts before it
loses its first seconds, one that ends before it is dropped, a piece with fewer than 30 s left is dropped; flights without departure give no pieces. `piece` keeps the
number of the piece in the uncut flight. The model cache chunk is written last, so a chunk with it is done (resumable).

    MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 3 uv run python -m analyses.motion.paper.run_dep3km --workers 4 [--limit-chunks N] [--nocut] [--reverse]

--nocut (validation): no cut, to compare the records with the uncut caches; writes to <folder>/nocut_check/.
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

import numpy as np
import pandas as pd

from analyses.motion.decomposition import pieces, run_objects as ro, selection, sums
from analyses.motion.decomposition.objects import piece_objects
from analyses.motion.model import corr
from analyses.motion.model import run_model as rm
from analyses.motion.paper import departure as dp
from analyses.motion.paper.departure_sample import read_flight

assert selection.MODE == "relief80" and selection.DEP == "dep3km", "run with MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km"
DEC = ro.CACHE / ro.NAME
MOD = rm.CACHE / rm.NAME
_STATE = {}
NOCUT = False


def init(nocut):
    global NOCUT
    NOCUT = nocut
    _STATE["masks"] = selection.load_masks()


def flight_records(row, plist, t_dep):
    """(decomposition records, model records, number of pieces cut) of the pieces `plist` (as read_flight) of one flight, cut at t_dep (NaN: none)."""
    rec_d, rec_m, n_cut = [], [], 0
    for j, p in enumerate(plist):
        if NOCUT:
            c = (p["t0"], p["xy"], p["glide"])
        else:
            if np.isnan(t_dep):
                break
            c = dp.cut_piece(p["t0"], p["xy"], p["glide"], t_dep)
            if c is None:
                continue
        n_cut += 1
        t0, xy, glide = c
        made = piece_objects(xy, glide)
        if made is None:
            continue
        objects, info = made
        best, share = selection.piece_label(_STATE["masks"], objects["route_clock"], row.label)
        if best is None:
            continue
        rec = dict(flight_id=row.flight_id, pilot=row.pilot, date=row.date, block=row.block, range=best, piece=j, segment=p["segment"], t0=t0, dt=row.sampling_s,
                   frac_alps=share["alps"], frac_pyrenees=share["pyrenees"], **info)
        rec_d.append(dict(rec, **dict(zip(("n", "sum2", "sumq", "hist"), sums.piece_sums(objects, info["v"])))))
        if info["n_glides"] >= rm.MIN_GLIDES:
            got = corr.piece_sums(objects, info["v"], info["T"] >= corr.CLOCK_MIN_S)
            rec_m.append(dict(flight_id=row.flight_id, pilot=row.pilot, date=row.date, block=row.block, range=best, piece=j, t0=t0,
                              L=info["L"], T=info["T"], v=info["v"], n_glides=info["n_glides"], **got))
    return rec_d, rec_m, n_cut


def process_chunk(job):
    name, rows = job
    start = time.time()
    folder_d, folder_m = (DEC / "nocut_check", MOD / "nocut_check") if NOCUT else (DEC, MOD)
    runs = ro.read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    rd, rm_, meta, n_err = [], [], [], 0
    for row in rows.itertuples():
        try:
            got = read_flight(row, runs.get(row.flight_id, empty))
            if got is None:
                continue
            plist, t_first, t_dep_file, duration, shift = got
            d, m, n_cut = flight_records(row, plist, t_dep_file)
            rd += d
            rm_ += m
            meta.append(dict(flight_id=row.flight_id, shift=shift, t_first=t_first, t_dep_file=t_dep_file, t_dep_viewer=t_dep_file - shift, duration=duration,
                             pieces=len(plist), pieces_cut=n_cut, pieces_kept=len(d)))
        except Exception as e:
            n_err += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    for f in (folder_d, folder_m, folder_d / "meta"):
        f.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(meta).to_parquet(folder_d / "meta" / name.replace(".npz", ".parquet"))
    sd = dict.fromkeys(ro.STATS, 0.0)
    sd.update(flights=len(rows), errors=n_err, pieces=len(rd), kept=len(rd), maxrss_mb=rss)
    ro.save(folder_d / name, rd, sd, True)
    sm = dict.fromkeys(rm.STATS, 0.0)
    sm.update(flights=len(rows), errors=n_err, pieces=len(rd), kept=len(rm_), maxrss_mb=rss)
    rm.save(folder_m / name, rm_, sm)  # last: its existence marks the chunk as done
    return name, len(rows), time.time() - start, len(rd), len(rm_), rss, n_err


def write_parameters(table, tot_d, tot_m):
    t = time.strftime("%Y-%m-%d %H:%M")
    common = (f"Written by `analyses/motion/paper/run_dep3km.py` on {t}. Same flights, chunks of {ro.CHUNK} flights and labels as the uncut relief80 run "
              f"(`{ro.CACHE.parent / 'decomposition' / 'refit_declared_dt5_relief80_q05-4'}`), but every flight is cut at its departure.\n\n"
              "- **Cut.** t_dep = first time the pre-processed fixes (raw fixes, file clock) are at least 3 km from the first fix, linear interpolation (`departure.crossing`). A piece "
              "(gap-free 1 s stretch) that starts before t_dep loses its first seconds (`departure.cut_piece`), one that ends before is dropped, fewer than 30 s left: dropped. "
              "A flight that never gets 3 km away has no pieces. `piece` is the number of the piece in the uncut flight, `t0` the (file clock) first second after the cut.\n"
              f"- **Population.** {selection.describe()}.\n")
    (DEC / "PARAMETERS.md").write_text(f"# Decomposition sums after departure (relief80, dep3km)\n\n{common}- **Files.** As `decomposition/run_objects.py`; `meta/chunk_<n>.parquet`: per flight "
                                       f"shift, t_first, t_dep_file, t_dep_viewer (= t_dep_file - shift, the clock of the phases), duration, pieces, pieces_cut, pieces_kept.\n- **Run.** {json.dumps(tot_d)}.\n")
    (MOD / "PARAMETERS.md").write_text(f"# Model sums after departure (relief80, dep3km)\n\n{common}- **Files.** As `model/run_model.py` (pieces with at least {rm.MIN_GLIDES} glide).\n- **Run.** {json.dumps(tot_m)}.\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit-chunks", type=int)
    p.add_argument("--nocut", action="store_true")
    p.add_argument("--reverse", action="store_true", help="take the chunks from the last one (a second instance next to the first; the chunks are written atomically)")
    a = p.parse_args()
    table, counts = selection.selected()
    jobs = [(f"chunk_{i:05d}.npz", table.iloc[k:k + ro.CHUNK]) for i, k in enumerate(range(0, len(table), ro.CHUNK))]
    mod = (MOD / "nocut_check") if a.nocut else MOD
    todo = [j for j in jobs if not (mod / j[0]).exists()]
    todo = (todo[::-1] if a.reverse else todo)[:a.limit_chunks]
    print(f"{len(table)} flights, {len(jobs)} chunks, {len(todo)} to do, {a.workers} workers -> {DEC}", flush=True)
    t0 = time.time()
    if a.workers == 1:
        init(a.nocut)
        results = map(process_chunk, todo)
        pool = None
    else:
        pool = Pool(a.workers, initializer=init, initargs=(a.nocut,))
        results = pool.imap_unordered(process_chunk, todo)
    for k, (name, n, sec, nd, nm_, rss, err) in enumerate(results, 1):
        print(f"{name}: {n} flights, {nd} decomposition pieces, {nm_} model pieces, {err} errors, {sec:.0f} s, peak {rss:.0f} MB; {k}/{len(todo)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()
    if not a.nocut and all((MOD / j[0]).exists() for j in jobs):
        write_parameters(table, ro.totals(DEC), rm.totals(MOD))
        print("done", flush=True)


if __name__ == "__main__":
    main()
