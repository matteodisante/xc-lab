"""Windows dropped by the survival rule of the ITT design (groups paper, Box 1: "the same survival rule for both labels, and report how many windows it drops").

A window [t, t + L] is kept only if the flight lasts to t + L inside one kept piece (itt_windows.flight_windows). The start points of the last L seconds of a piece are therefore absent from the
ITT cache, and the cache cannot say how many there were nor which label they had. This script lists every start point of the clock grid (T_START_S = 300 s from the first kept second of a flight,
as itt_windows.start_points) that lies inside a kept piece and has the stretch label G or A of the primary run (q = 0.1) at t, with the seconds `remain` left in its piece. A start point is dropped
for the window length L when remain < L. The windows of the cache are the start points with remain >= L (the cache holds a few fewer: a window with no route or no glide is absent there).

Counts (per L, terrain, label): `n` start points, `n_dropped` of them with remain < L. Labels: the stretch label at t (`Stretch_G`, `Stretch_A`: design 2) and the past-only labels at D = 10, 20, 38.1 min
(`Past_G_10`, `Past_A_10`, ...: design 3, as v6_past.py: G_past = one pair interval covers [t - D, t]; A_past = no interval overlaps it and the stretch label is not G; the start point must be at least
D after the departure and have a defined past straightness; the weights are not used). Terrain = the range label of the piece of the start point.

    common/memguard.sh 4 uv run python -m analyses.motion.group.itt_dropped --stage candidates --workers 3     (cache on SSD_DATA, ~15 min)
    XC_FREEZE=1 common/memguard.sh 6 uv run python -m analyses.motion.group.itt_dropped --stage count        (writes out/freeze/relief80_groups_dropped.json)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("MOTION_POPULATION", "relief80")

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import selection
from analyses.motion.decomposition.run_objects import read_runs
from analyses.motion.group import itt_windows as itt
from analyses.motion.group import load, run_group
from analyses.motion.group import v4, v5_class as v5, v6_past as v6
from analyses.motion.paper import departure as dp

HERE = Path(__file__).parent
FOLDER = run_group.CACHE / f"itt_dropped_{run_group.NAME}_step{itt.T_START_S}"
FILE = FOLDER / "candidates.npz"
OUT = HERE / "out" / ("freeze" if fz.FREEZE else "") / "relief80_groups_dropped.json"
LS = (1000, 2000, 4000)
RUN = itt.RUN_ORDER[0]  # q0.1, the primary run


def flight_candidates(found, kept, shift, t_dep, states, step=itt.T_START_S):
    """Every start point of the grid of one flight that lies inside a kept piece and has the label A (1) or G (2) in the run RUN: (piece, start (file clock), remain (s left in the piece), label) arrays."""
    cut = []
    for j, p in enumerate(found):
        if j not in kept:
            continue
        c = dp.cut_piece(p["t0"], p["xy"], p["glide"], t_dep)
        if c is not None:
            cut.append((j, *c))
    empty = (np.zeros(0, np.int32), np.zeros(0), np.zeros(0, np.int32), np.zeros(0, np.int8))
    if not cut:
        return empty
    a = min(c[1] for c in cut)
    b = max(c[1] + len(c[2]) - 1 for c in cut)
    a_s, b_s, code, has_group = states[RUN]
    t = itt.start_points(a, b, step)
    piece, start, remain, label = [], [], [], []
    for j, s0, xy, glide in cut:
        idx = np.round(t - s0).astype(np.int64)
        inside = (idx >= 0) & (idx <= len(xy) - 1)
        if not inside.any():
            continue
        idx = idx[inside]
        lab = itt.label_at(itt.pop.stretches(glide, s0 - shift, a_s, b_s, code), idx, has_group)
        keep = lab > 0
        piece.append(np.full(keep.sum(), j, np.int32))
        start.append(s0 + idx[keep])
        remain.append((len(xy) - 1 - idx[keep]).astype(np.int32))
        label.append(lab[keep])
    if not piece:
        return empty
    return tuple(np.concatenate(x) for x in (piece, start, remain, label))


def process_job(job):
    """The candidates of the flights `rows` of one chunk: (flight_id, piece, start, remain, label) arrays. job = (rows, kept, states) as itt_windows.process_job."""
    rows, kept, states = job
    runs = read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    parts, errors = [], 0
    for row in rows.itertuples():
        try:
            got = run_group.read_flight(row, runs.get(row.flight_id, empty))
            if got is None or np.isnan(got[2]):
                continue
            found, shift, t_dep = got
            p, s, r, lab = flight_candidates(found, kept[row.flight_id], shift, t_dep, states[row.flight_id])
            parts.append((np.full(len(p), row.flight_id, np.int64), p, s, r, lab))
        except Exception as e:
            errors += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    cols = list(zip(*parts)) if parts else [[np.zeros(0)]] * 5
    return tuple(np.concatenate(c) for c in cols) + (errors, len(rows))


def make_jobs():
    """(flights, jobs): the flights of the ITT cache and one job per chunk of itt.CHUNK of them, in the order and with the chunking of itt_windows.stage_windows."""
    kept = itt.kept_pieces()
    runs = {r: itt.load_run(p) for r, p in itt.RUNS.items()}
    table, _ = selection.selected()
    table = table.set_index("flight_id", drop=False)
    grouped = set().union(*(runs[r][1] for r in itt.RUN_ORDER))  # the flights of the cache: a group in at least one run
    flights = np.array(sorted(f for f in kept if f in grouped and f in table.index))
    jobs = []
    for a in range(0, len(flights), itt.CHUNK):
        ids = flights[a:a + itt.CHUNK]
        st = {}
        for f in ids:
            d = {RUN: (*runs[RUN][0][int(f)], int(f) in runs[RUN][1])} if int(f) in runs[RUN][0] else {RUN: (np.zeros(0), np.zeros(0), np.zeros(0, np.int8), False)}
            st[int(f)] = d
        jobs.append((table.loc[ids].reset_index(drop=True), {int(f): kept[int(f)] for f in ids}, st))
    return flights, jobs


def stage_candidates(workers, chunks=None):
    """Write FILE: flight_id, piece, start, remain, label of every candidate start point of the flights of the ITT cache."""
    flights, jobs = make_jobs()
    if chunks:
        jobs = jobs[:chunks]
    print(f"{len(flights)} flights, {len(jobs)} chunks, {workers} workers -> {FILE}", flush=True)
    t0 = time.time()
    out = []
    pool = Pool(workers, maxtasksperchild=10) if workers > 1 else None
    for k, res in enumerate(pool.imap_unordered(process_job, jobs) if pool else map(process_job, jobs), 1):
        out.append(res)
        print(f"{k}/{len(jobs)} chunks, {len(res[0])} candidates, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()
    FOLDER.mkdir(parents=True, exist_ok=True)
    cols = [np.concatenate([o[i] for o in out]) for i in range(5)]
    tmp = FILE.with_name("candidates.tmp.npz")
    np.savez_compressed(tmp, flight_id=cols[0], piece=cols[1], start=cols[2], remain=cols[3], label=cols[4], errors=sum(o[5] for o in out), flights=sum(o[6] for o in out))
    tmp.replace(FILE)
    (FOLDER / "PARAMETERS.md").write_text(f"""# Candidate start points of the ITT windows (itt_dropped.py)

Written by `xc-lab/analyses/motion/group/itt_dropped.py --stage candidates`; the grid and the pieces of itt_windows.py, label of the run {RUN}.
Per candidate: flight_id, piece, start (file clock), remain (s left in its piece), label (1 A, 2 G). {len(cols[0])} candidates, {sum(o[6] for o in out)} flights, {sum(o[5] for o in out)} errors.
""")


def count(label, remain, ok, L):
    """(n, n_dropped) of the start points flagged by the boolean `ok` and `label`: n all of them, n_dropped those with fewer than L s left in their piece."""
    return int(ok.sum()), int((ok & (remain < L)).sum())


def stage_count():
    z = np.load(FILE)
    ft = v4.flight_table()
    terr = v4.piece_terrain()
    dep = v5.departure_table()
    rows = dep.loc[dep["flight_id"].isin(ft.index), "row"].to_numpy()
    route, tracks = v5.coarse_routes(rows, len(dep)), v6.coarse_tracks(rows, len(dep))
    fl_id, fl_t = v5.itt_departures()
    real = v6.contacts_of(v6.real_frame(), ft)
    keep = np.isin(z["flight_id"], ft.index.to_numpy())
    flight, piece, start, remain, old = (z[k][keep] for k in ("flight_id", "piece", "start", "remain", "label"))
    cell = ft["cell"].reindex(flight).to_numpy().astype(np.int64)
    terrain = terr.reindex(flight.astype(np.int64) * load.PIECE_KEY + piece.astype(np.int64)).to_numpy()
    res = {"params": {"cache": str(FILE), "run": RUN, "Ls": list(LS), "D_s": list(v6.D_S), "t_start_s": itt.T_START_S, "candidates": int(len(flight)), "candidates_outside_the_flight_table": int((~keep).sum()),
                      "rule": __doc__.split("Counts (per L")[1].split("\n\n")[0].strip()}}
    fz.stamp(res, "relief80, start points dropped by the survival rule (itt_dropped.py)", departure=None)
    for L in LS:
        u = type("U", (), {})()
        u.flight, u.start = flight, start
        v6.prepare(u, ft, dep, route, tracks, fl_id, fl_t)
        hour = v4.hour_of_day(ft, flight, start, L)
        base_ok = ~np.isnan(hour) & ~np.isnan(u.dist) & ~np.isnan(u.elapsed)
        cells = {t: {} for t in v4.TERRAINS}
        for t in v4.TERRAINS:
            inside = base_ok & (terrain == t)
            for g, lab in ((2, "Stretch_G"), (1, "Stretch_A")):
                cells[t][lab] = dict(zip(("n", "n_dropped"), count(old, remain, inside & (old == g), L)))
        for D in v6.D_S:
            sstr = v6.past_straightness(tracks, u.row, u.clock, D)
            t_real = real.touched(cell, u.utc, D)
            g_real = real.covered(cell, u.utc, D)
            ok = base_ok & (u.elapsed >= D) & ~np.isnan(sstr)
            dd = int(D / 60)
            for t in v4.TERRAINS:
                inside = ok & (terrain == t)
                cells[t][f"Past_G_{dd}"] = dict(zip(("n", "n_dropped"), count(old, remain, inside & g_real, L)))
                cells[t][f"Past_A_{dd}"] = dict(zip(("n", "n_dropped"), count(old, remain, inside & ~t_real & (old != 2), L)))
        res[str(L)] = cells
        print(L, {t: {k: v["n_dropped"] / max(v["n"], 1) for k, v in c.items()} for t, c in cells.items()}, flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("candidates", "count"), required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunks", type=int, default=0, help="only the first n chunks (a trial)")
    args = ap.parse_args()
    if args.stage == "candidates":
        stage_candidates(args.workers, args.chunks)
    else:
        stage_count()


if __name__ == "__main__":
    main()
