"""Contacts of the time-shifted null pairs of the group identification, WITH their times (placebo of the past-only label, v6_past.py).

The identification (methods/group-identification/run.py, `one_date` -> contacts.null_intervals) builds its null model per date from surrogate pairs (i, j, r): the flight j copied and
shifted in time, x(t) = x_j(t + r), with r = (takeoff delay of the pair) - (a delay drawn from the takeoff delays of the pairs of the date), |r| >= 2 delta + step; the pairs are the
flights with takeoffs within R_s = 10 km. The contact rule is the real one (contacts.pair_intervals: 500 m, 300 m, 120 s, headings within 45 deg in glide, gaps < 120 s joined). The
days/ caches of the run keep only the DURATIONS of the surrogate intervals, so this module rebuilds them with their times (same code, same random generator seeded by the date: for a
date with fewer pairs than the cap the surrogates are the very ones of the calibration; the cap is raised from 200 to NULL_CAP pairs per date so that the placebo covers 90% of the
near pairs instead of 35%: the first 200 surrogates of a date are unchanged, the others continue the same generator).

A surrogate interval [on, off) of the pair (i, j, r) is a spurious contact of the flight i at the UTC seconds on..off, and of the flight j at on + r .. off + r (the same two moments
seen from the other pilot). The file written per date holds one row per interval and pilot: flight (discipline, flight_id of the pilot in contact), on, off (UTC s, the pilot's own
clock), r, partner (the other pilot).

Cache: PLACEBO/<date>.pkl (resumable); PLACEBO is named by the identification run and the parameters of the null.

    common/memguard.sh 5 uv run python -m analyses.motion.group.placebo_contacts --workers 4 [--dates 2019-06-01,...]
"""

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import pickle
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "methods" / "group-identification"))  # contacts.py, grid.py of the method (top-level modules; the lab port to xc-dynamics replaces this)
import contacts  # noqa: E402
import grid  # noqa: E402

IDENT = Path("/Volumes/SSD_DISANTE/xc-lab/group-identification/runs/d120_eh500_ez300_th45_g120_q0.1")  # the identification run of the headline (q = 0.1)
NULL_CAP = 2000  # surrogate pairs per date at most (the identification used 200)
CACHE_ROOT = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80/group")
PLACEBO = CACHE_ROOT / f"placebo_contacts_{IDENT.name}_ncap{NULL_CAP}"
COLUMNS = ["disc", "flight_id", "on", "off", "r", "partner_disc", "partner_flight_id"]


def params():
    """The parameters of the identification run (calibration.json) with the cap of the placebo."""
    p = json.loads((IDENT / "calibration.json").read_text())["params"]
    p["n_null"] = NULL_CAP
    return p


def null_with_times(date, flights, runs, p):
    """One date: {"date", "rows" (DataFrame COLUMNS), "n_pairs", "n_intervals", "seconds"}: every surrogate interval of contacts.null_intervals with its times, for the two pilots of the pair."""
    t0 = time.time()
    table, g = grid.day(flights, runs, p["step"], p["h_max"], p["r_dep"])
    rows, n_pairs = [], 0
    if g is not None:
        tracks = contacts.Tracks(g, p["step"])
        rng = np.random.default_rng(int(date.replace("-", "")))
        disc, fid = table["discipline"].to_numpy(), table["flight_id"].to_numpy()
        for i, j, r in contacts.surrogates(table, rng, p, tracks.step):
            n_pairs += 1
            copy, instants, span = contacts.surrogate(table, g, tracks, i, j, r, p)
            if instants is None:
                continue
            for on, off, _ in contacts.pair_intervals(tracks, copy, i, instants, span, p):
                rows.append((disc[i], fid[i], on, off, r, disc[j], fid[j]))
                rows.append((disc[j], fid[j], on + r, off + r, r, disc[i], fid[i]))
    out = pd.DataFrame(rows, columns=COLUMNS).astype({"flight_id": np.int64, "on": np.int64, "off": np.int64, "r": np.int64, "partner_flight_id": np.int64})
    return {"date": date, "rows": out, "n_pairs": n_pairs, "n_intervals": len(out) // 2, "seconds": time.time() - t0}


def dates_of(flight_ids):
    """The dates (UTC day of the start, as the identification) of the para flights `flight_ids`."""
    f = pd.read_parquet(IDENT / "flights.parquet", columns=["discipline", "flight_id", "date"])
    f = f[f["discipline"] == "para"].astype({"flight_id": np.int64})
    f = f[f["flight_id"].isin(flight_ids)]
    return sorted(f["date"].unique())


def write_parameters():
    PLACEBO.mkdir(parents=True, exist_ok=True)
    (PLACEBO / "PARAMETERS.md").write_text(f"""# Placebo contacts (time-shifted null pairs with their times)

Written by `xc-lab/analyses/motion/group/placebo_contacts.py`; identification run `{IDENT}` (parameters of its calibration.json, null cap {NULL_CAP} pairs per date instead of 200).

- One `<date>.pkl` per date: {{date, rows, n_pairs, n_intervals, seconds}}; rows = one line per surrogate interval and pilot in contact (columns {COLUMNS}); on, off in UTC seconds of the pilot's own clock.
- Same code and same generator (seeded by the date) as `methods/group-identification/run.py` null model, see the docstring of `placebo_contacts.py`.
- Dates: those with at least one flight of the ITT cache of the groups paper.
""")


def run_dates(dates, workers):
    """Compute the dates not yet in PLACEBO (resumable)."""
    write_parameters()
    todo = [d for d in dates if not (PLACEBO / f"{d}.pkl").exists()]
    print(f"{len(dates)} dates, {len(todo)} to do", flush=True)
    if not todo:
        return
    p = params()
    archive = grid.archive()
    archive = archive[archive["date"].isin(todo)]
    runs = {}
    for d in grid.DERIVED:
        r = grid.phase_runs(d)
        r = r.merge(archive.loc[archive["discipline"] == d, ["flight_id", "date"]], on="flight_id")
        runs[d] = dict(tuple(r.groupby("date")))
    empty = pd.DataFrame(columns=["flight_id", "segment_id", "t_start", "t_end", "state"])
    by_date = dict(tuple(archive.groupby("date")))
    order = sorted(todo, key=lambda d: -len(by_date[d]))  # the long dates first
    t0, done = time.time(), 0
    with ProcessPoolExecutor(workers) as pool:
        pending = set()
        for date in order + [None]:
            if date is not None:
                pending.add(pool.submit(null_with_times, date, by_date[date], {d: runs[d].get(date, empty) for d in grid.DERIVED}, p))
            while pending and (len(pending) >= 2 * workers or date is None):
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for f in finished:
                    res = f.result()
                    tmp = PLACEBO / f".{res['date']}.pkl.tmp"
                    tmp.write_bytes(pickle.dumps(res))
                    tmp.replace(PLACEBO / f"{res['date']}.pkl")
                    done += 1
                    if done % 50 == 0 or done == len(todo):
                        print(f"  {done}/{len(todo)} dates, {(time.time() - t0) / 60:.1f} min", flush=True)


def read_all():
    """DataFrame COLUMNS of every date of the cache (para pilots only), UTC seconds."""
    parts = []
    for f in sorted(PLACEBO.glob("2*.pkl")):
        r = pickle.loads(f.read_bytes())["rows"]
        parts.append(r[r["disc"] == "para"])
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dates", help="comma-separated dates (default: all dates of the ITT flights)")
    ap.add_argument("--limit", type=int, help="only this many dates (the first of the list, for a timing)")
    a = ap.parse_args()
    if a.dates:
        dates = a.dates.split(",")
    else:
        from analyses.motion.group import itt_windows as itt
        ids = np.concatenate([np.load(f)["fl_id"] for f in sorted(itt.ITT.glob("chunk_*.npz"))])
        dates = dates_of(set(ids.tolist()))
    if a.limit:
        dates = dates[:a.limit]
    run_dates(dates, a.workers)


if __name__ == "__main__":
    main()
