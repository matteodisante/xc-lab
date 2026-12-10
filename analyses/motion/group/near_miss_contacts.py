"""Contacts of the NEAR-MISS pairs (same place, same day, same corridor, a time offset of 20 to 60 min), with their times: the placebo P_past of v6_near.py.

Same construction as placebo_contacts.py (time-shifted copy of a pilot, the real contact rule of the identification, methods/group-identification/contacts.py), but the shift is not the
random one of the null model (|r| mostly far from 20-60 min): for every pair of flights of a date with takeoffs within R_s = 10 km (contacts.near_pairs, contacts.py:167) and for each
|r| in OFFSETS_MIN (20, 30, 40, 50, 60 min), the copy of j shifted by r, x(t) = x_j(t + r), is tested against i (contacts.surrogate, contacts.py:196) and the contact intervals
(contacts.pair_intervals, contacts.py:123: 500 m / 300 m / 120 s, headings within 45 deg in glide, gaps < 120 s joined) are written with their times. Both orders (i, j) and (j, i) are
used, so every pilot meets the others once earlier and once later (r > 0 only: (j, i, r) is the mirror of (i, j, -r)). A shift is fixed over a pair interval, so the offset between the two
pilots is the same at every point of it: the offset is |r| at every point of the near-miss contact. The rows have the format of placebo_contacts.py (one row per interval and pilot; the
pilot j at its own clock on + r).

The cap of near pairs per date (NEAR_CAP, as the placebo's NULL_CAP) is applied to the unordered pairs, drawn by a generator seeded by the date.

Cache: NEAR/<date>.pkl (resumable), NEAR is named by the identification run and the parameters.

    common/memguard.sh 5 uv run python -m analyses.motion.group.near_miss_contacts --workers 4 [--dates 2019-06-01,...] [--limit 20]
"""

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import pickle
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.group import placebo_contacts as pc

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "methods" / "group-identification"))
import contacts  # noqa: E402
import grid  # noqa: E402

OFFSETS_MIN = (20, 30, 40, 50, 60)  # min, the time offset |r| between the two pilots of a near-miss contact
NEAR_CAP = 2000  # unordered near pairs per date at most (as the placebo)
NEAR = pc.CACHE_ROOT / f"near_miss_contacts_{pc.IDENT.name}_r{OFFSETS_MIN[0]}-{OFFSETS_MIN[-1]}x{len(OFFSETS_MIN)}_cap{NEAR_CAP}"
COLUMNS = pc.COLUMNS


def near_with_times(date, flights, runs, p, offsets_s=tuple(60 * m for m in OFFSETS_MIN)):
    """One date: {"date", "rows" (DataFrame COLUMNS), "n_pairs", "n_surrogates", "n_intervals", "seconds"}: the contact intervals of the shifted copies with |r| in `offsets_s`, for the two pilots."""
    t0 = time.time()
    table, g = grid.day(flights, runs, p["step"], p["h_max"], p["r_dep"])
    rows, n_pairs, n_sur = [], 0, 0
    if g is not None:
        tracks = contacts.Tracks(g, p["step"])
        a, b = contacts.near_pairs(table, p["r_s"])
        rng = np.random.default_rng(int(date.replace("-", "")))
        disc, fid = table["discipline"].to_numpy(), table["flight_id"].to_numpy()
        for n in rng.permutation(len(a))[:NEAR_CAP]:
            n_pairs += 1
            for i, j in ((a[n], b[n]), (b[n], a[n])):
                for r in offsets_s:
                    n_sur += 1
                    copy, instants, span = contacts.surrogate(table, g, tracks, i, j, r, p)
                    if instants is None:
                        continue
                    for on, off, _ in contacts.pair_intervals(tracks, copy, i, instants, span, p):
                        rows.append((disc[i], fid[i], on, off, r, disc[j], fid[j]))
                        rows.append((disc[j], fid[j], on + r, off + r, r, disc[i], fid[i]))
    out = pd.DataFrame(rows, columns=COLUMNS).astype({"flight_id": np.int64, "on": np.int64, "off": np.int64, "r": np.int64, "partner_flight_id": np.int64})
    return {"date": date, "rows": out, "n_pairs": n_pairs, "n_surrogates": n_sur, "n_intervals": len(out) // 2, "seconds": time.time() - t0}


def write_parameters():
    NEAR.mkdir(parents=True, exist_ok=True)
    (NEAR / "PARAMETERS.md").write_text(f"""# Near-miss contacts (time-shifted copies with an offset of 20 to 60 min, with their times)

Written by `xc-lab/analyses/motion/group/near_miss_contacts.py`; identification run `{pc.IDENT}` (parameters of its calibration.json).

- One `<date>.pkl` per date: {{date, rows, n_pairs, n_surrogates, n_intervals, seconds}}; rows = one line per interval and pilot in contact (columns {COLUMNS}); on, off in UTC seconds of the pilot's own clock; r = the shift (s, > 0).
- Offsets |r| = {OFFSETS_MIN} min, both orders of every near pair (takeoffs within 10 km), at most {NEAR_CAP} unordered pairs per date (generator seeded by the date).
- Same contact rule and code as the identification (see the docstring of `near_miss_contacts.py`).
- Dates: those with at least one flight of the ITT cache of the groups paper.
""")


def date_inputs(dates):
    """(flights of each date, phase runs of each date per discipline, an empty runs table) of `dates`, as the identification reads them."""
    archive = grid.archive()
    archive = archive[archive["date"].isin(dates)]
    runs = {}
    for d in grid.DERIVED:
        r = grid.phase_runs(d)
        r = r.merge(archive.loc[archive["discipline"] == d, ["flight_id", "date"]], on="flight_id")
        runs[d] = dict(tuple(r.groupby("date")))
    empty = pd.DataFrame(columns=["flight_id", "segment_id", "t_start", "t_end", "state"])
    return dict(tuple(archive.groupby("date"))), runs, empty


def run_dates(dates, workers, reverse=False):
    """Compute the dates not yet in NEAR (resumable)."""
    write_parameters()
    todo = [d for d in dates if not (NEAR / f"{d}.pkl").exists()]
    print(f"{len(dates)} dates, {len(todo)} to do", flush=True)
    if not todo:
        return
    p = pc.params()
    by_date, runs, empty = date_inputs(todo)
    order = sorted(todo, key=lambda d: -len(by_date[d]))  # the long dates first (reverse: the short ones first, for a second process that meets the first in the middle)
    if reverse:
        order = order[::-1]
    t0, done = time.time(), 0
    with ProcessPoolExecutor(workers) as pool:
        pending = set()
        for date in order + [None]:
            if date is not None:
                pending.add(pool.submit(near_with_times, date, by_date[date], {d: runs[d].get(date, empty) for d in grid.DERIVED}, p))
            while pending and (len(pending) >= 2 * workers or date is None):
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for f in finished:
                    res = f.result()
                    tmp = NEAR / f".{res['date']}.pkl.tmp"
                    tmp.write_bytes(pickle.dumps(res))
                    tmp.replace(NEAR / f"{res['date']}.pkl")
                    done += 1
                    if done % 50 == 0 or done == len(todo):
                        print(f"  {done}/{len(todo)} dates, {(time.time() - t0) / 60:.1f} min", flush=True)


def read_all():
    """DataFrame COLUMNS of every date of the cache (para pilots only), UTC seconds."""
    parts = []
    for f in sorted(NEAR.glob("2*.pkl")):
        r = pickle.loads(f.read_bytes())["rows"]
        parts.append(r[r["disc"] == "para"])
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dates", help="comma-separated dates (default: all dates of the ITT flights)")
    ap.add_argument("--reverse", action="store_true", help="short dates first (a second process beside the first)")
    ap.add_argument("--limit", type=int, help="only this many dates (the first of the list, for a timing)")
    a = ap.parse_args()
    if a.dates:
        dates = a.dates.split(",")
    else:
        from analyses.motion.group import itt_windows as itt
        ids = np.concatenate([np.load(f)["fl_id"] for f in sorted(itt.ITT.glob("chunk_*.npz"))])
        dates = pc.dates_of(set(ids.tolist()))
    if a.limit:
        dates = dates[:a.limit]
    run_dates(dates, a.workers, a.reverse)


if __name__ == "__main__":
    main()
