"""Step 1 of 4: from the cleaned fixes of each flight to per-piece sums (the heavy part).

Reads  the catalogue and the IGC file of every selected flight (and the Hammond class map, through terrain.py).
Writes the cache /Volumes/SSD_DISANTE/xc-lab/synthesis/pieces_dep3km_hammond200_p80/chunk_*.npz (resumable: a chunk that exists is skipped).
Run    common/memguard.sh 5 uv run python -m synthesis.code.pieces --workers 8 [--limit N]     (--limit: trial on the first N flights)

What it does, flight by flight:
 1. Selection: paragliders, every declared type, pre-processing ok, logger interval <= 5 s.
 2. Cleaned fixes: the xc-dynamics pre-processing of the IGC file, positions in Lambert-93 metres.
 3. Terrain label of the flight (terrain.py: Hammond class under a point every 10 s, purity 0.8) and opening: rho = |last fix - first fix| / (largest distance of any fix from the first fix), at most 1. Open flight: rho > 0.8.
 4. Departure: first time the fixes are 3 km from the first fix. Only the flight after it is used.
 5. Pieces: gap-free stretches (gap > max(4 s, 2 x logger interval) cuts), on a 1 s grid, at least 30 s, cut at the departure.
 6. For each piece and each lag tau of LAGS: n = number of starts t, S = sum over them of |x(t+tau) - x(t)|^2.
    (The MSD of the piece at tau is S / n.) Only the open flights of lowland / low mountains / high mountains keep their pieces;
    rho and the terrain (code counts, coverage, purity, label) are stored for every flight.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"  # one thread per worker: the parallelism is over chunks of flights

import argparse
import resource
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.interpolate import CubicSpline
from xc_dynamics.preprocessing.flight import preprocess

from common.lambert import lambert93
from synthesis.code import terrain

SSD = Path("/Volumes/SSD_DISANTE/xc-lab/synthesis")  # the one folder of synthesis on the SSD
CACHE = SSD / "pieces_dep3km_hammond200_p80"  # per-piece sums and terrain labels (this file)
RESULTS = SSD / "results"  # json and draws of msd.py, alpha_tau.py, diffusivity.py
OUT = Path(__file__).resolve().parents[1]  # figures
PREPROCESSING = Path(__file__).resolve().parents[3] / "xc-dynamics/configs/preprocessing.yaml"
PARA = Path("/Volumes/SSD_DATA/paragliders/ffvl_cfd_igc")
TRACKS = Path("/Volumes/SSD_DATA/xc-viewer-data/paragliders")  # the IGC paths of the catalogue are relative to it

DECLARED = {"Dist libre", "Dist 1 pt", "Dist 2 pts", "Dist 3 pts", "triangle", "triangle FAI", "Aller-Retour", "Quadrilatère"}
MAX_INTERVAL_S = 5.0
RHO_OPEN = 0.8
R_DEP_M = 3000.0
MIN_GAP_S, GAP_STEPS, MIN_PIECE_S = 4.0, 2, 30
# Lags (s) of the paper: 10 s to 1000 s on a geometric grid, then the same geometric step up to 25 810 s.
_BASE = np.unique(np.r_[np.round(np.geomspace(1, 1000, 35)).astype(int) * 10, 100, 1000])
LAGS = np.unique(np.r_[_BASE[_BASE <= 1000], np.round(1000 * (1000 ** (1 / 34)) ** np.arange(1, 17) / 10).astype(int) * 10])
CHUNK = 200  # flights per cache file


# --- 1-2. selection and cleaned fixes
def select():
    """Table of the flights to measure (flight_id, pilot, date, local_path, sampling_s) and the count at each stage."""
    cat = pd.read_csv(PARA / "catalog/catalog.csv", usecols=["flight_id", "flight_type", "pilot", "date", "local_path"], dtype=str)
    cat["flight_id"] = cat["flight_id"].astype(np.int64)
    cat = cat.drop_duplicates("flight_id")
    counts = {"catalogue": len(cat)}
    cat = cat[cat["flight_type"].isin(DECLARED)]
    counts["declared"] = len(cat)
    pre = pd.read_csv(PARA / "derived/preprocessing/airborne/flights.csv", usecols=["flight_id", "gnss_ok", "speed_ok", "airborne_ok", "sampling_ok", "sampling_s"])
    ok = pre[["gnss_ok", "speed_ok", "airborne_ok", "sampling_ok"]].fillna(False).astype(bool).all(axis=1)
    cat = cat.merge(pre.loc[ok & (pre["sampling_s"] <= MAX_INTERVAL_S), ["flight_id", "sampling_s"]], on="flight_id")
    counts["pre-processed, logger up to 5 s"] = len(cat)
    no_pilot = cat["pilot"].isna() | (cat["pilot"].str.strip() == "")
    cat["pilot"] = cat["pilot"].where(~no_pilot, "flight " + cat["flight_id"].astype(str))
    cat["date"] = cat["date"].fillna("")
    return cat.sort_values("flight_id").reset_index(drop=True), counts


def cleaned_fixes(path):
    """(t, xy, segment): fixes after the xc-dynamics pre-processing, t in seconds from the first fix, xy in Lambert-93 metres.
    None if the pre-processing drops the flight."""
    c = yaml.safe_load(PREPROCESSING.read_text())
    fixes, row = preprocess(path, c["altitude"], c["speed"]["median_max_kmh"]["para"], c["speed"]["max_kmh"]["para"],
                            c["excursion"]["window_s"], c["vertical"]["max_ms"]["para"], c["airborne"], c["sampling"]["max_s"])
    if not (row["gnss_ok"] and row["speed_ok"] and row.get("airborne_ok", False)):
        return None
    xy = np.column_stack(lambert93(fixes.lat.to_numpy(), fixes.lon.to_numpy()))
    return np.round(fixes.t.to_numpy(float)), xy, fixes.segment.to_numpy()


# --- 3-4. opening and departure
def opening_rho(xy):
    """Distance between first and last fix over the largest distance from the first fix (at most 1; NaN if the flight does not move)."""
    far = np.hypot(*(xy - xy[0]).T).max()
    if far == 0:
        return np.nan
    return float(min(np.hypot(*(xy[-1] - xy[0])) / far, 1.0))


def departure_time(t, xy):
    """First time the fixes are R_DEP_M from the first fix (straight line between the two fixes around it); NaN if never."""
    dist = np.hypot(*(xy - xy[0]).T)
    beyond = np.flatnonzero(dist >= R_DEP_M)
    if len(beyond) == 0:
        return np.nan
    i = beyond[0]
    if i == 0:
        return float(t[0])
    share = (R_DEP_M - dist[i - 1]) / (dist[i] - dist[i - 1])
    return float(t[i - 1] + share * (t[i] - t[i - 1]))


# --- 5. pieces
def grid_pieces(t, xy, interval):
    """(first second, positions every second) of each gap-free stretch of one segment of fixes."""
    dt = np.diff(t)
    if not (dt > 0).any():
        return []
    step = float(np.median(dt[dt > 0]))
    cuts = np.flatnonzero(dt > max(MIN_GAP_S, GAP_STEPS * max(interval, step))) + 1
    out = []
    for idx in np.split(np.arange(len(t)), cuts):
        if len(idx) < 2:
            continue
        grid = np.arange(t[idx[0]], t[idx[-1]] + 0.5, 1.0)
        if len(grid) < MIN_PIECE_S:
            continue
        if step > 1 and len(idx) >= 4:
            pos = CubicSpline(t[idx], xy[idx], axis=0)(grid)  # slow logger: spline onto the 1 s grid
        else:
            pos = np.column_stack([np.interp(grid, t[idx], xy[idx, c]) for c in (0, 1)])
        out.append((grid[0], pos))
    return out


def pieces_after(t, xy, segment, interval, t_dep):
    """The 1 s pieces of a flight, each cut at the departure; a piece with under 30 s left is dropped."""
    out = []
    for seg in np.unique(segment):
        s = segment == seg
        for t0, pos in grid_pieces(t[s], xy[s], interval):
            skip = max(0, int(np.ceil(t_dep - t0 - 1e-9)))  # seconds of the piece before the departure
            if len(pos) - skip >= MIN_PIECE_S:
                out.append(pos[skip:])
    return out


# --- 6. sums
def piece_sums(pos):
    """(T, n, S) of a piece with a position every second: its duration T, and for each lag the number of starts n and the sum S of
    the squared displacements over them (n = 0 when the lag is longer than the piece)."""
    N = len(pos)
    n = np.zeros(len(LAGS), int)
    S = np.zeros(len(LAGS))
    for j, lag in enumerate(LAGS):
        if lag < N:
            d = pos[lag:] - pos[:-lag]
            n[j], S[j] = N - lag, (d * d).sum()
    return float(N - 1), n, S


# --- the run
def measure_chunk(job):
    """Measure one chunk of flights and write its cache file."""
    name, rows, folder = job
    start = time.time()
    class_map = terrain.load_map()
    flights = {"f_id": [], "f_pilot": [], "f_date": [], "f_rho": [], "f_status": [], "f_terrain": [], "f_coverage": [], "f_purity": [], "f_codes": []}  # one row per flight
    pieces = {"p_id": [], "p_T": [], "p_n": [], "p_S": []}  # one row per piece of an open flight
    for r in rows.itertuples():
        status, rho = 1, np.nan  # status: 0 dropped by the pre-processing, 1 read, 2 error
        land = {"label": "unknown", "coverage": 0.0, "purity": 0.0, "counts": np.zeros(6, int)}  # terrain of a flight that is not read
        try:
            fixes = cleaned_fixes(TRACKS / r.local_path)
            if fixes is None:
                status = 0
            else:
                t, xy, segment = fixes
                rho = opening_rho(xy)
                land = terrain.flight_terrain(class_map, t, xy, segment)
                t_dep = departure_time(t, xy)
                if rho > RHO_OPEN and land["label"] in terrain.CLASSES and not np.isnan(t_dep):
                    for pos in pieces_after(t, xy, segment, r.sampling_s, t_dep):
                        T, n, S = piece_sums(pos)
                        for key, value in zip(pieces, (r.flight_id, T, n, S)):
                            pieces[key].append(value)
        except Exception as e:
            status = 2
            print(f"flight {r.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        for key, value in zip(flights, (r.flight_id, r.pilot, r.date, rho, status, land["label"], land["coverage"], land["purity"], land["counts"])):
            flights[key].append(value)
    tmp = folder / (name + ".tmp.npz")
    flights["f_codes"] = np.array(flights["f_codes"], np.int32).reshape(-1, 6)
    np.savez(tmp, **flights, p_id=np.array(pieces["p_id"], np.int64), p_T=np.array(pieces["p_T"]),
             p_n=np.array(pieces["p_n"], np.int32).reshape(-1, len(LAGS)), p_S=np.array(pieces["p_S"]).reshape(-1, len(LAGS)))
    tmp.rename(folder / name)  # a file with its final name is complete
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # macOS reports bytes
    return name, len(rows), len(pieces["p_id"]), time.time() - start, rss_mb


def cache_folder(limit=None):
    return CACHE / (f"trial_{limit}" if limit else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    table, counts = select()
    if a.limit:
        table = table.iloc[:a.limit]
    folder = cache_folder(a.limit)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "PARAMETERS.md").write_text(
        f"# Per-piece sums of open flights after departure (synthesis/code/pieces.py, {time.strftime('%Y-%m-%d')})\n\n- flights: {counts}\n"
        f"- terrain label per flight (terrain.py): Hammond 200 m class map under a point every {terrain.GRID_S:g} s, coverage >= {terrain.MIN_COVERAGE} else unknown, purity >= {terrain.MIN_PURITY} else mixed; pieces kept only for lowland / low mountains / high mountains\n"
        f"- cleaned fixes: xc-dynamics preprocess; open: rho > {RHO_OPEN}; cut at the first {R_DEP_M:g} m from the first fix; 1 s pieces of at least {MIN_PIECE_S} s\n"
        f"- chunk_<n>.npz: {CHUNK} flights each. f_*: one row per flight (f_status 0 dropped by the pre-processing, 1 read, 2 error; f_terrain label, f_coverage, f_purity, f_codes counts of the codes 0-5). "
        f"p_*: one row per piece of an open flight: flight id, duration T, starts n and sum S at the lags {LAGS.tolist()}\n")
    jobs = [(f"chunk_{i:05d}.npz", table.iloc[k:k + CHUNK], folder) for i, k in enumerate(range(0, len(table), CHUNK))]
    todo = [j for j in jobs if not (folder / j[0]).exists()]
    print(f"{len(table)} flights, {len(jobs)} chunks, {len(todo)} to do -> {folder}", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for k, (name, n, npieces, sec, rss) in enumerate(pool.imap_unordered(measure_chunk, todo), 1):
            print(f"{name}: {n} flights, {npieces} pieces, {sec:.0f} s, peak {rss:.0f} MB; {k}/{len(todo)}, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
