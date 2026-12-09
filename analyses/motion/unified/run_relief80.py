"""Turn-back cache of the flights of the new populations (Hammond relief of the whole flight, purity 0.8; open AND closed flights).

Streaming pass over the cleaned fixes: for every flight of `populations.parquet` (common/populations.py) in the cleaned fixes with profile_80 in
lowland / low mountains / high mountains, the coarse route (500 m), its Lambert-93 positions, the turn-backs (W = 3 km, 120 deg, as turnbacks.py),
the sensitivity counts (W 1.5/3/6 km x thr 90/120/150) and the end-to-start chord. One `chunk_<first row group>.npz` per CHUNK row groups
(resumable), `flights.parquet` (one row per flight) and PARAMETERS.md.

    common/memguard.sh 4 uv run python -m analyses.motion.unified.run_relief80 --build [--workers N] [--only I] [--limit N]
"""

import argparse
import glob
import multiprocessing as mp
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.decomposition import cleaned as cl
from analyses.motion.unified import turnbacks as tb

DISCIPLINE = "paragliders"
CACHE = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80/turnbacks_d0-500_W3000_thr120")
POPULATIONS = Path("/Volumes/SSD_DATA/xc-lab/populations/hammond200_purity/populations.parquet")
CATALOG = "/Volumes/SSD_DATA/paragliders/ffvl_cfd_igc/catalog/catalog.csv"
HERE = Path(__file__).parent
PROFILES = ("lowland", "low mountains", "high mountains")
CACHE_EXTRA = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80/turnbacks_d0-500_W3000_thr120_mixed")  # the flights of the other profiles (mixed, unknown): --extra
PROFILES_EXTRA = ("mixed", "unknown")
CHUNK = 4  # row groups per chunk, as unified/run_turnbacks.py
GRID = [f"c{w}_{th}" for w in (1500, 3000, 6000) for th in (90, 120, 150)]
_STATE = {}


def flights_table():
    """One row per flight of the three terrains in the cleaned fixes: flight_id, type, closed, profile_80, region, pilot, date. Pilot = catalog name
    (a missing one is 'flight <id>', as selection.candidates)."""
    p = pd.read_parquet(POPULATIONS, columns=["flight_id", "date", "type", "closed", "in_fixes", "profile_80", "region"])
    p = p[p["in_fixes"] & p["profile_80"].isin(PROFILES)].drop(columns="in_fixes")
    c = pd.read_csv(CATALOG, usecols=["flight_id", "pilot"], dtype={"pilot": str}).drop_duplicates("flight_id")
    c["flight_id"] = c["flight_id"].astype(np.int64)
    p = p.merge(c, on="flight_id", how="left")
    p["pilot"] = p["pilot"].where(p["pilot"].notna() & (p["pilot"].str.strip() != ""), "flight " + p["flight_id"].astype(str))
    return p.sort_values("flight_id").reset_index(drop=True)


def one_flight(item):
    """Coarse route (local frame and Lambert-93), turn-backs, sensitivity counts, chord of a cleaned flight (dict of cleaned.stream); None if < 2 coarse points."""
    t, x, y = item["t"], item["E"], item["N"]
    k = tb.coarse(t, x, y)
    if len(k) < 2:
        return None
    lam = cl.lambert({"E": x[k], "N": y[k], "z": item["z"][k], "frame": item["frame"]})
    px, py = x[k], y[k]
    s = tb.arc(px, py)
    ts, ang, idx = tb.turnbacks(px, py)
    return dict(s=s, x=px, y=py, ct=t[k] - t[0], lx=lam[:, 0], ly=lam[:, 1], ts=ts, ang=ang, counts=tb.grid_counts(px, py).ravel(), L_c=s[-1],
                chord=float(np.hypot(px[-1] - px[0], py[-1] - py[0])), duration=float(t[-1] - t[0]))


def _init():
    _STATE["pos"] = {str(f): i for i, f in enumerate(_STATE["table"]["flight_id"])}


def process_chunk(a):
    """Flights that start in row groups a .. a + CHUNK: written to CACHE/chunk_<a>.npz (atomically, so a killed run is resumable)."""
    out = CACHE / f"chunk_{a:05d}.npz"
    if out.exists():
        return a, 0, 0.0
    t0 = time.time()
    pos = _STATE["pos"]
    cols = {k: [] for k in ("i", "L_c", "chord", "duration", "n_coarse", "n_tb")}
    arr = {k: [] for k in ("cs", "cx", "cy", "ct", "tb_s", "tb_ang", "tb_flight", "counts")}
    lam = {"lx": [], "ly": []}
    nf = 0
    for item in cl.stream(DISCIPLINE, set(pos), a, a + CHUNK):
        r = one_flight(item)
        if r is None:
            continue
        for k, v in (("i", pos[item["flight"]]), ("L_c", r["L_c"]), ("chord", r["chord"]), ("duration", r["duration"]), ("n_coarse", len(r["s"])),
                     ("n_tb", len(r["ts"]))):
            cols[k].append(v)
        for k, v in (("cs", r["s"]), ("cx", r["x"]), ("cy", r["y"]), ("ct", r["ct"]), ("tb_s", r["ts"]), ("tb_ang", r["ang"])):
            arr[k].append(np.asarray(v, np.float32))
        lam["lx"].append(r["lx"])
        lam["ly"].append(r["ly"])
        arr["tb_flight"].append(np.full(len(r["ts"]), nf, np.int32))
        arr["counts"].append(r["counts"].astype(np.int16))
        nf += 1
    z = {k: np.asarray(v) for k, v in cols.items()}
    z.update({k: (np.concatenate(v) if v else np.zeros(0, np.float32)) for k, v in arr.items() if k != "counts"})
    z.update({k: (np.concatenate(v) if v else np.zeros(0)) for k, v in lam.items()})  # float64: Lambert-93 coordinates are ~1e6 m
    z["counts"] = np.array(arr["counts"], np.int16).reshape(nf, len(GRID))
    z["stat_seconds"] = np.float64(time.time() - t0)
    z["stat_maxrss_mb"] = np.float64(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    tmp = CACHE / f"tmp_{a:05d}.npz"
    np.savez(tmp, **z)
    tmp.rename(out)
    return a, nf, time.time() - t0


def build(workers, only=None, limit=None):
    CACHE.mkdir(parents=True, exist_ok=True)
    _STATE["table"] = flights_table()
    starts = list(range(0, cl.n_row_groups(DISCIPLINE), CHUNK))
    todo = [a for a in starts if not (CACHE / f"chunk_{a:05d}.npz").exists()]
    if only is not None:
        todo = [starts[only]]
    todo = todo[:limit] if limit else todo
    print(f"{len(_STATE['table'])} flights; {len(starts)} chunks, {len(todo)} to do", flush=True)
    t0 = time.time()
    if workers <= 1 or len(todo) <= 1:
        _init()
        for a, nf, dt in map(process_chunk, todo):
            print(f"chunk {a}: {nf} flights, {dt:.0f} s", flush=True)
    else:
        with mp.get_context("fork").Pool(workers, initializer=_init) as pool:
            for n, (a, nf, dt) in enumerate(pool.imap_unordered(process_chunk, todo)):
                print(f"[{n + 1}/{len(todo)}] chunk {a}: {nf} flights, {dt:.0f} s; elapsed {time.time() - t0:.0f} s", flush=True)
    elapsed = time.time() - t0
    print(f"done in {elapsed:.0f} s", flush=True)
    if len(glob.glob(str(CACHE / "chunk_*.npz"))) == len(starts):
        finalize(workers, elapsed)


def finalize(workers=None, elapsed=None):
    """flights.parquet (one row per flight of the chunks) and PARAMETERS.md."""
    table = flights_table()
    fl, secs, rss = [], 0.0, 0.0
    for f in sorted(glob.glob(str(CACHE / "chunk_*.npz"))):
        z = np.load(f)
        secs += float(z["stat_seconds"])
        rss = max(rss, float(z["stat_maxrss_mb"]))
        d = table.iloc[z["i"]].reset_index(drop=True)
        d["L_c"], d["chord"], d["duration"], d["n_tb"] = z["L_c"], z["chord"], z["duration"], z["n_tb"]
        for j, name in enumerate(GRID):
            d[name] = z["counts"][:, j]
        fl.append(d)
    fl = pd.concat(fl, ignore_index=True)
    fl.to_parquet(CACHE / "flights.parquet")
    code = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dyn = subprocess.run(["git", "-C", str(HERE / "../../../../xc-dynamics"), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    (CACHE / "PARAMETERS.md").write_text(f"""# turnbacks_d0-500_W3000_thr120 (relief80)

Coarse routes and turn-backs of every declared paragliding flight (open and closed) of the three terrains of
`/Volumes/SSD_DATA/xc-lab/populations/hammond200_purity/populations.parquet`: profile_80 in lowland / low mountains / high mountains and in the cleaned
fixes ({len(fl)} flights). One `chunk_<first row group>.npz` per {CHUNK} row groups of fixes.parquet, plus `flights.parquet`
(flight_id, date, type, closed, profile_80, region, pilot, L_c route length of the coarse route (m), chord = end-to-start distance (m), duration, n_tb,
sensitivity counts c<W>_<thr>).

Per chunk: per-flight arrays (`i` row of the flights table, L_c, chord, duration, n_coarse / n_tb with offsets by cumulative sum), the coarse polyline
(`cs` arc s, `cx`, `cy` local frame of the flight, `ct` time since the first fix (s), float32; `lx`, `ly` Lambert-93, float64), the turn-backs (`tb_flight` flight index in the chunk, `tb_s`
arc position, `tb_ang` signed angle in rad), `counts` (flights x 9: turn-back counts for W in 1500/3000/6000 m x thr in 90/120/150 deg, row-major).

Parameters (as unified/turnbacks.py, the cache of the four old populations)
- d0 = 500 m coarse graining; W = 3000 m chords; thr = 120 deg; merge within W. Sensitivity grid W {{1500, 3000, 6000}} x thr {{90, 120, 150}}.
- pilot: catalog name (missing = 'flight <id>').

Code: analyses/motion/unified/run_relief80.py, turnbacks.py at xc-lab {code} + uncommitted. xc-dynamics {dyn}.
Run: {len(glob.glob(str(CACHE / 'chunk_*.npz')))} chunks, {secs:.0f} s of chunk work in total{f', {elapsed:.0f} s wall with {workers} workers' if elapsed else ''}, peak RSS of a worker {rss:.0f} MB.
""")
    print(len(fl), "flights", fl.groupby("profile_80").size().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--extra", action="store_true", help="the flights with profile_80 mixed / unknown, into CACHE_EXTRA (for relief80_flown.py)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--only", type=int)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.extra:
        PROFILES, CACHE = PROFILES_EXTRA, CACHE_EXTRA
    if a.finalize:
        finalize()
    else:
        build(a.workers, a.only, a.limit)
