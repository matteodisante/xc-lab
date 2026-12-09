"""Terrain profile of every declared flight (open and closed), one table for the motion and the groups papers.

Terrain = the Hammond relief class of the WHOLE flight (the 200 m class map of analyses/groups/terrain.py, sampled on the 10 s grid of the
cleaned fixes, inside segments). Codes of a point: 0 low coverage, 1 plains, 2 hills, 3 low mountains, 4 high mountains, 5 outside the DEM.

    coverage = share of the grid points with code 1 to 4;  unknown when coverage < MIN_COVERAGE
    among the points 1-4: lowland = plains + hills (1 + 2), low = 3, high = 4
    purity = share of the dominant of (lowland, low, high); profile = that class when purity >= threshold, else mixed

Region (separate column): share of the route length in the Alps / Pyrenees mask (analyses/motion/decomposition/selection.py); the mask with
share >= REGION_SHARE, else other. Open / closed is a column (closed = triangle, triangle FAI, Aller-Retour, Quadrilatere), never a filter.
Flights: the declared flights (catalog types of DECLARED) that pass `selection.candidates()` (pre-processing, logger <= 5 s, labelled by the
refit) and are in the cleaned fixes.

    common/memguard.sh 10 uv run python -m common.populations --build [--workers 6] [--limit N] [--sample]   # chunks, resumable
    common/memguard.sh 4 uv run python -m common.populations --finalize                                       # populations.parquet + PARAMETERS.md
"""

import argparse
import glob
import json
import multiprocessing as mp
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
CACHE = Path("/Volumes/SSD_DATA/xc-lab/populations/hammond200_purity")
MAP = Path("/Volumes/SSD_DISANTE/xc-lab/terrain/hammond_200m/hammond_200m.npz")
RUN = Path("/Volumes/SSD_DISANTE/xc-lab/group-identification/runs/d120_eh500_ez300_th45_g120_q0.1")
LOWLAND_TERRAIN = Path("/Volumes/SSD_DATA/xc-lab/motion/lowland/terrain_dem100_dt5/flights.parquet")
CATALOG = "/Volumes/SSD_DATA/paragliders/ffvl_cfd_igc/catalog/catalog.csv"
OPEN_TYPES = ("Dist libre", "Dist 1 pt", "Dist 2 pts", "Dist 3 pts")
CLOSED_TYPES = ("triangle", "triangle FAI", "Aller-Retour", "Quadrilatère")
DECLARED = OPEN_TYPES + CLOSED_TYPES
GRID_S = 10.0
OUTSIDE = 5
MIN_COVERAGE = 0.5
PURITIES = (0.8, 0.7, 0.9)
REGION_SHARE = 0.5
PROFILES = ("lowland", "low mountains", "high mountains")
CHUNK = 4  # row groups of fixes.parquet per chunk
_STATE = {}


# ---- rules (pure) -------------------------------------------------------------------------------------------------------------------------

def profile_table(counts, purity=0.8, min_coverage=MIN_COVERAGE):
    """From grid-point counts per code (n, 6) (codes 0 to 5): DataFrame coverage, purity, dominant, profile.
    dominant is lowland / low mountains / high mountains (None when no point has code 1 to 4); profile is `dominant` when purity >= `purity`,
    'mixed' below it, 'unknown' when coverage < min_coverage (also with no points)."""
    c = np.asarray(counts, float).reshape(-1, 6)
    total, known = c.sum(axis=1), c[:, 1:5].sum(axis=1)
    coverage = np.divide(known, total, out=np.zeros(len(c)), where=total > 0)
    three = np.column_stack([c[:, 1] + c[:, 2], c[:, 3], c[:, 4]])  # merge plains and hills
    share = np.divide(three, known[:, None], out=np.zeros_like(three), where=known[:, None] > 0)
    top = share.argmax(axis=1)
    pur = share.max(axis=1)
    dominant = np.where(known > 0, np.array(PROFILES, dtype=object)[top], None)
    profile = np.where(pur >= purity - 1e-12, dominant, "mixed")
    profile = np.where(coverage < min_coverage - 1e-12, "unknown", profile)
    return pd.DataFrame({"coverage": coverage, "purity": pur, "dominant": dominant, "profile": profile})


def region_of(alps, pyrenees, share=REGION_SHARE):
    """'alps' / 'pyrenees' when the share of the route in that mask is >= `share` (the larger if both), else 'other'."""
    alps, pyrenees = np.asarray(alps, float), np.asarray(pyrenees, float)
    return np.where((alps >= share) & (alps >= pyrenees), "alps", np.where(pyrenees >= share, "pyrenees", "other"))


# ---- the class map and the flights --------------------------------------------------------------------------------------------------------

def load_map(path=MAP):
    """The Hammond map (as analyses/groups/terrain.load_map): cls, valid, x0, y0, cell."""
    m = np.load(path)
    return {k: m[k] for k in ("cls", "valid")} | {"x0": float(m["x0"]), "y0": float(m["y0"]), "cell": float(m["cell"])}


def cell_class(terrain, x, y):
    """The point code (0 to 5) of Lambert-93 positions (as analyses/groups/terrain.cell_class)."""
    cls, valid = terrain["cls"], terrain["valid"]
    ix = np.floor((np.asarray(x) - terrain["x0"]) / terrain["cell"]).astype(np.int64)
    iy = np.floor((terrain["y0"] - np.asarray(y)) / terrain["cell"]).astype(np.int64)
    inside = (ix >= 0) & (ix < cls.shape[1]) & (iy >= 0) & (iy < cls.shape[0])
    ix, iy = np.where(inside, ix, 0), np.where(inside, iy, 0)
    return np.where(inside & valid[iy, ix], cls[iy, ix], OUTSIDE).astype(np.uint8)


def grid_points(t, seg, *columns):
    """Per segment: the instants k (t = k GRID_S) inside it and the columns interpolated there (as analyses/groups/terrain.grid_points).
    Yields (k, seg_id, *interpolated)."""
    order = np.argsort(t, kind="stable")
    t, seg = t[order], seg[order]
    columns = [np.asarray(c, float)[order] for c in columns]
    for s in np.unique(seg):
        q = seg == s
        ts = t[q]
        k = np.arange(int(np.ceil(ts[0] / GRID_S - 1e-9)), int(np.floor(ts[-1] / GRID_S + 1e-9)) + 1)
        if len(k):
            yield (k, s, *(np.interp(k * GRID_S, ts, c[q]) for c in columns))


def mask_share(masks, mid, w):
    """Share of the length (weights w) of steps with midpoints `mid` (n, 2, Lambert-93) inside each mask {name: (mask, left, top, cell)}."""
    out = {}
    for name, (m, left, top, cell) in masks.items():
        j, i = np.floor((mid[:, 0] - left) / cell).astype(int), np.floor((top - mid[:, 1]) / cell).astype(int)
        ok = (i >= 0) & (i < m.shape[0]) & (j >= 0) & (j < m.shape[1])
        inside = np.zeros(len(mid), bool)
        inside[ok] = m[i[ok], j[ok]]
        out[name] = float((w * inside).sum() / w.sum()) if w.sum() > 0 else np.nan
    return out


def measure(item, terrain, masks):
    """Record of one cleaned flight (dict of analyses/motion/decomposition/cleaned.stream), or None without a grid point:
    counts n0..n5 of the codes of the grid points, route length in km (steps inside a segment), share of the route in each mask."""
    from common.lambert import lambert93
    from common.legacy import LocalFrame, enu_to_geodetic

    frame = LocalFrame(*item["frame"])
    codes, steps0, steps1 = [], [], []
    for k, _, e, n, z in grid_points(item["t"], item["seg"], item["E"], item["N"], item["z"]):
        lat, lon = enu_to_geodetic(e, n, z, frame)
        x, y = lambert93(np.asarray(lat), np.asarray(lon))
        codes.append(cell_class(terrain, x, y))
        if len(x) > 1:
            steps0.append(np.column_stack([x[:-1], y[:-1]]))
            steps1.append(np.column_stack([x[1:], y[1:]]))
    if not codes:
        return None
    code = np.concatenate(codes)
    rec = {f"n{c}": int((code == c).sum()) for c in range(6)}
    if steps0:
        a, b = np.concatenate(steps0), np.concatenate(steps1)
        w = np.hypot(*(b - a).T)
        rec["length_km"] = float(w.sum() / 1000)
        rec.update(mask_share(masks, (a + b) / 2, w))
    else:
        rec.update(length_km=0.0, alps=np.nan, pyrenees=np.nan)
    return rec


def flights_table():
    """One row per declared flight that passes selection.candidates() (open and closed), sorted by flight_id: flight_id, type, closed, date, lat0, lon0."""
    import pyarrow.parquet as pq

    from analyses.motion.decomposition import selection

    keep = selection.DECLARED_OPEN
    selection.DECLARED_OPEN = set(DECLARED)  # why: candidates() keeps the declared types of this set; the open-only filter is this one line
    try:
        cand, counts = selection.candidates()
    finally:
        selection.DECLARED_OPEN = keep
    cat = pd.read_csv(CATALOG, usecols=["flight_id", "flight_type"], dtype={"flight_type": str}).drop_duplicates("flight_id")
    cat["flight_id"] = cat["flight_id"].astype(np.int64)
    meta = pq.read_table(selection.VIEWER / "flights_meta.parquet", columns=["flight_id", "lat0", "lon0"]).to_pandas()
    meta["flight_id"] = meta["flight_id"].astype(np.int64)
    t = cand[["flight_id", "date"]].merge(cat.rename(columns={"flight_type": "type"}), on="flight_id", how="left")
    t = t.merge(meta.drop_duplicates("flight_id"), on="flight_id", how="left")
    t["closed"] = t["type"].isin(CLOSED_TYPES)
    return t.sort_values("flight_id").reset_index(drop=True), counts


# ---- chunks -------------------------------------------------------------------------------------------------------------------------------

def _init(folder):
    from analyses.motion.decomposition import selection

    _STATE["terrain"] = load_map()
    _STATE["masks"] = selection.load_masks()
    _STATE["folder"] = Path(folder)


def process_chunk(a):
    """Flights that start in row groups a .. a + CHUNK of fixes.parquet, written to chunk_<a>.parquet (atomically; an existing chunk is skipped)."""
    from analyses.motion.decomposition import cleaned as cl

    folder = _STATE["folder"]
    out = folder / f"chunk_{a:05d}.parquet"
    if out.exists():
        return a, 0, 0.0
    t0 = time.time()
    ids = _STATE["ids"]
    rows = []
    for item in cl.stream("paragliders", ids, a, a + CHUNK):
        r = measure(item, _STATE["terrain"], _STATE["masks"])
        if r is not None:
            rows.append({"flight_id": int(item["flight"]), **r})
    df = pd.DataFrame(rows, columns=["flight_id", *(f"n{c}" for c in range(6)), "length_km", "alps", "pyrenees"])
    df["seconds"] = time.time() - t0
    df["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS
    tmp = folder / f"tmp_{a:05d}.parquet"
    df.to_parquet(tmp, index=False)
    tmp.rename(out)
    return a, len(df), time.time() - t0


def build(workers, folder=CACHE, limit=None, only=None):
    from analyses.motion.decomposition import cleaned as cl

    folder.mkdir(parents=True, exist_ok=True)
    table, counts = flights_table()
    table.to_parquet(folder / "flights_selected.parquet", index=False)
    json.dump(counts, open(folder / "selection_counts.json", "w"), indent=1)
    _STATE["ids"] = set(table["flight_id"].astype(str))
    starts = list(range(0, cl.n_row_groups("paragliders"), CHUNK))
    todo = [a for a in starts if not (folder / f"chunk_{a:05d}.parquet").exists()]
    if only is not None:
        todo = [starts[only]]
    todo = todo[:limit] if limit else todo
    print(f"{len(table)} declared flights ({int(table['closed'].sum())} closed); {len(starts)} chunks, {len(todo)} to do", flush=True)
    t0 = time.time()
    if workers <= 1 or len(todo) <= 1:
        _init(folder)
        for a, n, dt in map(process_chunk, todo):
            print(f"chunk {a}: {n} flights, {dt:.0f} s", flush=True)
    else:
        with mp.get_context("fork").Pool(workers, initializer=_init, initargs=(str(folder),)) as pool:
            for i, (a, n, dt) in enumerate(pool.imap_unordered(process_chunk, todo)):
                print(f"[{i + 1}/{len(todo)}] chunk {a}: {n} flights, {dt:.0f} s; elapsed {time.time() - t0:.0f} s", flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


# ---- the table ----------------------------------------------------------------------------------------------------------------------------

def group_flags():
    """(flight_id of the flights of the grouping run, flight_id with group time, seconds of group time per flight_id): state G, duration > 0."""
    fl = pd.read_parquet(RUN / "flights.parquet", columns=["discipline", "flight_id", "flight"])
    fl = fl[fl["discipline"] == "para"].astype({"flight_id": np.int64})
    mem = pd.read_parquet(RUN / "membership.parquet", columns=["flight", "state", "t_start", "t_end"])
    g = mem[(mem["state"] == "G") & (mem["t_end"] > mem["t_start"])]
    sec = (g["t_end"] - g["t_start"]).groupby(g["flight"]).sum()
    by_id = fl.set_index("flight")["flight_id"]
    return set(fl["flight_id"]), pd.Series(sec.to_numpy(), index=by_id.reindex(sec.index).to_numpy()).groupby(level=0).sum()


def coast_flags(ids):
    """Nullable boolean per flight_id: the coast population of analyses/motion/lowland/regions.py (NA where that table has no flight)."""
    from analyses.motion.lowland import regions

    f = pd.read_parquet(LOWLAND_TERRAIN)
    pop, _ = regions.populations(f)
    coast = pd.Series((pop == "coast").to_numpy(), index=f["flight_id"].astype(np.int64).to_numpy())
    return pd.Series(pd.array(pd.Series(ids).map(coast), dtype="boolean"))


def finalize(folder=CACHE, workers=None, elapsed=None):
    """populations.parquet and PARAMETERS.md from the chunks."""
    parts = [pd.read_parquet(f) for f in sorted(glob.glob(str(folder / "chunk_*.parquet")))]
    m = pd.concat(parts, ignore_index=True)
    secs = float(sum(p["seconds"].iloc[0] for p in parts if len(p)))
    rss, nchunks = float(m["maxrss_mb"].max()), len(parts)
    m = m.drop(columns=["seconds", "maxrss_mb"]).drop_duplicates("flight_id")
    t = pd.read_parquet(folder / "flights_selected.parquet").merge(m, on="flight_id", how="left")
    cnt = t[[f"n{c}" for c in range(6)]].to_numpy(float)
    for th in PURITIES:
        p = profile_table(np.nan_to_num(cnt), purity=th)
        if th == PURITIES[0]:
            t["coverage"], t["purity"], t["dominant"] = p["coverage"], p["purity"], p["dominant"]
        t[f"profile_{int(round(th * 100)):02d}"] = p["profile"]
    missing = t["n0"].isna()
    t["in_fixes"] = ~missing  # False: dropped by the cleaning (no track to sample), profile unknown
    for th in PURITIES:
        t.loc[missing, f"profile_{int(round(th * 100)):02d}"] = "unknown"
    t["region"] = region_of(t["alps"].fillna(0), t["pyrenees"].fillna(0))
    t["coast"] = coast_flags(t["flight_id"].to_numpy()).to_numpy()
    in_run, g_sec = group_flags()
    t["in_group_run"] = t["flight_id"].isin(in_run)
    t["group_s"] = t["flight_id"].map(g_sec).fillna(0.0)
    t["group"] = t["group_s"] > 0
    t = t.rename(columns={"alps": "share_alps", "pyrenees": "share_pyrenees"})
    tmp = folder / "populations.tmp.parquet"  # why: other agents read populations.parquet; replace it atomically
    t.to_parquet(tmp, index=False)
    tmp.replace(folder / "populations.parquet")
    git = lambda repo, *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.strip()
    code = git(LAB, "rev-parse", "--short", "HEAD") + (" + uncommitted" if git(LAB, "status", "--porcelain", "common/populations.py") else "")
    dyn = git(LAB / "../xc-dynamics", "rev-parse", "--short", "HEAD")
    (folder / "PARAMETERS.md").write_text(parameters_text(len(t), nchunks, secs, rss, code, dyn, workers, elapsed))
    return t


def parameters_text(n, nchunks, secs, rss, code, dyn, workers, elapsed):
    return f"""# populations / hammond200_purity

Terrain profile of every declared paragliding flight (open and closed), one row per flight in `populations.parquet`, read by the motion and groups
papers. Written by `common/populations.py` (xc-lab {code}; xc-dynamics {dyn}); do not edit by hand.

Decisions: terrain = Hammond relief class of the whole flight; purity threshold 0.8 (0.7 and 0.9 as further columns); region is a separate column;
open / closed is a column, never a filter.

## Inputs
- Class map: `{MAP}` (Hammond 200 m, Lambert-93, codes 0 low coverage, 1 plains, 2 hills, 3 low mountains, 4 high mountains, 5 outside the DEM; its PARAMETERS.md
  is beside it). Cell of a point as in `analyses/groups/terrain.py`.
- Flights: catalog (`{CATALOG}`) flight_type in open {', '.join(OPEN_TYPES)} or closed {', '.join(CLOSED_TYPES)} ('Marche et Vol*' excluded),
  through `selection.candidates()` of `analyses/motion/decomposition` with the open-only filter replaced by this set (pre-processing ok, logger <= 5 s,
  labelled by the refit), and present in the cleaned fixes (`derived/fixes.parquet`, cleaned.py; a flight with no grid point is `unknown`). {n} rows.
- Sampling: the cleaned fixes interpolated on the 10 s grid (t = k 10 s) inside each segment, taken to Lambert-93 (`common/lambert.py`) and to the cell.
- Group: `{RUN.name}` `membership.parquet`, state G with t_end > t_start.
- Coast: `{LOWLAND_TERRAIN}` through `analyses/motion/lowland/regions.populations`; NA where that table has no flight (it holds the open flights only).

## Columns
- `flight_id` FFVL id (int64); `type` declared catalog type; `closed` bool (triangle, triangle FAI, Aller-Retour, Quadrilatere); `date`; `lat0`, `lon0`
  take-off (frame origin of the cleaned flight, `flights_meta.parquet`).
- `in_fixes` bool: the flight is in the cleaned fixes; False for the flights the cleaning dropped (`flights_meta.drop_reason`: no_segment_survived,
  altitude_range_below_minimum, duration_below_minimum, ...), which have no track: all their counts are NaN and their profiles `unknown`.
- `n0`..`n5` grid points with each code; `length_km` route length (10 s steps inside a segment); NaN when the flight is not in the cleaned fixes.
- `coverage` = (n1+..+n4) / all points; `purity` = share of the dominant of lowland (1+2) / low mountains (3) / high mountains (4) among points 1-4;
  `dominant` that class.
- `profile_80`, `profile_70`, `profile_90`: `dominant` if purity >= 0.8 / 0.7 / 0.9, `mixed` below it, `unknown` if coverage < {MIN_COVERAGE} (or no point). Values: lowland, low mountains,
  high mountains, mixed, unknown.
- `share_alps`, `share_pyrenees` share of the route length (steps at their midpoint) in the Alps / Pyrenees masks (`selection.MASKS`, 1 km cells);
  `region` = alps / pyrenees if that share >= {REGION_SHARE} (the larger), else other.
- `coast` nullable bool (see Inputs); `in_group_run` the flight is in the grouping run; `group_s` seconds in state G; `group` = group_s > 0.

Cache: `chunk_<first row group>.parquet` (one per {CHUNK} row groups of fixes.parquet, resumable), `flights_selected.parquet`, `selection_counts.json`.
Run: {nchunks} chunks, {secs:.0f} s of chunk work{f', {elapsed:.0f} s wall with {workers} workers' if elapsed else ''}, peak RSS of a worker {rss:.0f} MB.
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only", type=int)
    ap.add_argument("--sample", action="store_true", help="write to CACHE/sample instead of CACHE")
    a = ap.parse_args()
    folder = CACHE / "sample" if a.sample else CACHE
    if a.build:
        build(a.workers, folder, a.limit, a.only)
    if a.finalize:
        finalize(folder)
