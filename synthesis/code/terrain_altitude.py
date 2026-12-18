"""Terrain label from the mean ground altitude of a 10 km cell, against the Hammond label of terrain.py.

Map: the IGN 25 m DEM averaged on a grid of 10 km cells aligned on multiples of 10 km in Lambert-93 (value of a cell = mean of the valid 25 m cells inside it;
NoData and sea are excluded, sea = a 200 m block whose 64 cells are all exactly 0 m, as in analyses/groups/terrain.py). A cell with fewer than half of its
400 x 400 DEM cells valid is outside. Written once to /Volumes/SSD_DATA/xc-lab/terrain/mean_alt_10km/ (SSD_DISANTE is full).
Class of a point = class of the cell under it, by the mean altitude z: 1 plains z < 300 m, 2 hills z < 800, 3 low mountains z < 1500, 4 high mountains.
Code 5 = outside the DEM, as in terrain.py, so that terrain.point_codes and terrain.label_from_counts are used unchanged.

Label of a flight: the same points as terrain.py (a point every 10 s inside the segments of the cleaned fixes), the same rules (coverage < 0.5 -> unknown,
lowland = plains + hills, purity >= 0.8 -> class, else mixed). Also the 4-class winner (plains / hills apart) for information.

Population: flights of the Hammond cache with status 1 and sampling_s == 1. Only the counts of the point codes of each flight are stored.
Run    common/memguard.sh 5 uv run python -m synthesis.code.terrain_altitude --workers 8 [--limit N]     (--limit: only the first N chunks, to measure)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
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

from synthesis.code import pieces, terrain

DEM = Path("/Volumes/SSD_DISANTE/IGN_France_Elevation_25m/mainland_france")
BASE = Path("/Volumes/SSD_DATA/xc-lab")  # SSD_DISANTE has no free space: the new files go here, with the layout asked for
MAP = BASE / "terrain/mean_alt_10km/mean_alt_10km.npz"
CACHE = BASE / "synthesis/terrain_altitude"  # chunks of counts, then flights.parquet
RESULT = BASE / "synthesis/results/terrain_altitude.json"
HAMMOND = pieces.CACHE
CELL_M, BLOCK, SRC_M, TILE_KM = 10_000, 8, 25, 25
NODATA = -99999.0
BOUNDS = [300.0, 800.0, 1500.0]  # plains < 300 <= hills < 800 <= low mountains < 1500 <= high mountains
NAMES4 = {1: "plains", 2: "hills", 3: "low mountains", 4: "high mountains"}
SAMPLING_S = 1.0


# --- the map
def tile_files():
    """{(x_km, y_km): paths, latest edition first} of the GeoTIFF tiles named by their top-left cell centre (copy of analyses/groups/terrain.py)."""
    index = pd.read_csv(DEM / "geotiff_index.csv", usecols=["geotiff", "edition_date"])
    xy = index["geotiff"].str.extract(r"FXX_(\d+)_(\d+)_").astype(int)
    index["x"], index["y"] = xy[0], xy[1]
    index = index.sort_values("edition_date", ascending=False, kind="stable")
    return {k: [DEM / p for p in g["geotiff"]] for k, g in index.groupby(["x", "y"])}


def read_tile(paths, x_km, y_km):
    """One tile at 25 m as float32 with NaN for NoData; where the latest edition has none, the next one fills it."""
    import rasterio

    z = None
    for path in paths:
        with rasterio.open(path) as src:
            a = src.read(1).astype(np.float32)
        a[a == NODATA] = np.nan
        z = a if z is None else np.where(np.isnan(z), a, z)
    return z


def to_blocks(z, ix_left, iy_top):
    """Sums and counts of valid 25 m cells in the 8 x 8 blocks (200 m) that hold the cell centres of the tile z; returns the first block column,
    the first block row (rows go south), the sums and the counts (copy of analyses/groups/terrain.py)."""
    h, w = z.shape
    bx0, by_top = ix_left // BLOCK, iy_top // BLOCK
    by_bot = (iy_top - h + 1) // BLOCK
    nbx = (ix_left + w - 1) // BLOCK - bx0 + 1
    nby = by_top - by_bot + 1
    full = np.full((nby * BLOCK, nbx * BLOCK), np.nan, np.float64)
    top, left = (by_top + 1) * BLOCK - 1 - iy_top, ix_left - bx0 * BLOCK
    full[top:top + h, left:left + w] = z
    cells = full.reshape(nby, BLOCK, nbx, BLOCK)
    ok = np.isfinite(cells)
    return bx0, by_top, np.where(ok, cells, 0.0).sum(axis=(1, 3)), ok.sum(axis=(1, 3))


def build_map():
    """Sums and counts of the DEM on 200 m blocks, sea blocks removed, then added into 10 km cells aligned on multiples of 10 km."""
    tiles = tile_files()
    per = TILE_KM * 1000 // SRC_M
    xs, ys = np.array([k[0] for k in tiles]), np.array([k[1] for k in tiles])
    bx_min, bx_max = xs.min() * 1000 // SRC_M // BLOCK, (xs.max() * 1000 // SRC_M + per - 1) // BLOCK
    by_top, by_bot = ys.max() * 1000 // SRC_M // BLOCK, (ys.min() * 1000 // SRC_M - per + 1) // BLOCK
    # the block grid is padded so that its corner is a multiple of 10 km and its size a whole number of cells
    n_per = CELL_M // (BLOCK * SRC_M)  # 200 m blocks per 10 km cell side = 50
    bx_start = (bx_min // n_per) * n_per  # first block column (multiple of 50)
    by_start = -(-(by_top + 1) // n_per) * n_per  # one past the top block row, a multiple of 50
    nbx = -(-(bx_max + 1 - bx_start) // n_per) * n_per
    nby = -(-(by_start - by_bot) // n_per) * n_per
    sums, counts = np.zeros((nby, nbx)), np.zeros((nby, nbx), np.int64)
    for n, ((x, y), paths) in enumerate(sorted(tiles.items())):
        bx0, by0, s, c = to_blocks(read_tile(paths, x, y), x * 1000 // SRC_M, y * 1000 // SRC_M)
        r, q = by_start - 1 - by0, bx0 - bx_start
        sums[r:r + s.shape[0], q:q + s.shape[1]] += s
        counts[r:r + s.shape[0], q:q + s.shape[1]] += c
        if n % 200 == 0:
            print(f"tile {n}/{len(tiles)}", flush=True)
    sea = (counts == BLOCK * BLOCK) & (sums == 0)  # IGN delivers some sea as 0 m
    sums[sea], counts[sea] = 0.0, 0
    ncell, mcell = nby // n_per, nbx // n_per
    cell_sum = sums.reshape(ncell, n_per, mcell, n_per).sum(axis=(1, 3))
    cell_count = counts.reshape(ncell, n_per, mcell, n_per).sum(axis=(1, 3))
    share = cell_count / (CELL_M // SRC_M) ** 2  # share of the 400 x 400 DEM cells that are valid
    valid = share >= 0.5
    mean = np.where(valid, cell_sum / np.maximum(cell_count, 1), np.nan)
    cls = np.zeros(mean.shape, np.uint8)
    cls[valid] = 1 + np.searchsorted(BOUNDS, mean[valid], side="right")  # z < 300 -> 1, 300 <= z < 800 -> 2, ...
    x0, y0 = bx_start * BLOCK * SRC_M, by_start * BLOCK * SRC_M
    np.savez_compressed(MAP, cls=cls, valid=valid, mean=mean.astype(np.float32), valid_share=share.astype(np.float32), x0=x0, y0=y0, cell=CELL_M)
    MAP.with_name("PARAMETERS.md").write_text(
        f"# Mean ground altitude on 10 km cells (synthesis/code/terrain_altitude.py, {time.strftime('%Y-%m-%d')})\n\n"
        f"- Source: IGN BD ALTI v2, 25 m, mainland France and Corsica (EPSG:2154), tiles of `{DEM}`; a tile delivered by several departments is merged "
        f"(latest edition first, NoData filled from the others).\n"
        f"- Grid: cells of 10 km aligned on multiples of 10 km in Lambert-93. Value of a cell = mean of the valid 25 m cells inside it. NoData and sea excluded "
        f"(sea = a 200 m block of 64 cells all exactly 0 m, as in analyses/groups/terrain.py). A cell with fewer than half of its 400 x 400 cells valid is outside "
        f"(`valid` false).\n"
        f"- Classes (`cls`): 1 plains z < 300 m, 2 hills 300 <= z < 800, 3 low mountains 800 <= z < 1500, 4 high mountains z >= 1500; 0 outside.\n"
        f"- File `mean_alt_10km.npz`: cls uint8, valid bool, mean float32 (m), valid_share float32, x0 and y0 = Lambert-93 coordinates of the top-left corner, "
        f"cell = 10000; row r, column c is the square [x0 + c cell, x0 + (c + 1) cell] x [y0 - (r + 1) cell, y0 - r cell] (same convention as hammond_200m.npz).\n"
        f"- Grid {ncell} x {mcell} cells, {int(valid.sum())} valid; cells per class: "
        + ", ".join(f"{NAMES4[k]} {int((cls == k).sum())}" for k in NAMES4) + ".\n")
    return int(valid.sum())


# --- the flights
def measure_chunk(job):
    """Counts of the point codes 0-5 of the flights of one chunk; writes the chunk file."""
    name, rows, folder = job
    start = time.time()
    alt_map = terrain.load_map(MAP)
    ids, counts, status = [], [], []
    for r in rows.itertuples():
        c, s = np.zeros(6, np.int32), 1
        try:
            fixes = pieces.cleaned_fixes(pieces.TRACKS / r.local_path)
            if fixes is None:
                s = 0
            else:
                t, xy, segment = fixes
                x, y = terrain.grid_positions(t, xy, segment)
                c = np.bincount(terrain.point_codes(alt_map, x, y), minlength=6).astype(np.int32)
        except Exception as e:
            s = 2
            print(f"flight {r.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        ids.append(r.flight_id), counts.append(c), status.append(s)
    tmp = folder / (name + ".tmp.npz")
    np.savez(tmp, f_id=np.array(ids, np.int64), f_codes=np.array(counts, np.int32).reshape(-1, 6), f_status=np.array(status, np.int8))
    tmp.rename(folder / name)
    return name, len(rows), time.time() - start, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def hammond_chunks():
    """The Hammond cache as a table with one row per flight (flight_id, terrain, rho, status, chunk) and the set of flights that have pieces."""
    tables, with_pieces = [], []
    for f in sorted(HAMMOND.glob("chunk_*.npz")):
        z = np.load(f)
        tables.append(pd.DataFrame({"flight_id": z["f_id"], "hammond": z["f_terrain"], "rho": z["f_rho"], "status": z["f_status"], "chunk": f.name}))
        with_pieces.append(np.unique(z["p_id"]))
    flights = pd.concat(tables, ignore_index=True)
    flights["has_pieces"] = flights["flight_id"].isin(np.concatenate(with_pieces))
    return flights


# --- labels from the counts
def label_four(counts):
    """Label of the 4-class winner (plains, hills, low mountains, high mountains): coverage < 0.5 -> unknown, purity >= 0.8 -> class, else mixed."""
    total, known = counts.sum(), counts[1:5].sum()
    if known == 0 or known / total < terrain.MIN_COVERAGE:
        return "unknown", 0.0
    purity = counts[1:5].max() / known
    return (NAMES4[1 + int(counts[1:5].argmax())] if purity >= terrain.MIN_PURITY else "mixed"), float(purity)


def flight_table(flights):
    """Per-flight table: Hammond label, rho, pieces, counts of the codes 0-5, coverage, purity and label of the 3 classes, purity and label of the 4 classes."""
    out = []
    for f in sorted(CACHE.glob("chunk_*.npz")):
        z = np.load(f)
        out.append(pd.DataFrame({"flight_id": z["f_id"], "alt_status": z["f_status"], **{f"n{k}": z["f_codes"][:, k] for k in range(6)}}))
    t = pd.concat(out, ignore_index=True).merge(flights.drop(columns="chunk"), on="flight_id", how="left")
    counts = t[[f"n{k}" for k in range(6)]].to_numpy()
    three = [terrain.label_from_counts(c) for c in counts]
    four = [label_four(c) for c in counts]
    t["alt_coverage"], t["alt_purity"], t["altitude"] = [x[0] for x in three], [x[1] for x in three], [x[2] for x in three]
    t["alt_purity4"], t["altitude4"] = [x[1] for x in four], [x[0] for x in four]
    return t


def crosstab(t):
    return pd.crosstab(t["hammond"], t["altitude"]).reindex(index=terrain.LABELS, columns=terrain.LABELS, fill_value=0)


def share_same(tab):
    return float(np.trace(tab.to_numpy()) / tab.to_numpy().sum())


def summarise(t):
    """The three summaries asked for, as a dict."""
    short = {"lowland": "LL", "low mountains": "LM", "high mountains": "HM"}
    t = t[t["alt_status"] == 1]
    tab_all = crosstab(t)
    opened = t[t["rho"] > pieces.RHO_OPEN]
    kept = opened[opened["has_pieces"]]  # the flights of the MSD
    tab_kept = crosstab(kept)
    enter = opened[~opened["has_pieces"] & opened["altitude"].isin(terrain.CLASSES)]
    new_open = {short[c]: {"with_pieces": int((kept["altitude"] == c).sum()), "from_hammond_lowland_mountain_without_pieces": int(((enter["altitude"] == c) & enter["hammond"].isin(terrain.CLASSES)).sum()),
                           "would_enter_from_mixed_unknown": int(((enter["altitude"] == c) & ~enter["hammond"].isin(terrain.CLASSES)).sum())} for c in terrain.CLASSES}
    return {
        "flights": len(t), "flights_status_not_1": int((~(t["alt_status"] == 1)).sum()),
        "all_flights": {"table_hammond_rows_altitude_columns": tab_all.to_dict(orient="index"), "share_same_label": share_same(tab_all),
                        "per_label_hammond": t["hammond"].value_counts().reindex(terrain.LABELS, fill_value=0).to_dict(),
                        "per_label_altitude": t["altitude"].value_counts().reindex(terrain.LABELS, fill_value=0).to_dict(),
                        "per_label_altitude_4_classes": t["altitude4"].value_counts().reindex(list(NAMES4.values()) + ["mixed", "unknown"], fill_value=0).to_dict(),
                        "share_of_points_outside_the_DEM": float(t["n5"].sum() / t[[f"n{k}" for k in range(6)]].to_numpy().sum()),
                        "flights_with_no_point_in_a_class": int((t["alt_coverage"] == 0).sum())},
        "open_flights_with_pieces": {"flights": len(kept), "table_hammond_rows_altitude_columns": tab_kept.to_dict(orient="index"), "share_same_label": share_same(tab_kept),
                                     "keep_class": {short[c]: {"flights": int(tab_kept.loc[c].sum()), "kept": int(tab_kept.loc[c, c]), "share_kept": float(tab_kept.loc[c, c] / tab_kept.loc[c].sum())} for c in terrain.CLASSES},
                                     "altitude_label_of_these": kept["altitude"].value_counts().reindex(terrain.LABELS, fill_value=0).to_dict()},
        "open_flights_all": {"flights": len(opened), "table_hammond_rows_altitude_columns": crosstab(opened).to_dict(orient="index")},
        "new_open_counts": new_open,
        "old_open_counts_with_pieces": {short[c]: int((kept["hammond"] == c).sum()) for c in terrain.CLASSES},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="only the first N chunks")
    a = ap.parse_args()
    t0 = time.time()
    MAP.parent.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    if not MAP.exists():
        print(f"map: {build_map()} valid 10 km cells, {(time.time() - t0) / 60:.1f} min", flush=True)
    flights = hammond_chunks()
    cat = pieces.select()[0][["flight_id", "local_path", "sampling_s"]]
    chosen = flights[flights["status"] == 1].merge(cat, on="flight_id")
    chosen = chosen[chosen["sampling_s"] == SAMPLING_S]
    print(f"{len(chosen)} flights at 1 Hz with status 1", flush=True)
    jobs = [(name, g[["flight_id", "local_path"]], CACHE) for name, g in chosen.groupby("chunk", sort=True)]
    todo = [j for j in jobs if not (CACHE / j[0]).exists()]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(jobs)} chunks, {len(todo)} to do", flush=True)
    with Pool(a.workers) as pool:
        for k, (name, n, sec, rss) in enumerate(pool.imap_unordered(measure_chunk, todo), 1):
            print(f"{name}: {n} flights, {sec:.0f} s, peak {rss:.0f} MB; {k}/{len(todo)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    if len(list(CACHE.glob("chunk_*.npz"))) < len(jobs):
        print("not all chunks done: no summary yet", flush=True)
        return
    t = flight_table(flights)
    t.to_parquet(CACHE / "flights.parquet", index=False)
    (CACHE / "PARAMETERS.md").write_text(
        f"# Terrain label from the mean altitude of 10 km cells (synthesis/code/terrain_altitude.py, {time.strftime('%Y-%m-%d')})\n\n"
        f"- map: {MAP} (see PARAMETERS.md there); classes plains < 300 m, hills < 800, low mountains < 1500, high mountains.\n"
        f"- flights: Hammond cache (pieces_dep3km_hammond200_p80) with f_status 1 and sampling_s == 1; same cleaned fixes and same points (every 10 s) as terrain.py.\n"
        f"- chunk_*.npz: f_id, f_codes (counts of the point codes 0-5; 5 = outside the DEM), f_status (1 read, 0 dropped by the pre-processing, 2 error).\n"
        f"- flights.parquet: per flight hammond label, rho, has_pieces (Hammond cache), counts n0-n5, alt_coverage, alt_purity, altitude (label of 3 classes: coverage >= 0.5, "
        f"lowland = plains + hills, purity >= 0.8 else mixed), alt_purity4 and altitude4 (plains / hills apart).\n")
    result = summarise(t)
    result["runtime_min"] = (time.time() - t0) / 60
    RESULT.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items()}, indent=1))


if __name__ == "__main__":
    main()
