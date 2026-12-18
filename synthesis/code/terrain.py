"""Terrain label of a flight, from its cleaned fixes and the Hammond class map (same rules as common/populations.py).

Input map: the Hammond class map on a 200 m grid (Lambert-93), built once by analyses/groups/terrain.py and used here as an input, like the DEM:
the IGN 25 m DEM is averaged on 200 m blocks, the slope is taken on that grid, and in a 49 x 49 cell window around each cell the relief (max - min)
and the share of gentle cells (slope < 0.08) give the class. Codes of a point: 0 low coverage, 1 plains (relief < 91 m, mostly gentle), 2 hills
(relief < 305 m), 3 low mountains (relief < 915 m), 4 high mountains, 5 outside the DEM.

Label of a flight:
 1. one point every GRID_S seconds inside the segments of the cleaned fixes (t = 0, 10, 20 ... s), the code of the map cell under each point;
 2. coverage = share of the points with a code 1-4; coverage < MIN_COVERAGE -> unknown;
 3. among the points 1-4: lowland = plains + hills, low mountains = code 3, high mountains = code 4; purity = share of the largest of the three;
 4. purity >= MIN_PURITY -> that class, otherwise mixed.
The five labels: lowland, low mountains, high mountains, mixed, unknown.

Run   common/memguard.sh 2 uv run python -m synthesis.code.terrain    (compares the labels of the cache with the old table: RESULTS/terrain_check.json)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

MAP = Path("/Volumes/SSD_DISANTE/xc-lab/terrain/hammond_200m/hammond_200m.npz")
OLD_LABELS = Path("/Volumes/SSD_DATA/xc-lab/populations/hammond200_purity/populations.parquet")  # only for the check
GRID_S = 10.0
MIN_COVERAGE = 0.5
MIN_PURITY = 0.8
OUTSIDE = 5  # code of a point outside the DEM
CLASSES = ["lowland", "low mountains", "high mountains"]
LABELS = CLASSES + ["mixed", "unknown"]


def load_map(path=MAP):
    """The class map: cls (code of each cell), valid (cell inside the DEM), and the corner x0, y0 and the size of a cell, in Lambert-93 metres."""
    m = np.load(path)
    return {"cls": m["cls"], "valid": m["valid"], "x0": float(m["x0"]), "y0": float(m["y0"]), "cell": float(m["cell"])}


def point_codes(terrain, x, y):
    """Code (0 to 5) of the map cell under each position (x, y) in Lambert-93. The map starts at the top-left corner (x0, y0) and rows go south."""
    col = np.floor((x - terrain["x0"]) / terrain["cell"]).astype(int)
    row = np.floor((terrain["y0"] - y) / terrain["cell"]).astype(int)
    n_rows, n_cols = terrain["cls"].shape
    inside = (row >= 0) & (row < n_rows) & (col >= 0) & (col < n_cols)  # the point is on the map
    row, col = row[inside], col[inside]
    codes = np.full(len(x), OUTSIDE)
    codes[inside] = np.where(terrain["valid"][row, col], terrain["cls"][row, col], OUTSIDE)  # a cell outside the DEM is code 5
    return codes


def grid_positions(t, xy, segment):
    """Positions every GRID_S seconds (t = 0, 10, 20 ... s), only inside segments (never across a gap between two segments)."""
    xs, ys = [], []
    for seg in np.unique(segment):
        ts, pos = t[segment == seg], xy[segment == seg]
        first = int(np.ceil(ts[0] / GRID_S - 1e-9))
        last = int(np.floor(ts[-1] / GRID_S + 1e-9))
        grid = np.arange(first, last + 1) * GRID_S
        xs.append(np.interp(grid, ts, pos[:, 0]))
        ys.append(np.interp(grid, ts, pos[:, 1]))
    return np.concatenate(xs), np.concatenate(ys)


def label_from_counts(counts):
    """(coverage, purity, label) from the number of grid points with each code 0 to 5."""
    total = counts.sum()
    known = counts[1:5].sum()  # points with a class
    coverage = known / total if total > 0 else 0.0
    if known == 0:
        return float(coverage), 0.0, "unknown"
    three = np.array([counts[1] + counts[2], counts[3], counts[4]])  # plains + hills, low mountains, high mountains
    purity = three.max() / known
    if coverage < MIN_COVERAGE:
        label = "unknown"
    elif purity >= MIN_PURITY:
        label = CLASSES[int(three.argmax())]
    else:
        label = "mixed"
    return float(coverage), float(purity), label


def flight_terrain(terrain, t, xy, segment):
    """Terrain of one flight: the counts of the codes 0-5, coverage, purity and label."""
    x, y = grid_positions(t, xy, segment)
    counts = np.bincount(point_codes(terrain, x, y), minlength=6)
    coverage, purity, label = label_from_counts(counts)
    return {"counts": counts, "coverage": coverage, "purity": purity, "label": label}


def check_against_old(folder, out_path):
    """Table of the new label (rows) against the old profile_80 of populations.parquet (columns), on the flights in both; flights per label."""
    flights = []
    for f in sorted(folder.glob("chunk_*.npz")):
        z = np.load(f)
        flights.append(pd.DataFrame({"flight_id": z["f_id"], "new": z["f_terrain"], "status": z["f_status"]}))
    new = pd.concat(flights, ignore_index=True)
    old = pd.read_parquet(OLD_LABELS, columns=["flight_id", "profile_80", "in_fixes"]).rename(columns={"profile_80": "old"})
    both = new[new["status"] == 1].merge(old, on="flight_id")  # flights in both tables, read by the new run
    table = pd.crosstab(both["new"], both["old"]).reindex(index=LABELS, columns=LABELS, fill_value=0)
    had_fixes = both[both["in_fixes"]]  # the old table has no track (label unknown) for the other flights
    result = {"flights_new": len(new), "flights_read": int((new["status"] == 1).sum()), "flights_in_both": len(both),
              "share_on_diagonal": float(np.trace(table.to_numpy()) / table.to_numpy().sum()),
              "flights_old_had_fixes": len(had_fixes), "share_equal_where_old_had_fixes": float((had_fixes["new"] == had_fixes["old"]).mean()),
              "per_label_new": new[new["status"] == 1]["new"].value_counts().reindex(LABELS, fill_value=0).to_dict(),
              "per_label_old": old["old"].value_counts().reindex(LABELS, fill_value=0).to_dict(),
              "new_rows_old_columns": table.to_dict(orient="index")}
    out_path.write_text(json.dumps(result, indent=1))
    return result, table


def main():
    from synthesis.code.pieces import RESULTS, cache_folder

    result, table = check_against_old(cache_folder(), RESULTS / "terrain_check.json")
    print(table.to_string())
    print({k: v for k, v in result.items() if k != "new_rows_old_columns"})


if __name__ == "__main__":
    main()
