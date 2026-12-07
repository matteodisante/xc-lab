"""The flights of the decomposition, from small columns of the catalogue only, and the mountain masks.

Stages, each a count: catalogue paragliders; declared open (the pilot declared a distance flight); through the
xc-dynamics pre-processing; logger interval up to MAX_DT_S; labelled by the refit. The pieces are then kept by the
share of their route inside the masks (run_objects.py). The block of a flight is that of groups/twoway.py:
flights joined by an episode of the grouping of the run, or by a site-day, among the declared open flights of the run.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from analyses.motion.lowland import regions

PARA = Path("/Volumes/SSD_DATA/paragliders/ffvl_cfd_igc")
VIEWER = Path("/Volumes/SSD_DATA/xc-viewer-data/paragliders/derived")
TRACKS = VIEWER.parent  # the raw IGC files, read-only, as the labels were made from
REFIT = VIEWER / "segmentation/refit"
RUN = Path("/Volumes/SSD_DISANTE/xc-lab/group-identification/runs/d120_eh500_ez300_th45_g120_q0.1")  # the run of groups/twoway.py
MASKS = Path("/Volumes/SSD_DATA/xc-lab/ridges/bdalti25_valley0.5_xsec6-10_hand20_gap40_prune4_defl135-200_min1000_step5_smooth100_join1000-45-200")
REGIONS = ("alps", "pyrenees")

# One switch for the whole motion pipeline: MOTION_POPULATION=mountain (default, the Alps and Pyrenees of mountain_motion, a piece is kept
# by the share of its route in the masks) or lowland (plain, hill and coast flights of lowland/regions.py, labelled per flight).
MODE = os.environ.get("MOTION_POPULATION", "mountain")
assert MODE in ("mountain", "lowland"), f"MOTION_POPULATION must be mountain or lowland, not {MODE!r}"
CACHE_BASE = {"mountain": Path("/Volumes/SSD_DISANTE/xc-lab/motion"),
              "lowland": Path("/Volumes/SSD_DATA/xc-lab/motion/lowland")}  # why: SSD_DISANTE is full, the lowland caches never go there
TERRAIN = Path("/Volumes/SSD_DATA/xc-lab/motion/lowland/terrain_dem100_dt5/flights.parquet")  # lowland/run_terrain.py

DECLARED_OPEN = {"Dist libre", "Dist 1 pt", "Dist 2 pts", "Dist 3 pts"}  # as groups/openflights.py
MAX_DT_S = 5.0  # why: the refit labels loggers up to 5 s (cubic spline to 1 s)
MIN_MASK = 0.9  # why: the plan keeps a piece with at least 90% of its route in the Alps or the Pyrenees
SITE_M = 3000.0  # why: as groups/blocks.py, takeoffs this close on one day are one site
EARTH_M = 6_371_000.0
DAY_APART_M = 1e8  # days are laid this far apart on the plane, so no site spans two days


def components(n, pairs):
    pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
    return connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)[1]


def merged(*labels):
    """Blocks of flights tied by sharing any of the `labels` (arrays over the flights), as groups/blocks.py."""
    n = len(labels[0])
    pairs = []
    for label in labels:
        _, k = np.unique(label, return_inverse=True)
        first = np.full(k.max() + 1, -1)
        first[k[::-1]] = np.arange(n)[::-1]
        pairs.append(np.column_stack([np.arange(n), first[k]]))
    return components(n, np.concatenate(pairs))


def sites(lat, lon, date):
    """Site of each flight: takeoffs within SITE_M of each other on the same day, chained."""
    lat, lon = np.radians(lat), np.radians(lon)
    day = pd.factorize(np.asarray(date))[0]
    xy = np.column_stack([EARTH_M * lon * np.cos(lat) + DAY_APART_M * day, EARTH_M * lat])
    return components(len(xy), cKDTree(xy).query_pairs(SITE_M, output_type="ndarray"))


def blocks(meta, open_ids):
    """Block of every declared open flight of the run (Series by FFVL flight id)."""
    flights = pd.read_parquet(RUN / "flights.parquet", columns=["discipline", "flight_id", "date", "flight"])
    flights = flights[flights["discipline"] == "para"].astype({"flight_id": np.int64})
    flights = flights[flights["flight_id"].isin(open_ids)].merge(meta[["flight_id", "lat0", "lon0"]], on="flight_id")
    summary = pd.read_parquet(RUN / "flight_summary.parquet", columns=["flight", "block"]).set_index("flight")["block"]
    joined = merged(summary.reindex(flights["flight"]).to_numpy(), sites(flights["lat0"], flights["lon0"], flights["date"]))
    return pd.Series(joined, index=flights["flight_id"].to_numpy())


def candidates():
    """The table of the flights to measure, one row per flight, sorted by id, and the count at each stage.
    Columns: flight_id, pilot, date, sampling_s, shift (NaN where the viewer lacks the flight), block (-1: not in the run),
    row_group (of the refit files), n_labelled (real fixes the refit labelled), path (of the IGC file, under TRACKS)."""
    cat = pd.read_csv(PARA / "catalog/catalog.csv", usecols=["flight_id", "flight_type", "pilot", "date", "local_path"], dtype=str)
    cat = cat.rename(columns={"local_path": "path"})
    cat["flight_id"] = cat["flight_id"].astype(np.int64)
    counts = {"catalogue": len(cat)}
    cat = cat[cat["flight_type"].isin(DECLARED_OPEN)]
    counts["declared open"] = len(cat)
    open_ids = set(cat["flight_id"])
    pre = pd.read_csv(PARA / "derived/preprocessing/airborne/flights.csv",
                      usecols=["flight_id", "gnss_ok", "speed_ok", "airborne_ok", "sampling_ok", "sampling_s"])
    ok = pre["gnss_ok"].astype(bool) & pre["speed_ok"].astype(bool) & pre["airborne_ok"].fillna(False).astype(bool) \
        & pre["sampling_ok"].fillna(False).astype(bool)
    cat = cat.merge(pre.loc[ok, ["flight_id", "sampling_s"]], on="flight_id")
    counts["pre-processed"] = len(cat)
    cat = cat[cat["sampling_s"] <= MAX_DT_S]
    counts[f"logger up to {MAX_DT_S:g} s"] = len(cat)
    pf = pq.ParquetFile(REFIT / "phase_coverage.parquet")
    cov = pd.concat([pf.read_row_group(i, columns=["flight_id", "n_classified_fixes"]).to_pandas().assign(row_group=i)
                     .astype({"flight_id": np.int64}).groupby("flight_id").agg(n_labelled=("n_classified_fixes", "sum"),
                                                                                 row_group=("row_group", "first"))
                     for i in range(pf.metadata.num_row_groups)])
    cat = cat.merge(cov.reset_index(), on="flight_id")
    cat = cat[cat["n_labelled"] > 0]
    counts["labelled by the refit"] = len(cat)
    meta = pq.read_table(VIEWER / "flights_meta.parquet", columns=["flight_id", "ground_phase_start_s", "lat0", "lon0"]).to_pandas()
    meta["flight_id"] = meta["flight_id"].astype(np.int64)
    block = blocks(meta, open_ids)
    cat = cat.merge(meta[["flight_id", "ground_phase_start_s"]].rename(columns={"ground_phase_start_s": "shift"}), on="flight_id", how="left")
    cat["block"] = cat["flight_id"].map(block).fillna(-1).astype(np.int64)
    cat["pilot"] = cat["pilot"].where(cat["pilot"].notna() & (cat["pilot"].str.strip() != ""), "flight " + cat["flight_id"].astype(str))
    cat["date"] = cat["date"].fillna("")
    counts["in the grouping run"] = int((cat["block"] >= 0).sum())
    return cat.sort_values("flight_id").reset_index(drop=True), counts


def load_masks():
    """{region: (mask on 1 km cells, west edge, north edge, cell)} in Lambert-93."""
    out = {}
    for r in REGIONS:
        z = np.load(MASKS / f"mask_{r}.npz")
        out[r] = (z["mask"].astype(bool), float(z["left"]), float(z["top"]), float(z["cell"]))
    return out


def route_share(masks, route):
    """Share of the length of the polyline `route` (N, 2) whose steps, taken at their midpoints, lie in each mask."""
    d = np.diff(route, axis=0)
    w = np.hypot(d[:, 0], d[:, 1])
    mid = route[:-1] + d / 2
    share = {}
    for r, (m, left, top, cell) in masks.items():
        j, i = np.floor((mid[:, 0] - left) / cell).astype(int), np.floor((top - mid[:, 1]) / cell).astype(int)
        ok = (i >= 0) & (i < m.shape[0]) & (j >= 0) & (j < m.shape[1])
        inside = np.zeros(len(mid), bool)
        inside[ok] = m[i[ok], j[ok]]
        share[r] = float((w * inside).sum() / w.sum())
    return share


def cache_root(part):
    """The folder of the caches of a part (decomposition, durations, model, group) in the current mode."""
    return CACHE_BASE[MODE] / part


def cache_name(name):
    """The cache name of a runner in the current mode: the mask90 of the mountain names becomes lowland90."""
    return name.replace("mask90", "lowland90") if MODE == "lowland" else name


def selected():
    """The flights the runners measure: `candidates()` in mountain mode; in lowland mode only those with a label of regions.assign
    (not none), in a column `label` ('<population>/<region>'), so a run touches the lowland flights and not all of them."""
    table, counts = candidates()
    if MODE == "mountain":
        return table, counts
    f = pd.read_parquet(TERRAIN)
    label = pd.Series(regions.assign(f).to_numpy(), index=f["flight_id"].to_numpy())
    table["label"] = table["flight_id"].map(label)
    table = table[table["label"].notna() & (table["label"] != regions.NONE)].reset_index(drop=True)
    counts["lowland label"] = len(table)
    return table, counts


def piece_label(masks, route, flight_label=None):
    """(label of a piece or None to drop it, share in each mask), the label going in the `range` column of the caches.
    mountain: the range with the larger mask share of the route, if at least MIN_MASK. lowland: the label of its flight
    ('<population>/<region>', `flight_label`), every piece of a labelled flight is kept (the 90% rule is per flight, in the label)."""
    share = route_share(masks, route)
    if MODE == "lowland":
        return (None if flight_label in (None, regions.NONE) else flight_label), share
    best = max(share, key=share.get)
    return (best if share[best] >= MIN_MASK else None), share


def describe():
    """One line for PARAMETERS.md: the mode and its selection rule."""
    if MODE == "mountain":
        return f"mountain: a piece is kept with at least {MIN_MASK:.0%} of its route in the Alps or Pyrenees mask; `range` is alps or pyrenees"
    return (f"lowland: every piece of a flight with a label of `lowland/regions.assign` on `{TERRAIN}` (plain, hill, coast; the 90% rule on the terrain "
            "is per flight); `range` is the label `<population>/<region>`")


def in_subset(labels, subset):
    """Boolean array: the labels equal to `subset` or under it ('plain' holds 'plain/Normandy'); everything when `subset` is empty."""
    labels = np.asarray(labels).astype(str)
    if not subset:
        return np.ones(len(labels), bool)
    return (labels == subset) | np.char.startswith(labels, subset + "/")


def subset_arg(argv=None):
    """The value of --subset on the command line, or None (for modules that read it at import, as group/load.py)."""
    argv = sys.argv if argv is None else argv
    for i, a in enumerate(argv):
        if a == "--subset" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--subset="):
            return a.split("=", 1)[1]
    return None


def out_dir(base, subset=None, sample=False):
    """The output folder under `base` (the part's out/): mountain without subset is today's `full` (`sample` for a trial); otherwise
    `<mode>/<subset with / replaced by _>` (`all` without subset), with `_sample` after it for a trial."""
    if MODE == "mountain" and not subset:
        return Path(base) / ("sample" if sample else "full")
    return Path(base) / MODE / ((subset.replace("/", "_") if subset else "all") + ("_sample" if sample else ""))


def piece_ranges(folder):
    """DataFrame flight_id, piece, range of the pieces of a decomposition cache folder, to give a label to a table that lost it."""
    parts = []
    for f in sorted(Path(folder).glob("chunk_*.npz")):
        with np.load(f) as z:
            parts.append(pd.DataFrame({k: z[k] for k in ("flight_id", "piece", "range")}))
    return pd.concat(parts, ignore_index=True)
