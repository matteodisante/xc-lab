"""The crest paths of a whole range: the main-branch decomposition of the selected divide network, and the same decomposition of the
whole network as a diagnostic.

    common/memguard.sh 3 uv run python -m analyses.motion.crests.run_paths paths <alps|pyrenees>
    common/memguard.sh 3 uv run python -m analyses.motion.crests.run_paths whole <alps|pyrenees>

paths: the segments of run_divides.py with d_d and HR above the minima (crest_paths.select), their main-branch paths
(crest_paths.decompose), smoothed and resampled, those of at least MIN_PATH_M kept; writes paths_<region>.npz, paths_<region>.json and PARAMETERS.md into
`crest_paths.paths_folder()`: xy float32 offsets from `origin` (Lambert-93 = xy + origin), off, per path length (m), opening, edge (a
side flagged by run_divides), mask (share of the path in the mountain area), nodata_km (distance to the nearest 1 km cell without
data). The JSON holds the length distribution and the score against the OSM crests of the whole range (natural=ridge,
natural=arete; `divides_osm.score`, on the vertices every 25 m): the share of OSM crests of at least MIN_CREST_M in exactly one path,
recall and precision.
whole: the same decomposition of every segment, no selection: the lengths and the score, in whole_<region>.json of the same folder.
"""

import argparse
import json
import resource
import time

import numpy as np
from scipy import ndimage as ndi

from analyses.motion.crests import crest_paths as cp
from analyses.motion.crests import divides, divides_osm, geo, ridges

OVER_KM = (32, 50, 100)  # why: 32 km as the earlier ridges result; 50 and 100 km the lengths of the flights that Q7 puts on a path
QUANTILES = (10, 25, 50, 75, 90, 99)
DATA_MIN = 0.5  # a 1 km cell has data when this share of its DEM cells has
MASK_MIN = 0.5  # a path belongs to the mountain area if this share of it lies inside; why: as build.MASK_SHARE


def load(region):
    """The arrays of divides_<region>.npz."""
    return dict(np.load(divides.network_folder() / f"divides_{region}.npz"))


def osm_in_data(region):
    """The OSM crest points of the range (divides_osm.osm_crests) at least 1 km from a cell without data: where the DEM ends,
    a crest is not ours to find. Returns the points and the crest of each."""
    box = divides_osm.boxes()[region][1]
    osm, crest = divides_osm.osm_crests(region, box)
    m = np.load(divides.network_folder() / f"mask_{region}.npz")
    full = ndi.minimum_filter(m["data"].astype(float), size=3, mode="constant", cval=0.0) == 1.0
    col, row = ((osm[:, 0] - m["left"]) // 1000).astype(int), ((m["top"] - osm[:, 1]) // 1000).astype(int)
    ok = (row >= 0) & (row < full.shape[0]) & (col >= 0) & (col < full.shape[1])
    ok[ok] = full[row[ok], col[ok]]
    return osm[ok], crest[ok]


def distribution(km):
    """The lengths (km) of the paths: count, total, longest, percentiles and the counts above OVER_KM."""
    return dict(paths=len(km), km=float(km.sum()), km_max=float(km.max()), km_quantiles={str(q): float(np.percentile(km, q)) for q in QUANTILES},
                over_km={str(k): int((km >= k).sum()) for k in OVER_KM})


def osm_score(dec, osm, crest):
    """Score of the vertices of the paths of `dec` against the OSM crests, as in the sweep of the strokes."""
    label = np.repeat(np.arange(len(dec.offsets) - 1, dtype=np.int32), np.diff(dec.offsets))
    return divides_osm.score(dec.xy[dec.vertices], label, ridges.CELL, osm, crest)


def decomposition(dec):
    return dict(chains=dec.chains, cycle_chains=dec.cycle_chains, loops=dec.loops, paths_before_split=dec.paths_before_split, splits=dec.splits)


def write_parameters(folder):
    (folder / "PARAMETERS.md").write_text(f"""# Crest paths of the whole ranges, {folder.name}

Code: `xc-lab/analyses/motion/crests/` (`crest_paths.py`, `run_paths.py`). Input: the divide network of the whole range
`{divides.network_folder().name}` (`run_divides.py`).

| Parameter | Value |
|---|---|
| selection of segments | d_d at least {cp.DD_MIN_M:g} m and HR at least {cp.HR_MIN_M:g} m |
| paths | main branch: in each tree of the selected segments the longest path, then every branch hanging off a path follows the child of greatest height; cycles cut at their shortest chain |
| split at a turn | a path is split where it turns by more than {cp.TURN_DEG:g} deg over {cp.DIRECTION_M:g} m |
| shortest path kept | {cp.MIN_PATH_M:g} m, after the smoothing: shorter pieces are joins between trunks, not crests |
| smoothing spline | penalty (SMOOTH_M / 2 pi)^4 with SMOOTH_M = {cp.SMOOTH_M:g} m, see `crest_paths.py` |
| resampling | every {cp.STEP_M:g} m of arc length |
| mountain area | `mask` is the share of the points of a path inside the UNEP-WCMC area of `mask_<region>.npz` of the network folder; no path is dropped |

Files, per region: `paths_<region>.npz` (`xy` float32 offsets from `origin`, Lambert-93 = xy + origin; `off` offsets of the
paths in `xy`; per path `length` m, `opening`, `edge` bool, `mask` share, `nodata_km`), `paths_<region>.json` (the counts, the length
distribution and the OSM score of the run), `whole_<region>.json` (the diagnostic on the whole network).
""")


def build(region):
    t0 = time.time()
    d = load(region)
    keep = cp.select(d["dd"], d["hr"])[d["seg"]]
    dec = cp.decompose(d["e"][keep], int(d["w"]), float(d["x0"]), float(d["y0"]))
    flag = np.zeros(len(dec.nodes), bool)
    flag[dec.inv[d["edge"][keep]].ravel()] = True
    edge = np.maximum.reduceat(flag[dec.vertices], dec.offsets[:-1])
    all_paths = cp.smooth(dec)
    L_all = np.array([cp.length(p) for p in all_paths])
    long = L_all >= cp.MIN_PATH_M  # the paths kept
    paths, edge = [p for p, k in zip(all_paths, long) if k], edge[long]
    dec.vertices = np.concatenate([dec.vertices[a:b] for a, b, k in zip(dec.offsets[:-1], dec.offsets[1:], long) if k])
    dec.offsets = np.r_[0, np.cumsum(np.diff(dec.offsets)[long])]
    osm, crest = osm_in_data(region)
    score = osm_score(dec, osm, crest)
    m = np.load(divides.network_folder() / f"mask_{region}.npz")
    pts = np.concatenate(paths)
    row = np.clip(((m["top"] - pts[:, 1]) // 1000).astype(int), 0, m["mask"].shape[0] - 1)
    col = np.clip(((pts[:, 0] - m["left"]) // 1000).astype(int), 0, m["mask"].shape[1] - 1)
    inside = m["mask"][row, col]
    has_data = np.pad(m["data"].astype(float) >= DATA_MIN, 1)  # the border of the grid counts as no data
    dist = ndi.distance_transform_edt(has_data)[1:-1, 1:-1]  # km from a 1 km cell to the nearest one without data
    off = np.r_[0, np.cumsum([len(p) for p in paths])]
    L = L_all[long]
    out = dict(origin=np.floor(pts.min(0)), off=off, length=L, opening=np.array([cp.opening(p) for p in paths]), edge=edge,
               mask=np.array([inside[a:b].mean() for a, b in zip(off[:-1], off[1:])]), nodata_km=np.minimum.reduceat(dist[row, col], off[:-1]))
    folder = cp.paths_folder()
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"paths_{region}.npz", xy=(pts - out["origin"]).astype(np.float32), **out)
    km = L / 1e3
    long_osm = [c for c in np.unique(crest) if (crest == c).sum() * divides_osm.OSM_STEP_M >= divides_osm.MIN_CREST_M]
    res = dict(**distribution(km), **decomposition(dec), paths_before_min=len(L_all), km_before_min=float(L_all.sum() / 1e3), osm=score,
               osm_points_km=len(osm) * divides_osm.OSM_STEP_M / 1e3, osm_crests=len(np.unique(crest)), osm_crests_long=len(long_osm),
               opening_median=float(np.median(out["opening"])), edge_paths=int(edge.sum()), edge_path_share=float(edge.mean()),
               edge_km_share=float(km[edge].sum() / km.sum()), nodata_within_1km=float((out["nodata_km"] <= 1).mean()),
               nodata_within_5km=float((out["nodata_km"] <= 5).mean()), mask_paths=int((out["mask"] >= MASK_MIN).sum()),
               mask_km_share=float(km[out["mask"] >= MASK_MIN].sum() / km.sum()), selected_segments=int(cp.select(d["dd"], d["hr"]).sum()),
               seconds=time.time() - t0, peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30)
    (folder / f"paths_{region}.json").write_text(json.dumps(res, indent=1))
    write_parameters(folder)
    print(json.dumps(res), flush=True)


def whole(region):
    """The main-branch decomposition of every segment: lengths of the staircase (25 m per side) and the OSM score."""
    t0 = time.time()
    d = load(region)
    dec = cp.decompose(d["e"], int(d["w"]), float(d["x0"]), float(d["y0"]))
    osm, crest = osm_in_data(region)
    km = (np.diff(dec.offsets) - 1) * ridges.CELL / 1e3
    res = dict(**distribution(km), **decomposition(dec), osm=osm_score(dec, osm, crest), seconds=time.time() - t0,
               peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30)
    folder = cp.paths_folder()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"whole_{region}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("paths", "whole"))
    ap.add_argument("region", choices=list(geo.REGIONS))
    a = ap.parse_args()
    {"paths": build, "whole": whole}[a.stage](a.region)


if __name__ == "__main__":
    main()
