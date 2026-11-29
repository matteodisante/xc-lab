"""The crest paths of a whole range: the sweep of the maximum deflection against the OSM crests, then the paths.

    common/memguard.sh 3 uv run python -m analyses.motion.crests.run_paths sweep    # both ranges; writes sweep.json
    common/memguard.sh 3 uv run python -m analyses.motion.crests.run_paths paths <alps|pyrenees>

sweep: for each maximum deflection of DEFLECTIONS, the strokes of the selected divide network (run_divides.py) of each range,
scored against the OSM crests of the whole range (natural=ridge, natural=arete) by `divides_osm.score`: the share of OSM
crests of at least MIN_CREST_M that lie in exactly one path. Writes sweep.json into the network folder, with the deflection
that keeps most OSM crests in one piece (both ranges pooled): the smallest whose share is within one crest of the
maximum.
paths: the strokes at `crest_paths.DEFLECTION`, smoothed and resampled; writes paths_<region>.npz, paths_<region>.json and
PARAMETERS.md into `crest_paths.paths_folder()`: xy float32 offsets from `origin` (Lambert-93 = xy + origin), off, length,
opening, edge (a vertex on a side flagged by run_divides), mask (share of the path in the mountain area), nodata_km
(distance of the path to the nearest 1 km cell without data, km).
"""

import argparse
import json
import resource
import time

import numpy as np
from scipy import ndimage as ndi

from analyses.motion.crests import crest_paths as cp
from analyses.motion.crests import divides, divides_osm, geo, ridges

DEFLECTIONS = tuple(range(15, 91, 5))  # deg; why: the plan, 15 to 90 degrees
DATA_MIN = 0.5  # a 1 km cell has data when this share of its DEM cells has
LONG_M = 32000.0  # why: the paths of the earlier ridges result were counted from 32 km; reported to compare
MASK_MIN = 0.5  # a path belongs to the mountain area if this share of it lies inside; why: as build.MASK_SHARE


def load(region):
    return np.load(divides.network_folder() / f"divides_{region}.npz")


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


def sweep():
    res = {}
    for region in geo.REGIONS:
        d, (osm, crest) = load(region), osm_in_data(region)
        long = [c for c in np.unique(crest) if (crest == c).sum() * divides_osm.OSM_STEP_M >= divides_osm.MIN_CREST_M]
        res[region] = dict(osm_points_km=len(osm) * divides_osm.OSM_STEP_M / 1e3, osm_crests=len(np.unique(crest)), osm_crests_long=len(long), by_deflection={})
        for defl in DEFLECTIONS:
            cv, so, xy, _ = cp.strokes(d["e"], int(d["w"]), float(d["x0"]), float(d["y0"]), defl)
            label = np.repeat(np.arange(len(so) - 1), np.diff(so))
            sc = divides_osm.score(xy[cv], label, ridges.CELL, osm, crest)
            km = np.diff(so) * ridges.CELL / 1e3
            sc.update(paths=len(km), km_median=float(np.median(km)), km_p90=float(np.percentile(km, 90)), km_max=float(km.max()))
            res[region]["by_deflection"][str(defl)] = sc
            print(region, defl, {k: round(v, 3) if isinstance(v, float) else v for k, v in sc.items()}, flush=True)
    one = {defl: sum(res[r]["by_deflection"][str(defl)]["one"] * res[r]["by_deflection"][str(defl)]["crests"] for r in res)
           / sum(res[r]["by_deflection"][str(defl)]["crests"] for r in res) for defl in DEFLECTIONS}
    res["pooled_one"] = {str(k): v for k, v in one.items()}
    crests = sum(res[r]["by_deflection"][str(DEFLECTIONS[0])]["crests"] for r in geo.REGIONS)
    res["chosen"] = min(k for k in DEFLECTIONS if one[k] >= max(one.values()) - 1 / crests)  # why: one crest more or less is noise
    (divides.network_folder() / "sweep.json").write_text(json.dumps(res, indent=1))
    print("pooled share of OSM crests in one path:", {k: round(v, 3) for k, v in one.items()}, "chosen", res["chosen"])


def write_parameters(folder):
    (folder / "PARAMETERS.md").write_text(f"""# Crest paths of the whole ranges, {folder.name}

Code: `xc-lab/analyses/motion/crests/` (`crest_paths.py`, `run_paths.py`). Input: the divide network `{divides.network_folder().name}`
(`run_divides.py`).

| Parameter | Value |
|---|---|
| maximum deflection at a junction | {cp.DEFLECTION:g} deg: the smallest of the sweep of {DEFLECTIONS[0]}-{DEFLECTIONS[-1]} deg (`{divides.network_folder().name}/sweep.json`) within one OSM crest of the best share of OSM crests in one path |
| direction of a branch, measured from the junction | {cp.DIRECTION_M:g} m |
| smoothing spline | penalty (SMOOTH_M / 2 pi)^4 with SMOOTH_M = {cp.SMOOTH_M:g} m, see `crest_paths.py` |
| resampling | every {cp.STEP_M:g} m of arc length |
| mountain area | `mask` is the share of the points of a path inside the UNEP-WCMC area of `mask_<region>.npz` of the network folder; no path is dropped |

Files, per region: `paths_<region>.npz` (`xy` float32 offsets from `origin`, Lambert-93 = xy + origin; `off` offsets of the
paths in `xy`; per path `length` m, `opening`, `edge` bool, `mask` share, `nodata_km`), `paths_<region>.json` (the counts of the run).
""")


def build(region):
    t0 = time.time()
    d = load(region)
    w, x0, y0 = int(d["w"]), float(d["x0"]), float(d["y0"])
    cv, so, xy, nodes = cp.strokes(d["e"], w, x0, y0, cp.DEFLECTION)
    inv = np.searchsorted(nodes, d["e"])
    flag = np.zeros(len(nodes), bool)
    flag[inv[d["edge"]].ravel()] = True
    paths = cp.smooth(cv, so, xy)
    m = np.load(divides.network_folder() / f"mask_{region}.npz")
    pts = np.concatenate(paths)
    row = np.clip(((m["top"] - pts[:, 1]) // 1000).astype(int), 0, m["mask"].shape[0] - 1)
    col = np.clip(((pts[:, 0] - m["left"]) // 1000).astype(int), 0, m["mask"].shape[1] - 1)
    inside = m["mask"][row, col]
    has_data = np.pad(m["data"].astype(float) >= DATA_MIN, 1)  # the border of the grid counts as no data
    dist = ndi.distance_transform_edt(has_data)[1:-1, 1:-1]  # km from a 1 km cell to the nearest one without data
    off = np.r_[0, np.cumsum([len(p) for p in paths])]
    L = np.array([cp.length(p) for p in paths])
    out = dict(origin=np.floor(pts.min(0)), off=off, length=L, opening=np.array([cp.opening(p) for p in paths]),
               edge=np.array([flag[cv[a:b]].any() for a, b in zip(so[:-1], so[1:])]), mask=np.array([inside[a:b].mean() for a, b in zip(off[:-1], off[1:])]),
               nodata_km=np.minimum.reduceat(dist[row, col], off[:-1]))
    folder = cp.paths_folder()
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"paths_{region}.npz", xy=(pts - out["origin"]).astype(np.float32), **out)
    km = L / 1e3
    res = dict(paths=len(L), km=float(km.sum()), km_median=float(np.median(km)), km_p90=float(np.percentile(km, 90)), km_max=float(km.max()),
               paths_under_1km=float((km < 1).mean()), opening_median=float(np.median(out["opening"])),
               edge_paths=int(out["edge"].sum()), edge_path_share=float(out["edge"].mean()), edge_km_share=float(km[out["edge"]].sum() / km.sum()),
               nodata_within_1km=float((out["nodata_km"] <= 1).mean()), nodata_within_5km=float((out["nodata_km"] <= 5).mean()),
               mask_paths=int((out["mask"] >= MASK_MIN).sum()), mask_km_share=float(km[out["mask"] >= MASK_MIN].sum() / km.sum()),
               paths_long=int((L >= LONG_M).sum()), deflection=cp.DEFLECTION, seconds=time.time() - t0,
               peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30)
    (folder / f"paths_{region}.json").write_text(json.dumps(res, indent=1))
    write_parameters(folder)
    print(json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("sweep", "paths"))
    ap.add_argument("region", nargs="?", choices=list(geo.REGIONS))
    a = ap.parse_args()
    sweep() if a.stage == "sweep" else build(a.region)


if __name__ == "__main__":
    main()
