"""The divide network of a whole range (every department box of geo.REGIONS) at 25 m: every segment with its d_d and HR.

    common/memguard.sh 3 uv run python -m analyses.motion.crests.run_divides <alps|pyrenees>

The DEM ends at the edge of the BD ALTI tiles (in places beyond the national border): the sides within EDGE_M of a cell
without data or of the border of the mosaic are flagged (the network is cut there and d_d is not reliable) and kept. Nothing is
selected here: crest_paths.py builds the strokes of the whole network and selects whole strokes. Writes, into
`divides.network_folder()`: divides_<region>.npz (e corner pairs of every side, seg segment of each side, edge flag; per segment
dd, hr, length; the grid origin), mask_<region>.npz (mountain area and share of cells with data on 1 km cells),
counts_<region>.json (also the segments that a selection by segment, d_d and HR, would keep) and PARAMETERS.md.
"""

import argparse
import json
import resource
import time

import numpy as np

from analyses.motion.crests import divides, geo, mountains, ridges


def counts(net, keep, edge_seg, z):
    """Numbers of the run: cells, divides, segments, and what a selection by segment (DD_MIN_M, HR_MIN_M) keeps."""
    km = net.length / 1e3
    return {"cells": int(z.size), "cells_with_data": int(np.isfinite(z).sum()), "segments": int(net.nseg),
            "closed_chains": int((net.ends[:, 0] < 0).sum()), "divide_km": float(km.sum()),
            "edge_segments": int(edge_seg.sum()), "edge_segment_share": float(edge_seg.mean()),
            "segment_selection": {"segments": int(keep.sum()), "km": float(km[keep].sum()),
                                  "edge_segments": int(edge_seg[keep].sum()), "edge_segment_share": float(edge_seg[keep].mean()),
                                  "edge_km_share": float(km[keep][edge_seg[keep]].sum() / km[keep].sum())}}


def write_parameters(folder):
    (folder / "PARAMETERS.md").write_text(f"""# Divide network of the whole ranges, {folder.name}

Code: `xc-lab/analyses/motion/crests/` (`divides.py`, `run_divides.py`). Method: Scherler and Schwanghart (2020, Earth Surf.
Dynam. 8, 245-259), see `crests/README.md` and the appendix "The crest method" of `story/motion_story.tex`.
DEM: IGN BD ALTI 25 m (`geo.mosaic`), Lambert-93, the bounding box of the tiles of the departments {geo.REGIONS}; what lies
outside the tiles or has no data is NaN. Flats and depressions: priority flood (`ridges.flood`).

| Parameter | Value |
|---|---|
| stream threshold | {divides.STREAM_KM2:g} km2 ({ridges.valley_cells(divides.STREAM_KM2)} cells) |
| data edge | a side with a corner within {divides.EDGE_M:g} m of no data or of the border is flagged, kept |

d_d and HR are those of every segment of the whole network; the selection (d_d {divides.DD_MIN_M:g} m, HR {divides.HR_MIN_M:g} m) is made on
whole strokes by `crest_paths.py`.

Files, per region: `divides_<region>.npz` (`e` corner pairs of every side, corner id r * (w + 1) + c, `seg` the segment of each side,
`edge` flag per side; per segment `dd`, `hr`, `length`; `w`, `x0`, `y0`: width of the grid and Lambert-93 centre of cell (0, 0), x =
x0 - 12.5 + 25 * (id % (w + 1)), y = y0 + 12.5 - 25 * (id // (w + 1))), `mask_<region>.npz` (`mask`, `data` the share of cells with
data, on 1 km cells, rows go south; `left`, `top` its west and north edges), `counts_<region>.json`.
""")


def run(region):
    t0 = time.time()
    z, (x0, y0) = geo.mosaic(region)
    h, w = z.shape
    folder = divides.network_folder()
    folder.mkdir(parents=True, exist_ok=True)
    mask = mountains.mountain_area(z, geo.own_cells(region))
    block = mountains.BLOCK
    data = np.isfinite(z[:mask.shape[0] * block, :mask.shape[1] * block]).reshape(mask.shape[0], block, mask.shape[1], block).mean(axis=(1, 3))
    np.savez_compressed(folder / f"mask_{region}.npz", mask=mask, data=data.astype(np.float16), left=x0 - ridges.CELL / 2,
                        top=y0 + ridges.CELL / 2, cell=1000.0)
    print(f"mosaic {z.shape}, mountain area {mask.sum()} km2, {time.time() - t0:.0f} s", flush=True)
    e, hr, diag = divides.extract(z)
    print(f"{len(e)} divide sides, {time.time() - t0:.0f} s", flush=True)
    net = divides.network(e, w, ridges.CELL, hr, diag)
    keep, _ = divides.select(net)  # what a selection by segment would keep: counted, not applied
    edge = divides.at_edge(z, e)
    edge_seg = np.zeros(net.nseg, bool)
    edge_seg[net.seg[edge]] = True
    res = counts(net, keep, edge_seg, z)
    res.update(sides=int(len(e)), seconds=time.time() - t0, peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30)
    np.savez_compressed(folder / f"divides_{region}.npz", e=e, seg=net.seg.astype(np.int32), edge=edge, dd=net.dd, hr=net.hr,
                        length=net.length, w=w, x0=x0, y0=y0)
    (folder / f"counts_{region}.json").write_text(json.dumps(res, indent=1))
    write_parameters(folder)
    print(json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("region", choices=list(geo.REGIONS))
    run(ap.parse_args().region)


if __name__ == "__main__":
    main()
