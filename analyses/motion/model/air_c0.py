"""Heading memory of the route in the air frame (inputs l_d, kappa, l_phi of the model): C(u), C_0(u) (pairs with no turn-back between them), p_0 and the other features of
`unified/relief80_legs.flight_vector`, on the air route and, for contrast, on the ground route of the same flights.

Same flights, route (coarse 500 m, fixes minus the cumulative window wind), detector and departure cut as `air_legs.py` / `paper/wind_air.py`. Per flight the feature vector of
`relief80_legs.flight_vector` of the route after the departure (`relief80_legs.cut_route`); the vectors are summed per cell terrain|class|frame in each chunk (no per-flight storage).
Stage `build`: cache CACHE/chunk_<a>.npz (cell sums, resumable). Stage `summary`: out/freeze/air_c0.json (point values, no bootstrap: the curves are inputs the simulator is calibrated to, not
results; params.n_boot = 0): per cell flights, u (m), C_0(u), C(u), p_0(u) at the lags with >= 100 flights, and C_0 at 1, 3, 10 km.

    common/memguard.sh 1.5 python -m analyses.motion.model.air_c0 --stage build --workers 3
    XC_FREEZE=1 common/memguard.sh 2 python -m analyses.motion.model.air_c0 --stage summary
"""

import argparse
import glob
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np

from analyses.motion import freeze as fz
from analyses.motion.model import noturn_memory as nm
from analyses.motion.model import turn_decomp as td
from analyses.motion.paper import wind_air as wa
from analyses.motion.paper import wind_terrain as wt
from analyses.motion.unified import relief80_legs as rl
from analyses.motion.unified import turnbacks as tb

HERE = Path(__file__).parent
OUT = HERE / "out" / ("freeze" if fz.FREEZE else "")
SHARED = Path("/Volumes/SSD_DATA/xc-lab/motion/model/freeze")
CACHE = Path("/Volumes/SSD_DATA/xc-lab/motion/model/air_c0_dep3km")
FRAMES = ("g", "a")
TERR = {"lowland": "LL", "low mountains": "LM", "high mountains": "HM"}
MIN_FLIGHTS = 100
KM_AT = (1, 3, 10)
G = {}


def route_vector(t, x, y, t_dep):
    """flight_vector of the coarse route of fixes (t, x, y) cut at the time t_dep, or None (route too short after the departure)."""
    k = tb.coarse(t, x, y)
    px, py, pt = np.asarray(x, float)[k], np.asarray(y, float)[k], np.asarray(t, float)[k]
    s = tb.arc(px, py)
    s_tb, ang, _ = tb.turnbacks(px, py)
    i = int(np.searchsorted(pt, t_dep, side="right"))
    if i >= len(pt) or t_dep < pt[0]:
        return None
    f = (t_dep - pt[i - 1]) / (pt[i] - pt[i - 1]) if i > 0 and pt[i] > pt[i - 1] else 0.0
    s_dep = s[i - 1] + f * (s[i] - s[i - 1]) if i > 0 else 0.0
    cut = rl.cut_route(s, px, py, s_tb, ang, s_dep)
    return None if cut is None else rl.flight_vector(*cut)


def chunk(a):
    from analyses.motion.decomposition import cleaned as cl
    from analyses.motion.unified import run_turnbacks as rt
    out = CACHE / f"chunk_{a:05d}.npz"
    if out.exists():
        return a, 0
    sums, n = {}, 0
    for item in cl.stream(rt.DISCIPLINE, G["ids"], a, a + rt.CHUNK):
        fid = int(item["flight"])
        t = np.asarray(item["t"], float) - item["t"][0]
        xa, ya = wa.air_positions(t, item["E"], item["N"], G["wins"].get(fid, {}), G["fb"][fid], G["shift"][fid])
        cls = G["cls"][fid]
        for f, (px, py) in (("g", (item["E"], item["N"])), ("a", (xa, ya))):
            v = route_vector(t, px, py, G["t_dep"][fid])
            if v is not None:
                key = f"{G['terr'][fid]}|{cls}|{f}"
                sums[key] = sums[key] + v if key in sums else v.copy()
        n += 1
    tmp = CACHE / f"tmp_{a:05d}.npz"
    np.savez(tmp, **sums)
    tmp.rename(out)
    return a, n


def run_build(workers, limit=None):
    from analyses.motion.decomposition import cleaned as cl
    from analyses.motion.unified import run_turnbacks as rt
    w = wt.read_windows()
    wind = wt.flight_wind(w)
    t = wt.load_table(wind)
    c, wv, fb = wa.cohort_table(t, w, wind)
    info = t.set_index("flight_id")
    fids = c["flight_id"].astype(int)
    G.update(ids={str(f) for f in fids}, wins=wv, fb=fb, shift=dict(zip(fids, c["shift"])), t_dep=dict(zip(fids, c["t_dep"])),
             cls=dict(zip(fids, info.loc[fids, "cls"])), terr=dict(zip(fids, info.loc[fids, "profile_80"])))
    CACHE.mkdir(parents=True, exist_ok=True)
    starts = list(range(0, cl.n_row_groups(rt.DISCIPLINE), rt.CHUNK))
    todo = [a for a in starts if not (CACHE / f"chunk_{a:05d}.npz").exists()]
    todo = todo[:limit] if limit else todo
    print(len(c), "flights;", len(todo), "chunks to do", flush=True)
    t0 = time.time()
    with get_context("fork").Pool(workers) as pool:
        for n, (a, nf) in enumerate(pool.imap_unordered(chunk, todo), 1):
            print(f"[{n}/{len(todo)}] chunk {a}: {nf} flights {(time.time() - t0) / 60:.1f} min", flush=True)


def read_cells():
    cells = {}
    for f in sorted(glob.glob(str(CACHE / "chunk_*.npz"))):
        z = np.load(f)
        for k in z.files:
            cells[k] = cells[k] + z[k] if k in cells else z[k].copy()
    return cells


def summary():
    """Curves per cell terrain|class|frame from the summed vectors (point values; the three identical rows stand for the data and two draws that summarize_group needs)."""
    cells = read_cells()
    res = {"definition": "heading memory of the route after the departure (500 m coarse route, detector 3 km / 120 deg): C_all, C_0 (pairs with no turn-back between them), p_0 (share of such pairs), per terrain, "
                         "class (open / returned), frame (g ground, a air = fixes minus the window wind), flight-weighted (relief80_legs.decomp_summary, one weight per flight); point values, no bootstrap", "cells": {}}
    for key, s in sorted(cells.items()):
        sums = np.vstack([s, s, s])
        nf = int(rl.feat(sums, "flights")[0, 0])
        rl._STATE["minf"] = MIN_FLIGHTS
        d = rl.safe(rl.decomp_summary, sums, True)
        if d is None:
            continue
        cur = d["curves"]
        res["cells"][key] = {"flights": nf, "u_m": d["u_m"], "C_all": cur["C_all"]["value"], "C_0": cur["C_0"]["value"], "p_0": cur["p_0"]["value"], "n_turnbacks": d["n_turnbacks"], "mean_cos_turnback": d["m"]["value"],
                             "C_0_at_km": {str(k): (float(np.interp(k * 1e3, d["u_m"], cur["C_0"]["value"])) if k * 1e3 <= d["u_m"][-1] else None) for k in KM_AT}, "C_all_at_km": {str(k): (d["at_km"]["C_all"][str(k)] or {}).get("value") for k in (3, 10)},
                             "min_C_all": d["min_C_all"]["C"]["value"]}
    res["params"] = {"n_boot": 0, "level": None, "min_flights": MIN_FLIGHTS, "h_m": nm.H_M, "bootstrap": "none (point curves, inputs for the simulator calibration)"}
    fz.stamp(res, "relief80, routes after the departure cut (dep3km), open and returned flights with a wind estimate, ground and air frame", n_boot=0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "air_c0.json").write_text(json.dumps(res, indent=1))
    if fz.FREEZE:
        SHARED.mkdir(parents=True, exist_ok=True)
        (SHARED / "air_c0.json").write_text((OUT / "air_c0.json").read_text())
    for k, c in res["cells"].items():
        print(k, c["flights"], c["C_0_at_km"], c["C_all_at_km"], round(c["min_C_all"], 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("build", "summary"), required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit-chunks", type=int)
    a = ap.parse_args()
    if a.stage == "build":
        run_build(a.workers, a.limit_chunks)
    else:
        summary()


if __name__ == "__main__":
    main()
