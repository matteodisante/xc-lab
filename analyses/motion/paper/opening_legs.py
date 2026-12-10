"""Route C(u) and lobe minimum per terrain x measured-opening class (returned / between / open), as relief80_legs.py but with the cell of a flight
= terrain | region | opening class (opening_rho02_08.parquet) instead of the declared type. Same estimators, same two-way bootstrap (pilots x days);
200 draws, band 5-95%. The weighted sums per cell go to /Volumes/SSD_DATA/xc-lab/motion/relief80_extra/opening_legs_cells.npz (skipped when they exist),
the summaries to out/relief80_opening_legs.json: per terrain x class the flight count, the decomposition (decomp_flight: C_all(u), min_C_all = the lobe
minimum with its u and band), the route cohorts by length class.

    common/memguard.sh 1.8 uv run python -m analyses.motion.paper.opening_legs [--workers 2] [--chunks N]
"""

import argparse
import json
import multiprocessing as mp
import time

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.model import noturn_memory as nm
from analyses.motion.paper import opening
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import relief80_legs as rl

CELLS = opening.EXTRA / "opening_legs_cells.npz"
OUT = opening.LEGS_JSON


def clean(o):
    """JSON-safe copy: numpy to python, non-finite floats to None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def groups():
    """{name: predicate on (terrain, region, class)}: terrain x class, and the terrain."""
    g = {}
    for t in rc.TERRAINS:
        g[f"{t}/all"] = lambda p, r, c, t=t: p == t
        for cl in opening.CLASSES:
            g[f"{t}/{cl}"] = lambda p, r, c, t=t, cl=cl: p == t and c == cl
    return g


def compute(table, files, workers, chunks=0):
    base, o = {}, 0
    for f in rc.chunk_files():
        base[f] = o
        o += len(np.load(f)["i"])
    assert o == len(table)
    files = files[:chunks or None]
    pc, dc, A, B = rl.draw_weights(table, n_boot=opening.N_BOOT)
    cell = (table["profile_80"] + "|" + table["region"] + "|" + table["opening_class"]).tolist()
    rl._STATE.update(null=False, table=table, base=base, cell=cell, pc=pc, dc=dc, A=A, B=B)
    nb = max(1, workers * 4)
    batches = [files[i::nb] for i in range(nb)]
    cells = {}
    parts = mp.get_context("fork").Pool(workers).imap_unordered(rl.batch, batches) if workers > 1 else (rl.batch(b) for b in batches)
    for p in parts:
        for k, v in p.items():
            cells[k] = cells[k] + v if k in cells else v
    return cells


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--chunks", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    table = rc.load_flights(with_profile90=False)
    op = pd.read_parquet(opening.TABLE, columns=["flight_id", "opening_class", "rho"])
    table = table.merge(op, on="flight_id", how="left", validate="1:1")
    assert len(table) == 126798
    if CELLS.exists() and not a.chunks:
        z = np.load(CELLS)
        cells = {k: z[k] for k in z.files}
    else:
        cells = compute(table, rc.chunk_files(), a.workers, a.chunks)
        if not a.chunks:
            np.savez_compressed(CELLS, **cells)
    print(f"{len(cells)} cells, {time.time() - t0:.0f} s", flush=True)
    cellcol = np.array((table["profile_80"] + "|" + table["region"] + "|" + table["opening_class"]).tolist())
    out = {"groups": {}, "params": {"n_boot": opening.N_BOOT, "seed": nm.SEED, "bootstrap": "two-way, pilots x days", "band": list(fz.PCT),
                                    "rho_low": opening.LOW, "rho_high": opening.HIGH, "route_classes_km": rl.ROUTE_CLASSES, "chunks": a.chunks or "all"}}
    for name, pred in groups().items():
        sums = rl.group_sums(cells, pred)
        if sums is None or rl.feat(sums, "flights")[0, 0] < 60:
            continue
        rl._STATE["minf"] = int(min(nm.MIN_FLIGHTS, rl.feat(sums, "flights")[0, 0] // 4))
        try:
            r = rl.summarize_group(sums)
        except ValueError:  # a group with too few flights for some length class (test runs on a few chunks)
            continue
        m = np.array([pred(*c.split("|")) for c in cellcol])
        r["n_pilots"] = int(table.loc[m, "pilot"].nunique())
        out["groups"][name] = r
        d = r["decomp_flight"]
        if d:
            print(f"{name}: {r['n_flights']} flights, lobe min {d['min_C_all']['C']['value']:.3f} at {d['min_C_all']['u_m'] / 1e3:.0f} km", flush=True)
    if not a.chunks:
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(clean(fz.stamp(out, "relief80, legs and route cohorts of the opening classes"))))


if __name__ == "__main__":
    main()
