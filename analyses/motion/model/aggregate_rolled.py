"""Route + own clock rolled against route + own clock: alpha*(tau) of the two, of the rolled clock alone, and the factorization
alpha*_route+clock ~ alpha*_route alpha*_clock with the rolled clock, with the pilot x block bands of aggregate_other.py (same pieces,
same draws, so that a difference has its own band).

Five objects on the same pieces: route + clock, route and clock from the decomposition cache, and the two rolled objects of run_rolled.py
(rolled route + clock, rolled clock). Writes out/full/rolled_clock.json:
  alpha          the five curves;
  rolled_gap     (rolled route + clock - route + clock) / route + clock: what the alignment of the route with its own clock holds;
  product_rolled (alpha*_route alpha*_rolled clock - rolled route + clock) / rolled route + clock: the factorization when the alignment is broken;
  product_own    (alpha*_route alpha*_clock - route + clock) / route + clock: the same for the real clock (the reference);
  clock_gap      (alpha*_rolled clock - alpha*_clock) / alpha*_clock: a roll keeps the clock, so this must be tiny.
The route + clock, route and clock curves must equal those of decomposition.json (checked).

    common/memguard.sh 1.5 uv run python -m analyses.motion.model.aggregate_rolled
"""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.decomposition import aggregate, selection, twoway
from analyses.motion.decomposition.run_objects import CACHE as DECOMPOSITION_CACHE, NAME as DECOMPOSITION_NAME
from analyses.motion.model.run_rolled import CACHE, NAME

OUT = Path(__file__).parent / "out" / "full"
MAIN = ("route_clock", "route", "clock")  # from the decomposition cache
OBJECTS = MAIN + ("rolled_route_clock", "rolled_clock")
TOLERANCE = 1e-9  # the three own curves of this pass and of decomposition.json are the same computation


def load_pair(pair):
    """Chunk of the pieces with a glide: route + clock, route and clock of the decomposition chunk and the two rolled objects of the
    chunk of run_rolled.py, stacked as five objects (the sums of the squares only: the pass reads no cohort)."""
    a, b = np.load(pair[0]), np.load(pair[1])
    keep = a["n_glides"] >= aggregate.MIN_GLIDES
    for k in ("flight_id", "piece", "T"):
        assert (a[k][keep] == b[k]).all(), f"the caches disagree on {k} in {pair[1].name}"
    assert (a["n"][keep] == b["n"]).all()
    idx = [aggregate.INDEX[k] for k in MAIN]
    return dict(flight_id=b["flight_id"], T=b["T"], n=b["n"], sum2=np.concatenate([a["sum2"][keep][:, idx], b["sum2"]], 1))


def relative(a, b):
    """(a - b) / b of two arrays of draws, (rows, lags)."""
    return (a - b) / b


def compare(main_files, rolled_files, takeoff, size=twoway.N_BOOT):
    """The curves and the differences of the module, with 90% bands."""
    t0 = time.time()
    meta = aggregate.read_meta(main_files)
    keep = meta["n_glides"] >= aggregate.MIN_GLIDES
    meta = {k: v[keep] for k, v in meta.items()}
    block, _ = aggregate.fill_blocks(meta, takeoff)
    cell, pilot, blk = aggregate.cells_inside(meta, block, np.ones(len(meta["T"]), bool))
    counts = twoway.counts(pilot, blk, np.random.default_rng(twoway.SEED), size)
    M, Mc, _, pieces, flights = aggregate.stream(list(zip(main_files, rolled_files)), cell, np.empty(0, int), np.inf, aggregate.SUPPORT,
                                                 n_objects=len(OBJECTS), load=load_pair)
    R, _ = aggregate.weighted(counts, M, Mc, np.empty(0, int))
    del M, Mc
    logs = aggregate.chain(R, flights, n_objects=len(OBJECTS))
    lags = aggregate.LAGS[:logs.shape[1]]
    alpha = aggregate.alpha_of(logs)
    rc, route, clock, rolled_rc, rolled_clock = (alpha[:, :, i] for i in range(len(OBJECTS)))
    return {"lags": lags.tolist(), "pieces": pieces[:len(lags)].tolist(), "flights": flights[:len(lags)].tolist(),
            "counts": {"pieces": int(len(meta["T"])), "flights": int(np.unique(meta["flight_id"]).size), "pilots": int(pilot.max() + 1),
                       "blocks": int(blk.max() + 1), "cells": int(len(pilot))},
            "params": {"n_boot": size, "seed": twoway.SEED, "draws_per_piece": 1},
            "alpha": {k: twoway.quote(alpha[:, :, i]) for i, k in enumerate(OBJECTS)},
            "rolled_gap": twoway.quote(relative(rolled_rc, rc)),
            "product_rolled": twoway.quote(relative(route * rolled_clock, rolled_rc)),
            "product_own": twoway.quote(relative(route * clock, rc)),
            "clock_gap": twoway.quote(relative(rolled_clock, clock)),
            "seconds": time.time() - t0, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}


def offsets_summary(folder):
    """The offsets of the run as a share of T: their mean and spread (uniform in [0, 1): 0.5 and 0.289)."""
    parts = [np.load(f) for f in sorted(folder.glob("chunk_*.npz"))]
    u = np.concatenate([z["offset"] / z["T"] for z in parts])
    return {"pieces": int(len(u)), "mean_share": float(u.mean()), "sd_share": float(u.std())}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=CACHE / NAME)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    rolled = sorted(args.cache.glob("chunk_*.npz"))
    main_files = sorted((DECOMPOSITION_CACHE / DECOMPOSITION_NAME).glob("chunk_*.npz"))
    assert [f.name for f in rolled] == [f.name for f in main_files], "the caches do not have the same chunks"
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    res = compare(main_files, rolled, takeoff)
    res["offsets"] = offsets_summary(args.cache)
    data = json.loads((aggregate.Path(aggregate.__file__).parent / "out" / "full" / "decomposition.json").read_text())["chain"]["alpha"]
    gap = max(np.abs(np.array(res["alpha"][k]["value"]) - np.array(data[k]["value"])).max() for k in MAIN)
    assert gap < TOLERANCE, f"an own curve differs from decomposition.json by {gap}"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rolled_clock.json").write_text(json.dumps(res))
    print(f"{len(rolled)} chunks, {res['counts']['pieces']} pieces, {res['seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB, own curves gap {gap:.1e}", flush=True)


if __name__ == "__main__":
    main()
