"""The aggregation of the crest + clock cache of run_clock.py with the sums of the decomposition cache for the flight and the route + clock:
the chained alpha*(tau) of the three objects, H on the window of the decomposition, zeta(q) on the cohort of the pieces that cover COHORT_S
seconds, and the error of route + clock and of crest + clock against the flight as a share of the flight's alpha*, lag by lag.

The three objects are measured on the same pieces: those that hold a glide and have a crest path as long as their route (the others are
counted, by lag). The estimators are those of decomposition/aggregate.py (stream, chain, alpha_of, structure), the bands the pilot x block draws of
twoway.py. Writes out/clock.json.

    common/memguard.sh 2 uv run python -m analyses.motion.against.aggregate_clock [--out DIR]
"""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from analyses.motion.against import cells, run_clock
from analyses.motion.against.crest_set import Crests
from analyses.motion.decomposition import aggregate, run_objects, sums, twoway

OUT = Path(__file__).parent / "out"
DECOMPOSITION = Path(__file__).parents[1] / "decomposition/out/full/decomposition.json"
OBJECTS = ("flight", "route_clock", "crest_clock")
META = ("flight_id", "piece", "pilot", "date", "block", "range", "T", "L", "n_glides")


def pairs(folder=run_clock.CACHE / run_clock.NAME):
    """(decomposition chunk, crest + clock chunk) of every chunk of the crest + clock cache."""
    return [(run_objects.CACHE / run_objects.NAME / f.name, f) for f in sorted(folder.glob("chunk_*.npz")) if not f.name.startswith("._")]


def load(pair, arrays=True):
    """The decomposition chunk with the crest + clock sums as third object, and `has_path` per piece (False for the pieces without a glide,
    which the crest + clock cache leaves out). `arrays` False: the columns of the pieces only."""
    dec, mine = np.load(pair[0]), np.load(pair[1])
    keep = dec["n_glides"] >= aggregate.MIN_GLIDES
    assert (mine["flight_id"] == dec["flight_id"][keep]).all() and (mine["piece"] == dec["piece"][keep]).all(), f"{pair[1].name}: not the pieces of the decomposition"
    z = {k: dec[k] for k in META}
    z["has_path"] = np.zeros(len(keep), bool)
    z["has_path"][keep] = mine["has_path"]
    if arrays:
        z["n"] = dec["n"]
        for k in ("sum2", "sumq", "hist"):
            x = np.zeros((len(keep), 1) + dec[k].shape[2:], dec[k].dtype)
            x[keep] = mine[k]
            z[k] = np.concatenate([dec[k][:, :2], x], axis=1)
    return z


def read_meta(files):
    parts = [load(f, False) for f in files]
    return {k: np.concatenate([p[k] for p in parts]) for k in (*META, "has_path")}


def no_path_by_lag(meta, support=aggregate.SUPPORT):
    """For each lag: the pieces with a glide that enter it (T >= lag / support) and those among them with no crest path as long as the route."""
    held = meta["n_glides"] >= aggregate.MIN_GLIDES
    enter = held[:, None] & (meta["T"][:, None] >= sums.LAGS / support)
    return enter.sum(0), (enter & ~meta["has_path"][:, None]).sum(0)


def eligible_by_lag(meta, support=aggregate.SUPPORT):
    """For each lag: the median, the 10th percentile and the least, over the pieces with a glide that enter it, of the number of crest paths
    of their range that are at least as long as their route."""
    length = {r: np.sort(Crests(r).length) for r in ("alps", "pyrenees")}
    n = np.zeros(len(meta["L"]), int)
    for r, x in length.items():
        n[meta["range"] == r] = len(x) - np.searchsorted(x, meta["L"][meta["range"] == r], side="left")
    held = meta["n_glides"] >= aggregate.MIN_GLIDES
    each = [n[held & (meta["T"] >= lag / support)] for lag in sums.LAGS]
    return {"lags": sums.LAGS.tolist(), "median": [float(np.median(x)) if len(x) else None for x in each],
            "p10": [float(np.percentile(x, 10)) if len(x) else None for x in each], "least": [int(x.min()) if len(x) else None for x in each]}


def aggregate_clock(files, size=twoway.N_BOOT, min_flights=aggregate.MIN_FLIGHTS, cohort_s=aggregate.COHORT_S, support=aggregate.SUPPORT):
    t0 = time.time()
    meta = read_meta(files)
    entering, missing = no_path_by_lag(meta, support)
    use = (meta["n_glides"] >= aggregate.MIN_GLIDES) & meta["has_path"]
    used = {k: v[use] for k, v in meta.items()}
    used_cell, pilot, blk = cells.piece_cells(used)
    cell = np.full(len(use), -1)
    cell[use] = used_cell
    cohort_cells = np.unique(used_cell[used["T"] >= cohort_s])
    counts = twoway.counts(pilot, blk, np.random.default_rng(twoway.SEED), size)
    M, Mc, hist, pieces, flights = aggregate.stream(files, cell, cohort_cells, cohort_s, support, n_objects=len(OBJECTS), load=load)
    R, Rc = aggregate.weighted(counts, M, Mc, cohort_cells)
    del M, Mc
    logs = aggregate.chain(R, flights, min_flights, len(OBJECTS))
    lags = sums.LAGS[:logs.shape[1]]
    alpha = aggregate.alpha_of(logs)
    window = lags >= aggregate.H_START_S
    H = 0.5 * np.einsum("l,rlo->ro", aggregate.fit_weights(lags, window), logs)
    zeta, _ = aggregate.structure(Rc, cohort_s, len(OBJECTS))
    h_obj = zeta[:, :, list(sums.Q).index(2.0)] / 2
    dev = zeta - np.array(sums.Q) * h_obj[:, :, None]
    flight, route_clock, crest_clock = (alpha[:, :, i] for i in range(3))
    by = lambda x, axis: {k: twoway.quote(np.take(x, i, axis=axis)) for i, k in enumerate(OBJECTS)}
    ref = json.loads(DECOMPOSITION.read_text())
    n = min(len(lags), len(ref["chain"]["lags"]))
    return {
        "cache": str(run_clock.CACHE / run_clock.NAME), "lags": lags.tolist(), "objects": list(OBJECTS), "q": sums.Q.tolist(),
        "params": {"min_flights": min_flights, "half_decade": aggregate.HALF_DECADE, "h_start_s": aggregate.H_START_S, "cohort_s": cohort_s,
                   "support": support, "draws": run_clock.DRAWS, "n_boot": size, "seed": twoway.SEED, "weight": "one per piece"},
        "counts": {"chunks": len(files), "pieces_with_glide": int((meta["n_glides"] >= aggregate.MIN_GLIDES).sum()), "pieces": int(use.sum()),
                   "flights": int(np.unique(used["flight_id"]).size), "pilots": int(pilot.max() + 1), "blocks": int(blk.max() + 1), "cells": int(len(pilot)),
                   "cohort_pieces": int((used["T"] >= cohort_s).sum()), "no_path_pieces": int((~meta["has_path"] & (meta["n_glides"] >= aggregate.MIN_GLIDES)).sum()),
                   "no_path_time_share": float(meta["T"][(meta["n_glides"] >= aggregate.MIN_GLIDES) & ~meta["has_path"]].sum() / meta["T"][meta["n_glides"] >= aggregate.MIN_GLIDES].sum())},
        "eligible": eligible_by_lag(meta, support),
        "no_path": {"lags": sums.LAGS.tolist(), "pieces": entering.tolist(), "missing": missing.tolist(), "share": (missing / np.maximum(entering, 1)).tolist()},
        "chain": {"lags": lags.tolist(), "pieces": pieces[:len(lags)].tolist(), "flights": flights[:len(lags)].tolist(),
                  "msd": by(10 ** logs, 2), "alpha": by(alpha, 2)},
        "window": {"start": aggregate.H_START_S, "end": int(lags[-1]), "H": by(H, 1),
                   "crest_minus_route_clock": twoway.quote(H[:, 2] - H[:, 1]), "crest_minus_flight": twoway.quote(H[:, 2] - H[:, 0]),
                   "route_clock_minus_flight": twoway.quote(H[:, 1] - H[:, 0])},
        "error": {"route_clock": twoway.quote((route_clock - flight) / flight), "crest_clock": twoway.quote((crest_clock - flight) / flight),
                  "topology": twoway.quote((crest_clock - route_clock) / flight)},
        "zeta": {"lags": sums.LAGS[(sums.LAGS >= aggregate.H_START_S) & (sums.LAGS <= cohort_s)].tolist(), "zeta": by(zeta, 1), "H": by(h_obj, 1), "dev": by(dev, 1)},
        "reference": {"lags": ref["chain"]["lags"][:n], "pieces": ref["chain"]["pieces"][:n], "H": {k: ref["window"]["H"][k] for k in OBJECTS[:2]},
                      "alpha": {k: {"value": ref["chain"]["alpha"][k]["value"][:n], "band": [b[:n] for b in ref["chain"]["alpha"][k]["band"]]} for k in OBJECTS[:2]}},
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, "seconds": time.time() - t0}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    files = pairs()
    res = aggregate_clock(files)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "clock.json").write_text(json.dumps(res))
    c = res["counts"]
    print(f"{len(files)} chunks, {c['pieces']} pieces ({c['no_path_pieces']} without a path), {res['seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
