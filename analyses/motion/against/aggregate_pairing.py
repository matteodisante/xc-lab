"""The aggregation of the pairing cache of run_pairing.py, with the pilot x block bands of twoway.py: the distribution of |d|, the holds,
the share of route length on crest paths of at least pairing.LONG_PATH_M, the pull E[|d(s + PULL_DS_M)| - |d(s)| | |d(s)|] of the routes
against the null routes, and the heading: the distribution and the mean of cos phi (phi between the route and the direction to the nearest
crest point) per bin of |d|. Writes out/pairing.json.

One pass over the chunks reduces the rows of the pieces to sums per (pilot, block) cell; every draw of the bands is then a weighted sum of the
cells. Four blocks of columns are summed: `real` (every route), `paired` (the routes that have a null), `null` (the first null of those) and
`null2` (the second). The pull compares `paired` with `null`; `null2` says whether one null is enough.

    common/memguard.sh 2 uv run python -m analyses.motion.against.aggregate_pairing [--out DIR]
"""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from analyses.motion.against import cells, pairing as P, run_pairing
from analyses.motion.decomposition import aggregate, twoway

OUT = Path(__file__).parent / "out"
BLOCKS = ("real", "paired", "null", "null2")
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
WITHIN_M = (250.0, 500.0, 1000.0)  # m; why: the plan reads the share of the route within these distances of a crest
HOLD_QUANTILES = (0.5, 0.9)  # why: the plan, the median and the 90th percentile of the holds
STEP_M = P.STEP_M
PARALLEL_COS = 0.2  # a step with |cos phi| below this runs along the crest (within 12 deg of its direction); why: two bins of P.COS_EDGES each side of 0


def read_meta(files):
    """flight_id, piece, range, L, has_null of the pieces of the pairing chunks, and pilot, date, block from the route cache."""
    parts = {k: [] for k in ("flight_id", "piece", "range", "L", "has_null", "pilot", "date", "block")}
    for f in files:
        z, r = np.load(f), np.load(run_pairing.ROUTES / f.name)
        assert (z["flight_id"] == r["flight_id"]).all() and (z["piece"] == r["piece"]).all(), f"{f.name}: not the pieces of the route cache"
        for k in parts:
            parts[k].append((z if k in z.files else r)[k])
    return {k: np.concatenate(v) for k, v in parts.items()}


def cell_sums(files, cell, n_cells):
    """(cells, 4 COLUMNS): per cell the sums of the rows of the pieces, in the order of BLOCKS."""
    M, start = np.zeros((n_cells, len(BLOCKS) * P.COLUMNS)), 0
    for f in files:
        z = np.load(f)
        c = cell[start:start + len(z["flight_id"])]
        start += len(c)
        has = z["has_null"][:, None]
        aggregate.add(M, c, np.hstack([z["real"], z["real"] * has, z["null"][:, 0], z["null"][:, 1]]))
    assert start == len(cell)
    return M


def weighted(M, pilot, blk, size=twoway.N_BOOT):
    """Row 0 the sums over every cell, then the stacked draws of twoway.py (`pilot`, `blk`: those of each cell): (1 + 3 size, columns)."""
    counts = twoway.counts(pilot, blk, np.random.default_rng(twoway.SEED), size)
    R = np.empty((1 + len(counts), M.shape[1]))
    R[0] = M.sum(0)
    for a in range(0, len(counts), twoway.CHUNK):
        R[1 + a:1 + a + twoway.CHUNK] = counts[a:a + twoway.CHUNK].astype(float) @ M
    return R


def part(R, block, name):
    """The columns `name` of P.SLICE of the block of R."""
    i = BLOCKS.index(block) * P.COLUMNS
    s = P.SLICE[name]
    return R[:, i + s.start:i + s.stop]


def quote(x):
    """{"value", "band"} of the rows of x: (rows,) gives numbers, (rows, k) lists."""
    x = np.asarray(x, float)
    q = twoway.quote(x.reshape(len(x), -1))
    return q if x.ndim > 1 else {"value": q["value"][0], "band": [q["band"][0][0], q["band"][1][0]]}


def cdf(counts):
    return np.cumsum(counts, axis=1) / counts.sum(axis=1, keepdims=True)


def quantiles(c, edges, qs):
    """The quantiles qs of the distributions with cdf c (rows, bins) at edges[1:], linear inside a bin: (rows, len(qs))."""
    return np.array([[np.interp(q, np.r_[0, row], edges) for q in qs] for row in c])


def distance(R, block):
    """The distribution of |d| of a block: its cdf at the edges, quantiles, shares within WITHIN_M, share on long paths, share in the end runs."""
    c = cdf(part(R, block, "hist"))
    sc = part(R, block, "scalars")
    edge = P.D_EDGES[1:]
    return {"edges": edge.tolist(), "cdf": quote(c), "quantiles": {f"{q:g}": quote(x) for q, x in zip(QUANTILES, quantiles(c, P.D_EDGES, QUANTILES).T)},
            "within": {f"{m:g}": quote(c[:, np.searchsorted(edge, m)]) for m in WITHIN_M}, "long_share": quote(sc[:, 1] / sc[:, 0]),
            "end_run_share": quote(sc[:, 2] / (STEP_M * sc[:, 0])), "points": float(sc[0, 0])}


def holds(R, block):
    """The distribution of the complete holds of a block (m): survival at the edges, the quantiles HOLD_QUANTILES, their number."""
    h = part(R, block, "hold")
    c = cdf(h)
    return {"edges": P.HOLD_EDGES[1:].tolist(), "survival": quote(1 - c), "n": float(h[0].sum()),
            "quantiles": {f"{q:g}": quote(x) for q, x in zip(HOLD_QUANTILES, quantiles(c, P.HOLD_EDGES, HOLD_QUANTILES).T)}}


def pull(R, block):
    """E[|d(s + PULL_DS_M)| - |d(s)| | |d(s)| in the bin] of a block (m), per bin of P.PULL_EDGES, and the number of origins."""
    n = part(R, block, "pull_n")
    with np.errstate(divide="ignore", invalid="ignore"):
        return part(R, block, "pull_sum") / n, n


def heading(R, block):
    """Per bin of P.PULL_EDGES of |d|: the mean of cos phi, and the share of the steps in each bin of P.COS_EDGES, (rows, bins, N_C)."""
    h = part(R, block, "head").reshape(len(R), P.N_P, P.N_C)
    n = h.sum(2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return part(R, block, "head_sum") / n, h / n[:, :, None]


def parallel(dist):
    """The share of the steps with |cos phi| < PARALLEL_COS, per bin of |d|: (rows, bins)."""
    centre = (P.COS_EDGES[1:] + P.COS_EDGES[:-1]) / 2
    return dist[:, :, np.abs(centre) < PARALLEL_COS].sum(2)


def aggregate_pairing(files, size=twoway.N_BOOT):
    t0 = time.time()
    meta = read_meta(files)
    cell, pilot, blk = cells.piece_cells(meta)
    R = weighted(cell_sums(files, cell, len(pilot)), pilot, blk, size)
    real, null, null2 = pull(R, "paired")[0], pull(R, "null")[0], pull(R, "null2")[0]
    n_paired = pull(R, "paired")[1]
    (cos_real, dist_real), (cos_null, dist_null) = heading(R, "paired"), heading(R, "null")
    sc = part(R, "real", "scalars")[0, 0] * STEP_M
    miss = ~meta["has_null"]
    return {
        "cache": str(run_pairing.CACHE / run_pairing.NAME),
        "params": {"hold_min_m": P.HOLD_MIN_M, "pull_ds_m": P.PULL_DS_M, "long_path_m": P.LONG_PATH_M, "max_tries": P.MAX_TRIES, "min_mask": P.MIN_MASK,
                   "n_null": run_pairing.N_NULL, "n_boot": size, "seed": twoway.SEED, "step_m": STEP_M},
        "counts": {"pieces": int(len(cell)), "flights": int(np.unique(meta["flight_id"]).size), "pilots": int(len(np.unique(meta["pilot"]))),
                   "blocks": int(blk.max() + 1), "cells": int(len(pilot)), "route_km": float(sc / 1e3), "no_null_pieces": int(miss.sum()),
                   "no_null_piece_share": float(miss.mean()), "no_null_length_share": float(meta["L"][miss].sum() / meta["L"].sum())},
        "distance": {b: distance(R, b) for b in BLOCKS},
        "holds": {b: holds(R, b) for b in ("real", "paired", "null")},
        "pull": {"edges": P.PULL_EDGES.tolist(), "origins": quote(n_paired), "real": quote(real), "null": quote(null), "null2": quote(null2),
                 "diff": quote(real - null), "diff2": quote(real - null2), "null_gap": quote(null - null2)},
        "heading": {"edges": P.PULL_EDGES.tolist(), "cos_edges": P.COS_EDGES.tolist(), "parallel_cos": PARALLEL_COS,
                    "real": quote(cos_real), "null": quote(cos_null), "diff": quote(cos_real - cos_null),
                    "parallel_real": quote(parallel(dist_real)), "parallel_null": quote(parallel(dist_null)),
                    "dist_real": quote(dist_real.reshape(len(R), -1)), "dist_null": quote(dist_null.reshape(len(R), -1))},
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, "seconds": time.time() - t0}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    files = [f for f in sorted((run_pairing.CACHE / run_pairing.NAME).glob("chunk_*.npz")) if not f.name.startswith("._")]
    res = aggregate_pairing(files)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "pairing.json").write_text(json.dumps(res))
    print(f"{len(files)} chunks, {res['counts']['pieces']} pieces, {res['seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
