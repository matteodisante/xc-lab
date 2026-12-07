"""Route + other clock against route + clock: alpha*(tau), H and zeta(q), as decomposition/aggregate.py, for the two objects on the same
pieces and the same draws of the pilot x block bands, so that a difference has its own band.

The pieces are those of aggregate.py (at least MIN_GLIDES glide), route + clock from the decomposition cache and route + other clock from
the cache of run_other.py. Writes out/full/other_clock.json; the route + clock curves must equal those of decomposition.json (checked).
`--subset <prefix>` keeps the pieces whose `range` label is the prefix or under it (the donors of the run are those of its population, so
`plain` or `coast`, not a region, is the natural subset), compares with the decomposition.json of the same subset and writes to
out/<mode>/<subset>/ (selection.out_dir).

    common/memguard.sh 1.5 uv run python -m analyses.motion.model.aggregate_other
"""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.decomposition import aggregate, selection, sums, twoway
from analyses.motion.decomposition.run_objects import CACHE as DECOMPOSITION_CACHE, NAME as DECOMPOSITION_NAME
from analyses.motion.model import other_clock as oc
from analyses.motion.model.run_other import CACHE, NAME

OUT = Path(__file__).parent / "out" / "full"
OBJECTS = ("route_clock", "other_clock")
RC = 0  # the index of route + clock among OBJECTS
TOLERANCE = 1e-9  # the route + clock of this pass and of decomposition.json are the same computation


def load_pair(pair):
    """Chunk of the pieces with a glide: route + clock of the decomposition chunk and route + other clock of the chunk of run_other.py,
    stacked as two objects. The caches of the mountain other clock were made with 4 histogram lags, the decomposition ones have a fifth (10 000 s):
    the lags of the other clock are the first ones."""
    a, b = np.load(pair[0]), np.load(pair[1])
    keep = a["n_glides"] >= aggregate.MIN_GLIDES
    for k in ("flight_id", "piece", "T"):
        assert (a[k][keep] == b[k]).all(), f"the caches disagree on {k} in {pair[1].name}"
    assert (a["n"][keep] == b["n"]).all()
    rc = aggregate.INDEX["route_clock"]
    return dict(flight_id=b["flight_id"], T=b["T"], n=b["n"], sum2=np.concatenate([a["sum2"][keep][:, [rc]], b["sum2"]], 1),
                sumq=np.concatenate([a["sumq"][keep][:, [rc]], b["sumq"]], 1), hist=np.concatenate([a["hist"][keep][:, [rc], :b["hist"].shape[2]], b["hist"]], 1))


def donor_summary(folder):
    """The duration classes and the stretch T_donor / T of the donors, from donors.npz."""
    z = np.load(folder / "donors.npz")
    size, ratio = np.bincount(z["cls"]), z["T"][z["donor"]] / z["T"]
    return {"classes": int(len(size)), "size_min": int(size.min()), "size_max": int(size.max()), "class_ratio": oc.CLASS_RATIO, "min_class": oc.MIN_CLASS,
            "stretch_quantiles": dict(zip(("1", "5", "50", "95", "99"), np.quantile(ratio, [0.01, 0.05, 0.5, 0.95, 0.99]).tolist())),
            "pieces": int(size.sum())}


def compare(main_files, other_files, takeoff, size=twoway.N_BOOT, subset=None):
    """alpha*, H, zeta(q) of the two objects and their differences, with 90% bands (`subset`: the pieces whose `range` label is this
    prefix or under it)."""
    t0 = time.time()
    meta = aggregate.read_meta(main_files, ("range",) if subset else ())
    keep = meta["n_glides"] >= aggregate.MIN_GLIDES
    meta = {k: v[keep] for k, v in meta.items()}
    inside = selection.in_subset(meta["range"], subset) if subset else np.ones(len(meta["T"]), bool)
    block, _ = aggregate.fill_blocks(meta, takeoff)
    cell, pilot, blk = aggregate.cells_inside(meta, block, inside)
    cohort_cells = np.unique(cell[(meta["T"] >= aggregate.COHORT_S) & inside])
    counts = twoway.counts(pilot, blk, np.random.default_rng(twoway.SEED), size)
    M, Mc, _, pieces, flights = aggregate.stream(list(zip(main_files, other_files)), cell, cohort_cells, n_objects=len(OBJECTS), load=load_pair)
    R, Rc = aggregate.weighted(counts, M, Mc, cohort_cells)
    del M, Mc
    logs = aggregate.chain(R, flights, n_objects=len(OBJECTS))
    lags = aggregate.LAGS[:logs.shape[1]]
    alpha = aggregate.alpha_of(logs)
    H = 0.5 * np.einsum("l,rlo->ro", aggregate.fit_weights(lags, lags >= aggregate.H_START_S), logs)
    zeta, _ = aggregate.structure(Rc, n_objects=len(OBJECTS))
    q = np.array(sums.Q)
    h_obj = zeta[:, :, list(sums.Q).index(2.0)] / 2
    dev = zeta - q * h_obj[:, :, None]
    each = lambda x, axis: {k: twoway.quote(np.take(x, i, axis=axis)) for i, k in enumerate(OBJECTS)}
    return {"lags": lags.tolist(), "pieces": pieces[:len(lags)].tolist(), "flights": flights[:len(lags)].tolist(),
            **({"selection": {"mode": selection.MODE, "subset": subset}} if subset or selection.MODE != "mountain" else {}),
            "counts": {"pieces": int(inside.sum()), "flights": int(np.unique(meta["flight_id"][inside]).size),
                       "cohort_pieces": int(((meta["T"] >= aggregate.COHORT_S) & inside).sum()),
                       "pilots": int(pilot.max() + 1), "blocks": int(blk.max() + 1), "cells": int(len(pilot))},
            "params": {"n_boot": size, "seed": twoway.SEED, "h_start_s": aggregate.H_START_S, "cohort_s": aggregate.COHORT_S, "draws_per_piece": 1},
            "alpha": each(alpha, 2), "alpha_diff": twoway.quote(alpha[:, :, 1] - alpha[:, :, RC]),
            "H": each(H, 1), "H_diff": twoway.quote(H[:, 1] - H[:, RC]),
            "q": q.tolist(), "zeta_lags": aggregate.LAGS[(aggregate.LAGS >= aggregate.H_START_S) & (aggregate.LAGS <= aggregate.COHORT_S)].tolist(),
            "zeta": each(zeta, 1), "H_object": each(h_obj, 1), "dev": each(dev, 1), "dev_diff": twoway.quote(dev[:, 1] - dev[:, RC]),
            "seconds": time.time() - t0, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=CACHE / NAME)
    p.add_argument("--out", type=Path, help="output folder; default selection.out_dir (out/full for the mountain without subset)")
    p.add_argument("--subset", help="keep the pieces whose range label is this prefix or under it (alps, plain, coast, ...)")
    args = p.parse_args()
    args.out = args.out or selection.out_dir(OUT.parent, args.subset)
    other = sorted(args.cache.glob("chunk_*.npz"))
    main_files = sorted((DECOMPOSITION_CACHE / DECOMPOSITION_NAME).glob("chunk_*.npz"))
    assert [f.name for f in other] == [f.name for f in main_files], "the caches do not have the same chunks"
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    res = compare(main_files, other, takeoff, subset=args.subset)
    res["donors"] = donor_summary(args.cache)
    data = json.loads((selection.out_dir(Path(aggregate.__file__).parent / "out", args.subset) / "decomposition.json").read_text())["chain"]["alpha"]["route_clock"]
    gap = np.abs(np.array(res["alpha"]["route_clock"]["value"]) - np.array(data["value"])).max()
    assert gap < TOLERANCE, f"route + clock differs from decomposition.json by {gap}"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "other_clock.json").write_text(json.dumps(res))
    print(f"{len(other)} chunks, {res['counts']['pieces']} pieces, {res['seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB, route + clock gap {gap:.1e}", flush=True)


if __name__ == "__main__":
    main()
