"""The real clock against the synthetic clock (synclock.py): alpha*(tau) and the structure functions zeta_S(q), with the estimators of
decomposition/aggregate.py (chained MSD*, local slope, zeta on the fixed cohort of the pieces of at least COHORT_S s) for the two clocks
on the same pieces and the same draws of the pilot x block bands, so that a difference has its own band.

The pieces are those of aggregate.py (at least MIN_GLIDES glide). Both clocks come from the cache of run_synclock.py (the real one is
summed again there, at the moments ZQ); the real alpha*_clock and the zeta of its moments in sums.Q must equal those of decomposition.json
(checked). Writes out/full/synclock.json and synclock.pdf.

    common/memguard.sh 1.5 uv run python -m analyses.motion.model.aggregate_synclock
"""

import argparse
import json
import resource
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyses.motion import figstyle as fs
from analyses.motion.decomposition import aggregate, selection, sums, twoway
from analyses.motion.decomposition.figures import AXIS_TAU, BAND_ALPHA, at_guide, curve
from analyses.motion.decomposition.run_objects import CACHE as DECOMPOSITION_CACHE, NAME as DECOMPOSITION_NAME
from analyses.motion.model import synclock as sc
from analyses.motion.model.run_synclock import CACHE, NAME

OUT = Path(__file__).parent / "out" / "full"
OBJECTS = ("real", "syn")
COLOR = {"real": "#009E73", "syn": "#D55E00"}
LABEL = {"real": "real clock", "syn": "synthetic clock"}
TOLERANCE = 1e-9  # the real clock of this pass and of decomposition.json are the same computation


def load(triple):
    """Chunk of the pieces with a glide: the real clock (legs file) and the synthetic clock (chunk of the cache) as two objects."""
    main, real, syn = (np.load(f) for f in triple)
    keep = main["n_glides"] >= aggregate.MIN_GLIDES
    for k in ("flight_id", "piece", "T"):
        assert (main[k][keep] == real[k]).all() and (real[k] == syn[k]).all(), f"the caches disagree on {k} in {triple[2].name}"
    assert (real["n"] == syn["n"]).all()
    return {k: np.concatenate([real[k], syn[k]], 1) for k in ("sum2", "sumq", "hist")} | dict(flight_id=real["flight_id"], T=real["T"], n=real["n"])


def interval_overlap(a, b):
    """Per lag, whether the bands a and b ({"band": [lo, hi]}) overlap."""
    return np.maximum(a["band"][0], b["band"][0]) <= np.minimum(a["band"][1], b["band"][1])


def dip(alpha, lags):
    """The lowest alpha* of each row of `alpha` (rows, lags) and the lag where it is: the point estimate (row 0) and its band."""
    return {"depth": twoway.quote(alpha.min(1)), "lag": twoway.quote(lags[alpha.argmin(1)].astype(float))}


def compare(triples, takeoff, size=twoway.N_BOOT):
    """alpha*, the dip, zeta_S(q) and their differences of the two clocks, with 90% bands."""
    t0 = time.time()
    meta = aggregate.read_meta([t[0] for t in triples])
    keep = meta["n_glides"] >= aggregate.MIN_GLIDES
    meta = {k: v[keep] for k, v in meta.items()}
    block, _ = aggregate.fill_blocks(meta, takeoff)
    cell, pilot, blk = aggregate.cells(meta, block)
    cohort_cells = np.unique(cell[meta["T"] >= aggregate.COHORT_S])
    counts = twoway.counts(pilot, blk, np.random.default_rng(twoway.SEED), size)
    M, Mc, _, pieces, flights = aggregate.stream(triples, cell, cohort_cells, n_objects=len(OBJECTS), load=load, n_q=len(sc.ZQ))
    R, Rc = aggregate.weighted(counts, M, Mc, cohort_cells)
    del M, Mc
    logs = aggregate.chain(R, flights, n_objects=len(OBJECTS))
    lags = aggregate.LAGS[:logs.shape[1]]
    alpha = aggregate.alpha_of(logs)
    zeta, _ = aggregate.structure(Rc, n_objects=len(OBJECTS), n_q=len(sc.ZQ))
    q = np.array(sc.ZQ)
    h_obj = zeta[:, :, sc.ZQ.index(2.0)] / 2
    dev = zeta - q * h_obj[:, :, None]
    each = lambda x, axis: {k: twoway.quote(np.take(x, i, axis=axis)) for i, k in enumerate(OBJECTS)}
    a, diff = each(alpha, 2), alpha[:, :, 1] - alpha[:, :, 0]
    d = twoway.quote(diff)
    worst = int(np.abs(d["value"]).argmax())
    summary = {"max_abs_diff": float(abs(d["value"][worst])), "lag_of_max": int(lags[worst]), "diff_at_max": {"value": d["value"][worst], "band": [d["band"][0][worst], d["band"][1][worst]]},
               "mean_diff": float(np.mean(d["value"])), "mean_abs_diff": float(np.mean(np.abs(d["value"]))),
               "lags_bands_overlap": int(interval_overlap(a["real"], a["syn"]).sum()), "lags": int(len(lags)),
               "lags_diff_band_excludes_zero": int(((np.array(d["band"][0]) > 0) | (np.array(d["band"][1]) < 0)).sum()),
               "dip": {k: dip(alpha[:, :, i], lags) for i, k in enumerate(OBJECTS)},
               "dip_depth_diff": twoway.quote(alpha[:, :, 1].min(1) - alpha[:, :, 0].min(1))}
    return {"lags": lags.tolist(), "pieces": pieces[:len(lags)].tolist(), "flights": flights[:len(lags)].tolist(),
            "counts": {"pieces": int(len(cell)), "flights": int(np.unique(meta["flight_id"]).size), "cohort_pieces": int((meta["T"] >= aggregate.COHORT_S).sum()),
                       "pilots": int(pilot.max() + 1), "blocks": int(blk.max() + 1), "cells": int(len(pilot))},
            "params": {"n_boot": size, "seed": twoway.SEED, "h_start_s": aggregate.H_START_S, "cohort_s": aggregate.COHORT_S, "half_decade": aggregate.HALF_DECADE,
                       "bins": sc.BINS, "x0": sc.X0, "synclock_seed": sc.SEED, "laws": sc.LAWS},
            "alpha": a, "alpha_diff": d, "alpha_summary": summary,
            "q": q.tolist(), "zeta_lags": aggregate.LAGS[(aggregate.LAGS >= aggregate.H_START_S) & (aggregate.LAGS <= aggregate.COHORT_S)].tolist(),
            "zeta": each(zeta, 1), "H_object": each(h_obj, 1), "dev": each(dev, 1), "dev_diff": twoway.quote(dev[:, 1] - dev[:, 0]),
            "zeta_diff": twoway.quote(zeta[:, 1] - zeta[:, 0]), "H_diff": twoway.quote(h_obj[:, 1] - h_obj[:, 0]),
            "seconds": time.time() - t0, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}


def check_stored(res, stored):
    """The largest gap of the real clock of `res` from decomposition.json: alpha* over the lags, zeta over the moments in sums.Q."""
    a = np.abs(np.array(res["alpha"]["real"]["value"]) - np.array(stored["chain"]["alpha"]["clock"]["value"])).max()
    pick = [(res["q"].index(x), list(sums.Q).index(x)) for x in sc.ZQ if x in sums.Q]
    z = max(abs(res["zeta"]["real"]["value"][i] - stored["zeta"]["zeta"]["clock"]["value"][j]) for i, j in pick)
    return {"alpha": float(a), "zeta": float(z), "q": [float(res["q"][i]) for i, _ in pick]}


def end_ratio(folder):
    """S_syn(T) / (v T) over the synthetic clocks: the mean and some quantiles."""
    r = np.concatenate([np.load(f)["end_ratio"] for f in sorted(folder.glob("chunk_*.npz"))])
    return {"mean": float(r.mean()), "std": float(r.std()), "quantiles": dict(zip(("1", "5", "25", "50", "75", "95", "99"), np.quantile(r, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).tolist()))}


def figure(res, path):
    """(a) alpha*_clock of the real and the synthetic clock; (b) zeta_S(q) - q H of both."""
    fs.apply()
    fig, ax = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 2.6), constrained_layout=True)
    lags, q = np.array(res["lags"]), np.array(res["q"])
    at_guide(ax[0])
    for k in OBJECTS:
        curve(ax[0], lags, res["alpha"][k], COLOR[k], LABEL[k])
    ax[0].set(xscale="log", xlabel=AXIS_TAU, ylabel=r"$\alpha^*_{clock}(\tau)$")
    ax[0].legend(frameon=False, loc="lower right")
    at_guide(ax[1], 0.0)
    for k in OBJECTS:
        d = res["dev"][k]
        ax[1].fill_between(q, *d["band"], color=COLOR[k], alpha=BAND_ALPHA, lw=0)
        ax[1].plot(q, d["value"], color=COLOR[k], lw=fs.LW, marker="o", ms=3)
    ax[1].set(xlabel="$q$", ylabel=r"$\zeta_S(q)-qH$")
    fs.letter(ax[0], "a")
    fs.letter(ax[1], "b")
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=CACHE / NAME)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--plot", action="store_true", help="redraw the figure from the JSON")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.plot:
        figure(json.loads((args.out / "synclock.json").read_text()), args.out / "synclock.pdf")
        return
    main_files = sorted((DECOMPOSITION_CACHE / DECOMPOSITION_NAME).glob("chunk_*.npz"))
    real, syn = sorted(args.cache.glob("legs_*.npz")), sorted(args.cache.glob("chunk_*.npz"))
    assert [f.name[-9:] for f in main_files] == [f.name[-9:] for f in real] == [f.name[-9:] for f in syn], "the caches do not have the same chunks"
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    res = compare(list(zip(main_files, real, syn)), takeoff)
    res["model"] = json.loads((args.cache / "model.json").read_text())
    res["end_ratio"] = end_ratio(args.cache)
    res["check"] = check_stored(res, json.loads((Path(aggregate.__file__).parent / "out/full/decomposition.json").read_text()))
    assert res["check"]["alpha"] < TOLERANCE and res["check"]["zeta"] < TOLERANCE, f"the real clock differs from decomposition.json: {res['check']}"
    (args.out / "synclock.json").write_text(json.dumps(res))
    figure(res, args.out / "synclock.pdf")
    s = res["alpha_summary"]
    print(f"{len(main_files)} chunks, {res['counts']['pieces']} pieces, {res['seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB, check {res['check']}", flush=True)
    print(f"max |diff| {s['max_abs_diff']:.4f} at {s['lag_of_max']} s; dip {json.dumps({k: [v['depth']['value'], v['lag']['value']] for k, v in s['dip'].items()})}", flush=True)


if __name__ == "__main__":
    main()
