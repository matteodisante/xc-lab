"""alpha*(tau) of route + clock of S, A and G, and the gaps G - A and A - S, from the cache of run_group.py.

The chained MSD* and alpha* of step 1 (decomposition/aggregate.py: each step on the pieces that reach its second lag, one weight per
stretch, a stretch enters the lag tau when T >= tau / 0.8), on each population apart, up to the last lag at which the population keeps
MIN_FLIGHTS flights. The bands are the pilot x block draws of twoway.py, the same draws for the three populations, so a gap has its
own band. Writes out/full/alpha.json and alpha_draws.npz (the rows of alpha*: row 0 the estimate, then the draws).

    common/memguard.sh 2 uv run python -m analyses.motion.group.alpha
"""

import numpy as np

from analyses.motion.decomposition import aggregate, sums, twoway
from analyses.motion.group import load
from analyses.motion.group import populations as pop
from analyses.motion.group import run_group

LAGS = sums.LAGS
GAPS = (("G", "A"), ("S", "A"))  # G - A and S - A
AT = (300, 1000, 3000)  # s; the lags the note reads, taken at the nearest lag of the grid
PEAK_RANGE = (500, 3000)  # s; why: the gap G - A peaks near 1000 s (group story); the search is kept in this range, away from the short lags


def stretch_sums(f):
    """The chunk as aggregate.stream reads it: sum2 as (stretches, 1 object, lags)."""
    z = np.load(f)
    return {"flight_id": z["flight_id"], "n": z["n"], "T": z["T"], "sum2": z["sum2"][:, None, :]}


def chain(files, cell, counts, n_cells, load_chunk=stretch_sums, n_objects=1):
    """(log10 MSD* rows (draws, lags, objects), stretches and flights entering each lag) of the stretches of `cell` (-1: left out)."""
    M, Mc, _, pieces, flights = aggregate.stream(files, cell, np.empty(0, int), np.inf, load.SUPPORT, n_cells, n_objects, load_chunk)
    R, _ = aggregate.weighted(counts, M, Mc, np.empty(0, int))
    return aggregate.chain(R, flights, load.MIN_FLIGHTS, n_objects), pieces, flights


def nearest(lags, tau):
    """Index of the lag nearest to tau on a log scale."""
    return int(np.argmin(np.abs(np.log(np.asarray(lags, float)) - np.log(tau))))


def peak(lags, gap, window=PEAK_RANGE):
    """(lag, value) of the largest value of the quote `gap` ({"value", "band"}) over the lags inside `window`."""
    value, lags = np.asarray(gap["value"]), np.asarray(lags)
    ok = (lags >= window[0]) & (lags <= window[1])
    j = np.flatnonzero(ok)[int(np.argmax(value[ok]))]
    return {"lag": int(lags[j]), "value": float(value[j]), "band": [gap["band"][0][j], gap["band"][1][j]]}


def main():
    fl = load.files()
    meta = load.read_meta(fl)
    cell, pilot, block, counts = load.cells(meta)
    per, draws = {}, {}
    for i, k in enumerate(pop.NAMES):
        logs, pieces, flights = chain(fl, load.only(meta, cell, i), counts, len(pilot))
        alpha = aggregate.alpha_of(logs)[:, :, 0]
        K = alpha.shape[1]
        draws[k] = alpha
        per[k] = {"lags": LAGS[:K].tolist(), "pieces": pieces[:K].tolist(), "flights": flights[:K].tolist(), "alpha": twoway.quote(alpha),
                  "last_lag": int(LAGS[K - 1])}
    res = {"run": run_group.totals(fl[0].parent), "counts": load.counts_by_population(meta), "cells": {"pilots": int(pilot.max() + 1), "blocks": int(block.max() + 1), "cells": len(pilot)},
           "params": {"min_flights": load.MIN_FLIGHTS, "support": load.SUPPORT, "n_boot": load.N_BOOT, "seed": twoway.SEED, "peak_range": PEAK_RANGE},
           "population": per, "gap": {}}
    for a, b in GAPS:
        K = min(len(per[a]["lags"]), len(per[b]["lags"]))
        gap = twoway.quote(draws[a][:, :K] - draws[b][:, :K])
        res["gap"][f"{a}-{b}"] = {"lags": LAGS[:K].tolist(), "gap": gap, "peak": peak(LAGS[:K], gap),
                                  "at": {str(t): {"lag": int(LAGS[nearest(LAGS[:K], t)]), "value": gap["value"][nearest(LAGS[:K], t)],
                                                  "band": [gap["band"][0][nearest(LAGS[:K], t)], gap["band"][1][nearest(LAGS[:K], t)]]} for t in AT}}
    load.write("alpha.json", res)
    np.savez(load.OUT / "alpha_draws.npz", **draws)
    for k in pop.NAMES:
        print(k, res["counts"][k], "last lag", per[k]["last_lag"])
    for g, v in res["gap"].items():
        print(g, "peak", v["peak"], {t: round(x["value"], 4) for t, x in v["at"].items()})


if __name__ == "__main__":
    main()
