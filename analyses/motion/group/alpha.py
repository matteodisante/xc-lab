"""alpha*(tau) of route + clock, of the real flight and of the route at uniform speed of S, A and G, and the gaps G - A, S - A and A - S, from the cache of run_group.py.

The chained MSD* and alpha* of step 1 (decomposition/aggregate.py: each step on the pieces that reach its second lag, one weight per
stretch, a stretch enters the lag tau when T >= tau / 0.8), on each population apart, up to the last lag at which the population keeps
MIN_FLIGHTS flights. The bands are the pilot x block draws of twoway.py, the same draws for the three populations, so a gap has its
own band. Writes out/full/alpha.json and alpha_draws.npz (the rows of alpha*: row 0 the estimate, then the draws; keys S, A, G for route + clock,
<pop>_flight, <pop>_route). In alpha.json `alpha` and `gap` are route + clock (as before), `alpha_flight`, `alpha_route`, `gap_flight`, `gap_route` the others
(caches made before the departure step have only route + clock). Option `--opening <class>` as load.py.

    common/memguard.sh 2 uv run python -m analyses.motion.group.alpha
"""

import numpy as np

from analyses.motion.decomposition import aggregate, sums, twoway
from analyses.motion.group import load
from analyses.motion.group import populations as pop
from analyses.motion.group import run_group

LAGS = sums.LAGS
GAPS = (("G", "A"), ("S", "A"), ("A", "S"))  # G - A, S - A and A - S
OBJECTS = (("", "route_clock", "sum2"), ("_flight", "flight", "sum2_flight"), ("_route", "route", "sum2_route"))  # key suffix, object, array of the cache
AT = (300, 1000, 3000)  # s; the lags the note reads, taken at the nearest lag of the grid
PEAK_RANGE = (500, 3000)  # s; why: the gap G - A peaks near 1000 s (group story); the search is kept in this range, away from the short lags


def stretch_sums(f):
    """The chunk as aggregate.stream reads it: sum2 as (stretches, objects, lags), the objects of OBJECTS that the chunk holds."""
    z = np.load(f)
    return {"flight_id": z["flight_id"], "n": z["n"], "T": z["T"], "sum2": np.stack([z[a] for _, _, a in OBJECTS if a in z.files], 1)}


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
    if not ok.any():  # a subset that never reaches the window
        return None
    j = np.flatnonzero(ok)[int(np.argmax(value[ok]))]
    return {"lag": int(lags[j]), "value": float(value[j]), "band": [gap["band"][0][j], gap["band"][1][j]]}


def main():
    fl = load.files()
    meta = load.read_meta(fl)
    cell, pilot, block, counts = load.cells(meta)
    n_obj = len([a for _, _, a in OBJECTS if a in np.load(fl[0]).files])
    objs = OBJECTS[:n_obj]
    per, draws = {}, {}
    for i, k in enumerate(pop.NAMES):
        logs, pieces, flights = chain(fl, load.only(meta, cell, i), counts, len(pilot), n_objects=n_obj)
        alpha = aggregate.alpha_of(logs)
        K = alpha.shape[1]
        per[k] = {"lags": LAGS[:K].tolist(), "pieces": pieces[:K].tolist(), "flights": flights[:K].tolist(), "last_lag": int(LAGS[K - 1])}
        for o, (suffix, _, _) in enumerate(objs):
            draws[k + suffix] = alpha[:, :, o]
            per[k]["alpha" + suffix] = twoway.quote(alpha[:, :, o])
    res = {"run": run_group.totals(fl[0].parent), "counts": load.counts_by_population(meta), "cells": {"pilots": int(pilot.max() + 1), "blocks": int(block.max() + 1), "cells": len(pilot)},
           "params": {"min_flights": load.MIN_FLIGHTS, "support": load.SUPPORT, "n_boot": load.N_BOOT, "seed": twoway.SEED, "peak_range": PEAK_RANGE,
                      "objects": [o for _, o, _ in objs]},
           "population": per, "gap": {}}
    for suffix, _, _ in objs:
        res["gap" + suffix] = {}
        for a, b in GAPS:
            K = min(len(per[a]["lags"]), len(per[b]["lags"]))
            gap = twoway.quote(draws[a + suffix][:, :K] - draws[b + suffix][:, :K])
            res["gap" + suffix][f"{a}-{b}"] = {"lags": LAGS[:K].tolist(), "gap": gap, "peak": peak(LAGS[:K], gap),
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
