"""The aggregation of the per-piece cache of run_objects.py, with the pilot x block bands of twoway.py.

Per object (flight, route + clock, route, clock, stasis + jump):
  - the chained MSD* and alpha* of groups/cohorts.chained: MSD* at the first lag is the mean over the pieces that
    reach it; each step tau_k -> tau_{k+1} multiplies it by the ratio of the means of the two lags on the pieces with
    T >= tau_{k+1}. One weight per piece, the per-piece MSD being its sum over the n(tau) origins divided by n(tau).
    alpha* = half the slope of log MSD* against log tau, in the window of +-HALF_DECADE of each lag (groups/tamsd.local_h);
  - H: one fit of MSD* on the lags from H_START_S to the end of the chain, common to every object;
  - on the fixed cohort of the pieces with T >= COHORT_S: the structure functions S_q(tau), the mean over the cohort
    of the per-piece mean of |d / v|^q (the cohort is fixed, so the chain is the plain mean), zeta(q) the slope of
    log S_q against log tau from H_START_S to COHORT_S, and the histograms of log10(|d| / v) rescaled by H_object.

One pass over the chunks reduces the pieces to sums per (pilot, block) cell; every draw of the bands is then a weighted
sum of the cells. Writes out/full/decomposition.json.

    common/memguard.sh 1.5 uv run python -m analyses.motion.decomposition.aggregate
"""

import argparse
import json
import resource
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from analyses.motion.decomposition import selection, sums, twoway
from analyses.motion.decomposition.objects import OBJECTS
from analyses.motion.decomposition.run_objects import CACHE, NAME

OUT = Path(__file__).parent / "out" / "full"
MAIN = OBJECTS[:4]  # flight, route + clock, route, clock; stasis + jump is the foil of the chords
LAGS = sums.LAGS
MIN_FLIGHTS = 100  # flights a lag must keep: groups/longlags.MIN_FLIGHTS (flights, not pieces)
SUPPORT = 1.0  # a piece enters the lag tau when T >= tau / SUPPORT; why: plan, every piece is used up to its length (groups/tamsd.py: 0.8)
HALF_DECADE = 0.25  # groups/tamsd.HALF_DECADE: the window of alpha*
H_START_S = 60  # s; why: plan, past one turn of a spiral
COHORT_S = 3600  # s; why: plan, "Beyond H" reads the pieces that cover 1 h
GRID_STEP = 0.01  # the step of the common grid on which the rescaled densities are compared
SITE_KIND = ("run", "site-day", "day", "alone")  # how the block of a piece was found


def read_meta(files):
    """The columns of the pieces that the cells and the cohort need, over the chunks."""
    cols = ("flight_id", "pilot", "date", "block", "T")
    parts = {k: [] for k in cols}
    for f in files:
        z = np.load(f)
        for k in cols:
            parts[k].append(z[k])
    return {k: np.concatenate(v) for k, v in parts.items()}


def fill_blocks(meta, takeoff):
    """The blocks of the pieces whose flight is outside the grouping run (block -1), from the catalogue: one block per
    take-off site and day, per day when the catalogue names no site, a block of its own when it has no date either.
    `takeoff`: Series of the site name by flight id. New codes follow the largest block of the run.
    Returns the blocks and, per piece, the index in SITE_KIND of how its block was found."""
    block, kind = meta["block"].copy(), np.zeros(len(meta["block"]), int)
    out = block < 0
    site = pd.Series(meta["flight_id"][out]).map(takeoff).fillna("").astype(str).str.strip().str.lower().tolist()
    date, fid = meta["date"][out].tolist(), meta["flight_id"][out].tolist()
    k = np.array([1 if s else 2 if d else 3 for s, d in zip(site, date)], int)
    key = [f"{s}|{d}" if s else d if d else f"flight {f}" for s, d, f in zip(site, date, fid)]
    block[out] = np.unique(key, return_inverse=True)[1].ravel() + block.max() + 1
    kind[out] = k
    return block, kind


def cells(meta, block):
    """The cell of every piece, and the dense pilot and block code of every cell."""
    pilot = np.unique(meta["pilot"], return_inverse=True)[1]
    return twoway.cell_codes(pilot, np.unique(block, return_inverse=True)[1])


def stream(files, cell, cohort_cells, cohort_s=COHORT_S, support=SUPPORT):
    """One pass over the chunks (in the order of `cell`, the cell of each piece). Returns
      M       (cells, columns): per cell, F the sum over the pieces of their MSD at the first lag, NF their number, and for
              every step k the sums at lag k (A) and k + 1 (B) over the pieces that reach k + 1, per object;
      Mc      (cohort cells, columns): per cohort cell, their number and the sum of the per-piece mean of |d / v|^q at
              every lag up to cohort_s, per object and q;
      hist    (objects, HIST_TAUS, bins): sum over the cohort pieces of their histograms, each normalised to 1;
      pieces, flights  at every lag: those that enter it (T >= lag / support)."""
    K, O, Q = len(LAGS), len(OBJECTS), len(sums.Q)
    Lz = int((LAGS <= cohort_s).sum())
    n_cells = cell.max() + 1
    M = np.zeros((n_cells, O + 1 + 2 * (K - 1) * O))
    Mc = np.zeros((len(cohort_cells), 1 + O * Q * Lz))
    hist = np.zeros((O, len(sums.HIST_TAUS), sums.N_BINS))
    cohort_index = np.full(n_cells, -1)
    cohort_index[cohort_cells] = np.arange(len(cohort_cells))
    pieces, flights, start = np.zeros(K, int), np.zeros(K, int), 0
    for f in files:
        z = np.load(f)
        n, P = z["n"], len(z["flight_id"])
        if P == 0:
            continue
        c, ok = cell[start:start + P], (n > 0) & (z["T"][:, None] >= LAGS / support)
        start += P
        value = z["sum2"] / np.maximum(n, 1)[:, None, :]  # (P, objects, lags): the MSD of the piece
        steps = ok[:, 1:, None]
        X = np.hstack([value[:, :, 0] * ok[:, :1], ok[:, :1],
                       (np.transpose(value[:, :, :-1], (0, 2, 1)) * steps).reshape(P, -1),
                       (np.transpose(value[:, :, 1:], (0, 2, 1)) * steps).reshape(P, -1)])
        add(M, c, X)
        pieces += ok.sum(0)
        flights += [np.unique(z["flight_id"][ok[:, j]]).size for j in range(K)]
        cohort = z["T"] >= cohort_s
        if cohort.any():
            q = z["sumq"][cohort][..., :Lz] / n[cohort][:, None, None, :Lz]
            add(Mc, cohort_index[c[cohort]], np.hstack([np.ones((cohort.sum(), 1)), q.reshape(cohort.sum(), -1)]))
            h = z["hist"][cohort].astype(float)
            hist += (h / h.sum(-1, keepdims=True)).sum(0)
    assert start == len(cell), "the chunks and the metadata disagree"
    return M, Mc, hist, pieces, flights


def add(M, cell, X):
    """M[cell] += X, the rows of X added into the rows of M that share a cell."""
    used, k = np.unique(cell, return_inverse=True)
    M[used] += csr_matrix((np.ones(len(cell)), (k, np.arange(len(cell)))), shape=(len(used), len(cell))) @ X


def weighted(counts, M, Mc, cohort_cells):
    """Row 0 the sums over every cell (the point estimate), then one row per draw of `counts`: the cells weighted by
    their count. For M and, over the cohort cells, for Mc."""
    rows = 1 + len(counts)
    R, Rc = np.empty((rows, M.shape[1])), np.empty((rows, Mc.shape[1]))
    for a in range(-1, len(counts), twoway.CHUNK):
        w = counts[max(a, 0):a + twoway.CHUNK].astype(float)
        if a < 0:
            w = np.vstack([np.ones((1, M.shape[0])), w])
        R[a + 1:a + 1 + len(w)] = w @ M
        Rc[a + 1:a + 1 + len(w)] = w[:, cohort_cells] @ Mc
    return R, Rc


def fit_weights(lags, mask):
    """w with w @ log10(y) the least-squares slope of log10(y[mask]) against log10(lags[mask]), equal weight per lag."""
    d = np.log10(lags[mask]) - np.log10(lags[mask]).mean()
    w = np.zeros(len(lags))
    w[mask] = d / (d @ d)
    return w


def local_weights(lags):
    """The rows w of fit_weights for the window of each lag: within HALF_DECADE, or the 3 nearest (groups/tamsd.local_h)."""
    x, rows = np.log10(lags), []
    for c in x:
        near = np.abs(x - c) <= HALF_DECADE + 1e-9
        if near.sum() < 3:
            near = np.isin(np.arange(len(x)), np.argsort(np.abs(x - c), kind="stable")[:3])
        rows.append(fit_weights(lags, near))
    return np.array(rows)


def chain(R, flights, min_flights=MIN_FLIGHTS):
    """log10 MSD* of the rows of R, (rows, lags, objects), up to the last lag that keeps min_flights flights: the first
    lag, then each step is added as the ratio of the sums of its two lags on the pieces that reach the second."""
    O = len(OBJECTS)
    K = len(flights)
    rows = len(R)
    A = R[:, O + 1:O + 1 + (K - 1) * O].reshape(rows, K - 1, O)
    B = R[:, O + 1 + (K - 1) * O:].reshape(rows, K - 1, O)
    ok = flights[1:] >= min_flights
    steps = len(ok) if ok.all() else int(np.argmin(ok))
    with np.errstate(divide="ignore", invalid="ignore"):
        first = np.log10(R[:, :O] / R[:, [O]])
        step = np.log10(B[:, :steps] / A[:, :steps])
    return np.cumsum(np.concatenate([first[:, None], step], axis=1), axis=1)


def structure(Rc, cohort_s=COHORT_S):
    """zeta(q) and log10 S_q of the rows of Rc: (rows, objects, q) and (rows, objects, q, lags), on the lags from
    H_START_S to cohort_s."""
    O, Q = len(OBJECTS), len(sums.Q)
    Lz = (Rc.shape[1] - 1) // (O * Q)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_s = np.log10(Rc[:, 1:].reshape(len(Rc), O, Q, Lz) / Rc[:, [0]][:, :, None, None])
    zl = LAGS[:Lz]
    win = (zl >= H_START_S) & (zl <= cohort_s)
    return np.einsum("l,roql->roq", fit_weights(zl, win), log_s), log_s


def collapse(hist, h, taus=sums.HIST_TAUS):
    """The histograms of one object (len(taus), bins), summed over the cohort pieces and normalised to 1 per piece, as
    densities of log10(|d| / v) - h log10(tau) on a common grid, with the largest gap between the densities of two lags
    (sup |f_i - f_j| over the peak density) and between their distribution functions (sup |F_i - F_j|)."""
    edges = sums.HIST_LO + sums.HIST_W * np.arange(sums.N_BINS + 1)
    shift = h * np.log10(np.asarray(taus, float))[:, None]
    centre, total = (edges[:-1] + edges[1:]) / 2 - shift, hist.sum(1, keepdims=True)
    grid = np.arange(np.floor(centre.min()), np.ceil(centre.max()) + GRID_STEP, GRID_STEP)
    f = np.array([np.interp(grid, c, d / sums.HIST_W, left=0, right=0) for c, d in zip(centre, hist / total)])
    F = np.array([np.interp(grid, edges[1:] - s, np.cumsum(d), left=0, right=1) for s, d in zip(shift[:, 0], hist / total)])
    pairs = list(combinations(range(len(taus)), 2))
    return {"H": float(h), "taus": list(taus), "x": grid.tolist(), "density": f.tolist(),
            "sup_density": max(np.abs(f[i] - f[j]).max() for i, j in pairs) / f.max(),
            "ks": max(np.abs(F[i] - F[j]).max() for i, j in pairs)}


def aggregate(files, takeoff, size=twoway.N_BOOT, min_flights=MIN_FLIGHTS, cohort_s=COHORT_S, support=SUPPORT):
    """Everything of the module from the chunks of the cache; `takeoff`: Series of the take-off site by flight id."""
    t0 = time.time()
    meta = read_meta(files)
    block, kind = fill_blocks(meta, takeoff)
    cell, pilot, blk = cells(meta, block)
    cohort_cells = np.unique(cell[meta["T"] >= cohort_s])
    counts = twoway.counts(pilot, blk, np.random.default_rng(twoway.SEED), size)
    M, Mc, hist, pieces, flights = stream(files, cell, cohort_cells, cohort_s, support)
    R, Rc = weighted(counts, M, Mc, cohort_cells)
    del M, Mc

    logs = chain(R, flights, min_flights)  # (rows, lags, objects)
    lags = LAGS[:logs.shape[1]]
    alpha = 0.5 * np.einsum("jl,rlo->rjo", local_weights(lags), logs)
    window = (lags >= H_START_S)
    H = 0.5 * np.einsum("l,rlo->ro", fit_weights(lags, window), logs)
    o = {name: i for i, name in enumerate(OBJECTS)}
    clock, rc, route, flight = (alpha[:, :, o[k]] for k in ("clock", "route_clock", "route", "flight"))
    product = route * clock  # h = alpha*_clock: the clock MSD goes as tau^(2 h), so its half-slope is h
    zeta, _ = structure(Rc, cohort_s)
    h_obj = zeta[:, :, list(sums.Q).index(2.0)] / 2
    dev = zeta - np.array(sums.Q) * h_obj[:, :, None]

    by = lambda x, axis: {k: twoway.quote(np.take(x, o[k], axis=axis)) for k in OBJECTS}  # a quote per object
    flights_all = np.unique(meta["flight_id"]).size
    cohort = meta["T"] >= cohort_s
    out_run = meta["block"] < 0
    res = {
        "cache": str(CACHE / NAME), "lags": LAGS.tolist(), "objects": list(OBJECTS), "q": sums.Q.tolist(),
        "params": {"min_flights": min_flights, "half_decade": HALF_DECADE, "h_start_s": H_START_S, "cohort_s": cohort_s, "support": support,
                   "n_boot": size, "seed": twoway.SEED, "weight": "one per piece"},
        "counts": {"pieces": int(len(cell)), "flights": int(flights_all), "pilots": int(pilot.max() + 1), "blocks": int(blk.max() + 1),
                   "cells": int(len(pilot)), "cohort_pieces": int(cohort.sum()), "cohort_flights": int(np.unique(meta["flight_id"][cohort]).size),
                   "outside_run_pieces": int(out_run.sum()),
                   "outside_run_flights": int(np.unique(meta["flight_id"][out_run]).size),
                   "block_kind_flights": {k: int(np.unique(meta["flight_id"][kind == i]).size) for i, k in enumerate(SITE_KIND)},
                   "block_kind_pieces": {k: int((kind == i).sum()) for i, k in enumerate(SITE_KIND)}},
        "chain": {"lags": lags.tolist(), "pieces": pieces[:len(lags)].tolist(), "flights": flights[:len(lags)].tolist(),
                  "msd": by(10 ** logs, 2), "alpha": by(alpha, 2)},
        "window": {"start": H_START_S, "end": int(lags[-1]), "lags": lags[window].tolist(), "H": by(H, 1)},
        "clock": {"h": twoway.quote(clock), "product": twoway.quote(product), "route_clock": twoway.quote(rc),
                  "product_minus_route_clock": twoway.quote(product - rc), "chord_error": twoway.quote((rc - flight) / flight)},
        "zeta": {"lags": LAGS[(LAGS >= H_START_S) & (LAGS <= cohort_s)].tolist(), "zeta": by(zeta, 1), "H": by(h_obj, 1), "dev": by(dev, 1)},
        "collapse": {k: collapse(hist[o[k]], h_obj[0, o[k]]) for k in MAIN},
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, "seconds": time.time() - t0,
    }
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--support", type=float, default=SUPPORT, help="a piece enters the lag tau when T >= tau / support")
    args = p.parse_args()
    files = sorted((CACHE / NAME).glob("chunk_*.npz"))
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    res = aggregate(files, takeoff, support=args.support)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / ("decomposition.json" if args.support == SUPPORT else f"decomposition_support{args.support:g}.json")).write_text(json.dumps(res))
    print(f"{len(files)} chunks, {res['counts']['pieces']} pieces, {res['seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
