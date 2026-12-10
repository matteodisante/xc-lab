"""The aggregation of the per-piece cache of run_objects.py, with the pilot x block bands of twoway.py.

A piece is kept when it holds at least MIN_GLIDES glides; the others are counted and left out.

Per object (flight, route + clock, route, clock, stasis + jump):
  - the chained MSD* and alpha* of groups/cohorts.chained: MSD* at the first lag is the mean over the pieces that
    reach it; each step tau_k -> tau_{k+1} multiplies it by the ratio of the means of the two lags on the pieces that
    reach tau_{k+1} (T >= tau_{k+1} / SUPPORT). One weight per piece, the per-piece MSD being its sum over the n(tau)
    origins divided by n(tau).
    alpha* = half the slope of log MSD* against log tau, in the window of +-HALF_DECADE of each lag (groups/tamsd.local_h);
  - H: one fit of MSD* on the lags from H_START_S to the end of the chain, common to every object;
  - on the fixed cohort of the pieces with T >= COHORT_S: the structure functions S_q(tau), the mean over the cohort
    of the per-piece mean of |d / v|^q (the cohort is fixed, so the chain is the plain mean), zeta(q) the slope of
    log S_q against log tau from H_START_S to H_END_S, and the histograms of log10(|d| / v) rescaled by H_object
    at the HIST_TAUS up to the cohort lag (a longer cohort keeps the lags beyond H_END_S as the control of the collapse).

One pass over the chunks reduces the pieces to sums per (pilot, block) cell; every draw of the bands is then a weighted
sum of the cells. With openings.parquet (openings.py), the chain of flight, route + clock and route is repeated on the
pieces with an opening above OPEN_MIN and on the others, on the same draws. Writes out/full/decomposition.json.

`--subset <prefix>` keeps the pieces whose `range` label is the prefix or under it (alps, pyrenees; in lowland mode plain, plain/Normandy,
coast, ...) and writes to out/<mode>/<subset>/ (selection.out_dir). The mode (MOTION_POPULATION) gives the cache that is read.

    common/memguard.sh 1.5 uv run python -m analyses.motion.decomposition.aggregate
    common/memguard.sh 1.5 uv run python -m analyses.motion.decomposition.aggregate --subset alps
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

from analyses.motion import freeze as fz
from analyses.motion.decomposition import selection, sums, twoway
from analyses.motion.decomposition.objects import OBJECTS
from analyses.motion.decomposition.run_objects import CACHE, NAME

OUT = Path(__file__).parent / "out" / "full"
MAIN = OBJECTS[:4]  # flight, route + clock, route, clock; stasis + jump is the foil of the chords
LAGS = sums.LAGS
MIN_FLIGHTS = 100  # flights a lag must keep: groups/longlags.MIN_FLIGHTS (flights, not pieces)
SUPPORT = 0.8  # a piece enters the lag tau when T >= tau / SUPPORT; why: as groups/tamsd.py, at tau close to T a piece gives only its start-to-end increment
MIN_GLIDES = 1  # a piece is kept with at least this many glides; why: with none there is no route, only one chord, and v = L / T can be near 0
OPEN_MIN = 0.1  # opening above which a piece is open; why: the open-flight threshold of groups (openflights.MIN_OPENING)
OPENING_OBJECTS = ("flight", "route_clock", "route")  # the objects of the opening check
HALF_DECADE = 0.25  # groups/tamsd.HALF_DECADE: the window of alpha*
H_START_S = 60  # s; why: plan, past one turn of a spiral
COHORT_S = 3600  # s; why: plan, "Beyond H" reads the pieces that cover 1 h
H_END_S = 3600  # s; why: one H below 1 h; on a longer cohort the lags beyond are the control of the collapse
GRID_STEP = 0.01  # the step of the common grid on which the rescaled densities are compared
SITE_KIND = ("run", "site-day", "day", "alone")  # how the block of a piece was found
INDEX = {name: i for i, name in enumerate(OBJECTS)}


def read_meta(files, extra=()):
    """The columns of the pieces that the selection, the cells and the cohort need (and the `extra` ones), over the chunks."""
    cols = ("flight_id", "piece", "pilot", "date", "block", "T", "n_glides") + tuple(extra)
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


def cell_days(meta, cell):
    """The calendar-day code of every cell of the pieces of `meta` (cell of each piece; -1: left out): the day of its first piece, a flight without a date being
    its own day (twoway.day_codes). Blocks nest in days, so a cell lies in one day; under XC_FREEZE the pigeonhole draws pilots and these days."""
    day = twoway.day_codes(meta["date"], meta["flight_id"])
    return twoway.cell_first(cell, day)


def cells_inside(meta, block, inside):
    """As cells(), on the pieces where `inside` holds; the cell of the others is -1 (left out), as stream reads it."""
    kept, pilot, blk = cells({k: v[inside] for k, v in meta.items()}, block[inside])
    cell = np.full(len(inside), -1)
    cell[inside] = kept
    return cell, pilot, blk


def hist_taus(cohort_s):
    """The lags of sums.HIST_TAUS that the cohort of pieces of at least cohort_s reaches."""
    return tuple(t for t in sums.HIST_TAUS if t <= cohort_s)


def stream(files, cell, cohort_cells, cohort_s=COHORT_S, support=SUPPORT, n_cells=None, n_objects=len(OBJECTS), load=np.load):
    """One pass over the chunks (`cell`: the cell of each piece in their order, -1 for a piece left out; `n_cells`: the
    number of cells, by default one past the largest code; `n_objects`: the objects of the sums; `load`: file -> chunk
    arrays). Returns
      M       (cells, columns): per cell, F the sum over the pieces of their MSD at the first lag, NF their number, and for
              every step k the sums at lag k (A) and k + 1 (B) over the pieces that reach k + 1, per object;
      Mc      (cohort cells, columns): per cohort cell, their number and the sum of the per-piece mean of |d / v|^q at
              every lag up to cohort_s, per object and q;
      hist    (objects, hist_taus(cohort_s), bins): sum over the cohort pieces of their histograms, each normalised to 1;
      pieces, flights  at every lag: those that enter it (T >= lag / support)."""
    K, O, Q = len(LAGS), n_objects, len(sums.Q)
    Lz = int((LAGS <= cohort_s).sum())
    n_cells = n_cells or cell.max() + 1
    M = np.zeros((n_cells, O + 1 + 2 * (K - 1) * O))
    Mc = np.zeros((len(cohort_cells), 1 + O * Q * Lz))
    nh = len(hist_taus(cohort_s))
    hist = np.zeros((O, nh, sums.N_BINS))
    cohort_index = np.full(n_cells, -1)
    cohort_index[cohort_cells] = np.arange(len(cohort_cells))
    pieces, flights, start = np.zeros(K, int), np.zeros(K, int), 0
    for f in files:
        z = load(f)
        c = cell[start:start + len(z["flight_id"])]
        start += len(c)
        rows = np.flatnonzero(c >= 0)
        if not len(rows):
            continue
        c, n, T, fid = c[rows], z["n"][rows], z["T"][rows], z["flight_id"][rows]
        ok = (n > 0) & (T[:, None] >= LAGS / support)
        value = z["sum2"][rows] / np.maximum(n, 1)[:, None, :]  # (P, objects, lags): the MSD of the piece
        steps = ok[:, 1:, None]
        X = np.hstack([value[:, :, 0] * ok[:, :1], ok[:, :1],
                       (np.transpose(value[:, :, :-1], (0, 2, 1)) * steps).reshape(len(rows), -1),
                       (np.transpose(value[:, :, 1:], (0, 2, 1)) * steps).reshape(len(rows), -1)])
        add(M, c, X)
        pieces += ok.sum(0)
        flights += [np.unique(fid[ok[:, j]]).size for j in range(K)]
        cohort = T >= cohort_s
        if cohort.any():
            r = rows[cohort]
            q = z["sumq"][r][..., :Lz] / n[cohort][:, None, None, :Lz]
            add(Mc, cohort_index[c[cohort]], np.hstack([np.ones((len(r), 1)), q.reshape(len(r), -1)]))
            h = z["hist"][r][:, :, :nh].astype(float)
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


def chain(R, flights, min_flights=MIN_FLIGHTS, n_objects=len(OBJECTS)):
    """log10 MSD* of the rows of R, (rows, lags, objects), up to the last lag that keeps min_flights flights: the first
    lag, then each step is added as the ratio of the sums of its two lags on the pieces that reach the second."""
    O = n_objects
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


def structure(Rc, cohort_s=COHORT_S, n_objects=len(OBJECTS)):
    """zeta(q) of the rows of Rc, fitted on the lags from H_START_S to H_END_S, and log10 S_q on every lag up to cohort_s:
    (rows, objects, q) and (rows, objects, q, lags)."""
    assert cohort_s >= H_END_S
    O, Q = n_objects, len(sums.Q)
    Lz = (Rc.shape[1] - 1) // (O * Q)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_s = np.log10(Rc[:, 1:].reshape(len(Rc), O, Q, Lz) / Rc[:, [0]][:, :, None, None])
    zl = LAGS[:Lz]
    win = (zl >= H_START_S) & (zl <= H_END_S)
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


def width_collapse(c):
    """The densities of `collapse` rescaled by the width w(tau) = sqrt(<(|d| / v)^2>) of each lag instead of tau^h, on a common
    grid: one shape over lags tested alone, whatever w(tau) is; with the largest gap between their distribution functions."""
    x, f = np.asarray(c["x"]), np.asarray(c["density"])
    shift = 0.5 * np.log10((f * 10.0 ** (2 * x)).sum(1) * GRID_STEP)  # log10 w(tau) - h log10 tau
    grid = np.arange(np.floor(x[0] - shift.max()), np.ceil(x[-1] - shift.min()) + GRID_STEP, GRID_STEP)
    g = np.array([np.interp(grid, x - s, d, left=0, right=0) for s, d in zip(shift, f)])
    F = np.cumsum(g, 1) * GRID_STEP
    return {"x": grid.tolist(), "density": g.tolist(),
            "ks": max(np.abs(F[i] - F[j]).max() for i, j in combinations(range(len(g)), 2))}


def alpha_of(logs):
    """alpha* of the rows of `logs` (rows, lags, objects): half the local slope on the lags of the chain."""
    return 0.5 * np.einsum("jl,rlo->rjo", local_weights(LAGS[:logs.shape[1]]), logs)


def read_openings(meta, path):
    """The opening of every piece of `meta`, from the parquet of openings.py."""
    keys = pd.DataFrame({"flight_id": meta["flight_id"], "piece": meta["piece"]})
    got = keys.merge(pd.read_parquet(path), how="left", on=["flight_id", "piece"])["opening"].to_numpy()
    assert not np.isnan(got).any(), "a piece has no opening"
    return got


def opening_chain(files, cell, n_cells, counts, min_flights, support):
    """The chain of the pieces of `cell` (-1: left out), on the draws `counts`: lags, pieces and flights per lag, and the
    alpha* of the OPENING_OBJECTS."""
    M, Mc, _, pieces, flights = stream(files, cell, np.empty(0, int), np.inf, support, n_cells)
    R, _ = weighted(counts, M, Mc, np.empty(0, int))
    logs = chain(R, flights, min_flights)
    lags = LAGS[:logs.shape[1]]
    alpha = alpha_of(logs)
    return {"lags": lags.tolist(), "pieces": pieces[:len(lags)].tolist(), "flights": flights[:len(lags)].tolist(),
            "alpha": {k: twoway.quote(alpha[:, :, INDEX[k]]) for k in OPENING_OBJECTS}}


def aggregate(files, takeoff, size=twoway.N_BOOT, min_flights=MIN_FLIGHTS, cohort_s=COHORT_S, support=SUPPORT, openings_path=None,
              in_run=False, subset=None):
    """Everything of the module from the chunks of the cache; `takeoff`: Series of the take-off site by flight id;
    `openings_path`: the parquet of openings.py, or None to leave the opening check out; `in_run`: keep only the flights of the
    grouping run (a check); `subset`: keep only the pieces whose `range` label is this prefix or under it (the others are not counted)."""
    t0 = time.time()
    meta = read_meta(files, ("range",) if subset else ())
    inside = selection.in_subset(meta["range"], subset) if subset else np.ones(len(meta["T"]), bool)
    keep = (meta["n_glides"] >= MIN_GLIDES) & ((meta["block"] >= 0) if in_run else True) & inside
    opening = None if openings_path is None else read_openings(meta, openings_path)[keep]
    dropped = {"cache_pieces": int(inside.sum()), "pieces": int((inside & ~keep).sum()),
               "time_share": float(meta["T"][inside & ~keep].sum() / meta["T"][inside].sum())}
    meta = {k: v[keep] for k, v in meta.items()}
    block, kind = fill_blocks(meta, takeoff)
    kept_cell, pilot, blk = cells(meta, block)
    cell = np.full(len(keep), -1)
    cell[keep] = kept_cell
    cohort_cells = np.unique(kept_cell[meta["T"] >= cohort_s])
    counts = twoway.counts(pilot, blk, np.random.default_rng(twoway.SEED), size, day=cell_days(meta, kept_cell) if fz.FREEZE else None)
    M, Mc, hist, pieces, flights = stream(files, cell, cohort_cells, cohort_s, support)
    R, Rc = weighted(counts, M, Mc, cohort_cells)
    n_cells = M.shape[0]
    del M, Mc

    logs = chain(R, flights, min_flights)  # (rows, lags, objects)
    lags = LAGS[:logs.shape[1]]
    alpha = alpha_of(logs)
    window = (lags >= H_START_S)
    H = 0.5 * np.einsum("l,rlo->ro", fit_weights(lags, window), logs)
    o = INDEX
    clock, rc, route, flight = (alpha[:, :, o[k]] for k in ("clock", "route_clock", "route", "flight"))
    product = route * clock  # h = alpha*_clock: the clock MSD goes as tau^(2 h), so its half-slope is h
    with np.errstate(invalid="ignore", divide="ignore"):  # alpha* <= 0 only on tiny test samples
        ln_flight, ln_rc, ln_route, ln_clock = np.log(flight), np.log(rc), np.log(route), np.log(clock)
    zeta, log_s = structure(Rc, cohort_s)
    zlags = LAGS[:log_s.shape[-1]]
    zwin = (zlags >= H_START_S) & (zlags <= cohort_s)
    s_q = 10 ** log_s[..., zwin]  # (rows, objects, q, stored lags)
    q_index = list(sums.Q).index
    # alpha* of the cohort: half the local slope of log10 S_2, as the chain's alpha*
    alpha_cohort = 0.5 * np.einsum("jl,rol->roj", local_weights(zlags[zwin]), log_s[:, :, q_index(2.0)][..., zwin])
    h_obj = zeta[:, :, q_index(2.0)] / 2
    dev = zeta - np.array(sums.Q) * h_obj[:, :, None]

    by = lambda x, axis: {k: twoway.quote(np.take(x, o[k], axis=axis)) for k in OBJECTS}  # a quote per object
    flights_all = np.unique(meta["flight_id"]).size
    cohort = meta["T"] >= cohort_s
    out_run = meta["block"] < 0
    below = np.flatnonzero(alpha[0, :, o["flight"]] < 0.5)
    res = {
        "cache": str(CACHE / NAME), "lags": LAGS.tolist(), "objects": list(OBJECTS), "q": sums.Q.tolist(),
        "params": {"min_flights": min_flights, "half_decade": HALF_DECADE, "h_start_s": H_START_S, "cohort_s": cohort_s, "support": support,
                   "min_glides": MIN_GLIDES, "open_min": OPEN_MIN, "n_boot": size, "seed": twoway.SEED, "weight": "one per piece"},
        "dropped": dropped,
        "counts": {"pieces": int(len(kept_cell)), "flights": int(flights_all), "pilots": int(pilot.max() + 1), "blocks": int(blk.max() + 1),
                   "cells": int(len(pilot)), "cohort_pieces": int(cohort.sum()), "cohort_flights": int(np.unique(meta["flight_id"][cohort]).size),
                   "outside_run_pieces": int(out_run.sum()),
                   "outside_run_flights": int(np.unique(meta["flight_id"][out_run]).size),
                   "block_kind_flights": {k: int(np.unique(meta["flight_id"][kind == i]).size) for i, k in enumerate(SITE_KIND)},
                   "block_kind_pieces": {k: int((kind == i).sum()) for i, k in enumerate(SITE_KIND)}},
        "chain": {"lags": lags.tolist(), "pieces": pieces[:len(lags)].tolist(), "flights": flights[:len(lags)].tolist(),
                  "msd": by(10 ** logs, 2), "alpha": by(alpha, 2), "flight_below_half_lag": int(lags[below[0]]) if len(below) else None},
        "window": {"start": H_START_S, "end": int(lags[-1]), "lags": lags[window].tolist(), "H": by(H, 1)},
        "clock": {"h": twoway.quote(clock), "product": twoway.quote(product), "route_clock": twoway.quote(rc),
                  "product_minus_route_clock": twoway.quote(product - rc)},
        # eps_route = eps_route_clock + clock_term + product_term, exactly
        "error": {"route_clock": twoway.quote((rc - flight) / flight), "route": twoway.quote((route - flight) / flight),
                  "clock_term": twoway.quote((1 - clock) * route / flight), "product_term": twoway.quote((product - rc) / flight)},
        # -ln alpha_flight = -ln alpha_route - ln h + (ln alpha_route + ln h - ln alpha_rc) + (ln alpha_rc - ln alpha_flight):
        # topology, dynamics, composition gap and breaks, in the log where the product rule adds; the four shares sum to one
        "terms": {"flight": twoway.quote(-ln_flight), "topology": twoway.quote(-ln_route), "dynamics": twoway.quote(-ln_clock),
                  "composition": twoway.quote(ln_route + ln_clock - ln_rc), "breaks": twoway.quote(ln_rc - ln_flight)},
        "topology_share": twoway.quote(ln_route / ln_flight),
        "dynamics_share": twoway.quote(ln_clock / ln_flight),
        "gap_share": twoway.quote((ln_rc - ln_route - ln_clock) / ln_flight),
        "breaks_share": twoway.quote((ln_flight - ln_rc) / ln_flight),
        # the dynamics share of an additive split of 1 - alpha_flight, which depends on the order of the steps
        "additive_dynamics": {"route_first": twoway.quote((route - rc) / (1 - flight)),
                              "clock_first": twoway.quote((1 - clock) / (1 - flight))},
        "zeta": {"lags": zlags[zwin].tolist(), "zeta": by(zeta, 1), "H": by(h_obj, 1), "dev": by(dev, 1), "s": by(s_q, 1),
                 "flatness": by(s_q[:, :, q_index(4.0)] / s_q[:, :, q_index(2.0)] ** 2, 1),
                 "alpha": by(alpha_cohort, 1)},
        "collapse": {k: collapse(hist[o[k]], h_obj[0, o[k]], hist_taus(cohort_s)) for k in MAIN},
        # the variances of the pilot, block and cell draws: does resampling pilots or blocks widen the band?
        "variance_parts": {"alpha": {k: twoway.parts(alpha[1:, :, o[k]]) for k in MAIN},
                           "H": {k: twoway.parts(H[1:, o[k]]) for k in MAIN}},
    }
    if opening is not None:
        is_open = opening > OPEN_MIN

        def only(select):  # the cell of the kept pieces in `select`, -1 for the others
            out = np.full(len(keep), -1)
            out[np.flatnonzero(keep)[select]] = kept_cell[select]
            return out

        res["opening"] = {"threshold": OPEN_MIN, "cohort_closed_share": float((~is_open[cohort]).mean()),
                          **{name: opening_chain(files, only(sel), n_cells, counts, min_flights, support)
                             for name, sel in (("open", is_open), ("closed", ~is_open))}}
    if subset or selection.MODE != "mountain":
        res["selection"] = {"mode": selection.MODE, "subset": subset}
    res.update(peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, seconds=time.time() - t0)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, help="output folder; default selection.out_dir (out/full for the mountain without subset)")
    p.add_argument("--subset", help="keep the pieces whose range label is this prefix or under it (alps, plain, plain/Normandy, ...)")
    p.add_argument("--sample", action="store_true", help="read the sample/ cache of run_objects.py --sample and its openings")
    p.add_argument("--support", type=float, default=SUPPORT, help="a piece enters the lag tau when T >= tau / support")
    p.add_argument("--in-run", action="store_true", help="only the flights of the grouping run (a check)")
    p.add_argument("--cohort", type=int, default=COHORT_S, help="the fixed cohort of the moments: pieces of at least this many s")
    args = p.parse_args()
    folder = CACHE / NAME / ("sample" if args.sample else "")
    files = sorted(folder.glob("chunk_*.npz"))
    out = args.out or selection.out_dir(OUT.parent, args.subset, args.sample)
    opening_path = folder / "openings.parquet"
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    res = aggregate(files, takeoff, cohort_s=args.cohort, support=args.support, openings_path=opening_path if opening_path.exists() else None,
                    in_run=args.in_run, subset=args.subset)
    out.mkdir(parents=True, exist_ok=True)
    name = ("decomposition" + ("" if args.support == SUPPORT else f"_support{args.support:g}") + ("_inrun" if args.in_run else "")
            + ("" if args.cohort == COHORT_S else f"_cohort{args.cohort}"))
    (out / f"{name}.json").write_text(json.dumps(res))
    print(f"{len(files)} chunks, {res['counts']['pieces']} pieces, {res['seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
