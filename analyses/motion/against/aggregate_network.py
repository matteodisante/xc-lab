"""The aggregation of run_network.py: the follows of the routes and of the null routes against the crest network, the distance to the network, and
the direction memory C_net(u), C_walk(u) with the alpha*(s) and the share of the bend they explain. Writes out/network.json and out/network.pdf.

Follows: one pass over the chunks reduces the rows of the pieces to sums per (pilot, block) cell, as aggregate_pairing.py (same bands, same four
blocks: `real` every route, `paired` the routes that have a null, `null` and `null2` the first and second null of those). The length of the
follows is the Kaplan-Meier estimate with the follows that touch an end of the route censored; the share of route length in follows counts
every follow, censored or not.

Geometry: the sums per 50 km cell of the origin and lag bin of one step (run_network.py geom), the two ranges pooled with an origin weighing the
length of its range over the number of origins (uniform by length over both). Bands: 90%, estimate -+ Z sd over N_BOOT draws of the cells with
replacement. alpha*(s) from C by MSD(s) = 2 int_0^s (s - u) C(u) du and the half-slope of log10 MSD against log10 s within +-HALF_DECADE of the
lags s of the routes (against.json); the share (1 - alpha*_crest) / (1 - alpha*_route), the alpha*_route of each draw taken as its value + sd z with
sd from its band in against.json and z standard normal (against.json keeps the band, not the draws).

    common/memguard.sh 4 uv run python -m analyses.motion.against.aggregate_network [--out DIR] [--no-figure]
"""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from analyses.motion.against import aggregate_pairing as ap, cells, network as nw, run_network as rn
from analyses.motion.crests import crest_geometry as cg
from analyses.motion.decomposition import aggregate, twoway
from analyses.motion.decomposition.macros import count, est, num, percent

OUT = Path(__file__).parent / "out"
STORY = Path(__file__).resolve().parents[1] / "story"
AGAINST = OUT / "against.json"
BLOCKS = ap.BLOCKS
QUANTILES = (0.5, 0.9)  # why: the plan, the median and the 90th percentile of the follows
D_QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
WITHIN_M = (150.0, 250.0, 500.0, 1000.0)
READ_M = (1000.0, 3000.0, 10000.0, 20000.0)  # the scales read in the report; the share is read at the first three; the walks still going at the last three
KM_NAME = {1000.0: "OneKm", 3000.0: "ThreeKm", 10000.0: "TenKm", 20000.0: "TwentyKm"}
DELTA_NAME = {150.0: "OneFifty", 250.0: "TwoFifty"}
BLOCK_NAME = {"paired": "Real", "null": "Null"}  # the real routes of the comparison are the paired ones (those that have a null)
N_BOOT_GEOM = 1000
SEED_GEOM = 20261205
MIN_PAIRS = 100  # a lag bin of C is kept while it holds this many pairs; why: as geometry.MIN_ENTER, 100 flights or paths


# --- follows ------------------------------------------------------------------------------------------------------

def cell_sums(files, cell, n_cells):
    """(cells, 4 COLUMNS): per cell the sums of the rows of the pieces, in the order of BLOCKS."""
    M, start = np.zeros((n_cells, len(BLOCKS) * nw.COLUMNS)), 0
    for f in files:
        z = np.load(f)
        c = cell[start:start + len(z["flight_id"])]
        start += len(c)
        has = z["has_null"][:, None]
        aggregate.add(M, c, np.hstack([z["real"], z["real"] * has, z["null"][:, 0], z["null"][:, 1]]))
    assert start == len(cell)
    return M


def part(R, block, name):
    i = BLOCKS.index(block) * nw.COLUMNS
    s = nw.SLICE[name]
    return R[:, i + s.start:i + s.stop]


def distance(R, block):
    """The distribution of d (distance to the nearest network point) of a block: its cdf, quantiles and the shares within WITHIN_M."""
    c = ap.cdf(part(R, block, "hist"))
    edge = nw.D_EDGES[1:]
    return {"edges": edge.tolist(), "cdf": ap.quote(c), "quantiles": {f"{q:g}": ap.quote(x) for q, x in zip(D_QUANTILES, ap.quantiles(c, nw.D_EDGES, D_QUANTILES).T)},
            "within": {f"{m:g}": ap.quote(c[:, np.searchsorted(edge, m)]) for m in WITHIN_M}, "points": float(part(R, block, "points")[0, 0])}


def follows(R, block, delta):
    """The follows of a block at delta: Kaplan-Meier survival at F_EDGES[1:], its quantiles, the same from the complete follows alone, the number of
    follows and the share of the route length in follows."""
    comp, cens = part(R, block, f"complete{delta:g}"), part(R, block, f"censored{delta:g}")
    S = nw.kaplan_meier(comp, cens)
    c = 1 - S
    naive = ap.cdf(comp)
    q = {f"{p:g}": ap.quote(x) for p, x in zip(QUANTILES, ap.quantiles(c, nw.F_EDGES, QUANTILES).T)}
    qn = {f"{p:g}": ap.quote(x) for p, x in zip(QUANTILES, ap.quantiles(naive, nw.F_EDGES, QUANTILES).T)}
    pts = part(R, block, "points")[:, 0]
    return {"edges": nw.F_EDGES[1:].tolist(), "survival": ap.quote(S), "quantiles": q, "quantiles_complete_only": qn,
            "survival_at_end": float(S[0, -1]), "complete": float(comp[0].sum()), "censored": float(cens[0].sum()),
            "share_of_length": ap.quote(part(R, block, f"followed{delta:g}")[:, 0] / pts),
            "mean_follow_length_m": float((part(R, block, f"followed{delta:g}")[0, 0] * nw.STEP_M) / (comp[0].sum() + cens[0].sum())),
            **along_and_jumps(R, block, delta, comp + cens, pts)}


def along_and_jumps(R, block, delta, n_follows, pts):
    """The along-length of the follows (Kaplan-Meier as the length, the follows that touch an end of the route censored), the share of the
    follows that are crossings (along-length below 2 delta) and that sit at the bound, and the gaps between consecutive follows: the share that
    are jumps, their number per 10 km of route, the distribution of g of the jumps and of the same-crest gaps."""
    nf = n_follows.sum(1)
    ac, acen = part(R, block, f"acomplete{delta:g}"), part(R, block, f"acensored{delta:g}")
    S = nw.kaplan_meier(ac, acen)
    out = {"along": {"survival": ap.quote(S), "quantiles": {f"{p:g}": ap.quote(x) for p, x in zip(QUANTILES, ap.quantiles(1 - S, nw.F_EDGES, QUANTILES).T)},
                     "survival_at_end": float(S[0, -1])},
           "crossing_share": ap.quote(part(R, block, f"cross{delta:g}")[:, 0] / nf), "far_share": ap.quote(part(R, block, f"far{delta:g}")[:, 0] / nf),
           "n_follows": float(nf[0])}
    J, Sm = part(R, block, f"jump{delta:g}"), part(R, block, f"same{delta:g}")
    nj, ns = J.sum(1), Sm.sum(1)
    out["jumps"] = {"share": ap.quote(nj / (nj + ns)), "per_10km": ap.quote(nj / (pts * nw.STEP_M / 1e4)), "n_jumps": float(nj[0]), "n_same": float(ns[0]),
                    "edges": nw.F_EDGES[1:].tolist()}
    for name, H in (("jump_gap", J), ("same_gap", Sm)):
        c = ap.cdf(H)
        out["jumps"][name] = {"cdf": ap.quote(c), "quantiles": {f"{p:g}": ap.quote(x) for p, x in zip(QUANTILES, ap.quantiles(c, nw.F_EDGES, QUANTILES).T)}}
    return out


def difference(R, delta):
    """real - null of the paired routes: quantiles of the follows and share of the length, with the bands of the paired draws."""
    out = {}
    q = {}
    for b in ("paired", "null"):
        comp, cens = part(R, b, f"complete{delta:g}"), part(R, b, f"censored{delta:g}")
        q[b] = ap.quantiles(1 - nw.kaplan_meier(comp, cens), nw.F_EDGES, QUANTILES)
    for i, p in enumerate(QUANTILES):
        out[f"quantile{p:g}"] = ap.quote(q["paired"][:, i] - q["null"][:, i])
        out[f"ratio{p:g}"] = ap.quote(q["paired"][:, i] / q["null"][:, i])
    sh = {b: part(R, b, f"followed{delta:g}")[:, 0] / part(R, b, "points")[:, 0] for b in ("paired", "null")}
    out["share_of_length"] = ap.quote(sh["paired"] - sh["null"])
    return out


def aggregate_follows(files, size=twoway.N_BOOT):
    meta = ap.read_meta(files)
    cell, pilot, blk = cells.piece_cells(meta)
    R = ap.weighted(cell_sums(files, cell, len(pilot)), pilot, blk, size)
    miss = ~meta["has_null"]
    return {"cache": str(rn.FOLLOW),
            "params": {"deltas_m": list(nw.DELTAS_M), "bridge_m": nw.BRIDGE_M, "step_m": nw.STEP_M, "n_boot": size, "seed": twoway.SEED, "n_null": rn.N_NULL,
                       "quantiles": list(QUANTILES)},
            "counts": {"pieces": int(len(cell)), "flights": int(np.unique(meta["flight_id"]).size), "pilots": int(len(np.unique(meta["pilot"]))), "cells": int(len(pilot)),
                       "route_km": float(part(R, "real", "points")[0, 0] * nw.STEP_M / 1e3), "no_null_pieces": int(miss.sum())},
            "distance": {b: distance(R, b) for b in BLOCKS},
            "follow": {f"{d:g}": {**{b: follows(R, b, d) for b in BLOCKS}, "diff": difference(R, d)} for d in nw.DELTAS_M}}


# --- geometry ---------------------------------------------------------------------------------------------------

def load_geom():
    """Per range the sums (cells, bins + 1, 2) of C_net and C_walk over the chunks, and the network length (m)."""
    out = {}
    for r in rn.REGIONS:
        files = sorted(rn.GEOM.glob(f"{r}_*.npz"))
        assert len(files) == nw.N_ORIGINS // rn.CHUNK_ORIGINS, f"{r}: {len(files)} chunks"
        zs = [np.load(f) for f in files]
        out[r] = {"net": sum(z["net"] for z in zs), "walk": sum(z["walk"] for z in zs),
                  "length_m": json.loads((rn.NET / f"network_{r}.json").read_text())["km"] * 1e3}
    return out


def pooled(G, key, regions=rn.REGIONS):
    """(sum of cos, pairs) per cell and lag bin of the ranges `regions`, the cells one after the other; each origin weighs length / N_ORIGINS of its range."""
    S = [G[r][key] * (G[r]["length_m"] / nw.N_ORIGINS) for r in regions]
    S = np.concatenate(S)
    return S[..., 0], S[..., 1]


def memory(S1, S0, size=N_BOOT_GEOM, seed=SEED_GEOM):
    """C(u) of the sums per cell: rows of the 1 + size draws of the cells, columns the lag bins (bin 0: C = 1). A bin with fewer than MIN_PAIRS pairs, and
    every bin after the first such, is NaN."""
    n = len(S1)
    counts = np.vstack([np.ones((1, n)), np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=size).astype(float)])
    num, den = counts @ S1, counts @ S0
    with np.errstate(divide="ignore", invalid="ignore"):
        C = num / den
    raw = S0.sum(0)  # the pairs, not the weights
    return C, den


def keep_bins(pairs):
    """The bins up to the first with fewer than MIN_PAIRS pairs: a boolean mask over bins."""
    bad = pairs < MIN_PAIRS
    bad[0] = False
    first = np.argmax(bad) if bad.any() else len(bad)
    return np.arange(len(pairs)) < first


def alpha_of(C, s):
    """alpha*(s) of the rows of C (draws, bins) at the lags s: the half-slope of log10 MSD against log10 s in the windows of the lags of the routes."""
    C = C.copy()
    C[:, 0] = 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.log10(nw.lag_msd(C, s))
    W = cg.local_weights(s)
    ok = np.isfinite(L)
    a = 0.5 * np.where(ok, L, 0.0) @ W.T
    a[(~ok).astype(float) @ (W != 0).T.astype(float) > 0] = np.nan
    return a


def interp(x, y, at):
    """y (..., len(x)) at `at` by linear interpolation in log x."""
    return np.array([np.interp(np.log(a), np.log(x), np.asarray(y)) for a in at])


def walk_survival(G, grid, size=N_BOOT_GEOM, seed=SEED_GEOM):
    """The share of the straightest walks still going at the lags `grid` (m): the weighted number of pairs of the walks in the bin of the lag
    over that of the first bin (every walk makes its first step), draws of the cells as `memory`. A walk ends at a leaf of the network."""
    _, S0 = pooled(G, "walk")
    n = len(S0)
    counts = np.vstack([np.ones((1, n)), np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=size).astype(float)])
    P = counts @ S0
    return cg.band(P[:, np.rint(grid / nw.STEP_M).astype(int)] / P[:, [1]])


def aggregate_geometry(A):
    """C_net, C_walk, alpha* and the share, pooled over both ranges, and C_net per range; A the pooled set of against.json."""
    G = load_geom()
    s_r = np.array(A["s_m"])
    step = nw.STEP_M
    u_all = np.arange(rn.N_BINS + 1) * step
    grid = cg.lags_m(nw.U_MAX_M)[1]  # the lag grid of the plots, 15 per decade up to U_MAX_M
    res = {"s_m": s_r.tolist(), "u_m": grid.tolist(), "n_boot": N_BOOT_GEOM, "min_pairs": MIN_PAIRS}
    sd_r = (np.array(A["routes"]["alpha"]["band"][1]) - np.array(A["routes"]["alpha"]["band"][0])) / (2 * twoway.Z)
    z = np.random.default_rng(SEED_GEOM + 1).standard_normal(N_BOOT_GEOM)
    a_route = np.vstack([A["routes"]["alpha"]["value"], A["routes"]["alpha"]["value"] + z[:, None] * sd_r])

    def one(key, regions):
        S1, S0 = pooled(G, key, regions)
        C, _ = memory(S1, S0)
        pairs = sum(G[r][key][..., 1].sum(0) for r in regions)
        ok = keep_bins(pairs)
        C[:, ~ok] = np.nan
        a = alpha_of(C, s_r)
        return C, a, pairs, ok

    for key, name in (("net", "net"), ("walk", "walk")):
        C, a, pairs, ok = one(key, rn.REGIONS)
        Cg = C[:, np.rint(grid / step).astype(int)]
        with np.errstate(divide="ignore", invalid="ignore"):
            share = (1 - a) / (1 - a_route)
        res[name] = {"cos": cg.band(Cg), "alpha": cg.band(a), "share": cg.band(share), "pairs": pairs[np.rint(grid / step).astype(int)].tolist(),
                     "last_u_m": float(u_all[ok].max()), "origins_weights": {r: G[r]["length_m"] / nw.N_ORIGINS for r in rn.REGIONS}}
        if key == "net":
            res["by_range"] = {}
            for r in rn.REGIONS:
                Cr, ar, _, _ = one("net", (r,))
                res["by_range"][r] = {"cos": cg.band(Cr[:, np.rint(grid / step).astype(int)]), "alpha": cg.band(ar)}
    res["walk"]["alive"] = walk_survival(G, grid)
    # the reference: the routes and the crest paths of today, from against.json
    res["routes"] = {"cos": A["routes"]["cos"], "alpha": A["routes"]["alpha"]}
    res["paths"] = {"cos": A["crests"]["cos"], "alpha": A["crests"]["alpha"], "share": A["share"]}

    def at(curve, x, m):
        return {"value": float(interp(x, curve["value"], [m])[0]), "band": [float(interp(x, curve["band"][i], [m])[0]) for i in (0, 1)]}

    res["read"] = {f"{m:g}": {"C_route": at(A["routes"]["cos"], s_r, m), "C_paths": at(A["crests"]["cos"], s_r, m), "C_net": at(res["net"]["cos"], grid, m),
                              "C_walk": at(res["walk"]["cos"], grid, m)} for m in READ_M}
    for m in READ_M[1:]:
        res["read"][f"{m:g}"]["walk_alive"] = at(res["walk"]["alive"], grid, m)
    for m in READ_M[:3]:
        res["read"][f"{m:g}"].update(share_paths=at(A["share"], s_r, m), share_net=at(res["net"]["share"], s_r, m), share_walk=at(res["walk"]["share"], s_r, m),
                                     alpha_route=at(A["routes"]["alpha"], s_r, m), alpha_paths=at(A["crests"]["alpha"], s_r, m),
                                     alpha_net=at(res["net"]["alpha"], s_r, m), alpha_walk=at(res["walk"]["alpha"], s_r, m))
    return res


def macros(r):
    """The macros of the note (prefix nw, names of letters only) from the aggregate `r` (out/network.json)."""
    m = {}
    F, G = r["follows"], r["geometry"]
    m.update(NBoot=count(F["params"]["n_boot"]), NNull=count(F["params"]["n_null"]), Pieces=count(F["counts"]["pieces"]), RouteKm=count(F["counts"]["route_km"]),
             BridgeM=count(F["params"]["bridge_m"]), StepM=count(F["params"]["step_m"]), NOrigins=count(r["origins_per_range"]), UMaxKm=count(r["u_max_m"] / 1000))
    for reg, name in (("alps", "Alps"), ("pyrenees", "Pyrenees")):
        m[f"NetKm{name}"] = count(round(r["networks"][reg]["km"]))
        m[f"NetComponents{name}"] = count(r["networks"][reg]["components"])
    for b, B in BLOCK_NAME.items():
        q = F["distance"][b]["quantiles"]["0.5"]
        est(m, f"DistMedian{B}", q["value"], q["band"], lambda x: count(round(x)))
    for d, D in DELTA_NAME.items():
        m[f"Delta{D}"] = count(d)
        m[f"Cross{D}"] = count(nw.CROSS_DELTAS * d)
        for b, B in BLOCK_NAME.items():
            f = F["follow"][f"{d:g}"][b]
            for p, P in (("0.5", "Median"), ("0.9", "Ninety")):
                q = f["along"]["quantiles"][p]
                est(m, f"Along{P}{B}{D}", q["value"], q["band"], lambda x: count(round(x)))
                q = f["quantiles"][p]
                est(m, f"Follow{P}{B}{D}", q["value"], q["band"], lambda x: count(round(x)))
            for key, name, fmt in (("share_of_length", "ShareOfLength", lambda x: percent(x, 1)), ("crossing_share", "CrossingShare", lambda x: percent(x, 0)),
                                   ("far_share", "FarShare", lambda x: percent(x, 1))):
                q = f[key]
                est(m, f"{name}{B}{D}", q["value"], q["band"], fmt)
            j = f["jumps"]
            est(m, f"JumpShare{B}{D}", j["share"]["value"], j["share"]["band"], lambda x: percent(x, 0))
            est(m, f"JumpsPerTenKm{B}{D}", j["per_10km"]["value"], j["per_10km"]["band"], lambda x: num(x, 1))
            for gap, name in (("jump_gap", "JumpGap"), ("same_gap", "SameGap")):
                for p, P in (("0.5", "Median"), ("0.9", "Ninety")):
                    q = j[gap]["quantiles"][p]
                    est(m, f"{name}{P}{B}{D}", q["value"], q["band"], lambda x: count(round(x)))
            m[f"NFollows{B}{D}"] = count(f["n_follows"])
    for x, X in KM_NAME.items():
        rd = G["read"][f"{x:g}"]
        for key, name in (("C_route", "Route"), ("C_paths", "Paths"), ("C_net", "Net"), ("C_walk", "Walk")):
            est(m, f"C{name}{X}", rd[key]["value"], rd[key]["band"])
        if "share_net" in rd:
            for key, name in (("share_paths", "Paths"), ("share_net", "Net"), ("share_walk", "Walk")):
                est(m, f"Explained{name}{X}", rd[key]["value"], rd[key]["band"])
        if "walk_alive" in rd:
            est(m, f"WalkAlive{X}", rd["walk_alive"]["value"], rd["walk_alive"]["band"], lambda v: percent(v, 0))
    return m


def write_macros(m, path):
    path.write_text("".join(f"\\newcommand{{\\nw{k}}}{{{v}}}\n" for k, v in sorted(m.items())))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--no-figure", action="store_true")
    p.add_argument("--no-story", action="store_true", help="do not write the macros and the figures of the story")
    args = p.parse_args()
    t0 = time.time()
    files = [f for f in sorted(rn.FOLLOW.glob("chunk_*.npz")) if not f.name.startswith("._")]
    res = {"networks": {r: json.loads((rn.NET / f"network_{r}.json").read_text()) for r in rn.REGIONS}, "origins_per_range": nw.N_ORIGINS, "u_max_m": nw.U_MAX_M}
    res["follows"] = aggregate_follows(files)
    print(f"follows: {len(files)} chunks, {time.time() - t0:.0f} s", flush=True)
    A = json.loads((args.out / "against.json").read_text())["sets"]["pooled"]
    res["geometry"] = aggregate_geometry(A)
    res["peak_rss_mb"], res["seconds"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, time.time() - t0
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "network.json").write_text(json.dumps(res))
    print(f"geometry done; peak {res['peak_rss_mb']:.0f} MB, {res['seconds']:.0f} s", flush=True)
    if not args.no_figure:
        from analyses.motion.against import network_figure
        network_figure.figure(res, args.out / "network.pdf")
    if not args.no_story:
        from analyses.motion.against import network_figure
        write_macros(macros(res), STORY / "generated" / "network_macros.tex")
        network_figure.story_figures(res, STORY / "figures")
        print(f"macros and figures in {STORY}", flush=True)


if __name__ == "__main__":
    main()
