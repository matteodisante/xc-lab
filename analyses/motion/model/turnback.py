"""Where the routes turn back: the direction memory by position in the route, the heading towards the take-off, and the heading
against the edge of the mountain mask. Diagnosis of the negative lobe of C(u) (plan, second round, step 1).

Per piece (routes resampled every H_M metres of arc length, as corr.py, unit tangents t_j of the n steps, position of step j
p_j = (j + 1/2) / n):
  - split: sums of t_(j-k) . t_j over the pairs whose later step j is early (p_j <= 1/2) or late (p_j > 1/2), and their counts,
    at the lags KS; kept for the pieces with L >= COHORT_MIN_M;
  - home: sums of t_j . e_home, e_home the unit vector from the midpoint of the step to the start of the route, in HOME_BINS
    bins of p, over all the steps and over those farther than FAR_M from the start, and their counts;
  - edge: sums of cos psi = (d_(j+1) - d_j) / |r_(j+1) - r_j| in the bins of the mean distance d to the edge of the mask
    (positive inside; EDGE_M, with a bin below 0), for the early and the late half of the route, and their counts.

Aggregated like autocorr.py (pilot x block bands, N_BOOT draws of each one-way bootstrap). The split is on fixed cohorts: the pieces
with L >= L0 at the lags u <= L0 / 2, so that both classes exist on every piece at every lag; C is the mean over the pieces of their
own mean in each class. The largest L0 is that which keeps MIN_FLIGHTS flights. Home: the mean over the pieces of their own mean in
each bin. Edge: the mean over all the steps of the bin, so a metre of route counts once; its length share is the share of the
steps.

    common/memguard.sh 3 uv run python -m analyses.motion.model.turnback [--cache DIR] [--out DIR]
    common/memguard.sh 1 uv run python -m analyses.motion.model.turnback --plot [--out DIR]   # redraw from turnback.json

The cache is written by run_turnback.py.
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
from scipy.ndimage import distance_transform_edt, map_coordinates

from analyses.motion import figstyle as fs
from analyses.motion.decomposition import aggregate, twoway
from analyses.motion.decomposition.figures import curve
from analyses.motion.model import corr
from analyses.motion.model.autocorr import MIN_FLIGHTS, N_BOOT, weighted
from analyses.motion.model.run_model import CACHE

NAME = "turnback_declared_dt5_mask90_glide1_h10m_split50km_home10_far5km_edge1km"
OUT = Path(__file__).parent / "out" / "full"
H_M = corr.H_M
COHORT_MIN_M = 50e3  # m; why: pieces shorter than this are not in any cohort of the split (the smallest L0 reported is 100 km)
COHORT_KM = (200, 150, 100)  # km; cohorts reported besides the largest L0 that keeps MIN_FLIGHTS flights
HOME_BINS = 10
FAR_M = 5000.0  # m; why: a step this close to the start points away from it, by construction
EDGE_M = np.array([0, 1e3, 2e3, 5e3, 10e3, 20e3])  # bin edges of the distance to the edge; one more bin below 0 and one above 20 km
N_EDGE = len(EDGE_M) + 1
PAD = 30  # cells of mask added around each region, so that the distance is defined out to 30 km outside
LENGTHS_KM = (20, 50, 100, 150, 200)
COLOR = {"early": "#0072B2", "late": "#D55E00"}


def distance_field(mask, left, top, cell):
    """The function xy (N, 2), Lambert-93 metres, to the signed distance (m) to the edge of the mask, positive inside, linear
    between the cell centres (a cell next to the edge is 1/2 cell from it)."""
    m = np.pad(np.asarray(mask, bool), PAD)
    d = np.where(m, distance_transform_edt(m) - 0.5, -(distance_transform_edt(~m) - 0.5)) * cell

    def field(xy):
        col, row = (xy[:, 0] - left) / cell - 0.5 + PAD, (top - xy[:, 1]) / cell - 0.5 + PAD
        return map_coordinates(d, [row, col], order=1, mode="nearest")
    return field


def split_sums(t, ks=corr.KS):
    """For the unit tangents t (n, 2): sums of t_(j-k) . t_j over the pairs with the later step early (row 0) or late (row 1), and
    the pairs, at each lag k of ks (0 past the series)."""
    n = len(t)
    num, cnt = np.zeros((2, len(ks))), np.zeros((2, len(ks)), np.int64)
    for i, k in enumerate(ks):
        if k >= n:
            break
        d = np.einsum("ij,ij->i", t[:-k], t[k:])
        e = max(0, (n - 1) // 2 - k + 1)  # the steps j = k, ..., (n - 1) // 2 are early
        num[:, i], cnt[:, i] = (d[:e].sum(), d[e:].sum()), (e, len(d) - e)
    return num, cnt


def home_sums(r, far=FAR_M):
    """For the points r (n + 1, 2): sums of t . e_home in HOME_BINS bins of p over all the steps (row 0) and over those farther than
    `far` from the start (row 1), and the steps."""
    n = len(r) - 1
    t = corr.tangents(r)
    to = r[0] - (r[:-1] + r[1:]) / 2
    dist = np.hypot(to[:, 0], to[:, 1])
    x = np.einsum("ij,ij->i", t, to / np.where(dist > 0, dist, 1.0)[:, None])
    b = np.minimum((HOME_BINS * (np.arange(n) + 0.5) / n).astype(int), HOME_BINS - 1)
    num, cnt = np.zeros((2, HOME_BINS)), np.zeros((2, HOME_BINS), np.int64)
    for v, keep in enumerate((np.ones(n, bool), dist >= far)):
        num[v], cnt[v] = np.bincount(b[keep], x[keep], HOME_BINS), np.bincount(b[keep], minlength=HOME_BINS)
    return num, cnt


def edge_sums(r, field):
    """For the points r (n + 1, 2): sums of cos psi in the bins of the distance to the edge, for the early (row 0) and the late
    (row 1) steps, and the steps (those of length 0 are left out)."""
    n = len(r) - 1
    d = field(r)
    chord = np.hypot(*np.diff(r, axis=0).T)
    ok = chord > 0
    cos = (d[1:] - d[:-1])[ok] / chord[ok]
    b = np.searchsorted(EDGE_M, (d[1:] + d[:-1])[ok] / 2, side="right")
    half = ((np.arange(n)[ok] + 0.5) / n > 0.5).astype(int)
    idx = half * N_EDGE + b
    return (np.bincount(idx, cos, 2 * N_EDGE).reshape(2, N_EDGE), np.bincount(idx, minlength=2 * N_EDGE).reshape(2, N_EDGE))


def piece_sums(objects, field):
    """The sums of a piece (dict of split_num, split_cnt, home_num, home_cnt, edge_num, edge_cnt), or None for a route shorter than
    one step. The split is left at 0 for a route shorter than COHORT_MIN_M."""
    r = corr.arc_resample(objects["route_clock"], objects["clock"])
    if len(r) < 2:
        return None
    sn, sc = np.zeros((2, len(corr.KS))), np.zeros((2, len(corr.KS)), np.int64)
    if (len(r) - 1) * H_M >= COHORT_MIN_M:
        sn, sc = split_sums(corr.tangents(r))
    (hn, hc), (en, ec) = home_sums(r), edge_sums(r, field)
    return dict(split_num=sn, split_cnt=sc, home_num=hn, home_cnt=hc, edge_num=en, edge_cnt=ec)


def read_meta(files):
    """The columns of the pieces that the cells and the cohorts need, over the chunks."""
    cols = ("flight_id", "piece", "pilot", "date", "block", "L")
    parts = {k: [np.load(f)[k] for f in files] for k in cols}
    return {k: np.concatenate(v) for k, v in parts.items()}


def length_counts(meta, lengths_km=LENGTHS_KM):
    """Pieces (routes) and flights with a route of at least each length, and the largest L0 (m) that keeps MIN_FLIGHTS flights."""
    L, fid = meta["L"], meta["flight_id"]
    by = {str(km): {"routes": int((L >= km * 1e3).sum()), "flights": int(np.unique(fid[L >= km * 1e3]).size)} for km in lengths_km}
    longest = np.sort(pd.Series(L).groupby(fid).max().to_numpy())[::-1]
    return by, float(longest[MIN_FLIGHTS - 1])


def stream(files, cell, in_cohort, cohorts):
    """One pass over the chunks: M_split (cohort cells, columns), M_other (all cells, columns), the cohort cells.
    The columns of M_split, per cohort L0: mean early C at each lag, mean late C, the pieces (2 K + 1). Those of M_other: home
    (variant, bin) mean and the bins entered, then edge sums and steps (early, late, bin)."""
    K, nh = len(corr.KS), 2 * HOME_BINS
    cc = np.unique(cell[in_cohort])
    index = np.full(cell.max() + 1, -1)
    index[cc] = np.arange(len(cc))
    Ms, Mo, start = np.zeros((len(cc), len(cohorts) * (2 * K + 1))), np.zeros((cell.max() + 1, 2 * nh + 4 * N_EDGE)), 0
    for f in files:
        z = np.load(f)
        c, L = cell[start:start + len(z["L"])], z["L"]
        take = in_cohort[start:start + len(c)]
        start += len(c)
        if not len(c):
            continue
        cnt = z["home_cnt"].reshape(len(c), nh)
        mean = z["home_num"].reshape(len(c), nh) / np.maximum(cnt, 1)
        aggregate.add(Mo, c, np.hstack([mean * (cnt > 0), cnt > 0, z["edge_num"].reshape(len(c), -1), z["edge_cnt"].reshape(len(c), -1)]))
        if take.any():
            sn, sc = z["split_num"][take], z["split_cnt"][take]
            cs = sn / np.maximum(sc, 1)
            X = np.hstack([np.hstack([cs[:, 0] * (L[take] >= L0)[:, None], cs[:, 1] * (L[take] >= L0)[:, None], (L[take] >= L0)[:, None]])
                           for L0 in cohorts])
            aggregate.add(Ms, index[c[take]], X)
    assert start == len(cell), "the chunks and the metadata disagree"
    return Ms, Mo, cc


def aggregate_all(files, takeoff, size=N_BOOT):
    with np.errstate(divide="ignore", invalid="ignore"):
        return _aggregate_all(files, takeoff, size)


def _aggregate_all(files, takeoff, size):
    t0 = time.time()
    meta = read_meta(files)
    by_length, L0_max = length_counts(meta)
    cohorts = sorted({L0_max, *(km * 1e3 for km in COHORT_KM)}, reverse=True)
    block, _ = aggregate.fill_blocks(meta, takeoff)
    cell, pilot, blk = aggregate.cells(meta, block)
    counts = twoway.counts(pilot, blk, np.random.default_rng(twoway.SEED), size)
    Ms, Mo, cc = stream(files, cell, meta["L"] >= min(cohorts), cohorts)
    K, nh = len(corr.KS), 2 * HOME_BINS

    R = weighted(counts[:, cc], Ms)
    split = {}
    for a, L0 in enumerate(cohorts):
        B = R[:, a * (2 * K + 1):(a + 1) * (2 * K + 1)]
        nk = int((corr.KS <= (int(L0 // H_M) - 1) // 2).sum())  # both classes have a pair on a route of length L0
        early, late = B[:, :K][:, :nk] / B[:, [2 * K]], B[:, K:2 * K][:, :nk] / B[:, [2 * K]]
        pieces = meta["L"] >= L0
        split[str(int(L0))] = {"L0_m": L0, "u_m": (corr.KS[:nk] * H_M).tolist(), "routes": int(pieces.sum()),
                               "flights": int(np.unique(meta["flight_id"][pieces]).size),
                               "early": twoway.quote(early), "late": twoway.quote(late), "late_minus_early": twoway.quote(late - early)}

    R = weighted(counts, Mo)
    home = {"p": ((np.arange(HOME_BINS) + 0.5) / HOME_BINS).tolist(),
            **{name: twoway.quote(R[:, v * HOME_BINS:(v + 1) * HOME_BINS] / R[:, nh + v * HOME_BINS:nh + (v + 1) * HOME_BINS])
               for v, name in enumerate(("all", "far"))}}
    E, N = R[:, 2 * nh:2 * nh + 2 * N_EDGE].reshape(len(R), 2, N_EDGE), R[:, 2 * nh + 2 * N_EDGE:].reshape(len(R), 2, N_EDGE)
    edge = {"d_edges_m": EDGE_M.tolist(), "bins": ["< 0", "0-1", "1-2", "2-5", "5-10", "10-20", "> 20"],
            "cos_psi": {"all": twoway.quote(E.sum(1) / N.sum(1)), "early": twoway.quote(E[:, 0] / N[:, 0]), "late": twoway.quote(E[:, 1] / N[:, 1])},
            "length_share": twoway.quote(N.sum(1) / N.sum((1, 2))[:, None]), "length_m": float(N[0].sum() * H_M)}
    return {"cache": str(files[0].parent),
            "params": {"h_m": H_M, "min_flights": MIN_FLIGHTS, "n_boot": size, "seed": twoway.SEED, "cohort_min_m": COHORT_MIN_M,
                       "home_bins": HOME_BINS, "far_m": FAR_M, "edge_m": EDGE_M.tolist(), "weights": "split, home: one per piece; edge: one per step"},
            "counts": {"pieces": int(len(cell)), "flights": int(np.unique(meta["flight_id"]).size), "pilots": int(pilot.max() + 1),
                       "blocks": int(blk.max() + 1), "cells": int(len(pilot)), "by_length_km": by_length, "L0_m": L0_max},
            "split": split, "home": home, "edge": edge,
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, "seconds": time.time() - t0}


def figure(res, out):
    """turnback.pdf: (a) C_early and C_late of the cohort of the largest L0 (band) and of the 100 km cohort (lines); (b) h(p), all the
    steps and those farther than FAR_M from the start; (c) cos psi against the distance to the edge, early and late."""
    fs.apply()
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN * 1.6, 2.9), gridspec_kw=dict(wspace=0.35))
    ax = axes[0]
    for key, big in ((str(int(res["counts"]["L0_m"])), True), ("100000", False)):
        s = res["split"][key]
        u = np.array(s["u_m"]) / 1e3
        for cls in ("early", "late"):
            if big:
                curve(ax, u, s[cls], COLOR[cls], f"{cls}, L0 = {s['L0_m'] / 1e3:.0f} km ({s['flights']} flights)")
            else:
                ax.plot(u, s[cls]["value"], color=COLOR[cls], lw=0.8, ls="--", label=f"{cls}, L0 = 100 km")
    ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
    ax.set(xlabel="$u$ (km)", ylabel="$C(u)$ by position of the later step")
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    ax = axes[1]
    p = np.array(res["home"]["p"])
    curve(ax, p, res["home"]["all"], "#000000", "all steps")
    curve(ax, p, res["home"]["far"], "#CC79A7", "farther than 5 km from the start")
    ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
    ax.set(xlabel="$p = s / L$", ylabel=r"$h(p) = \langle t \cdot e_{home} \rangle$", ylim=(-1, 1))
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    ax = axes[2]
    x = np.arange(N_EDGE)
    for cls in ("early", "late"):
        q = res["edge"]["cos_psi"][cls]
        ax.fill_between(x, *q["band"], color=COLOR[cls], alpha=0.25, lw=0)
        ax.plot(x, q["value"], color=COLOR[cls], lw=fs.LW, marker="o", ms=3, label=f"{cls} half of the route")
    ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
    ax.set_xticks(x, [b.replace(" ", "") for b in res["edge"]["bins"]], fontsize=6)
    ax.set(xlabel="distance to the edge of the mask (km)", ylabel=r"$\langle \cos\psi \rangle$ (positive: inward)")
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    for a, c in zip(axes, "abc"):
        fs.letter(a, c)
    fig.savefig(out / "turnback.pdf")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=CACHE / NAME)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--plot", action="store_true", help="redraw the figure from turnback.json")
    args = p.parse_args()
    if args.plot:
        figure(json.loads((args.out / "turnback.json").read_text()), args.out)
        return
    from analyses.motion.decomposition import selection
    files = sorted(args.cache.glob("chunk_*.npz"))
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    res = aggregate_all(files, takeoff)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "turnback.json").write_text(json.dumps(res))
    figure(res, args.out)
    print(f"{len(files)} chunks, {res['counts']['pieces']} pieces, {res['seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
