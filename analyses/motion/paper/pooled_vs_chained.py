"""alpha*(tau) of the flight from plain pooling of all pieces at each lag against the chained estimator of the paper, per terrain (Supplementary figure pooled_vs_chained).

Chained (decomposition/aggregate.chain, the estimator of the paper): MSD* at the first lag is the mean over the pieces that reach it; each step tau_k -> tau_{k+1} multiplies it by the
ratio of the means of the two lags on the pieces that reach tau_{k+1}, so the pieces of one step are the same at both of its lags (a piece enters the lag tau when T >= tau / SUPPORT).
Pooled: MSD(tau) = the mean, over all the pieces that enter the lag tau, of the MSD of the piece at tau, with no chaining: the set of pieces changes from lag to lag (the long pieces
alone at long lags). Both: one weight per piece, alpha* = half the local slope of log MSD against log tau in the window of +-1/4 decade (aggregate.alpha_of), the same pieces, cells
and pigeonhole draws (pilot x day, 1000 draws, 95% band) as the frozen decomposition (relief80dep3km_freeze/<terrain>/decomposition.json, whose chain is quoted as the chained curve), on the lags
that keep 100 flights.

Output out/freeze/relief80dep_pooled_vs_chained.json:
  <terrain>: {lags, chained: {value, band} (alpha* of the flight, from decomposition.json), pooled: {value, band}, pooled_msd: {value, band} (the pooled MSD in m^2, same draws; used by
              diffusivity.py for the pooled D(tau) = MSD / 4 tau), pieces_at_lag, msd_first_lag: {chained, pooled} (equal by construction),
              max_abs_diff: {value, lag_s} (largest |pooled - chained| of the point estimates over the lags), at_lag: {"1000"|"3000"|"9350": {lag_s, chained, pooled (each [value, [lo, hi]]),
              diff (pooled - chained)}} (the nearest lags of the grid)}
and figures/pooled_vs_chained.pdf/png.

    XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 3 uv run python -m analyses.motion.paper.pooled_vs_chained [--figure-only]
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import aggregate as ag
from analyses.motion.decomposition import selection, twoway
from analyses.motion.decomposition.objects import OBJECTS
from analyses.motion.decomposition.run_objects import CACHE, NAME

HERE = Path(__file__).parent
OUT = fz.out("relief80dep_pooled_vs_chained.json")
DECOMP = HERE.parent / "decomposition" / "out" / "relief80dep3km_freeze"
TERRAINS = ("lowland", "low", "high")
LABEL = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
FLIGHT = OBJECTS.index("flight")
AT = (1000, 3000, 9350)


def pooled_sums(files, cell, n_cells, support=ag.SUPPORT):
    """(cells, 2 K): per cell the sum over its pieces that enter each lag of their MSD of the flight (first K columns) and their number (last K)."""
    K = len(ag.LAGS)
    M = np.zeros((n_cells, 2 * K))
    start = 0
    for f in files:
        z = np.load(f)
        c = cell[start:start + len(z["flight_id"])]
        start += len(c)
        rows = np.flatnonzero(c >= 0)
        if not len(rows):
            continue
        n, T = z["n"][rows], z["T"][rows]
        ok = (n > 0) & (T[:, None] >= ag.LAGS / support)
        value = z["sum2"][rows][:, FLIGHT, :] / np.maximum(n, 1)
        ag.add(M, c[rows], np.hstack([value * ok, ok.astype(float)]))
    assert start == len(cell)
    return M


def one(terrain):
    files = sorted((CACHE / NAME).glob("chunk_*.npz"))
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    meta = ag.read_meta(files, ("range",))
    inside = selection.in_subset(meta["range"], terrain)
    keep = (meta["n_glides"] >= ag.MIN_GLIDES) & inside
    meta = {k: v[keep] for k, v in meta.items()}
    block, _ = ag.fill_blocks(meta, takeoff)
    kept_cell, pilot, blk = ag.cells(meta, block)
    cell = np.full(len(keep), -1)
    cell[keep] = kept_cell
    counts = twoway.counts(pilot, blk, np.random.default_rng(twoway.SEED), twoway.N_BOOT, day=ag.cell_days(meta, kept_cell))
    M = pooled_sums(files, cell, len(pilot))
    R, _ = ag.weighted(counts, M, np.zeros((0, 1)), np.array([], int))
    dec = json.loads((DECOMP / terrain / "decomposition.json").read_text())
    lags = np.array(dec["chain"]["lags"])
    nl, K = len(lags), len(ag.LAGS)
    logs = np.log10(R[:, :K] / R[:, K:])[:, :nl, None]  # pooled log10 MSD, (rows, lags, 1)
    pooled = ag.alpha_of(logs)[:, :, 0]
    chained = dec["chain"]["alpha"]["flight"]
    res = {"lags": lags.tolist(), "chained": chained, "pooled": twoway.quote(pooled), "pooled_msd": twoway.quote(10 ** logs[:, :, 0]), "pieces_at_lag": dec["chain"]["pieces"][:nl],
           "msd_first_lag": {"chained": dec["chain"]["msd"]["flight"]["value"][0], "pooled": float(10 ** logs[0, 0, 0])}}
    d = np.array(pooled[0]) - np.array(chained["value"])
    res["max_abs_diff"] = {"value": float(np.abs(d).max()), "lag_s": int(lags[int(np.abs(d).argmax())])}
    res["at_lag"] = {}
    for a in AT:
        i = int(np.argmin(np.abs(lags - a)))
        res["at_lag"][str(a)] = {"lag_s": int(lags[i]), "chained": [chained["value"][i], [chained["band"][0][i], chained["band"][1][i]]],
                                 "pooled": [res["pooled"]["value"][i], [res["pooled"]["band"][0][i], res["pooled"]["band"][1][i]]], "diff": float(d[i])}
    return res


def figure(res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from analyses.motion import figstyle as fs
    from common import palette

    fs.apply()
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.5), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, t in zip(axes, TERRAINS):
        r, c = res[t], palette.TERRAIN[t]
        lags = np.array(r["lags"], float)
        for key, ls in (("chained", "-"), ("pooled", "--")):
            q = r[key]
            ax.fill_between(lags, q["band"][0], q["band"][1], color=c, alpha=0.25 if key == "chained" else 0.12, lw=0)
            ax.plot(lags, q["value"], color=c, ls=ls, lw=fs.LW)
        ax.axhline(0.5, color=palette.REF["ballistic"], lw=0.6, ls="--", zorder=0)
        ax.axhline(1.0, color=palette.REF["ballistic"], lw=0.6, ls="--", zorder=0)
        ax.set(xscale="log", xlabel=r"$\tau$ (s)", title=LABEL[t], ylim=(-0.6, 1.2))
        ax.title.set_color("black")
        if t == "lowland":
            ax.set_ylabel(r"$\alpha^*(\tau)$ of the flight")
            ax.legend([Line2D([], [], color="0.3", ls=ls, lw=fs.LW) for ls in ("-", "--")], ["chained (paper)", "pooled"], frameon=False, fontsize=6, loc="lower left")
        fs.letter(ax, "abc"[TERRAINS.index(t)], x=-0.05 if t != "lowland" else -0.14)
    fz.FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(fz.FIGURES / f"pooled_vs_chained.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("drawn pooled_vs_chained", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    assert fz.FREEZE, "run with XC_FREEZE=1"
    if a.figure_only:
        res = json.loads(OUT.read_text())
    else:
        res = {}
        for t in TERRAINS:
            res[t] = one(t)
            print(t, res[t]["max_abs_diff"], flush=True)
    res = fz.stamp(res, "relief80 flights with a departure (dep3km), chained and pooled MSD", departure="dep3km")
    OUT.write_text(json.dumps(res))
    print("->", OUT)
    figure(res)
