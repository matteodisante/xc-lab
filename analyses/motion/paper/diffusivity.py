"""Scale-dependent diffusivity D(tau) = MSD*(tau) / (4 tau) of the flight, per terrain, beside alpha*(tau) (figures diffusivity_dep and diffusivity_pooled).

MSD* is the chained mean square displacement of the frozen decompositions (decomposition/aggregate.chain; per terrain relief80dep3km_freeze/<terrain>/decomposition.json for all flights,
and, for the open flights rho > 0.8, SSD_DATA/xc-lab/motion/relief80_extra/opening_decomposition_dep3km_freeze/<terrain>_open.json). Nothing is recomputed: D is MSD* / (4 tau) in units of
10^3 m^2/s, and its 95% band is the band of MSD* divided by the same constant (a percentile of x / c is the percentile of x over c, exact). Each curve stops at its last lag with 100 flights
(the lags of the chain). D grows as tau in the ballistic regime (alpha* = 1), is flat where the flight diffuses (alpha* = 1/2) and falls where alpha* < 1/2.

K(tau) = MSD*(tau) / tau^(2 alpha*(tau)) is the prefactor of the local power law MSD ~ K tau^(2 alpha*): its unit is m^2 s^(-2 alpha*), so it changes with alpha* (this is why D is the
quantity to compare across lags). Point estimates only: the draws of MSD* and alpha* are not stored in the decomposition files, so K has no band. K_span_decades = log10(max K / min K)
over the lags where both exist.

Pooled D: the pooled MSD of paper/pooled_vs_chained.py (relief80dep_pooled_vs_chained.json, key pooled_msd: the mean over all the pieces that enter each lag, no chaining, same pieces,
cells and pigeonhole draws) divided by 4 tau, against the chained D, all flights.

Output out/freeze/relief80dep_diffusivity.json:
  <terrain>: {all, open: {lags, flights (at each lag), D: {value, band} (10^3 m^2/s), K: {value} (point estimates), K_span_decades,
                          at: {"60"|"9350": {lag_s, D: [value, [lo, hi]]}}, last: {lag_s, D: [value, [lo, hi]]},
                          max (all only): {lag_s, D: [value, [lo, hi]]}},
              pooled: {lags, D: {value, band} (pooled, 10^3 m^2/s), at: {"9350": {lag_s, D_pooled: [value, [lo, hi]], D_chained: [value, [lo, hi]], pooled_over_chained (point values)}}}}
and figures/diffusivity_dep.pdf/png (a: K of all flights, b: D of all flights, c: D of open flights), meetings/2026-12/motion_paper/fig/diffusivity_slide.pdf (a, b, c with larger text, for the deck) and figures/diffusivity_pooled.pdf/png (chained against pooled D, all flights).

    XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 2 uv run python -m analyses.motion.paper.diffusivity [--figure-only]
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import argparse
import json
from pathlib import Path

import numpy as np

from analyses.motion import freeze as fz

HERE = Path(__file__).parent
OUT = fz.out("relief80dep_diffusivity.json")
SLIDE = HERE.parents[2] / "meetings" / "2026-12" / "motion_paper" / "fig" / "diffusivity_slide.pdf"
POOLED = HERE / "out" / "freeze" / "relief80dep_pooled_vs_chained.json"
DECOMP = HERE.parent / "decomposition" / "out" / "relief80dep3km_freeze"
OPEN = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80_extra/opening_decomposition_dep3km_freeze")
TERRAINS = ("lowland", "low", "high")
LONG = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
UNIT = 1e3  # D is quoted in 10^3 m^2/s
AT = (60, 9350)


def d_of(lags, q):
    """{value, band} of D = MSD / (4 tau) in 10^3 m^2/s from {value, band: [lo list, hi list]} of the MSD in m^2."""
    c = 4.0 * np.asarray(lags, float) * UNIT
    return {"value": (np.asarray(q["value"], float) / c).tolist(), "band": [(np.asarray(b, float) / c).tolist() for b in q["band"]]}


def quote_at(D, lags, lag):
    i = lags.index(lag)
    return {"lag_s": int(lag), "D": [D["value"][i], [D["band"][0][i], D["band"][1][i]]]}


def one_set(chain, with_max):
    lags = [int(x) for x in chain["lags"]]
    msd, alpha = chain["msd"]["flight"], chain["alpha"]["flight"]
    D = d_of(lags, msd)
    K = [m / t ** (2 * a) if a is not None and m is not None else None for m, t, a in zip(msd["value"], lags, alpha["value"])]
    Kf = np.array([k for k in K if k is not None], float)
    res = {"lags": lags, "flights": [int(x) for x in chain["flights"]], "D": D, "K": {"value": K, "note": "point estimates (MSD* / tau^(2 alpha*)); the draws are not stored, so no band"},
           "K_span_decades": float(np.log10(Kf.max() / Kf.min())),
           "at": {str(a): quote_at(D, lags, a) for a in AT}, "last": quote_at(D, lags, lags[-1])}
    if with_max:
        i = int(np.argmax(D["value"]))
        res["max"] = quote_at(D, lags, lags[i])
    return res


def one(terrain, pooled, have_open):
    r = {"all": one_set(json.loads((DECOMP / terrain / "decomposition.json").read_text())["chain"], True)}
    if have_open:
        r["open"] = one_set(json.loads((OPEN / f"{terrain}_open.json").read_text())["chain"], False)
    P = pooled[terrain]
    assert P["lags"] == r["all"]["lags"]
    Dp = d_of(P["lags"], P["pooled_msd"])
    i = P["lags"].index(9350)
    dc, dpv = r["all"]["D"]["value"][i], Dp["value"][i]
    r["pooled"] = {"lags": P["lags"], "D": Dp,
                   "at": {"9350": {"lag_s": 9350, "D_pooled": [dpv, [Dp["band"][0][i], Dp["band"][1][i]]], "D_chained": [dc, [r["all"]["D"]["band"][0][i], r["all"]["D"]["band"][1][i]]],
                                   "pooled_over_chained": dpv / dc}}}
    return r


def compute():
    pooled = json.loads(POOLED.read_text())
    have_open = OPEN.exists()
    if not have_open:
        print("SSD_DATA not mounted: open flights left out", flush=True)
    return {t: one(t, pooled, have_open) for t in TERRAINS}


def figures(res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from analyses.motion import figstyle as fs
    from analyses.motion.paper.figures_v7 import band_curve, plain_log_ticks
    from common import palette

    color = palette.TERRAIN
    grey = "#777777"
    fs.apply(7)
    fz.FIGURES.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(fz.FIGURES / f"{name}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("drawn", name, flush=True)

    def finish(ax, plain_y=True):
        ax.axvline(9350, color=fs.GUIDE, lw=0.6, ls=":", zorder=0)
        ax.set(xscale="log", yscale="log", xlim=(10, 5e4), xlabel=r"lag $\tau$ (s)")
        plain_log_ticks(ax.xaxis)
        if plain_y:
            plain_log_ticks(ax.yaxis)

    ylab = "D(τ) = MSD*/4τ (10³ m²/s)"
    # ---- diffusivity_dep
    # K alone on the left, a wider gap, then the two D panels (same quantity, shared y) close together
    fig = plt.figure(figsize=(fs.TEXT_WIDTH_IN, 2.5))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 0.42, 1, 1], wspace=0.12)
    a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[2])
    c = fig.add_subplot(gs[3])
    axes = [a, b, c]
    c.sharey(b)
    for t in TERRAINS:
        A = res[t]["all"]
        lags = np.array(A["lags"], float)
        K = np.array([np.nan if k is None else k for k in A["K"]["value"]])
        a.plot(lags, K, color=color[t], lw=1.3)
        band_curve(b, lags, A["D"]["value"], *A["D"]["band"], color[t], lw=1.3, label=f"{LONG[t]} ({A['flights'][0]:,})")
        if "open" in res[t]:
            O = res[t]["open"]
            band_curve(c, np.array(O["lags"], float), O["D"]["value"], *O["D"]["band"], color[t], lw=1.3)
    # zoom on the near-constant part of K (lowland at all lags, every terrain below ~200 s), linear y
    ins = a.inset_axes([0.15, 0.45, 0.47, 0.32])
    for t in TERRAINS:
        A = res[t]["all"]
        ins.plot(A["lags"], [np.nan if k is None else k for k in A["K"]["value"]], color=color[t], lw=1.1)
    ins.set_xscale("log")
    ins.set(xlim=(10, 3e4), ylim=(0, 400))
    ins.set_yticks([0, 200, 400])
    ins.tick_params(labelsize=5, length=2, pad=1)
    plain_log_ticks(ins.xaxis)
    ins.set_title("zoom, linear $y$", fontsize=5.5, pad=1.5)
    for ax in axes:
        finish(ax, plain_y=ax is not a)
    a.text(9350 / 1.12, 0.97, "2.6 h", color=grey, fontsize=6, ha="right", va="top", transform=a.get_xaxis_transform())
    a.set_ylabel(r"$K$ (m$^2$ s$^{-2\alpha^*}$)")
    a.set_title("$K=\\mathrm{MSD}^*/\\tau^{2\\alpha^*}$:\nunits change with $\\alpha^*$", fontsize=7, pad=3)
    b.set_ylabel(ylab)
    b.set_title("all flights", fontsize=7, pad=3)
    c.set_title(r"open flights ($\rho>0.8$)", fontsize=7, pad=3)
    b.set_ylim(0.04, 3000)
    # guides: slope 1 (ballistic, D proportional to tau) and flat (diffusion)
    for ax in (b, c):
        ax.plot([12, 120], [0.06, 0.6], color=grey, lw=0.7, ls="--", zorder=1)
        ax.plot([700, 12000], [0.1, 0.1], color=grey, lw=0.7, ls="--", zorder=1)
        ax.text(150, 0.5, "ballistic", fontsize=6, color=grey, ha="left", va="center")
        ax.text(700, 0.12, "diffusion (flat)", fontsize=6, color=grey, ha="left", va="bottom")
    b.legend(frameon=False, loc="upper left", fontsize=5.8, handlelength=1.3, borderaxespad=0.1)
    plt.setp(c.get_yticklabels(), visible=False)
    for ax, s in zip(axes, "abc"):
        fs.letter(ax, s, x=-0.26 if s != "c" else -0.06)
    save(fig, "diffusivity_dep")

    # ---- slide version: K, then the two D panels, wide and low, larger text
    fs.apply(9)
    fig = plt.figure(figsize=(10.0, 3.1))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 0.3, 1, 1], wspace=0.08)
    k, b, c = fig.add_subplot(gs[0]), fig.add_subplot(gs[2]), fig.add_subplot(gs[3])
    c.sharey(b)
    ins = k.inset_axes([0.16, 0.47, 0.46, 0.32])
    for t in TERRAINS:
        A = res[t]["all"]
        K = [np.nan if v is None else v for v in A["K"]["value"]]
        k.plot(A["lags"], K, color=color[t], lw=1.6)
        ins.plot(A["lags"], K, color=color[t], lw=1.2)
        band_curve(b, np.array(A["lags"], float), A["D"]["value"], *A["D"]["band"], color[t], lw=1.6,
                   label=f"{LONG[t]} ({A['flights'][0]:,})")
        if "open" in res[t]:
            O = res[t]["open"]
            band_curve(c, np.array(O["lags"], float), O["D"]["value"], *O["D"]["band"], color[t], lw=1.6)
    for ax in (b, c):
        finish(ax)
        ax.plot([12, 120], [0.06, 0.6], color=grey, lw=0.8, ls="--", zorder=1)
        ax.plot([700, 12000], [0.1, 0.1], color=grey, lw=0.8, ls="--", zorder=1)
        ax.text(150, 0.5, "ballistic", fontsize=8, color=grey, ha="left", va="center")
        ax.text(700, 0.12, "diffusion (flat)", fontsize=8, color=grey, ha="left", va="bottom")
        ax.text(9350 / 1.12, 0.97, "2.6 h", color=grey, fontsize=8, ha="right", va="top", transform=ax.get_xaxis_transform())
    finish(k, plain_y=False)
    k.text(9350 / 1.12, 0.97, "2.6 h", color=grey, fontsize=8, ha="right", va="top", transform=k.get_xaxis_transform())
    k.set_ylabel(r"$K$ (m$^2$ s$^{-2\alpha^*}$)")
    k.set_title(r"units of $K$ change with $\alpha^*$", fontsize=9, pad=3, color="#C0392B")
    ins.set_xscale("log")
    ins.set(xlim=(10, 3e4), ylim=(0, 400))
    ins.set_yticks([0, 200, 400])
    ins.tick_params(labelsize=7, length=2, pad=1)
    plain_log_ticks(ins.xaxis)
    ins.set_title("zoom, linear $y$", fontsize=7.5, pad=1.5)
    b.set_ylim(0.04, 3000)
    b.set_ylabel("D(τ) (10³ m²/s)")
    b.set_title("all flights", fontsize=9, pad=3)
    c.set_title(r"open flights ($\rho>0.8$)", fontsize=9, pad=3)
    b.legend(frameon=False, loc="upper left", fontsize=8, handlelength=1.3, borderaxespad=0.1)
    plt.setp(c.get_yticklabels(), visible=False)
    # the definitions, one line above each group of panels: K above (a), D above (b, c)
    pk, pb, pc = k.get_position(), b.get_position(), c.get_position()
    fig.text((pk.x0 + pk.x1) / 2, pk.y1 + 0.1, r"$\mathrm{MSD}^*=K\,\tau^{2\alpha^*}$", fontsize=12, ha="center", va="bottom")
    fig.text((pb.x0 + pc.x1) / 2, pb.y1 + 0.1, r"$D(\tau)=\mathrm{MSD}^*/4\tau$", fontsize=12, ha="center", va="bottom")
    SLIDE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SLIDE, bbox_inches="tight")
    plt.close(fig)
    print("drawn", SLIDE, flush=True)
    fs.apply(7)

    # ---- diffusivity_pooled
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.5), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, t in zip(axes, TERRAINS):
        lags = np.array(res[t]["all"]["lags"], float)
        for D, ls, al in ((res[t]["all"]["D"], "-", 0.25), (res[t]["pooled"]["D"], "--", 0.12)):
            ax.fill_between(lags, *D["band"], color=color[t], alpha=al, lw=0)
            ax.plot(lags, D["value"], color=color[t], ls=ls, lw=1.3)
        finish(ax)
        ax.set_title(LONG[t], fontsize=7, pad=3)
        fs.letter(ax, "abc"[TERRAINS.index(t)], x=-0.05 if t != "lowland" else -0.2)
    axes[0].set_ylabel(ylab)
    axes[0].legend([Line2D([], [], color="0.3", ls=ls, lw=1.3) for ls in ("-", "--")], ["chained (paper)", "pooled"], frameon=False, fontsize=6, loc="upper left")
    save(fig, "diffusivity_pooled")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    assert fz.FREEZE, "run with XC_FREEZE=1"
    if a.figure_only:
        res = json.loads(OUT.read_text())
    else:
        res = compute()
        res = fz.stamp(res, "relief80 flights with a departure (dep3km): D = MSD*/4 tau from the frozen decompositions", departure="dep3km")
        OUT.write_text(json.dumps(res))
        print("->", OUT)
    for t in TERRAINS:
        print(t, {k: res[t]["all"][k] for k in ("K_span_decades", "at", "last")}, res[t]["all"]["max"], res[t]["pooled"]["at"]["9350"]["pooled_over_chained"], flush=True)
    figures(res)
