"""The figures of the decomposition, from out/full/decomposition.json (aggregate.py), as PDF in story/figures/:
decomposition_alpha (main), decomposition_stasis, decomposition_zeta, decomposition_collapse and, when the file has the
opening check, decomposition_opening.

    uv run python -m analyses.motion.decomposition.figures [--json PATH] [--out DIR]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyses.motion import figstyle as fs

HERE = Path(__file__).parent
FIGURES = HERE.parent / "story" / "figures"
OBJ = {"flight": ("#000000", "flight"), "route_clock": ("#0072B2", "route + clock"), "route": ("#E69F00", "route"),
       "clock": ("#009E73", "clock"), "stasis_jump": ("#CC79A7", "stasis + jump")}
MAIN = ("flight", "route_clock", "route", "clock")
AXIS_TAU = r"$\tau$ (s)"
BAND_ALPHA = 0.25


def curve(ax, lags, q, color, label=None, lw=fs.LW, ls="-", shade=BAND_ALPHA):
    """A curve with its band; `q` is {"value", "band"} over the lags."""
    ax.fill_between(lags, *q["band"], color=color, alpha=shade, lw=0)
    ax.plot(lags, q["value"], color=color, lw=lw, ls=ls, label=label)


def at_guide(ax, y=1.0):
    ax.axhline(y, color=fs.GUIDE, lw=0.6, zorder=0)


def lag_axis(ax, lags):
    ax.set(xscale="log", xlim=(lags[0], lags[-1]))


def alpha_figure(r, path):
    """(a) alpha* of the four objects with the window of H; (b) the product alpha*_route h against alpha*_route+clock;
    (c) the error of the chords as a share of the flight's alpha*."""
    lags = np.array(r["chain"]["lags"])
    fig = plt.figure(figsize=(fs.TEXT_WIDTH_IN, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.5, wspace=0.35)
    top, left, right = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    w = r["window"]
    top.axvspan(w["start"], w["end"], color=fs.GUIDE, alpha=0.15, lw=0, label="window of $H$")
    at_guide(top)
    at_guide(top, 0.5)
    for k in MAIN:
        color, label = OBJ[k]
        curve(top, lags, r["chain"]["alpha"][k], color, label if k != "clock" else r"clock ($=h$)")
        h = r["window"]["H"][k]["value"]
        top.plot([w["start"], w["end"]], [h, h], color=color, lw=0.8, ls=fs.FIT_DASH)
    top.set(ylabel=r"$\alpha^*(\tau)$", ylim=(0.25, 1.03), xlabel=AXIS_TAU)
    lag_axis(top, lags)
    top.legend(frameon=False, ncol=3, loc="lower left")
    fs.letter(top, "a")

    c = r["clock"]
    at_guide(left, 0.5)
    curve(left, lags, c["route_clock"], OBJ["route_clock"][0], "route + clock")
    curve(left, lags, c["product"], "#000000", r"$\alpha^*_\mathrm{route}\times h$", ls="--", lw=1.0)
    left.set(ylabel=r"$\alpha^*(\tau)$", ylim=(0.25, 1.03), xlabel=AXIS_TAU)
    lag_axis(left, lags)
    left.legend(frameon=False, loc="lower left")
    fs.letter(left, "b")

    err = {"value": (100 * np.array(c["chord_error"]["value"])).tolist(), "band": (100 * np.array(c["chord_error"]["band"])).tolist()}
    curve(right, lags, err, OBJ["route_clock"][0])
    at_guide(right, 0.0)
    right.set(ylabel=r"chord error (%)", xlabel=AXIS_TAU)
    lag_axis(right, lags)
    fs.letter(right, "c")
    fig.savefig(path)
    plt.close(fig)


def stasis_figure(r, path):
    """alpha* of route + clock (chords), stasis + jump and the flight."""
    lags = np.array(r["chain"]["lags"])
    fig, ax = plt.subplots(figsize=(fs.TEXT_WIDTH_IN * 0.6, 2.8))
    at_guide(ax)
    for k in ("flight", "route_clock", "stasis_jump"):
        color, label = OBJ[k]
        curve(ax, lags, r["chain"]["alpha"][k], color, label)
    ax.set(ylabel=r"$\alpha^*(\tau)$", ylim=(0.25, 1.03), xlabel=AXIS_TAU)
    lag_axis(ax, lags)
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(path)
    plt.close(fig)


def zeta_figure(r, path):
    """(a) zeta(q) of the four objects with the line q H_object; (b) zeta(q) - q H_object."""
    q = np.array(r["q"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 2.9), gridspec_kw={"wspace": 0.35})
    for k in MAIN:
        color, label = OBJ[k]
        z, h = r["zeta"]["zeta"][k], r["zeta"]["H"][k]["value"]
        a.fill_between(q, *z["band"], color=color, alpha=BAND_ALPHA, lw=0)
        a.plot(q, z["value"], color=color, lw=fs.LW, marker="o", ms=2.5, label=label)
        a.plot(q, q * h, color=color, lw=0.8, ls=fs.FIT_DASH)
        d = r["zeta"]["dev"][k]
        b.fill_between(q, *d["band"], color=color, alpha=BAND_ALPHA, lw=0)
        b.plot(q, d["value"], color=color, lw=fs.LW, marker="o", ms=2.5)
    at_guide(b, 0.0)
    a.set(xlabel="$q$", ylabel=r"$\zeta(q)$")
    b.set(xlabel="$q$", ylabel=r"$\zeta(q)-q\,H_\mathrm{object}$")
    a.legend(frameon=False, loc="upper left")
    fs.letter(a, "a")
    fs.letter(b, "b")
    fig.savefig(path)
    plt.close(fig)


def collapse_figure(r, path):
    """One panel per object: the densities of log10(|d|/v) - H_object log10(tau) at the four lags of the histograms."""
    fig, axes = plt.subplots(1, len(MAIN), figsize=(fs.TEXT_WIDTH_IN, 2.4), sharey=True, gridspec_kw={"wspace": 0.12})
    shades = plt.cm.viridis(np.linspace(0.05, 0.85, len(r["collapse"]["flight"]["taus"])))
    x = np.array(r["collapse"]["flight"]["x"])
    seen = np.any([np.max(c["density"], axis=0) > 1e-3 for c in r["collapse"].values()], axis=0)
    for ax, k, letter in zip(axes, MAIN, "abcd"):
        c = r["collapse"][k]
        for d, t, color in zip(c["density"], c["taus"], shades):
            ax.plot(c["x"], np.maximum(d, 1e-4), color=color, lw=1.0, label=f"{t} s")
        ax.set(yscale="log", ylim=(1e-3, 8), xlim=(x[seen].min(), x[seen].max()))
        ax.set_title(f"{letter}  {OBJ[k][1]}", loc="left", fontsize=plt.rcParams["font.size"])
        ax.text(0.96, 0.95, f"$H={c['H']:.2f}$", transform=ax.transAxes, ha="right", va="top")
    fig.supxlabel(r"$\log_{10}(|\Delta|/v)-H\,\log_{10}\tau$", fontsize=plt.rcParams["font.size"], y=-0.04)
    axes[0].set(ylabel="density")
    axes[0].legend(frameon=False, loc="lower left", fontsize=plt.rcParams["font.size"] - 1)
    fig.savefig(path)
    plt.close(fig)


def opening_figure(r, path):
    """alpha* of the flight (a) and of the route (b) for the pieces with an opening above the threshold and for the others."""
    o = r["opening"]
    lags = np.array(max(o["open"]["lags"], o["closed"]["lags"], key=len))
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 2.9), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, k, letter in zip(axes, ("flight", "route"), "ab"):
        at_guide(ax)
        at_guide(ax, 0.5)
        curve(ax, np.array(o["open"]["lags"]), o["open"]["alpha"][k], OBJ[k][0], rf"opening $>{o['threshold']:g}$")
        curve(ax, np.array(o["closed"]["lags"]), o["closed"]["alpha"][k], OBJ[k][0], rf"opening $\leq{o['threshold']:g}$", ls=fs.FIT_DASH, shade=BAND_ALPHA / 2)
        ax.set(xlabel=AXIS_TAU, ylim=(None, 1.03))  # the closed pieces go below 0 at the long lags
        lag_axis(ax, lags)
        ax.set_title(f"{letter}  {OBJ[k][1]}", loc="left", fontsize=plt.rcParams["font.size"])
        ax.legend(frameon=False, loc="lower left")
    axes[0].set(ylabel=r"$\alpha^*(\tau)$")
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", type=Path, default=HERE / "out" / "full" / "decomposition.json")
    p.add_argument("--out", type=Path, default=FIGURES)
    args = p.parse_args()
    fs.apply()
    r = json.loads(args.json.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    alpha_figure(r, args.out / "decomposition_alpha.pdf")
    stasis_figure(r, args.out / "decomposition_stasis.pdf")
    zeta_figure(r, args.out / "decomposition_zeta.pdf")
    collapse_figure(r, args.out / "decomposition_collapse.pdf")
    if "opening" in r:
        opening_figure(r, args.out / "decomposition_opening.pdf")
    print(f"figures in {args.out}")


if __name__ == "__main__":
    main()
