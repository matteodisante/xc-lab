"""Figures of the referee round (items 4 and 6, 2026-12-10), drawn from the freeze outputs into out/freeze/figures/ (the existing figures are not overwritten):

  durations_legs        Supplementary: (a-d) Kaplan-Meier CCDF of the durations of glides, searches, climbs and breaks per terrain, (e-g) CCDF of the leg lengths (distance between
                        turn-backs after departure) per terrain x rho class, (h) all legs per terrain; log-log; the kept law of the window fit (referee_tails.py) dashed.
  alpha_terrain_dep_v2  alpha*(tau) of the flight per terrain: pooled (dotted), open flights (solid), returned flights (dashed), 95% bands.
  opening_dep_v2        opening_dep with, in panel b, a linear-y inset of the negative lobe of C(u) of the returned flights.
  split_terrain_dep_v2  split_terrain_dep with panel a (and b) drawn on the lags where -ln alpha* is defined (numbers_tex.ln_defined_lags: the rule of \\LastLagLnDefined).

    XC_FREEZE=1 MEMGUARD_OFF=1 uv run python -m analyses.motion.paper.referee_figures [durations_legs alpha opening split]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from analyses.motion import figstyle as fs
from analyses.motion import freeze as fz
from analyses.motion.paper import figures, opening, opening_figure
from analyses.motion.paper import numbers_tex as nt
from analyses.motion.paper import referee_tails as rt
from common import palette

HERE = Path(__file__).parent
SRC = HERE / "out" / "freeze" if fz.FREEZE else HERE / "out"
FIGURES = fz.FIGURES
COLOR = palette.TERRAIN
LABEL = figures.LABEL
LONG = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
CLASS_LS = {"open": "-", "between": ":", "returned": "--"}


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def load(name):
    return json.loads((SRC / name).read_text())


def fit_line(ax, fit):
    """The kept law of a window fit (referee_tails.window_fit) as a thin dashed black line over its window."""
    if not fit:
        return
    a, b = fit["x_window"]
    xs = np.logspace(np.log10(a), np.log10(b), 30)
    y = np.exp(fit["exp"]["ln_a"] + fit["exp"]["slope"] * xs) if fit["kept"] == "exp" else np.exp(fit["power"]["ln_a"]) * xs ** (-fit["power"]["beta"])
    ax.plot(xs, y, color="k", lw=0.6, ls="--")


def durations_legs(T=None):
    T = T or load("relief80dep_referee_tails.json")
    fig = plt.figure(figsize=(fs.TEXT_WIDTH_IN, 4.9))
    gs = fig.add_gridspec(2, 4, hspace=0.5, wspace=0.35)
    for j, ph in enumerate(rt.PHASES):
        ax = fig.add_subplot(gs[0, j])
        for short, long in LONG.items():
            d = T["durations"][long][ph]
            x, S = np.array(d["x_s"]), np.array(d["S"])
            k = x <= d["x_end_s"]
            ax.plot(x[k], S[k], color=COLOR[short], lw=fs.LW, label=LABEL[short])
            fit_line(ax, d["fit"])
        ax.set(xscale="log", yscale="log", xlim=(10, 4000), ylim=(1e-3, 1.2), xlabel="duration (s)", title=ph + "s")
        ax.title.set_color("black")
        if j == 0:
            ax.set_ylabel(r"$S(x)=P(\mathrm{duration}>x)$")
            fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=6.5, ncol=3, loc="lower center", bbox_to_anchor=(0.45, 0.955))  # above the panels: every place inside (a) meets a curve
        fs.letter(ax, "abcd"[j], x=-0.28 if j == 0 else -0.2)
    for j, short in enumerate(LONG):
        ax = fig.add_subplot(gs[1, j])
        for cl in ("open", "between", "returned"):
            d = T["legs"][f"{LONG[short]}/{cl}"]
            x, S, (lo, hi) = np.array(d["x_km"]), np.array(d["S"]["value"]), np.array(d["S"]["band"])
            k = x <= d["x_end_km"]  # the curve ends where fewer than 100 legs are at risk
            ax.fill_between(x[k], lo[k], hi[k], color=COLOR[short], alpha=0.2, lw=0)
            ax.plot(x[k], S[k], color=COLOR[short], ls=CLASS_LS[cl], lw=fs.LW)
            fit_line(ax, d["fit"])
        ax.set(xscale="log", yscale="log", xlim=(0.25, 500), ylim=(1e-2, 1.2), xlabel="leg length (km)", title=LABEL[short])
        ax.title.set_color("black")
        if j == 0:
            ax.set_ylabel(r"$S(x)=P(\mathrm{leg}>x)$")
            ax.legend(handles=[Line2D([], [], color="0.3", ls=CLASS_LS[c], lw=fs.LW, label=c) for c in CLASS_LS] + [Line2D([], [], color="k", ls="--", lw=0.6, label="kept fit")],
                      frameon=False, fontsize=5.5, loc="lower left")
        fs.letter(ax, "efg"[j], x=-0.28 if j == 0 else -0.2)
    ax = fig.add_subplot(gs[1, 3])
    for short, long in LONG.items():
        d = T["legs"][f"{long}/all"]
        x, lo, hi, S = np.array(d["x_km"]), np.array(d["S"]["band"][0]), np.array(d["S"]["band"][1]), np.array(d["S"]["value"])
        k = x <= d["x_end_km"]
        ax.fill_between(x[k], lo[k], hi[k], color=COLOR[short], alpha=0.2, lw=0)
        ax.plot(x[k], S[k], color=COLOR[short], lw=fs.LW, label=LABEL[short])
    ax.set(xscale="log", yscale="log", xlim=(0.25, 500), ylim=(1e-3, 1.2), xlabel="leg length (km)", title="all classes")
    ax.title.set_color("black")
    fs.letter(ax, "h", x=-0.2)
    save(fig, "durations_legs")


def alpha_terrain_v2():
    """Three panels (all flights, open, returned), one curve per terrain, shared axes (3 curves per panel)."""
    S, O = load("relief80dep_summary.json"), load("relief80dep_opening.json")["alpha"]
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.7), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
    titles = {"all": "all flights", "open": r"open ($\rho>0.8$)", "returned": r"returned ($\rho<0.2$)"}
    for ax, cl in zip(axes, ("all", "open", "returned")):
        for short in figures.TERRAINS:
            if cl == "all":
                q = S["terrains"][short]["alpha"]
                lags, ser, ls = q["lags"], q["series"]["flight"], ":"
            else:
                c = O[f"{LONG[short]}/{cl}"]
                lags, ser, ls = c["lags"], c["alpha_series"]["flight"], CLASS_LS[cl]
            figures.band_plot(ax, lags, ser, COLOR[short], ls=ls, alpha=0.15, lw=1.2)
        ax.axhline(1.0, color=figures.REF, lw=0.6, ls="--", zorder=0)
        ax.axhline(0.5, color=figures.REF, lw=0.6, ls="--", zorder=0)
        ax.axvline(figures.HOUR, color=fs.GUIDE, lw=0.6, ls=":", zorder=0)
        ax.set(xscale="log", xlabel=figures.AXIS_TAU, ylim=(-0.6, 1.03))
        ax.set_title(titles[cl], fontsize=7)
    axes[0].text(figures.HOUR * 1.08, -0.5, "1 h", color="#777777", fontsize=6.5)
    axes[0].set_ylabel(r"$\alpha^*(\tau)$")
    h = [Line2D([], [], color=COLOR[short], lw=2.5, label=f"{LABEL[short]} ({S['terrains'][short]['counts']['flights']:,} flights)") for short in figures.TERRAINS]
    axes[1].legend(handles=h, frameon=False, loc="lower center", fontsize=6, handlelength=1.4)
    for a, l in zip(axes, "abc"):
        fs.letter(a, l, x=-0.14 if a is axes[0] else -0.04)
    save(fig, "alpha_terrain_dep_v2")


def opening_v2():
    """(a) histogram of rho per terrain; (b) C(u) of the open routes (semilog-y); (c) C(u) of the returned routes (linear, shows the negative lobe); 3 curves per panel."""
    S = load("relief80dep_opening.json")
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.9), gridspec_kw={"wspace": 0.55, "left": 0.08, "right": 0.995, "bottom": 0.2, "top": 0.9})  # printed at 0.9 of the text width (459 pt): 8 pt text stays 8 pt
    opening_figure.panel_hist(axes[0], S, leg=7.5, xlabel="$\\rho$ = |landing $-$ take-off|\n/ max distance")
    for ax, cl in zip(axes[1:], ("open", "returned")):
        for short in ("lowland", "low", "high"):
            d = S["legs"]["groups"][f"{LONG[short]}/{cl}"]["decomp_flight"]
            u = np.array(d["u_m"]) / 1e3
            c = d["curves"]["C_all"]
            k = u <= 70
            ax.fill_between(u[k], np.array(c["band"][0], float)[k], np.array(c["band"][1], float)[k], color=COLOR[short], alpha=0.25, lw=0)
            ax.plot(u[k], np.array(c["value"], float)[k], color=COLOR[short], ls=opening_figure.LS[cl], lw=fs.LW)
        ax.set(xlim=(0, 70), xlabel=r"$u$ (km)", ylabel=r"$C(u)$ of the route")
        ax.set_title(f"{cl} routes" + (" (semilog-y)" if cl == "open" else " (linear)"), fontsize=8)
    axes[1].set(yscale="log", ylim=(0.1, 1.05), yticks=[0.1, 0.2, 0.5, 1], yticklabels=["0.1", "0.2", "0.5", "1"])
    axes[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[2].axhline(0, color=fs.GUIDE, lw=0.6)
    axes[2].set_ylim(-0.4, 1.0)
    for a, l in zip(axes, "abc"):
        fs.letter(a, l, x=-0.2)
    save(fig, "opening_dep_v2")


def split_terrain_v2():
    """figures.split_terrain on the lags of numbers_tex.ln_defined_lags (panel a: one line per term with its 95% band on a log-y axis, |factorization error| dashed; panel b: the dominant term)."""
    S = load("relief80dep_summary.json")
    fig = plt.figure(figsize=(fs.TEXT_WIDTH_IN, 4.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.6, 1.0], hspace=0.55, wspace=0.12)
    first = None
    defined = {t: set(nt.ln_defined_lags(S["terrains"][t])) for t in figures.TERRAINS}
    for j, t in enumerate(figures.TERRAINS):
        ax = fig.add_subplot(gs[0, j], sharey=first)
        first = first or ax
        tm, al = S["terrains"][t]["terms"], S["terrains"][t]["alpha"]
        ok = np.array([l in defined[t] for l in al["lags"]])
        lags = np.array(al["lags"], float)[ok]
        floor = 1e-4  # bands are clipped here so that fill_between works on the log axis
        for k in ("topology", "dynamics", "breaks"):
            d = tm["series"][k]
            v = np.array(d["value"], float)[ok]
            lo, hi = (np.clip(np.array(d["band"][i], float)[ok], floor, None) for i in (0, 1))
            ax.fill_between(lags, lo, hi, color=figures.TERM_COLOR[k], alpha=0.3, lw=0)
            ax.plot(lags, np.where(v > 0, v, np.nan), color=figures.TERM_COLOR[k], lw=1.5 if k != "breaks" else 1.8, label=figures.TERM_LABEL[k])
        d = tm["series"]["composition"]
        ax.plot(lags, np.abs(np.array(d["value"], float)[ok]), color=palette.TERM["factorization"], lw=0.8, ls="--", label="|factorization error|")
        for x in (100, 1000, 10000):
            ax.axvline(x, color=fs.GUIDE, lw=0.4, ls=":", zorder=0)
        ax.set(xscale="log", yscale="log", xlim=(10, 2.2e4), ylim=(1e-3, 5), xlabel=figures.AXIS_TAU, title=LABEL[t])
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=6))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(axis="y", which="major", color=fs.GUIDE, lw=0.3, alpha=0.6)
        ax.title.set_color("black")
        if j == 0:
            ax.set_ylabel(r"$-\ln\alpha^*$ (terms, log scale)")
            ax.legend(frameon=False, loc="upper left", fontsize=5.8, handlelength=1.6)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        fs.letter(ax, "a" if j == 0 else "", x=-0.05 if j == 0 else 0)
    ax.text(0.03, 0.97, "bands: 95%\nvalues below 1e-3\nnot shown", transform=ax.transAxes, ha="left", va="top", fontsize=5.5, color="#777777")
    ax = fig.add_subplot(gs[1, :])
    grid = sorted({l for t in figures.TERRAINS for l in S["terrains"][t]["alpha"]["lags"]})
    names = list(figures.TERM_COLOR)
    mat = np.full((len(figures.TERRAINS), len(grid)), np.nan)
    for i, t in enumerate(figures.TERRAINS):
        for l, d in zip(S["terrains"][t]["alpha"]["lags"], S["terrains"][t]["terms"]["dominant"]):
            if d is not None and l in defined[t]:
                mat[i, grid.index(l)] = names.index(d)
    edges = np.r_[grid[0] / 1.1, np.sqrt(np.array(grid[1:]) * np.array(grid[:-1])), grid[-1] * 1.1]
    ax.pcolormesh(edges, np.arange(len(figures.TERRAINS) + 1), np.ma.masked_invalid(mat), cmap=ListedColormap([figures.TERM_COLOR[k] for k in names]), vmin=-0.5, vmax=2.5)
    ax.set(xscale="log", xlabel=figures.AXIS_TAU, yticks=np.arange(len(figures.TERRAINS)) + 0.5, yticklabels=[LABEL[t] for t in figures.TERRAINS])
    ax.invert_yaxis()
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("dominant term at each lag", fontsize=7)
    for k in names:
        ax.bar(np.nan, np.nan, color=figures.TERM_COLOR[k], label=figures.TERM_LABEL[k])
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.45), fontsize=6)
    fs.letter(ax, "b", x=-0.05)
    save(fig, "split_terrain_dep_v2")


STEPS = {"durations_legs": durations_legs, "alpha": alpha_terrain_v2, "opening": opening_v2, "split": split_terrain_v2}


def main():
    fs.apply()
    for k in (sys.argv[1:] or STEPS):
        STEPS[k]()
        print("drawn", k, flush=True)


if __name__ == "__main__":
    main()
