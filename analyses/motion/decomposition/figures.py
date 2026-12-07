"""The figures of the decomposition, from out/full/decomposition.json (aggregate.py), as PDF in story/figures/:
decomposition_alpha (main), decomposition_regimes (alpha* and the shares of the split, for the slides), decomposition_selfsim_slide (alpha* of the flight against alpha* = H),
decomposition_product (panel c of the main one, for the slides), decomposition_stasis, decomposition_zeta (and, for the slides, decomposition_moments_slide, decomposition_flatness_slide and decomposition_sq_slide), decomposition_collapse (and, narrower, for the slides: decomposition_collapse_slide and decomposition_collapse_width_slide, rescaled by the measured width) and, when the file has the
opening check, decomposition_opening.

When --long (the json of aggregate.py --cohort 12500) exists: decomposition_flatness_long_slide and decomposition_collapse_long_slide.

    uv run python -m analyses.motion.decomposition.figures [--json PATH] [--long PATH] [--out DIR]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyses.motion import figstyle as fs
from analyses.motion.decomposition.aggregate import width_collapse

HERE = Path(__file__).parent
FIGURES = HERE.parent / "story" / "figures"
ROLLED = HERE.parent / "model" / "out" / "full" / "rolled_clock.json"  # route + own clock rolled (model/aggregate_rolled.py), the second curve of the inset of (c)
OBJ = {"flight": ("#000000", "flight"), "route_clock": ("#0072B2", "route + clock"), "route": ("#E69F00", "route"),
       "clock": ("#009E73", "clock"), "stasis_jump": ("#CC79A7", "stasis + jump")}
MAIN = ("flight", "route_clock", "route", "clock")
BREAKS = "#777777"  # the share of the motion inside the breaks
AXIS_TAU = r"$\tau$ (s)"
REGIMES = (50, 600)  # s; the lags where the terms that lower alpha* change: breaks, topology + intermittency, topology alone
BAND_ALPHA = 0.25
REGIME_ALPHA = 0.15  # the shade of the regimes of lag in the slide figures
CONTROL_COLOR = "#D55E00"  # the control lag of the collapse, outside the viridis shades
AXIS_COLLAPSE = r"$\log_{10}(|\Delta r|/v)-H\log_{10}\tau$"
SLIDE_WIDTH_IN = 5.7  # the width of the text of a 16:9 slide


def curve(ax, lags, q, color, label=None, lw=fs.LW, ls="-", shade=BAND_ALPHA):
    """A curve with its band; `q` is {"value", "band"} over the lags."""
    ax.fill_between(lags, *q["band"], color=color, alpha=shade, lw=0)
    ax.plot(lags, q["value"], color=color, lw=lw, ls=ls, label=label)


def at_guide(ax, y=1.0):
    ax.axhline(y, color=fs.GUIDE, lw=0.6, zorder=0)


def lag_axis(ax, lags):
    ax.set(xscale="log", xlim=(lags[0], lags[-1]))


def alpha_figure(r, path):
    """(a) alpha* of the four objects with the window of H; (b) the topology, dynamics, composition gap and breaks shares of
    -ln alpha*_flight; (c) the product alpha*_route alpha*_clock against alpha*_route+clock; (d) the errors of route and
    route + clock as a share of the flight's alpha*."""
    lags = np.array(r["chain"]["lags"])
    fig = plt.figure(figsize=(fs.TEXT_WIDTH_IN, 9.0))  # taller: room for the inset of (c)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 1, 1.5], hspace=0.55, wspace=0.35)
    top, middle = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, :])
    left, right = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])
    w = r["window"]
    top.axvspan(w["start"], w["end"], color=fs.GUIDE, alpha=0.15, lw=0, label="window of $H$")
    at_guide(top)
    at_guide(top, 0.5)
    for k in MAIN:
        color, label = OBJ[k]
        curve(top, lags, r["chain"]["alpha"][k], color, label)
        h = r["window"]["H"][k]["value"]
        top.plot([w["start"], w["end"]], [h, h], color=color, lw=0.8, ls=fs.FIT_DASH)
    top.set(ylabel=r"$\alpha^*(\tau)$", ylim=(0.25, 1.03), xlabel=AXIS_TAU)
    lag_axis(top, lags)
    top.legend(frameon=False, ncol=3, loc="lower left")
    fs.letter(top, "a")

    c = r["clock"]
    at_guide(left, 0.5)
    curve(left, lags, c["route_clock"], OBJ["route_clock"][0], "route + clock")
    curve(left, lags, c["product"], "#000000", r"$\alpha^*_\mathrm{route}\,\alpha^*_\mathrm{clock}$", ls="--", lw=1.0)
    left.set(ylabel=r"$\alpha^*(\tau)$", ylim=(0.0, 1.03), xlabel=AXIS_TAU)  # room below the curves for the inset
    lag_axis(left, lags)
    left.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.45))  # above the inset
    fs.letter(left, "c")
    # inset: relative error of the factorization, (product - route + clock) / route + clock
    rel = 100 * np.array(c["product_minus_route_clock"]["value"]) / np.array(c["route_clock"]["value"])
    small = plt.rcParams["font.size"] - 2
    ins = left.inset_axes([0.50, 0.17, 0.42, 0.25])
    ins.plot(lags, rel, color="#000000", lw=1.0, label="own clock")
    rolled = ROLLED.exists() and json.loads(ROLLED.read_text())  # model/aggregate_rolled.py: the same with the clock rolled
    if rolled and rolled["lags"] == lags.tolist() and rolled["counts"]["pieces"] == r["counts"]["pieces"]:
        ins.plot(lags, 100 * np.array(rolled["product_rolled"]["value"]), color="#777777", lw=1.0, ls="--", label="own clock, shifted")
        both = np.r_[rel, 100 * np.array(rolled["product_rolled"]["value"])]
        low = both.min() - 0.2
        ins.set_ylim(low, low + (both.max() - low) / 0.5)  # the upper half is the room of the legend
        ins.legend(frameon=False, fontsize=small - 1, loc="upper left", handlelength=1.5, borderaxespad=0.2, labelspacing=0.2)
    ins.axhline(0.0, color=fs.GUIDE, lw=0.6)
    ins.set_xscale("log")
    ins.set_xlim(lags[0], lags[-1])
    ins.tick_params(labelsize=small, length=2, pad=1)
    ins.set_title("relative error (%)", fontsize=small, pad=2)

    for k in ("route", "route_clock"):
        e = r["error"][k]
        color, label = OBJ[k]
        curve(right, lags, {"value": 100 * np.array(e["value"]), "band": 100 * np.array(e["band"])}, color, label)
    right.plot(lags, 100 * np.array(r["error"]["clock_term"]["value"]), color=OBJ["clock"][0], lw=1.0, ls="--",
               label=r"clock term of $\varepsilon_\mathrm{route}$")
    at_guide(right, 0.0)
    right.set(ylabel=r"$\varepsilon(\tau)$ (%)", xlabel=AXIS_TAU, ylim=(-4.5, None))
    lag_axis(right, lags)
    right.legend(frameon=False, loc="lower left")
    fs.letter(right, "d")

    for k, color, label, ls in (("topology_share", OBJ["route"][0], "topology", "-"), ("dynamics_share", OBJ["clock"][0], "intermittency", "-"),
                                ("gap_share", "#000000", "factorization error", "--"), ("breaks_share", BREAKS, "inside slow phases", "-")):
        curve(middle, lags, r[k], color, label, ls=ls)
    at_guide(middle, 0.0)
    at_guide(middle, 1.0)
    middle.set(ylabel=r"term / $(-\ln\alpha^*_\mathrm{flight})$", xlabel=AXIS_TAU, ylim=(-0.1, 1.4))
    lag_axis(middle, lags)
    middle.legend(frameon=False, ncol=2, loc="upper left")
    fs.letter(middle, "b")
    fig.savefig(path)
    plt.close(fig)


def regimes_figure(r, path):
    """For the slides: (a) alpha* of the four objects, dashed their H over the window of H; (b) the four terms of -ln alpha*_flight (topology, dynamics, composition,
    breaks; the composition term labelled "coupling") over -ln alpha*_flight, its three regimes of lag shaded: breaks, topology + intermittency, topology alone."""
    lags = np.array(r["chain"]["lags"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.2, 1.7), gridspec_kw={"wspace": 0.28})
    edges = (lags[0], *REGIMES, lags[-1])
    colors = (BREAKS, OBJ["clock"][0], OBJ["route"][0])
    names = ("breaks", "topology +\nintermittency", "topology")
    for ax in (a, b):
        for x, color in zip(REGIMES, (BREAKS, OBJ["route"][0])):
            ax.axvline(x, color=color, lw=1.0, alpha=0.7)
    for lo, hi, color, name, ha in zip(edges[:-1], edges[1:], colors, names, ("center", "left", "center")):
        b.axvspan(lo, hi, color=color, alpha=REGIME_ALPHA, lw=0)
        b.annotate(name, (np.sqrt(lo * hi) if ha == "center" else lo, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 3),
                   textcoords="offset points", ha=ha, va="bottom", color=color, fontsize=plt.rcParams["font.size"] - 1, fontweight="bold")
    terms = (("topology", OBJ["route"][0], "topology", "-"), ("dynamics", OBJ["clock"][0], "intermittency", "-"),
             ("breaks", BREAKS, "breaks", "-"), ("composition", "#000000", "coupling", "--"))
    at_guide(a)
    at_guide(a, 0.5)
    w = r["window"]
    for k in MAIN:
        color, label = OBJ[k]
        curve(a, lags, r["chain"]["alpha"][k], color, label)
        a.hlines(w["H"][k]["value"], w["start"], w["end"], color=color, lw=0.8, ls=fs.FIT_DASH)
    a.set(ylabel=r"$\alpha^*(\tau)$", ylim=(0.25, 1.03), xlabel=AXIS_TAU)
    lag_axis(a, lags)
    a.legend(frameon=False, loc="lower left")
    for k, color, label, ls in terms:
        curve(b, lags, r[f"{'gap' if k == 'composition' else k}_share"], color, label, ls=ls)
    b.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    at_guide(b, 0.0)
    at_guide(b, 1.0)
    b.set(ylabel=r"term / $(-\ln\alpha^*_\mathrm{flight})$", xlabel=AXIS_TAU, ylim=(-0.05, 1.05))
    lag_axis(b, lags)
    fs.letter(a, "a", y=1.1)
    fs.letter(b, "b", y=1.1)
    fig.savefig(path)
    plt.close(fig)


def selfsim_slide_figure(r, path):
    """For the slides: alpha* of the flight with its band, against the flat line alpha* = H of a self-similar motion over the window of H."""
    lags = np.array(r["chain"]["lags"])
    w = r["window"]
    fig, a = plt.subplots(figsize=(2.9, 2.0))
    at_guide(a)
    at_guide(a, 0.5)
    curve(a, lags, r["chain"]["alpha"]["flight"], OBJ["flight"][0], "flight")
    a.hlines(w["H"]["flight"]["value"], w["start"], w["end"], color="#4A6079", lw=1.0, ls=fs.FIT_DASH, label=r"self-similar: $\alpha^*=H$")
    a.set(ylabel=r"$\alpha^*(\tau)$", ylim=(0.4, 1.03), xlabel=AXIS_TAU)
    lag_axis(a, lags)
    a.legend(frameon=False, loc="lower left")
    fig.savefig(path)
    plt.close(fig)


def product_figure(r, path):
    """alpha* of route + clock against the product alpha*_route alpha*_clock; dotted, the same two from the H fitted on the
    chained MSD* over the window of H."""
    lags = np.array(r["chain"]["lags"])
    fig, ax = plt.subplots(figsize=(fs.TEXT_WIDTH_IN * 0.5, 2.5))
    c, w = r["clock"], r["window"]
    h = {k: w["H"][k]["value"] for k in ("route_clock", "route", "clock")}
    at_guide(ax, 0.5)
    curve(ax, lags, c["route_clock"], OBJ["route_clock"][0], "route + clock")
    curve(ax, lags, c["product"], "#000000", r"$\alpha^*_\mathrm{route}\,\alpha^*_\mathrm{clock}$", ls="--", lw=1.0)
    ax.hlines(h["route_clock"], w["start"], w["end"], color=OBJ["route_clock"][0], lw=0.9, ls=":",
              label=rf"$H_\mathrm{{route+clock}}={h['route_clock']:.2f}$")
    ax.hlines(h["route"] * h["clock"], w["start"], w["end"], color="#000000", lw=0.9, ls=":",
              label=rf"$H_\mathrm{{route}}\,H_\mathrm{{clock}}={h['route'] * h['clock']:.2f}$")
    ax.set(ylabel=r"$\alpha^*(\tau)$", ylim=(0.25, 1.03), xlabel=AXIS_TAU)
    lag_axis(ax, lags)
    ax.legend(frameon=False, loc="lower left")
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


def moments_slide_figure(r, path):
    """For the slides: (a) zeta(q) of the four objects, dashed the line q zeta(2)/2; (b) zeta(q) - q zeta(2)/2 in percent of
    q zeta(2)/2."""
    z, q = r["zeta"], np.array(r["q"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(SLIDE_WIDTH_IN, 2.4), gridspec_kw={"wspace": 0.38})
    for k in MAIN:
        color, label = OBJ[k]
        zz, d = z["zeta"][k], z["dev"][k]
        a.fill_between(q, *zz["band"], color=color, alpha=BAND_ALPHA, lw=0)
        a.plot(q, zz["value"], color=color, lw=fs.LW, marker="o", ms=2.5, label=label)
        a.plot(q, q * z["H"][k]["value"], color=color, lw=0.8, ls=fs.FIT_DASH)
        line = 100 / (q * z["H"][k]["value"])
        b.fill_between(q, *(np.array(d["band"]) * line), color=color, alpha=BAND_ALPHA, lw=0)
        b.plot(q, np.array(d["value"]) * line, color=color, lw=fs.LW, marker="o", ms=2.5)
    a.set(xlabel="$q$", ylabel=r"$\zeta(q)$")
    a.set_title("dashed: $q\\,\\zeta(2)/2$", fontsize=plt.rcParams["font.size"])
    a.legend(frameon=False, loc="lower right", fontsize=plt.rcParams["font.size"] - 1)
    at_guide(b, 0.0)
    b.set(xlabel="$q$", ylabel=r"$\dfrac{\zeta(q)-q\,\zeta(2)/2}{q\,\zeta(2)/2}$ (%)")
    b.set_title("$=0$ if one shape", fontsize=plt.rcParams["font.size"])
    fs.letter(a, "a")
    fs.letter(b, "b")
    fig.savefig(path)
    plt.close(fig)


def flatness_slide_figure(r, path, mark=None):
    """For the slides: the flatness F(tau) = S_4 / S_2^2 of the four objects, with the guides at 1 (all steps of one size)
    and 2 (Gaussian walk in the plane); `mark` (s), a dotted line at that lag."""
    z = r["zeta"]
    lags = np.array(z["lags"])
    fig, ax = plt.subplots(figsize=(SLIDE_WIDTH_IN * 0.62, 2.45))
    for k in MAIN:
        color, label = OBJ[k]
        curve(ax, lags, z["flatness"][k], color, label)
    for y, name in ((1, "$F=1$: all $|\\Delta r|/v$ equal"), (2, "Gaussian walk")):
        at_guide(ax, y)
        ax.text(lags[-1], y, name, ha="right", va="bottom", color="#888888", fontsize=plt.rcParams["font.size"] - 1)
    if mark:
        ax.axvline(mark, color=fs.GUIDE, lw=0.8, ls=":")
    ax.set(xscale="log", xlim=(lags[0], lags[-1]), xlabel=AXIS_TAU, ylabel=r"$F(\tau)=S_4/S_2^{\,2}$")
    ax.legend(frameon=False, loc="center left", fontsize=plt.rcParams["font.size"] - 1)
    fig.savefig(path)
    plt.close(fig)


def sq_slide_figure(r, path, shown=(1.0, 2.0, 3.0, 4.0)):
    """For the slides: S_q(tau) / S_q(first lag) of the flight for the `shown` q, with the least-squares lines of slope zeta(q)."""
    z, q = r["zeta"], np.array(r["q"])
    lags = np.array(z["lags"])
    x = np.log10(lags)
    fig, ax = plt.subplots(figsize=(SLIDE_WIDTH_IN * 0.6, 2.6))
    shades = plt.cm.viridis(np.linspace(0.05, 0.8, len(shown)))
    for qq, color in zip(shown, shades):
        i = list(q).index(qq)
        s = np.array(z["s"]["flight"]["value"][i])
        y = np.log10(s / s[0])
        slope = z["zeta"]["flight"]["value"][i]
        ax.plot(lags, 10 ** y, "o", color=color, ms=2.5, label=rf"$q={qq:g}$")
        ax.plot(lags, 10 ** (y.mean() + slope * (x - x.mean())), color=color, lw=0.8, ls=fs.FIT_DASH)
        ax.text(lags[-1] * 1.25, 10 ** y[-1], rf"$\zeta({qq:g})={slope:.2f}$", color=color, va="center", fontsize=plt.rcParams["font.size"] - 1)
    ax.set(xscale="log", yscale="log", xlim=(lags[0] * 0.8, lags[-1] * 12), xlabel=AXIS_TAU,
           ylabel=rf"$S_q(\tau)\,/\,S_q({lags[0]}\,\mathrm{{s}})$")
    ax.set_title("flight; dashed: least squares", fontsize=plt.rcParams["font.size"])
    ax.legend(frameon=False, loc="upper left", fontsize=plt.rcParams["font.size"] - 1)
    fig.savefig(path)
    plt.close(fig)


def collapse_figure(r, path, size=(fs.TEXT_WIDTH_IN, 2.4), width=False):
    """One panel per object: the densities of log10(|d|/v) - H_object log10(tau) at the four lags of the histograms, on a
    figure of `size` inches; with `width`, of log10(|d|/v) - log10 w(tau), w the measured width of each lag (one shape over
    lags tested alone)."""
    fig, axes = plt.subplots(1, len(MAIN), figsize=size, sharey=True, gridspec_kw={"wspace": 0.12})
    taus = r["collapse"]["flight"]["taus"]
    shades = plt.cm.viridis(np.linspace(0.05, 0.85, len(taus)))
    cs = {k: width_collapse(r["collapse"][k]) if width else r["collapse"][k] for k in MAIN}
    lo = min(np.array(c["x"])[np.max(c["density"], axis=0) > 1e-3].min() for c in cs.values())
    hi = max(np.array(c["x"])[np.max(c["density"], axis=0) > 1e-3].max() for c in cs.values())
    top = 1.5 * max(np.max(c["density"]) for c in cs.values()) if width else 8  # with width, the peak of the route in full
    for ax, k, letter in zip(axes, MAIN, "abcd"):
        c = cs[k]
        for d, t, color in zip(c["density"], taus, shades):
            ax.plot(c["x"], np.maximum(d, 1e-4), color=color, lw=1.0, label=f"{t} s")
        ax.set(yscale="log", ylim=(1e-3, top), xlim=(lo, hi))
        ax.set_title(f"{letter}  {OBJ[k][1]}", loc="left", fontsize=plt.rcParams["font.size"] - 1)
        if not width:
            ax.text(0.96, 0.95, f"$H={c['H']:.2f}$", transform=ax.transAxes, ha="right", va="top")
    xlabel = r"$\log_{10}(|\Delta r|/v)-\log_{10}w(\tau)$" if width else r"$\log_{10}(|\Delta|/v)-H\,\log_{10}\tau$"
    fig.supxlabel(xlabel, fontsize=plt.rcParams["font.size"], y=-0.1)
    axes[0].set(ylabel="density")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=len(MAIN), frameon=False, bbox_to_anchor=(0.5, 1.14),
               handlelength=1.5, columnspacing=1.2)
    fig.savefig(path)
    plt.close(fig)


def collapse_long_slide_figure(r, path, objects=("flight", "route_clock"), control=CONTROL_COLOR):
    """For the slides, from the long cohort: the rescaled densities of log10(|d|/v) - H log10(tau) of `objects`, H fitted on the
    window of the fit; the lags inside it in viridis, the last lag of the histograms (outside the fit) as the control."""
    fig, axes = plt.subplots(1, len(objects), figsize=(SLIDE_WIDTH_IN, 2.1), sharey=True, gridspec_kw={"wspace": 0.1})
    c0 = r["collapse"][objects[0]]
    inside = len(c0["taus"]) - 1
    shades = plt.cm.viridis(np.linspace(0.05, 0.85, inside))
    seen = np.any([np.max(r["collapse"][k]["density"], axis=0) > 1e-3 for k in objects], axis=0)
    x = np.array(c0["x"])
    for ax, k in zip(axes, objects):
        c = r["collapse"][k]
        for d, t, color in zip(c["density"][:inside], c["taus"], shades):
            ax.plot(c["x"], np.maximum(d, 1e-4), color=color, lw=1.0, label=f"{t:,} s".replace(",", " "))
        ax.plot(c["x"], np.maximum(c["density"][inside], 1e-4), color=control, lw=1.8, label=f"{c['taus'][inside]:,} s (control)".replace(",", " "))
        ax.set(yscale="log", ylim=(1e-3, 8), xlim=(x[seen].min(), x[seen].max()), xlabel=AXIS_COLLAPSE)
        ax.set_title(f"{OBJ[k][1]}, $H={c['H']:.2f}$", fontsize=plt.rcParams["font.size"])
    axes[0].set(ylabel="density")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(c0["taus"]), frameon=False, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.5, columnspacing=1.2, fontsize=plt.rcParams["font.size"] - 1)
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
    p.add_argument("--long", type=Path, default=HERE / "out" / "full" / "decomposition_cohort12500.json")
    p.add_argument("--out", type=Path, default=FIGURES)
    args = p.parse_args()
    fs.apply()
    r = json.loads(args.json.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    alpha_figure(r, args.out / "decomposition_alpha.pdf")
    regimes_figure(r, args.out / "decomposition_regimes.pdf")
    selfsim_slide_figure(r, args.out / "decomposition_selfsim_slide.pdf")
    product_figure(r, args.out / "decomposition_product.pdf")
    stasis_figure(r, args.out / "decomposition_stasis.pdf")
    zeta_figure(r, args.out / "decomposition_zeta.pdf")
    moments_slide_figure(r, args.out / "decomposition_moments_slide.pdf")
    flatness_slide_figure(r, args.out / "decomposition_flatness_slide.pdf")
    if args.long.exists():  # the same on the pieces of at least 12 500 s, with the end of the main cohort marked
        flatness_slide_figure(json.loads(args.long.read_text()), args.out / "decomposition_flatness_long_slide.pdf", mark=r["params"]["cohort_s"])
        collapse_long_slide_figure(json.loads(args.long.read_text()), args.out / "decomposition_collapse_long_slide.pdf")
    sq_slide_figure(r, args.out / "decomposition_sq_slide.pdf")
    collapse_figure(r, args.out / "decomposition_collapse.pdf")
    collapse_figure(r, args.out / "decomposition_collapse_slide.pdf", size=(4.6, 1.8))
    collapse_figure(r, args.out / "decomposition_collapse_width_slide.pdf", size=(SLIDE_WIDTH_IN, 2.1), width=True)
    if "opening" in r:
        opening_figure(r, args.out / "decomposition_opening.pdf")
    print(f"figures in {args.out}")


if __name__ == "__main__":
    main()
