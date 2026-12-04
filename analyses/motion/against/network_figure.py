"""out/network.pdf from out/network.json (aggregate_network.py): (a) the survival of the follows, routes against null routes, both delta;
(b) C(u) of the routes, of the crest network, of the straightest-continuation walks and, for reference, of the crest paths; (c) the share of the
bend explained by the three crest curves.

    uv run python -m analyses.motion.against.network_figure [--json PATH] [--out PATH]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

from analyses.motion import figstyle as fs
from analyses.motion.decomposition.figures import at_guide, curve

OUT = Path(__file__).parent / "out"
STORY = Path(__file__).resolve().parents[1] / "story"
JUMP, SAME = "#D55E00", "#0072B2"
SIZE = 9  # pt, the printed size: the figures are drawn at the text width
ROUTE, NULL = "#E69F00", "#7A7A7A"
NET, WALK, PATHS = "#0072B2", "#009E73", "#000000"


def figure(r, path):
    fs.apply()
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.5), gridspec_kw=dict(wspace=0.45))
    a, b, c = axes
    F = r["follows"]["follow"]
    for delta, ls in zip(F, ("-", ":")):
        x = np.array(F[delta]["paired"]["edges"])
        curve(a, x, F[delta]["paired"]["survival"], ROUTE, rf"routes, $\delta$ = {delta} m", ls=ls)
        curve(a, x, F[delta]["null"]["survival"], NULL, rf"null routes, $\delta$ = {delta} m", ls=ls)
    a.set(xscale="log", yscale="log", xlabel=r"follow $x$ (m)", title=r"share of follows $>x$", xlim=(100, 1e5), ylim=(1e-3, 1))
    a.legend(frameon=False, loc="lower left", fontsize=6)
    G = r["geometry"]
    s, u = np.array(G["s_m"]), np.array(G["u_m"])
    at_guide(b, 0.0)
    curve(b, s, G["routes"]["cos"], ROUTE, "routes")
    curve(b, s, G["paths"]["cos"], PATHS, "crest paths", ls="--", shade=0.1)
    curve(b, u, G["net"]["cos"], NET, "crest network")
    curve(b, u, G["walk"]["cos"], WALK, "straightest walks")
    b.set(xscale="log", xlabel=r"$u$ (m)", title=r"$C(u)$", xlim=(100, 4e4), ylim=(-0.2, 1))
    b.legend(frameon=False, loc="lower left", fontsize=6)
    at_guide(c, 1.0)
    curve(c, s, G["paths"]["share"], PATHS, "crest paths", ls="--", shade=0.1)
    curve(c, s, G["net"]["share"], NET, "crest network")
    curve(c, s, G["walk"]["share"], WALK, "straightest walks")
    c.set(xscale="log", xlabel=r"$s$ (m)", title="explained fraction", xlim=(s[0], s[-1]), ylim=(0, 3.6))
    for ax, letter in zip(axes, "abc"):
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        fs.letter(ax, letter)
    fig.savefig(path)
    plt.close(fig)


def tidy(axes, letters="abc"):
    for ax, letter in zip(axes, letters):
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        fs.letter(ax, letter, x=-0.2)


def below(ax, ncol=2, dy=-0.2):
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, dy), ncol=ncol, handlelength=1.6, columnspacing=1.0, borderaxespad=0)


def geometry_figure(r, path):
    """network_geometry.pdf: (a) C(u) of the routes, the main ridge paths, the whole network and the straightest walks; (b) the share of the bend
    explained by the three crest objects."""
    fs.apply(SIZE)
    fig, (a, b) = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 3.0), gridspec_kw=dict(wspace=0.35))
    G = r["geometry"]
    s, u = np.array(G["s_m"]), np.array(G["u_m"])
    a.axvspan(3000, 10000, color=fs.GUIDE, alpha=0.25, lw=0, zorder=0)
    at_guide(a, 0.0)
    curve(a, s, G["routes"]["cos"], ROUTE, "routes")
    curve(a, s, G["paths"]["cos"], PATHS, "main ridge lines", ls="--", shade=0.1)
    curve(a, u, G["net"]["cos"], NET, "whole network")
    curve(a, u, G["walk"]["cos"], WALK, "straightest walks")
    a.set(xscale="log", xlabel=r"$u$ (m)", ylabel=r"$C(u)$", xlim=(100, 3e4), ylim=(-0.2, 1))
    at_guide(b, 1.0)
    curve(b, s, G["paths"]["share"], PATHS, "main ridge lines", ls="--", shade=0.1)
    curve(b, s, G["net"]["share"], NET, "whole network")
    curve(b, s, G["walk"]["share"], WALK, "straightest walks")
    b.set(xscale="log", xlabel=r"$s$ (m)", ylabel="explained fraction", xlim=(s[0], 3e4), ylim=(0, 3.6))
    tidy((a, b), "ab")
    below(a, ncol=1)
    below(b, ncol=1)
    fig.savefig(path)
    plt.close(fig)


def follow_figure(r, path):
    """network_follow.pdf: (a) the distance d to the network, routes against null routes; (b) the survival of the along-length of the follows,
    delta = 250 m solid and 150 m dashed; (c) the off-crest stretches g between consecutive follows, jumps against same crest, routes (solid) and null routes (dashed)."""
    fs.apply(SIZE)
    fig, grid = plt.subplots(2, 2, figsize=(fs.TEXT_WIDTH_IN, 6.2), gridspec_kw=dict(wspace=0.45, hspace=0.9))
    a, b, c, key_ax = grid.flat
    axes = (a, b, c)
    D, F = r["follows"]["distance"], r["follows"]["follow"]
    x = np.array(D["paired"]["edges"])
    for key, color, label in (("paired", ROUTE, "routes"), ("null", NULL, "null routes")):
        curve(a, x, D[key]["cdf"], color, label)
    for delta in F:
        a.axvline(float(delta), color=fs.GUIDE, lw=0.6, zorder=0)
    a.set(xscale="log", xlabel=r"$d$ (m)", ylabel=r"share of points within $d$", xlim=(10, 1e4), ylim=(0, 1))
    for delta, ls in (("250", "-"), ("150", "--")):
        x = np.array(F[delta]["paired"]["edges"])
        for key, color, label in (("paired", ROUTE, "routes"), ("null", NULL, "null routes")):
            curve(b, x, F[delta][key]["along"]["survival"], color, rf"{label}, $\delta$ = {delta} m", ls=ls)
    b.set(xscale="log", yscale="log", xlabel=r"along-length $x$ (m)", ylabel=r"share of follows $>x$", xlim=(10, 1e5), ylim=(1e-3, 1))
    J = F["250"]
    x = np.array(J["paired"]["jumps"]["edges"])
    for key, ls in (("paired", "-"), ("null", "--")):
        for gap, color, name in (("jump_gap", JUMP, "jump"), ("same_gap", SAME, "same crest")):
            curve(c, x, J[key]["jumps"][gap]["cdf"], color, f"{name}, {'routes' if key == 'paired' else 'null routes'}", ls=ls, shade=0.15 if key == "paired" else 0.0)
    c.set(xscale="log", xlabel=r"off-crest stretch $g$ (m)", ylabel=r"share of stretches $\leq g$", xlim=(100, 3e4), ylim=(0, 1))
    tidy(axes)
    below(a, ncol=1, dy=-0.33)
    below(b, ncol=1, dy=-0.33)
    key_ax.axis("off")
    key_ax.legend(*c.get_legend_handles_labels(), frameon=False, loc="center left", handlelength=1.6)
    fig.savefig(path)
    plt.close(fig)


def story_figures(r, folder):
    geometry_figure(r, folder / "network_geometry.pdf")
    follow_figure(r, folder / "network_follow.pdf")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", type=Path, default=OUT / "network.json")
    p.add_argument("--out", type=Path, default=OUT / "network.pdf")
    p.add_argument("--story", action="store_true", help="write network_geometry.pdf and network_follow.pdf into story/figures instead")
    args = p.parse_args()
    r = json.loads(args.json.read_text())
    if args.story:
        story_figures(r, STORY / "figures")
    else:
        figure(r, args.out)


if __name__ == "__main__":
    main()
