"""Known-null test of the November label, in physical units (deck of 2026-12-16; replaces design_ladder_light_slide, which was in % of the relief contrast).

High mountains, November rule (design 1: a window of L = 1000 s counts as G only if it lies inside one contact lasting tau* = 38.1 min), gap alpha*_G - alpha*_A read at 710 s, 95% bands.
Three sets of "companions" pick which stretches of pilot i count as G: real contacts, same-place pilots 20-60 min apart (never met), random same-day pilots (time-shifted, never met).
Rows: real contacts and same-place pilots only (2026-12-16: the random-pilot row and the terrain row were dropped for clarity).
Source: analyses/motion/group/out/freeze/relief80_groups_decisive.json (t2/1000/high/d1c/<frame>_tstar, t5/contrast/710).

    common/memguard.sh 1 uv run python meetings/2026-12/groups_paper/fig/ladder_figure.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import slide_figures_v2 as sf

SRC = sf.ROOT / "analyses" / "motion" / "group" / "out" / "freeze" / "relief80_groups_decisive.json"
ROWS = [("real", "companion", sf.GA, "o"), ("near", "fake", "#8a8a8a", "s")]


def q(x):
    (a, b) = x["band"]
    return x["value"], min(a, b), max(a, b)


def main():
    d = json.loads(SRC.read_text())
    t2 = d["t2"]["1000"]["high"]["d1c"]
    terr = q(d["t5"]["contrast"]["710"]["LLminusHM"])
    for f, *_ in ROWS:
        assert t2[f + "_tstar"]["lag"] == 710
    with sf.fd.rc(sf.SIZE):
        fig, ax = plt.subplots(figsize=(2.6, 2.0))
        sf.frame(ax, (-1.6, 0.6))
        labels = []
        for i, (f, lab, col, mk) in enumerate(ROWS):
            v, lo, hi = q(t2[f + "_tstar"]["gap"])
            print(f"{lab:32s} {v:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            y = -i
            sf.dot(ax, y, v, lo, hi, col, mk, filled=(f == "real"))
            labels.append((y, lab, col))
        print(f"terrain {terr[0]:+.3f} [{terr[1]:+.3f}, {terr[2]:+.3f}]")
        ax.set_yticks([y for y, _, _ in labels])
        ax.set_yticklabels([lab for _, lab, _ in labels])
        for tl, (_, _, c) in zip(ax.get_yticklabels(), labels):
            tl.set_color(c)
        ax.set_xlim(-0.01, 0.06)
        ax.set_xticks([0, 0.02, 0.04])
        ax.set_xlabel("gap in \u03b1*", labelpad=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        sf.LINE_W = 0.55 * 415.4  # the figure sits in a column of 0.55 \linewidth
        sf.fits(fig, "ladder_slide", 0.55)


if __name__ == "__main__":
    main()
