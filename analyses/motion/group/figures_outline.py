"""The two summary figures of the groups outline (story/paper_groups_outline.tex): figures/design_ladder and figures/bounds_forest, from the frozen JSONs of out/freeze/.

design_ladder: the same high-mountain flights under five designs, gap alpha*_G - alpha*_A (flight, at the key lag 0.8 L, 95% band) at L = 2000 and 4000 s, one row per design:
  1 windows kept inside G (equal_windows.py, A weighted on position);   bridge: the ITT windows kept only when they stay in their state (v4.py, contained);
  2 stretch label, every window followed (v4.py, A weighted on landing-scaled position x hour);   3 past label with landing-scaled position (v6_past.py, variant pos);
  past-only: past label, elapsed time x hour x distance x straightness (v6_past.py, variant full).
Rows 3 and past-only are at D = tau* = 38.1 min. The grey strip is +/- the bound of the past-only design (largest |band end| over L = 1000, 2000, 4000 s, as in the outline's \\BEnd); the tick is the
relief contrast of the motion paper at 1000 s (story/motion_numbers.tex: alpha* lowland - high mountains).

bounds_forest: the past-only design per terrain (rows: lowland, low mountains, high mountains, each at L = 1000, 2000, 4000 s), gap in % of alpha* of the terrain at 1000 s (motion paper), 95% band,
D = 38.1 min filled, D = 10 min open; the tick is the relief contrast in % of alpha* of high mountains.

    common/memguard.sh 1 uv run python -m analyses.motion.group.figures_outline
    FIG_SRC=<folder of JSONs> ... for a folder other than out/freeze (development)
"""

import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from analyses.motion import figstyle as fs
from analyses.motion.group import figures_sag as fg
from analyses.motion.group.figures_equal import tint
from common import palette

HERE = Path(__file__).parent
SRC = Path(os.environ.get("FIG_SRC", HERE / "out" / "freeze"))
MOTION_NUMBERS = HERE.parents[2] / "story" / "motion_numbers.tex"
TEXT_WIDTH_IN = 7.08  # revtex4-2, onecolumn: 510 pt; figures are drawn at the width they are printed at (IncFig fraction x this), so 8 pt stays 8 pt
TAU_STAR = "2285"  # D in s of the primary past-only design (38.1 min), the key of v6_past.py
D_SHORT = "600"
TERR = ("lowland", "low", "high")
OBJ = "flight"


def J(name):
    return json.loads((SRC / name).read_text())


def motion_macro(name):
    """Value of \\newcommand{\\name}{value} of story/motion_numbers.tex."""
    m = re.search(r"\\newcommand\{\\" + name + r"\}\{([^}]*)\}", MOTION_NUMBERS.read_text())
    return float(m.group(1))


def alpha_1000():
    return {"lowland": motion_macro("AlphaFlightOneZeroZeroZeroLL"), "low": motion_macro("AlphaFlightOneZeroZeroZeroLM"), "high": motion_macro("AlphaFlightOneZeroZeroZeroHM")}


def relief_contrast():
    a = alpha_1000()
    return a["lowland"] - a["high"]


def past_gap(P, L, t, D, variant):
    """Quote {value, band} of the past-only gap of the flight object (A weighted as `variant`), or None."""
    a = P[str(L)][t].get(D, {}).get("real", {}).get("alpha", {}).get(variant)
    return a["key"][OBJ]["w"]["gap"] if a and a.get("key") else None


def bound(P, t, D, variant="full", Ls=(1000, 2000, 4000)):
    """Largest |band end| of the past-only gap over the L."""
    ends = []
    for L in Ls:
        q = past_gap(P, L, t, D, variant)
        if q:
            ends += [abs(q["band"][0]), abs(q["band"][1])]
    return max(ends)


def ladder_rows():
    """[(label, {L: quote})] of the five designs for high mountains."""
    E, V, P = J("relief80_groups_equal.json")["results"], J("relief80_groups_v4.json")["test1_itt"], J("relief80_groups_v6_past.json")
    Ls = (2000, 4000)
    return P, [
        ("1  windows kept inside G", {L: E[str(L)]["high"]["gap"]["paired_w G-A"][OBJ]["at_0.8_L"] for L in Ls}),
        ("bridge: design-2 windows,\nkept only if they stay", {L: V["q0.1_contained"][str(L)]["high"]["key"][OBJ]["w"]["gap"] for L in Ls}),
        ("2  stretch label,\nevery window followed", {L: V["q0.1"][str(L)]["high"]["key"][OBJ]["w"]["gap"] for L in Ls}),
        ("3  past label, position\nscaled by the landing", {L: past_gap(P, L, "high", TAU_STAR, "pos") for L in Ls}),
        ("past-only design:\nelapsed time", {L: past_gap(P, L, "high", TAU_STAR, "full") for L in Ls}),
    ]


def design_ladder():
    P, rows = ladder_rows()
    relief = relief_contrast()
    b = bound(P, "high", TAU_STAR)
    fs.apply(8)
    fig, ax = plt.subplots(figsize=(0.75 * TEXT_WIDTH_IN, 2.9))
    ax.axvspan(-b, b, color=fs.GUIDE, alpha=0.35, lw=0, zorder=0)
    ax.axvline(0, color="0.4", lw=0.6, zorder=1)
    ax.axvline(relief, color="k", lw=1.0, ls=(0, (2, 2)), zorder=1)
    ax.text(relief - 0.003, len(rows) - 0.45, "relief contrast\nlowland $-$ high\nmountains", ha="right", va="top", fontsize=7)
    shade = {2000: 0.6, 4000: 1.0}
    for i, (label, q) in enumerate(rows):
        y = len(rows) - 1 - i
        for L, dy in ((2000, 0.15), (4000, -0.15)):
            g = q[L]
            if not g:
                continue
            c = tint(palette.GAP["G-A"], shade[L])
            ax.errorbar([g["value"]], [y + dy], xerr=[[g["value"] - g["band"][0]], [g["band"][1] - g["value"]]], fmt="o", ms=4, color=c, capsize=2, lw=1.2, zorder=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=7.5)
    ax.set(xlim=(-0.035, 0.15), ylim=(-0.6, len(rows) - 0.3), xlabel=r"$\alpha^*_G-\alpha^*_A$ (flight, high mountains)")
    ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], marker="o", ls="", ms=4, color=tint(palette.GAP["G-A"], shade[L]), label=f"$L$ = {L} s") for L in (2000, 4000)]
    handles.append(plt.Rectangle((0, 0), 1, 1, color=fs.GUIDE, alpha=0.35, lw=0, label=f"$\\pm$ bound of the past-only design ({b:.3f})"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, fontsize=7, columnspacing=1.2, handletextpad=0.3)
    fg.save(fig, "design_ladder")


def bounds_forest():
    P = J("relief80_groups_v6_past.json")
    a1000 = alpha_1000()
    relief_pct = 100 * relief_contrast() / a1000["high"]
    fs.apply(8)
    fig, ax = plt.subplots(figsize=(0.7 * TEXT_WIDTH_IN, 4.0))
    ax.axvline(0, color="0.4", lw=0.6, zorder=1)
    ax.axvline(relief_pct, color="k", lw=1.0, ls=(0, (2, 2)), zorder=1)
    ax.text(relief_pct - 0.4, 0.5, "relief contrast\n(% of $\\alpha^*$ of high\nmountains)", ha="right", va="top", fontsize=7)
    y, ticks, labels, groups = 0.0, [], [], []
    for t in TERR:
        color = tint(palette.TERRAIN[t], 1.0)
        dark = tint(palette.TERRAIN[t], 1.0) if t != "lowland" else "#4f9a3a"
        start = y
        for L in (1000, 2000, 4000):
            for D, dy, filled in ((TAU_STAR, 0.16, True), (D_SHORT, -0.16, False)):
                q = past_gap(P, L, t, D, "full")
                if not q:
                    continue
                v, lo, hi = (100 * x / a1000[t] for x in (q["value"], *q["band"]))
                ax.errorbar([v], [-(y + dy)], xerr=[[v - lo], [hi - v]], fmt="o", ms=4, mfc=dark if filled else "white", mec=dark, color=dark, capsize=2, lw=1.2, zorder=3)
            ticks.append(-y)
            labels.append(f"{L} s")
            y += 1
        groups.append((t, -(start + 1.0)))
        y += 0.6
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.5)
    for t, yy in groups:
        ax.text(-0.17, yy, fg.LABEL[t], transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8, fontweight="bold", color="k")
    ax.set(xlim=(-8, 19), ylim=(-(y - 0.1), 0.6), xlabel=r"gap $\alpha^*_G-\alpha^*_A$ (% of $\alpha^*$ of the terrain at 1000 s)")
    ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], marker="o", ls="", ms=4, mfc="0.3", mec="0.3", color="0.3", label="$D$ = 38.1 min"),
               Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec="0.3", color="0.3", label="$D$ = 10 min")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=7)
    fg.save(fig, "bounds_forest")


if __name__ == "__main__":
    design_ladder()
    bounds_forest()
