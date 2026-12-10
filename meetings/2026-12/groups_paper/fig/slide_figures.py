"""Slide-size versions of three body figures of the groups paper, drawn from the frozen JSON (analyses/motion/group/out/freeze).

Same quantities as the paper figures (analyses/motion/group/figures_outline.py, figures_near.py); every text at 14 pt, one row of at most
three panels and at most three series per panel, so each reads at a glance on a 16:9 slide. Colours from common/palette.py.

    common/memguard.sh 1 uv run python meetings/2026-12/groups_paper/fig/slide_figures.py
    FIG_SRC=<folder of the frozen JSONs> ...   (default: analyses/motion/group/out/freeze of the repository, or of the main checkout if run from a worktree)

design_ladder_slide.pdf  the high-mountain gap under five designs at L = 2000 and 4000 s (as figures_outline.design_ladder)
bounds_forest_slide.pdf  the past-only gap in % of alpha* per terrain (three panels), rows L, D = 38.1 min filled and 10 min open (as figures_outline.bounds_forest)
near_miss_slide.pdf      high mountains: gap G-A, P-A and G-P at the key lag, rows L, one panel per past D = 10 and 20 min (the paper figure draws the curves along the lag; the key-lag
                         values are the ones the text quotes, \\NrG{..}). Both panels and all three series of the paper figure are kept.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from common import palette  # noqa: E402


def main_checkout():
    """The repository whose out/ holds the frozen JSONs: this one, or the main checkout when run from a git worktree."""
    if (ROOT / "analyses/motion/group/out/freeze").exists():
        return ROOT
    common = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"], capture_output=True, text=True, check=True).stdout.strip()
    return (ROOT / common).resolve().parent


SRC = Path(os.environ.get("FIG_SRC", main_checkout() / "analyses/motion/group/out/freeze"))
MOTION_NUMBERS = ROOT / "story" / "motion_numbers.tex"
TAU_STAR, D_SHORT = "2285", "600"  # D in s: 38.1 and 10 min
TERR = ("lowland", "low", "high")
LABEL = {"lowland": "lowland", "low": "low mtn.", "high": "high mtn."}
OBJ = "flight"
SIZE = 14
GREY = "#8a8a8a"


def big():
    """rc settings for figures drawn at the final size of a beamer 16:9 frame (about 5.9 in wide): every text at SIZE pt."""
    return plt.rc_context({"font.size": SIZE, "axes.labelsize": SIZE, "axes.titlesize": SIZE, "xtick.labelsize": SIZE, "ytick.labelsize": SIZE, "legend.fontsize": SIZE,
                           "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "mathtext.default": "regular", "pdf.fonttype": 42})


def J(name):
    return json.loads((SRC / name).read_text())


def tint(color, share):
    return tuple(1 - share * (1 - c) for c in to_rgb(color))


def motion_macro(name):
    """Value of \\newcommand{\\name}{value} of story/motion_numbers.tex."""
    return float(re.search(r"\\newcommand\{\\" + name + r"\}\{([^}]*)\}", MOTION_NUMBERS.read_text()).group(1))


def alpha_1000():
    return {"lowland": motion_macro("AlphaFlightOneZeroZeroZeroLL"), "low": motion_macro("AlphaFlightOneZeroZeroZeroLM"), "high": motion_macro("AlphaFlightOneZeroZeroZeroHM")}


def past_gap(P, L, t, D, variant="full"):
    """Quote {value, band} of the past-only gap of the flight object (A weighted as `variant`), or None."""
    a = P[str(L)][t].get(D, {}).get("real", {}).get("alpha", {}).get(variant)
    return a["key"][OBJ]["w"]["gap"] if a and a.get("key") else None


def bound(P, t, D, variant="full", Ls=(1000, 2000, 4000)):
    """Largest |band end| of the past-only gap over the L (the grey strip of the ladder)."""
    ends = []
    for L in Ls:
        q = past_gap(P, L, t, D, variant)
        if q:
            ends += [abs(q["band"][0]), abs(q["band"][1])]
    return max(ends)


def design_ladder():
    E, V, P = J("relief80_groups_equal.json")["results"], J("relief80_groups_v4.json")["test1_itt"], J("relief80_groups_v6_past.json")
    Ls = (2000, 4000)
    rows = [
        ("1  windows kept", {L: E[str(L)]["high"]["gap"]["paired_w G-A"][OBJ]["at_0.8_L"] for L in Ls}),
        ("bridge", {L: V["q0.1_contained"][str(L)]["high"]["key"][OBJ]["w"]["gap"] for L in Ls}),
        ("2  stretch label", {L: V["q0.1"][str(L)]["high"]["key"][OBJ]["w"]["gap"] for L in Ls}),
        ("3  landing weights", {L: past_gap(P, L, "high", TAU_STAR, "pos") for L in Ls}),
        ("past-only", {L: past_gap(P, L, "high", TAU_STAR, "full") for L in Ls}),
    ]
    a = alpha_1000()
    relief, b = a["lowland"] - a["high"], bound(P, "high", TAU_STAR)
    shade = {2000: 0.6, 4000: 1.0}
    with big():
        fig, ax = plt.subplots(figsize=(6.0, 2.5))
        ax.axvspan(-b, b, color="#B8B8B8", alpha=0.35, lw=0, zorder=0)
        ax.axvline(0, color="0.4", lw=0.7, zorder=1)
        ax.axvline(relief, color="k", lw=1.2, ls=(0, (2, 2)), zorder=1)
        for i, (_, q) in enumerate(rows):
            y = len(rows) - 1 - i
            for L, dy in ((2000, 0.17), (4000, -0.17)):
                g = q[L]
                if g:
                    ax.errorbar([g["value"]], [y + dy], xerr=[[g["value"] - g["band"][0]], [g["band"][1] - g["value"]]], fmt="o", ms=5, color=tint(palette.GAP["G-A"], shade[L]), capsize=2.5, lw=1.6, zorder=3)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
        ax.set(xlim=(-0.035, 0.15), ylim=(-0.55, len(rows) - 0.45), xlabel=r"$\alpha^*_G-\alpha^*_A$ (high mountains)")
        ax.set_xticks([0, 0.05, 0.10, 0.15], ["0", "0.05", "0.10", "0.15"])
        ax.tick_params(axis="y", length=0)
        handles = [Line2D([], [], marker="o", ls="", ms=5, color=tint(palette.GAP["G-A"], shade[L]), label=f"$L$ = {L} s") for L in Ls]
        handles += [plt.Rectangle((0, 0), 1, 1, color="#B8B8B8", alpha=0.35, lw=0, label="past-only bound"), Line2D([], [], color="k", ls=(0, (2, 2)), lw=1.2, label="relief contrast")]
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=4, frameon=False, handletextpad=0.2, columnspacing=0.8, fontsize=SIZE - 2)
        fig.savefig(HERE / "design_ladder_slide.pdf", bbox_inches="tight")
        plt.close(fig)


def bounds_forest():
    P = J("relief80_groups_v6_past.json")
    a = alpha_1000()
    relief_pct = 100 * (a["lowland"] - a["high"]) / a["high"]
    Ls = (1000, 2000, 4000)
    with big():
        fig, axes = plt.subplots(1, 3, figsize=(6.0, 2.6), sharey=True, sharex=True, gridspec_kw=dict(wspace=0.12, top=0.75, bottom=0.22, left=0.14, right=0.99))
        for ax, t in zip(axes, TERR):
            color = tint(palette.TERRAIN[t], 1.0) if t != "lowland" else "#4f9a3a"
            ax.axvline(0, color="0.4", lw=0.7, zorder=1)
            ax.axvline(relief_pct, color="k", lw=1.2, ls=(0, (2, 2)), zorder=1)
            for i, L in enumerate(Ls):
                for D, dy, filled in ((TAU_STAR, 0.17, True), (D_SHORT, -0.17, False)):
                    q = past_gap(P, L, t, D)
                    if not q:
                        continue
                    v, lo, hi = (100 * x / a[t] for x in (q["value"], *q["band"]))
                    ax.errorbar([v], [-(i + dy)], xerr=[[v - lo], [hi - v]], fmt="o", ms=5, mfc=color if filled else "white", mec=color, color=color, capsize=2.5, lw=1.6, zorder=3)
            ax.set(xlim=(-8, 19), ylim=(-(len(Ls) - 0.45), 0.55))
            ax.set_xticks([0, 10], ["0", "10"])
            ax.set_title(LABEL[t], pad=3)
            ax.tick_params(axis="y", length=0)
        axes[0].set_yticks([-i for i in range(len(Ls))], [str(L) for L in Ls])
        axes[0].set_ylabel("$L$ (s)")
        fig.supxlabel(r"gap $\alpha^*_G-\alpha^*_A$ (% of $\alpha^*$ of the terrain)", fontsize=SIZE, y=-0.04)
        handles = [Line2D([], [], marker="o", ls="", ms=5, mfc="0.3", mec="0.3", color="0.3", label="$D$ = 38.1 min"), Line2D([], [], marker="o", ls="", ms=5, mfc="white", mec="0.3", color="0.3", label="$D$ = 10 min"),
                   Line2D([], [], color="k", ls=(0, (2, 2)), lw=1.2, label="relief contrast")]
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, handletextpad=0.2, columnspacing=0.9, bbox_to_anchor=(0.55, 1.0), fontsize=SIZE - 2)
        fig.savefig(HERE / "bounds_forest_slide.pdf", bbox_inches="tight")
        plt.close(fig)


def near_miss():
    res = J("relief80_groups_v6_near.json")
    Ds = [int(d) for d in res["params"]["D_s"] if int(d) < 1500]  # D = 10 and 20 min; at 38.1 min the near misses are too rare (as the paper figure)
    Ls = [int(L) for L in res["params"]["Ls"]]
    series = (("GA", palette.GAP["G-A"], "G $-$ A"), ("PA", "#52514e", "P $-$ A"), ("GP", "#2a78d6", "G $-$ P"))
    with big():
        fig, axes = plt.subplots(1, len(Ds), figsize=(6.0, 2.7), sharey=True, sharex=True, gridspec_kw=dict(wspace=0.12, top=0.76, bottom=0.24, left=0.14, right=0.99))
        for ax, D in zip(axes, Ds):
            ax.axvline(0, color="0.4", lw=0.7, zorder=1)
            for i, L in enumerate(Ls):
                cell = res.get(str(L), {}).get("high", {}).get(str(D))
                for (k, color, _), dy in zip(series, (0.25, 0, -0.25)):
                    a = (cell[k].get("alpha") or {}) if cell else {}
                    if not a or not a.get("key"):
                        continue
                    g = a["key"][OBJ]["w"]["gap"]
                    ax.errorbar([g["value"]], [-(i + dy)], xerr=[[g["value"] - g["band"][0]], [g["band"][1] - g["value"]]], fmt="o", ms=5, color=color, capsize=2.5, lw=1.6, zorder=3)
            ax.set(ylim=(-(len(Ls) - 0.45), 0.55))
            ax.set_title(f"past $D$ = {D // 60} min", pad=3)
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(ax is axes[0])
            ax.set_xlabel(r"$\alpha^*$ gap")
        axes[0].set_yticks([-i for i in range(len(Ls))], [str(L) for L in Ls])
        axes[0].set_ylabel("$L$ (s)")
        handles = [Line2D([], [], marker="o", ls="", ms=5, color=c, label=lab) for _, c, lab in series]
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, handletextpad=0.2, columnspacing=1.2, bbox_to_anchor=(0.55, 1.0), fontsize=SIZE - 1)
        fig.savefig(HERE / "near_miss_slide.pdf", bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    design_ladder()
    bounds_forest()
    near_miss()
    print("drawn: design_ladder_slide, bounds_forest_slide, near_miss_slide")
