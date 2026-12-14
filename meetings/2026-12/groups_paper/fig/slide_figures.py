"""Slide-size versions (16:9) of the three body figures of the groups paper, drawn from the frozen decisive-tests JSON (analyses/motion/group/out/freeze/relief80_groups_decisive.json).

Same quantities and scale as the paper figures (analyses/motion/group/figures_decisive.py, figure_requests.md of story/groups/judges/judges_groups_v5): a gap in % of the relief contrast lowland - high mountains at the same
reading lag, L in minutes. Every text is 14 pt AFTER the scaling that groups_paper_slides.tex applies (\\fig fits the picture in \\linewidth = 415 pt and in the stated fraction of
\\textheight = 252 pt), checked by `fits()`; at most three series per panel; palette from common/palette.py.

    common/memguard.sh 1 uv run python meetings/2026-12/groups_paper/fig/slide_figures.py
    FIG_SRC=<folder of the frozen JSONs> ...   (default: analyses/motion/group/out/freeze of the repository, or of the main checkout if run from a worktree)

design_ladder_slide.pdf  (frame 0.60 of the height)  the known-null test on one panel: design-1 rule (contacts lasting 20 min) and design-2 label (lasting tau* = 38.1 min), L = 17 min,
                         high mountains, on real contacts, near misses and time-shifted contacts; the paper figure adds L = 33 min, both durations and the past-only panel b
bounds_forest_slide.pdf  (0.70)  the past-only headline estimator per terrain (three panels), rows L = 17, 33, 67 min, D = 10, 20, 38.1 min in three shades (no legend: the slide's footnote gives light to dark = 10, 20, 38.1 min; no room at 14 pt), grey strips at +-10% and +-17%, a ring on the cell whose band excludes 0
near_miss_slide.pdf      (0.64)  high mountains, L = 33 min: G - A, P - A, G - P for D = 10 and 20 min, near misses of all passers (left) and of earlier passers only (right)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from analyses.motion.group import decisive_quotes as dq  # noqa: E402
from analyses.motion.group import figures_decisive as fd  # noqa: E402

SIZE = 14
LINE_W, TEXT_H = 415.4, 252.1  # pt: \linewidth and \textheight of groups_paper_slides.tex
MS = 4.2


def big():
    return fd.rc(SIZE)


def fits(fig, name, frac):
    """Save fig as <name>_slide.pdf and return the smallest text size in pt once the deck has scaled the picture to the frame (width 415.4 pt, height frac x 252.1 pt)."""
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = (bb.width + 2 * fd.PAD_IN) * 72, (bb.height + 2 * fd.PAD_IN) * 72
    scale = min(1.0, LINE_W / w, frac * TEXT_H / h)
    eff = fd.min_font(fig) * scale
    print(f"{name}_slide: {w:.0f} x {h:.0f} pt (limit {LINE_W:.0f} x {frac * TEXT_H:.0f}), scale {scale:.2f}, smallest text {eff:.1f} pt")
    assert eff >= SIZE - 0.05, f"{name}: text {eff:.1f} pt after scaling"
    fd.save(fig, name + "_slide", HERE, png=False)
    return eff


# ---------------------------------------------------------------- design ladder
LADDER_ROWS = (("d1c", "t20", "design 1, $\\geq$ 20 min"), ("d2", "tstar", "design 2, $\\geq$ 38.1 min"))
# main deck (groups_paper_slides.tex, formerly the light deck): the same rows named for a listener who has not met "design 1/2"
LADDER_ROWS_LIGHT = (("d2", "tstar", None),)  # only the November group label (a contact lasting tau*); the frame's key names it
LADDER_XLIM = (-16, 53)


def design_ladder(Q, rows=LADDER_ROWS, name="design_ladder"):
    L = 1000
    with big():
        fig, ax = plt.subplots(figsize=(5.75, 1.95 if len(rows) > 1 else 1.3))
        fig.subplots_adjust(left=0.30, right=0.995, top=0.995, bottom=0.27)
        fd.zero_line(ax)
        ticks, y = [], 0.0
        for g, (des, tau, title) in enumerate(rows):
            for f, (color, _, lab) in fd.FRAME.items():  # colour = contact set, marker = design (as in the paper figure)
                fd.point(ax, -y, Q.t2(L, des, f, tau), color, fd.DESIGN_MARKER[des], True, ms=MS, lw=1.5, cap=2, xlim=LADDER_XLIM)
                ticks.append((-y, {"real": "real companion", "near": "near miss", "plc": "time-shifted pilot"}[f]))
                y += 1
            if title:
                ax.text(0.99, 1 - g * 0.5 - 0.02, title, transform=ax.transAxes, ha="right", va="top", fontweight="bold")
            y += 0.45
        ax.set(xlim=LADDER_XLIM, ylim=(-(y - 0.45) + 0.45, 0.55), xlabel="G $-$ A in $\\alpha^*$, % of the relief contrast" if len(rows) > 1 else "$\\alpha^*_\\mathrm{G} - \\alpha^*_\\mathrm{A}$, % of the relief contrast")
        ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([0, 20, 40])
        fits(fig, name, 0.60 if len(rows) > 1 else 0.46)


# ---------------------------------------------------------------- bounds forest
FOREST_XLIM = (-14, 21)
SLIDE_TERR = {"lowland": "lowland", "low": "low mtn.", "high": "high mtn."}


def bounds_forest(Q):
    Ls = (1000, 2000, 4000)
    with big():
        fig, axes = plt.subplots(1, 3, figsize=(5.75, 2.35), sharey=True, sharex=True, gridspec_kw=dict(wspace=0.07, left=0.13, right=0.995, top=0.87, bottom=0.22))
        for ax, t in zip(axes, fd.TERR):
            ax.axvspan(-fd.SIXTH, fd.SIXTH, color=fd.GREY, alpha=0.18, lw=0, zorder=0)
            ax.axvspan(-fd.TENTH, fd.TENTH, color=fd.GREY, alpha=0.32, lw=0, zorder=0)
            fd.zero_line(ax)
            for i, L in enumerate(Ls):
                for D, off in zip(fd.D_ORDER, (-0.27, 0, 0.27)):
                    q = Q.t1(L, t, D)
                    fd.point(ax, -i + off, q, fd.d_color(D), ms=3.6, lw=1.3, cap=1.5, xlim=FOREST_XLIM)
                    if dq.excludes_zero(q):
                        ax.plot([q["value"]], [-i + off], "o", ms=7.5, mfc="none", mec="k", mew=0.9, zorder=4)
            ax.set(xlim=FOREST_XLIM, ylim=(-len(Ls) + 0.5, 0.5))
            ax.set_xticks([-10, 0, 10])
            ax.set_title(SLIDE_TERR[t], pad=2)
            ax.tick_params(axis="y", length=0)
        axes[0].set_yticks([-i for i in range(len(Ls))], [str(dq.L_MIN[L]) for L in Ls])
        axes[0].set_ylabel("$L$ (min)")
        fig.supxlabel("gap, % of lowland $-$ high-mountain contrast", fontsize=SIZE, y=-0.03)
        fits(fig, "bounds_forest", 0.70)


# ---------------------------------------------------------------- near miss
NEAR_XLIM = (-30, 30)
SHORT = {"GA": "G $-$ A", "PA": "P $-$ A", "GP": "G $-$ P"}


def near_miss(Q):
    with big():
        fig, axes = plt.subplots(1, 2, figsize=(5.75, 2.2), sharey=True, sharex=True, gridspec_kw=dict(wspace=0.08, left=0.125, right=0.995, top=0.7, bottom=0.235))
        for ax, (label, title) in zip(axes, (("near_all", "all passers"), ("near_past", "earlier passers only"))):
            fd.zero_line(ax)
            rows = fd.near_rows(Q, label)
            for i, D in enumerate(rows):
                for (c, color, marker, _), dy in zip(fd.SERIES, (-0.25, 0, 0.25)):
                    fd.point(ax, -i - dy, rows[D][c], color, marker, True, ms=MS, lw=1.5, cap=2, xlim=NEAR_XLIM)
            ax.set(xlim=NEAR_XLIM, ylim=(-1.55, 0.55))
            ax.set_xticks([-20, 0, 20])
            ax.set_title(title, pad=3)
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(ax is axes[0])
        axes[0].set_yticks([0, -1], ["10", "20"])
        axes[0].set_ylabel("$D$ (min)")
        fig.supxlabel("difference, % of lowland $-$ high-mountain contrast", fontsize=SIZE, y=-0.02)
        handles = [Line2D([], [], marker=m, ls="", ms=MS, color=c, label=SHORT[k]) for k, c, m, _ in fd.SERIES]
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, handletextpad=0.1, columnspacing=1.2, bbox_to_anchor=(0.56, 1.02))
        fits(fig, "near_miss", 0.64)


if __name__ == "__main__":
    Q = dq.Quotes()
    design_ladder(Q)
    design_ladder(Q, LADDER_ROWS_LIGHT, "design_ladder_light")
    bounds_forest(Q)
    near_miss(Q)
    print("drawn: design_ladder_slide, bounds_forest_slide, near_miss_slide")
