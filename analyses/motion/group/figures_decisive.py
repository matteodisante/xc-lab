"""The three body figures of the groups paper after the decisive tests (story/groups/judges/judges_groups_v5/figure_requests.md): design_ladder, bounds_forest, near_miss.

All three read relief80_groups_decisive.json (decisive.py) through decisive_quotes.py and share one scale: a gap alpha*_G - alpha*_A in % of the relief contrast LL - HM of alpha* at the
same reading lag, one reading lag per window length L (L = 1000, 2000, 4000 s, called 17, 33, 67 min). Series per panel: at most three; palette from common/palette.py.

  design_ladder  a  look-ahead designs on real contacts and on contacts with no simultaneous companion (near misses, time-shifted placebo), high mountains, L = 17 and 33 min:
                    colour = contact set, marker = design (1 rule: a window is kept only while the contact holds; 2 label: a window is group when its contact will last),
                    one column per contact duration (tau*, 20 min), the axis runs far enough that no band is cut;
                 b  the past-only label (unpaired, headline estimator), high mountains, D = 10, 20, 38.1 min, L = 17, 33, 67 min.
  bounds_forest  the past-only headline estimator in all terrains and L, D = 10, 20, 38.1 min (dark sequential triple); strips at +-10% and +-17% of the contrast (the "tenth" and the "sixth" of the text), labelled on the plot.
  near_miss      group - alone (GA), near miss - alone (PA) and group - near miss (GP), high mountains, L = 33 min, D = 10 and 20 min, near misses of all passers (a) and of earlier passers only (b).

Drawn at 3.6 in, text >= 7.5 pt: scaled to the 3.4 in column of the two-column version it stays >= 7 pt, and in the one-column versions (0.72-0.8 of 7.08 in) it is larger.

    FIG_SRC=<freeze folder> [FIG_OUT=<folder of the figures>] common/memguard.sh 1 uv run python -m analyses.motion.group.figures_decisive
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.text import Text

from analyses.motion.group import decisive_quotes as dq
from common import palette

W_IN = 3.6
SIZE = 7.5
PAD_IN = 0.02
OUT = Path(os.environ.get("FIG_OUT", dq.SRC / "figures"))
TERR = ("lowland", "low", "high")
TERR_NAME = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
GREY = "#b8b8b8"
REAL, NEAR, PLC = palette.GAP["G-A"], "#52514e", "#9a9a9a"  # real contacts, near misses, time-shifted placebo
FRAME = {"real": (REAL, "o", "real contacts"), "near": (NEAR, "s", "near misses"), "plc": (PLC, "^", "time-shifted")}  # colour, marker, name (marker used by the slide version)
FRAME_NAME = {"real": "real contacts", "near": "near misses", "plc": "time-shifted contacts"}
DESIGN_MARKER = {"d1c": "o", "d2": "s"}
SERIES = (("GA", REAL, "o", "group $-$ alone"), ("PA", NEAR, "s", "near miss $-$ alone"), ("GP", "#2a78d6", "D", "group $-$ near miss"))
D_ORDER = ("600", "1200", "2285")  # D = 10, 20, 38.1 min
D_SHADE = {"600": 0.6, "1200": 1.0, "2285": 1.45}  # share of the G-A colour (palette.GAP): below 1 tints it, above 1 darkens it; every D is visible on white
XLABEL = "gap $\\alpha^*_G-\\alpha^*_A$, % of the LL $-$ HM contrast at the same lag"


def tint(color, share):
    return tuple(1 - share * (1 - c) for c in to_rgb(color))


def d_color(D):
    sh, c = D_SHADE[D], palette.GAP["G-A"]
    return tint(c, sh) if sh <= 1 else tuple(x * (2 - sh) for x in to_rgb(c))


def rc(size=SIZE):
    return plt.rc_context({"font.size": size, "axes.labelsize": size, "axes.titlesize": size, "xtick.labelsize": size, "ytick.labelsize": size, "legend.fontsize": size,
                           "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                           "mathtext.default": "regular", "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": PAD_IN, "figure.dpi": 100})


def point(ax, y, q, color, marker="o", filled=True, ms=3.6, lw=1.1, cap=1.6, xlim=None):
    """A point with its band; a band that runs past xlim is cut there and ends in an arrowhead."""
    lo, hi = q["lo"], q["hi"]
    cut_lo, cut_hi = xlim and lo < xlim[0], xlim and hi > xlim[1]
    if cut_lo:
        lo = xlim[0]
    if cut_hi:
        hi = xlim[1]
    ax.errorbar([q["value"]], [y], xerr=[[q["value"] - lo], [hi - q["value"]]], fmt=marker, ms=ms, mfc=color if filled else "white", mec=color, color=color, lw=lw,
                capsize=0 if (cut_lo or cut_hi) else cap, capthick=lw, mew=lw, zorder=3, clip_on=False)
    if cut_lo or cut_hi:  # the cut end carries an arrowhead, the other end its cap
        ax.plot([lo if cut_lo else hi], [y], marker="<" if cut_lo else ">", ms=ms * 0.9, color=color, mew=0, zorder=3, clip_on=False)
        ax.plot([hi if cut_lo else lo], [y], marker="|", ms=ms * 1.1, color=color, mew=lw, zorder=3, clip_on=False)


def zero_line(ax):
    ax.axvline(0, color="0.4", lw=0.6, zorder=1)


def save(fig, name, out=None, png=True):
    out = Path(out or OUT)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    if png:
        fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)


def min_font(fig):
    """Smallest visible text of a figure, in pt as drawn."""
    return min(t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip())


# ---------------------------------------------------------------- design ladder
LADDER_A_XLIM = (-26, 68)  # holds every band (lowest -23.4, highest 64.3)
LADDER_A_TICKS = (-20, 0, 20, 40, 60)
LADDER_B_XLIM = (-15, 15)
LADDER_A_GROUPS = (("d1c", 1000), ("d1c", 2000), ("d2", 1000), ("d2", 2000))
DESIGN_NAME = {"d1c": "design 1", "d2": "design 2"}
TAU_ORDER = ("tstar", "t20")


def ladder_a_rows(Q):
    """[(design, L, {frame: {tau: quote}})] of panel a, in drawing order (top to bottom)."""
    return [(des, L, {f: {tau: Q.t2(L, des, f, tau) for tau in TAU_ORDER} for f in FRAME}) for des, L in LADDER_A_GROUPS]


def ladder_a_layout():
    """[(L, f, des, y)] of panel a (top to bottom) and {L: y of the middle of its block}: per window length three contact sets, each with its design 1 and design 2 row."""
    pair, frame_gap, group_gap = 0.34, 0.62, 0.9
    out, mid, y = [], {}, 0.0
    for L in (1000, 2000):
        top = y
        for f in FRAME:
            for des in DESIGN_MARKER:
                out.append((L, f, des, y))
                y -= pair
            y -= frame_gap - pair
        mid[L] = (top + y + frame_gap) / 2 - pair / 2
        y -= group_gap - frame_gap
    return out, mid, y + group_gap - frame_gap


def design_ladder(Q=None):
    Q = Q or dq.Quotes()
    layout, mid, ybot = ladder_a_layout()
    with rc():
        fig = plt.figure(figsize=(W_IN, 4.6))
        gs = fig.add_gridspec(2, 2, height_ratios=[2.1, 0.95], hspace=0.62, wspace=0.07, left=0.125, right=0.97, top=0.835, bottom=0.095)
        a0, a1 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        b = fig.add_subplot(gs[1, :])
        for a, (tau, title) in zip((a0, a1), (("tstar", "contacts lasting $\\tau^*$"), ("t20", "contacts lasting 20 min"))):
            zero_line(a)
            for L, f, des, y in layout:
                q = Q.t2(L, des, f, tau)
                if q:
                    point(a, y, q, FRAME[f][0], DESIGN_MARKER[des], True, xlim=LADDER_A_XLIM)
            a.axhline(0.5 * (mid[1000] + mid[2000]), color=GREY, lw=0.4, zorder=0)
            a.set(xlim=LADDER_A_XLIM, ylim=(ybot - 0.2, 0.4))
            a.set_xticks(LADDER_A_TICKS)
            a.tick_params(axis="y", length=0, labelleft=False)
            a.set_title(title, pad=3)
        a1.spines["left"].set_visible(False)
        a0.set_yticks(list(mid.values()), [f"{dq.L_MIN[L]} min" for L in mid])
        a0.tick_params(axis="y", labelleft=True)
        fig.text(0.0, 0.995, "a   label from the future, no simultaneous companion", ha="left", va="top", fontweight="bold")
        handles = [Line2D([], [], marker="o", ls="", ms=3.6, color=FRAME[f][0], label=FRAME_NAME[f]) for f in FRAME]
        leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.965), ncol=3, frameon=False, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)
        fig.add_artist(leg)
        handles = [Line2D([], [], marker=DESIGN_MARKER[d], ls="", ms=3.6, mfc="none", mec="k", color="k", label=DESIGN_NAME[d]) for d in DESIGN_MARKER]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.925), ncol=2, frameon=False, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)
        zero_line(b)
        Ls = (1000, 2000, 4000)
        for i, L in enumerate(Ls):
            for D, off in zip(D_ORDER, (-0.24, 0, 0.24)):
                point(b, -i + off, Q.t1(L, "high", D), d_color(D), xlim=LADDER_B_XLIM)
        b.set(xlim=LADDER_B_XLIM, ylim=(-len(Ls) + 0.45, 0.6))
        b.set_xlabel(XLABEL, ha="right", x=1.0)  # right-aligned: the label is wider than the axes
        b.set_yticks([-i for i in range(len(Ls))], [f"{dq.L_MIN[L]} min" for L in Ls])
        b.tick_params(axis="y", length=0)
        b.set_title("b   label from the past", loc="left", fontweight="bold")
        handles = [Line2D([], [], marker="o", ls="", ms=3.6, color=d_color(D), label=f"$D$ = {dq.D_MIN[D]} min") for D in D_ORDER]
        b.legend(handles=handles, loc="center left", frameon=False, handletextpad=0.1, labelspacing=0.2, borderaxespad=0.1)
        save(fig, "design_ladder")


# ---------------------------------------------------------------- bounds forest
FOREST_XLIM = (-20, 22)
TENTH, SIXTH = 10, 17


def forest_rows(Q):
    """{(terrain, L): {D: quote}} of the headline past-only estimator."""
    return {(t, L): {D: Q.t1(L, t, D) for D in D_ORDER} for t in TERR for L in (1000, 2000, 4000)}


def bounds_forest(Q=None):
    Q = Q or dq.Quotes()
    cells = forest_rows(Q)
    Ls = (1000, 2000, 4000)
    gap = 1.3
    with rc():
        fig, ax = plt.subplots(figsize=(W_IN, 4.0))
        fig.subplots_adjust(left=0.2, right=0.985, top=0.9, bottom=0.105)
        ax.axvspan(-SIXTH, SIXTH, color=GREY, alpha=0.18, lw=0, zorder=0)
        ax.axvspan(-TENTH, TENTH, color=GREY, alpha=0.32, lw=0, zorder=0)
        zero_line(ax)
        ticks, groups, y = [], [], 0.0
        for t in TERR:
            start = y
            for L in Ls:
                for D, off in zip(D_ORDER, (-0.25, 0, 0.25)):
                    q = cells[(t, L)][D]
                    point(ax, -(y + off), q, d_color(D), xlim=FOREST_XLIM)
                    if dq.excludes_zero(q):
                        ax.plot([q["value"]], [-(y + off)], "o", ms=7.5, mfc="none", mec="k", mew=0.8, zorder=4)
                        ax.annotate("band excludes 0", (q["hi"], -(y + off)), xytext=(4, 0), textcoords="offset points", va="center", ha="left", fontsize=SIZE)
                ticks.append((-y, f"{dq.L_MIN[L]} min"))
                y += 1
            groups.append((TERR_NAME[t], -(start + 1.0)))
            y += gap
        ax.set(xlim=FOREST_XLIM, ylim=(-(y - gap) + 0.5, 0.6), xlabel=XLABEL)
        ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
        ax.tick_params(axis="y", length=0)
        for name, yy in groups:
            ax.text(-0.215, yy, name, transform=ax.get_yaxis_transform(), rotation=90, ha="center", va="center", fontweight="bold")
        for k, (x, share) in enumerate(((TENTH, "10"), (SIXTH, "17"))):  # each strip labelled in the gap under its terrain block, with a span arrow
            yy = -(3 * k + 2.5 + gap * k + gap / 2)
            ax.annotate("", (-x, yy - 0.28), (x, yy - 0.28), arrowprops=dict(arrowstyle="<->", color="0.25", lw=0.7, shrinkA=0, shrinkB=0))
            ax.text(0, yy + 0.06, f"$\\pm${share}% of the relief contrast", ha="center", va="center", color="0.2", fontsize=SIZE)
        handles = [Line2D([], [], marker="o", ls="", ms=3.6, color=d_color(D), label=f"$D$ = {dq.D_MIN[D]} min") for D in D_ORDER]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncol=3, frameon=False, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)
        save(fig, "bounds_forest")


# ---------------------------------------------------------------- near miss
NEAR_XLIM = (-30, 30)
NEAR_LABELS = (("near_all", "a   near misses of all passers"), ("near_past", "b   near misses of earlier passers only"))


def near_rows(Q, label):
    """{D: {contrast: quote}} at L = 2000 s, high mountains, D = 10 and 20 min."""
    return {D: {c: Q.t4(label, D, c) for c, *_ in SERIES} for D in ("600", "1200")}


def near_miss(Q=None):
    Q = Q or dq.Quotes()
    pitch, dys = 1.0, (-0.25, 0, 0.25)
    with rc():
        fig, axes = plt.subplots(2, 1, figsize=(W_IN, 3.1), sharex=True, gridspec_kw=dict(hspace=0.35, left=0.2, right=0.985, top=0.855, bottom=0.14))
        for ax, (label, title) in zip(axes, NEAR_LABELS):
            zero_line(ax)
            rows = near_rows(Q, label)
            for i, D in enumerate(rows):
                for (c, color, marker, _), dy in zip(SERIES, dys):
                    point(ax, -i * pitch - dy, rows[D][c], color, marker, xlim=NEAR_XLIM)
            ax.set(xlim=NEAR_XLIM, ylim=(-pitch - 0.55, 0.55))
            ax.set_yticks([-i * pitch for i in range(2)], [f"$D$ = {dq.D_MIN[D]} min" for D in rows])
            ax.tick_params(axis="y", length=0)
            ax.set_title(title, loc="left", fontweight="bold")
        axes[1].set_xlabel("difference of $\\alpha^*$, % of LL $-$ HM contrast, same lag")
        handles = [Line2D([], [], marker=m, ls="", ms=3.6, color=c, label=lab) for _, c, m, lab in SERIES]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, handlelength=1.0, handletextpad=0.1, columnspacing=0.6, borderaxespad=0.1)
        save(fig, "near_miss")


if __name__ == "__main__":
    Q = dq.Quotes()
    design_ladder(Q)
    bounds_forest(Q)
    near_miss(Q)
    print("drawn:", OUT)
