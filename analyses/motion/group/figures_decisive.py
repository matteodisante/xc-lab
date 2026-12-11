"""The three body figures of the groups paper after the decisive tests (story/judges_groups_v5/figure_requests.md): design_ladder, bounds_forest, near_miss.

All three read relief80_groups_decisive.json (decisive.py) through decisive_quotes.py and share one scale: a gap alpha*_G - alpha*_A in % of the relief contrast LL - HM of alpha* at the
same reading lag, one reading lag per window length L (L = 1000, 2000, 4000 s, called 17, 33, 67 min). Series per panel: at most three; palette from common/palette.py.

  design_ladder  a  look-ahead designs on real contacts and on contacts where company is impossible (near misses, time-shifted placebo), high mountains, L = 17 and 33 min:
                    design 1 rule (a window is kept only while the contact holds), design 2 label (a window is group when its contact will last), contacts lasting tau* and 20 min;
                 b  the past-only label (unpaired, headline estimator), high mountains, D = 10, 20, 38.1 min, L = 17, 33, 67 min.
  bounds_forest  the past-only headline estimator in all terrains and L, D = 10, 20, 38.1 min; strips at +-10% and +-17% of the contrast (the "tenth" and the "sixth" of the text).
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
FRAME = {"real": (REAL, "o", "real contacts"), "near": (NEAR, "s", "near misses"), "plc": (PLC, "^", "time-shifted")}
SERIES = (("GA", REAL, "o", "group $-$ alone"), ("PA", NEAR, "s", "near miss $-$ alone"), ("GP", "#2a78d6", "D", "group $-$ near miss"))
D_ORDER = ("600", "1200", "2285")  # D = 10, 20, 38.1 min
D_SHADE = {"600": 0.45, "1200": 0.72, "2285": 1.0}
XLABEL = "gap $\\alpha^*_G-\\alpha^*_A$, % of the LL $-$ HM contrast at the same lag"


def tint(color, share):
    return tuple(1 - share * (1 - c) for c in to_rgb(color))


def d_color(D):
    return tint(palette.GAP["G-A"], D_SHADE[D])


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
LADDER_A_XLIM = (-22, 45)
LADDER_A_GROUPS = (("d1c", 1000), ("d1c", 2000), ("d2", 1000), ("d2", 2000))
DESIGN_NAME = {"d1c": "design 1", "d2": "design 2"}
TAU_ORDER = ("tstar", "t20")


def ladder_a_rows(Q):
    """[(design, L, {frame: {tau: quote}})] of panel a, in drawing order (top to bottom)."""
    return [(des, L, {f: {tau: Q.t2(L, des, f, tau) for tau in TAU_ORDER} for f in FRAME}) for des, L in LADDER_A_GROUPS]


def design_ladder(Q=None):
    Q = Q or dq.Quotes()
    pitch, sub, dy = 1.3, 0.3, 0.085
    with rc():
        fig, (a, b) = plt.subplots(2, 1, figsize=(W_IN, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[1.9, 1.0], hspace=0.3, left=0.2, right=0.985, top=0.885, bottom=0.11))
        zero_line(a)
        ticks = []
        for g, (des, L, cells) in enumerate(ladder_a_rows(Q)):
            y0 = -g * pitch
            ticks.append((y0 - sub, f"{DESIGN_NAME[des]}\n{dq.L_MIN[L]} min"))
            for k, f in enumerate(FRAME):
                color, marker, _ = FRAME[f]
                for tau, off, filled in (("tstar", dy, True), ("t20", -dy, False)):
                    if cells[f][tau]:
                        point(a, y0 - k * sub + off, cells[f][tau], color, marker, filled, xlim=LADDER_A_XLIM)
            if g:
                a.axhline(y0 + 0.5 * (pitch - 3 * sub) + 0.5 * sub + 0.18, color=GREY, lw=0.4, zorder=0)
        a.set(xlim=LADDER_A_XLIM, ylim=(-3 * pitch - 0.85, 0.35))
        a.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
        a.tick_params(axis="y", length=0)
        a.set_title("a   label from the future, company impossible", loc="left", fontweight="bold", pad=3)
        handles = [Line2D([], [], marker=m, ls="", ms=3.6, color=c, label=lab) for c, m, lab in FRAME.values()]
        handles += [Line2D([], [], marker="o", ls="", ms=3.6, color="0.3", label="lasting $\\tau^*$"), Line2D([], [], marker="o", ls="", ms=3.6, mfc="white", mec="0.3", label="lasting 20 min")]
        a.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.09), ncol=3, frameon=False, handletextpad=0.1, columnspacing=0.8, labelspacing=0.25, borderaxespad=0.1)
        zero_line(b)
        Ls = (1000, 2000, 4000)
        for i, L in enumerate(Ls):
            for D, off in zip(D_ORDER, (-0.24, 0, 0.24)):
                q = Q.t1(L, "high", D)
                point(b, -i + off, q, d_color(D), xlim=LADDER_A_XLIM)
        b.set(xlim=LADDER_A_XLIM, ylim=(-len(Ls) + 0.45, 0.6), xlabel=XLABEL)
        b.set_yticks([-i for i in range(len(Ls))], [f"{dq.L_MIN[L]} min" for L in Ls])
        b.tick_params(axis="y", length=0)
        b.set_title("b   label from the past", loc="left", fontweight="bold")
        handles = [Line2D([], [], marker="o", ls="", ms=3.6, color=d_color(D), label=f"$D$ = {dq.D_MIN[D]} min") for D in D_ORDER]
        b.legend(handles=handles, loc="upper right", frameon=False, handletextpad=0.1, labelspacing=0.2, borderaxespad=0.1)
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
    gap = 0.8
    with rc():
        fig, ax = plt.subplots(figsize=(W_IN, 3.6))
        fig.subplots_adjust(left=0.2, right=0.985, top=0.87, bottom=0.115)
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
        for x, lab in ((TENTH, "$\\pm$10%"), (SIXTH, "$\\pm$17%")):
            ax.text(x, 1.01, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=SIZE, color="0.35")
        handles = [Line2D([], [], marker="o", ls="", ms=3.6, color=d_color(D), label=f"$D$ = {dq.D_MIN[D]} min") for D in D_ORDER]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.07), ncol=3, frameon=False, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)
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
