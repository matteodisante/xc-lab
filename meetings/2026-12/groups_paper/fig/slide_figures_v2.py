"""Slide-size versions (16:9) of the v2 figures of the groups paper (analyses/motion/group/figures_v2.py), redrawn for the projector: same quantities, same
JSON nodes, same colours and markers (common/palette.py), every text >= SIZE pt AFTER the scaling that groups_paper_slides.tex applies (\\fig fits the picture in
\\linewidth = 415.4 pt and in the stated fraction of \\textheight = 252.1 pt; checked by `fits()`). The suptitle and the footnote of the paper figures go to the
frame title and the frame's foot line. Main-text panels only: the paper figures (both terrains, side-by-side checks) stay in the appendix.

    common/memguard.sh 1 uv run python meetings/2026-12/groups_paper/fig/slide_figures_v2.py

clock_search_slide.pdf (0.62)  F_v2_clock, top row: G - A of the past-only label, D = tau*, L = 2000 s, high and low mountains; share searching, mean search, search -> climb
clock_glide_slide.pdf  (0.62)  F_v2_clock, bottom row: climb rate, glide speed, height lost per km (two slides of three panels, so the panels stay large)
source_slide.pdf   (0.66)  F_v2_source: high mountains, D = 10 min, L = 1000 s; mean search and landing within L; G - A, P - A, G - P, follower - leader
lead_speed_slide.pdf (0.62)  F_v2_lead: high mountains, L = 2000 s; role swap and before-after on lead windows; net speed, mean search (no climb rate: it is the thermal's)
lead_glide_slide.pdf (0.62)  the same for height lost per km and turn-backs (the side-by-side checks are in the paper figure)
thermal_slide.pdf  (0.54)  F_v2_thermal: high mountains; occupied - cold, occupied - recent, recent - cold; MH with band, arrival-weighted, equal weight and
                           MH within hotspot x day x hour (diamond), so that the sign change of occupied - cold with the weighting shows
glide_slide.pdf    (0.70)  glide length and duration, high mountains, L = 2000 s, D = 10 min: G - A, P - A, G - P, follower - leader (role swap); values and bands
                           read from story/groups/groups_v2_glide_numbers.tex (generated from out/v7_clock/clock_past_glide.json and out/v8_lead/lead_glide.json)
"""

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from analyses.motion.group import figures_decisive as fd  # noqa: E402
from analyses.motion.group import figures_v2 as f2  # noqa: E402
from common import palette  # noqa: E402

SIZE = 12
LINE_W, TEXT_H = 415.4, 252.1  # pt: \linewidth and \textheight of groups_paper_slides.tex
MS, LW = 6.0, 1.8
GA, PA, GP, FL = f2.GA, f2.PA, f2.GP, f2.FL
OLD_LAB, NEW_LAB = "#b30000", GP  # the November label (red!70!black) and the new label (gapGP), as in the deck
MK = palette.GAP_MARKER
MINUS = "\u2212"


def fits(fig, name, frac):
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = (bb.width + 2 * fd.PAD_IN) * 72, (bb.height + 2 * fd.PAD_IN) * 72
    scale = min(1.0, LINE_W / w, frac * TEXT_H / h)
    eff = fd.min_font(fig) * scale
    print(f"{name}: {w:.0f} x {h:.0f} pt (limit {LINE_W:.0f} x {frac * TEXT_H:.0f}), scale {scale:.2f}, smallest text {eff:.1f} pt")
    assert eff >= SIZE - 1.05, f"{name}: text {eff:.1f} pt after scaling"
    fd.save(fig, name, HERE, png=False)


def dot(ax, y, v, lo, hi, color, marker="o", filled=True, clip=None):
    f2.dot(ax, y, v, lo, hi, color, marker, filled, ms=MS, lw=LW, clip=clip)


def frame(ax, ylim):
    ax.axvline(0, color=f2.fs.GUIDE, lw=0.9, zorder=0)
    ax.set_ylim(*ylim)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


# ---------------------------------------------------------------- clock (F_v2_clock)
CLOCK_TITLES = {"share_search": "share searching", "mean_search": "mean search", "search_found": "search \u2192 climb", "climb_rate": "climb rate",
                "glide_speed": "glide speed", "glide_loss": "height lost per km"}


def clock(L="2000", D="2285"):
    cons = {qn: {t: f2.contrast(f2.nv.CLOCK, L, t, qn, (L, "yardstick", yk, qn)) for t, yk in (("high", "HM-LL"), ("low", "LM-LL"))} for qn, _ in f2.CLOCK_PANELS}
    ok = {qn: all(c[1] for c in cons[qn].values()) for qn in cons}
    scale = {(qn, t): (100.0 / abs(cons[qn][t][0]) if ok[qn] else 1.0) for qn in cons for t in ("high", "low")}
    lim = 80.0  # as the paper figure: the high-mountain bands fit, wider low-mountain bands are cut and carry an arrow head
    for name, panels in (("clock_search_slide", f2.CLOCK_PANELS[:3]), ("clock_glide_slide", f2.CLOCK_PANELS[3:])):
        clock_row(name, panels, ok, scale, lim, L, D)


def clock_row(name, panels, ok, scale, lim, L, D):
    with fd.rc(SIZE):
        fig, axes = plt.subplots(1, 3, figsize=(5.75, 1.75), gridspec_kw=dict(wspace=0.13))
        for ax, (qn, _) in zip(axes.flat, panels):
            frame(ax, (-1.75, 0.6))
            if ok[qn]:
                ax.axvspan(-10, 10, color=f2.GREY_BAND, zorder=0, lw=0)
                ax.set_xlim(-lim, lim)
                ax.set_xticks([-50, 0, 50])
            for r, t in enumerate(("high", "low")):
                v, lo, hi = f2.q(f2.J(f2.nv.CLOCK, L, t, D, "real", "w", qn, "diff"), scale[(qn, t)])
                dot(ax, -r * 1.15, v, lo, hi, GA, "o", True, clip=lim if ok[qn] else None)
            ax.set_yticks([0, -1.15])
            ax.set_yticklabels(["high", "low"] if ax is axes[0] else [])
            if not ok[qn]:
                ax.xaxis.set_major_locator(plt.MaxNLocator(3))
            ax.set_title(CLOCK_TITLES[qn], fontweight="bold" if ok[qn] else "normal", loc="left", pad=3)
            ax.set_xlabel("% of contrast" if ok[qn] else {"share_search": "share", "search_found": "share", "glide_loss": "m/km"}[qn], labelpad=1)
        fits(fig, name, 0.62)


# ---------------------------------------------------------------- source (F_v2_source)
def source():
    rows = f2.source_rows()
    contrast_s = f2.J(f2.nv.CLOCK, "1000", "yardstick", "HM-LL", "mean_search", "value")
    labels = {"G-A": "G" + MINUS + "A", "P-A": "P" + MINUS + "A: place", "G-P": "G" + MINUS + "P: company", "F-L": "follower" + MINUS + "leader"}
    col = {"G-A": GA, "P-A": PA, "G-P": GP, "F-L": FL}
    with fd.rc(SIZE):
        fig, axes = plt.subplots(1, 2, figsize=(5.75, 2.3), sharey=True, gridspec_kw=dict(wspace=0.12))
        for ax, idx, title, unit in ((axes[0], 2, "mean search", "s per search"), (axes[1], 3, "landing within 1000 s", "percentage points")):
            frame(ax, (-3.5, 0.5))
            if idx == 2:
                ax.axvspan(-0.1 * contrast_s, 0.1 * contrast_s, color=f2.GREY_BAND, zorder=0, lw=0)
            for i, (_, c, s, g) in enumerate(rows):
                v, lo, hi = s if idx == 2 else g
                dot(ax, -i, v, lo, hi, col[c], MK[c], filled=(c != "P-A"))
            ax.set_yticks([-i for i in range(len(rows))])
            ax.set_yticklabels([labels[r[1]] for r in rows])
            ax.set_title(title, fontweight="bold", loc="left", pad=3)
            ax.set_xlabel(unit, labelpad=1)
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        for t, c in zip(axes[0].get_yticklabels(), rows):
            t.set_color(col[c[1]])
        fits(fig, "source_slide", 0.66)


# ---------------------------------------------------------------- leader and follower (F_v2_lead)
LEAD_TITLES = {"net_speed": "net speed", "mean_search": "mean search", "glide_loss": "height lost/km", "tb_rate": "turn-backs"}


def lead(terr="high", L="2000"):
    yk = f2.nv.YARD_KEY[terr]
    series = [("role_swap", "lead", GA, "o", True, "role swap"), ("did", "lead", palette.POP["S"], "s", True, "before and after")]
    cons = {o: f2.contrast(f2.nv.LEAD, L, terr, o, ("yardstick", L, yk, o)) for o, _ in f2.LEAD_PANELS}
    for name, panels in (("lead_speed_slide", f2.LEAD_PANELS[:2]), ("lead_glide_slide", f2.LEAD_PANELS[2:])):
        lead_row(name, panels, series, cons, terr, L)


def lead_row(name, panels, series, cons, terr, L):
    lim = 40.0  # as the paper figure
    with fd.rc(SIZE):
        fig, axes = plt.subplots(1, 3, figsize=(5.75, 1.75 if len(panels) < 3 else 1.42), gridspec_kw=dict(wspace=0.13))
        for ax, (o, _) in zip(axes.flat, panels):
            cv, ok = cons[o]
            sc = (100.0 / abs(cv)) if ok else 1.0  # |contrast|: the sign of the plotted % is the sign of the difference
            frame(ax, (-1.6, 0.6))
            if ok:
                ax.axvspan(-10, 10, color=f2.GREY_BAND, zorder=0, lw=0)
                ax.set_xlim(-lim, lim)
                ax.set_xticks([-30, 0, 30])
            else:
                ax.xaxis.set_major_locator(plt.MaxNLocator(3))
            for i, (est, kind, col, mk, filled, _) in enumerate(series):
                v, lo, hi = f2.q(f2.J(f2.nv.LEAD, "all", terr, L, kind, est, o), sc)
                dot(ax, -i, v, lo, hi, col, mk, filled, clip=lim if ok else None)
            ax.set_yticks([])
            ax.set_title(LEAD_TITLES[o], fontweight="bold" if ok else "normal", loc="left", pad=3)
            unit = {"net_speed": "km/h", "mean_search": "s", "glide_loss": "m/km", "tb_rate": "/h"}.get(o, "")
            ax.set_xlabel(f"% of {abs(cv):.1f} {unit}" if ok else {"glide_loss": "m/km"}.get(o, ""), labelpad=1)  # the relief contrast in its own units
        handles = [plt.Line2D([], [], color=col, marker=mk, ms=MS, lw=LW, label=lab) for _, _, col, mk, _, lab in series]
        handles.append(plt.Rectangle((0, 0), 1, 1, color=f2.GREY_BAND, label="\u00b110% of contrast"))
        if len(panels) < 3:
            lax = axes.flat[2]
            lax.axis("off")
            lax.legend(handles=handles, loc="center left", frameon=False, bbox_to_anchor=(-0.05, 0.45), handlelength=1.4, borderaxespad=0)
        else:
            fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.2), handlelength=1.4, columnspacing=1.2)
        fits(fig, name, 0.62)


# ---------------------------------------------------------------- the marked thermal (F_v2_thermal), high mountains
def thermal(t="HM"):
    outs = (("found", "finds a climb", "percentage points", 100.0), ("t_climb", "time to start climbing", "s", 1.0))
    names = {"oc": "occupied" + MINUS + "cold", "or": "occupied" + MINUS + "recent", "rc": "recent" + MINUS + "cold"}
    with fd.rc(SIZE):
        fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.78), sharey=True, gridspec_kw=dict(wspace=0.1))
        for ax, (o, title, unit, sc) in zip(axes, outs):
            frame(ax, (-2.75, 0.55))
            for r, (ct, (_, col, _)) in enumerate(f2.THERM_SERIES.items()):
                color = palette.GAP[col]
                node = f2.J(f2.nv.DTHERM, t, "full", "subsets", "all", "contrasts", ct, o)
                v, lo, hi = f2.q(node["mh"], sc)
                dot(ax, -r, v, lo, hi, color, "o", True)
                ax.plot([node["arrival"]["est"] * sc], [-r + 0.3], marker="s", ms=5, mfc="white", mec=color, mew=1.2, ls="", zorder=3)
                ax.plot([node["equal"]["est"] * sc], [-r - 0.27], marker="^", ms=5.5, mfc="white", mec=color, mew=1.2, ls="", zorder=3)
                hour = f2.J(f2.nv.DTHERM, t, "full", "subsets", "hour_sets", "contrasts", ct, o)["mh"]["est"]
                ax.plot([hour * sc], [-r - 0.5], marker="D", ms=4.5, mfc=color, mec=color, ls="", zorder=3)
            ax.set_yticks([0, -1, -2])
            ax.set_yticklabels([names[k] for k in f2.THERM_SERIES])
            ax.set_xmargin(0.06)
            ax.set_title(title, fontweight="bold", loc="left", pad=3)
            ax.set_xlabel(unit, labelpad=1)
        for tl, ct in zip(axes[0].get_yticklabels(), f2.THERM_SERIES):
            tl.set_color(palette.GAP[f2.THERM_SERIES[ct][1]])
        fits(fig, "thermal_slide", 0.54)


# ---------------------------------------------------------------- glides (story/groups/groups_v2_glide_numbers.tex)
def glide_macros():
    tex = (ROOT / "story" / "groups" / "groups_v2_glide_numbers.tex").read_text()
    out = {}
    for name, val in re.findall(r"\\newcommand\{\\Gv(\w+)\}\{(?:\\ensuremath\{)?([-0-9.]+)\}?\}", tex):
        out[name] = float(val)
    return out


def glide():
    m = glide_macros()
    keys = {"length": {"G-A": "GlideClockLengthGAHMTwoZeroZeroZeroTenMin", "P-A": "GlideClockLengthPAHMTwoZeroZeroZeroTenMin",
                       "G-P": "GlideClockLengthGPHMTwoZeroZeroZeroTenMin", "F-L": "GlideLeadLengthSwapHMTwoZeroZeroZero"},
            "duration": {"G-A": "GlideClockDurationGAHMTwoZeroZeroZeroTenMin", "P-A": "GlideClockDurationPAHMTwoZeroZeroZeroTenMin",
                         "G-P": "GlideClockDurationGPHMTwoZeroZeroZeroTenMin", "F-L": "GlideLeadDurationSwapHMTwoZeroZeroZero"}}
    labels = {"G-A": "G" + MINUS + "A", "P-A": "P" + MINUS + "A: place", "G-P": "G" + MINUS + "P: company", "F-L": "follower" + MINUS + "leader"}
    col = {"G-A": GA, "P-A": PA, "G-P": GP, "F-L": FL}
    order = ("G-A", "P-A", "G-P", "F-L")
    yard_dur = m["GlideYardClockDurationTwoZeroZeroZero"]
    with fd.rc(SIZE):
        fig, axes = plt.subplots(1, 2, figsize=(5.75, 2.4), sharey=True, gridspec_kw=dict(wspace=0.12))
        for ax, (what, title, unit) in zip(axes, (("length", "mean glide length", "km per glide"), ("duration", "mean glide duration", "s per glide"))):
            frame(ax, (-3.5, 0.5))
            if what == "duration":
                ax.axvspan(-0.1 * yard_dur, 0.1 * yard_dur, color=f2.GREY_BAND, zorder=0, lw=0)
            for i, c in enumerate(order):
                k = keys[what][c]
                dot(ax, -i, m[k], m[k + "Lo"], m[k + "Hi"], col[c], MK[c], filled=(c != "P-A"))
            ax.set_yticks([-i for i in range(4)])
            ax.set_yticklabels([labels[c] for c in order])
            ax.set_title(title, fontweight="bold", loc="left", pad=3)
            ax.set_xlabel(unit, labelpad=1)
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        for tl, c in zip(axes[0].get_yticklabels(), order):
            tl.set_color(col[c])
        fits(fig, "glide_slide", 0.70)


if __name__ == "__main__":
    clock()
    source()
    lead()
    thermal()
    glide()


def survival_floor():
    """(2026-12-16) The common lower end of the log y axis of survival_slide and survival_nov_slide: the decade below the smallest positive S of the group and
    alone curves (high mountains) of both labels, so the two slides keep the same axes and every curve is drawn to the longest phase."""
    import json
    import math
    from pathlib import Path
    out = Path(__file__).resolve().parents[4] / "analyses" / "motion" / "group" / "out" / "v11_survival"
    low = 1.0
    for name in ("survival.json", "survival_lookahead.json"):
        real = json.loads((out / name).read_text())["high"]["real"]["w"]
        for k in ("glide", "search", "climb"):
            for side in ("ref", "oth"):
                v = [x for x in real[k]["S"][side]["value"] if x is not None and x > 0]
                low = min(low, min(v))
    return 10.0 ** math.floor(math.log10(low))


def survival_yticks(axes, floor):
    """Decade ticks from `floor` to 100%, labelled on the first panel only."""
    import math
    ticks = [10.0 ** e for e in range(int(round(math.log10(floor))), 1)]
    labels = [f"{100 * t:g}%" for t in ticks]
    axes[0].set_yticks(ticks, labels)
    for ax in axes[1:]:
        ax.set_yticks(ticks, [""] * len(ticks))
