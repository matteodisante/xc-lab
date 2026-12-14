"""The one summary figure of the groups deck: every headline difference of the answer (high mountains, 95% bands) as a percentage of
the relief contrast of the same quantity (high mountains minus lowland; for alpha*, lowland minus high mountains, at the same lag),
with the November look-ahead gain on top for scale. No new number: values and band ends are the frozen macros of
story/groups/groups_numbers.tex and groups_v2_numbers.tex (unchanged since tag groups-v2-final), divided by the contrast macro.
The rows are those of the answer table of story/groups/paper_groups_full.tex.

    common/memguard.sh 1 uv run python meetings/2026-12/groups_paper/fig/summary_figure.py
"""

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import slide_figures_v2 as sf

ROOT = sf.ROOT
fd, f2 = sf.fd, sf.f2
MINUS = sf.MINUS


def macros():
    out = {}
    for f in ("groups_numbers.tex", "groups_v2_numbers.tex"):
        tex = (ROOT / "story" / "groups" / f).read_text()
        for name, val in re.findall(r"\\newcommand\{\\(\w+)\}\{(?:\\ensuremath\{)?([-0-9.]+)\}?\}", tex):
            out[name] = float(val)
    return out


# (label, comparison, macro of the difference, macro of the contrast, colour key)
ROWS = [
    ("route \u03b1*", "G" + MINUS + "A, November label", "GrpEqGapPosTwoZeroZeroZeroHM", "GrpReliefContrastAtReadLagTwoZeroZeroZeroLLHM", "nov"),
    ("route \u03b1*", "G" + MINUS + "A", "GrpDecPastNoPairGapOneZeroTwoZeroZeroZeroHM", "GrpReliefContrastAtReadLagTwoZeroZeroZeroLLHM", "G-A"),
    ("net speed", "follower" + MINUS + "leader", "GvSwapAllLeadRoleSwapNetSpeedHMTwoZeroZeroZero", "GvYardLeadHMLLNetSpeedTwoZeroZeroZero", "F-L"),
    ("glide speed", "G" + MINUS + "A", "GvClockGAGlideSpeedHMTwoZeroZeroZeroSixZeroZero", "GvYardClockHMLLGlideSpeedTwoZeroZeroZero", "G-A"),
    ("mean search", "G" + MINUS + "A", "GvSearchNostrGAMeanSearchHMOneZeroZeroZeroSixZeroZero", "GvYardClockHMLLMeanSearchOneZeroZeroZero", "G-A"),
    ("mean search", "G" + MINUS + "P", "GvSearchNostrGPMeanSearchHMOneZeroZeroZeroSixZeroZero", "GvYardClockHMLLMeanSearchOneZeroZeroZero", "G-P"),
    ("search \u2192 climb", "G" + MINUS + "A", "GvClockGASearchFoundHMTwoZeroZeroZeroSixZeroZero", "GvYardClockHMLLSearchFoundTwoZeroZeroZero", "G-A"),
    ("search \u2192 climb", "G" + MINUS + "P", "GvClockGPSearchFoundHMTwoZeroZeroZeroSixZeroZero", "GvYardClockHMLLSearchFoundTwoZeroZeroZero", "G-P"),
    ("search \u2192 climb", "follower" + MINUS + "leader", "GvSwapAllLeadRoleSwapSearchFoundHMTwoZeroZeroZero", "GvYardClockHMLLSearchFoundTwoZeroZeroZero", "F-L"),
]
COL = {"nov": "#8a8a8a", "G-A": sf.GA, "F-L": sf.FL, "G-P": sf.GP}


def pct(m, key, ckey):
    s = 100.0 / abs(m[ckey])  # |contrast|: the sign of the plotted % is the sign of the difference
    v, a, b = m[key] * s, m[key + "Lo"] * s, m[key + "Hi"] * s
    return v, min(a, b), max(a, b)


UNIT = {"route \u03b1*": "", "net speed": " km/h", "glide speed": " km/h", "mean search": " s", "search \u2192 climb": " pt"}


def contrast_text(lab, c):
    """|relief contrast| in the units of the quantity; search -> climb is a share, quoted in points."""
    c = abs(c) * (100 if lab == "search \u2192 climb" else 1)
    return (f"{c:.3f}" if lab == "route \u03b1*" else f"{c:.1f}") + UNIT[lab]


def summary():
    m = macros()
    with fd.rc(sf.SIZE):
        fig, ax = plt.subplots(figsize=(4.75, 2.35))
        n = len(ROWS)
        ys = [-(i + (0.5 if i > 0 else 0.0)) for i in range(n)]
        ax.axvspan(-10, 10, color=f2.GREY_BAND, zorder=0, lw=0)
        ax.axvline(0, color=f2.fs.GUIDE, lw=0.9, zorder=0)
        ax.axvline(100, color="black", lw=2.2, zorder=1)
        ax.text(100, 0.75, "relief contrast", ha="center", va="bottom", fontsize=sf.SIZE, fontweight="bold")
        ax.axhline(-0.75, color="#b0b0b0", lw=0.8, ls=(0, (3, 2)))
        for y, (lab, cmp, key, ckey, c) in zip(ys, ROWS):
            v, lo, hi = pct(m, key, ckey)
            print(f"{lab:12s} {cmp:28s} {v:6.1f} [{lo:6.1f}, {hi:6.1f}] %")
            sf.dot(ax, y, v, lo, hi, COL[c], "o", filled=(c != "nov"))
            ax.text(max(hi, 10) + 4, y, cmp, color=COL[c], va="center", ha="left", fontsize=sf.SIZE, zorder=3, bbox=dict(fc="white", ec="none", pad=0.4))
        # the relief contrast of each quantity in its own units, once per quantity, right of the 100 bar: what 100% is
        seen = set()
        for y, (lab, _, _, ckey, _) in zip(ys, ROWS):
            if lab not in seen:
                seen.add(lab)
                ax.text(1.03, y, contrast_text(lab, m[ckey]), transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=sf.SIZE)
        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in ROWS])
        for tl, r in zip(ax.get_yticklabels(), ROWS):
            tl.set_color(COL["nov"] if r[4] == "nov" else "black")
        ax.set_ylim(ys[-1] - 0.6, 0.6)
        ax.spines["top"].set_visible(False)
        ax.set_xlim(-55, 105)
        ax.set_xticks([-50, 0, 50, 100])
        ax.set_xlabel("difference, % of the relief contrast", labelpad=1)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        sf.fits(fig, "summary_slide", 0.66)


if __name__ == "__main__":
    summary()
