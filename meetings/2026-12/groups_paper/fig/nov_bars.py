"""November phase shares, A against G, redrawn large for the deck of 2026-12-16 (the November figure nov_clock also had the solo row S and small text).
Values: meetings/2026-11/group_story/tikz/phases_all_a.tex, all flights (time in glide, search, climb, %; G - A climb +4.45 [+4.18, +4.72] points, 90% band).

    common/memguard.sh 1 uv run python meetings/2026-12/groups_paper/fig/nov_bars.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import slide_figures_v2 as sf

SHARES = {"A": (56.9, 9.68, 30.5), "G": (52.6, 9.28, 34.9)}  # glide, search, climb (%)
PHASE = (("glide", "#8fa8c8"), ("search", "#9b7fc0"), ("climb", "#2b3f63"))


def main():
    with sf.fd.rc(sf.SIZE):
        fig, ax = plt.subplots(figsize=(3.3, 1.9))
        for y, (lab, vals) in zip((1, 0), SHARES.items()):
            left = 0.0
            for v, (name, col) in zip(vals, PHASE):
                ax.barh(y, v, left=left, color=col, height=0.62, edgecolor="white")
                if name != "search":
                    ax.text(left + v / 2, y, f"{v:.1f}", ha="center", va="center", color="white", fontweight="bold")
                if y == 1:
                    ax.text(left + v / 2 + {"glide": 0, "search": -4, "climb": 6}[name], 1.42, name, ha="center", va="bottom", color=col if name != "climb" else "black")
                left += v
        ax.set_yticks([1, 0], ["A", "G"])
        for tl, c in zip(ax.get_yticklabels(), ("#0b0b0b", sf.OLD_LAB)):  # alone black, group under the November label red
            tl.set_color(c)
            tl.set_fontweight("bold")
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.45, 1.85)
        ax.set_xlabel("share of flight time (%)", labelpad=1)
        for k in ("top", "right", "left"):
            ax.spines[k].set_visible(False)
        ax.tick_params(axis="y", length=0)
        sf.fits(fig, "nov_bars_slide", 0.52)


if __name__ == "__main__":
    main()
