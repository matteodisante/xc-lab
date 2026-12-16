"""survival_nov_slide: survival curves S(d) = share of phases longer than d, of the glides, searches and climbs that start in the windows (L = 2000 s) of the paragliders in the HIGH MOUNTAINS,
in a group (G) and alone (A), under the NOVEMBER (look-ahead) group label, with the lowland curve (all windows, no label) as the scale of a terrain difference. Same flights, windows, phases, grid, draws and
bands as survival_figure.py (the past-only label): only the label differs, so the two slides can be flipped through.

Source: analyses/motion/group/out/v11_survival/survival_lookahead.json (v11_survival.py --label lookahead, frozen run, 95% band of the three-factor bootstrap). Label: decisive.py design d1c, real_tstar:
G = the whole window [t, t + L] inside one contact lasting >= tau* (2285 s); A = alone windows that stay in their stretch and that no lasting contact touches; A reweighted to G on position decile x hour
(decisive.SPEC_D2). Axes as survival_figure.py: x = duration in minutes (linear, the grid of the JSON), y = S on a log axis from 0.01% to 100%.

    XC_FREEZE=1 XC_ALLOW_DIRTY=1 MOTION_POPULATION=relief80 XC_ITT4000=1 common/memguard.sh 7 uv run python -m analyses.motion.group.v11_survival --label lookahead --terrains high
    common/memguard.sh 2 uv run python meetings/2026-12/groups_paper/fig/survival_nov_figure.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import slide_figures_v2 as sf  # noqa: E402
from analyses.motion.group import figures_decisive as fd  # noqa: E402

JSON = ROOT / "analyses" / "motion" / "group" / "out" / "v11_survival" / "survival_lookahead.json"
KINDS = ("glide", "search", "climb")
TITLE = {"glide": "glides", "search": "searches", "climb": "climbs"}
G_C, A_C, LL_C = sf.OLD_LAB, "#0b0b0b", "#b8b8b8"
YLIM = None  # set in draw(): sf.survival_floor() to 100%, the same on both survival slides (2026-12-16)


def curve(ax, d, q, color, ls, lw, label=None, z=3, band=True):
    ax.plot(d, q["value"], color=color, ls=ls, lw=lw, zorder=z, label=label)
    if band:
        ax.fill_between(d, q["band"][0], q["band"][1], color=color, alpha=0.18, lw=0, zorder=z - 1)


def draw():
    r = json.loads(JSON.read_text())
    ylim = (sf.survival_floor(), 1.0)
    t = "high"
    real = r[t]["real"]["w"]
    with fd.rc(sf.SIZE):
        fig, axes = plt.subplots(1, 3, figsize=(5.75, 1.9), gridspec_kw=dict(wspace=0.28))
        for ax, k in zip(axes, KINDS):
            d = np.array(r["params"]["grid_s"][k]) / 60.0
            curve(ax, d, r["yardstick"]["lowland"][k]["S"], LL_C, "-", 1.0, z=2, band=False)
            curve(ax, d, real[k]["S"]["oth"], A_C, "-", 1.5, z=3)
            curve(ax, d, real[k]["S"]["ref"], G_C, "-", 1.8, z=5)
            ax.set_yscale("log")
            ax.set(ylim=ylim, xlim=(0, d[-1]))
            ax.set_title(TITLE[k], pad=3)
            ax.set_xlabel("duration (min)")
            ax.tick_params(length=2.5)
        axes[0].set_ylabel("share longer")
        sf.survival_yticks(axes, ylim[0])
        for ax in axes:
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        handles = [Line2D([], [], color=G_C, lw=1.8, label="in a group, high mtn."), Line2D([], [], color=A_C, lw=1.5, label="alone, high mtn."),
                   Line2D([], [], color=LL_C, lw=1.0, label="lowland, all")]
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, handlelength=1.6, handletextpad=0.4, columnspacing=1.4, bbox_to_anchor=(0.52, 1.27))
    return fig


def main():
    with fd.rc(sf.SIZE):
        sf.fits(draw(), "survival_nov_slide", 0.70)  # checks the text size after the deck's scaling and saves the PDF
        fig = draw()
        fig.savefig(HERE / "survival_nov_slide.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
