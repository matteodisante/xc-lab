"""SI figure legs_air_ground.{pdf,png}: Kaplan-Meier survival of the legs (distance between successive turn-backs) of the open flights, through the air (solid) and over the ground (dashed),
one panel per terrain, log-y, 95% band (pigeonhole pilot x day x site, 1000 draws), plus the exponential window fit of the air curve (thin straight line on log-y).

Source: the frozen ../model/out/freeze/air_legs.json (cell <terrain>/open/all, legs: S, band, x_end_km, exp fit window [3 km, x_end]); nothing is recomputed except the intercept of the
exponential fit, which air_legs.json does not store (referee_tails.window_fit on the stored S, the same call that produced ell). Curves are drawn up to the last bin with >= 100 legs at risk.

    common/memguard.sh 2 uv run python -m analyses.motion.paper.legs_air_ground_figure
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analyses.motion import figstyle as fs
from analyses.motion.paper import referee_tails as rtl
from common import palette

HERE = Path(__file__).parent
SRC = HERE.parent / "model" / "out" / "freeze" / "air_legs.json"
FIGURES = HERE / "out" / "freeze" / "figures"
PANELS = (("lowland", "LL", "lowland"), ("low", "LM", "low mountains"), ("high", "HM", "high mountains"))
X_MAX = 330.0
Y_MIN = 0.01


def curve(leg):
    """(x, S, lo, hi) up to the last bin with >= MIN_AT_RISK legs at risk, from the 3 km start."""
    x = np.array(leg["x_km"])
    k = np.searchsorted(x, leg["x_end_km"]) + 1
    S, lo, hi = (np.array(a)[:k] for a in (leg["S"]["value"], *leg["S"]["band"]))
    return x[:k], S[:k], lo[:k], hi[:k]


def exp_line(leg):
    """(x, S) of the exponential window fit of the air curve: S = exp(ln_a - x/ell) on [3 km, x_end]."""
    x, S, _, _ = curve(leg)
    fit = rtl.window_fit(x, S, rtl.X_MIN_KM, leg["x_end_km"])
    xs = np.array(fit["x_window"])
    return xs, np.exp(fit["exp"]["ln_a"] + fit["exp"]["slope"] * xs), fit


def main():
    cells = json.loads(SRC.read_text())["cells"]
    fs.apply(8)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7), sharex=True, sharey=True)
    for ax, (terr, key, name) in zip(axes, PANELS):
        col = palette.TERRAIN[terr]
        c = cells[f"{key}/open/all"]
        for frame, ls in (("g", "--"), ("a", "-")):
            x, S, lo, hi = curve(c[frame]["legs"])
            ax.fill_between(x, np.maximum(lo, 1e-3), hi, color=col, alpha=0.30 if frame == "a" else 0.18, lw=0)
            ax.plot(x, S, color=col, ls=ls, lw=1.8 if frame == "a" else 1.4)
        xs, ys, _ = exp_line(c["a"]["legs"])
        ax.plot(xs, ys, color="black", lw=0.7, zorder=5)
        ax.set_yscale("log")
        ax.set(xlim=(0, X_MAX), ylim=(Y_MIN, 1.05), title=name)
        ax.set_xlabel("leg length (km)")
        a = c["a"]
        share = 100 * a["legs"]["power_share_draws"]
        rate = a["rate_per_100km"]
        ax.text(0.97, 0.04, f"air: {rate['value']:.2f} [{rate['band'][0]:.2f}, {rate['band'][1]:.2f}]\nturn-backs / 100 km\npower law kept in {share:.0f}% of draws",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
        ax.grid(True, which="major", color=fs.GUIDE, lw=0.4, alpha=0.7)
    axes[0].set_ylabel("survival of the leg, S(x)")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    fig.legend(handles=[Line2D([], [], color="0.35", ls="-", lw=1.8, label="air"), Line2D([], [], color="0.35", ls="--", lw=1.4, label="ground"),
                            Line2D([], [], color="black", lw=0.7, label="exponential fit of the air curve")], loc="lower center", ncol=3, frameon=False, handlelength=2.5, bbox_to_anchor=(0.5, -0.02))
    for ax, s in zip(axes, "abc"):
        fs.letter(ax, s, x=-0.02 if ax is not axes[0] else -0.2, y=1.12)
    fig.tight_layout(w_pad=0.8, rect=(0, 0.07, 1, 1))
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"legs_air_ground.{ext}", dpi=200, bbox_inches="tight")
    print(FIGURES / "legs_air_ground.png")


if __name__ == "__main__":
    main()
