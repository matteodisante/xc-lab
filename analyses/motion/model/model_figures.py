"""The figures of the section "An intermittent correlated random walk", as PDF in story/figures/ from the JSONs of model_results.py:
model_alpha (main) and model_zeta.

    uv run python -m analyses.motion.model.model_figures [--out DIR]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyses.motion import figstyle as fs
from analyses.motion.decomposition.figures import AXIS_TAU, BAND_ALPHA, OBJ, at_guide, curve, lag_axis
from analyses.motion.model import model_results as res

FIGURES = res.HERE.parent / "story" / "figures"
COLOR = {"flight": OBJ["flight"][0], "route_clock": OBJ["route_clock"][0], "other_clock": "#56B4E9", "model": "#D55E00"}
LABEL = {"flight": "flight", "route_clock": "route + clock", "other_clock": "route + other clock", "model": "model"}


def trim(q, j0):
    """The quote q from the index j0 on."""
    return {"value": np.array(q["value"])[j0:], "band": [np.array(b)[j0:] for b in q["band"]]}


def alpha_figure(r, path):
    """(a) alpha* of the flight, route + clock, route + other clock and the model; (b) the error of the model as a share of the flight and of
    route + clock from TAU_MIN_S on; (c) alpha* of route + other clock minus route + clock."""
    lags = np.array(r["lags"])
    j0 = r["lags"].index(res.TAU_MIN_S)
    fig = plt.figure(figsize=(fs.TEXT_WIDTH_IN, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.5, wspace=0.35)
    top, left, right = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    at_guide(top)
    at_guide(top, 0.5)
    for k in ("flight", "route_clock", "other_clock", "model"):
        curve(top, lags, r["alpha"][k], COLOR[k], LABEL[k], lw=1.4 if k != "other_clock" else 1.0, ls="--" if k == "other_clock" else "-",
              shade=BAND_ALPHA / 2 if k == "other_clock" else BAND_ALPHA)
    top.set(ylabel=r"$\alpha^*(\tau)$", ylim=(0.25, 1.03), xlabel=AXIS_TAU)
    lag_axis(top, lags)
    top.legend(frameon=False, ncol=2, loc="lower left")
    fs.letter(top, "a")

    at_guide(left, 0.0)
    for k, ls in (("flight", "-"), ("route_clock", "--")):
        q = trim(r["share"][k], j0)
        curve(left, lags[j0:], {"value": 100 * q["value"], "band": [100 * b for b in q["band"]]}, COLOR["model"],
              f"against {LABEL[k]}", ls=ls, shade=BAND_ALPHA if k == "flight" else BAND_ALPHA / 2)
    left.set(ylabel=r"model error (% of $\alpha^*$)", xlabel=AXIS_TAU)
    lag_axis(left, lags[j0:])
    left.legend(frameon=False, loc="upper left")
    fs.letter(left, "b")

    at_guide(right, 0.0)
    curve(right, lags[j0:], trim(r["o"]["alpha_diff"], j0), COLOR["other_clock"])
    right.set(ylabel=r"$\Delta\alpha^*$ (other clock $-$ route + clock)", xlabel=AXIS_TAU)
    lag_axis(right, lags[j0:])
    fs.letter(right, "c")
    fig.savefig(path)
    plt.close(fig)


def zeta_figure(r, path):
    """zeta(q) - q H_object of route + clock, route + other clock and the model, with 90% bands."""
    q = np.array(r["o"]["q"])
    fig, ax = plt.subplots(figsize=(fs.TEXT_WIDTH_IN * 0.6, 2.9))
    at_guide(ax, 0.0)
    for k in ("route_clock", "other_clock", "model"):
        dev = r["z"]["dev"] if k == "model" else r["o"]["dev"][k]
        ax.fill_between(q, *dev["band"], color=COLOR[k], alpha=BAND_ALPHA, lw=0)
        ax.plot(q, dev["value"], color=COLOR[k], lw=fs.LW, marker="o", ms=2.5, label=LABEL[k])
    ax.set(xlabel="$q$", ylabel=r"$\zeta(q)-q\,H_\mathrm{object}$")
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=FIGURES)
    args = p.parse_args()
    fs.apply()
    r = res.load()
    args.out.mkdir(parents=True, exist_ok=True)
    alpha_figure(r, args.out / "model_alpha.pdf")
    zeta_figure(r, args.out / "model_zeta.pdf")
    print(f"figures in {args.out}")


if __name__ == "__main__":
    main()
