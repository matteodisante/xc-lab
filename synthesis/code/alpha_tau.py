"""Step 3 of 4: plot alpha*(tau) of the open flights (LL, LM, HM) and fit one constant alpha per relief.

Reads  RESULTS/msd.json and RESULTS/msd_draws.npz (step 2: alpha* of the point estimate and of every bootstrap draw).
Writes RESULTS/alpha_fit.json and out/alpha_tau.pdf / .png.
Run    common/memguard.sh 1 uv run python -m synthesis.code.alpha_tau

alpha_fit of a relief = mean of alpha*(tau) over the lags tau >= TAU_FIT, up to the end of its curve (the same TAU_FIT for all reliefs).
Its band comes from the same bootstrap draws: alpha_fit is computed on every draw, then the 2.5 and 97.5 percentiles.
In the figure the fit is a horizontal segment over the fitted lags.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import palette
from synthesis.code.msd import PERCENTILES
from synthesis.code.pieces import OUT, RESULTS

TAU_FIT = 500  # s: alpha* is averaged from this lag on


def fitted_alpha(alpha_draws, lags):
    """alpha_fit of each row of alpha_draws (rows, lags): the mean over the lags >= TAU_FIT."""
    return alpha_draws[:, np.asarray(lags) >= TAU_FIT].mean(axis=1)


def main():
    msd = json.loads((RESULTS / "msd.json").read_text())["reliefs"]
    draws = np.load(RESULTS / "msd_draws.npz")
    fit = {"tau_fit": TAU_FIT, "reliefs": {}}
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "mathtext.default": "regular"})
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for key, r in msd.items():
        lags = np.array(r["lags"], float)
        color = palette.TERRAIN[key]
        ax.fill_between(lags, *r["alpha"]["band"], color=color, alpha=0.25, lw=0)
        alpha_draws = draws[f"{key}_alpha"]
        a_fit = fitted_alpha(alpha_draws, lags)
        ax.plot(lags, r["alpha"]["value"], color=color, lw=1.3, label=rf"{r['short']} open ($\alpha$ = {a_fit[0]:.2f})")
        lo, hi = np.nanpercentile(a_fit[1:], PERCENTILES)
        fit["reliefs"][key] = {"name": r["name"], "short": r["short"], "alpha_fit": float(a_fit[0]), "band": [float(lo), float(hi)],
                               "fitted_lags": [TAU_FIT, int(lags[-1])]}
        ax.hlines(a_fit[0], TAU_FIT, lags[-1], color="k", lw=1.0, ls=(0, (3, 1.5)), zorder=3)  # the fitted constant
    for y in (1.0, 0.5):
        ax.axhline(y, color="#B8B8B8", lw=0.6, ls="--", zorder=0)
    ax.set(xscale="log", xlabel=r"$\tau$ (s)", ylabel=r"$\alpha^*(\tau)$")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    (RESULTS / "alpha_fit.json").write_text(json.dumps(fit, indent=1))
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"alpha_tau.{ext}", bbox_inches="tight", dpi=200)
    for key, f in fit["reliefs"].items():
        print(f"{f['short']}: alpha_fit {f['alpha_fit']:.3f}  band {f['band'][0]:.3f}-{f['band'][1]:.3f}  over {f['fitted_lags'][0]}-{f['fitted_lags'][1]} s")


if __name__ == "__main__":
    main()
