"""Step 4 of 4: diffusivity K(tau) = MSD*(tau) / tau^(2 alpha_fit) of the open flights, one curve per relief.

Reads  RESULTS/msd.json, RESULTS/msd_draws.npz (step 2) and the fitted alpha of alpha_tau.py (step 3, recomputed per draw from the same draws).
Writes RESULTS/diffusivity.json (K and its 95% band per relief) and out/diffusivity.pdf / .png (K against tau, log-log).
Run    common/memguard.sh 1 uv run python -m synthesis.code.diffusivity

Why tau^(2 alpha): alpha* is half the slope of log MSD against log tau (1 = ballistic, 1/2 = diffusive), so MSD ~ tau^(2 alpha).
Dividing by tau^(2 alpha_fit) makes K flat where alpha* stays at alpha_fit, and K is then in m^2 s^(-2 alpha). For alpha = 1/2 it is
the usual m^2/s. Each draw uses its own alpha_fit, so the band holds the uncertainty of the exponent as well as of the MSD.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import palette
from synthesis.code.alpha_tau import fitted_alpha
from synthesis.code.msd import PERCENTILES
from synthesis.code.pieces import OUT, RESULTS


def diffusivity(msd_draws, alpha_fit, lags):
    """K = MSD* / tau^(2 alpha_fit), row by row: row r of msd_draws (rows, lags) is divided by tau^(2 alpha_fit[r])."""
    K = np.zeros_like(msd_draws)
    for r in range(len(msd_draws)):
        K[r] = msd_draws[r] / lags ** (2 * alpha_fit[r])
    return K


def main():
    msd = json.loads((RESULTS / "msd.json").read_text())["reliefs"]
    draws = np.load(RESULTS / "msd_draws.npz")
    result = {}
    for key, r in msd.items():
        lags = np.array(r["lags"], float)
        alpha_fit = fitted_alpha(draws[f"{key}_alpha"], lags)
        K = diffusivity(draws[f"{key}_msd"], alpha_fit, lags)
        lo, hi = np.nanpercentile(K[1:], PERCENTILES, axis=0)
        result[key] = {"name": r["name"], "short": r["short"], "flights": r["flights"], "alpha_fit": float(alpha_fit[0]), "lags": r["lags"],
                       "K": K[0].tolist(), "band": [lo.tolist(), hi.tolist()], "unit": "m^2 s^(-2 alpha_fit)"}
    (RESULTS / "diffusivity.json").write_text(json.dumps(result, indent=1))

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "mathtext.default": "regular"})
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for key, r in result.items():
        color = palette.TERRAIN[key]
        ax.fill_between(r["lags"], *r["band"], color=color, alpha=0.25, lw=0)
        ax.plot(r["lags"], r["K"], color=color, lw=1.3, label=f"{r['short']} ($\\bar\\alpha$ = {r['alpha_fit']:.2f})")
    ax.set(xscale="log", yscale="log", xlabel=r"$\tau$ (s)", ylabel=r"$K = MSD^*/\tau^{2\bar\alpha}$ (m$^2$ s$^{-2\bar\alpha}$)")
    ax.legend(frameon=False, fontsize=7, loc="best")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"diffusivity.{ext}", bbox_inches="tight", dpi=200)


if __name__ == "__main__":
    main()
