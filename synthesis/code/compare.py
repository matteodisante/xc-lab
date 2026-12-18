"""Step 3b: figures of the chained MSD*(tau), and of why the chain is needed (naive per-lag MSD against it).

Reads  RESULTS/msd.json (step 2).
Writes RESULTS/naive_vs_chained.json, ../chained_vs_naive.pdf / .png (one column: MSD on top, alpha below, naive and chained,
       all open 1 Hz flights of LL + LM + HM pooled in one population)
       and ../msd_tau.pdf / .png (chained MSD*(tau) of the three reliefs in one log-log panel).
Run    common/memguard.sh 1 uv run python -m synthesis.code.compare

Naive MSD(tau): at each lag on its own, the mean over the pieces that take part at that lag. Chained MSD*: see msd.py.
The two differ only through which pieces enter each lag, so the gap between them is the effect of that selection.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import palette
from synthesis.code.pieces import OUT, RESULTS

NAIVE_COLOR = "tab:red"
CHAINED_COLOR = "tab:blue"


def first_lag_apart(lags, band_a, band_b):
    """First lag where the two bands (lo, hi) do not overlap, or None."""
    for k, lag in enumerate(lags):
        if band_a[0][k] > band_b[1][k] or band_b[0][k] > band_a[1][k]:
            return int(lag)
    return None


def lag_from_which_apart(lags, band_a, band_b):
    """First lag after which the two bands never overlap again, or None."""
    apart = [band_a[0][k] > band_b[1][k] or band_b[0][k] > band_a[1][k] for k in range(len(lags))]
    k = len(apart)
    while k > 0 and apart[k - 1]:
        k -= 1
    return int(lags[k]) if k < len(apart) else None


def main():
    result = json.loads((RESULTS / "msd.json").read_text())
    reliefs, r = result["reliefs"], result["pooled"]
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "mathtext.default": "regular"})

    # naive against chained, all open 1 Hz flights of LL + LM + HM in one population
    lags, nv = np.array(r["lags"], float), r["naive"]
    fig, axes = plt.subplots(2, 1, figsize=(3.8, 4.6), sharex=True)
    for ax, (chained, naive, band_c, band_n) in zip(axes, ((r["msd"]["value"], nv["msd"], r["msd"]["band"], nv["msd_band"]),
                                                           (r["alpha"]["value"], nv["alpha"], r["alpha"]["band"], nv["alpha_band"]))):
        ax.fill_between(lags, *band_n, color=NAIVE_COLOR, alpha=0.25, lw=0)
        ax.plot(lags, naive, color=NAIVE_COLOR, lw=1.3, label="naive (each lag on its own)")
        ax.fill_between(lags, *band_c, color=CHAINED_COLOR, alpha=0.25, lw=0)
        ax.plot(lags, chained, color=CHAINED_COLOR, lw=1.4, label="chained")
        ax.set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"MSD (m$^2$)")
    axes[0].set_title(f"{r['flights']:,} open flights logged at 1 Hz (LL + LM + HM)", fontsize=8)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    axes[1].axhline(1.0, color="k", lw=0.7, ls=":")
    axes[1].set_ylabel(r"$\alpha(\tau)$")
    axes[1].set_xlabel(r"$\tau$ (s)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"chained_vs_naive.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    a_chain, a_naive = np.array(r["alpha"]["value"]), np.array(nv["alpha"])
    summary = {"flights": r["flights"], "last_lag": int(lags[-1]),
               "alpha_chained_last": float(a_chain[-1]), "alpha_naive_last": float(a_naive[-1]),
               "alpha_chained_1000": float(a_chain[list(lags).index(1000)]), "alpha_naive_1000": float(a_naive[list(lags).index(1000)]),
               "first_lag_alpha_bands_apart": first_lag_apart(lags, r["alpha"]["band"], nv["alpha_band"]),
               "lag_from_which_apart": lag_from_which_apart(lags, r["alpha"]["band"], nv["alpha_band"]),
               "largest_naive_alpha": float(np.nanmax(a_naive)), "lag_of_largest_naive_alpha": int(lags[int(np.nanargmax(a_naive))]),
               "msd_chained_last": r["msd"]["value"][-1], "msd_naive_last": nv["msd"][-1]}

    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for key, r in reliefs.items():
        color = palette.TERRAIN[key]
        ax.fill_between(r["lags"], *r["msd"]["band"], color=color, alpha=0.3, lw=0)
        ax.plot(r["lags"], r["msd"]["value"], color=color, lw=1.4, label=f"{r['short']} ({r['flights']:,} flights)")
    ax.set(xscale="log", yscale="log", xlabel=r"$\tau$ (s)", ylabel=r"MSD*$(\tau)$ (m$^2$)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"msd_tau.{ext}", bbox_inches="tight", dpi=200)

    (RESULTS / "naive_vs_chained.json").write_text(json.dumps(summary, indent=1))
    print(summary)


if __name__ == "__main__":
    main()
