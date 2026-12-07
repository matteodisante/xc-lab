"""The figures of the group step, from the JSON of alpha.py, memory.py, crest_memory.py, model.py and durations.py, as PDF in story/figures/:
group_alpha (main: the measured gap G - A, the gap of the model and the two swaps), group_params (C(u) of S, A, G and of the crest paths, and the duration laws of S, A, G) and
group_asymptotic (the model of A and G far beyond the flights).

    uv run python -m analyses.motion.group.figures
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analyses.motion import figstyle as fs
from analyses.motion.decomposition.figures import at_guide, curve
from analyses.motion.durations.fit import PHASES
from analyses.motion.group import load
from analyses.motion.model import corr

FIGURES = load.OUT.parent.parent.parent / "story" / "figures"
COLOR = {"S": "#2a78d6", "A": "#1baf7a", "G": "#eb6834"}  # as groups/tamsd.COLORS
LABEL = {"S": "S, solo flights", "A": "A, solo time of group flights", "G": "G, group time"}
TITLE = {"glide": "glide", "search": "found search", "climb": "climb", "break": "slow phase"}
SWAP = "#CC79A7"
MODEL = "#0072B2"
CREST = "0.45"  # grey: the crest paths, a reference and not a population
ENDS = ("low", "estimate", "high")
LIMIT_KM = 70  # km; the figure of C(u) ends here, as model/autocorr.LIMIT_KM
GAP_YLIM = (-0.03, 0.08)  # the gap of the last lags, which keep about 100 flights, has a band far wider than this


def alpha_figure(a, m, path):
    """(a) alpha*(tau) of route + clock of S, A, G; (b) the gap G - A: measured, from the model, and the two swaps."""
    fig, (top, bot) = plt.subplots(2, 1, figsize=(fs.TEXT_WIDTH_IN, 6.0), gridspec_kw=dict(height_ratios=[1, 1.15], hspace=0.4))
    at_guide(top)
    for k in "SAG":
        p = a["population"][k]
        curve(top, p["lags"], p["alpha"], COLOR[k], f"{LABEL[k]} ({p['flights'][-1]:,} flights at {p['last_lag']:,} s)")
    top.set(ylabel=r"$\alpha^*(\tau)$", xscale="log", xlim=(10, 3e4), ylim=(0.5, 1.03))
    top.legend(frameon=False, loc="lower left")
    lags, q = np.array(m["lags"]), m["quote"]
    at_guide(bot, 0.0)
    curve(bot, lags, q["data_gap"], "black", "measured $\\alpha^*_G-\\alpha^*_A$", lw=1.8)
    curve(bot, lags, q["model_gap"], COLOR["G"], "model: $C_G$, clocks of G, against $C_A$, clocks of A", lw=1.2, shade=0.18)
    curve(bot, lags, q["route_swap"], SWAP, "swap: $C_G$ with the clocks of A", lw=1.0, ls="--", shade=0.12)
    curve(bot, lags, q["clock_swap"], COLOR["A"], "swap: $C_A$ with the clocks of G", lw=1.0, ls=":", shade=0.12)
    bot.set(ylabel=r"$\alpha^*_G-\alpha^*_A$", xlabel=r"$\tau$ (s)", xscale="log", xlim=(10, 3e4), ylim=GAP_YLIM)
    bot.legend(frameon=False, loc="upper left", fontsize=7)
    fs.letter(top, "a")
    fs.letter(bot, "b")
    fig.savefig(path)
    plt.close(fig)


def forest(ax, d, key, unit):
    """The Kaplan-Meier `key` ("median" or "mean") of the four phases for S, A, G: a point and its 90% band per population."""
    for i, phase in enumerate(PHASES):
        for j, k in enumerate("SAG"):
            q = d["phases"][phase][k][key]
            y = i + (j - 1) * 0.25
            ax.plot([q["band"][0], q["band"][1]], [y, y], color=COLOR[k], lw=1.6, solid_capstyle="butt")
            ax.plot(q["value"], y, "o", color=COLOR[k], ms=3.5, label=LABEL[k] if i == 0 else None)
    ax.set(yticks=range(len(PHASES)), yticklabels=[TITLE[p] for p in PHASES], xlabel=unit)
    ax.invert_yaxis()


def params_figure(mem, crest, d, path):
    """(a) C(u) of the route of S, A, G, with the exponential fit of each tail, and of the crest paths; (b) the median and (c) the restricted mean of the durations."""
    fig = plt.figure(figsize=(fs.TEXT_WIDTH_IN, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1], hspace=0.5, wspace=0.35)
    top, left, right = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    for k in "SAG":
        r = mem["population"][k]
        u, q = np.array(r["u_m"]) / 1e3, r["C"]
        show = u <= LIMIT_KM
        hi = np.where(np.array(q["band"][1]) > 0, q["band"][1], np.nan)
        top.fill_between(u[show], np.maximum(q["band"][0], 1e-4)[show], hi[show], color=COLOR[k], alpha=0.25, lw=0)
        top.plot(u[show], np.where(np.array(q["value"]) > 0, q["value"], np.nan)[show], color=COLOR[k], lw=fs.LW,
                 label=f"{LABEL[k]}: $\\ell$ = {r['tail']['exp']['ell_m']['value'] / 1e3:.1f} km")
        t = r["tail"]
        w = (u * 1e3 >= t["first_lag_m"]) & (u * 1e3 <= t["last_lag_m"])
        top.plot(u[w], np.exp(t["exp"]["intercept"] - u[w] * 1e3 / t["exp"]["ell_m"]["value"]), color=COLOR[k], ls="--", lw=0.9)
    r = crest["crests"]
    u, q = np.array(r["u_m"]) / 1e3, r["C"]
    top.fill_between(u, q["band"][0], q["band"][1], color=CREST, alpha=0.3, lw=0)
    top.plot(u, q["value"], color=CREST, lw=fs.LW, label="crest paths (a reference)")
    top.set(yscale="log", xlim=(0, LIMIT_KM), ylim=(1e-2, 1.1), xlabel="$u$ (km)", ylabel="$C(u)$")
    top.legend(frameon=False, loc="lower left")
    forest(left, d, "median", "Kaplan-Meier median (s)")
    forest(right, d, "mean", "restricted mean (s)")
    right.set_yticklabels([])
    for ax, s in zip((top, left, right), "abc"):
        fs.letter(ax, s)
    fig.savefig(path)
    plt.close(fig)


def asymptotic_figure(a, m, far, path):
    """(a) alpha*(tau) of the model of A and G far beyond the flights (the band of l as a shade) with the data; (b) the gap G - A of the model."""
    fig, (top, bot) = plt.subplots(2, 1, figsize=(fs.TEXT_WIDTH_IN, 6.0), gridspec_kw=dict(height_ratios=[1.4, 1], hspace=0.4))
    lags = np.array(far["lags"])
    for k in "AG":
        c = far["population"][k]["curves"]
        value = np.array(c["estimate"]["alpha"]["value"])
        top.fill_between(lags, c["low"]["alpha"]["value"], c["high"]["alpha"]["value"], color=COLOR[k], alpha=0.2, lw=0)
        top.plot(lags, value, color=COLOR[k], lw=1.2)
        p = a["population"][k]
        curve(top, p["lags"], p["alpha"], COLOR[k], None, lw=1.8, shade=0.3)
        top.axvline(p["last_lag"], color=COLOR[k], lw=0.6, ls=":")
    for ax in (top, bot):
        at_guide(ax, 1.0 if ax is top else 0.0)
    at_guide(top, 0.5)
    top.set(ylabel=r"$\alpha^*(\tau)$", xscale="log", xlim=(10, 1e6), ylim=(0.4, 1.03))
    handles = [Line2D([], [], color=COLOR[k], lw=1.2, label=f"model {k}, $\\ell$ = {far['population'][k]['ell_m'][1] / 1e3:.1f} km") for k in "AG"]
    handles.append(Line2D([], [], color="black", lw=1.8, label="data, to its last lag (dotted)"))
    top.legend(handles=handles, frameon=False, loc="lower left")
    value = lambda k, e: np.array(far["population"][k]["curves"][e]["alpha"]["value"])
    pairs = [value("G", e) - value("A", f) for e in ENDS for f in ENDS]  # the nine pairs of ends of l
    bot.fill_between(lags, np.nanmin(pairs, axis=0), np.nanmax(pairs, axis=0), color=MODEL, alpha=0.2, lw=0)
    bot.plot(lags, value("G", "estimate") - value("A", "estimate"), color=MODEL, lw=1.2, label="model $G-A$")
    g = a["gap"]["G-A"]
    curve(bot, g["lags"], g["gap"], "black", "measured $G-A$", lw=1.8, shade=0.3)
    bot.set(ylabel=r"$\alpha^*_G-\alpha^*_A$", xlabel=r"$\tau$ (s)", xscale="log", xlim=(10, 1e6), ylim=GAP_YLIM)
    bot.legend(frameon=False, loc="upper right")
    fs.letter(top, "a")
    fs.letter(bot, "b")
    fig.savefig(path)
    plt.close(fig)


def main():
    fs.apply()
    FIGURES.mkdir(parents=True, exist_ok=True)
    a, m, mem, d, far, crest = (load.read(f"{n}.json") for n in ("alpha", "model", "memory", "durations", "far", "crest_memory"))
    alpha_figure(a, m, FIGURES / "group_alpha.pdf")
    params_figure(mem, crest, d, FIGURES / "group_params.pdf")
    asymptotic_figure(a, m, far, FIGURES / "group_asymptotic.pdf")
    print(f"three figures in {FIGURES}")


if __name__ == "__main__":
    main()
