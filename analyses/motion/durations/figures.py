"""The figures of the durations, from out/full/durations.json (fit.py), as PDF in story/figures/:
durations_survival (main: the Kaplan-Meier survival of each phase above x0 with the five fits) and
durations_hazard (the empirical hazard against the fitted ones).

    uv run python -m analyses.motion.durations.figures [--json PATH] [--out DIR]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analyses.motion import figstyle as fs
from analyses.motion.durations.fit import chosen
from common.laws import FIVE, logpdf, logsf

HERE = Path(__file__).parent
FIGURES = HERE.parent / "story" / "figures"
TITLE = {"glide": "glide", "search": "search (time to find a thermal)", "climb": "climb", "break": "slow phase (search + climb)"}
COLOR = {"exponential": "#E69F00", "gamma": "#56B4E9", "weibull": "#009E73", "lognormal": "#CC79A7", "lomax": "#D55E00"}
LABEL = {"exponential": "exponential", "gamma": "gamma", "weibull": "Weibull", "lognormal": "lognormal", "lomax": "Lomax"}
BOLD, THIN = 2.4, 0.8  # line widths of the chosen law and of the others
BINS = 30  # log-spaced bins of the empirical hazard


def fitted(fit, name, t, x0):
    """The survival and the hazard of the law `name` of `fit` at the durations t, given a duration above x0 (the
    continuity correction of integer durations: a duration t is the interval ending at t + 1/2)."""
    p = fit["laws"][name]["params"]
    return np.exp(logsf(name, p, t + 0.5) - logsf(name, p, x0 + 0.5)), np.exp(logpdf(name, p, t + 0.5) - logsf(name, p, t + 0.5))


def panels(r, data, model, path, ylabel, label):
    """One panel per phase: `data(ax, x, s, x0)` draws the Kaplan-Meier curve (x, s) or what is read from it (`label` in the
    legend), `model(ax, y, t, c, lw)` a fit, y being the survival and the hazard of fitted()."""
    fig, axes = plt.subplots(2, 2, figsize=(fs.TEXT_WIDTH_IN, 5.2), gridspec_kw={"hspace": 0.4, "wspace": 0.3})
    for ax, name in zip(axes.flat, TITLE):
        d = r["phases"][name]
        x0 = r["params"]["x0"][0]
        fit = d["fits"][str(x0)]
        x, s = np.array(d["curve"]["x"]), np.array(d["curve"]["survival"])
        t = np.geomspace(x0 + 1, x[-1], 300)
        for law in FIVE:
            model(ax, fitted(fit, law, t, x0), t, COLOR[law], BOLD if law == chosen(fit) else THIN)
        data(ax, x, s, x0)
        ax.axvline(d["xt"], color=fs.GUIDE, lw=0.8, ls=fs.FIT_DASH)
        ax.set(xscale="log", yscale="log", xlim=(x0, x[-1]), xlabel="duration (s)", ylabel=ylabel,
               title=f"{TITLE[name]}, $n$ = {int(d['events'] + d['censored']):,}")
    handles = [Line2D([], [], color="black", lw=0.9, label=label)] + [Line2D([], [], color=COLOR[n], lw=THIN, label=LABEL[n]) for n in FIVE]
    handles.append(Line2D([], [], color=fs.GUIDE, lw=0.8, ls=fs.FIT_DASH, label="$x_t$"))
    fig.legend(handles=handles, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 1.03), handlelength=1.5, columnspacing=1.0)
    for ax, letter in zip(axes.flat, "abcd"):
        fs.letter(ax, letter)
    fig.savefig(path)
    plt.close(fig)


def survival_data(ax, x, s, x0):
    ax.step(x, s, where="post", color="black", lw=0.9)
    ax.set_ylim(max(s[s > 0].min() / 2, 1e-5), 1.2)


def hazard_data(ax, x, s, x0):
    """The hazard in log-spaced bins: the log of the survival at their ends over their width."""
    edges = np.geomspace(x0 + 1, x[-1], BINS)
    at = lambda v: s[np.maximum(np.searchsorted(x, v, side="right") - 1, 0)]
    lo, hi = at(edges[:-1]), at(edges[1:])
    ok = (hi > 0) & (lo > hi)
    ax.plot(np.sqrt(edges[:-1] * edges[1:])[ok], np.log(lo[ok] / hi[ok]) / np.diff(edges)[ok], color="black", lw=0, marker="o", ms=2.5)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", type=Path, default=HERE / "out" / "full" / "durations.json")
    p.add_argument("--out", type=Path, default=FIGURES)
    args = p.parse_args()
    fs.apply()
    r = json.loads(args.json.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    panels(r, survival_data, lambda ax, y, t, c, lw: ax.plot(t, y[0], color=c, lw=lw), args.out / "durations_survival.pdf", r"$S(t)\,/\,S(x_0)$", "empirical")
    panels(r, hazard_data, lambda ax, y, t, c, lw: ax.plot(t, y[1], color=c, lw=lw), args.out / "durations_hazard.pdf", "hazard (1/s)", "empirical")
    print(f"two figures in {args.out}")


if __name__ == "__main__":
    main()
