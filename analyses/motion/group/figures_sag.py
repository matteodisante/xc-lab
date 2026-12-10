"""The figures of the groups paper on the relief80 populations, from out/relief80_groups_summary.json and the run folders of out/relief80/ (summary_sag.py):

  figures/ga_terrain      alpha*_G - alpha*_A against the lag, per terrain (columns), flight (top) and route at uniform speed (bottom); all flights of the terrain with
                          its 90% band (colour of the gap), open (rho > 0.8) solid and returned (rho < 0.2) dashed, in the colour of the terrain
  figures/as_terrain      the same for alpha*_A - alpha*_S (the grouping check: zero if the alone time of group flights is as the solo flights)
  figures/memory_SAG      C(u) of the route of S, A, G per terrain (semilog-y, top) and C_G - C_A (linear, bottom)
  figures/clock_SAG       per hour (top) and share of the time (bottom) of glides, searches, climbs for S, A, G per terrain

    common/memguard.sh 1 uv run python -m analyses.motion.group.figures_sag
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyses.motion import figstyle as fs
from analyses.motion import freeze as fz
from analyses.motion.group import summary_sag as ss
from common import palette

FIGURES = (ss.HERE / "out" / "freeze" / "figures") if fz.FREEZE else ss.HERE / "figures"  # the number freeze does not overwrite the figures of the lab
LABEL = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
SHADE = 0.2
KM_MAX = 40


def load_summary():
    return json.loads(ss.SUMMARY.read_text())


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)


def band(ax, x, v, lo, hi, color, ls="-", lw=1.4, shade=SHADE, label=None):
    """A curve with its band over the x where the value exists (NaN dropped)."""
    x, v, lo, hi = (np.asarray(a, float) for a in (x, v, lo, hi))
    ok = ~np.isnan(v)
    if shade:
        ax.fill_between(x[ok], lo[ok], hi[ok], color=color, alpha=shade, lw=0)
    ax.plot(x[ok], v[ok], color=color, ls=ls, lw=lw, label=label)


def gap_figure(S, pair, name, ylim):
    """alpha* gap `pair` ('G-A' or 'A-S') per terrain: columns terrains, rows flight and route."""
    fs.apply(8)
    fig, axes = plt.subplots(2, 3, figsize=(fs.TEXT_WIDTH_IN, 4.4), sharex=True, sharey="row", gridspec_kw=dict(hspace=0.12, wspace=0.08))
    symbol = r"$\alpha^*_G-\alpha^*_A$" if pair == "G-A" else r"$\alpha^*_A-\alpha^*_S$"
    for j, t in enumerate(ss.TERRAINS):
        for i, obj in enumerate(("flight", "route")):
            ax = axes[i, j]
            ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
            sub = S["subsets"].get(t, {}).get("alpha", {}).get(obj, {}).get(pair)
            if sub:
                s = sub["series"]
                band(ax, s["lags"], s["value"], s["lo"], s["hi"], palette.GAP[pair if pair in palette.GAP else "G-A"], lw=1.8, label="all flights" if (i, j) == (0, 0) else None)
            for cls, ls in (("open", "-"), ("returned", "--")):
                sub = S["subsets"].get(f"{t}_{cls}", {}).get("alpha", {}).get(obj, {}).get(pair)
                if sub:
                    s = sub["series"]
                    band(ax, s["lags"], s["value"], s["lo"], s["hi"], palette.TERRAIN[t], ls=ls, shade=0, lw=1.5, label=cls if (i, j) == (0, 0) else None)
            ax.set(xscale="log", xlim=(60, 3e4), ylim=ylim)
            if i == 0:
                ax.set_title(LABEL[t])
            if i == 1:
                ax.set_xlabel(r"$\tau$ (s)")
            if j == 0:
                ax.set_ylabel(f"{symbol}, {obj}" if obj == "flight" else f"{symbol}, route")
            else:
                ax.tick_params(labelleft=False)
    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=7)
    save(fig, name)


def memory_figure():
    """C(u) of S, A, G per terrain (semilog-y) and C_G - C_A (linear), from the memory.json of the terrain runs."""
    fs.apply(8)
    fig, axes = plt.subplots(2, 3, figsize=(fs.TEXT_WIDTH_IN, 4.4), sharex=True, gridspec_kw=dict(hspace=0.12, wspace=0.28, height_ratios=[1.4, 1]))
    for j, t in enumerate(ss.TERRAINS):
        m = json.loads((ss.OUT / t / "memory.json").read_text())
        top, bot = axes[0, j], axes[1, j]
        for k in "SAG":
            p = m["population"][k]
            u = np.array(p["u_m"]) / 1000
            c = p["C"]
            ok = u <= KM_MAX
            lo = np.where(np.array(c["band"][0]) > 0, c["band"][0], np.nan)
            top.fill_between(u[ok], np.array(lo)[ok], np.array(c["band"][1])[ok], color=palette.POP[k], alpha=SHADE, lw=0)
            top.plot(u[ok], np.where(np.array(c["value"]) > 0, c["value"], np.nan)[ok], color=palette.POP[k], lw=1.4, label=k if j == 0 else None)
        top.set(yscale="log", ylim=(3e-3, 1), xlim=(0, KM_MAX), title=LABEL[t])
        g = m["gap"]["G-A"]
        u = np.array(g["u_m"]) / 1000
        ok = u <= KM_MAX
        bot.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
        band(bot, u[ok], np.array(g["gap"]["value"])[ok], np.array(g["gap"]["band"][0])[ok], np.array(g["gap"]["band"][1])[ok], palette.GAP["G-A"], lw=1.6)
        bot.set(xlabel="$u$ (km)", ylim=(-0.15, 0.25))
        if j == 0:
            top.set_ylabel(r"$C(u)$, route")
            bot.set_ylabel(r"$C_G-C_A$")
            top.legend(frameon=False, loc="lower left")
        else:
            top.tick_params(labelleft=False)
            bot.tick_params(labelleft=False)
    save(fig, "memory_SAG")


def clock_figure(S):
    """Rates per hour (top) and shares of time (bottom) of glides, searches, climbs: terrains on x, S A G as dots with 90% bands."""
    fs.apply(8)
    kinds = ("glide", "search", "climb")
    fig, axes = plt.subplots(2, 3, figsize=(fs.TEXT_WIDTH_IN, 4.8), gridspec_kw=dict(hspace=0.6, wspace=0.35))
    for r, q in enumerate(("rate", "share")):
        for c, k in enumerate(kinds):
            ax = axes[r, c]
            for pi, p in enumerate("SAG"):
                xs, v, lo, hi = [], [], [], []
                for ti, t in enumerate(ss.TERRAINS):
                    cl = S["subsets"].get(t, {}).get("clock")
                    if not cl:
                        continue
                    xs.append(ti + (pi - 1) * 0.22)
                    v.append(cl["population"][p][f"{q}_{k}"])
                    lo.append(cl["population_band"][p][f"{q}_{k}"][0])
                    hi.append(cl["population_band"][p][f"{q}_{k}"][1])
                v, lo, hi = np.array(v), np.array(lo), np.array(hi)
                ax.errorbar(xs, v, yerr=[v - lo, hi - v], fmt="o", ms=3.5, lw=1.1, color=palette.POP[p], label=p if (r, c) == (0, 0) else None)
            ax.set(xticks=range(3), xlim=(-0.6, 2.6), title=f"{k}" + (" per hour" if q == "rate" else " share of time"))
            ax.set_xticklabels([LABEL[t].replace(" mountains", "\nmount.") for t in ss.TERRAINS])
            if q == "share":
                ax.set_ylim(bottom=0)
    axes[0, 0].legend(frameon=False, loc="best", fontsize=7)
    save(fig, "clock_SAG")


def main():
    S = load_summary()
    gap_figure(S, "G-A", "ga_terrain", (-0.1, 0.14))
    gap_figure(S, "A-S", "as_terrain", (-0.02, 0.4))
    memory_figure()
    clock_figure(S)


if __name__ == "__main__":
    main()
