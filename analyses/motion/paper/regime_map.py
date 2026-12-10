"""Fig. R of the motion paper: map of alpha*(tau), lag x (terrain, opening class), as a continuous colour, with the crossover scales marked.

Per lag of a row, alpha*(tau) of the flight (relief80dep_opening.json, alpha[<terrain>/<class>].alpha_series.flight, flights cut at the departure, each row up to its last
supported lag, i.e. the last lag that keeps 100 flights) is coloured on a fixed sequential scale (viridis, ALPHA_RANGE = -0.2 .. 1; lower values are clipped to the lowest colour).
inside breaks   hatched: the "breaks" term of -ln alpha* is the largest of its three terms (relief80dep_summary.json, terms.dominant of the terrain), only below BREAKS_MAX_S
alpha* = 1/2    a black edge in the row at the lag where alpha* first falls to 1/2 (linear interpolation of alpha* on log lag between the two grid lags), after the breaks lags
Crossover scales (one set per terrain; marked in the strip under its two rows), all from the dep summary / rates:
  cycle      one clock cycle, 3600 s / rate_glide
  spacing    turn-back spacing of the open flights, (100 km / turn-backs per 100 km after departure) over the clock speed; off the lag axis it is only listed
  flight     mean flight duration of the terrain (clock time_h)
(The memory length over the speed, ell/v, is no longer drawn: the exponential fit of the tail is undecided in low mountains.)
Output: out/regime_map.json (alpha* per row, the 1/2 edge, crossovers) and figures/regime_map.pdf / png.

    common/memguard.sh 1 uv run python -m analyses.motion.paper.regime_map
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.transforms import ScaledTranslation

from analyses.motion import freeze as fz
from analyses.motion import figstyle as fs
from common import palette

HERE = Path(__file__).parent
OPENING = fz.out("relief80dep_opening.json")
SUMMARY = fz.out("relief80dep_summary.json")
OUT = fz.out("regime_map.json")
FIGURES = fz.FIGURES
TERRAINS = ("lowland", "low mountains", "high mountains")
SHORT = {"lowland": "lowland", "low mountains": "low", "high mountains": "high"}
CLASSES = ("open", "returned")
BREAKS_MAX_S = 60  # s; the breaks term can only dominate below this lag
HALF = 0.5
ALPHA_RANGE = (-0.2, 1.0)  # fixed colour scale of alpha*
CMAP = "viridis"  # sequential, perceptually uniform, colour-blind safe
LAG_MIN_S, LAG_MAX_S = 10, 21600  # the lag axis: 10 s to 6 h
MARK = {"cycle": ("o", "clock cycle"), "spacing": ("^", "mean turn-back spacing (arrow: off the axis)"), "flight": ("s", "mean flight duration")}
XO_KEY = {"cycle": "cycle_s", "spacing": "spacing_s", "flight": "flight_s"}


# ---------------------------------------------------------------------------------------------------------------- alpha*
def breaks_until(lags, dominant, max_s=BREAKS_MAX_S):
    """Last lag (s) at which the breaks term dominates, among the lags <= max_s (None if it never does)."""
    hit = [l for l, d in zip(lags, dominant) if d == "breaks" and l <= max_s]
    return max(hit) if hit else None


def half_edge(lags, value, until):
    """Lag (s) at which alpha* first falls to 1/2 after the breaks lags: linear interpolation of alpha* against log lag between the last lag above 1/2 and the first at or below it;
    None if it never does (or already starts below 1/2)."""
    prev = None
    for l, v in zip(lags, value):
        if until is not None and l <= until:
            continue
        if v is None or not np.isfinite(v):
            continue
        if v <= HALF:
            if prev is None:
                return None
            (l0, v0) = prev
            return float(np.exp(np.log(l0) + (v0 - HALF) / (v0 - v) * (np.log(l) - np.log(l0))))
        prev = (l, v)
    return None


def first_lag_at_or_below(lags, value, until):
    """First grid lag after the breaks lags where alpha* <= 1/2 (None if none)."""
    for l, v in zip(lags, value):
        if (until is None or l > until) and v is not None and np.isfinite(v) and v <= HALF:
            return l
    return None


# ---------------------------------------------------------------------------------------------------------------- data
def crossovers(S, O):
    """{terrain: {cycle_s, spacing_s, spacing_km, flight_s, speed_ms}} from the dep summary S and the dep opening O."""
    out = {}
    for t in TERRAINS:
        q = S["terrains"][SHORT[t]]["clock"]["quantities"]
        speed = q["speed"]["value"]
        spacing_km = 100.0 / O["rate_per_100km"][f"{t}/open"]["per_100km"]
        out[t] = {"speed_ms": speed, "cycle_s": 3600.0 / q["rate_glide"]["value"], "spacing_km": spacing_km, "spacing_s": spacing_km * 1e3 / speed, "flight_s": q["time_h"]["value"] * 3600.0}
    return out


def rows(S, O):
    """{terrain/class: {lags, value, band, flights_at_lag, half_edge_s, half_first_grid_lag_s, last_lag_s}} and the breaks limit per terrain."""
    out, until = {}, {}
    for t in TERRAINS:
        a = S["terrains"][SHORT[t]]["alpha"]["lags"]
        until[t] = breaks_until(a, S["terrains"][SHORT[t]]["terms"]["dominant"])
        for c in CLASSES:
            cell = O["alpha"][f"{t}/{c}"]
            lags, s = cell["lags"], cell["alpha_series"]["flight"]
            assert len(s["value"]) == len(lags), (t, c)
            out[f"{t}/{c}"] = {"lags": lags, "value": s["value"], "band": s["band"], "flights_at_lag": cell["flights_at_lag"], "half_edge_s": half_edge(lags, s["value"], until[t]),
                               "half_first_grid_lag_s": first_lag_at_or_below(lags, s["value"], until[t]), "last_lag_s": lags[-1]}
    return out, until


def build(write=True):
    S, O = json.loads(SUMMARY.read_text()), json.loads(OPENING.read_text())
    r, until = rows(S, O)
    res = {"breaks_until_s": until, "rows": r, "crossovers": crossovers(S, O),
           "rules": {"colour": f"alpha*(tau) of the flight on a fixed {CMAP} scale {ALPHA_RANGE[0]} .. {ALPHA_RANGE[1]} (lower values clipped)", "edge": "alpha* = 1/2, first fall after the breaks lags, interpolated on log lag",
                     "breaks_max_s": BREAKS_MAX_S, "support": "last lag with >= 100 flights (the chain of the decomposition)"}}
    fz.stamp(res, "relief80, routes after the departure cut (dep3km); read from the frozen summary and opening JSONs", bootstrap="none (the quotes are those of the sources)")
    if write:  # the tests build without overwriting the frozen file (their environment is the two-factor one)
        OUT.write_text(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------------------------------------------------------- figure
def edges(lags):
    """Cell edges on the log lag axis: geometric midpoints, the first at the first lag, the last at the last lag (the last supported)."""
    l = np.asarray(lags, float)
    mid = np.sqrt(l[:-1] * l[1:])
    return np.r_[l[0], mid, l[-1]]


def draw(R):
    fs.apply(8)  # drawn at its printed width (0.95 of a column = 234 pt = 3.25 in): the 8 pt text prints at 8 pt
    fig, ax = plt.subplots(figsize=(2.2, 3.5))
    cmap, norm = plt.get_cmap(CMAP), Normalize(*ALPHA_RANGE, clip=True)
    row_h, strip_h, gap = 1.0, 0.7, 0.25
    y, ytick, ylab, group = 0.0, [], [], {}
    for t in TERRAINS:
        top = y
        for c in CLASSES:
            row = R["rows"][f"{t}/{c}"]
            e = edges(row["lags"])
            for i, (l, v) in enumerate(zip(row["lags"], row["value"])):
                x0, x1 = max(e[i], LAG_MIN_S), min(e[i + 1], LAG_MAX_S)
                if x1 <= x0 or v is None:
                    continue
                if R["breaks_until_s"][t] is not None and l <= R["breaks_until_s"][t]:
                    ax.add_patch(plt.Rectangle((x0, -(y + row_h)), x1 - x0, row_h, facecolor="white", edgecolor=palette.TERM["inside breaks"], hatch="////", lw=0))
                else:
                    ax.add_patch(plt.Rectangle((x0, -(y + row_h)), x1 - x0, row_h, facecolor=cmap(norm(v)), edgecolor="none", lw=0))
            h = row["half_edge_s"]
            if h is not None:
                ax.plot([h, h], [-y, -(y + row_h)], color="k", lw=1.1, solid_capstyle="butt")
            ytick.append(-(y + row_h / 2))
            ylab.append(c)
            y += row_h
        xo = R["crossovers"][t]
        for key, (m, _) in MARK.items():
            v = xo[XO_KEY[key]]
            if LAG_MIN_S <= v <= LAG_MAX_S:
                ax.plot([v], [-(y + strip_h / 2)], marker=m, color="k", ms=4.6, ls="none", clip_on=False)
            elif v > LAG_MAX_S:  # off the axis: the marker at the right end, an arrow to the edge and the value (hours) beyond it
                yy = -(y + strip_h / 2)
                ax.plot([LAG_MAX_S / 1.5], [yy], marker=m, color="k", ms=4.6, ls="none", clip_on=False)
                ax.annotate("", xy=(LAG_MAX_S * 2.0, yy), xytext=(LAG_MAX_S / 1.25, yy), arrowprops=dict(arrowstyle="-|>", color="k", lw=0.9, mutation_scale=7), annotation_clip=False)
                ax.text(LAG_MAX_S * 2.3, yy, f"{v / 3600:.0f} h", ha="left", va="center", fontsize=8)
        group[t] = (-top, -(y + strip_h))
        ax.plot([LAG_MIN_S, LAG_MAX_S], [-(y + strip_h / 2)] * 2, color=fs.GUIDE, lw=0.4, zorder=0)
        y += strip_h + gap
    ax.set_xscale("log")
    ax.set_xlim(LAG_MIN_S, LAG_MAX_S)
    ax.set_ylim(-(y - gap), 0)
    ax.set_xticks([10, 60, 600, 3600, 21600], ["10 s", "1 min", "10 min", "1 h", "6 h"])
    ax.minorticks_off()
    ax.set_yticks(ytick, ylab)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xlabel("lag τ")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", length=2)
    for t, (top, bot) in group.items():
        shift = lambda pt: ax.get_yaxis_transform() + ScaledTranslation(-pt / 72, 0, fig.dpi_scale_trans)  # offsets in points: the row names ("returned") set the distance
        ax.plot([0, 0], [top - 0.05, bot + strip_h + 0.05], transform=shift(50), color=palette.TERRAIN[SHORT[t]], lw=3, solid_capstyle="butt", clip_on=False)
        ax.text(0, (top + bot + strip_h) / 2, t.replace(" ", "\n"), transform=shift(55), rotation=90, ha="right", va="center", fontsize=8, linespacing=0.95)
    cax = ax.inset_axes([0.07, 1.09, 0.55, 0.035])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(*ALPHA_RANGE), cmap=cmap), cax=cax, orientation="horizontal", extend="min", ticks=[0, 0.5, 1])
    cb.ax.set_xticklabels(["0", "1/2", "1"])
    cb.ax.tick_params(length=2, labelsize=7.5, pad=1)
    cb.outline.set_linewidth(0.3)
    cb.ax.axvline(HALF, color="k", lw=1.1)
    cax.text(-0.04, 0.5, "α*", transform=cax.transAxes, ha="right", va="center", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=palette.TERM["inside breaks"], hatch="////", lw=0, label="inside breaks"),
               plt.Line2D([], [], color="k", lw=1.1, label="α* falls to 1/2")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.66, 1.0), bbox_transform=ax.transAxes, ncol=1, frameon=False, fontsize=7.5, handlelength=1.2, labelspacing=0.3)
    mk = [plt.Line2D([], [], marker=m, color="k", ls="none", ms=4.6, label=lab) for m, lab in MARK.values()]
    fig.legend(handles=mk, loc="upper center", bbox_to_anchor=(0.5, -0.17), bbox_transform=ax.transAxes, ncol=1, frameon=False, fontsize=7.5, handletextpad=0.3, labelspacing=0.3)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"regime_map.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    R = build()
    draw(R)
    for k, r in R["rows"].items():
        print(k, r["last_lag_s"], "half edge", r["half_edge_s"])
    for t, x in R["crossovers"].items():
        print(t, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in x.items()})


if __name__ == "__main__":
    main()
