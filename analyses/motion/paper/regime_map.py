"""Fig. R of the motion paper: regime map, lag x (terrain, opening class), coloured by the measured regime of the flight MSD, with the crossover scales marked.

Per lag of a row, from alpha*(tau) of the flight (relief80dep_opening.json, alpha[<terrain>/<class>].alpha_series.flight, flights cut at the departure, each row up to its last
supported lag, i.e. the last lag that keeps 100 flights):
  inside breaks   the "breaks" term of -ln alpha* is the largest of its three terms (relief80dep_summary.json, terms.dominant of the terrain), only below BREAKS_MAX_S
  ballistic       alpha* >= 0.9
  transient       0.5 < alpha* < 0.9
  bounded         alpha* <= 0.5   (below 1/2: the course bounds the spread, a flight that comes home)
Crossover scales (one set per terrain; marked in the strip under its two rows), all from the dep summary / rates:
  cycle      one clock cycle, 3600 s / rate_glide
  ell/v      memory length of the pooled terrain (regime.ell_m) over the clock speed; only where the tail of C(u) is better fitted by an exponential (tail_better == "exp")
  spacing    turn-back spacing of the open flights, (100 km / turn-backs per 100 km after departure) over the clock speed; off the lag axis it is only listed
  flight     mean flight duration of the terrain (clock time_h)
Output: out/regime_map.json (boundaries per row, crossovers) and figures/regime_map.pdf / png.

    common/memguard.sh 1 uv run python -m analyses.motion.paper.regime_map
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from analyses.motion import figstyle as fs
from common import palette

HERE = Path(__file__).parent
OPENING = HERE / "out" / "relief80dep_opening.json"
SUMMARY = HERE / "out" / "relief80dep_summary.json"
OUT = HERE / "out" / "regime_map.json"
FIGURES = HERE / "figures"
TERRAINS = ("lowland", "low mountains", "high mountains")
SHORT = {"lowland": "lowland", "low mountains": "low", "high mountains": "high"}
CLASSES = ("open", "returned")
BREAKS_MAX_S = 60  # s; the breaks term can only dominate below this lag
BALLISTIC, HALF = 0.9, 0.5
LAG_MIN_S, LAG_MAX_S = 10, 21600  # the lag axis: 10 s to 6 h
REGIMES = ("breaks", "ballistic", "transient", "bounded")
# breaks: hatched (a different mechanism, not a level); the three regimes in one sequential ramp, dark = straight, light = bounded (colour-blind safe: it is lightness)
COLOR = {"ballistic": "#08519c", "transient": "#6baed6", "bounded": "#deebf7"}
LABEL = {"breaks": "inside breaks", "ballistic": r"near-ballistic $\alpha^*\geq0.9$", "transient": r"transient $0.5<\alpha^*<0.9$", "bounded": r"below diffusion $\alpha^*\leq0.5$"}
MARK = {"cycle": ("o", "one clock cycle"), "ell_v": ("D", r"memory length / speed"), "spacing": ("^", "turn-back spacing / speed"), "flight": ("s", "flight duration")}


# ---------------------------------------------------------------------------------------------------------------- regimes
def classify(v):
    """Regime of an alpha* value: ballistic (>= 0.9), transient (> 1/2), bounded; None if alpha* is missing."""
    if v is None or not np.isfinite(v):
        return None
    return "ballistic" if v >= BALLISTIC else ("transient" if v > HALF else "bounded")


def breaks_until(lags, dominant, max_s=BREAKS_MAX_S):
    """Last lag (s) at which the breaks term dominates, among the lags <= max_s (None if it never does)."""
    hit = [l for l, d in zip(lags, dominant) if d == "breaks" and l <= max_s]
    return max(hit) if hit else None


def row_regimes(lags, values, until):
    """Regime label of each lag of a row: 'breaks' up to the lag `until`, else classify(alpha*)."""
    return ["breaks" if (until is not None and l <= until) else classify(v) for l, v in zip(lags, values)]


def first_lag(lags, test):
    """First lag of the list for which test(i) holds (None if none)."""
    for i, l in enumerate(lags):
        if test(i):
            return l
    return None


def boundaries(lags, value, lo, hi, until):
    """Lags where a row leaves the ballistic regime (alpha* < 0.9) and where it falls to 1/2 or below, after the breaks lags. Each is the first lag of the value, with the
    first lag of the upper band (earliest it is certain: even the high end has crossed) and of the lower band (earliest it is possible)."""
    def v(i):
        return value[i] if value[i] is not None else np.nan

    def after(i):
        return until is None or lags[i] > until

    out = {}
    for name, thr, test in (("leaves_ballistic", BALLISTIC, lambda x: x < BALLISTIC), ("crosses_half", HALF, lambda x: x <= HALF)):
        out[name] = {"value": first_lag(lags, lambda i: after(i) and test(v(i))),
                     "band": [first_lag(lags, lambda i: after(i) and test(lo[i] if lo[i] is not None else np.nan)),
                              first_lag(lags, lambda i: after(i) and test(hi[i] if hi[i] is not None else np.nan))]}
    return out


# ---------------------------------------------------------------------------------------------------------------- data
def crossovers(S, O):
    """{terrain: {cycle_s, ell_v_s, spacing_s, spacing_km, flight_s, ...}} from the dep summary S and the dep opening O."""
    out = {}
    for t in TERRAINS:
        k = S["terrains"][SHORT[t]]
        q = k["clock"]["quantities"]
        speed = q["speed"]["value"]
        rate = O["rate_per_100km"][f"{t}/open"]["per_100km"]
        spacing_km = 100.0 / rate
        exp = k["memory"]["tail_better"] == "exp"
        ell = k["memory"]["regime"]["ell_m"]
        out[t] = {"speed_ms": speed, "cycle_s": 3600.0 / q["rate_glide"]["value"], "ell_m": ell, "ell_exponential": bool(exp), "ell_v_s": ell / speed if exp else None,
                  "spacing_km": spacing_km, "spacing_s": spacing_km * 1e3 / speed, "flight_s": q["time_h"]["value"] * 3600.0}
    return out


def rows(S, O):
    """{terrain/class: {lags, value, band, regime, flights_at_lag, boundaries}} and the breaks limit per terrain."""
    out, until = {}, {}
    for t in TERRAINS:
        a = S["terrains"][SHORT[t]]["alpha"]["lags"]
        until[t] = breaks_until(a, S["terrains"][SHORT[t]]["terms"]["dominant"])
        for c in CLASSES:
            cell = O["alpha"][f"{t}/{c}"]
            lags, s = cell["lags"], cell["alpha_series"]["flight"]
            n = len(s["value"])
            assert n == len(lags), (t, c, n, len(lags))
            lo, hi = s["band"]
            out[f"{t}/{c}"] = {"lags": lags, "value": s["value"], "band": [lo, hi], "flights_at_lag": cell["flights_at_lag"], "regime": row_regimes(lags, s["value"], until[t]),
                               "boundaries": boundaries(lags, s["value"], lo, hi, until[t]), "last_lag_s": lags[-1]}
    return out, until


def build():
    S, O = json.loads(SUMMARY.read_text()), json.loads(OPENING.read_text())
    r, until = rows(S, O)
    res = {"breaks_until_s": until, "rows": r, "crossovers": crossovers(S, O),
           "rules": {"ballistic": f"alpha* >= {BALLISTIC}", "bounded": f"alpha* <= {HALF}", "breaks_max_s": BREAKS_MAX_S, "support": "last lag with >= 100 flights (the chain of the decomposition)"}}
    OUT.write_text(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------------------------------------------------------- figure
def edges(lags):
    """Cell edges on the log lag axis: geometric midpoints, the first at the first lag, the last at the last lag (the last supported)."""
    l = np.asarray(lags, float)
    mid = np.sqrt(l[:-1] * l[1:])
    return np.r_[l[0], mid, l[-1]]


def draw(R):
    fs.apply(7)
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    row_h, strip_h, gap = 1.0, 0.7, 0.25
    y, ytick, ylab, group = 0.0, [], [], {}
    for t in TERRAINS:
        top = y
        for c in CLASSES:
            row = R["rows"][f"{t}/{c}"]
            e = edges(row["lags"])
            for i, reg in enumerate(row["regime"]):
                if reg is None:
                    continue
                x0, x1 = max(e[i], LAG_MIN_S), min(e[i + 1], LAG_MAX_S)
                if x1 <= x0:
                    continue
                if reg == "breaks":
                    ax.add_patch(plt.Rectangle((x0, -(y + row_h)), x1 - x0, row_h, facecolor="white", edgecolor=palette.TERM["inside breaks"], hatch="////", lw=0))
                else:
                    ax.add_patch(plt.Rectangle((x0, -(y + row_h)), x1 - x0, row_h, facecolor=COLOR[reg], edgecolor="none", lw=0))
            ytick.append(-(y + row_h / 2))
            ylab.append(c)
            y += row_h
        # strip with the crossovers of the terrain
        xo = R["crossovers"][t]
        for key, (m, _) in MARK.items():
            v = xo[{"cycle": "cycle_s", "ell_v": "ell_v_s", "spacing": "spacing_s", "flight": "flight_s"}[key]]
            if v is not None and LAG_MIN_S <= v <= LAG_MAX_S:
                ax.plot([v], [-(y + strip_h / 2)], marker=m, color="k", ms=3.6, ls="none", clip_on=False)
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
    ax.set_xlabel(r"lag $\tau$")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", length=2)
    for t, (top, bot) in group.items():
        ax.plot([-0.215] * 2, [top - 0.05, bot + strip_h + 0.05], transform=ax.get_yaxis_transform(), color=palette.TERRAIN[SHORT[t]], lw=3, solid_capstyle="butt", clip_on=False)
        ax.text(-0.235, (top + bot + strip_h) / 2, t, transform=ax.get_yaxis_transform(), rotation=90, ha="right", va="center", fontsize=7)
    reg = [Patch(facecolor=COLOR["ballistic"], label=LABEL["ballistic"]), Patch(facecolor=COLOR["transient"], label=LABEL["transient"]),
           Patch(facecolor=COLOR["bounded"], label=LABEL["bounded"]), Patch(facecolor="white", edgecolor=palette.TERM["inside breaks"], hatch="////", lw=0, label=LABEL["breaks"])]
    mk = [plt.Line2D([], [], marker=m, color="k", ls="none", ms=3.6, label=lab) for m, lab in MARK.values()]
    fig.legend(handles=reg, loc="lower center", bbox_to_anchor=(0.5, 1.0), bbox_transform=ax.transAxes, ncol=2, frameon=False, fontsize=6.3, handlelength=1.2, columnspacing=1.0, labelspacing=0.3)
    fig.legend(handles=mk, loc="upper center", bbox_to_anchor=(0.5, -0.17), bbox_transform=ax.transAxes, ncol=2, frameon=False, fontsize=6.3, handletextpad=0.3, columnspacing=1.0, labelspacing=0.3)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"regime_map.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    R = build()
    draw(R)
    for k, r in R["rows"].items():
        print(k, r["last_lag_s"], {n: b["value"] for n, b in r["boundaries"].items()})
    for t, x in R["crossovers"].items():
        print(t, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in x.items()})


if __name__ == "__main__":
    main()
