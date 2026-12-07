"""Comparison figures of the lowland report: populations (plain, hill, coast, Alps, Pyrenees), regions, and the wind.

Reads the JSONs the per-part aggregators already wrote (no pass over the caches):
- decomposition/out/<mode>/<subset>/decomposition.json: alpha*(tau) of the flight and of the route, H of the flight;
- durations/out/<mode>/<subset>/durations.json: Kaplan-Meier survival of search, climb, glide, break and their medians;
- group/out/<mode>/<subset>/alpha.json: the gap alpha*_G - alpha*_A (plain, hill, Alps, Pyrenees);
- model/out/<mode>/<subset>/autocorr.json: pooled C(u) of the route at 3, 10, 20 km (JSON only: it mixes route lengths);
- lowland/out/cohort_memory/cohort_memory.json: C(u) in cohorts of fixed route length;
- lowland/out/wind/full/alignment.json: alignment of the glides with the wind in the air frame against |W|, and its null.
Coast enters only the flight object (its HMM labels have no meaning on ridge soaring: plan.md).

    common/memguard.sh 2 uv run python -m analyses.motion.lowland.compare     # out/compare/*.pdf|png + compare.json
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyses.motion import figstyle as fs

HERE = Path(__file__).parent
MOTION = HERE.parent
OUT = HERE / "out" / "compare"
FOLDER = {"plain": "lowland/plain", "hill": "lowland/hill", "coast": "lowland/coast", "Alps": "mountain/alps", "Pyrenees": "mountain/pyrenees"}
REGIONS = {"Normandy": "lowland/plain_Normandy", "Paris basin": "lowland/plain_Paris basin", "Champagne-Yonne": "lowland/plain_Champagne-Yonne",
           "Centre-West": "lowland/plain_Centre-West", "South-West": "lowland/plain_South-West",
           "East (hill)": "lowland/hill_East", "Massif Central (hill)": "lowland/hill_Massif Central"}
COLOUR = {"plain": "#8fd18f", "hill": "#1b6b3a", "coast": "#c2a35a", "Alps": "#9a9a9a", "Pyrenees": "#4d4d4d"}  # lowland/counts.py, run_wind.py; no blue, no orange
REGION_STYLE = {"Normandy": "-", "Paris basin": "--", "Champagne-Yonne": ":", "Centre-West": "-.", "South-West": (0, (5, 1, 1, 1, 1, 1)),
                "East (hill)": "-", "Massif Central (hill)": "--"}
LABELLED = ("plain", "hill", "Alps", "Pyrenees")  # the populations with phases (coast: flight only)
PHASES = ("search", "climb", "glide", "break")
QUOTE_KM = (3, 10, 20)
BAND_ALPHA = 0.25
COHORT = "40-80"  # km; why: the length class held by all four populations with the most flights in the lowland


def load(part, folder, name):
    return json.loads((MOTION / part / "out" / folder / name).read_text())


def alpha_series(d, obj):
    """tau (s), alpha*, band of the chain of decomposition.json for the object `obj`."""
    a = d["chain"]["alpha"][obj]
    n = len(a["value"])
    return np.array(d["chain"]["lags"][:n], float), np.array(a["value"]), np.array(a["band"])


def band_plot(ax, x, y, band, colour, label, ls="-"):
    ax.fill_between(x, band[0], band[1], color=colour, alpha=BAND_ALPHA, lw=0)
    ax.plot(x, y, color=colour, lw=fs.LW, ls=ls, label=label)


def at_lag(u, c, band, q):
    """C at the lag of the grid closest to q (m) in log, with its band, or None beyond the grid."""
    u = np.asarray(u)
    if q > u[-1]:
        return None
    k = int(np.argmin(np.abs(np.log(u / q))))
    return {"u_m": float(u[k]), "value": float(c[k]), "band": [float(band[0][k]), float(band[1][k])]}


def summary():
    """The numbers the report quotes, per population and region."""
    s = {"populations": {}, "regions": {}}
    for pop, f in FOLDER.items():
        d = load("decomposition", f, "decomposition.json")
        e = {"flights": d["counts"]["flights"], "pilots": d["counts"]["pilots"], "H_flight": d["window"]["H"]["flight"]}
        if pop in LABELLED:
            e["H_route"] = d["window"]["H"]["route"]
            du = load("durations", f, "durations.json")["phases"]
            e["median_s"] = {p: du[p]["km"]["median"] for p in PHASES}
            r = load("model", f, "autocorr.json")["route"]
            e["C_pooled"] = {str(q): at_lag(r["u_m"], r["C"]["route"]["value"], r["C"]["route"]["band"], q * 1e3) for q in QUOTE_KM}
            g = load("group", f, "alpha.json")["gap"]["G-A"]
            e["gap_G_A"] = {"peak": g["peak"], "at": g["at"]}
        s["populations"][pop] = e
    for reg, f in REGIONS.items():
        d = load("decomposition", f, "decomposition.json")
        du = load("durations", f, "durations.json")["phases"]
        s["regions"][reg] = {"flights": d["counts"]["flights"], "H_flight": d["window"]["H"]["flight"], "H_route": d["window"]["H"]["route"],
                             "median_s": {p: du[p]["km"]["median"] for p in PHASES}}
    co = json.loads((HERE / "out" / "cohort_memory" / "cohort_memory.json").read_text())["populations"]
    s["cohorts"] = {pop.capitalize() if pop in ("alps", "pyrenees") else pop: {k: {"flights": c["flights"], "at": c["at"], "beta": c["power"],
                    "ell_m": c["exp"]["ell_m"], "better": c["better"]} for k, c in cl.items()} for pop, cl in co.items()}
    w = json.loads((HERE / "out" / "wind" / "full" / "alignment.json").read_text())
    s["wind_glide_air"] = {"curves": w["curves_glide_air"], "difference": w["difference_glide_air"]["lowland-mountain"]}
    return s


def figure_alpha(out):
    """(a) alpha*(tau) of the flight per population, (b) of the route (labelled populations), (c) of the flight per region."""
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.3), sharey=True)
    for pop, f in FOLDER.items():
        d = load("decomposition", f, "decomposition.json")
        t, a, b = alpha_series(d, "flight")
        band_plot(axes[0], t, a, b, COLOUR[pop], f"{pop} (H {d['window']['H']['flight']['value']:.2f})")
        if pop in LABELLED:
            t, a, b = alpha_series(d, "route")
            band_plot(axes[1], t, a, b, COLOUR[pop], pop)
    for reg, f in REGIONS.items():
        d = load("decomposition", f, "decomposition.json")
        t, a, b = alpha_series(d, "flight")
        band_plot(axes[2], t, a, b, COLOUR["hill" if "hill" in reg else "plain"], reg, REGION_STYLE[reg])
    for ax, title in zip(axes, ("flight, populations", "route, populations", "flight, regions")):
        ax.set_xscale("log")
        ax.axhline(0.5, color=fs.GUIDE, lw=0.6)
        ax.axhline(1.0, color=fs.GUIDE, lw=0.6)
        ax.set_xlabel(r"$\tau$ (s)")
        ax.set_title(title)
        ax.legend(fontsize=5.5, frameon=False, loc="lower left")
    axes[0].set_ylabel(r"$\alpha^*(\tau)$")
    axes[0].set_ylim(0.15, 1.05)
    for ax, s in zip(axes, "abc"):
        fs.letter(ax, s)
    save(fig, out, "compare_alpha")


def figure_durations(out):
    """Kaplan-Meier survival of the four phases, labelled populations."""
    fig, axes = plt.subplots(1, 4, figsize=(fs.TEXT_WIDTH_IN, 2.0), sharey=True)
    for pop in LABELLED:
        du = load("durations", FOLDER[pop], "durations.json")["phases"]
        for ax, p in zip(axes, PHASES):
            c = du[p]["curve"]
            ax.plot(c["x"], c["survival"], color=COLOUR[pop], lw=fs.LW, label=f"{pop} ({du[p]['km']['median']['value']:.0f} s)")
    for ax, p in zip(axes, PHASES):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1.1)
        ax.set_title(p)
        ax.set_xlabel("duration (s)")
        ax.legend(fontsize=5, frameon=False, loc="lower left", title="median", title_fontsize=5)
    axes[0].set_ylabel("survival")
    for ax, s in zip(axes, "abcd"):
        fs.letter(ax, s)
    save(fig, out, "compare_durations")


def figure_memory_group_wind(out):
    """(a) C(u) of the route in the cohort of route length COHORT km (the same cohort for all: the pooled C mixes lengths), (b) gap alpha*_G - alpha*_A, (c) alignment of the glides with the wind (air frame) against |W|."""
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.3))
    cohorts = json.loads((HERE / "out" / "cohort_memory" / "cohort_memory.json").read_text())["populations"]
    for pop in LABELLED:
        c = cohorts[pop.lower()][COHORT]
        band_plot(axes[0], np.array(c["u_m"]) / 1e3, np.array(c["C"]), np.array(c["band"]), COLOUR[pop], f"{pop} ({c['flights']})")
        g = load("group", FOLDER[pop], "alpha.json")["gap"]["G-A"]
        band_plot(axes[1], np.array(g["lags"], float), np.array(g["gap"]["value"]), np.array(g["gap"]["band"]), COLOUR[pop], pop)
    w = json.loads((HERE / "out" / "wind" / "full" / "alignment.json").read_text())
    bins = w["definitions"]["bins"]
    x = np.arange(len(bins))
    for i, pop in enumerate(LABELLED):
        rows = w["curves_glide_air"][pop]
        dx = (i - 1.5) * 0.08
        axes[2].errorbar(x + dx, [r["mean"] for r in rows], yerr=[[r["mean"] - r["lo"] for r in rows], [r["hi"] - r["mean"] for r in rows]],
                         color=COLOUR[pop], lw=fs.LW, marker="o", ms=2.5, capsize=0, label=pop)
        nul = w["null_glide_air"][pop]
        axes[2].plot(x + dx, [r["mean"] for r in nul], color=COLOUR[pop], lw=0.7, ls=":")
    axes[0].set(xscale="log", yscale="log", xlabel="u (km)", ylabel="C(u)", title=f"route, L {COHORT} km", ylim=(0.05, 1), xlim=(0.1, 50))
    axes[1].set(xscale="log", xlabel=r"$\tau$ (s)", ylabel=r"$\alpha^*_G - \alpha^*_A$", title="group gap")
    axes[1].axhline(0, color=fs.GUIDE, lw=0.6)
    axes[2].set(xticks=x, xlabel="|W| (m/s)", ylabel=r"$\langle\cos(\theta_{glide} - \theta_W)\rangle$", title="glides and wind")
    axes[2].set_xticklabels(bins)
    axes[2].axhline(0, color=fs.GUIDE, lw=0.6)
    for ax, s in zip(axes, "abc"):
        ax.legend(fontsize=5.5, frameon=False)
        fs.letter(ax, s)
    save(fig, out, "compare_memory_group_wind")


def save(fig, out, name):
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def main():
    fs.apply()
    s = summary()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "compare.json").write_text(json.dumps(s, indent=1))
    figure_alpha(OUT)
    figure_durations(OUT)
    figure_memory_group_wind(OUT)
    for pop, e in s["populations"].items():
        print(pop, e["flights"], "H", round(e["H_flight"]["value"], 3), {p: round(m["value"]) for p, m in e.get("median_s", {}).items()})
    print(OUT)


if __name__ == "__main__":
    main()
