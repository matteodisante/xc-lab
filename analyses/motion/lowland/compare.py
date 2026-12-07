"""Comparison figures of the lowland report: populations (plain, hill, coast, Alps, Pyrenees), regions, and the wind.

Reads the JSONs the per-part aggregators already wrote (no pass over the caches):
- decomposition/out/<mode>/<subset>/decomposition.json: alpha*(tau) of the flight and of the route, H of the flight;
- durations/out/<mode>/<subset>/durations.json: Kaplan-Meier survival of search, climb, glide, break and their medians;
- group/out/<mode>/<subset>/alpha.json: the gap alpha*_G - alpha*_A (plain, hill, Alps, Pyrenees);
- model/out/<mode>/<subset>/autocorr.json: pooled C(u) of the route at 3, 10, 20 km (JSON only: it mixes route lengths);
- lowland/out/cohort_memory/cohort_memory.json: C(u) in cohorts of fixed route length;
- lowland/out/wind/full/alignment.json: alignment of the glides with the wind in the air frame against |W|, and its null.
Coast enters only the flight object (its HMM labels have no meaning on ridge soaring: plan.md).

Figures: compare_alpha, compare_durations, compare_clock (absolute split of -ln alpha*_flight + factorization error), compare_split (the four terms as shares, per population), compare_memory, compare_wind, compare_model, compare_group; the pdf of each is
also copied to report/figures/, with the figures the other scripts of the folder made for the reports (COPIES).

    common/memguard.sh 2 uv run python -m analyses.motion.lowland.compare     # out/compare/*.pdf|png + compare.json
"""

import json
import re
import shutil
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
CLASSES = ("20-40", "40-80", "80-160", "160-320")  # route-length classes (km) of cohort_memory.py
PHASE_TITLE = {"break": "slow phase"}  # the reports call search + climb the slow phase
REPORT = HERE / "report" / "figures"  # committed copies of the figures the reports use
DURATIONS_MACROS = MOTION / "story" / "generated" / "durations_macros.tex"
SHARES = (("topology_share", "#E69F00", "topology", "-"), ("dynamics_share", "#009E73", "intermittency", "-"),
          ("gap_share", "#000000", "factorization error", "--"), ("breaks_share", "#777777", "inside slow phases", "-"))  # colours of decomposition/figures.py
SHARE_LAGS = (30, 1000, 10000)  # s; the lags the reports quote the shares at: slow phases, minutes, hours
SPLIT_POPS = ("plain", "hill", "Alps")  # the panels of compare_split: the two lowland populations and the mountain reference
SPLIT_LAGS = (1000, 10000)  # s; the lags the reports quote the absolute split at: the minutes where the clock weighs most, and hours
COPIES = ("out/cohort_memory/cohort_memory.pdf", "out/wind/full/agreement.pdf", "out/wind/full/alignment.pdf", "out/terrain/map_regions.pdf")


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


def duration_x0():
    """The threshold x0 (s) of the duration fits the story quotes: \\duXZero of story/generated/durations_macros.tex, as a key of `fits`."""
    return re.search(r"\\newcommand\{\\duXZero\}\{(\d+)\}", DURATIONS_MACROS.read_text()).group(1)


def at_lag_value(lags, y, q):
    """(lag, value) of the series y on `lags` at the lag closest to q in log, or None when q is beyond the last lag by more than a grid step."""
    lags = np.asarray(lags, float)
    k = int(np.argmin(np.abs(np.log(lags / q))))
    return None if abs(np.log(lags[k] / q)) > 0.25 else {"lag": float(lags[k]), "value": float(y[k])}


def model_error(d, a, form):
    """(model - data) / data of alpha*(tau) of route + clock: data = chain alpha of route_clock at the lags of decomposition.json, model =
    asymptotic.json semi, positive variant, tail `form`, interpolated in log lag on the data lags. Returns max |error| and its lag (s)."""
    t, data, _ = alpha_series(d, "route_clock")
    lags = np.array(a["semi"]["lags"], float)
    model = np.interp(np.log(t), np.log(lags), a["semi"]["variants"]["positive"]["forms"][form]["alpha"]["value"])
    err = np.abs((model - data) / data)
    k = int(np.argmax(err))
    return {"max_abs": float(err[k]), "lag": float(t[k])}


def clock_numbers(d):
    """Factorization (max over lags of |product - route_clock| / route_clock) and the minimum of alpha* of the clock."""
    c = d["clock"]
    prod, rc, h = np.array(c["product"]["value"]), np.array(c["route_clock"]["value"]), np.array(c["h"]["value"])
    t = np.array(d["chain"]["lags"][:len(h)], float)
    k = int(np.argmin(h))
    return {"prod_err_max": float(np.max(np.abs(prod - rc) / rc)), "clock_min": {"lag": float(t[k]), "value": float(h[k])}}


def terms_series(d, k):
    """tau (s), value, band of the term k of the split of -ln alpha*_flight (decomposition.json `terms`: flight, topology = -ln alpha*_route,
    dynamics = -ln alpha*_clock, composition = factorization error, breaks = inside the slow phases)."""
    t = d["terms"][k]
    n = len(t["value"])
    return np.array(d["chain"]["lags"][:n], float), np.array(t["value"]), np.array(t["band"])


def split_numbers(d):
    """-ln alpha* of the flight, of the route (topology) and of the clock (intermittency) at the lags SPLIT_LAGS (s), absolute, not shares."""
    out = {}
    for q in SPLIT_LAGS:
        e = {}
        for k in ("flight", "topology", "dynamics"):
            t, v, _ = terms_series(d, k)
            e[k] = at_lag_value(t, v, q)
        out[str(q)] = e
    return out


def share_numbers(d):
    """The four terms of the split as shares of -ln alpha*_flight (they sum to 1) at SHARE_LAGS, and the largest factorization-error share."""
    out = {}
    for q in SHARE_LAGS:
        out[str(q)] = {k: at_lag_value(*terms_share(d, k)[:2], q) for k, *_ in SHARES}
    t, v, _ = terms_share(d, "gap_share")
    j = int(np.argmax(np.abs(v)))
    out["gap_max"] = {"lag": float(t[j]), "value": float(v[j])}
    return out


def terms_share(d, k):
    """tau (s), value, band of the share k (topology_share, dynamics_share, gap_share, breaks_share) of decomposition.json."""
    t = d[k]
    n = len(t["value"])
    return np.array(d["chain"]["lags"][:n], float), np.array(t["value"]), np.array(t["band"])


def group_C(f):
    """C(u) of the route of the solo (S), alone-in-a-group (A) and group (G) pieces at QUOTE_KM, with bands (None beyond the last lag)."""
    pop = load("group", f, "memory.json")["population"]
    return {k: {str(q): at_lag(pop[k]["u_m"], pop[k]["C"]["value"], pop[k]["C"]["band"], q * 1e3) for q in QUOTE_KM} for k in "SAG"}


def summary():
    """The numbers the report quotes, per population and region."""
    s = {"populations": {}, "regions": {}}
    x0 = duration_x0()
    s["durations_x0"] = x0
    for pop, f in FOLDER.items():
        d = load("decomposition", f, "decomposition.json")
        e = {"flights": d["counts"]["flights"], "pilots": d["counts"]["pilots"], "H_flight": d["window"]["H"]["flight"]}
        if pop == "coast":
            t, a, _ = alpha_series(d, "flight")
            k = int(np.argmin(a))
            e["alpha_flight_min"] = {"lag": float(t[k]), "value": float(a[k])}
            e["alpha_flight_300"] = at_lag_value(t, a, 300.0)
        if pop in LABELLED:
            e["H_route"] = d["window"]["H"]["route"]
            du = load("durations", f, "durations.json")["phases"]
            e["median_s"] = {p: du[p]["km"]["median"] for p in PHASES}
            e["law"] = {p: du[p]["fits"][x0]["best_tail"] for p in PHASES}
            r = load("model", f, "autocorr.json")["route"]
            e["C_pooled"] = {str(q): at_lag(r["u_m"], r["C"]["route"]["value"], r["C"]["route"]["band"], q * 1e3) for q in QUOTE_KM}
            g = load("group", f, "alpha.json")["gap"]["G-A"]
            e["gap_G_A"] = {"peak": g["peak"], "at": g["at"]}
            e["clock"] = clock_numbers(d)
            e["split"] = split_numbers(d)
            e["shares"] = share_numbers(d)
            e["other_clock_max_abs"] = float(np.max(np.abs(load("model", f, "other_clock.json")["alpha_diff"]["value"])))
            a = load("model", f, "asymptotic.json")
            e["asymptote"] = {"power": a["semi"]["asymptote"]["power"], "beta": a["semi"]["asymptote"]["beta"],
                              "error_power": model_error(d, a, "power"), "error_exp": model_error(d, a, "exp")}
            e["group_C"] = group_C(f)
            gm = load("group", f, "model.json")["at"]["1000"]
            e["gap_1000"] = {"model": gm["model_gap"], "data": gm["data_gap"]}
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
        ax.set_title(PHASE_TITLE.get(p, p))
        ax.set_xlabel("duration (s)")
        ax.legend(fontsize=5, frameon=False, loc="lower left", title="median", title_fontsize=5)
    axes[0].set_ylabel("survival")
    for ax, s in zip(axes, "abcd"):
        fs.letter(ax, s)
    save(fig, out, "compare_durations")


def offsets(n, step=0.12):
    """Horizontal offsets of n series drawn side by side around one category."""
    return (np.arange(n) - (n - 1) / 2) * step


def figure_clock(out):
    """Split of -ln alpha*_flight in absolute terms (not shares: over the plain the total is small, shares would magnify it):
    (a) topology -ln alpha*_route, (b) intermittency -ln alpha*_clock, each with -ln alpha*_flight dotted;
    (c) relative error of the factorization alpha*(route + clock) = alpha*(route) alpha*(clock)."""
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.3))
    for pop in LABELLED:
        d = load("decomposition", FOLDER[pop], "decomposition.json")
        tf, vf, _ = terms_series(d, "flight")
        for ax, k in zip(axes[:2], ("topology", "dynamics")):
            t, v, b = terms_series(d, k)
            band_plot(ax, t, v, b, COLOUR[pop], pop)
            ax.plot(tf, vf, color=COLOUR[pop], lw=0.7, ls=":")
        c = d["clock"]
        rc = np.array(c["route_clock"]["value"])
        t = np.array(d["chain"]["lags"][:len(rc)], float)
        diff = c["product_minus_route_clock"]
        band_plot(axes[2], t, 100 * np.array(diff["value"]) / rc, 100 * np.array(diff["band"]) / rc, COLOUR[pop], pop)
    for ax, title in zip(axes[:2], ("topology (route)", "intermittency (clock)")):
        ax.set(xscale="log", yscale="log", ylim=(3e-3, 1.0), xlabel=r"$\tau$ (s)", title=title)
    axes[1].sharey(axes[0])
    axes[0].set_ylabel(r"$-\ln\alpha^*(\tau)$")
    axes[2].axhline(0, color=fs.GUIDE, lw=0.6)
    axes[2].set(xscale="log", xlabel=r"$\tau$ (s)", ylabel="factorization error (%)", title="product against route + clock")
    axes[0].legend(fontsize=5.5, frameon=False, loc="upper left")
    for ax, s in zip(axes, "abc"):
        fs.letter(ax, s)
    save(fig, out, "compare_clock")


def figure_split(out):
    """The four terms of the split of -ln alpha*_flight, each over -ln alpha*_flight (they sum to 1), one panel per population of SPLIT_POPS:
    the lowland twin of panel (b) of decomposition_alpha in the mountain report."""
    fig, axes = plt.subplots(1, len(SPLIT_POPS), figsize=(fs.TEXT_WIDTH_IN, 2.3), sharey=True)
    for ax, pop, s in zip(axes, SPLIT_POPS, "abc"):
        d = load("decomposition", FOLDER[pop], "decomposition.json")
        for k, colour, label, ls in SHARES:
            t, v, b = terms_share(d, k)
            band_plot(ax, t, v, b, colour, label, ls)
        ax.axhline(0.0, color=fs.GUIDE, lw=0.6)
        ax.axhline(1.0, color=fs.GUIDE, lw=0.6)
        ax.set(xscale="log", xlabel=r"$\tau$ (s)", title=pop, ylim=(-0.15, 1.15))
        fs.letter(ax, s)
    axes[0].set_ylabel(r"term / $(-\ln\alpha^*_{\rm flight})$")
    axes[0].legend(fontsize=5.5, frameon=False, loc="upper right")
    save(fig, out, "compare_split")


def figure_memory(out):
    """(a) C(u) of the cohort of COHORT km, (b) C at 10 km against the route-length class, (c) the power exponent beta against the class."""
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.3))
    cohorts = json.loads((HERE / "out" / "cohort_memory" / "cohort_memory.json").read_text())["populations"]
    for pop in LABELLED:
        c = cohorts[pop.lower()][COHORT]
        band_plot(axes[0], np.array(c["u_m"]) / 1e3, np.array(c["C"]), np.array(c["band"]), COLOUR[pop], f"{pop} ({c['flights']})")
    x = np.arange(len(CLASSES))
    for dx, pop in zip(offsets(len(LABELLED)), LABELLED):
        cl = cohorts[pop.lower()]
        k = [i for i, c in enumerate(CLASSES) if c in cl]
        row = [cl[CLASSES[i]] for i in k]
        v = np.array([r["at"]["10"]["value"] for r in row])
        lo = np.array([r["at"]["10"]["band"][0] for r in row])
        hi = np.array([r["at"]["10"]["band"][1] for r in row])
        axes[1].errorbar(x[k] + dx, v, yerr=[v - lo, hi - v], color=COLOUR[pop], lw=fs.LW, marker="o", ms=2.5, capsize=1.5, label=pop)
        b = np.array([r["power"]["beta"] for r in row])
        blo = np.array([r["power"]["band"][0] for r in row])
        bhi = np.array([r["power"]["band"][1] for r in row])
        axes[2].errorbar(x[k] + dx, b, yerr=[b - blo, bhi - b], color=COLOUR[pop], lw=fs.LW, marker="o", ms=2.5, capsize=1.5, label=pop)
    axes[0].set(xscale="log", yscale="log", xlabel="u (km)", ylabel="C(u)", title=f"route, L {COHORT} km", ylim=(0.05, 1), xlim=(0.1, 50))
    axes[1].set(xticks=x, xticklabels=CLASSES, xlabel="route length L (km)", ylabel="C(10 km)", title="memory at 10 km")
    axes[2].set(xticks=x, xticklabels=CLASSES, xlabel="route length L (km)", ylabel=r"$\beta$", title="power exponent")
    axes[0].legend(fontsize=5.5, frameon=False, loc="lower left")  # the colours are the same in (b) and (c)
    for ax, s in zip(axes, "abc"):
        if s != "a":
            ax.tick_params(axis="x", labelsize=6)
        fs.letter(ax, s)
    save(fig, out, "compare_memory")


def figure_wind(out):
    """(a) alignment of the glides with the wind in the air frame against |W|, null dotted; (b) the difference lowland - mountain at equal |W|."""
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 2.3))
    w = json.loads((HERE / "out" / "wind" / "full" / "alignment.json").read_text())
    bins = w["definitions"]["bins"]
    x = np.arange(len(bins))
    for dx, pop in zip(offsets(len(LABELLED), 0.08), LABELLED):
        rows = w["curves_glide_air"][pop]
        axes[0].errorbar(x + dx, [r["mean"] for r in rows], yerr=[[r["mean"] - r["lo"] for r in rows], [r["hi"] - r["mean"] for r in rows]],
                         color=COLOUR[pop], lw=fs.LW, marker="o", ms=2.5, capsize=0, label=pop)
        axes[0].plot(x + dx, [r["mean"] for r in w["null_glide_air"][pop]], color=COLOUR[pop], lw=0.7, ls=":")
    diff = w["difference_glide_air"]["lowland-mountain"]  # plain + hill against Alps + Pyrenees
    xd = np.array([bins.index(r["bin"]) for r in diff])
    dv = np.array([r["diff"] for r in diff])
    axes[1].errorbar(xd, dv, yerr=[dv - [r["lo"] for r in diff], [r["hi"] for r in diff] - dv], color="0.2", lw=fs.LW, marker="o", ms=2.5, capsize=1.5)
    axes[0].set(xticks=x, xticklabels=bins, xlabel="|W| (m/s)", ylabel=r"alignment $a=\langle\cos(\theta_{air} - \theta_W)\rangle$", title="glides (air path) and wind")
    axes[1].set(xticks=x, xticklabels=bins, xlabel="|W| (m/s)", ylabel="difference of the mean cosine", title="lowland - mountain")
    for ax, s in zip(axes, "ab"):
        ax.axhline(0, color=fs.GUIDE, lw=0.6)
        fs.letter(ax, s)
    axes[0].legend(fontsize=5.5, frameon=False)
    save(fig, out, "compare_wind")


def figure_model(out):
    """alpha* of route + clock (data, band) and of the semi-Markov model with a power tail (solid) and an exponential tail (dashed) of C(u)."""
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 2.3), sharey=True)
    for ax, pop in zip(axes, ("plain", "hill")):
        d = load("decomposition", FOLDER[pop], "decomposition.json")
        a = load("model", FOLDER[pop], "asymptotic.json")
        t, y, b = alpha_series(d, "route_clock")
        band_plot(ax, t, y, b, COLOUR[pop], "route + clock (data)")
        lags = np.array(a["semi"]["lags"], float)
        keep = lags <= 1e5
        for form, ls, name in (("power", "-", "power tail"), ("exp", "--", "exponential tail")):
            m = np.array(a["semi"]["variants"]["positive"]["forms"][form]["alpha"]["value"])
            inside = keep & (lags <= t[-1])
            ax.plot(lags[inside], m[inside], color="0.15", lw=0.9, ls=ls, label=name)
            beyond = keep & (lags >= t[-1])
            ax.plot(lags[beyond], m[beyond], color="0.15", lw=0.9, ls=":")
        ax.axhline(0.5, color=fs.GUIDE, lw=0.6)
        ax.axhline(1.0, color=fs.GUIDE, lw=0.6)
        ax.set(xscale="log", xlabel=r"$\tau$ (s)", title=pop)
        ax.legend(fontsize=5.5, frameon=False, loc="lower left")
    axes[0].set_ylabel(r"$\alpha^*(\tau)$")
    for ax, s in zip(axes, "ab"):
        fs.letter(ax, s)
    save(fig, out, "compare_model")


def figure_group(out):
    """(a) gap alpha*_G - alpha*_A, (b) C at 10 km of the route for S, A and G pieces, per population."""
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 2.3))
    summ = json.loads((OUT / "compare.json").read_text())["populations"]
    for pop in LABELLED:
        g = load("group", FOLDER[pop], "alpha.json")["gap"]["G-A"]
        band_plot(axes[0], np.array(g["lags"], float), np.array(g["gap"]["value"]), np.array(g["gap"]["band"]), COLOUR[pop], pop)
    axes[0].axhline(0, color=fs.GUIDE, lw=0.6)
    axes[0].set(xscale="log", xlabel=r"$\tau$ (s)", ylabel=r"$\alpha^*_G - \alpha^*_A$", title="group gap")
    axes[0].legend(fontsize=5.5, frameon=False)
    x = np.arange(len(LABELLED))
    for dx, k, mk in zip(offsets(3, 0.22), "SAG", "o^s"):
        for i, pop in enumerate(LABELLED):
            c = summ[pop]["group_C"][k]["10"]
            axes[1].errorbar(i + dx, c["value"], yerr=[[c["value"] - c["band"][0]], [c["band"][1] - c["value"]]], color=COLOUR[pop], mec="0.2", mew=0.4,
                             marker=mk, ms=3, lw=fs.LW, capsize=1.5)
    axes[1].set(xticks=x, xticklabels=LABELLED, xlabel="population", ylabel="C(10 km)", title="memory at 10 km")
    axes[1].legend(handles=[plt.Line2D([], [], color="0.5", marker=mk, ls="", ms=3, mec="0.2", mew=0.4, label=n)
                            for mk, n in zip("o^s", ("S: never in a group", "A: group flights, time alone", "G: group"))], fontsize=5.5, frameon=False)
    for ax, s in zip(axes, "ab"):
        fs.letter(ax, s)
    save(fig, out, "compare_group")


def save(fig, out, name):
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    if out == OUT:
        REPORT.mkdir(parents=True, exist_ok=True)
        fig.savefig(REPORT / f"{name}.pdf")
    plt.close(fig)


def main():
    fs.apply()
    s = summary()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "compare.json").write_text(json.dumps(s, indent=1))
    figure_alpha(OUT)
    figure_durations(OUT)
    figure_clock(OUT)
    figure_split(OUT)
    figure_memory(OUT)
    figure_wind(OUT)
    figure_model(OUT)
    figure_group(OUT)
    for rel in COPIES:  # figures made by the other scripts of the folder, copied for the reports
        if (HERE / rel).exists():
            shutil.copy(HERE / rel, REPORT / Path(rel).name)
        else:
            print("missing", rel)
    for pop, e in s["populations"].items():
        print(pop, e["flights"], "H", round(e["H_flight"]["value"], 3), {p: round(m["value"]) for p, m in e.get("median_s", {}).items()})
    print(OUT)


if __name__ == "__main__":
    main()
