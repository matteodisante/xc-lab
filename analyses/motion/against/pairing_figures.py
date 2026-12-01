"""The figures and macros of the section "Flights against crests: following and the clock" from out/pairing.json (aggregate_pairing.py) and
out/clock.json (aggregate_clock.py): story/figures/against_{pairing,clock}.pdf and story/generated/against_pairing_macros.tex (prefix ap,
names of letters only).

    uv run python -m analyses.motion.against.pairing_figures [--pairing PATH] [--clock PATH] [--out DIR]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

from analyses.motion import figstyle as fs
from analyses.motion.decomposition.figures import AXIS_TAU, BAND_ALPHA, OBJ, at_guide, curve, lag_axis
from analyses.motion.decomposition.macros import LAG_NAME, count, num, percent, signed

HERE = Path(__file__).parent
STORY = HERE.parents[0] / "story"
ROUTE, NULL, CREST = OBJ["route"][0], "#7A7A7A", fs.KIND_COLOR["dyn"]
COLOR = {"flight": OBJ["flight"][0], "route_clock": OBJ["route_clock"][0], "crest_clock": CREST}
LABEL = {"flight": "flight", "route_clock": "route + clock", "crest_clock": "crest + clock"}
NAME = {"flight": "Flight", "route_clock": "RouteClock", "crest_clock": "CrestClock"}
READ_LAGS = (60, 1000, 2760, 9350)  # s; the lags of decomposition/macros.py the note reads
WORD = ["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve"]
QUANTILE_NAME = {"0.1": "Ten", "0.25": "TwentyFive", "0.5": "Median", "0.75": "SeventyFive", "0.9": "Ninety"}
WITHIN_NAME = {"250": "TwoFifty", "500": "FiveHundred", "1000": "OneKm"}
BLOCK_NAME = {"real": "Real", "paired": "Paired", "null": "Null"}


def pct(q):
    return {"value": (100 * np.array(q["value"])).tolist(), "band": (100 * np.array(q["band"])).tolist()}


def save(fig, name):
    for ax in fig.axes:
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
    fig.savefig(STORY / "figures" / f"{name}.pdf")
    plt.close(fig)


def pairing_figure(p):
    """against_pairing: the distribution of |d| (a), the holds (b), the pull of the routes and of the nulls (c) and their difference (d), the
    share of the steps along the crest (e) and the mean cos phi of the routes minus the null routes (f), per bin of |d|."""
    fs.apply()
    fig, axes = plt.subplots(3, 2, figsize=(fs.TEXT_WIDTH_IN, 7.4), gridspec_kw=dict(wspace=0.35, hspace=0.55))
    a, b, c, d, f, g = axes.ravel()
    D = p["distance"]
    x = np.array(D["paired"]["edges"])
    curve(a, x, D["paired"]["cdf"], ROUTE, "routes")
    curve(a, x, D["null"]["cdf"], NULL, "null routes")
    for m in D["paired"]["within"]:
        a.axvline(float(m), color=fs.GUIDE, lw=0.6, zorder=0)
    a.set(xscale="log", xlabel=r"$|d|$ (m)", ylabel=r"share of the route with distance $<|d|$", xlim=(20, 5000), ylim=(0, 1))
    a.legend(frameon=False, loc="lower right")
    H = p["holds"]
    for k, color, label in (("paired", ROUTE, "routes"), ("null", NULL, "null routes")):
        curve(b, np.array(H[k]["edges"]), H[k]["survival"], color, label)
    b.set(xscale="log", yscale="log", xlabel=r"hold $\ell$ (m)", ylabel=r"share of the holds longer than $\ell$", xlim=(200, 1e5), ylim=(1e-3, 1))
    b.legend(frameon=False, loc="lower left")
    e = np.array(p["pull"]["edges"])
    centre = np.r_[50.0, np.sqrt(e[1:-2] * e[2:-1]), 7000.0]  # m; the bins at the ends are drawn at 50 m and 7 km
    for k, color, label, ls in (("real", ROUTE, "routes", "-"), ("null", NULL, "null routes", "-"), ("null2", NULL, "second null", ":")):
        q = p["pull"][k]
        if k != "null2":
            c.fill_between(centre, *q["band"], color=color, alpha=BAND_ALPHA, lw=0)
        c.plot(centre, q["value"], color=color, ls=ls, lw=fs.LW, marker="o", ms=2.5, label=label)
    at_guide(c, 0.0)
    c.set(xscale="log", xlabel=r"$|d(s)|$ (m)", ylabel=rf"$E[\Delta|d|]$ over {p['params']['pull_ds_m'] / 1000:g} km (m)")
    c.legend(frameon=False, loc="upper right")
    q = p["pull"]["diff"]
    d.fill_between(centre, *q["band"], color=ROUTE, alpha=BAND_ALPHA, lw=0)
    d.plot(centre, q["value"], color=ROUTE, lw=fs.LW, marker="o", ms=2.5)
    at_guide(d, 0.0)
    d.set(xscale="log", xlabel=r"$|d(s)|$ (m)", ylabel="routes minus null routes (m)")
    h = p["heading"]
    for k, color, label in (("parallel_real", ROUTE, "routes"), ("parallel_null", NULL, "null routes")):
        f.fill_between(centre, *h[k]["band"], color=color, alpha=BAND_ALPHA, lw=0)
        f.plot(centre, h[k]["value"], color=color, lw=fs.LW, marker="o", ms=2.5, label=label)
    f.set(xscale="log", xlabel=r"$|d|$ (m)", ylabel=rf"share of steps with $|\cos\varphi|<{h['parallel_cos']:g}$", ylim=(0, None))
    f.legend(frameon=False, loc="upper right")
    g.fill_between(centre, *h["diff"]["band"], color=ROUTE, alpha=BAND_ALPHA, lw=0)
    g.plot(centre, h["diff"]["value"], color=ROUTE, lw=fs.LW, marker="o", ms=2.5)
    at_guide(g, 0.0)
    g.set(xscale="log", xlabel=r"$|d|$ (m)", ylabel=r"$\langle\cos\varphi\rangle$, routes minus null routes")
    for ax, letter in zip(axes.ravel(), "abcdef"):
        fs.letter(ax, letter)
    save(fig, "against_pairing")


def clock_figure(c):
    """against_clock: alpha*(tau) of the flight, route + clock and crest + clock with the window of H (a); the error shares (b); the share of
    the pieces with no crest path as long as their route (c)."""
    fs.apply()
    lags = np.array(c["lags"])
    fig = plt.figure(figsize=(fs.TEXT_WIDTH_IN, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.5, wspace=0.35)
    top, left, right = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    w = c["window"]
    top.axvspan(w["start"], w["end"], color=fs.GUIDE, alpha=0.15, lw=0, label="window of $H$")
    at_guide(top)
    at_guide(top, 0.5)
    for k in c["objects"]:
        curve(top, lags, c["chain"]["alpha"][k], COLOR[k], LABEL[k])
        top.plot([w["start"], w["end"]], [w["H"][k]["value"]] * 2, color=COLOR[k], lw=0.8, ls=fs.FIT_DASH)
    top.set(ylabel=r"$\alpha^*(\tau)$", ylim=(0.35, 1.03), xlabel=AXIS_TAU)
    lag_axis(top, lags)
    top.legend(frameon=False, ncol=4, loc="lower left")
    fs.letter(top, "a")
    at_guide(left, 0.0)
    for k, color, label in (("route_clock", COLOR["route_clock"], "route + clock against flight"), ("crest_clock", CREST, "crest + clock against flight"),
                            ("topology", "#000000", "crest + clock against route + clock")):
        curve(left, lags, pct(c["error"][k]), color, label, ls="--" if k == "topology" else "-")
    left.set(ylabel=r"error as a share of $\alpha^*_\mathrm{flight}$ (%)", xlabel=AXIS_TAU,
             ylim=(-12, 1.05 * max(pct(c["error"][k])["value"][-1] for k in c["error"])))
    lag_axis(left, lags)
    left.legend(frameon=False, loc="upper left", fontsize=6.5)
    fs.letter(left, "b")
    n = c["no_path"]
    right.plot(n["lags"], 100 * np.array(n["share"]), color=CREST, lw=fs.LW)
    right.set(ylabel="pieces with no path (%)", xlabel=AXIS_TAU, xscale="log", xlim=(lags[0], lags[-1]),
              ylim=(0, max(1.0, 1.1 * 100 * max(n["share"]))))  # why: a flat line at 0 must not be stretched to fill the axis
    fs.letter(right, "c")
    twin, e = right.twinx(), c["eligible"]
    twin.spines["right"].set_visible(True)
    twin.plot(e["lags"], e["median"], color=NULL, lw=fs.LW, label="median")
    twin.plot(e["lags"], e["p10"], color=NULL, lw=fs.LW, ls="--", label="10th percentile")
    twin.set(yscale="log", ylabel="paths as long as the route")
    twin.legend(frameon=False, loc="upper right", fontsize=6.5)
    save(fig, "against_clock")


def put(m, name, q, fmt=num, i=None):
    """name, nameLo, nameHi from a quote {"value", "band"}; `i`: the index when the quote is over several columns."""
    v, lo, hi = (q["value"], *q["band"]) if i is None else (q["value"][i], q["band"][0][i], q["band"][1][i])
    m[name], m[name + "Lo"], m[name + "Hi"] = fmt(v), fmt(lo), fmt(hi)


def spct(x):
    return signed(100 * x, 1) + "\\%"


def pairing_macros(p, m):
    c, q = p["counts"], p["params"]
    m.update(Pieces=count(c["pieces"]), Flights=count(c["flights"]), Pilots=count(c["pilots"]), Blocks=count(c["blocks"]), Cells=count(c["cells"]),
             RouteKm=count(c["route_km"]), NoNullPieces=count(c["no_null_pieces"]), NoNullPieceShare=percent(c["no_null_piece_share"], 1),
             NoNullLengthShare=percent(c["no_null_length_share"], 1), StepM=num(q["step_m"], 0), HoldMinM=num(q["hold_min_m"], 0),
             PullDsKm=num(q["pull_ds_m"] / 1000, 0), LongPathKm=num(q["long_path_m"] / 1000, 0), MaxTries=count(q["max_tries"]),
             NNull=count(q["n_null"]), NBoot=count(q["n_boot"]), MinMask=percent(q["min_mask"]))
    for b, B in BLOCK_NAME.items():
        D = p["distance"][b]
        for k, K in QUANTILE_NAME.items():
            put(m, f"Dist{K}{B}", D["quantiles"][k], count)
        for k, K in WITHIN_NAME.items():
            put(m, f"Within{K}{B}", D["within"][k], lambda x: percent(x, 0))
        put(m, f"LongShare{B}", D["long_share"], lambda x: percent(x, 0))
        put(m, f"EndRunShare{B}", D["end_run_share"], lambda x: percent(x, 0))
    for b, B in (("real", "Real"), ("paired", "Paired"), ("null", "Null")):
        H = p["holds"][b]
        m[f"HoldN{B}"] = count(H["n"])
        for k, name in (("0.5", "Median"), ("0.9", "Ninety")):
            put(m, f"Hold{name}{B}", H["quantiles"][k], count)
    pull = p["pull"]
    e = pull["edges"]
    for j in range(len(e) - 1):
        W = WORD[j]
        m[f"PullEdge{W}"] = "$\\infty$" if np.isinf(e[j + 1]) else count(e[j + 1])
        m[f"PullOrigins{W}"] = percent(pull["origins"]["value"][j] / np.sum(pull["origins"]["value"]), 1)
        for k, K in (("real", "Real"), ("null", "Null"), ("diff", "Diff")):
            put(m, f"Pull{K}{W}", pull[k], lambda x: count(round(x)) if x >= 0 else "$-$" + count(round(-x)), j)
    hi = np.array(pull["diff"]["band"][1])
    neg = np.flatnonzero(hi < 0)
    m["PullNegativeBins"], m["PullBins"] = count(len(neg)), count(len(e) - 1)
    if len(neg):
        j = int(neg[np.argmin(np.array(pull["diff"]["value"])[neg])])
        m["PullStrongestBin"] = WORD[j]
    m["PullNullGapMax"] = count(np.abs(pull["null_gap"]["value"]).max())
    m["PullBandHalfMax"] = count(max(np.array(pull["diff"]["band"][1]) - np.array(pull["diff"]["value"])))
    h = p["heading"]
    m["ParallelCos"] = num(h["parallel_cos"], 1)
    m["ParallelDeg"] = count(round(90 - np.degrees(np.arccos(h["parallel_cos"]))))  # the angle from the crest direction
    for j in range(len(e) - 1):
        W = WORD[j]
        put(m, f"ParallelReal{W}", h["parallel_real"], lambda x: percent(x, 0), j)
        put(m, f"ParallelNull{W}", h["parallel_null"], lambda x: percent(x, 0), j)
        put(m, f"CosDiff{W}", h["diff"], lambda x: signed(x, 3), j)


def clock_macros(c, m):
    n, k = c["counts"], c["params"]
    m.update(ClockPieces=count(n["pieces"]), ClockFlights=count(n["flights"]), ClockPilots=count(n["pilots"]), ClockBlocks=count(n["blocks"]),
             ClockCells=count(n["cells"]), ClockCohortPieces=count(n["cohort_pieces"]), ClockPiecesWithGlide=count(n["pieces_with_glide"]),
             ClockNoPathPieces=count(n["no_path_pieces"]), ClockNoPathTimeShare=percent(n["no_path_time_share"], 2), Draws=count(k["draws"]),
             ClockSupport=f"{k['support']:g}", ClockMinFlights=count(k["min_flights"]), CohortSeconds=count(k["cohort_s"]),
             WindowStart=count(c["window"]["start"]), WindowEnd=count(c["window"]["end"]))
    lags = c["lags"]
    for tau in READ_LAGS:
        j, N = lags.index(tau), LAG_NAME[tau]
        m[f"Lag{N}"] = count(tau)
        for o in c["objects"]:
            put(m, f"Alpha{NAME[o]}{N}", c["chain"]["alpha"][o], num, j)
        for e, E in (("route_clock", "RouteClock"), ("crest_clock", "CrestClock"), ("topology", "Topology")):
            put(m, f"Err{E}{N}", c["error"][e], spct, j)
        i = c["no_path"]["lags"].index(tau)
        m[f"NoPathShare{N}"], m[f"NoPathPieces{N}"] = percent(c["no_path"]["share"][i], 2), count(c["no_path"]["missing"][i])
        m[f"ClockPiecesAt{N}"] = count(c["chain"]["pieces"][j])
        i = c["eligible"]["lags"].index(tau)
        m[f"EligibleMedian{N}"], m[f"EligibleTenth{N}"] = count(c["eligible"]["median"][i]), count(c["eligible"]["p10"][i])
        for o in c["reference"]["alpha"]:
            put(m, f"RefAlpha{NAME[o]}{N}", c["reference"]["alpha"][o], num, c["reference"]["lags"].index(tau))
    for o in c["objects"]:
        put(m, f"H{NAME[o]}", c["window"]["H"][o])
        put(m, f"ZetaTwo{NAME[o]}", c["zeta"]["zeta"][o], num, c["q"].index(2.0))
        put(m, f"ZetaFour{NAME[o]}", c["zeta"]["zeta"][o], num, c["q"].index(4.0))
        put(m, f"DevFour{NAME[o]}", c["zeta"]["dev"][o], signed, c["q"].index(4.0))
        put(m, f"HObject{NAME[o]}", c["zeta"]["H"][o])
    for o in c["reference"]["H"]:
        put(m, f"RefH{NAME[o]}", c["reference"]["H"][o])
    for key, name in (("crest_minus_route_clock", "CrestMinusRouteClock"), ("crest_minus_flight", "CrestMinusFlight"),
                      ("route_clock_minus_flight", "RouteClockMinusFlight")):
        put(m, f"HDiff{name}", c["window"][key], signed)
    n_ref = len(c["reference"]["lags"])
    gap = max(abs(np.array(c["chain"]["alpha"][o]["value"][:n_ref]) - np.array(c["reference"]["alpha"][o]["value"])).max() for o in c["reference"]["alpha"])
    m["RestrictGap"] = num(gap, 3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairing", type=Path, default=HERE / "out" / "pairing.json")
    p.add_argument("--clock", type=Path, default=HERE / "out" / "clock.json")
    p.add_argument("--out", type=Path, default=STORY / "generated")
    args = p.parse_args()
    pj, cj = json.loads(args.pairing.read_text()), json.loads(args.clock.read_text())
    (STORY / "figures").mkdir(exist_ok=True)
    pairing_figure(pj)
    clock_figure(cj)
    m = {}
    pairing_macros(pj, m)
    clock_macros(cj, m)
    assert all(k.isalpha() for k in m), [k for k in m if not k.isalpha()]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "against_pairing_macros.tex").write_text("".join(f"\\newcommand{{\\ap{k}}}{{{v}}}\n" for k, v in sorted(m.items())))
    print(f"{len(m)} macros, 2 figures in {STORY}")


if __name__ == "__main__":
    main()
