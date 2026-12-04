"""The figures and macros of the section "Flights against crests: geometry" from out/against.json (run_against.py):
story/figures/against_{geometry,geometry_slide,dimension,gyration}.pdf and story/generated/against_macros.tex (prefix ag, names of letters only).

    uv run python -m analyses.motion.against.against_figures [--json PATH] [--out DIR]

The slopes of lambda_1 and lambda_2 against s are fitted on the draws of run_against.py, on two windows of stretches: from S_MIN_M to
SPLIT_M and from SPLIT_M to the last stretch.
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
from analyses.motion.against import dimension, geometry, gyration
from analyses.motion.crests import boxdim
from analyses.motion.crests import crest_geometry as cg
from analyses.motion.decomposition import run_objects, twoway
from analyses.motion.decomposition.figures import BAND_ALPHA, OBJ, at_guide
from analyses.motion.decomposition.macros import count, est, num

HERE = Path(__file__).parent
STORY = HERE.parents[0] / "story"
ROUTE, CREST = OBJ["route"][0], fs.KIND_COLOR["geo"]
REGION = {"alps": ("Alps", fs.REGION_COLOR["alps"]), "pyrenees": ("Pyrenees", fs.REGION_COLOR["pyrenees"])}
KM = {1000.0: "OneKm", 3000.0: "ThreeKm", 10000.0: "TenKm"}  # the scales the note reads, in macro names
EPS_AT = {200.0: "TwoHundredM", 1000.0: "OneKm", 2000.0: "TwoKm"}  # box sizes of the macros, read from the class of 32 km
CREST_CLASS = {"alps": "32000", "pyrenees": "16000"}  # the crest classes of D (m); why: the classes of crest_geometry that reach the largest boxes with enough paths
SPLIT_M = 2000.0  # m; why: the stretches of 200 m to 2 km hold one decade, the rest of the range the other
WINDOWS = {"Small": (gyration.S_MIN_M, SPLIT_M), "Large": (SPLIT_M, np.inf)}


def quote(x):
    """The estimate (row 0 of x) and its 90% band, from the stacked draws of the routes or the draws of the crests."""
    x = np.asarray(x, float)
    return twoway.quote(x) if len(x) == 1 + 3 * geometry.N_BOOT else cg.band(x)


def at_log(q, x, x0, log_y=False):
    """The value and band of the quote q at x0, interpolated in log x (and in log y for a positive quantity)."""
    f = np.log if log_y else (lambda v: v)
    g = np.exp if log_y else (lambda v: v)
    return [float(g(np.interp(np.log(x0), np.log(x), f(np.array(v))))) for v in (q["value"], *q["band"])]


def curve(ax, x, q, color, label=None, lw=fs.LW, ls="-", shade=BAND_ALPHA):
    ax.fill_between(x, *q["band"], color=color, alpha=shade, lw=0)
    ax.plot(x, q["value"], color=color, lw=lw, ls=ls, label=label)


def save(fig, out, name):
    for ax in fig.axes:
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
    fig.savefig(out / f"{name}.png", dpi=200)
    fig.savefig(STORY / "figures" / f"{name}.pdf")
    plt.close(fig)


def geometry_figure(r, out):
    """against_geometry: alpha*(s), C(u) and the share explained, both ranges pooled (a, b, c); alpha*(s) in each range (d, e) and the share of
    the three sets (f)."""
    fs.apply()
    fig, axes = plt.subplots(2, 3, figsize=(fs.TEXT_WIDTH_IN, 4.6), gridspec_kw=dict(wspace=0.35, hspace=0.5))
    P = r["sets"]["pooled"]
    s = np.array(P["s_m"])
    for ax, key, ylabel in ((axes[0, 0], "alpha", r"$\alpha^*(s)$"), (axes[0, 1], "cos", r"$C(u)$")):
        if key == "alpha":
            at_guide(ax)
        curve(ax, s, P["routes"][key], ROUTE, "routes")
        curve(ax, s, P["crests"][key], CREST, "crest paths")
        ax.set(xscale="log", xlabel="$s$ (m)" if key == "alpha" else "$u$ (m)", ylabel=ylabel, xlim=(s[0], s[-1]))
    axes[0, 0].legend(frameon=False, loc="lower left")
    for ax, name in ((axes[1, 0], "alps"), (axes[1, 1], "pyrenees")):
        S = r["sets"][name]
        x = np.array(S["s_m"])
        at_guide(ax)
        curve(ax, x, S["routes"]["alpha"], ROUTE, "routes")
        curve(ax, x, S["crests"]["alpha"], CREST, "crest paths")
        ax.set(xscale="log", xlabel="$s$ (m)", ylabel=r"$\alpha^*(s)$", xlim=(x[0], x[-1]), title=REGION[name][0])
    for ax, names in ((axes[0, 2], ("pooled",)), (axes[1, 2], ("alps", "pyrenees"))):
        at_guide(ax)
        for name in names:
            S = r["sets"][name]
            color, label = ("#7A7A7A", "both ranges") if name == "pooled" else (REGION[name][1], REGION[name][0])
            curve(ax, np.array(S["s_m"]), S["share"], color, label if len(names) > 1 else None)
        ax.set(xscale="log", xlabel="$s$ (m)", ylabel=r"share explained", xlim=(s[0], s[-1]), ylim=(0, 2))
    axes[1, 2].legend(frameon=False, loc="lower left")
    for ax, letter in zip(axes.ravel(), "abcdef"):
        fs.letter(ax, letter)
    save(fig, out, "against_geometry")


def piece_speeds():
    """v = L / T of the pieces with at least one glide (the pieces of the routes), from the chunks of decomposition/run_objects.py."""
    v = []
    for f in sorted((run_objects.CACHE / run_objects.NAME).glob("chunk_*.npz")):
        z = np.load(f)
        v.append(z["v"][z["n_glides"] >= 1])
    return np.concatenate(v)


def geometry_slide_figure(r, out, v):
    """against_geometry_slide: panels a-c of against_geometry (both ranges pooled) with s and u in km, for the slides; on top the lag
    tau = s / v of a piece at the speed v (m/s)."""
    fs.apply()
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 1.7), gridspec_kw=dict(wspace=0.4))
    P = r["sets"]["pooled"]
    km = np.array(P["s_m"]) / 1000
    for ax, key, ylabel, x in ((axes[0], "alpha", r"$\alpha^*(s)$", "$s$ (km)"), (axes[1], "cos", r"$C(u)$", "$u$ (km)")):
        if key == "alpha":
            at_guide(ax)
        curve(ax, km, P["routes"][key], ROUTE, "routes")
        curve(ax, km, P["crests"][key], CREST, "crest paths")
        ax.set(xscale="log", xlabel=x, ylabel=ylabel, xlim=(km[0], km[-1]))
    axes[0].legend(frameon=False, loc="lower left")
    zoom = axes[1].inset_axes([0.13, 0.1, 0.42, 0.42])  # u from 3 to 10 km, where routes and crests coincide
    w = (km >= 2.8) & (km <= 10.5)
    for key_color in (ROUTE, CREST):
        q = P["routes" if key_color == ROUTE else "crests"]["cos"]
        zoom.fill_between(km[w], *(np.array(b)[w] for b in q["band"]), color=key_color, alpha=BAND_ALPHA, lw=0)
        zoom.plot(km[w], np.array(q["value"])[w], color=key_color, lw=0.9)
    zoom.set(xlim=(3, 10), xticks=[3, 5, 10])
    zoom.tick_params(labelsize=5, length=2, pad=1)
    axes[1].indicate_inset_zoom(zoom, edgecolor="0.5", lw=0.5)
    at_guide(axes[2])
    curve(axes[2], km, P["share"], "#7A7A7A")
    axes[2].set(xscale="log", xlabel="$s$ (km)", ylabel="share explained", xlim=(km[0], km[-1]), ylim=(0, 2))
    for ax, letter in zip(axes, "abc"):
        top = ax.secondary_xaxis("top", functions=(lambda x: x * 1000 / v, lambda t: t * v / 1000))
        top.set_xlabel(r"$\tau=s/\tilde v$ (s)")
        fs.letter(ax, letter, y=1.32)
    save(fig, out, "against_geometry_slide")


def dimension_figure(r, out):
    """against_dimension: D(r) (solid) and 1/alpha*(s = r) of the same curves (dashed), for the routes of at least 32 km (a) and for the crest
    paths (b: Alps at least 32 km, Pyrenees at least 16 km), with the D of the routes dotted."""
    fs.apply()
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 2.9), sharey=True, gridspec_kw=dict(wspace=0.1))
    D = r["dimension"]
    route = D["routes"]["32000"]
    e = np.array(route["eps"])
    curve(axes[0], e, route["D"], ROUTE, r"$D(r)$")
    axes[0].plot(e, route["inv_alpha"]["value"], color=ROUTE, ls="--", lw=fs.LW, label=r"$1/\alpha^*(s=r)$")
    axes[0].fill_between(e, *route["inv_alpha"]["band"], color=ROUTE, alpha=0.12, lw=0)
    axes[1].plot(e, route["D"]["value"], color=ROUTE, ls=":", lw=fs.LW, label="routes")
    for name, lmin in CREST_CLASS.items():
        c = D["crests"][name][lmin]
        e = np.array(c["eps"])
        label, color = REGION[name]
        curve(axes[1], e, c["D"], color, f"{label}, $D(r)$")
        axes[1].plot(e, c["inv_alpha_cohort"]["value"], color=color, ls="--", lw=fs.LW)
    axes[0].set_title("routes of at least 32 km")
    axes[1].set_title("crest paths")
    for ax, letter in zip(axes, "ab"):
        ax.set(xscale="log", xlabel="$r$ (m)", xticks=[200, 500, 1000, 2000, 4000], xticklabels=["200", "500", "1000", "2000", "4000"])
        ax.legend(frameon=False, loc="upper left")
        fs.letter(ax, letter)
    axes[0].set_ylabel("$D$")
    save(fig, out, "against_dimension")


def gyration_figure(r, out):
    """against_gyration: lambda_2 / lambda_1 of the stretches against their arc length s, routes and crest paths (a); lambda_1 and lambda_2 of the
    routes (b) and of the crest paths (c), with the power laws fitted on each window (dotted)."""
    fs.apply()
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.7), gridspec_kw=dict(wspace=0.45))
    G = r["sets"]["pooled"]["gyration"]
    s = np.array(G["s_m"])
    curve(axes[0], s, G["routes"]["ratio"], ROUTE, "routes")
    curve(axes[0], s, G["crests"]["ratio"], CREST, "crest paths")
    axes[0].set(ylabel=r"$\lambda_2/\lambda_1$", yscale="log", yticks=[1e-3, 3e-3, 1e-2, 3e-2], yticklabels=["0.001", "0.003", "0.01", "0.03"])
    axes[0].legend(frameon=False, loc="upper left")
    for ax, kind, color in ((axes[1], "routes", ROUTE), (axes[2], "crests", CREST)):
        for name, ls in (("l1", "-"), ("l2", "--")):
            curve(ax, s, G[kind][name], color, rf"$\lambda_{name[1]}$", ls=ls)
            y = np.log10(G[kind][name]["value"])
            for lo, hi in WINDOWS.values():
                w = (s >= lo) & (s <= hi)
                k = gyration.slope(s, np.array(G[kind]["draws"][name])[:1], lo, hi)[0]
                ax.plot(s[w], 10 ** (y[w].mean() + k * (np.log10(s[w]) - np.log10(s[w]).mean())), color="k", ls=":", lw=0.9)
        ax.set(ylabel=r"$\lambda$ (m$^2$)", yscale="log")
        ax.legend(frameon=False, loc="upper left")
    for ax, letter in zip(axes, "abc"):
        ax.set(xscale="log", xlabel="$s$ (m)")
        fs.letter(ax, letter)
    save(fig, out, "against_gyration")


def slopes(G, kind):
    """For each window of WINDOWS: the quotes (one column) of the slope of lambda_1 and lambda_2 against s and of their difference, the slope
    of the ratio lambda_2 / lambda_1."""
    s = np.array(G["s_m"])
    d = {k: np.array(v) for k, v in G[kind]["draws"].items()}
    out = {}
    for w, (lo, hi) in WINDOWS.items():
        a, b = (gyration.slope(s, d[k], lo, hi) for k in ("l1", "l2"))
        out[w] = {"l1": quote(a[:, None]), "l2": quote(b[:, None]), "ratio": quote((b - a)[:, None])}
    return out


def put(m, name, triple, fmt=num):
    """name, nameLo and nameHi from (value, lo, hi)."""
    est(m, name, triple[0], triple[1:], fmt)


def macros(r):
    m = {}
    c, P = r["counts"], r["sets"]["pooled"]
    q = r["params"]
    m.update(Pieces=count(c["pieces"]), Flights=count(c["flights"]), CrestPaths=count(c["crest_paths"]), Pilots=count(c["pilots"]),
             StepM=num(q["step_m"], 0), SMinM=num(q["s_min_m"], 0), Support=num(q["support"], 1), MinEnter=count(q["min_enter"]),
             NBoot=count(q["n_boot"]), GyrationSMinM=num(q["gyration_s_min_m"], 0))
    for name, S in r["sets"].items():
        n = name.capitalize()
        s = np.array(S["s_m"])
        m[f"CrestPaths{n}"], m[f"Pieces{n}"], m[f"Flights{n}"] = (count(S[k]) for k in ("n_crest_paths", "n_route_pieces", "n_route_flights"))
        m[f"SMaxKm{n}"], m[f"GyrationMaxKm{n}"] = f"{s[-1] / 1000:.1f}", f"{S['gyration']['s_m'][-1] / 1000:.1f}"
        scales = list(KM.items()) + [(s[-1], "SMax")]
        for kind, label in (("routes", "Route"), ("crests", "Crest")):
            for key, key_name in (("alpha", "Alpha"), ("cos", "C")):
                for x, x_name in scales:
                    put(m, f"{label}{key_name}{x_name}{n}", at_log(S[kind][key], s, x))
        for x, x_name in scales:
            put(m, f"Share{x_name}{n}", at_log(S["share"], s, x))
    D = r["dimension"]["routes"]
    m.update(ClassKm=f"{dimension.ROUTE_CLASSES_M[0] / 1000:g}", ClassLongKm=f"{dimension.ROUTE_CLASSES_M[1] / 1000:g}",
             EpsMinM=f"{D['32000']['eps'][0]:.0f}", EpsClassKm=f"{dimension.ROUTE_CLASSES_M[0] / boxdim.EPS_OVER_LEN / 1000:g}",
             EpsLongKm=f"{dimension.ROUTE_CLASSES_M[1] / boxdim.EPS_OVER_LEN / 1000:g}", BoxRatio=str(boxdim.EPS_OVER_LEN))
    for lmin, word in (("32000", "Routes"), ("64000", "RoutesSixtyFour")):
        m[f"{word}Over"], m[f"{word}OverFlights"] = count(D[lmin]["n_pieces"]), count(D[lmin]["n_flights"])
    for key, label in (("D", "D"), ("inv_alpha", "InvAlpha")):
        for e, name in EPS_AT.items():
            put(m, f"Route{label}{name}", at_log(D["32000"][key], np.array(D["32000"]["eps"]), e))
        put(m, f"Route{label}FourKm", at_log(D["64000"][key], np.array(D["64000"]["eps"]), 4000.0))
    for name, lmin in CREST_CLASS.items():
        word, c = name.capitalize(), r["dimension"]["crests"][name][lmin]
        m[f"CrestClass{word}Km"] = f"{float(lmin) / 1000:g}"
        m[f"CrestBoxPaths{word}"] = count(c["paths"])
        for key, label in (("D", "D"), ("inv_alpha_cohort", "InvAlpha")):
            for e, e_name in EPS_AT.items():
                put(m, f"Crest{label}{e_name}{word}", at_log(c[key], np.array(c["eps"]), e))
    G = P["gyration"]
    s = np.array(G["s_m"])
    for kind, label in (("routes", "Route"), ("crests", "Crest")):
        for x, x_name in ((s[0], "First"), (1000.0, "OneKm"), (10000.0, "TenKm"), (s[-1], "SMax")):
            put(m, f"{label}Ratio{x_name}", at_log(G[kind]["ratio"], s, x, log_y=True), lambda v: num(v, 4))
        for w, q in slopes(G, kind).items():
            for key, key_name in (("l1", "Lone"), ("l2", "Ltwo")):
                v = q[key]
                put(m, f"{label}Slope{key_name}{w}", (v["value"][0], v["band"][0][0], v["band"][1][0]))
                put(m, f"{label}H{key_name}{w}", (v["value"][0] / 2, v["band"][0][0] / 2, v["band"][1][0] / 2))
            v = q["ratio"]
            put(m, f"{label}SlopeRatio{w}", (v["value"][0], v["band"][0][0], v["band"][1][0]))
    m["SplitKm"] = f"{SPLIT_M / 1000:g}"
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", type=Path, default=HERE / "out" / "against.json")
    p.add_argument("--out", type=Path, default=HERE / "out")
    args = p.parse_args()
    r = json.loads(args.json.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    (STORY / "figures").mkdir(exist_ok=True)
    geometry_figure(r, args.out)
    v = piece_speeds()
    geometry_slide_figure(r, args.out, float(np.median(v)))
    dimension_figure(r, args.out)
    gyration_figure(r, args.out)
    m = macros(r)
    m.update(SpeedMedian=num(np.median(v), 1), SpeedTen=num(np.percentile(v, 10), 1), SpeedNinety=num(np.percentile(v, 90), 1))
    (STORY / "generated").mkdir(exist_ok=True)
    (STORY / "generated" / "against_macros.tex").write_text("".join(f"\\newcommand{{\\ag{k}}}{{{v}}}\n" for k, v in sorted(m.items())))
    print(f"{len(m)} macros, 4 figures in {STORY}")


if __name__ == "__main__":
    main()
