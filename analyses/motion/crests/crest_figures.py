"""The figures, macros and tables of the section "Crests" of the note: story/figures/crests_{map,deflection,geometry}.pdf,
story/generated/crests_macros.tex (prefix cr), crests_table.tex and crests_osmtest_table.tex.

    uv run python -m analyses.motion.crests.crest_figures

Reads the folders of divides.network_folder() (counts_*.json, sweep.json) and crest_paths.paths_folder() (paths_*.json,
paths_*.npz), out/geometry.json (crest_geometry.py) and out/test/divides_<window>.json (divides_osm.py).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from analyses.motion import figstyle as fs
from analyses.motion.crests import crest_geometry as cg
from analyses.motion.crests import crest_paths as cp
from analyses.motion.crests import dem_resolution, divides, divides_osm, ridges, run_paths
from analyses.motion.decomposition.figures import BAND_ALPHA, at_guide, curve
from analyses.motion.decomposition.macros import count, est, num, percent

HERE = Path(__file__).parent
FIGURES = HERE.parent / "story" / "figures"
GENERATED = HERE.parent / "story" / "generated"
REGIONS = ("alps", "pyrenees")
NAME = {"alps": "Alps", "pyrenees": "Pyrenees"}
S_NAME = {100.0: "HundredM", 1000.0: "OneKm", 10000.0: "TenKm", 30000.0: "ThirtyKm", 200.0: "TwoHundredM", 2000.0: "TwoKm", 4000.0: "FourKm"}
OSM_COLOR = "#D81B60"
PAPER_DD_KM, PAPER_HR_M = 5, 200  # the d_d cut and the anomalous relief of Scherler and Schwanghart (2020), quoted in the note
GAIN_GRID = np.arange(100.0, 401.0, 10.0)  # wavelengths (m) between which the spline gain crosses 0.5
MAP_STEP = 40  # points of a path (10 m) skipped between the vertices drawn on the map
SETTINGS = {"base": "the constants of the note", "valley x0.5": r"stream threshold $\times0.5$", "valley x2": r"stream threshold $\times2$",
            "dd x0.5": r"$d_d$ minimum $\times0.5$", "dd x2": r"$d_d$ minimum $\times2$", "hr x0.5": r"HR minimum $\times0.5$",
            "hr x2": r"HR minimum $\times2$", "all divides": "every divide (no selection)"}


def read(folder, name):
    return json.loads((folder / name).read_text())


def inputs():
    net, paths = divides.network_folder(), cp.paths_folder()
    return dict(counts={r: read(net, f"counts_{r}.json") for r in REGIONS}, sweep=read(net, "sweep.json"),
                paths={r: read(paths, f"paths_{r}.json") for r in REGIONS}, geometry=json.loads((cg.OUT / "geometry.json").read_text()),
                windows={w: json.loads((divides_osm.OUT / f"divides_{w}.json").read_text()) for w in dem_resolution.WINDOWS})


# --- figures --------------------------------------------------------------------------------------------------

def map_figure(d, path):
    fig = plt.figure(figsize=(6.6, 3.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[275, 425], height_ratios=[200, 195], wspace=0.04, hspace=0.12)
    axes = {"alps": fig.add_subplot(gs[:, 0]), "pyrenees": fig.add_subplot(gs[0, 1])}
    cax = fig.add_subplot(gs[1, 1])
    cax.axis("off")
    norm = plt.Normalize(0, 1.6)  # log10 of the length in km: 1 to 40 km
    for r, ax in axes.items():
        paths, z = cg.load(r)
        lines = [p[::MAP_STEP] / 1000 for p in paths]
        lc = LineCollection(lines, array=np.log10(z["length"] / 1000), cmap="viridis", norm=norm, linewidths=0.35, rasterized=True)
        ax.add_collection(lc)
        osm, _ = divides_osm.osm_crests(r, divides_osm.boxes()[r][1])
        ax.plot(*(osm[::5] / 1000).T, ".", color=OSM_COLOR, ms=0.5, mew=0, rasterized=True)
        x0, y0, x1, y1 = (v / 1000 for v in divides_osm.boxes()[r][1])
        ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal", xticks=[], yticks=[])
        ax.set_title(NAME[r], loc="left", fontsize=plt.rcParams["font.size"])
        ax.spines[:].set_visible(False)
    bar = fig.colorbar(lc, ax=cax, orientation="horizontal", fraction=0.5, pad=0.0, ticks=np.log10([1, 2, 5, 10, 20, 40]))
    bar.ax.set_xticklabels(["1", "2", "5", "10", "20", "40"])
    bar.set_label("length of the path (km)")
    cax.plot([], [], ".", color=OSM_COLOR, ms=3, label="OSM ridge, arete")
    cax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def deflection_figure(d, path):
    sw = d["sweep"]
    defl = np.array(sorted(int(k) for k in sw["pooled_one"]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.4), constrained_layout=True)
    for r in REGIONS:
        rows = [sw[r]["by_deflection"][str(k)] for k in defl]
        a.plot(defl, [x["one"] for x in rows], color=fs.REGION_COLOR[r], lw=fs.LW, label=f"{NAME[r]} ({sw[r]['osm_crests_long']} crests)")
        b.plot(defl, [x["km_median"] for x in rows], color=fs.REGION_COLOR[r], lw=fs.LW, label="median")
        b.plot(defl, [x["km_p90"] for x in rows], color=fs.REGION_COLOR[r], lw=fs.LW, ls=fs.FIT_DASH, label="90th percentile")
    a.plot(defl, [sw["pooled_one"][str(k)] for k in defl], color="black", lw=fs.LW, label="both")
    for ax in (a, b):
        ax.axvline(sw["chosen"], color=fs.GUIDE, lw=0.8, zorder=0)
        ax.set_xlabel("maximum deflection (deg)")
    a.set(ylabel="OSM crests in one path (share)")
    b.set(ylabel="length of the paths (km)", ylim=(0, None))
    a.legend(frameon=False, loc="lower right")
    h, lab = b.get_legend_handles_labels()
    b.legend(h[:2], lab[:2], frameon=False, loc="center right")
    fs.letter(a, "a")
    fs.letter(b, "b")
    fig.savefig(path)
    plt.close(fig)


def geometry_figure(d, path):
    g = d["geometry"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.6, 2.4), constrained_layout=True)
    for r in REGIONS:
        col, x = fs.REGION_COLOR[r], g[r]
        curve(a, np.array(x["s"]) / 1000, x["alpha"], col, NAME[r])
        curve(b, np.array(x["u"]) / 1000, x["cos"], col, NAME[r])
        box = x["box"][common_class(g)]
        eps = np.array(box["eps"]) / 1000
        curve(c, eps, box["D"], col)
        curve(c, eps, box["inv_alpha_cohort"], col, ls=fs.FIT_DASH, shade=BAND_ALPHA / 2)
    at_guide(a, 1.0)
    at_guide(b, 0.0)
    a.set(xlabel="$s$ (km)", ylabel=r"$\alpha^*(s)$", xscale="log")
    b.set(xlabel="$u$ (km)", ylabel=r"$C(u)=\langle\cos\Delta\theta(u)\rangle$", xscale="log")
    c.set(xlabel="$r$ (km)", ylabel=r"$D(r)$, $1/\alpha^*(s=r)$", xscale="log", xticks=[0.2, 0.5, 1.0], xticklabels=["0.2", "0.5", "1"])
    c.minorticks_off()
    a.legend(frameon=False, loc="lower left")
    c.plot([], [], color="black", lw=fs.LW, label="$D(r)$, box counting")
    c.plot([], [], color="black", lw=fs.LW, ls=fs.FIT_DASH, label=r"$1/\alpha^*(s=r)$")
    c.legend(frameon=False, loc="upper left")
    for ax, s in zip((a, b, c), "abc"):
        fs.letter(ax, s)
    fig.savefig(path)
    plt.close(fig)


# --- macros ---------------------------------------------------------------------------------------------------

def at_s(q, s, x):
    """The value and the band of the quote q ({"value", "band"} over the scales s) at the scale x, by interpolation in log s."""
    f = lambda y: float(np.interp(np.log(x), np.log(s[:len(y)]), y))
    return f(q["value"]), (f(q["band"][0]), f(q["band"][1]))


def common_class(g):
    """The longest length class (m) of the box dimension that both ranges hold."""
    return max(set(g["alps"]["box"]) & set(g["pyrenees"]["box"]), key=float)


def window_mean(d, key, setting="base"):
    """Mean over the four windows of the OSM test numbers of `setting` ("old" for the curves of the old pipeline)."""
    rows = [w["old"] if setting == "old" else w["settings"][setting]["pieces"] for w in d["windows"].values()]
    return {k: float(np.mean([r[k] for r in rows])) for k in key}


def macros(d):
    m, c, p, g, sw = {}, d["counts"], d["paths"], d["geometry"], d["sweep"]
    m.update(StreamKm=f"{divides.STREAM_KM2:g}", DdMinKm=f"{divides.DD_MIN_M / 1000:g}", HrMin=f"{divides.HR_MIN_M:g}", EdgeM=f"{divides.EDGE_M:g}",
             Deflection=f"{cp.DEFLECTION:g}", DirectionM=f"{cp.DIRECTION_M:g}", SmoothM=f"{cp.SMOOTH_M:g}", StepM=f"{cp.STEP_M:g}",
             Support=f"{cg.SUPPORT:g}", MinPaths=count(cg.MIN_PATHS), NBoot=count(g["n_boot"]), DMinKm=f"{float(common_class(g)) / 1000:g}",
             MinDPaths=count(cg.MIN_D_PATHS), LongKm=f"{run_paths.LONG_M / 1000:g}",
             DClasses=", ".join(f"{k / 1000:g}" for k in cg.D_CLASSES_M[:-1]) + f" and {cg.D_CLASSES_M[-1] / 1000:g}",
             CellM=f"{ridges.CELL:g}", OsmBufM=f"{divides_osm.BUF_M:g}", OsmMinCrestKm=f"{divides_osm.MIN_CREST_M / 1000:g}", OsmMinCoverM=f"{divides_osm.MIN_COVER_M:g}",
             GainHundred=num(cp.spline_gain(100.0), 2), HalfGainM=count(round(float(np.interp(0.5, [cp.spline_gain(w) for w in GAIN_GRID], GAIN_GRID)), -1)),
             PaperDdKm=count(PAPER_DD_KM), PaperHrM=count(PAPER_HR_M), BoxShifts=count(cg.boxdim.N_OFFSETS),
             DefStep=count(run_paths.DEFLECTIONS[1] - run_paths.DEFLECTIONS[0]), BoxRatio=count(cg.boxdim.EPS_OVER_LEN),
             DefMin=count(min(int(k) for k in sw["pooled_one"])), DefMax=count(max(int(k) for k in sw["pooled_one"])),
             OneChosen=percent(sw["pooled_one"][str(cp.DEFLECTION)]), OneFirst=percent(sw["pooled_one"][str(min(int(k) for k in sw["pooled_one"]))]),
             OneLast=percent(sw["pooled_one"][str(max(int(k) for k in sw["pooled_one"]))]))
    for r in REGIONS:
        n, cc, pp, x, o = NAME[r], c[r], p[r], g[r], sw[r]
        m.update({f"Segments{n}": count(cc["segments"]), f"Selected{n}": count(cc["selected_segments"]), f"SelectedKm{n}": count(cc["selected_km"]),
                  f"DivideKm{n}": count(cc["divide_km"]), f"EdgeSegments{n}": count(cc["edge_segments"]),
                  f"EdgeSegmentShare{n}": percent(cc["edge_segment_share"], 2), f"EdgeKmShare{n}": percent(cc["edge_km_share"], 2),
                  f"Paths{n}": count(pp["paths"]), f"PathsKm{n}": count(pp["km"]), f"PathsMedianKm{n}": num(pp["km_median"], 1),
                  f"PathsNinetyKm{n}": num(pp["km_p90"], 1), f"PathsMaxKm{n}": num(pp["km_max"], 0), f"PathsUnderKm{n}": percent(pp["paths_under_1km"]),
                  f"OpeningMedian{n}": num(pp["opening_median"], 2), f"EdgePaths{n}": count(pp["edge_paths"]),
                  f"EdgePathShare{n}": percent(pp["edge_path_share"], 1), f"EdgePathsKmShare{n}": percent(pp["edge_km_share"], 1),
                  f"NodataOneKm{n}": percent(pp["nodata_within_1km"], 1), f"NodataFiveKm{n}": percent(pp["nodata_within_5km"], 1),
                  f"MaskPathsShare{n}": percent(pp["mask_paths"] / pp["paths"]), f"MaskKmShare{n}": percent(pp["mask_km_share"]),
                  f"PathsLong{n}": count(pp["paths_long"]),
                  f"OsmKm{n}": count(o["osm_points_km"]), f"OsmCrests{n}": count(o["osm_crests"]), f"OsmCrestsLong{n}": count(o["osm_crests_long"])})
        sc = o["by_deflection"][str(cp.DEFLECTION)]
        m.update({f"OsmOne{n}": percent(sc["one"]), f"OsmRecall{n}": num(sc["recall"], 2), f"OsmPrecision{n}": num(sc["precision"], 2),
                  f"OsmUncovered{n}": percent(sc["uncovered"]), f"OsmPiecesMedian{n}": num(sc["pieces_median"], 1)})
        for S in cg.S_AT_M:
            if S <= x["s"][-1]:
                est(m, f"Alpha{n}{S_NAME[S]}", *at_s(x["alpha"], np.array(x["s"]), S))
        for S in cg.U_AT_M:
            est(m, f"Cos{n}{S_NAME[S]}", *at_s(x["cos"], np.array(x["u"]), S))
        box = x["box"][common_class(g)]
        eps = np.array(box["eps"])
        m[f"DPaths{n}"] = count(box["paths"])
        for S in cg.D_AT_M:
            if eps[0] <= S <= eps[-1]:
                est(m, f"D{n}{S_NAME[S]}", *at_s(box["D"], eps, S))
                est(m, f"InvAlpha{n}{S_NAME[S]}", *at_s(box["inv_alpha_cohort"], eps, S))
        m[f"DEnd{n}"] = count(eps[-1])
        a = np.array(x["alpha_noedge"])
        m[f"AlphaNoEdge{n}TenKm"] = num(float(np.interp(np.log(1e4), np.log(x["s"][:len(a)]), a)), 2)
    base, old = (window_mean(d, ("precision", "recall", "km"), k) for k in ("base", "old"))
    m.update(WinBasePrecision=num(base["precision"], 2), WinBaseRecall=num(base["recall"], 2), WinBaseKm=count(base["km"]),
             WinOldPrecision=num(old["precision"], 2), WinOldRecall=num(old["recall"], 2), WinOldKm=count(old["km"]),
             WinCrests=count(sum(w["old"]["crests"] for w in d["windows"].values())),
             WinOsmKm=count(sum(w["osm_km"] for w in d["windows"].values())))
    return m


def table(m):
    row = lambda label, key: f"{label} & {m[key + 'Alps']} & {m[key + 'Pyrenees']} \\\\"
    rows = [row("divide segments", "Segments"), row("selected segments", "Selected"), row("selected length (km)", "SelectedKm"),
            row("selected segments at the data edge", "EdgeSegmentShare"),
            "\\midrule",
            row("OSM crests of at least \\crOsmMinCrestKm~km", "OsmCrestsLong"), row("of them in exactly one path", "OsmOne"),
            row("recall of the OSM crests", "OsmRecall"), row("precision (a lower bound)", "OsmPrecision"),
            "\\midrule",
            row("crest paths", "Paths"), row("total length (km)", "PathsKm"), row("median length (km)", "PathsMedianKm"),
            row("90th percentile (km)", "PathsNinetyKm"), row("longest (km)", "PathsMaxKm"), row("median opening", "OpeningMedian"),
            row("paths touching the data edge", "EdgePathShare"), row("paths of at least \\crLongKm~km", "PathsLong"), row("paths of at least \\crDMinKm~km (for $D$)", "DPaths")]
    return "\n".join(["\\begin{table}[H]", "\\centering\\small",
                      "\\caption{The crests of the two ranges: divide network, test against OpenStreetMap, crest paths. The OSM test is on "
                      "the whole range, at a maximum deflection of \\crDeflection~deg; the precision is a lower bound, the OSM crests being incomplete.}",
                      "\\label{tab:crests}", "\\begin{tabular}{lcc}", "\\toprule", " & Alps & Pyrenees \\\\", "\\midrule", *rows, "\\bottomrule",
                      "\\end{tabular}", "\\end{table}", ""])


def osm_table(d):
    """The OSM test of the four windows: the old curves and the divide network at the constants and at x0.5 and x2 of each."""
    old = window_mean(d, ("precision", "recall", "km"), "old")
    rows = [f"old crest curves & {num(old['precision'], 2)} & {num(old['recall'], 2)} & {count(old['km'])} \\\\"]
    for s, label in SETTINGS.items():
        v = window_mean(d, ("precision", "recall", "km"), s)
        rows.append(f"{label} & {num(v['precision'], 2)} & {num(v['recall'], 2)} & {count(v['km'])} \\\\")
    return "\n".join(["\\begin{table}[H]", "\\centering\\small",
                      "\\caption{The divide network against the OSM crests on the four windows of 25$\\times$25~km (mean over the windows): "
                      "precision, recall and length of the selected divides, at the constants of the note and with each constant halved or "
                      "doubled; the crest curves of the old pipeline for reference.}",
                      "\\label{tab:crests-osm}", "\\begin{tabular}{lccc}", "\\toprule", "selection & precision & recall & length (km) \\\\", "\\midrule",
                      rows[0], "\\midrule", *rows[1:], "\\bottomrule", "\\end{tabular}", "\\end{table}", ""])


def main():
    d = inputs()
    fs.apply(8)
    FIGURES.mkdir(exist_ok=True)
    map_figure(d, FIGURES / "crests_map.pdf")
    deflection_figure(d, FIGURES / "crests_deflection.pdf")
    geometry_figure(d, FIGURES / "crests_geometry.pdf")
    m = macros(d)
    assert all(k.isalpha() for k in m), [k for k in m if not k.isalpha()]
    GENERATED.mkdir(exist_ok=True)
    (GENERATED / "crests_macros.tex").write_text("".join(f"\\newcommand{{\\cr{k}}}{{{v}}}\n" for k, v in sorted(m.items())))
    (GENERATED / "crests_table.tex").write_text(table(m))
    (GENERATED / "crests_osmtest_table.tex").write_text(osm_table(d))
    print(f"{len(m)} macros, 3 figures and 2 tables in {FIGURES.parent}")


if __name__ == "__main__":
    main()
