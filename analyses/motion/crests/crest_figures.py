"""The figures, macros and tables of the section "Crests" of the note: story/figures/crests_{map,map_slide,zoom_slide,mask_slide,lengths,geometry}.pdf,
story/generated/crests_macros.tex (prefix cr), crests_table.tex and crests_osmtest_table.tex.

    uv run python -m analyses.motion.crests.crest_figures

Reads the folders of divides.network_folder() (counts_*.json, mask_*.npz) and crest_paths.paths_folder() (paths_*.json, whole_*.json,
paths_*.npz), out/geometry.json (crest_geometry.py), out/test/divides_<window>.json (divides_osm.py) and the lengths of the
strokes tried first (STROKES, STROKES_WHOLE: caches of the code that was dropped).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from scipy.spatial import cKDTree

from analyses.motion import figstyle as fs
from analyses.motion.crests import crest_geometry as cg
from analyses.motion.crests import crest_paths as cp
from analyses.motion.crests import dem_resolution, divides, divides_osm, geo, mountains, ridges, run_paths
from analyses.motion.decomposition.figures import BAND_ALPHA, at_guide, curve
from analyses.motion.decomposition.macros import count, est, num, percent

HERE = Path(__file__).parent
FIGURES = HERE.parent / "story" / "figures"
GENERATED = HERE.parent / "story" / "generated"
REGIONS = ("alps", "pyrenees")
NAME = {"alps": "Alps", "pyrenees": "Pyrenees"}
S_NAME = {100.0: "HundredM", 1000.0: "OneKm", 10000.0: "TenKm", 30000.0: "ThirtyKm", 200.0: "TwoHundredM", 2000.0: "TwoKm", 4000.0: "FourKm"}
OVER_NAME = {32: "ThirtyTwo", 50: "Fifty", 100: "Hundred"}  # the lengths (km) the paths are counted above, in macro names
OSM_COLOR = "#D81B60"
# the paths of the rule dropped: strokes of Thomson and Richardson (1999), built after the selection of the segments (maximum
# deflection 60 deg) and before it (75 deg, whole strokes kept by their median d_d and HR); read as they were written
STROKES = divides.CACHE / "bdalti25_stream0.5_dd3000_hr100_defl60_dir500_smooth100_step10"
STROKES_WHOLE = divides.CACHE / "bdalti25_stream0.5_dd3000_hr100_defl75_dir500_smooth100_step10"
PAPER_DD_KM, PAPER_HR_M = 5, 200  # the d_d cut and the anomalous relief of Scherler and Schwanghart (2020), quoted in the note
GAIN_GRID = np.arange(100.0, 401.0, 10.0)  # wavelengths (m) between which the spline gain crosses 0.5
ELBOW_KM = 1.2  # the scale (km) where alpha*(s) and C(u) bend, marked in the geometry figure
MAP_STEP = 40 # points of a path (10 m) skipped between the vertices drawn on the map
ZOOM_COLORS = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7", "#332288", "#882255"]  # Okabe-Ito and Tol, no yellow
TOUCH_M = 30.0  # an end of a path this close to another path touches it
CLOSE_M = 300.0  # paths this close avoid sharing a colour when the palette allows
SETTINGS = {"base": "the constants of the note", "valley x0.5": r"stream threshold $\times0.5$", "valley x2": r"stream threshold $\times2$",
            "dd x0.5": r"$d_d$ minimum $\times0.5$", "dd x2": r"$d_d$ minimum $\times2$", "hr x0.5": r"HR minimum $\times0.5$",
            "hr x2": r"HR minimum $\times2$", "all divides": "every divide (no selection)"}


def read(folder, name):
    return json.loads((folder / name).read_text())


def inputs():
    net, paths = divides.network_folder(), cp.paths_folder()
    return dict(counts={r: read(net, f"counts_{r}.json") for r in REGIONS}, paths={r: read(paths, f"paths_{r}.json") for r in REGIONS},
                whole={r: read(paths, f"whole_{r}.json") for r in REGIONS}, geometry=json.loads((cg.OUT / "geometry.json").read_text()),
                strokes={r: read(STROKES, f"paths_{r}.json") for r in REGIONS}, strokes_whole={r: read(STROKES_WHOLE, f"paths_{r}.json") for r in REGIONS},
                windows={w: json.loads((divides_osm.OUT / f"divides_{w}.json").read_text()) for w in dem_resolution.WINDOWS},
                masks={r: dict(np.load(net / f"mask_{r}.npz")) for r in REGIONS})


# --- figures --------------------------------------------------------------------------------------------------

def map_figure(d, path, osm=True, size=(6.6, 3.9), box=None, raster=True):
    """The crest paths coloured by length, with the OSM crests over them if `osm`, and the Lambert-93 `box` (m) on the Alps.
    The paths and the OSM points are drawn as an image if `raster`, as vectors otherwise."""
    fig = plt.figure(figsize=size)
    gs = fig.add_gridspec(2, 2, width_ratios=[275, 425], height_ratios=[200, 195], wspace=0.04, hspace=0.12)
    axes = {"alps": fig.add_subplot(gs[:, 0]), "pyrenees": fig.add_subplot(gs[0, 1])}
    cax = fig.add_subplot(gs[1, 1])
    cax.axis("off")
    norm = plt.Normalize(0, 1.6)  # log10 of the length in km: 1 to 40 km
    for r, ax in axes.items():
        paths, z = cg.load(r)
        lines = [p[::MAP_STEP] / 1000 for p in paths]
        lc = LineCollection(lines, array=np.log10(z["length"] / 1000), cmap="viridis", norm=norm, linewidths=0.35, rasterized=raster)
        ax.add_collection(lc)
        if osm:
            pts, _ = divides_osm.osm_crests(r, divides_osm.boxes()[r][1])
            ax.plot(*(pts[::5] / 1000).T, ".", color=OSM_COLOR, ms=0.5, mew=0, rasterized=raster)
        x0, y0, x1, y1 = (v / 1000 for v in divides_osm.boxes()[r][1])
        ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal", xticks=[], yticks=[])
        ax.set_title(NAME[r], loc="left", fontsize=plt.rcParams["font.size"])
        ax.spines[:].set_visible(False)
        if box is not None and r == "alps":
            ax.add_patch(Rectangle((box[0] / 1000, box[1] / 1000), (box[2] - box[0]) / 1000, (box[3] - box[1]) / 1000, fill=False, ec="black", lw=0.6))
    bar = fig.colorbar(lc, ax=cax, orientation="horizontal", fraction=0.5, pad=0.0, ticks=np.log10([1, 2, 5, 10, 20, 40]))
    bar.ax.set_xticklabels(["1", "2", "5", "10", "20", "40"])
    bar.set_label("length of the path (km)")
    if osm:
        cax.plot([], [], ".", color=OSM_COLOR, ms=3, label="OSM ridge, arete")
        cax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def zoom_figure(path, window="alps1", size=(4.2, 3.0)):
    """The crest paths that enter a DEM window, one colour per path (touching paths differ), over its hillshade."""
    region, box = dem_resolution.WINDOWS[window]
    x0, y0, x1, y1 = box
    z, org = dem_resolution.read_dem(25.0, box)
    paths = [p for p in cg.load(region)[0] if dem_resolution.inside(p, box).any()]
    paths.sort(key=lambda p: -len(p))
    inner = [p[dem_resolution.inside(p, box)] for p in paths]
    trees = [cKDTree(q) for q in inner]
    ends = [np.array([e for e in (p[0], p[-1]) if dem_resolution.inside(e[None], box)[0]]).reshape(-1, 2) for p in paths]
    reach = lambda a, t, m: len(a) > 0 and (t.query(a)[0] <= m).any()
    color = {}
    for i in range(len(paths)):  # longest first, a colour not used by a touching path, if possible not by a close one
        js = [j for j in color if reach(ends[i], trees[j], TOUCH_M) or reach(ends[j], trees[i], TOUCH_M)]
        close = [j for j in color if j not in js and reach(inner[i][::10], trees[j], CLOSE_M)]
        free = lambda used: [c for c in ZOOM_COLORS if c not in used]
        use = [color[j] for j in js]
        color[i] = next(iter(free(use + [color[j] for j in close])), None) or next(iter(free(use)), None) or min(ZOOM_COLORS, key=use.count)
    fig, ax = plt.subplots(figsize=size)
    h = dem_resolution.hillshade(z, 25.0)
    ax.imshow(h, cmap="gray", vmin=0, vmax=1.2, alpha=0.55, interpolation="bilinear",
              extent=((org[0] - 12.5) / 1000, (org[0] + 25.0 * z.shape[1] - 12.5) / 1000, (org[1] - 25.0 * z.shape[0] + 12.5) / 1000, (org[1] + 12.5) / 1000))
    for i, p in enumerate(paths):
        ax.plot(*(p / 1000).T, color=color[i], lw=0.7, solid_capstyle="round")
    e = np.concatenate(ends) / 1000
    ax.plot(*e.T, "o", mfc="white", mec="0.15", ms=2.2, mew=0.5, ls="")
    ax.plot([x0 / 1000, x0 / 1000 + 5], [y0 / 1000 - 0.8] * 2, color="black", lw=1.5, solid_capstyle="butt", clip_on=False)  # scale bar, below the map
    ax.text(x0 / 1000 + 5.4, y0 / 1000 - 0.8, "5 km", ha="left", va="center")
    ax.set(xlim=(x0 / 1000, x1 / 1000), ylim=(y0 / 1000, y1 / 1000), aspect="equal", xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"zoom {window}: {len(paths)} paths, {len(e)} ends, {len(set(color.values()))} colours")


def mask_figure(d, path, size=(4.2, 2.5)):
    """The mountain area of each range (UNEP-WCMC classes on 1 km cells) over the DEM of its departments."""
    fig = plt.figure(figsize=size)
    gs = fig.add_gridspec(2, 2, width_ratios=[275, 425], height_ratios=[200, 195], wspace=0.04, hspace=0.12)
    axes = {"alps": fig.add_subplot(gs[:, 0]), "pyrenees": fig.add_subplot(gs[0, 1])}
    lax = fig.add_subplot(gs[1, 1])
    lax.axis("off")
    for r, ax in axes.items():
        m = d["masks"][r]
        ny, nx = m["mask"].shape
        left, top, cell = (float(m[k]) / 1000 for k in ("left", "top", "cell"))
        img = np.zeros((ny, nx, 4))
        img[np.asarray(m["data"], float) > 0] = matplotlib.colors.to_rgba("0.85")
        img[m["mask"]] = matplotlib.colors.to_rgba(fs.REGION_COLOR[r])
        ax.imshow(img, extent=(left, left + nx * cell, top - ny * cell, top), interpolation="nearest")
        ax.set(aspect="equal", xticks=[], yticks=[])
        ax.set_title(NAME[r], loc="left", fontsize=plt.rcParams["font.size"])
        ax.spines[:].set_visible(False)
    lax.fill([], [], color="0.85", label="DEM of the departments")
    for r in REGIONS:
        lax.fill([], [], color=fs.REGION_COLOR[r], label=f"mountain area, {NAME[r]}")
    lax.legend(frameon=False, loc="center left")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def lengths_figure(d, path):
    """The paths of at least MIN_PATH_M, main branch (solid) against the strokes tried first (dashed): (a) the number of paths
    at least as long as L, (b) the share of the total length that lies in such paths."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.4), constrained_layout=True)
    for r in REGIONS:
        for folder, ls in ((cp.paths_folder(), "-"), (STROKES, fs.FIT_DASH)):
            km = np.sort(np.load(folder / f"paths_{r}.npz")["length"] / 1e3)
            km = km[km >= cp.MIN_PATH_M / 1e3][::-1]
            a.plot(km, np.arange(1, len(km) + 1), color=fs.REGION_COLOR[r], lw=fs.LW, ls=ls)
            b.plot(km, np.cumsum(km) / km.sum(), color=fs.REGION_COLOR[r], lw=fs.LW, ls=ls)
    a.plot([], [], color="black", lw=fs.LW, label="main branch")
    a.plot([], [], color="black", lw=fs.LW, ls=fs.FIT_DASH, label="strokes")
    for r in REGIONS:
        a.plot([], [], color=fs.REGION_COLOR[r], lw=fs.LW, label=NAME[r])
    a.set(xscale="log", yscale="log", xlabel="length $L$ (km)", ylabel="paths of length $\\geq L$")
    b.set(xscale="log", xlabel="length $L$ (km)", ylabel="share of the length in paths $\\geq L$")
    a.legend(frameon=False, loc="lower left")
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
        box = own_class(x)
        eps = np.array(box["eps"]) / 1000
        curve(c, eps, box["D"], col)
        curve(c, eps, box["inv_alpha_cohort"], col, ls=fs.FIT_DASH, shade=BAND_ALPHA / 2)
    at_guide(a, 1.0)
    at_guide(b, 0.0)
    for ax in (a, b):
        ax.axvline(ELBOW_KM, color=fs.GUIDE, lw=0.8, ls=fs.FIT_DASH, zorder=0)
    a.set(xlabel="$s$ (km)", ylabel=r"$\alpha^*(s)$", xscale="log")
    b.set(xlabel="$u$ (km)", ylabel=r"$C(u)=\langle\cos\Delta\theta(u)\rangle$", xscale="log")
    c.set(xlabel="$r$ (km)", ylabel=r"$D(r)$, $1/\alpha^*(s=r)$", xscale="log", xticks=[0.2, 0.5, 1.0, 2.0, 4.0], xticklabels=["0.2", "0.5", "1", "2", "4"])
    c.minorticks_off()
    a.legend(frameon=False, loc="lower left")
    c.plot([], [], color="black", lw=fs.LW, label="$D(r)$, box counting")
    c.plot([], [], color="black", lw=fs.LW, ls=fs.FIT_DASH, label=r"$1/\alpha^*(s=r)$")
    c.legend(frameon=False, loc="upper left")
    for ax, s in zip((a, b, c), "abc"):
        fs.letter(ax, s)
    fig.savefig(path)
    plt.close(fig)


def boxcount_figure(path, region="alps", length_km=35.0, sizes_km=(1.0, 4.0)):
    """How D(r) is read on one crest path (the one of the region whose length is closest to `length_km`): the grid cells that hold a
    sample at the two box sizes `sizes_km` (a, b), and N(eps) - 1 against eps with the local slope at the larger size (c)."""
    paths, z = cg.load(region)
    p = paths[int(np.argmin(np.abs(z["length"] / 1000 - length_km)))]
    bd = cg.boxdim
    ox, oy = bd.offsets()[0]
    x0, y0 = p.min(0)
    eps = bd.eps_grid()
    eps = eps[eps <= len(p) * 10.0 / bd.EPS_OVER_LEN]
    idx = [min(int(np.argmin(np.abs(eps - s * 1000))), len(eps) - 2) for s in sizes_km]  # grid sizes, the last with a neighbour on each side
    sizes_km = [eps[i] / 1000 for i in idx]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.3), gridspec_kw=dict(width_ratios=[1, 1, 1.15], wspace=0.25))
    for ax, e_km in zip(axes[:2], sizes_km):
        e = e_km * 1000
        cells = set(zip(*(((p - [x0, y0]) / e + [ox, oy]).astype(int).T)))
        for ix, iy in cells:
            ax.add_patch(Rectangle(((x0 + (ix - ox) * e) / 1000, (y0 + (iy - oy) * e) / 1000), e_km, e_km, fc="#E8E8E8", ec="#9A9A9A", lw=0.4))
        ax.plot(*(p[::5] / 1000).T, color=fs.REGION_COLOR[region], lw=0.8)
        ax.set(aspect="equal", xticks=[], yticks=[], title=rf"$\varepsilon={e_km:.1f}$ km: $N={len(cells)}$")
        ax.autoscale_view()
        ax.spines[:].set_visible(False)
    n = bd.count_many(np.ascontiguousarray(p), np.array([0, len(p)], np.int64), eps, bd.offsets())[0] - bd.END_BOX
    c = axes[2]
    c.plot(eps / 1000, n, "o", color="black", ms=2)
    k = idx[-1]
    for j in idx:
        c.plot(eps[j] / 1000, n[j], "o", color=OSM_COLOR, ms=4)
    slope = bd.local_slope(eps, n)[k]
    span = eps[[k - 1, k + 1]] / 1000
    c.plot(span, n[k] * (span / (eps[k] / 1000)) ** slope, color=OSM_COLOR, lw=1.2)
    c.annotate(r"slope $-D(r)$", (eps[k] / 1000, n[k]), xytext=(0.6, 0.78), textcoords="axes fraction", color=OSM_COLOR, arrowprops=dict(arrowstyle="-", color=OSM_COLOR, lw=0.5))
    c.set(xscale="log", yscale="log", xlabel=r"$\varepsilon$ (km)", ylabel=r"$N(\varepsilon)-1$", xticks=[0.2, 0.5, 1, 2, 4], xticklabels=["0.2", "0.5", "1", "2", "4"])
    c.minorticks_off()
    for ax, s in zip(axes, "abc"):
        fs.letter(ax, s, x=-0.04 if ax is not c else -0.2, y=1.14)
    fig.savefig(path)
    plt.close(fig)


# --- macros ---------------------------------------------------------------------------------------------------

def at_s(q, s, x):
    """The value and the band of the quote q ({"value", "band"} over the scales s) at the scale x, by interpolation in log s."""
    f = lambda y: float(np.interp(np.log(x), np.log(s[:len(y)]), y))
    return f(q["value"]), (f(q["band"][0]), f(q["band"][1]))


def own_class(x):
    """The box dimension of the longest length class that holds at least MIN_D_PATHS paths of the range (x: its geometry)."""
    return x["box"][max(x["box"], key=float)]


def window_mean(d, key, setting="base"):
    """Mean over the four windows of the OSM test numbers of `setting` ("old" for the curves of the old pipeline)."""
    rows = [w["old"] if setting == "old" else w["settings"][setting]["pieces"] for w in d["windows"].values()]
    return {k: float(np.mean([r[k] for r in rows])) for k in key}


def macros(d):
    m, c, p, g = {}, d["counts"], d["paths"], d["geometry"]
    m.update(StreamKm=f"{divides.STREAM_KM2:g}", DdMinKm=f"{divides.DD_MIN_M / 1000:g}", HrMin=f"{divides.HR_MIN_M:g}", EdgeM=f"{divides.EDGE_M:g}",
             TurnDeg=f"{cp.TURN_DEG:g}", DirectionM=f"{cp.DIRECTION_M:g}", MinPathKm=f"{cp.MIN_PATH_M / 1000:g}", SmoothM=f"{cp.SMOOTH_M:g}",
             StepM=f"{cp.STEP_M:g}", Support=f"{cg.SUPPORT:g}", MinPaths=count(cg.MIN_PATHS), NBoot=count(g["n_boot"]), MinDPaths=count(cg.MIN_D_PATHS),
             DClasses=", ".join(f"{k / 1000:g}" for k in cg.D_CLASSES_M[:-1]) + f" and {cg.D_CLASSES_M[-1] / 1000:g}",
             CellM=f"{ridges.CELL:g}", OsmBufM=f"{divides_osm.BUF_M:g}", OsmMinCrestKm=f"{divides_osm.MIN_CREST_M / 1000:g}", OsmMinCoverM=f"{divides_osm.MIN_COVER_M:g}",
             GainHundred=num(cp.spline_gain(100.0), 2), HalfGainM=count(round(float(np.interp(0.5, [cp.spline_gain(w) for w in GAIN_GRID], GAIN_GRID)), -1)),
             MtZHigh=count(mountains.Z_HIGH), MtZMid=count(mountains.Z_MID), MtZLow=count(mountains.Z_LOW), MtZFoot=count(mountains.Z_FOOT),
             MtSlopeMid=f"{mountains.SLOPE_MID:g}", MtSlopeLow=f"{mountains.SLOPE_LOW:g}", MtLer=count(mountains.LER),
             MtRadiusKm=f"{mountains.RADIUS * mountains.BLOCK_M / 1000:g}", MtBasinKm=count(mountains.BASIN_KM2), MtMinValid=percent(mountains.MIN_VALID), MtBlockCells=count(mountains.BLOCK),
             PaperDdKm=count(PAPER_DD_KM), PaperHrM=count(PAPER_HR_M), BoxShifts=count(cg.boxdim.N_OFFSETS), BoxRatio=count(cg.boxdim.EPS_OVER_LEN))
    for r in REGIONS:
        n, cc, pp, x, w, st, sw = NAME[r], c[r], p[r], g[r], d["whole"][r], d["strokes"][r], d["strokes_whole"][r]
        sel, o = cc["segment_selection"], pp["osm"]
        m.update({f"MaskAreaKm{n}": count(int(d["masks"][r]["mask"].sum() * float(d["masks"][r]["cell"]) ** 2 / 1e6)),
                  f"Departments{n}": ", ".join(geo.REGIONS[r])})
        m.update({f"Segments{n}": count(cc["segments"]), f"Selected{n}": count(sel["segments"]), f"SelectedKm{n}": count(sel["km"]),
                  f"DivideKm{n}": count(cc["divide_km"]), f"EdgeSegments{n}": count(sel["edge_segments"]),
                  f"EdgeSegmentShare{n}": percent(sel["edge_segment_share"], 2),
                  f"Paths{n}": count(pp["paths"]), f"PathsKm{n}": count(pp["km"]), f"PathsBeforeMin{n}": count(pp["paths_before_min"]),
                  f"PathsKmBeforeMin{n}": count(pp["km_before_min"]), f"Splits{n}": count(pp["splits"]), f"CycleChains{n}": count(pp["cycle_chains"]),
                  f"PathsMedianKm{n}": num(pp["km_quantiles"]["50"], 1), f"PathsNinetyKm{n}": num(pp["km_quantiles"]["90"], 1),
                  f"PathsMaxKm{n}": num(pp["km_max"], 0),
                  f"OpeningMedian{n}": num(pp["opening_median"], 2), f"EdgePaths{n}": count(pp["edge_paths"]),
                  f"EdgePathShare{n}": percent(pp["edge_path_share"], 1), f"EdgePathsKmShare{n}": percent(pp["edge_km_share"], 1),
                  f"NodataOneKm{n}": percent(pp["nodata_within_1km"], 1), f"NodataFiveKm{n}": percent(pp["nodata_within_5km"], 1),
                  f"MaskPathsShare{n}": percent(pp["mask_paths"] / pp["paths"]), f"MaskKmShare{n}": percent(pp["mask_km_share"]),
                  f"OsmKm{n}": count(pp["osm_points_km"]), f"OsmCrests{n}": count(pp["osm_crests"]), f"OsmCrestsLong{n}": count(pp["osm_crests_long"]),
                  f"OsmOne{n}": percent(o["one"]), f"OsmRecall{n}": num(o["recall"], 2), f"OsmPrecision{n}": num(o["precision"], 2),
                  f"OsmUncovered{n}": percent(o["uncovered"]),
                  f"WholeMaxKm{n}": num(w["km_max"], 0), f"WholeOsmOne{n}": percent(w["osm"]["one"]),
                  f"WholeOsmRecall{n}": num(w["osm"]["recall"], 2),
                  f"StrokesPaths{n}": count(st["paths"]), f"StrokesMedianKm{n}": num(st["km_median"], 1), f"StrokesMaxKm{n}": num(st["km_max"], 0),
                  f"StrokesWholeMedianKm{n}": num(sw["km_median"], 1), f"StrokesWholeMaxKm{n}": num(sw["km_max"], 0)})
        for k in run_paths.OVER_KM:
            m[f"PathsOver{OVER_NAME[k]}{n}"], m[f"WholeOver{OVER_NAME[k]}{n}"] = count(pp["over_km"][str(k)]), count(w["over_km"][str(k)])
        for S in cg.S_AT_M:
            if S <= x["s"][-1]:
                est(m, f"Alpha{n}{S_NAME[S]}", *at_s(x["alpha"], np.array(x["s"]), S))
        m[f"AlphaEndKm{n}"] = num(x["s"][-1] / 1000, 1)
        for S in cg.U_AT_M:
            est(m, f"Cos{n}{S_NAME[S]}", *at_s(x["cos"], np.array(x["u"]), S))
        box = own_class(x)
        eps = np.array(box["eps"])
        m[f"DPaths{n}"] = count(box["paths"])
        m[f"DClassKm{n}"] = count(max(float(k) for k in x["box"]) / 1000)
        m[f"DEndKm{n}"] = num(eps[-1] / 1000, 1)
        for S in cg.D_AT_M + (eps[-1],):
            name = S_NAME.get(S, "End")
            est(m, f"D{n}{name}", *at_s(box["D"], eps, S))
            est(m, f"InvAlpha{n}{name}", *at_s(box["inv_alpha_cohort"], eps, S))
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
    dpaths = " & ".join(f"{m['DPaths' + n]} ($\\geq{m['DClassKm' + n]}$~km)" for n in ("Alps", "Pyrenees"))
    rows = [row("divide segments", "Segments"), row("selected segments ($d_d$, HR)", "Selected"), row("selected length (km)", "SelectedKm"),
            "\\midrule",
            row("OSM crests of at least \\crOsmMinCrestKm~km", "OsmCrestsLong"), row("of them in exactly one path", "OsmOne"),
            row("recall of the OSM crests", "OsmRecall"), row("precision (a lower bound)", "OsmPrecision"),
            "\\midrule",
            row("crest paths", "Paths"), row("total length (km)", "PathsKm"), row("median length (km)", "PathsMedianKm"),
            row("90th percentile (km)", "PathsNinetyKm"), row("longest (km)", "PathsMaxKm"),
            *[row(f"paths of at least {k}~km", "PathsOver" + OVER_NAME[k]) for k in run_paths.OVER_KM], row("median opening", "OpeningMedian"),
            row("splits at a turn", "Splits"), row("paths touching the data edge", "EdgePathShare"), f"paths for $D$ & {dpaths} \\\\"]
    return "\n".join(["\\begin{table}[H]", "\\centering\\small",
                      "\\caption{The crests of the two ranges: divide network, test against OpenStreetMap, crest paths of at least \\crMinPathKm~km. "
                      "The OSM test is on the whole range; the precision is a lower bound, the OSM crests being incomplete.}",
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
    map_figure(d, FIGURES / "crests_map_slide.pdf", osm=False, size=(4.2, 2.5), box=dem_resolution.WINDOWS["alps1"][1], raster=False)
    zoom_figure(FIGURES / "crests_zoom_slide.pdf")
    mask_figure(d, FIGURES / "crests_mask_slide.pdf")
    lengths_figure(d, FIGURES / "crests_lengths.pdf")
    geometry_figure(d, FIGURES / "crests_geometry.pdf")
    boxcount_figure(FIGURES / "crests_boxcount_slide.pdf")
    m = macros(d)
    assert all(k.isalpha() for k in m), [k for k in m if not k.isalpha()]
    GENERATED.mkdir(exist_ok=True)
    (GENERATED / "crests_macros.tex").write_text("".join(f"\\newcommand{{\\cr{k}}}{{{v}}}\n" for k, v in sorted(m.items())))
    (GENERATED / "crests_table.tex").write_text(table(m))
    (GENERATED / "crests_osmtest_table.tex").write_text(osm_table(d))
    print(f"{len(m)} macros, 5 figures and 2 tables in {FIGURES.parent}")


if __name__ == "__main__":
    main()
