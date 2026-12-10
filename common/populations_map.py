"""Map figure for the motion and groups papers: where in France the flights of each terrain class take off.

(a) the Hammond class map (lowland / low mountains / high mountains, 200 m grid, drawn every STEP-th cell);
(b)-(e) take-off density (hexbin, log colour) of lowland, low-mountain, high-mountain and mixed (purity < 0.8) flights,
over a light outline of the class map. Take-offs are lat0/lon0 of common/populations.parquet, converted to Lambert-93.
Flights outside the mainland window (Corsica, abroad, no take-off position) are not drawn; their count is printed.

    common/memguard.sh 4 uv run --with pandas --with pyarrow --with pyproj --with matplotlib python common/populations_map.py
    common/memguard.sh 3 uv run --with pyproj python common/populations_map.py --departure     # the frozen figure: only the flights with a departure (the population the paper measures)

With --departure the panels (b)-(d) draw the flights that have a departure (departure_3km.parquet, the table of the frozen pipeline; their counts are the per-terrain flight counts
of the paper), and (e) the mixed flights, which are not measured; the figure goes to analyses/motion/paper/out/freeze/figures/map_populations.pdf.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.palette import REGION, TERRAIN  # noqa: E402

LAB = Path(__file__).resolve().parents[1]
TABLE = Path("/Volumes/SSD_DATA/xc-lab/populations/hammond200_purity/populations.parquet")
MAP = Path("/Volumes/SSD_DISANTE/xc-lab/terrain/hammond_200m/hammond_200m.npz")
OUT = LAB / "analyses/motion/paper/figures/map_populations.pdf"
OUT_FREEZE = LAB / "analyses/motion/paper/out/freeze/figures/map_populations.pdf"
DEPARTURE = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80_extra/departure_3km.parquet")  # analyses/motion/paper/departure.py
STEP = 3  # draw every 3rd cell (600 m)
XLIM, YLIM = (90e3, 1.10e6), (6.03e6, 7.12e6)  # mainland France in Lambert-93 (m); Corsica is cut
PANELS = [("lowland", "Lowland", TERRAIN["lowland"]), ("low mountains", "Low mountains", TERRAIN["low"]),
          ("high mountains", "High mountains", TERRAIN["high"]), ("mixed", "Mixed", REGION["pyrenees"])]


def takeoffs():
    """Per-flight table with Lambert-93 take-off x, y (NaN without position) and in_window flag."""
    from pyproj import Transformer

    d = pd.read_parquet(TABLE, columns=["flight_id", "lat0", "lon0", "profile_80", "closed", "region"])
    x, y = np.full(len(d), np.nan), np.full(len(d), np.nan)
    ok = d.lat0.between(40, 52).to_numpy() & d.lon0.between(-6, 10).to_numpy()
    x[ok], y[ok] = Transformer.from_crs(4326, 2154, always_xy=True).transform(d.lon0.to_numpy()[ok], d.lat0.to_numpy()[ok])
    d["x"], d["y"] = x, y
    d["in_window"] = (d.x.between(*XLIM) & d.y.between(*YLIM)).to_numpy()
    return d


def measured(d):
    """The flights of `d` that have a departure (departure_3km.parquet), plus the mixed flights (not measured, so not in that table) for panel (e)."""
    t = pd.read_parquet(DEPARTURE, columns=["flight_id", "t_dep"])
    dep = set(t.loc[t["t_dep"].notna(), "flight_id"].astype(np.int64))
    d = d.assign(has_departure=d["flight_id"].astype(np.int64).isin(dep).to_numpy())
    return d[d.has_departure | (d.profile_80 == "mixed")].reset_index(drop=True)


def counts(d):
    """{profile: (n flights, n drawn)} for the four panels."""
    return {p: (int((d.profile_80 == p).sum()), int(((d.profile_80 == p) & d.in_window).sum())) for p, _, _ in PANELS}


def class_grid():
    """Coarse class grid (rows from the north) and its Lambert-93 extent (left, right, bottom, top).
    0 outside the DEM / unknown, 1 plains, 2 hills, 3 low mountains, 4 high mountains."""
    m = np.load(MAP)
    cls = np.where(m["valid"], m["cls"], 0)[::STEP, ::STEP]
    cell = float(m["cell"])
    x0, y0 = float(m["x0"]), float(m["y0"])
    ext = (x0, x0 + cls.shape[1] * STEP * cell, y0 - cls.shape[0] * STEP * cell, y0)
    return cls.astype(np.uint8), ext


def tint(c, w):
    """Colour c mixed with white (w = share of white)."""
    return tuple((1 - w) * np.array(to_rgb(c)) + w)


def scalebar(ax, km=100):
    x, y = XLIM[0] + 5e3, 6.33e6
    ax.plot([x, x + km * 1e3], [y, y], color="k", lw=2, solid_capstyle="butt")
    ax.text(x + km * 500, y + 12e3, f"{km} km", ha="center", va="bottom", fontsize=7)


def make_figure(d, out=OUT):
    cls, ext = class_grid()
    fig = plt.figure(figsize=(7.2, 3.75))
    # square-ish panels: (a) 3.45 in, (b)-(e) 1.8 in each (France spans 1010 x 1090 km)
    a = fig.add_axes([0.0, 0.0, 3.45 / 7.2, 3.45 / 3.75])
    # (a) class map, light colours, outside the DEM white
    cols = [(1, 1, 1, 0), tint(TERRAIN["lowland"], 0.55) + (1,), TERRAIN["lowland"] and to_rgb(TERRAIN["lowland"]) + (1,),
            to_rgb(TERRAIN["low"]) + (1,), to_rgb(TERRAIN["high"]) + (1,)]
    a.imshow(cls, cmap=ListedColormap(cols), vmin=-0.5, vmax=4.5, extent=ext, interpolation="nearest", alpha=0.55, zorder=1)
    for lab, (x, y), ha in [("Alps", (990e3, 6.48e6), "center"), ("Pyrenees", (470e3, 6.19e6), "center"),
                            ("Massif\nCentral", (720e3, 6.46e6), "center"), ("Jura", (925e3, 6.64e6), "center"),
                            ("Vosges", (994e3, 6.80e6), "center")]:
        a.text(x, y, lab, fontsize=7, ha=ha, va="center", style="italic", color="k", zorder=5)
    a.set_title("(a) Relief class (Hammond, 200 m)", fontsize=8, loc="left", pad=-8)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, alpha=0.55, ec="none")
               for c in (tint(TERRAIN["lowland"], 0.55), TERRAIN["lowland"], TERRAIN["low"], TERRAIN["high"])]
    a.legend(handles, ["Lowland: plains", "Lowland: hills", "Low mountains", "High mountains"], loc="lower right", fontsize=7, frameon=False, bbox_to_anchor=(1.02, 0.0))
    scalebar(a)
    axes = [a]
    # relief backdrop for (b)-(e): the class map in three light greys (lowland lightest), outside the DEM white
    greys = ListedColormap([(1, 1, 1, 0), "#f0f0f0", "#f0f0f0", "#d6d6d6", "#bababa"])
    cn = counts(d)
    for k, (prof, name, color) in enumerate(PANELS):
        w, h = 1.82 / 7.2, 1.82 / 3.75
        ax = fig.add_axes([3.55 / 7.2 + (k % 2) * (w + 0.003), (1 - k // 2) * h, w, h * 0.93])
        ax.imshow(cls, cmap=greys, vmin=-0.5, vmax=4.5, extent=ext, interpolation="nearest", zorder=1)
        s = d[(d.profile_80 == prof) & d.in_window]
        cmap = LinearSegmentedColormap.from_list(prof, [tint(color, 0.45), color, tuple(0.5 * np.array(to_rgb(color)))])
        ax.hexbin(s.x, s.y, gridsize=36, extent=(*XLIM, *YLIM), bins="log", mincnt=1, cmap=cmap, linewidths=0, zorder=2)
        ax.set_title(f"({'bcde'[k]}) {name}: {cn[prof][0]:,}"   # the mixed flights are not measured: the caption says so (a longer title is cut at the figure edge)
                     , fontsize=7.5, loc="left")
        axes.append(ax)
    for ax in axes:
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return cn


if __name__ == "__main__":
    d = takeoffs()
    freeze = "--departure" in sys.argv
    if freeze:
        d = measured(d)
    cn = make_figure(d, OUT_FREEZE if freeze else OUT)
    print(f"flights in the table: {len(d)}")
    for p, (n, drawn) in cn.items():
        print(f"{p}: {n} flights, {drawn} drawn (take-off in the mainland window)")
    print(f"written {OUT_FREEZE if freeze else OUT}")
