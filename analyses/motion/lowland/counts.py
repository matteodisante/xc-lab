"""Counts of plain and hill flights, by department of the takeoff, and the map of where they fly.

Reads `flights.parquet` of run_terrain.py; writes counts.json, counts.md and map_midpoints.{pdf,png} into out/terrain/.
Plain: at least 90% of the route below 300 m; hill: at least 90% in [300, 800) m (run_terrain.classify).
Map: the half-route points of each class as faint dots under a Gaussian density (2 km histogram smoothed with sigma 10 km),
filled where it encloses 95% of the class's flights, lines at the regions enclosing 50% (solid), 80% (dashed) and 95% (dotted).

    python -m analyses.motion.lowland.counts
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter

from analyses.motion.decomposition import selection
from analyses.motion.lowland import regions, terrain
from analyses.motion.lowland.run_terrain import CACHE

OUT = Path(__file__).resolve().parent / "out/terrain"
CLASSES = ("plain", "hill")
COLOUR = {"plain": "#8fd18f", "hill": "#1b6b3a"}
POP_COLOUR = {**COLOUR, "coast": "#c2a35a"}
LEVELS = ((0.5, "-"), (0.8, "--"), (0.95, ":"))
HIST_M, SIGMA_M = 2000.0, 10000.0
GAP_KM = 6.0  # a region label sits this far above the top edge of the bounding box of its largest contour
MIN_SITE_FLIGHTS = 5 # a site with fewer flights says nothing about its median


def summary(g):
    return dict(flights=int(len(g)), pilots=int(g["pilot"].nunique()), blocks=int(g.loc[g["block"] >= 0, "block"].nunique()),
                hours=round(float(g["T_s"].sum() / 3600), 1))


def top_names(g, n=3):
    return [[k, int(v)] for k, v in g["takeoff"].fillna("").value_counts().head(n).items()]


def tables(df):
    out = {"all candidates": summary(df)}
    out["classes"] = {c: summary(df[df["cls"] == c]) for c in CLASSES}
    out["none"] = summary(df[df["cls"] == "none"])
    out["departments"], out["coast_border_sites"] = {}, {}
    for c in CLASSES:
        g = df[df["cls"] == c]
        rows = []
        for dept, h in g.groupby(g["dept"].fillna("?")):
            rows.append(dict(dept=dept, **summary(h), top_takeoffs=top_names(h)))
        out["departments"][c] = sorted(rows, key=lambda r: -r["flights"])
        site = g.assign(takeoff=g["takeoff"].fillna("")).groupby(["takeoff", g["dept"].fillna("?")])
        s = site.agg(flights=("flight_id", "size"), median_near_nodata=("near_nodata", "median")).reset_index()
        s = s[s["flights"] >= MIN_SITE_FLIGHTS].sort_values("median_near_nodata", ascending=False).head(20)
        out["coast_border_sites"][c] = s.round(3).to_dict("records")
    return out


def markdown(t):
    lines = ["# Terrain classes of the candidate flights", "",
             "Plain: at least 90% of the route below 300 m; hill: at least 90% in [300, 800) m.", "",
             f"All candidates: {t['all candidates']}", ""]
    for c in CLASSES:
        lines += [f"## {c}: {t['classes'][c]}", "", "| dept | flights | pilots | blocks | hours | top takeoffs |", "|---|---|---|---|---|---|"]
        for r in t["departments"][c]:
            names = "; ".join(f"{k} ({v})" for k, v in r["top_takeoffs"])
            lines.append(f"| {r['dept']} | {r['flights']} | {r['pilots']} | {r['blocks']} | {r['hours']} | {names} |")
        lines += ["", f"Takeoff sites (at least {MIN_SITE_FLIGHTS} flights) with the highest median share of the route within "
                  f"{terrain.NEAR_M / 1000:g} km of no data (coast or border):", "", "| takeoff | dept | flights | median share |", "|---|---|---|---|"]
        lines += [f"| {r['takeoff']} | {r['dept']} | {r['flights']} | {r['median_near_nodata']} |" for r in t["coast_border_sites"][c]]
        lines.append("")
    return "\n".join(lines)


def density(x, y, extent, levels=LEVELS):
    """Density on a HIST_M grid (counts smoothed with a Gaussian of SIGMA_M) and the levels enclosing each share of the points."""
    x0, x1, y0, y1 = extent
    h, xe, ye = np.histogram2d(x, y, bins=[np.arange(x0, x1 + HIST_M, HIST_M), np.arange(y0, y1 + HIST_M, HIST_M)])
    d = gaussian_filter(h, SIGMA_M / HIST_M).T  # rows = y
    srt = np.sort(d.ravel())[::-1]
    cum = np.cumsum(srt) / srt.sum()
    thr = {p: srt[min(np.searchsorted(cum, p), len(srt) - 1)] for p in (l if np.isscalar(l) else l[0] for l in levels)}
    return d, thr, (xe[0] + HIST_M / 2, xe[-1] - HIST_M / 2, ye[0] + HIST_M / 2, ye[-1] - HIST_M / 2)


def outline(grid, block=50):
    """Share of land (data and not exactly 0 m) in blocks of 5 km (50 cells): its edge is the coast, and the border where the
    DEM tiles stop (in steps of 25 km, the tiles reach past the border)."""
    ny, nx = grid.z.shape
    ny, nx = ny // block * block, nx // block * block
    rows = [(np.isfinite(z := np.asarray(grid.z[i:i + block, :nx])) & (z != 0)).reshape(1, block, nx // block, block).mean(axis=(1, 3))[0]
            for i in range(0, ny, block)]
    return np.array(rows)


def base_map(ax, grid):
    """Alps and Pyrenees masks in grey, the land edge of the DEM, equal aspect in km; returns the extent (m) of the grid."""
    for r, (m, left, top, cell) in selection.load_masks().items():
        ax.imshow(np.where(m, 1.0, np.nan), extent=[left / 1e3, (left + m.shape[1] * cell) / 1e3, (top - m.shape[0] * cell) / 1e3, top / 1e3],
                  cmap="Greys", vmin=0, vmax=3.5, interpolation="nearest", zorder=0)
    share = outline(grid)
    bx = 5.0
    ax.contour(grid.west / 1e3 + bx / 2 + bx * np.arange(share.shape[1]), grid.north / 1e3 - bx / 2 - bx * np.arange(share.shape[0]), share,
               levels=[0.5], colors="0.45", linewidths=0.6, zorder=1)
    extent = (grid.west, grid.west + grid.z.shape[1] * grid.cell, grid.north - grid.z.shape[0] * grid.cell, grid.north)
    ax.set_aspect("equal")
    ax.set_xlim(extent[0] / 1e3, extent[1] / 1e3)
    ax.set_ylim(extent[2] / 1e3, extent[3] / 1e3)
    ax.set_xlabel("Lambert-93 x (km)")
    ax.set_ylabel("Lambert-93 y (km)")
    return extent


def draw_map(df, grid, path):
    fig, ax = plt.subplots(figsize=(9, 9))
    extent = base_map(ax, grid)
    for c in CLASSES:
        g = df[df["cls"] == c]
        x, y = g["mid_x"].to_numpy(), g["mid_y"].to_numpy()
        ax.plot(x / 1e3, y / 1e3, ".", ms=1.2, color=COLOUR[c], alpha=0.12, mew=0, zorder=2, rasterized=True)
        d, thr, (a, b, e, f) = density(x, y, extent)
        gx, gy = np.linspace(a, b, d.shape[1]) / 1e3, np.linspace(e, f, d.shape[0]) / 1e3
        ax.contourf(gx, gy, d, levels=[thr[0.95], d.max() * 2], colors=[COLOUR[c]], alpha=0.35, zorder=3)
        for p, ls in LEVELS:
            ax.contour(gx, gy, d, levels=[thr[p]], colors=[COLOUR[c]], linestyles=ls, linewidths=1.1, zorder=4)
    n = {c: int((df["cls"] == c).sum()) for c in CLASSES}
    classes = [Patch(facecolor=COLOUR[c], alpha=0.6, label=f"{c} (n = {n[c]})") for c in CLASSES]
    styles = [Line2D([], [], color="0.2", ls=ls, label=f"encloses {int(p * 100)}%") for p, ls in LEVELS]
    grey = [Patch(facecolor="0.8", label="Alps, Pyrenees masks")]
    ax.legend(handles=classes + styles + grey, loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"), dpi=200)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def region_tables(df):
    """Per population and region of regions.py: flights, pilots, blocks, hours, median route length and duration."""
    out = {}
    for label, g in df.groupby("label"):
        if label == regions.NONE:
            continue
        pop, name = label.split("/")
        out.setdefault(pop, {})[name] = dict(summary(g), median_L_km=round(float(g["L_km"].median()), 1),
                                             median_T_s=round(float(g["T_s"].median())))
    pops = df[df["label"] != regions.NONE].groupby(df["label"].str.split("/").str[0])
    return dict(regions=out, populations={p: summary(g) for p, g in pops},
                other={p: out.get(p, {}).get("other", {}).get("flights", 0) for p in ("plain", "hill")},
                coast_depts=regions.REGIONS["coast"]["coast"])


def region_markdown(r):
    lines = ["", "# Populations and regions", "", "Rules in regions.py: coast, then plain (not coast), then hill (at most 10% in the masks).", ""]
    for p, regs in r["regions"].items():
        lines += [f"## {p}: {r['populations'][p]}", "", "| region | flights | pilots | blocks | hours | median L (km) | median T (s) |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {k} | {v['flights']} | {v['pilots']} | {v['blocks']} | {v['hours']} | {v['median_L_km']} | {v['median_T_s']} |"
                  for k, v in sorted(regs.items(), key=lambda kv: -kv[1]["flights"])]
        lines.append("")
    lines += [f"Flights in no region (other): {r['other']}", "", f"Coastal departments: {', '.join(r['coast_depts'])}", ""]
    return "\n".join(lines)


def draw_regions_map(df, grid, path):
    fig, ax = plt.subplots(figsize=(9, 9))
    extent = base_map(ax, grid)
    other = df["label"].str.endswith("/other")
    ax.plot(df.loc[other, "mid_x"] / 1e3, df.loc[other, "mid_y"] / 1e3, ".", ms=2, color="0.5", alpha=0.35, mew=0, zorder=2,
            rasterized=True)
    shift = {}  # (km) nudges of a label from the top edge of its largest contour, to keep two names apart
    for pop, regs in regions.REGIONS.items():
        for name in regs:
            g = df[df["label"] == f"{pop}/{name}"]
            if len(g) < 10:
                continue
            x, y = g["mid_x"].to_numpy(), g["mid_y"].to_numpy()
            col = POP_COLOUR[pop]
            ax.plot(x / 1e3, y / 1e3, ".", ms=1.2, color=col, alpha=0.12, mew=0, zorder=2, rasterized=True)
            d, thr, (a, b, e, f) = density(x, y, extent, levels=(0.8,))
            gx, gy = np.linspace(a, b, d.shape[1]) / 1e3, np.linspace(e, f, d.shape[0]) / 1e3
            cs = ax.contour(gx, gy, d, levels=[thr[0.8]], colors=[col], linewidths=1.6, zorder=4)
            segs = [v for v in cs.allsegs[0] if len(v) > 2]
            big = max(segs, key=lambda v: abs(np.dot(v[:, 0], np.roll(v[:, 1], 1)) - np.dot(v[:, 1], np.roll(v[:, 0], 1))))  # largest enclosed area
            dx, dy = shift.get(name, (0, 0))
            ax.text((big[:, 0].min() + big[:, 0].max()) / 2 + dx, big[:, 1].max() + GAP_KM + dy, f"{name.capitalize() if name == 'coast' else name} (n = {len(g)})",
                    fontsize=8, ha="center", va="bottom", zorder=5, color="0.1" if pop != "hill" else "#0d3d22",
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
    ax.legend(handles=[Patch(facecolor=POP_COLOUR[p], alpha=0.7, label=f"{p}: 80% contour of each region") for p in POP_COLOUR]
              + [Line2D([], [], ls="", marker=".", color="0.55", label="other (no region)"), Patch(facecolor="0.8", label="Alps, Pyrenees masks")],
              loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"), dpi=200)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def main(folder=CACHE):
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(folder / "flights.parquet")
    df["label"] = regions.assign(df)
    t = tables(df)
    t.update(region_tables(df))
    (OUT / "counts.json").write_text(json.dumps(t, indent=1))
    (OUT / "counts.md").write_text(markdown(t) + region_markdown(t))
    grid = terrain.load()
    draw_map(df, grid, OUT / "map_midpoints")
    draw_regions_map(df, grid, OUT / "map_regions")
    print(json.dumps({"all": t["all candidates"], **t["classes"], "none": t["none"]}))


if __name__ == "__main__":
    main()
