"""2D thermal planes (two heights) and climbing-time density, over the IGN map of cell 190/1306.

Usage: python fig_planes2d.py            -> prints crossings per height level (to choose the heights)
       python fig_planes2d.py 600,1400   -> writes fig/planes2d.png and fig/density_map.png
"""
import json
import sys
from pathlib import Path

from common import *  # noqa: F403  (viewer store, load_day, height_levels)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "fig"
TP = Path("/Volumes/SSD_DATA/xc-viewer-data/paragliders/derived/viewer/thermal-planes")
MAP = TP / "imagery" / "84df829c462cf6ff2dbb51236642a99cb917aef3465b9e88551dd91ab4aa4015.png"  # Plan IGN + contours, cell
DAY = "2020-07-25"
plt.rcParams.update({"font.size": 22, "axes.titlesize": 24})

store = thermal_store.load_store()
cell = [c for c in store.cells() if (c.ix, c.iy) == (190, 1306)][0]
west, south = cell.bounds[0], cell.bounds[1]
import os
from datetime import timedelta
if os.environ.get("SUMMER"):  # pool 1 Jun - 31 Aug of that year, 08:00-19:00 Paris each day
    y = int(os.environ["SUMMER"])
    days = [date(y, 6, 1) + timedelta(k) for k in range(92)]
    start, end = local_bounds(days[0])[0], local_bounds(days[-1])[1] - 1e-6
    plane = store.read_plane(cell, start, end, segmentation.current().key)
    pts = plane.points
    pts = pts.loc[in_windows(pts.utc, wall_windows(days, (8.0, 19.0)))]
else:
    pts, plane, nvis = load_day(store, cell, DAY)
lv = height_levels(cell.max_agl_m)
bg = np.asarray(Image.open(MAP).convert("RGB").resize((1000, 1000)))


def show_map(ax):
    ax.imshow(bg, extent=(0, 5, 0, 5), origin="upper", alpha=0.75)
    ax.set(xlim=(0, 5), ylim=(0, 5), xlabel="east (km)", ylabel="north (km)")
    ax.set_aspect("equal")


if len(sys.argv) == 1:
    counts = pts.groupby("level").size()
    for level, n in counts.items():
        if int(level) % 10 == 0:
            print(f"z={lv[int(level)]:.0f} m: {n} crossings")
    sys.exit()

heights = [float(h) for h in sys.argv[1].split(",")]
fig, axs = plt.subplots(1, len(heights), figsize=(6.4 * len(heights), 6.6))
for ax, h in zip(axs, heights):
    level = int(np.argmin(abs(lv - h)))
    p = pts.loc[pts.level == level]
    show_map(ax)
    ax.scatter((p.x - west) / 1000, (p.y - south) / 1000, s=26 if os.environ.get("SUMMER") else 60, color="#1f5fbf", edgecolors="white", linewidths=0.3, alpha=0.85)
    nf = len(p[["discipline", "flight_id"]].drop_duplicates())
    ax.set_title(f"{lv[level]:.0f} m above ground")
    print(f"z={lv[level]:.0f}: {len(p)} crossings, {nf} flights")
fig.tight_layout()
fig.savefig(OUT / ("planes2d_summer.png" if os.environ.get("SUMMER") else "planes2d.png"), dpi=110)

z = np.load(TP / "thermal-duration.npz")
grids = json.loads(str(z["grids"]))
i = next(k for k, g in enumerate(grids) if g["key"] == "cell/190/1306/own")
n = int(round((grids[i]["bounds"][2] - grids[i]["bounds"][0]) / grids[i]["step"]))
img = np.zeros(n * n)
np.add.at(img, z[f"flat_{i}"].astype(np.int64), z[f"seconds_{i}"])
hkm2 = img.reshape(n, n) / 3600 / (0.05 * 0.05)
fig, ax = plt.subplots(figsize=(7.8, 6.6))
show_map(ax)
v = hkm2[hkm2 > 0]
im = ax.imshow(np.where(hkm2 > 0, hkm2, np.nan), origin="lower", extent=(0, 5, 0, 5), cmap="magma_r", alpha=0.8,
               norm=LogNorm(vmin=np.percentile(v, 20), vmax=np.percentile(v, 99.9)))
ax.set_title("all dates")
fig.colorbar(im, ax=ax, shrink=0.9, label="h/km²")
fig.tight_layout()
fig.savefig(OUT / "density_map.png", dpi=110)
