"""Figures for the Cesar update deck: climbing-time density (viewer product) and HRV cloud images.

density.png: Alps region, climbing time per area (h/km^2), all dates, both disciplines, from the viewer's
thermal-duration.npz (own source), coarsened to 500 m; right panel: the 5 km cell of the 3D figure at 50 m.
hrv.png: Meteosat SEVIRI HRV reflectance over the high-mountains cell, one summer day, four times.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

OUT = Path(__file__).resolve().parent.parent / "fig"
NPZ = Path("/Volumes/SSD_DATA/xc-viewer-data/paragliders/derived/viewer/thermal-planes/thermal-duration.npz")
CLOUDS = Path("/Volumes/SSD_DATA/soaring-data/clouds/hrv")
plt.rcParams.update({"font.size": 15, "axes.titlesize": 16})


def grid(z, grids, key):
    i = next(k for k, g in enumerate(grids) if g["key"] == key)
    g = grids[i]
    x0, y0, x1, y1 = g["bounds"]
    step = g["step"]
    nx, ny = int(round((x1 - x0) / step)), int(round((y1 - y0) / step))
    flat, sec = z[f"flat_{i}"], z[f"seconds_{i}"]
    assert flat.max() < nx * ny, (flat.max(), nx, ny)
    img = np.zeros(nx * ny)
    np.add.at(img, flat.astype(np.int64), sec)
    return img.reshape(ny, nx), g


def density():
    z = np.load(NPZ)
    grids = json.loads(str(z["grids"]))
    cells = [g for g in grids if g["key"].startswith("cell/") and g["key"].endswith("/own")
             and g["metadata"]["terrain"].lower().startswith("high")]
    cells.sort(key=lambda g: -g["metadata"]["visiting_flights"])
    for g in cells:
        print(g["key"], g["metadata"]["visiting_flights"], round(g["metadata"]["ground_m"]))
    cell_key = sys.argv[1] if len(sys.argv) > 1 else cells[0]["key"]

    reg, g = grid(z, grids, "region/Alps/own")
    f = 10  # 50 m -> 500 m
    ny, nx = (reg.shape[0] // f) * f, (reg.shape[1] // f) * f
    coarse = reg[:ny, :nx].reshape(ny // f, f, nx // f, f).sum(axis=(1, 3))
    hkm2 = coarse / 3600 / (0.5 * 0.5)
    x0, y0, x1, y1 = g["bounds"]
    print("Alps total climbing hours:", round(reg.sum() / 3600))

    cimg, cg = grid(z, grids, cell_key)
    chkm2 = cimg / 3600 / (0.05 * 0.05)
    cx0, cy0, cx1, cy1 = cg["bounds"]
    print("cell", cell_key, "hours:", round(cimg.sum() / 3600))

    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 7.2), gridspec_kw={"width_ratios": [1.15, 1]})
    norm = lambda v: LogNorm(vmin=max(np.percentile(v[v > 0], 5), 1e-3), vmax=np.percentile(v[v > 0], 99.9))
    ext = [x0 / 1e3, x0 / 1e3 + nx * 0.05, y0 / 1e3, y0 / 1e3 + ny * 0.05]
    im = a.imshow(np.where(hkm2 > 0, hkm2, np.nan), origin="lower", extent=ext, cmap="magma_r", norm=norm(hkm2))
    a.add_patch(plt.Rectangle((cx0 / 1e3, cy0 / 1e3), 5, 5, fill=False, ec="tab:cyan", lw=3))
    a.set_xlim(860, 1060)
    a.set_title("French Alps, 500 m pixels")
    a.set_xlabel("east (km, Lambert-93)")
    a.set_ylabel("north (km)")
    fig.colorbar(im, ax=a, shrink=0.85, label="climbing time (h/km²)")
    im2 = b.imshow(np.where(chkm2 > 0, chkm2, np.nan), origin="lower", cmap="magma_r", norm=norm(chkm2),
                   extent=[0, 5, 0, 5])
    b.set_title("one 5 km cell (cyan square), 50 m pixels")
    b.set_xlabel("east (km)")
    b.set_ylabel("north (km)")
    fig.colorbar(im2, ax=b, shrink=0.85, label="climbing time (h/km²)")
    fig.tight_layout()
    fig.savefig(OUT / "density.png", dpi=130)


def hrv(cell="low_mountains", day="2020-07-25", hours=("09:30", "11:30")):
    """HRV over the low-mountain satellite cell; it contains the 5 km viewer cell 190/1306 of the 3D figure."""
    import xarray as xr
    from pyproj import Transformer
    ds = xr.open_dataset(CLOUDS / cell / day[:4] / f"{day}.nc")
    geos = "+proj=geos +lon_0=9.5 +h=35785831 +a=6378169 +rf=295.488065897014"
    tr = Transformer.from_crs("EPSG:4326", geos, always_xy=True)
    bx, by = tr.transform([6.125, 6.375, 6.375, 6.125, 6.125], [45.625, 45.625, 45.875, 45.875, 45.625])
    l93 = Transformer.from_crs("EPSG:2154", geos, always_xy=True)
    vx, vy = l93.transform([950000, 955000, 955000, 950000, 950000], [6530000, 6530000, 6535000, 6535000, 6530000])
    x, y = ds.x.values, ds.y.values
    dx, dy = np.diff(x).mean(), np.diff(y).mean()
    ext = [x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2]
    fig, axs = plt.subplots(1, len(hours), figsize=(15, 6.6))
    for ax, h in zip(axs, hours):
        r = ds.reflectance.sel(time=np.datetime64(f"{day}T{h}"), method="nearest")
        im = ax.imshow(r.values, origin="lower", extent=ext, cmap="gray", vmin=5, vmax=50, interpolation="nearest")
        ax.plot(bx, by, color="orange", lw=3)
        ax.plot(vx, vy, color="tab:cyan", lw=3.5)
        hh, mm = str(r.time.values)[11:13], str(r.time.values)[14:16]
        ax.set_title(f"{int(hh) + 2:02d}:{mm} Paris time")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axs, shrink=0.72, label="reflectance (%): white = cloud")
    fig.savefig(OUT / "hrv.png", dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    density()
    hrv()
