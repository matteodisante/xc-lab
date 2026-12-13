"""Slide 5: cumuli and climbing pilots on a ground map (Lambert-93, km). Writes fig/overlay_parallax.png.

For each image time: left panel the HRV image, right panel the clouds (reflectance above CLOUD %) shaded by
in how many of the images at 0, -5, -10, -15 min they appear, with one hollow circle per climb at its top, for climbs whose top falls 15 min before the image.

Parallax: the satellite (0 N, 9.5 E, 35786 km up) sees a cloud top at height H along an oblique line, so the
cloud appears displaced away from the satellite by H * tan(viewing zenith angle). We move every pixel back by
that vector, computed once at the centre of the area (it varies little over 50 km).
H = cloud-top height. Cloud base from the pilots: 95th percentile of climb altitudes, about 2.7 km; plus 0.5 km
of cloud depth -> H = 3.2 km (+-0.5 km moves the clouds by +-0.65 km, under a pixel).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer

OUT = Path(__file__).resolve().parent.parent / "fig"
DAY = "2020-07-25"
UTC_TIMES = ("09:30", "10:00")  # Paris 11:30 and 12:00, the two highest-contrast images of the day
H = 3200.0  # cloud-top height above sea level, m
CLOUD = 25.0  # reflectance (%) above which a pixel is drawn as cloud
MIN_GAIN = 100.0  # a climb counts if it gains at least this, m
WINDOW = "15min"  # climbs whose top is at most this long before the image
X0, Y0 = 940.0, 6510.0  # local origin of the axes, km (Lambert-93)
XL, YL = (-6, 32), (-16, 34)  # zoom on the pilots, km
plt.rcParams.update({"font.size": 18})
SHADES = matplotlib.colors.ListedColormap(["#dbe4ee", "#a9bdd3", "#6f8fb3", "#34557d"])  # cloud in 1, 2, 3, 4 images

ds = xr.open_dataset(f"/Volumes/SSD_DATA/soaring-data/clouds/hrv/low_mountains/2020/{DAY}.nc")
GEOS = "+proj=geos +lon_0=9.5 +h=35785831 +a=6378169 +rf=295.488065897014"
g2l = Transformer.from_crs(GEOS, "EPSG:2154", always_xy=True)
ll2l = Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)
ll2ecef = Transformer.from_crs("EPSG:4326", "EPSG:4978", always_xy=True)


def parallax_shift(lon, lat, h):
    """Apparent minus true horizontal position (east, north, metres) of a cloud at height h."""
    p = np.array(ll2ecef.transform(lon, lat, 0.0))
    lam = np.radians(9.5)
    s = 42164e3 * np.array([np.cos(lam), np.sin(lam), 0.0])  # geostationary radius
    lo, la = np.radians(lon), np.radians(lat)
    e = np.array([-np.sin(lo), np.cos(lo), 0])
    n = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
    u = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    v = s - p
    ve, vn, vu = v @ e, v @ n, v @ u
    tanz = np.hypot(ve, vn) / vu
    az = np.array([ve, vn]) / np.hypot(ve, vn)  # unit vector towards the satellite
    return -h * tanz * az, np.degrees(np.arctan(tanz))


(dE, dN), vza = parallax_shift(6.25, 45.75, H)
print(f"viewing zenith {vza:.1f} deg, apparent shift E {dE / 1e3:.2f} km, N {dN / 1e3:.2f} km")

x, y = ds.x.values, ds.y.values
dx, dy = np.diff(x).mean(), np.diff(y).mean()
xe = np.concatenate([x - dx / 2, [x[-1] + dx / 2]])
ye = np.concatenate([y - dy / 2, [y[-1] + dy / 2]])
LX, LY = g2l.transform(*np.meshgrid(xe, ye))
LX, LY = (LX - dE) / 1e3 - X0, (LY - dN) / 1e3 - Y0  # true positions of pixel corners, km
CX, CY = g2l.transform(*np.meshgrid(x, y))
CX, CY = (CX - dE) / 1e3 - X0, (CY - dN) / 1e3 - Y0  # pixel centres, for the cloud outline

vx = np.array([950, 955, 955, 950, 950]) - X0
vy = np.array([6530, 6530, 6535, 6535, 6530]) - Y0

# climbs: runs of consecutive "climb" points of one flight; keep their top (highest point)
pts = pd.read_parquet(OUT / "points_2020-07-25.parquet").sort_values(["flight_id", "utc"]).reset_index(drop=True)
c = pts.phase.eq("climb")
run = ((c != c.shift()) | (pts.flight_id != pts.flight_id.shift())).cumsum()
cl = pts[c].assign(run=run[c])
gain = cl.groupby("run").z_m.agg(lambda s: s.max() - s.iloc[0])
tops = cl.loc[cl.groupby("run").z_m.idxmax()].set_index("run").loc[gain[gain >= MIN_GAIN].index]
tops["X"], tops["Y"] = ll2l.transform(tops.lon.values, tops.lat.values)
tops["X"], tops["Y"] = tops.X / 1e3 - X0, tops.Y / 1e3 - Y0
print(f"{len(tops)} climbs gaining >= {MIN_GAIN:.0f} m; top altitude median {tops.z_m.median():.0f} m")

# terrain: IGN BD ALTI averaged on 200 m (Lambert-93), cropped to the zoom; hillshade lit from the north-west
from matplotlib.colors import LightSource
DEM = Path("/Volumes/SSD_DISANTE/xc-lab/universality/dem_bdalti25_mean200m_sea0nodata")
g = __import__("json").loads((DEM / "grid.json").read_text())
z = np.load(DEM / "elevation_200m.npy", mmap_mode="r")
xs = ((X0 + XL[0]) * 1e3 - g["x0"]) / g["cell"], ((X0 + XL[1]) * 1e3 - g["x0"]) / g["cell"]
ys = (g["y0"] - (Y0 + YL[1]) * 1e3) / g["cell"], (g["y0"] - (Y0 + YL[0]) * 1e3) / g["cell"]
Z = np.array(z[int(ys[0]):int(ys[1]), int(xs[0]):int(xs[1])], dtype=float)
TEXT = (XL[0], XL[0] + Z.shape[1] * g["cell"] / 1e3, YL[1] - Z.shape[0] * g["cell"] / 1e3, YL[1])
SHADE = LightSource(azdeg=315, altdeg=40).hillshade(np.nan_to_num(Z, nan=np.nanmin(Z)), vert_exag=2, dx=200, dy=200)
print(f"terrain {np.nanmin(Z):.0f}-{np.nanmax(Z):.0f} m")

fig, axs = plt.subplots(len(UTC_TIMES), 3, figsize=(15, 6.6 * len(UTC_TIMES)))
for k, h in enumerate(UTC_TIMES):
    r = ds.reflectance.sel(time=np.datetime64(f"{DAY}T{h}"), method="nearest")
    t = pd.Timestamp(r.time.values).tz_localize("UTC")
    loc = (t + pd.Timedelta("2h")).strftime("%H:%M")
    win = tops[(tops.utc > t - pd.Timedelta(WINDOW)) & (tops.utc <= t)]
    print(f"{loc}: {len(win)} climb tops, cloud pixels {np.mean(r.values > CLOUD):.0%}")
    a, b, d = axs[k]
    a.pcolormesh(LX, LY, r.values, cmap="gray", vmin=5, vmax=50, shading="flat")
    a.set_title(f"{loc}  image", fontsize=24, fontweight="bold")
    # clouds in the same 15 min as the climbs: images at 0, -5, -10, -15 min; shade = in how many of them a pixel is cloud
    lags = [t - pd.Timedelta(f"{m}min") for m in (0, 5, 10, 15)]
    stack = np.stack([ds.reflectance.sel(time=np.datetime64(l.tz_localize(None)), method="nearest").values for l in lags])
    count = (stack > CLOUD).sum(0)
    b.pcolormesh(LX, LY, np.ma.masked_equal(count, 0), cmap=SHADES, vmin=0.5, vmax=4.5, shading="flat")
    b.scatter(win.X, win.Y, s=120, facecolors="none", edgecolors="#e3001b", linewidths=2.4, zorder=3)
    b.set_title(f"clouds + {len(win)} climbs", fontsize=24)
    d.imshow(SHADE, extent=TEXT, origin="upper", cmap="gray", vmin=-0.2, vmax=1.3)
    d.contour(np.linspace(TEXT[0], TEXT[1], Z.shape[1]), np.linspace(TEXT[3], TEXT[2], Z.shape[0]), Z,
              levels=[1000, 1500, 2000], colors=["#8c6d46"], linewidths=[0.6, 1.0, 1.6])
    d.scatter(win.X, win.Y, s=120, facecolors="none", edgecolors="#e3001b", linewidths=2.4, zorder=3)
    d.set_title("terrain + same climbs", fontsize=24)
    for ax in (a, b, d):
        ax.plot(vx, vy, color="tab:cyan", lw=3)
        ax.set_aspect("equal")
        ax.set_xlim(*XL)
        ax.set_ylim(*YL)
for row in axs:
    row[0].set_ylabel("km")
fig.tight_layout()
fig.savefig(OUT / "overlay_parallax.png", dpi=120, bbox_inches="tight")
