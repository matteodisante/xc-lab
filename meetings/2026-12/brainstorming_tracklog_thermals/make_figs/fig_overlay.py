"""HRV cloud image with the pilots climbing at the same time (one dot per pilot: mean position of its climb
points within +-10 min of the scan). 25 Jul 2020, low-mountain HRV area. Writes fig/overlay.png."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "fig"
DAY = "2020-07-25"
UTC_TIMES = ("09:30", "11:30")
plt.rcParams.update({"font.size": 18, "axes.titlesize": 20})

ds = xr.open_dataset(f"/Volumes/SSD_DATA/soaring-data/clouds/hrv/low_mountains/2020/{DAY}.nc")
geos = "+proj=geos +lon_0=9.5 +h=35785831 +a=6378169 +rf=295.488065897014"
ll = Transformer.from_crs("EPSG:4326", geos, always_xy=True)
l93 = Transformer.from_crs("EPSG:2154", geos, always_xy=True)
bx, by = ll.transform([6.125, 6.375, 6.375, 6.125, 6.125], [45.625, 45.625, 45.875, 45.875, 45.625])
vx, vy = l93.transform([950000, 955000, 955000, 950000, 950000], [6530000, 6530000, 6535000, 6535000, 6530000])
x, y = ds.x.values, ds.y.values
dx, dy = np.diff(x).mean(), np.diff(y).mean()
ext = [x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2]

pts = pd.read_parquet(OUT / "points_2020-07-25.parquet")
pts = pts[pts.phase == "climb"]
pts["gx"], pts["gy"] = ll.transform(pts.lon.values, pts.lat.values)

fig, axs = plt.subplots(1, len(UTC_TIMES), figsize=(15, 6.8))
for ax, h in zip(axs, UTC_TIMES):
    r = ds.reflectance.sel(time=np.datetime64(f"{DAY}T{h}"), method="nearest")
    t = pd.Timestamp(r.time.values).tz_localize("UTC")
    ax.imshow(r.values, origin="lower", extent=ext, cmap="gray", vmin=5, vmax=50, interpolation="nearest")
    win = pts[(pts.utc >= t - pd.Timedelta("10min")) & (pts.utc <= t + pd.Timedelta("10min"))]
    per = win.groupby("flight_id")[["gx", "gy"]].mean()
    # slide 4 shows the raw data; pilots go on slide 5
    #     ax.scatter(per.gx, per.gy, s=110, color="#ff3b30", edgecolors="black", linewidths=0.9, zorder=3)
    ax.plot(bx, by, color="orange", lw=2.5)
    ax.plot(vx, vy, color="tab:cyan", lw=3)
    loc = lambda d: (t + pd.Timedelta("2h") + pd.Timedelta(d)).strftime("%H:%M")
    ax.set_title(f"{loc('0min')} Paris", fontsize=26)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([])
    ax.set_yticks([])
    print(h, len(win), "climb points,", len(per), "pilots")
fig.tight_layout()
fig.savefig(OUT / "overlay.png", dpi=120)
