"""Track points of all flights of one day over a box in the French Alps, in lat/lon/UTC.

Output: ../fig/points_<date>.parquet with columns
flight_id, discipline, utc (datetime64[ns, UTC]), lat, lon, z_m (m above sea level),
phase (climb/search/transition/unclassified).

Everything is converted with the xc-viewer code (read-only dependency):
  - flight date, lat0/lon0/alt0 of the local frame: catalog_index.takeoff_points
  - E, N, z -> lat, lon: geodesy.enu_to_geodetic with LocalFrame(lat0, lon0, alt0)
    (same call as thermal_prepare._decode)
  - UTC: first B record of the raw IGC (core.igc.first_fix, start_utc, found with
    catalog_index.resolve_igc_path) + flights_meta.ground_phase_start_s + t
    (same formula as thermal_prepare: utc = t + trim_start + start_utc)
  - z is the adopted altitude, absolute (enu_to_geodetic subtracts alt0 from it), so
    z_m = z.

Run:
  common/memguard.sh 4 uv run --project ../xc-viewer python make_figs/extract_points.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

os.environ.setdefault("XC_VIEWER_DATA", "/Volumes/SSD_DATA/xc-viewer-data")

from xc_viewer.catalog_index import resolve_igc_path, takeoff_points  # noqa: E402
from xc_viewer.core.disciplines import DISCIPLINES  # noqa: E402
from xc_viewer.core.igc import first_fix  # noqa: E402
from xc_viewer.core.preproc.enu import LocalFrame  # noqa: E402
from xc_viewer.geodesy import enu_to_geodetic  # noqa: E402

DAY = "2020-07-25"
CENTRE = (6.25, 45.75)  # lon, lat
RADIUS_KM = 40.0
BOX = dict(lon=(5.95, 6.55), lat=(45.50, 46.05))
HOURS = (6, 17)  # UTC, [06:00, 17:00)
POINTS = {
    "paragliders": Path(
        "/Volumes/SSD_DISANTE/paragliders/ffvl_cfd_igc/derived/segmentation/phase_points.parquet"
    ),
    "hang gliders": Path(
        "/Volumes/SSD_DISANTE/hang_gliders/delta_cfd_igc/derived/segmentation/phase_points.parquet"
    ),
}
OUT = Path(__file__).resolve().parents[1] / "fig" / f"points_{DAY}.parquet"
SHORT = {"paragliders": "paraglider", "hang gliders": "hangglider"}


def select_flights(disc):
    """Flights dated DAY whose launch (lat0, lon0) is within RADIUS_KM of CENTRE."""
    t = takeoff_points(disc)
    t = t[t["date"].astype(str) == DAY].copy()
    dx = (t.lon0 - CENTRE[0]) * 111.32 * np.cos(np.radians(CENTRE[1]))
    dy = (t.lat0 - CENTRE[1]) * 111.19
    t = t[np.hypot(dx, dy) < RADIUS_KM].copy()
    t["flight_id"] = t["flight_id"].astype(str)
    return t


def add_origin_utc(disc, flights):
    """start_utc (Unix s of first IGC fix) + trim_start (ground_phase_start_s)."""
    cfg = disc.config()
    meta = pd.read_parquet(
        cfg.derived_dir / "flights_meta.parquet",
        columns=["flight_id", "ground_phase_start_s"],
    )
    meta["flight_id"] = meta.flight_id.astype(str)
    trim = meta.drop_duplicates("flight_id", keep="last").set_index(
        "flight_id"
    ).ground_phase_start_s
    starts = []
    for row in flights.itertuples(index=False):
        s = np.nan
        try:
            path = resolve_igc_path(disc, pd.Series(row._asdict()))
            first = first_fix(path, include_utc=True) if path else None
            if first is not None:
                s = first["start_utc"]
        except (OSError, ValueError, TypeError, OverflowError):
            pass
        starts.append(s)
    flights = flights.assign(start_utc=starts)
    flights["trim_start"] = flights.flight_id.map(trim)
    return flights


def read_points(path, ids):
    """Rows of the wanted flights; row groups are skipped by their flight_id range."""
    pf = pq.ParquetFile(path)
    wanted = sorted(ids)
    parts = []
    for g in range(pf.num_row_groups):
        st = pf.metadata.row_group(g).column(1).statistics
        if st is not None and st.has_min_max:
            lo, hi = st.min, st.max
            if not any(lo <= i <= hi for i in wanted):
                continue
        tbl = pf.read_row_group(g, columns=["flight_id", "t", "E", "N", "z", "phase"])
        df = tbl.to_pandas()
        df = df[df.flight_id.isin(ids)]
        if len(df):
            parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main():
    out_parts = []
    for name, disc in DISCIPLINES.items():
        fl = select_flights(disc)
        if fl.empty:
            continue
        fl = add_origin_utc(disc, fl)
        bad = fl.start_utc.isna() | fl.trim_start.isna()
        print(f"{name}: {len(fl)} flights, {int(bad.sum())} without recoverable UTC")
        fl = fl[~bad]
        pts = read_points(POINTS[name], set(fl.flight_id))
        print(f"{name}: {len(pts):,} points read, {pts.flight_id.nunique()} flights")
        fl = fl.set_index("flight_id")
        for fid, g in pts.groupby("flight_id", sort=False):
            r = fl.loc[fid]
            lat, lon = enu_to_geodetic(
                g.E, g.N, g.z, LocalFrame(r.lat0, r.lon0, r.alt0)
            )
            utc = pd.to_datetime(
                g.t.to_numpy() + r.trim_start + r.start_utc, unit="s", utc=True
            )
            out_parts.append(
                pd.DataFrame(
                    {
                        "flight_id": fid,
                        "discipline": SHORT[name],
                        "utc": utc,
                        "lat": np.asarray(lat),
                        "lon": np.asarray(lon),
                        "z_m": g.z.to_numpy(),
                        "phase": g.phase.to_numpy(),
                    }
                )
            )
    df = pd.concat(out_parts, ignore_index=True)
    inside = (
        df.lon.between(*BOX["lon"])
        & df.lat.between(*BOX["lat"])
        & (df.utc.dt.hour >= HOURS[0])
        & (df.utc.dt.hour < HOURS[1])
    )
    df = df[inside].sort_values(["flight_id", "utc"]).reset_index(drop=True)
    df["utc"] = df["utc"].astype("datetime64[ns, UTC]")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"wrote {OUT}: {len(df):,} points, {df.flight_id.nunique()} flights")
    print(df.phase.value_counts().to_dict())
    print(df.utc.min(), df.utc.max(), df.z_m.describe()[["min", "50%", "max"]].to_dict())

    # Sanity: viewer's 5 km cell, Lambert-93 x 950-955 km, y 6530-6535 km, climb only.
    from xc_viewer.thermal_geometry import project

    x, y = project(df.lon.to_numpy(), df.lat.to_numpy())
    cell = (x >= 950e3) & (x < 955e3) & (y >= 6530e3) & (y < 6535e3)
    c = df[cell]
    cl = c[c.phase == "climb"]
    print(
        f"cell 950-955/6530-6535: {len(c):,} points, {len(cl):,} climb points, "
        f"{c.flight_id.nunique()} flights, {cl.flight_id.nunique()} flights with climb points"
    )
    print("by discipline (climb flights):", cl.groupby("discipline").flight_id.nunique().to_dict())


if __name__ == "__main__":
    sys.exit(main())
