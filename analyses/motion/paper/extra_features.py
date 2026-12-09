"""Per-flight features of the extra motion analyses (first passage, range growth, heading memory) from the coarse routes of the relief80 cache.

One pass over the chunks of `run_relief80.CACHE` (coarse route of 500 m: arc s, position x, y of the local frame, time ct since the first fix). One row per flight
of `flights.parquet`, in its order, written to FEATURES (SSD_DATA/xc-lab/motion/relief80_extra/features.parquet):

  dmax_m            largest distance of the route from the take-off (first coarse point)
  T_<r>km           first time (s since the first fix) a coarse point is at least r km from the take-off, NaN if never (r in R_KM). The route is known at the
                    coarse points only, so the time is an upper bound within one 500 m glide.
  D_t<tau>, R_t<tau>   net displacement from the take-off and radius of gyration of the route up to the elapsed time tau (s, TAU_S); the route is held at its last coarse point
                    between two coarse points and sampled every DT_S; NaN when the flight is shorter than tau
  D_s<s>, R_s<s>    the same up to the path length s (km, S_KM), the route resampled every DS_M of arc; NaN when the route is shorter than s
  cn_<u>, cc_<u>    sum of t_i . t_{i+k} and number of pairs of the unit tangents of the route resampled every H_M of arc, at the lag u km (U_KM)

    common/memguard.sh 3 uv run python -m analyses.motion.paper.extra_features --build [--workers 3]
"""

import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.unified import relief80_common as rc

FEATURES = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80_extra/features.parquet")
R_KM = (5, 10, 20, 50, 100)
TAU_S = (300, 600, 1200, 1800, 3600, 5400, 7200, 10800, 14400, 21600, 28800)
S_KM = (1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200)
U_KM = (2, 5, 10, 20, 30)
DT_S = 60.0  # s; time sampling of the held route, far below the shortest tau
DS_M = 250.0  # m; arc sampling of the route for D(s), R(s)
H_M = 500.0  # m; arc step of the tangents for C(u): the coarse step, so u = k * 500 m is exact
COLUMNS = (["dmax_m"] + [f"T_{r}km" for r in R_KM] + [f"{k}_t{t}" for t in TAU_S for k in "DR"] + [f"{k}_s{s}" for s in S_KM for k in "DR"]
           + [f"{k}_{u}" for u in U_KM for k in ("cn", "cc")])


def gyration(px, py, k):
    """Radius of gyration of the first k points (arrays relative to the first point)."""
    mx, my = px[:k].mean(), py[:k].mean()
    return float(np.sqrt(max(0.0, (px[:k] ** 2).mean() + (py[:k] ** 2).mean() - mx * mx - my * my)))


def range_at(px, py, ks):
    """(D, R) at the sample counts ks of a sampled path (px, py relative to its first point): displacement of the sample ks - 1 and gyration of the first ks."""
    c = [np.cumsum(a) for a in (px, py, px * px, py * py)]
    d = np.hypot(px[ks - 1], py[ks - 1])
    n = ks.astype(float)
    r2 = (c[2][ks - 1] + c[3][ks - 1]) / n - (c[0][ks - 1] / n) ** 2 - (c[1][ks - 1] / n) ** 2
    return d, np.sqrt(np.maximum(r2, 0.0))


def tangent_sums(px, py, h=H_M, ks=None):
    """Sums of t_i . t_{i+k} and pair counts for the unit tangents of the polyline (px, py) resampled every h of arc, at the lags ks (steps)."""
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(px), np.diff(py)))]
    grid = np.arange(int(s[-1] // h) + 1) * h
    x, y = np.interp(grid, s, px), np.interp(grid, s, py)
    d = np.diff(np.column_stack([x, y]), axis=0)
    n = np.hypot(d[:, 0], d[:, 1])
    t = d / np.where(n > 0, n, 1.0)[:, None]
    num, cnt = np.zeros(len(ks)), np.zeros(len(ks))
    for j, k in enumerate(ks):
        if k < len(t):
            num[j], cnt[j] = np.einsum("ij,ij->", t[:-k], t[k:]), len(t) - k
    return num, cnt


def flight_features(s, x, y, t):
    """The features of one coarse route (arc s (m), positions x, y (m), time t (s since the first fix)); dict by COLUMNS."""
    px, py = np.asarray(x, float) - x[0], np.asarray(y, float) - y[0]
    out = dict.fromkeys(COLUMNS, np.nan)
    d = np.hypot(px, py)
    out["dmax_m"] = float(d.max())
    for r in R_KM:
        hit = np.flatnonzero(d >= r * 1e3)
        if len(hit):
            out[f"T_{r}km"] = float(t[hit[0]])
    # time: the route is held at the last coarse point
    grid = np.arange(0.0, t[-1] + 1e-9, DT_S)
    idx = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t) - 1)
    tx, ty = px[idx], py[idx]
    ok = [tau for tau in TAU_S if t[-1] >= tau]
    if ok:
        ks = np.array([int(tau // DT_S) + 1 for tau in ok])
        dd, rr = range_at(tx, ty, ks)
        for tau, a, b in zip(ok, dd, rr):
            out[f"D_t{tau}"], out[f"R_t{tau}"] = float(a), float(b)
    # arc length
    ok = [v for v in S_KM if s[-1] >= v * 1e3]
    if ok:
        grid = np.arange(int(s[-1] // DS_M) + 1) * DS_M
        ax, ay = np.interp(grid, s, px), np.interp(grid, s, py)
        ks = np.array([int(v * 1e3 // DS_M) + 1 for v in ok])
        dd, rr = range_at(ax, ay, ks)
        for v, a, b in zip(ok, dd, rr):
            out[f"D_s{v}"], out[f"R_s{v}"] = float(a), float(b)
    if s[-1] >= 2 * H_M:
        num, cnt = tangent_sums(px, py, ks=[int(u * 1e3 // H_M) for u in U_KM])
        for u, a, b in zip(U_KM, num, cnt):
            out[f"cn_{u}"], out[f"cc_{u}"] = float(a), float(b)
    return out


def chunk_features(path):
    """Feature rows of a chunk file (one per flight of the chunk, in the order of the chunk)."""
    z = np.load(path)
    oc = np.r_[0, np.cumsum(z["n_coarse"])]
    cs, cx, cy, ct = z["cs"].astype(float), z["cx"].astype(float), z["cy"].astype(float), z["ct"].astype(float)
    rows = [flight_features(cs[a:b], cx[a:b], cy[a:b], ct[a:b]) for a, b in zip(oc[:-1], oc[1:])]
    return pd.DataFrame(rows, columns=list(COLUMNS)).astype(np.float64)


def build(workers=3, limit=None):
    files = rc.chunk_files()[:limit]
    with mp.get_context("fork").Pool(workers) as pool:
        parts = pool.map(chunk_features, files, chunksize=4)
    f = pd.concat(parts, ignore_index=True)
    fl = rc.load_flights(with_profile90=False)
    assert len(f) == len(fl) or limit, (len(f), len(fl))
    if not limit:
        f.insert(0, "flight_id", fl["flight_id"].to_numpy())
        FEATURES.parent.mkdir(parents=True, exist_ok=True)
        f.to_parquet(FEATURES)
    return f


def load():
    """Features joined to the flight table (flights.parquet + profile_90 + features), one row per flight."""
    fl = rc.load_flights()
    f = pd.read_parquet(FEATURES)
    assert (f["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    return pd.concat([fl, f.drop(columns="flight_id")], axis=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    f = build(a.workers, a.limit)
    print(len(f), "flights;", f[["T_10km", "D_t3600", "R_s10", "cc_10"]].describe().T.to_string())
