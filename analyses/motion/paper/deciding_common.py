"""Shared pieces of the deciding tests of the judges' panel v7 (2026-12-10): take-off sites and generic pigeonhole weights.

Take-off site = single-linkage cluster of the take-offs (lat0, lon0 of flights_meta.parquet: the first cleaned fix) within SITE_KM of each other, built once for the flights of the
relief80 population and cached on SSD_DATA (take-off sites are not nested in pilots or days, so a site is a third resampling factor).

`PigeonWeights(a, b)` is the pigeonhole bootstrap of relief80_common.TwoWay for any two factors: both drawn with replacement (multinomial counts), a flight weighs a_{code A} * b_{code B}.
With a = pilot and b = calendar day (and the same seed) it reproduces relief80_common.TwoWay exactly.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from analyses.motion import freeze as fz
from analyses.motion.decomposition import cleaned as cl
from analyses.motion.unified import relief80_common as rc

EXTRA = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80_extra")
SITES = EXTRA / "takeoff_sites_2km.parquet"
SITE_KM = 2.0
OUT_DIR = fz.PAPER_OUT / "freeze"
R_EARTH = 6371008.8


def cluster_points(lat, lon, km=SITE_KM, snap_m=250.0):
    """Single-linkage clusters of points (degrees) closer than `km` km (equirectangular distances at the mean latitude): dense integer code per point. The points are first snapped to a
    grid of `snap_m` m (thousands of flights start at the same take-off: the pairs of identical points would be millions); the snap moves a point by at most snap_m / sqrt 2."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    x = np.deg2rad(lon) * np.cos(np.deg2rad(np.nanmean(lat))) * R_EARTH
    y = np.deg2rad(lat) * R_EARTH
    cell = np.column_stack([np.round(x / snap_m), np.round(y / snap_m)]).astype(np.int64)
    uniq, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = inv.ravel()
    pairs = cKDTree(uniq * snap_m).query_pairs(km * 1e3, output_type="ndarray")
    n = len(uniq)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1][inv]


def build_sites():
    """takeoff_sites_2km.parquet: flight_id, lat0, lon0, site (cluster code) for the flights of the relief80 population with a take-off position."""
    fl = rc.load_flights(with_profile90=False)[["flight_id"]]
    m = pd.read_parquet(cl.derived("paragliders") / "flights_meta.parquet", columns=["flight_id", "lat0", "lon0"])
    m = m.dropna(subset=["lat0", "lon0"]).drop_duplicates("flight_id")
    m["flight_id"] = m["flight_id"].astype(np.int64)
    d = fl.merge(m, on="flight_id", how="left")
    ok = d["lat0"].notna().to_numpy()
    d["site"] = -1
    d.loc[ok, "site"] = cluster_points(d.loc[ok, "lat0"], d.loc[ok, "lon0"])
    d.to_parquet(SITES)
    return d


def sites():
    """Series flight_id -> site code (a flight without take-off position is a site of its own, code -1 - rank)."""
    d = pd.read_parquet(SITES) if SITES.exists() else build_sites()
    s = d["site"].to_numpy().copy()
    miss = s < 0
    s[miss] = s.max() + 1 + np.arange(miss.sum())
    return pd.Series(s, index=d["flight_id"].to_numpy())


def dense(x):
    """Dense integer codes 0..k-1 of the values of x."""
    return np.unique(np.asarray(x).astype(str), return_inverse=True)[1].ravel()


class PigeonWeights:
    """Pigeonhole bootstrap over two factors (codes a, b per flight): w(b) = A[b][a] * B[b][b], draws of the multinomial counts as relief80_common.TwoWay (same seed, same order)."""

    def __init__(self, a, b, n_boot, seed=rc.SEED):
        rng = np.random.default_rng(seed)
        self.pc, self.dc = dense(a), dense(b)
        self.n_boot = n_boot
        na, nb = self.pc.max() + 1, self.dc.max() + 1
        self.A = rng.multinomial(na, np.full(na, 1 / na), size=n_boot).astype(np.float32)
        self.B = rng.multinomial(nb, np.full(nb, 1 / nb), size=n_boot).astype(np.float32)
        self.sizes = (int(na), int(nb))

    def w(self, i):
        return (self.A[i][self.pc] * self.B[i][self.dc]).astype(np.float64)


def day_codes(table):
    """Calendar-day codes of a flight table as relief80_common.TwoWay (a flight without date is its own day)."""
    d = table["date"].fillna("").to_numpy().astype(object)
    return np.where(d == "", ["flight %d" % i for i in range(len(d))], d)


def schemes(table, n_boot):
    """{name: weights object} of a flight table with pilot, date, flight_id: pilot x day (the frozen one), site x day, pilot x site."""
    site = sites().reindex(table["flight_id"].to_numpy()).to_numpy()
    day = day_codes(table)
    pil = table["pilot"].to_numpy()
    return {"pilot_day": PigeonWeights(pil, day, n_boot), "site_day": PigeonWeights(site, day, n_boot), "pilot_site": PigeonWeights(pil, site, n_boot)}


def band(x, level_pct=None):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, fz.PCT[0])), float(np.percentile(x, fz.PCT[1]))] if len(x) else [None, None]


class Pigeon3:
    """Pigeonhole bootstrap over three factors (e.g. pilot, day, take-off site): w(i) = A[i][a] * B[i][b] * C[i][c]."""

    def __init__(self, a, b, c, n_boot, seed=rc.SEED):
        rng = np.random.default_rng(seed)
        self.codes = [dense(x) for x in (a, b, c)]
        self.n_boot = n_boot
        self.sizes = tuple(int(x.max() + 1) for x in self.codes)
        self.M = [rng.multinomial(n, np.full(n, 1 / n), size=n_boot).astype(np.float32) for n in self.sizes]

    def w(self, i):
        return (self.M[0][i][self.codes[0]] * self.M[1][i][self.codes[1]] * self.M[2][i][self.codes[2]]).astype(np.float64)
