"""The geometry of the crest paths in arc length: the chained alpha*(s), the direction memory C(u) and the box dimension D(r),
with bootstrap bands over paths.

    common/memguard.sh 3 uv run python -m analyses.motion.crests.crest_geometry      # writes out/geometry.json

A path (paths_<region>.npz of run_paths.py, points every STEP_M) enters the lag s when its length is at least s / SUPPORT; a lag
is kept while at least MIN_PATHS paths enter it (MIN_D_PATHS for the paths of the box dimension). One weight per path.
  alpha*(s): the chained MSD* of aggregate.py in arc length (each step s_k -> s_k+1 on the paths that enter s_k+1, the first
    lag on the paths that enter it), alpha* the half-slope of log MSD* against log s within +-HALF_DECADE.
  C(u): the mean over the paths that enter u of their own mean of t_i . t_(i+k), t the unit tangents of the steps.
  D(r): box counting on the paths of at least D_MIN_M, boxdim.py: N(r) - END_BOX per length of path, averaged with one weight
    per path, D = - d log N / d log r, on the sizes r <= length class / boxdim.EPS_OVER_LEN.
Bands: 90%, estimate -+ Z sd over N_BOOT draws of the paths with replacement.
"""

import json
import resource
import time
from pathlib import Path

import numpy as np
from numba import njit

from analyses.motion.crests import boxdim, crest_paths as cp, divides
from analyses.motion.decomposition import twoway

OUT = Path(__file__).parent / "out"
SUPPORT = 0.8  # a path enters the lag s when its length is at least s / SUPPORT; why: as aggregate.SUPPORT
MIN_PATHS = 100  # paths a lag must keep; why: as aggregate.MIN_FLIGHTS
HALF_DECADE = 0.25  # the window of alpha*, as aggregate.HALF_DECADE
N_BOOT = 200  # draws; why: the bands of the model step (the 1000 of the decomposition cost five times more)
SEED = 20261129
S_MIN_M = 100.0  # why: the spline cut-off of the crest paths; below it the shape is set by the grid
PER_DECADE = 15  # lags per decade; why: as the autocorrelations of the model step
D_CLASSES_M = (8000.0, 16000.0, 32000.0, 64000.0)  # why: 32 km as the earlier ridges result; the other classes of boxdim.CLASS_MIN_KM that reach larger boxes or hold enough paths
MIN_D_PATHS = 50  # a length class is used when it holds this many paths; why: the user, enough paths for a band of D
D_AT_M = (200.0, 1000.0, 2000.0)  # box sizes of the macros (read by interpolation); why: 200 m = boxdim.EPS_MIN_M, 1 and 2 km the sizes both ranges reach
S_AT_M = (100.0, 1000.0, 10000.0, 30000.0)  # scales of the macros
U_AT_M = (1000.0, 10000.0)


def load(region, folder=None):
    """The paths of a region: a list of (n, 2) arrays and the dict of the file."""
    z = np.load((folder or cp.paths_folder()) / f"paths_{region}.npz")
    off = z["off"]
    xy = z["xy"].astype(np.float64) + z["origin"]
    return [xy[a:b] for a, b in zip(off[:-1], off[1:])], z


def fit_weights(lags, mask):
    """w with w @ log10(y) the least-squares slope of log10(y[mask]) against log10(lags[mask]), as aggregate.fit_weights (copied:
    importing aggregate sets the thread environment of its workers)."""
    d = np.log10(lags[mask]) - np.log10(lags[mask]).mean()
    w = np.zeros(len(lags))
    w[mask] = d / (d @ d)
    return w


def local_weights(lags):
    """The rows of fit_weights for the window of each lag: within HALF_DECADE, or the 3 nearest, as aggregate.local_weights."""
    x, rows = np.log10(lags), []
    for c in x:
        near = np.abs(x - c) <= HALF_DECADE + 1e-9
        if near.sum() < 3:
            near = np.isin(np.arange(len(x)), np.argsort(np.abs(x - c), kind="stable")[:3])
        rows.append(fit_weights(lags, near))
    return np.array(rows)


def lags_m(longest):
    """The lags in samples and m: PER_DECADE per decade from S_MIN_M up to the longest path (m)."""
    n = np.arange(0, 6 * PER_DECADE)
    k = np.unique(np.round(S_MIN_M / cp.STEP_M * 10 ** (n / PER_DECADE)).astype(int))
    k = k[k * cp.STEP_M <= longest]
    return k, k * cp.STEP_M


@njit(cache=True)
def per_path(xy, off, ks):
    """For each path and lag k: the mean of |r_(i+k) - r_i|^2 over the origins and the mean of t_i . t_(i+k) over the tangents
    (NaN where there are no pairs): two arrays (paths, lags)."""
    P, K = len(off) - 1, len(ks)
    msd, cos = np.full((P, K), np.nan), np.full((P, K), np.nan)
    for p in range(P):
        a, b = off[p], off[p + 1]
        n = b - a
        t = np.empty((n - 1, 2))
        for i in range(n - 1):
            dx, dy = xy[a + i + 1, 0] - xy[a + i, 0], xy[a + i + 1, 1] - xy[a + i, 1]
            r = np.hypot(dx, dy)
            t[i, 0], t[i, 1] = (dx / r, dy / r) if r > 0 else (0.0, 0.0)
        for j in range(K):
            k = ks[j]
            if k < n:
                s = 0.0
                for i in range(n - k):
                    dx, dy = xy[a + i + k, 0] - xy[a + i, 0], xy[a + i + k, 1] - xy[a + i, 1]
                    s += dx * dx + dy * dy
                msd[p, j] = s / (n - k)
            if k < n - 1:
                s = 0.0
                for i in range(n - 1 - k):
                    s += t[i, 0] * t[i + k, 0] + t[i, 1] * t[i + k, 1]
                cos[p, j] = s / (n - 1 - k)
    return msd, cos


def enters(length, s):
    """(paths, lags): the path enters the lag, length >= s / SUPPORT."""
    return length[:, None] >= s[None, :] / SUPPORT


def draws(n, size=N_BOOT, seed=SEED):
    """Row 0 the data (one weight per path), then `size` draws of n paths with replacement: (1 + size, n)."""
    rng = np.random.default_rng(seed)
    return np.vstack([np.ones((1, n)), rng.multinomial(n, np.full(n, 1 / n), size=size).astype(float)])


def band(x):
    """Estimate (row 0) and its 90% band over the other rows: {"value", "band"} per column."""
    sd = np.nanstd(x[1:], axis=0)
    return {"value": x[0].tolist(), "band": [(x[0] - twoway.Z * sd).tolist(), (x[0] + twoway.Z * sd).tolist()]}


def chain(w, msd, ok, n_keep):
    """log10 MSD* of the weights w (rows, paths) on the first n_keep lags: the first lag, then each step as the ratio of the
    weighted sums of its two lags on the paths that enter the second."""
    m = np.where(ok, msd, 0.0)[:, :n_keep]
    ok = ok[:, :n_keep]
    first = np.log10((w @ m[:, :1])[:, 0] / (w @ ok[:, :1].astype(float))[:, 0])
    step = np.log10((w @ (m[:, 1:] * ok[:, 1:])) / (w @ (m[:, :-1] * ok[:, 1:])))
    return np.cumsum(np.c_[first, step], axis=1)


def alpha_star(w, msd, ok, s, min_paths=MIN_PATHS):
    """alpha*(s) of the weights w, and the number of lags kept (those entered by at least min_paths paths)."""
    n_keep = int((ok.sum(0) >= min_paths).sum())
    return 0.5 * chain(w, msd, ok, n_keep) @ local_weights(s[:n_keep]).T, n_keep


def cos_mean(w, cos, ok, n_keep):
    c = np.where(ok & np.isfinite(cos), cos, 0.0)[:, :n_keep]
    return (w @ c) / (w @ (ok & np.isfinite(cos))[:, :n_keep].astype(float))


def box_counts(paths, eps):
    """N(r) - END_BOX per length of path, (paths, sizes), on the grid shifts of boxdim."""
    off = np.r_[0, np.cumsum([len(p) for p in paths])].astype(np.int64)
    n = boxdim.count_many(np.ascontiguousarray(np.concatenate(paths)), off, eps, boxdim.offsets())
    return (n - boxdim.END_BOX) / np.array([cp.length(p) for p in paths])[:, None]


def dimension(w, nb, eps):
    """D(r) = - d log N / d log r of the weights w: (rows, sizes)."""
    mean = (w @ nb) / w.sum(1)[:, None]
    return np.array([-boxdim.local_slope(eps, y) for y in mean])


def inverse_alpha(alpha, s, eps):
    """1 / alpha*(s = r) at the sizes eps, by log-log interpolation in s: (rows, sizes)."""
    return np.array([1 / np.interp(np.log(eps), np.log(s[:alpha.shape[1]]), a, left=np.nan, right=np.nan) for a in alpha])


def alpha_noedge(msd, ok, s, keep):
    """alpha*(s) of the paths with keep, the data only (a check, no band)."""
    a, _ = alpha_star(keep[None, :].astype(float), msd, ok & keep[:, None], s)
    return a[0].tolist()


def region_result(paths, z):
    """alpha*, C(u) and D(r) of the paths of one region, with their bands; and alpha* on the paths that do not touch the data edge."""
    t0 = time.time()
    ks, s = lags_m(z["length"].max())
    off = np.r_[0, np.cumsum([len(p) for p in paths])].astype(np.int64)
    msd, cos = per_path(np.ascontiguousarray(np.concatenate(paths)), off, ks)
    L = z["length"]
    ok = enters(L, s)
    w = draws(len(L))
    alpha, n_keep = alpha_star(w, msd, ok, s)
    res = dict(paths=len(L), s=s[:n_keep].tolist(), n_paths=ok.sum(0)[:n_keep].tolist(), alpha=band(alpha),
               u=s[:n_keep].tolist(), cos=band(cos_mean(w, cos, ok, n_keep)),
               alpha_noedge=alpha_noedge(msd, ok, s, ~z["edge"]))
    res["box"] = {}
    eps = boxdim.eps_grid()
    for lmin in D_CLASSES_M:
        sel = L >= lmin
        if sel.sum() < MIN_D_PATHS:
            continue
        top = eps <= lmin / boxdim.EPS_OVER_LEN
        wd = draws(int(sel.sum()), seed=SEED + 1)
        d = dimension(wd, box_counts([p for p, k in zip(paths, sel) if k], eps[top]), eps[top])
        a, _ = alpha_star(wd, msd[sel], ok[sel], s, MIN_D_PATHS)  # the same paths: a fixed population
        res["box"][f"{lmin:g}"] = dict(paths=int(sel.sum()), eps=eps[top].tolist(), D=band(d), inv_alpha_cohort=band(inverse_alpha(a, s, eps[top])),
                                       inv_alpha_all=band(inverse_alpha(alpha, s, eps[top])))
    res["seconds"] = time.time() - t0
    return res


def main():
    res = {}
    for region in ("alps", "pyrenees"):
        paths, z = load(region)
        res[region] = region_result(paths, z)
        print(region, len(paths), f"{res[region]['seconds']:.0f} s", flush=True)
    res.update(n_boot=N_BOOT, peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30)
    OUT.mkdir(exist_ok=True)
    (OUT / "geometry.json").write_text(json.dumps(res))
    print(f"peak {res['peak_gb']:.2f} GB")


if __name__ == "__main__":
    main()
