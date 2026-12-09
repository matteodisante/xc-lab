"""Do the ridges cause the turn-backs, and does the ridge orientation have long-range order? (quick look, lab code)

Routes: coarse polylines (500 m) and turn-backs of the turn-back cache (analyses/motion/unified), alps + pyrenees flights, put in Lambert-93
(local frame of each flight -> lat/lon with the legacy enu_to_geodetic at z = alt0 -> flights.lambert93). Ridges: the strokes
(`curves_<region>.npz`, 5 m points; every 50th point = 250 m) and the main-branch paths of `against/crest_set.py` (10 m points), Lambert-93.

1. C(u) of the strokes (and of the paths) with the route estimator (noturn_memory.stretch_c: one weight per stroke, a stroke enters the lag u when
   its length >= u / 0.8, lags 1-100 km, kept while >= MIN_STROKES strokes enter); band 90% from N_BOOT draws over strokes.
2. Distance of each turn-back to the nearest stroke end (and path end, and nearest stroke point), against N_NULL points per flight uniform in arc
   length between W and L - W (W = 3 km, as the detector); shares within 500 m and 1 km, medians, band 90% from N_BOOT draws over pilots.
   Also the 3 km before: share of the points s - 250 j (j = 1..12) within 250 m of a stroke. Both for all route points and for those in the mountain mask.
3. Axial orientation correlation G(r) = <cos 2(phi_a - phi_b)> over pairs of 250 m segments at distance r (log bins 1-200 km), for the strokes and
   for the turn-back-free route pieces (runs of noturn_memory.runs_noturn), on a random subsample of segments (all pairs of the subsample);
   band 90% from N_BOOT draws over 20 km cells of the first segment of the pair.

    common/memguard.sh 4 uv run python -m analyses.motion.against.ridge_turns"""

import json
import math
import resource
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from numba import njit
from scipy.spatial import cKDTree

from analyses.motion.decomposition import flights as fl, selection
from analyses.motion.model import noturn_memory as nm

RIDGES = selection.MASKS
CACHE = nm.CACHE
OUT = Path(__file__).parent / "out"
REGIONS = ("alps", "pyrenees")
H_M = nm.H_M  # 250 m segments
SUPPORT = nm.SUPPORT
STROKE_STEP_PTS = 50  # 5 m points -> 250 m
KS = nm.KS[nm.KS * H_M <= 100_000]  # 1 .. 100 km, about 12 per decade
U = KS * H_M
MIN_STROKES = 50
N_BOOT, SEED = 200, 20261209
W_M = 3000.0  # the window of the turn-back detector
N_NULL = 20
THRS = (500.0, 1000.0)
NEAR_M = 250.0  # "within 250 m of a stroke"
BEFORE_J = np.arange(1, 13)  # points s - 250 j, j = 1..12: the 3 km before
R_EDGES = np.geomspace(1000.0, 200_000.0, 19)  # 18 log bins, about 8 per decade
CELL_M = 20_000.0  # the block of the bootstrap of G
N_SEG = 90_000  # random segments kept per set for the pairs


# --- coordinates ------------------------------------------------------------------------------------------------------------

def to_lambert(x, y, lat0, lon0, alt0=0.0):
    """Lambert-93 (X, Y) of the points (x, y) east/north of the local frame of a flight (origin lat0, lon0, alt0). z is taken as alt0 (the cache has no
    altitude): a point 2 km above alt0 moves by about 2000 d / R, 30 m at 100 km from the origin, small against the 250 m-1 km used here."""
    from common.legacy import LocalFrame, enu_to_geodetic

    lat, lon = enu_to_geodetic(np.asarray(x, float), np.asarray(y, float), np.full(len(x), alt0), LocalFrame(lat0, lon0, alt0))
    return fl.lambert93(np.asarray(lat), np.asarray(lon))


def load_routes():
    """The alps and pyrenees flights of the cache in Lambert-93: SimpleNamespace with X, Y, S (concatenated coarse points, arc position), off (start of each
    flight), reg (0 alps, 1 pyrenees), pilot (code), L, and the turn-backs tbf (flight), tbs (arc position)."""
    d = pd.read_parquet(CACHE / "flights.parquet")
    pop = d["population"].to_numpy()
    pcode = pd.factorize(d["pilot"])[0]
    X, Y, S, n_pts, reg, pil, tbf, tbs = [], [], [], [], [], [], [], []
    nf = 0
    for f in sorted(CACHE.glob("chunk_*.npz")):
        z = np.load(f)
        rows = z["i"]
        keep = np.flatnonzero(np.isin(pop[rows], REGIONS))
        if not len(keep):
            continue
        oc, ot = np.r_[0, np.cumsum(z["n_coarse"])], np.r_[0, np.cumsum(z["n_tb"])]
        cs, cx, cy, tb = z["cs"], z["cx"], z["cy"], z["tb_s"]
        for r in keep:
            a, b = oc[r], oc[r + 1]
            x, y = to_lambert(cx[a:b].astype(float), cy[a:b].astype(float), z["lat0"][r], z["lon0"][r])
            X.append(x), Y.append(y), S.append(cs[a:b].astype(float)), n_pts.append(b - a)
            reg.append(REGIONS.index(pop[rows[r]])), pil.append(pcode[rows[r]])
            t = tb[ot[r]:ot[r + 1]]
            tbs.append(t.astype(float)), tbf.append(np.full(len(t), nf))
            nf += 1
    S_ = np.concatenate(S)
    off = np.r_[0, np.cumsum(n_pts)]
    L = np.array([s[-1] for s in S])
    return SimpleNamespace(X=np.concatenate(X), Y=np.concatenate(Y), S=S_, off=off, reg=np.array(reg), pilot=np.array(pil), L=L,
                           tbf=np.concatenate(tbf).astype(np.int64), tbs=np.concatenate(tbs), n=nf)


def route_key(R):
    """A strictly increasing arc key over all flights (arc + 1e7 per flight), to interpolate the points of many flights in one np.interp."""
    return R.S + 1e7 * np.repeat(np.arange(R.n), np.diff(R.off))


def point_at(R, key, flight, s):
    """Lambert-93 (x, y) at arc position s of the flight indices `flight` (arrays)."""
    q = s + 1e7 * flight
    return np.interp(q, key, R.X), np.interp(q, key, R.Y)


def in_mask(mask, x, y):
    """Whether (x, y) lie in a mask (selection.load_masks entry: bool grid, west edge, north edge, cell)."""
    m, left, top, cell = mask
    j = np.floor((np.asarray(x) - left) / cell).astype(int)
    i = np.floor((top - np.asarray(y)) / cell).astype(int)
    ok = (i >= 0) & (i < m.shape[0]) & (j >= 0) & (j < m.shape[1])
    out = np.zeros(len(ok), bool)
    out[ok] = m[i[ok], j[ok]]
    return out


# --- ridges -----------------------------------------------------------------------------------------------------------------

def load_strokes(region):
    """(xy, off, length) of the strokes of a region (Lambert-93, 5 m points)."""
    z = np.load(RIDGES / f"curves_{region}.npz")
    return z["xy"], z["off"].astype(np.int64), z["length"]


def load_paths(region):
    from analyses.motion.against.crest_set import Crests

    c = Crests(region)
    return c.xy, c.off.astype(np.int64), c.length


def resample(xy, off, step_pts):
    """Every step_pts-th point of each curve (the last partial step dropped): list of (n, 2) arrays with >= 3 points."""
    out = []
    for a, b in zip(off[:-1], off[1:]):
        p = xy[a:b:step_pts]
        if len(p) >= 3:
            out.append(p)
    return out


def chords(p):
    """Unit chords between consecutive points of p (n, 2) and their midpoints."""
    d = np.diff(p, axis=0)
    return d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None], (p[:-1] + p[1:]) / 2


def ridge_c(curves):
    """C(u) of a list of resampled curves with the route estimator: (c (n, lags), ok (n, lags)) per curve."""
    cs, oks = [], []
    for p in curves:
        c, ok = nm.stretch_c(chords(p)[0], KS, H_M)
        cs.append(c), oks.append(ok)
    return np.array(cs), np.array(oks, float)


def boot_ratio(num, den, n_boot=N_BOOT, seed=SEED):
    """Sum(num) / Sum(den) over rows, and the same for n_boot multinomial resamplings of the rows: (1 + n_boot, columns)."""
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(num), np.full(len(num), 1 / len(num)), size=n_boot).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.vstack([num.sum(0), w @ num]) / np.vstack([den.sum(0), w @ den])


def band(c):
    """value, 5% and 95% of a (1 + n_boot, ...) array of the data and its draws."""
    return {"value": np.asarray(c[0]).tolist(), "band": [np.nanpercentile(c[1:], 5, axis=0).tolist(), np.nanpercentile(c[1:], 95, axis=0).tolist()]}


def ridge_c_summary(curves_by_region):
    """C(u) per region and pooled: lags kept while >= MIN_STROKES strokes enter."""
    out = {}
    parts = {r: ridge_c(c) for r, c in curves_by_region.items()}
    parts["both"] = (np.vstack([p[0] for p in parts.values()]), np.vstack([p[1] for p in parts.values()]))
    for k, (c, ok) in parts.items():
        nl = int(np.sum(ok.sum(0) >= MIN_STROKES))
        cc = boot_ratio((c * ok)[:, :nl], ok[:, :nl])
        out[k] = {"u_m": U[:nl].tolist(), "strokes": ok.sum(0)[:nl].astype(int).tolist(), "C": band(cc), "n_curves": len(c)}
    return out


def c_at(res, u):
    """C of a summary dict at arc length u (m), log-linear interpolation in u; None outside the lags."""
    x = np.array(res["u_m"])
    if not len(x) or u < x[0] or u > x[-1]:
        return None
    return float(np.interp(math.log(u), np.log(x), res["C"]["value"]))


def end_points(xy, off):
    """The two end points of every curve (2n, 2)."""
    return np.vstack([xy[off[:-1]], xy[off[1:] - 1]])


def nearest(tree, pts, chunk=2_000_000):
    """Distance of each of pts (n, 2) to its nearest point of the tree."""
    return np.concatenate([tree.query(pts[i:i + chunk], workers=1)[0] for i in range(0, len(pts), chunk)]) if len(pts) else np.zeros(0)


# --- statistics over pilots -------------------------------------------------------------------------------------------------

def pilot_weights(n_pilots, n_boot=N_BOOT, seed=SEED):
    """(n_boot, n_pilots) multinomial counts, one draw of the pilots per row."""
    return np.random.default_rng(seed).multinomial(n_pilots, np.full(n_pilots, 1 / n_pilots), size=n_boot).astype(float)


def share_boot(ind, pil, n_pilots, w):
    """Mean of ind (0/1 or fractions) over the points and over the draws of the pilots w: (1 + n_boot,)."""
    num, den = np.bincount(pil, ind, n_pilots), np.bincount(pil, minlength=n_pilots).astype(float)
    return np.r_[num.sum() / den.sum(), (w @ num) / (w @ den)]


def median_boot(d, pil, n_pilots, w):
    """Median of d over the points and over the draws of the pilots w: (1 + n_boot,)."""
    o = np.argsort(d, kind="stable")
    ds, ps = d[o], pil[o]
    out = [float(np.median(d))]
    for wi in w:
        c = np.cumsum(wi[ps])
        out.append(float(ds[np.searchsorted(c, c[-1] / 2)]))
    return np.array(out)


def pct(v):
    return {"value": float(v[0]), "band": [float(np.percentile(v[1:], 5)), float(np.percentile(v[1:], 95))]}


def compare(dist, pil_tb, dist_null, pil_null, n_pilots, w):
    """Shares within THRS and median distance, turn-backs vs null, with the pilot bootstrap."""
    out = {"n_tb": int(len(dist)), "n_null": int(len(dist_null))}
    for thr in THRS:
        out[f"share_{thr:g}"] = {"tb": pct(share_boot((dist <= thr).astype(float), pil_tb, n_pilots, w)),
                                 "null": pct(share_boot((dist_null <= thr).astype(float), pil_null, n_pilots, w))}
    out["median_m"] = {"tb": pct(median_boot(dist, pil_tb, n_pilots, w)), "null": pct(median_boot(dist_null, pil_null, n_pilots, w))}
    return out


def turnback_ridge(R, ridges, masks):
    """Task 2. ridges: {region: dict(ends_tree, pend_tree, pt_tree)}. Returns (results, cdf data for the plot)."""
    key = route_key(R)
    rng = np.random.default_rng(SEED)
    # turn-backs
    tbx, tby = point_at(R, key, R.tbf, R.tbs)
    keep_tb = R.tbs >= W_M
    # null points: N_NULL per flight, uniform in arc length in [W, L - W]
    ok_f = np.flatnonzero(R.L > 2 * W_M + 1)
    nf = np.repeat(ok_f, N_NULL)
    ns = W_M + rng.random(len(nf)) * (R.L[nf] - 2 * W_M)
    nx, ny = point_at(R, key, nf, ns)
    sets = {"tb": (R.tbf[keep_tb], R.tbs[keep_tb], tbx[keep_tb], tby[keep_tb]), "null": (nf, ns, nx, ny)}
    dist = {}
    for name, (f, s, x, y) in sets.items():
        reg = R.reg[f]
        d = {k: np.zeros(len(f)) for k in ("ends", "pends", "pts")}
        before = np.zeros(len(f))
        for ri, r in enumerate(REGIONS):
            m = np.flatnonzero(reg == ri)
            xy = np.c_[x[m], y[m]]
            d["ends"][m] = nearest(ridges[r]["ends"], xy)
            d["pends"][m] = nearest(ridges[r]["pends"], xy)
            d["pts"][m] = nearest(ridges[r]["pts"], xy)
            near = np.zeros(len(m))
            for j in BEFORE_J:
                bx, by = point_at(R, key, f[m], s[m] - H_M * j)
                near += nearest(ridges[r]["pts"], np.c_[bx, by]) <= NEAR_M
            before[m] = near / len(BEFORE_J)
            b3x, b3y = point_at(R, key, f[m], s[m] - W_M)
            d.setdefault("p3", np.zeros(len(f)))[m] = nearest(ridges[r]["pts"], np.c_[b3x, b3y]) <= NEAR_M
        d["before"] = before
        d["reg"] = reg
        d["pil"] = R.pilot[f]
        d["inmask"] = np.zeros(len(f), bool)
        for ri, r in enumerate(REGIONS):
            m = reg == ri
            d["inmask"][m] = in_mask(masks[r], x[m], y[m])
        dist[name] = d
    codes, inv = np.unique(np.r_[dist["tb"]["pil"], dist["null"]["pil"]], return_inverse=True)
    dist["tb"]["pc"], dist["null"]["pc"] = inv[:len(dist["tb"]["pil"])], inv[len(dist["tb"]["pil"]):]
    n_p = len(codes)
    w = pilot_weights(n_p)
    res = {}
    for gname, regs in (("alps", [0]), ("pyrenees", [1]), ("both", [0, 1])):
        res[gname] = {}
        for vname in ("all", "inmask"):
            sel = {k: np.isin(d["reg"], regs) & (d["inmask"] if vname == "inmask" else True) for k, d in dist.items()}
            t, n = dist["tb"], dist["null"]
            ts, ns_ = sel["tb"], sel["null"]
            r = {"n_flights": int(np.isin(R.reg, regs).sum())}
            for key_, label in (("ends", "stroke_end"), ("pends", "path_end"), ("pts", "stroke_point")):
                r[label] = compare(t[key_][ts], t["pc"][ts], n[key_][ns_], n["pc"][ns_], n_p, w)
            # the 3 km before: share of the stretch within 250 m of a stroke, and of the single point 3 km before
            r["before_stretch"] = {"tb": pct(share_boot(t["before"][ts], t["pc"][ts], n_p, w)), "null": pct(share_boot(n["before"][ns_], n["pc"][ns_], n_p, w))}
            r["before_point"] = {"tb": pct(share_boot(t["p3"][ts], t["pc"][ts], n_p, w)), "null": pct(share_boot(n["p3"][ns_], n["pc"][ns_], n_p, w))}
            res[gname][vname] = r
    grid = np.r_[0.0, np.geomspace(20.0, 20_000.0, 60)]
    cdf = {k: [float((dist[k]["ends"] <= g).mean()) for g in grid] for k in ("tb", "null")}
    return res, {"r_m": grid.tolist(), **cdf}


# --- orientation correlation ------------------------------------------------------------------------------------------------

@njit(cache=True)
def pair_sums(x, y, c, s, reg, cell, ncell, lo, hi, nb):
    """Sums of cos 2(phi_i - phi_j) = c_i c_j + s_i s_j (c = cos 2 phi, s = sin 2 phi) over the pairs i < j at distance in [lo, hi), in nb log bins, by cell of i.
    Points must be sorted by x. Returns S, N of shape (3, ncell, nb): pairs within region 0, within region 1, all."""
    S = np.zeros((3, ncell, nb))
    N = np.zeros((3, ncell, nb))
    lr0 = math.log(lo)
    scale = nb / (math.log(hi) - lr0)
    n = len(x)
    hi2, lo2 = hi * hi, lo * lo
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[j] - x[i]
            if dx >= hi:
                break
            dy = y[j] - y[i]
            d2 = dx * dx + dy * dy
            if d2 < lo2 or d2 >= hi2:
                continue
            b = int((0.5 * math.log(d2) - lr0) * scale)
            if b >= nb:
                b = nb - 1
            g = c[i] * c[j] + s[i] * s[j]
            S[2, cell[i], b] += g
            N[2, cell[i], b] += 1
            if reg[i] == reg[j]:
                S[reg[i], cell[i], b] += g
                N[reg[i], cell[i], b] += 1
    return S, N


def sample_segments(mid, ang, reg, n, rng):
    """A uniform random subsample of n segments (all if fewer), sorted by x: (x, y, cos 2 phi, sin 2 phi, region, cell id)."""
    k = np.sort(rng.choice(len(mid), min(n, len(mid)), replace=False))
    x, y = mid[k, 0], mid[k, 1]
    cell = pd.factorize(np.floor(x / CELL_M).astype(np.int64) * 100_000 + np.floor(y / CELL_M).astype(np.int64))[0]
    o = np.argsort(x, kind="stable")
    return x[o], y[o], np.cos(2 * ang[k])[o], np.sin(2 * ang[k])[o], reg[k][o].astype(np.int64), cell[o].astype(np.int64)


def g_curves(seg):
    """G(r) of a sample of segments for region 0, region 1 and all, with the cell bootstrap: {set: {r_m, G: band, pairs}} and the mean axial tensor."""
    x, y, c, s, reg, cell = seg
    ncell = int(cell.max()) + 1
    nb = len(R_EDGES) - 1
    S, N = pair_sums(x, y, c, s, reg, cell, ncell, R_EDGES[0], R_EDGES[-1], nb)
    r = np.sqrt(R_EDGES[:-1] * R_EDGES[1:])
    out = {}
    for k, name in enumerate(("alps", "pyrenees", "both")):
        sel = (reg == k) if k < 2 else np.ones(len(reg), bool)
        g = boot_ratio(S[k], N[k])
        out[name] = {"r_m": r.tolist(), "G": band(g), "pairs": N[k].sum(0).astype(int).tolist(), "n_segments": int(sel.sum()),
                     "mean_tensor_sq": float(c[sel].mean() ** 2 + s[sel].mean() ** 2)}
        out[name]["reading"] = g_reading(r, g)
    return out


def g_reading(r, g):
    """G at 5/10/20/50/100 km (log-linear in r) and the r where G falls to G(first bin)/e, from the data (row 0) and the draws."""
    def one(v):
        ok = np.isfinite(v)
        at = {str(km): float(np.interp(math.log(km * 1e3), np.log(r[ok]), v[ok])) for km in (5, 10, 20, 50, 100)}
        below = np.flatnonzero(ok & (v < v[0] / math.e))
        if not len(below) or below[0] == 0:
            return at, None
        k = below[0]
        t = (v[0] / math.e - v[k - 1]) / (v[k] - v[k - 1])
        return at, float(math.exp(math.log(r[k - 1]) + t * (math.log(r[k]) - math.log(r[k - 1]))))
    rows = [one(v) for v in g]
    out = {"G0": pct(g[:, 0])}
    out["G_at_km"] = {km: pct(np.array([a[km] for a, _ in rows])) for km in rows[0][0]}
    e = np.array([np.nan if v is None else v for _, v in rows])
    out["r_1_over_e_m"] = {"value": None if np.isnan(e[0]) else float(e[0]), "band": [float(np.nanpercentile(e[1:], 5)), float(np.nanpercentile(e[1:], 95))]
                           if (~np.isnan(e[1:])).sum() > N_BOOT // 2 else None, "share_draws_with_crossing": float((~np.isnan(e[1:])).mean())}
    return out


def ridge_segments(by_region):
    """Midpoints and angles of the 250 m chords of the strokes, and their region."""
    mids, angs, regs = [], [], []
    for ri, curves in enumerate(by_region):
        for p in curves:
            t, m = chords(p)
            mids.append(m), angs.append(np.arctan2(t[:, 1], t[:, 0])), regs.append(np.full(len(m), ri))
    return np.vstack(mids), np.concatenate(angs), np.concatenate(regs)


def route_segments(R):
    """Midpoints and angles of the 250 m chords of the turn-back-free pieces of every route, and their region."""
    tb_by = np.split(R.tbs, np.searchsorted(R.tbf, np.arange(1, R.n)))
    mids, angs, regs = [], [], []
    for f in range(R.n):
        a, b = R.off[f], R.off[f + 1]
        cs = R.S[a:b]
        s = np.arange(0.0, cs[-1], H_M)
        if len(s) < 3:
            continue
        p = np.c_[np.interp(s, cs, R.X[a:b]), np.interp(s, cs, R.Y[a:b])]
        t, m = chords(p)
        ang = np.arctan2(t[:, 1], t[:, 0])
        for i, j in nm.runs_noturn(len(t), np.sort(tb_by[f])):
            mids.append(m[i:j]), angs.append(ang[i:j]), regs.append(np.full(j - i, R.reg[f]))
    return np.vstack(mids), np.concatenate(angs), np.concatenate(regs)


# --- main ---------------------------------------------------------------------------------------------------------------------

def figure(res, cdf, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    a = ax[0]
    mem = json.load(open(nm.OUT / "noturn_memory.json"))["sets"]
    for s, col in (("all", "C0"), ("noturn", "C2")):
        u, c = np.array(mem[s]["u_m"]) / 1e3, np.array(mem[s]["C"]["value"])
        a.plot(u, c, color=col, label=f"routes, {s}")
    for k, col, lab in (("curves", "C3", "ridge strokes"), ("paths", "C1", "ridge paths (main branches)")):
        if k in res["ridge_C"]:
            r = res["ridge_C"][k]["both"]
            u = np.array(r["u_m"]) / 1e3
            lo, hi = r["C"]["band"]
            a.plot(u, r["C"]["value"], color=col, label=lab)
            a.fill_between(u, lo, hi, color=col, alpha=0.2)
    a.set_xscale("log"), a.set_xlabel("u (km)"), a.set_ylabel("C(u)"), a.axhline(0, color="k", lw=0.5), a.legend(fontsize=8), a.set_title("a  heading memory")
    a = ax[1]
    r = np.array(cdf["r_m"]) / 1e3
    a.plot(r, cdf["tb"], label="turn-backs"), a.plot(r, cdf["null"], label="null (uniform on the routes)")
    a.set_xscale("log"), a.set_xlabel("distance to nearest stroke end (km)"), a.set_ylabel("cumulative share"), a.legend(fontsize=8), a.set_title("b  turn-backs vs stroke ends")
    a = ax[2]
    for k, col, lab in (("ridges", "C3", "ridge strokes"), ("routes", "C0", "routes, no turn-back")):
        g = res["G"][k]["both"]
        rr = np.array(g["r_m"]) / 1e3
        lo, hi = g["G"]["band"]
        a.plot(rr, g["G"]["value"], color=col, label=lab)
        a.fill_between(rr, lo, hi, color=col, alpha=0.2)
    a.set_xscale("log"), a.set_xlabel("r (km)"), a.set_ylabel("G(r) = <cos 2 dphi>"), a.axhline(0, color="k", lw=0.5), a.legend(fontsize=8), a.set_title("c  axial orientation correlation")
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    res = {"params": {"h_m": H_M, "lags_m": U.tolist(), "min_strokes": MIN_STROKES, "n_boot": N_BOOT, "seed": SEED, "w_m": W_M, "n_null_per_flight": N_NULL,
                      "near_m": NEAR_M, "r_edges_m": R_EDGES.tolist(), "cell_m": CELL_M, "n_segments": N_SEG, "cache": CACHE.name, "ridges": RIDGES.name}}
    masks = selection.load_masks()
    # ridges
    strokes = {r: load_strokes(r) for r in REGIONS}
    curves = {r: resample(xy, off, STROKE_STEP_PTS) for r, (xy, off, _) in strokes.items()}
    res["ridge_C"] = {"curves": ridge_c_summary(curves)}
    res["strokes"] = {r: {"n": int(len(l)), "km": float(l.sum() / 1e3), "median_km": float(np.median(l) / 1e3), "max_km": float(l.max() / 1e3)} for r, (_, _, l) in strokes.items()}
    net = json.load(open(OUT / "network.json"))["geometry"]
    ref = {"u_m": net["s_m"], "C": {"value": net["paths"]["cos"]["value"]}}
    pc = {r: resample(*load_paths(r)[:2], 25) for r in REGIONS}  # 10 m points -> 250 m
    res["ridge_C"]["paths"] = ridge_c_summary(pc)
    res["ridge_C"]["network_json_paths_both"] = {str(km): c_at(ref, km * 1e3) for km in (3, 10)}
    for k in ("curves", "paths"):
        res["ridge_C"][f"{k}_at_km"] = {str(km): c_at(res["ridge_C"][k]["both"], km * 1e3) for km in (3, 10)}
    print("ridge C", time.time() - t0, flush=True)
    # routes
    R = load_routes()
    print("routes", R.n, len(R.X), len(R.tbs), time.time() - t0, flush=True)
    chk = {}
    for ri, r in enumerate(REGIONS):
        m = np.flatnonzero(R.reg == ri)
        share = np.array([in_mask(masks[r], R.X[R.off[f]:R.off[f + 1]], R.Y[R.off[f]:R.off[f + 1]]).mean() for f in m[::10]])
        chk[r] = {"flights_checked": int(len(m[::10])), "share_points_in_mask_median": float(np.median(share)), "share_points_in_mask_mean": float(share.mean())}
    res["conversion_check"] = chk
    ridges = {}
    for r in REGIONS:
        xy, off, _ = strokes[r]
        pxy, poff, _ = load_paths(r)
        ridges[r] = {"ends": cKDTree(end_points(xy, off)), "pts": cKDTree(xy[::5]), "pends": cKDTree(end_points(pxy, poff))}
    res["turnback_ridge"], cdf = turnback_ridge(R, ridges, masks)
    del ridges
    print("task 2", time.time() - t0, flush=True)
    # G
    rng = np.random.default_rng(SEED)
    rid = ridge_segments([curves[r] for r in REGIONS])
    res["G"] = {"ridges": g_curves(sample_segments(*rid, N_SEG, rng))}
    del rid
    print("G ridges", time.time() - t0, flush=True)
    seg = route_segments(R)
    res["G"]["routes"] = g_curves(sample_segments(*seg, N_SEG, rng))
    res["G"]["n_route_segments_total"] = int(len(seg[0]))
    res["seconds"], res["peak_rss_mb"] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    (OUT / "ridge_turns.json").write_text(json.dumps(res, indent=1))
    figure(res, cdf, OUT / "ridge_turns.png")
    print("done", res["seconds"], res["peak_rss_mb"])


if __name__ == "__main__":
    main()
