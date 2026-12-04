"""Box dimension D(r) of the TRUNKS of the crest trees at large scales, for the comparison with Fehr et al. 2009 (one watershed line of the
Alps, yardstick 100 m to 200 km, D = 1.10 +- 0.01).

    common/memguard.sh 4 uv run python -m analyses.motion.crests.trunk_boxdim

Trunk: in each tree of the selected segments (crest_paths.select; the maximum spanning forest of crest_paths, a cycle loses its shortest chain)
the longest path, the diameter of the tree, which is the first path of crest_paths.main_branches. NOT cut at the turns, NOT dropped when
short; smoothed (curves.smooth_resample, SMOOTH_M) and resampled every STEP_M as the crest paths.
Cohort: the trunks of at least L_min, L_min = 100 km if that leaves at least MIN_TRUNKS trunks in the range, else 50 km (per range). D(r) is the
box-counting estimator of crest_geometry (N(r) - END_BOX per length of trunk, one weight per trunk, D = - d log N / d log r, central
differences of the grid of boxdim), on r from R_MIN_M to L_min / EPS_OVER_LEN. Bands: 90 %, estimate -+ Z sd over N_BOOT draws of the trunks.
Reference: D(r) of the crest paths of crest_geometry (out/geometry.json), the largest length class with at least MIN_TRUNKS paths.
Check of D = 1/alpha*: for a line whose MSD along the line grows as s^(2 alpha*) a box of side r covers the arc length s(r) at which the chord
sqrt(M(s)) = r, so N(r) ~ r^(-1/alpha) and D(r) ~ 1/alpha*(s(r)). M(s) = <|r(x+s) - r(x)|^2> over all positions x of each trunk (points every
STEP_M), pooled over the cohort with the weights of D (one weight per trunk), on a log grid of s from S_MIN_M to L_min (every cohort trunk reaches
it); alpha*(s) = 1/2 d ln M / d ln s by central differences, as D; s(r) by log interpolation of the chord; D_pred(r) = 1/alpha*(s(r)) on the grid
of D. The same bootstrap draws (same seed) give the band of D_pred and of D - D_pred (estimate -+ Z sd as D).
Network: the box count of all the points of the crest network (against/net_<region>.npz, built by against.network), a cloud and not a line:
how densely the crests fill the area. No band.
Writes out/trunk_boxdim.json and story/generated/trunk_boxdim_macros.tex (prefix tk); the figure is `figure`.
"""

import json
import resource
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from analyses.motion.crests import boxdim, crest_geometry as cg, crest_paths as cp, curves, run_paths
from analyses.motion.decomposition.macros import count, est, num

HERE = Path(__file__).parent
STORY = HERE.parents[0] / "story"
OUT = HERE / "out"
REGIONS = ("alps", "pyrenees")
L_MIN_KM = (100, 50)  # the cohort thresholds, in order of preference
MIN_TRUNKS = 10  # trunks a range must keep at the preferred L_min; why: the plan, enough for a bootstrap of the trunks
R_MIN_M = 100.0  # why: the 100 m smoothing cut-off of the crests, the shortest yardstick of Fehr et al.
EPS_OVER_LEN = 5  # r up to L_min / 5; why: the plan (boxdim.EPS_OVER_LEN is 8 for the crest paths)
NET_R_MAX_M = 20000.0
AT_M = {"OneKm": 1000.0, "TwoKm": 2000.0, "TenKm": 10000.0}  # box sizes of the macros
FEHR = (1.10, 0.01)  # D and its error, Fehr et al. 2009, a watershed line of the Alps
SEED = 20261204
S_MIN_M = cg.S_MIN_M  # shortest lag of the MSD; why: the spline cut-off of the crests


# --- the trunks -----------------------------------------------------------------------------------------------

def trunk_nodes(e):
    """The corner ids of the trunk of each tree of the graph with sides e (corner pairs): the longest path (by number of sides) of each
    tree of the maximum spanning forest, a list of arrays. The first path of each tree in crest_paths.main_branches is its diameter."""
    nodes, inv = np.unique(e, return_inverse=True)
    inv = inv.reshape(-1, 2)
    cv, off, _, _ = curves.chains_of(inv[:, 0], inv[:, 1], len(nodes))
    ends = np.r_[cv[off[:-1]], cv[off[1:] - 1]].reshape(2, -1)
    ends_node, ends_new = np.unique(ends, return_inverse=True)
    u, v = ends_new.reshape(2, -1)
    length = np.diff(off) - 1
    m = len(ends_node)
    tree = cp.spanning(u, v, length, m)
    label = connected_components(csr_matrix((np.ones(tree.sum()), (u[tree], v[tree])), shape=(m, m)), directed=False)[1]
    seen, out = set(), []
    for path in cp.main_branches(u, v, length, tree, m):
        c = label[u[path[0][0]]]
        if c in seen:
            continue
        seen.add(c)
        parts = [cv[off[k]:off[k + 1]][:: 1 if fwd else -1] for k, fwd in path]
        out.append(nodes[np.concatenate([parts[0]] + [q[1:] for q in parts[1:]])])
    return out


def trunks(region):
    """The smoothed trunks of the range: a list of (n, 2) arrays in Lambert-93 m, every STEP_M."""
    d = run_paths.load(region)
    keep = cp.select(d["dd"], d["hr"])[d["seg"]]
    w, x0, y0 = int(d["w"]), float(d["x0"]), float(d["y0"])
    return [curves.smooth_resample(cp.corner_xy(q, w, x0, y0), cp.STEP_M, cp.SMOOTH_M) for q in trunk_nodes(d["e"][keep])]


def cohort(lengths_m):
    """(L_min in m, indices of the trunks of at least L_min): the first of L_MIN_KM that leaves MIN_TRUNKS trunks, else the last."""
    for km in L_MIN_KM:
        sel = np.flatnonzero(lengths_m >= km * 1e3)
        if len(sel) >= MIN_TRUNKS:
            break
    return km * 1e3, sel


# --- the box dimension ----------------------------------------------------------------------------------------

def trunk_draws(curves_, eps, n_boot=cg.N_BOOT, seed=SEED):
    """(weights, D): the bootstrap weights over the curves (row 0 the data) and D(r) of each row, (rows, eps)."""
    w = cg.draws(len(curves_), n_boot, seed)
    return w, cg.dimension(w, cg.box_counts(curves_, eps), eps)


def trunk_dimension(curves_, eps, n_boot=cg.N_BOOT, seed=SEED):
    """D(r) at the sizes eps of a list of curves with bootstrap over the curves: {"value", "band"} over eps."""
    return cg.band(trunk_draws(curves_, eps, n_boot, seed)[1])


def lag_grid(l_max, step=cp.STEP_M, per_decade=cg.PER_DECADE):
    """(lags in samples, lags in m): per_decade per decade from S_MIN_M up to l_max (m), for points every `step` m."""
    n = np.arange(0, 6 * per_decade)
    k = np.unique(np.round(S_MIN_M / step * 10 ** (n / per_decade)).astype(int))
    k = k[(k >= 1) & (k * step <= l_max)]
    return k, k * step


def trunk_msd(curves_, ks):
    """M(s) = <|r(x + s) - r(x)|^2> over the positions x of each curve at the lags ks (samples): (curves, lags)."""
    off = np.r_[0, np.cumsum([len(c) for c in curves_])].astype(np.int64)
    return cg.per_path(np.ascontiguousarray(np.concatenate(curves_)), off, np.asarray(ks, np.int64))[0]


def predicted(w, msd, s, eps):
    """D_pred(r) = 1 / alpha*(s(r)) for each row of the weights w: (rows, eps), and s(r), (rows, eps). The MSD of the row is the weighted mean of
    msd (curves, lags); alpha* = 1/2 d ln M / d ln s (central differences); s(r) solves sqrt(M(s)) = r by log interpolation (NaN outside)."""
    ls = np.log(s)
    dp, sr = [], []
    for row in (w @ msd) / w.sum(1)[:, None]:
        lm = np.log(row)
        alpha = 0.5 * np.gradient(lm, ls)
        l_r = np.interp(np.log(eps), 0.5 * lm, ls, left=np.nan, right=np.nan)
        sr.append(np.exp(l_r))
        dp.append(1 / np.interp(l_r, ls, alpha))
    return np.array(dp), np.array(sr)


def msd_summary(w, msd, s):
    """The MSD of the data (row 0): {"s", "M", "alpha"} over the lags."""
    m = (w[0] @ msd) / w[0].sum()
    return dict(s=s.tolist(), M=m.tolist(), alpha=(0.5 * np.gradient(np.log(m), np.log(s))).tolist())


def band_lohi(x):
    """cg.band as {"value", "lo", "hi"} (lists over the columns)."""
    b = cg.band(x)
    return dict(value=b["value"], lo=b["band"][0], hi=b["band"][1])


def cloud_counts(pts, eps, offs=None):
    """Mean over the grid shifts of the number of boxes of side eps that hold a point of the cloud pts (n, 2): the whole cloud is one curve
    of boxdim.count_many (the order of the points does not matter)."""
    offs = boxdim.offsets() if offs is None else offs
    pts = np.ascontiguousarray(pts - pts.min(0))
    return boxdim.count_many(pts, np.array([0, len(pts)], np.int64), np.asarray(eps, float), offs)[0]


def cloud_dimension(pts, eps):
    """D(r) = - d log N / d log r of a cloud of points."""
    return -boxdim.local_slope(eps, cloud_counts(pts, eps))


def network_points(region):
    """The points of the crest network of the range (against.run_network, cached): (n, 2) Lambert-93 m."""
    from analyses.motion.against import route_cache, network as nw  # the cache name of the network is theirs
    return np.load(route_cache.CACHE / nw.network_name() / f"net_{region}.npz")["pos"]


def paths_reference(region):
    """The D(r) of today's crest paths (out/geometry.json): the largest length class with at least MIN_TRUNKS paths, as a dict or None."""
    g = json.loads((OUT / "geometry.json").read_text())[region]["box"]
    ok = [k for k, v in g.items() if v["paths"] >= MIN_TRUNKS]
    if not ok:
        return None
    k = max(ok, key=float)
    return dict(lmin_m=float(k), paths=g[k]["paths"], eps=g[k]["eps"], D=g[k]["D"])


def region_result(region):
    t0 = time.time()
    tr = trunks(region)
    L = np.array([cp.length(p) for p in tr])
    l_min, sel = cohort(L)
    eps = boxdim.eps_grid(R_MIN_M, l_min / EPS_OVER_LEN)
    res = dict(trees=len(tr), trunk_km_quantiles={str(q): float(np.percentile(L, q)) / 1e3 for q in (50, 90, 99)}, longest_km=float(L.max()) / 1e3,
               l_min_km=l_min / 1e3, trunks=len(sel), cohort_km=sorted((L[sel] / 1e3).tolist(), reverse=True)[:20],
               eps=eps.tolist(), paths=paths_reference(region))
    cur = [tr[i] for i in sel]
    w, dm = trunk_draws(cur, eps)
    res["D"] = cg.band(dm)
    ks, s = lag_grid(l_min)
    msd = trunk_msd(cur, ks)
    dp, _ = predicted(w, msd, s, eps)
    res["msd"] = msd_summary(w, msd, s)
    res["d_pred"] = dict(r=eps.tolist(), **band_lohi(dp))
    res["d_minus_pred"] = dict(r=eps.tolist(), **band_lohi(dm - dp))
    pts = network_points(region)
    e_net = boxdim.eps_grid(R_MIN_M, NET_R_MAX_M)
    res["network"] = dict(points=len(pts), eps=e_net.tolist(), D=cloud_dimension(pts, e_net).tolist())
    res["seconds"] = time.time() - t0
    return res


# --- the macros ----------------------------------------------------------------------------------------------

def at_log(q, x, x0):
    """The value and the band of the quote q ({"value", "band"} over x) at x0, linear in log x."""
    return [float(np.interp(np.log(x0), np.log(x), np.array(v))) for v in (q["value"], *q["band"])]


def macros(r):
    """The macros (names of letters only, to be prefixed by tk) from the dict of out/trunk_boxdim.json."""
    m = {}
    for region in REGIONS:
        c, n = r[region], region.capitalize()
        eps = np.array(c["eps"])
        m[f"Trunks{n}"], m[f"LMinKm{n}"], m[f"LongestKm{n}"] = count(c["trunks"]), num(c["l_min_km"], 0), num(c["longest_km"], 0)
        m[f"Trees{n}"] = count(c["trees"])
        for name, x in AT_M.items():
            est(m, f"D{name}{n}", *(lambda t: (t[0], t[1:]))(at_log(c["D"], eps, x)), fmt=num)
        for key, tag in (("d_pred", "DPred"), ("d_minus_pred", "DDiff")):
            for name, x in AT_M.items():
                q = c[key]
                v, lo, hi = (float(np.interp(np.log(x), np.log(q["r"]), np.array(q[k]))) for k in ("value", "lo", "hi"))
                est(m, f"{tag}{name}{n}", v, (lo, hi), fmt=num)
        q = c["d_minus_pred"]
        r_m, diff = np.array(q["r"]), np.abs(np.array(q["value"]))
        inside = (r_m >= AT_M["OneKm"]) & (r_m <= AT_M["TenKm"])
        k = int(np.flatnonzero(inside)[np.argmax(diff[inside])])
        m[f"DDiffMaxOneTenKm{n}"], m[f"DDiffMaxAtKm{n}"] = num(diff[k]), num(r_m[k] / 1e3, 0)  # largest |D - 1/alpha*| from 1 to 10 km, and where
        d_max = {k: v[-1] for k, v in (("value", c["D"]["value"]), ("lo", c["D"]["band"][0]), ("hi", c["D"]["band"][1]))}
        est(m, f"DMax{n}", d_max["value"], (d_max["lo"], d_max["hi"]))
        m[f"RMaxKm{n}"] = num(eps[-1] / 1e3, 0)
        e_net = np.array(c["network"]["eps"])
        for name in ("OneKm", "TenKm"):
            m[f"NetD{name}{n}"] = num(float(np.interp(np.log(AT_M[name]), np.log(e_net), c["network"]["D"])))
    m["FehrD"], m["FehrError"] = num(FEHR[0]), num(FEHR[1])
    return m


def write_macros(m, path):
    path.write_text("".join(f"\\newcommand{{\\tk{k}}}{{{v}}}\n" for k, v in sorted(m.items())))


# --- the figure ----------------------------------------------------------------------------------------------

def figure(r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analyses.motion import figstyle as fs
    fs.apply()
    fig, ax = plt.subplots(figsize=(fs.TEXT_WIDTH_IN, 3.3))
    ax.axhspan(FEHR[0] - FEHR[1], FEHR[0] + FEHR[1], color=fs.GUIDE, alpha=0.6, lw=0)
    ax.text(0.01, FEHR[0] + 0.02, "Fehr et al. 2009, Alps", transform=ax.get_yaxis_transform(), ha="left", va="bottom", color="#555555")
    for region in REGIONS:
        c, col, n = r[region], fs.REGION_COLOR[region], region.capitalize()
        eps = np.array(c["eps"]) / 1e3
        ax.fill_between(eps, *c["D"]["band"], color=col, alpha=0.25, lw=0)
        ax.plot(eps, c["D"]["value"], color=col, lw=fs.LW, label=f"{n}: trunks of at least {c['l_min_km']:g} km ({c['trunks']})")
        ax.plot(np.array(c["d_pred"]["r"]) / 1e3, c["d_pred"]["value"], color=col, lw=0.8, ls="-.", label=f"{n}: 1/α* of the trunks, from the MSD")
        if c["paths"]:
            p = c["paths"]
            ax.plot(np.array(p["eps"]) / 1e3, p["D"]["value"], color=col, lw=0.8, ls=":", label=f"{n}: main ridge lines of at least {p['lmin_m'] / 1e3:g} km ({p['paths']})")
        ax.plot(np.array(c["network"]["eps"]) / 1e3, c["network"]["D"], color=col, lw=0.8, ls=(0, (5, 2)), label=f"{n}: whole network (points)")
    ax.set_xscale("log")
    ax.set_xlabel("box size r (km)")
    ax.set_ylabel("box dimension D(r)")
    ax.set_ylim(0.9, 2.05)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    fig.savefig(path)
    plt.close(fig)


def main():
    res = {region: region_result(region) for region in REGIONS}
    for region in REGIONS:
        print(region, f"{res[region]['seconds']:.0f} s", res[region]["trunks"], "trunks", flush=True)
    res.update(n_boot=cg.N_BOOT, peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30)
    OUT.mkdir(exist_ok=True)
    (OUT / "trunk_boxdim.json").write_text(json.dumps(res))
    (STORY / "generated").mkdir(exist_ok=True)
    write_macros(macros(res), STORY / "generated" / "trunk_boxdim_macros.tex")
    (STORY / "figures").mkdir(exist_ok=True)
    figure(res, STORY / "figures" / "trunk_boxdim.pdf")
    print(f"peak {res['peak_gb']:.2f} GB")


if __name__ == "__main__":
    main()
