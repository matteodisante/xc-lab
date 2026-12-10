"""Step 5 of the relief80 turn-back study: where do the turn-backs happen?

For every turn-back (arc position s of the coarse route) the Lambert-93 point is interpolated on the route; its distance to the nearest cell of a LOWER
relief class on the Hammond map (200 m cells, common/populations.py): high mountains -> cells of plains + hills + low mountains (codes 1-3, `lower`) and of
plains + hills (codes 1-2, `lowland`); low mountains -> codes 1-2. Null: NULL_PER_TB random points per turn-back, uniform in arc on the same route over
[W, L - W] (where a turn-back can be detected), so the null has the same flights with the same weights. Also the distance to the take-off (first coarse point)
and the arc position from it. Points on cells outside the DEM (code 5) or with low coverage (0) are dropped (BD ALTI covers France only: a border flight has
unknown relief beyond it; `dem_edge` gives the share of points within EDGE_KM of such cells). Statistics per subset: median distance and share within 5 / 10 km
of the target for turn-backs and null, with 90% bands over two-way draws (pilots x days) (weighted quantiles).

    common/memguard.sh 3 uv run python -m analyses.motion.unified.relief80_where [--chunks N]
"""

import argparse
import time

import numpy as np
from scipy import ndimage

from analyses.motion import freeze as fz
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import turnbacks as tbm
from common import populations as pop

NULL_PER_TB = 10
EDGE_KM = 10.0
SHARE_KM = (5.0, 10.0)
N_DRAW = fz.nboot(200)
SEED = rc.SEED + 5


def distance_maps(terrain):
    """float32 distance (m) to the nearest cell of each target set, same shape as the map: lower (1-3), lowland (1-2), edge (outside the DEM or code 0)."""
    cls = np.where(terrain["valid"], terrain["cls"], pop.OUTSIDE)
    out = {}
    for name, codes in (("lower", (1, 2, 3)), ("lowland", (1, 2)), ("edge", (0, 5))):
        tgt = np.isin(cls, codes)
        out[name] = ndimage.distance_transform_edt(~tgt, sampling=terrain["cell"]).astype(np.float32) if tgt.any() else np.full(cls.shape, np.inf, np.float32)
    return cls, out


def lookup(terrain, grid, x, y):
    """Values of the raster `grid` at Lambert positions (NaN outside)."""
    ix = np.floor((x - terrain["x0"]) / terrain["cell"]).astype(np.int64)
    iy = np.floor((terrain["y0"] - y) / terrain["cell"]).astype(np.int64)
    inside = (ix >= 0) & (ix < grid.shape[1]) & (iy >= 0) & (iy < grid.shape[0])
    out = np.full(len(x), np.nan)
    out[inside] = grid[iy[inside], ix[inside]]
    return out


def flight_points(cs, lx, ly, tb_s, rng, W=tbm.W_M, m=NULL_PER_TB):
    """Lambert positions of the turn-backs and of m nulls per turn-back (uniform arc in [W, L - W]) of one route, with the arc positions."""
    L = cs[-1]
    s_null = rng.uniform(W, max(L - W, W), size=m * len(tb_s))
    s = np.r_[tb_s, s_null]
    return s, np.interp(s, cs, lx), np.interp(s, cs, ly)


def collect(files, terrain, cls, dmaps, table_rows):
    """Per point of every flight with a turn-back: flight row, is_null, arc s, distances to take-off, to the target sets, class of the cell."""
    rng = np.random.default_rng(SEED)
    cols = {k: [] for k in ("flight", "null", "s", "d_start", "lower", "lowland", "edge", "cls")}
    base = 0
    for f in files:
        z = np.load(f)
        nf = len(z["i"])
        n_c, n_t = z["n_coarse"], z["n_tb"]
        oc, ot = np.r_[0, np.cumsum(n_c)], np.r_[0, np.cumsum(n_t)]
        cs, lx, ly, tbs = z["cs"].astype(float), z["lx"], z["ly"], z["tb_s"].astype(float)
        for r in range(nf):
            e0, e1 = ot[r], ot[r + 1]
            if e1 == e0:
                continue
            a, b = oc[r], oc[r + 1]
            tb_s = tbs[e0:e1]
            s, x, y = flight_points(cs[a:b], lx[a:b], ly[a:b], tb_s, rng)
            n = len(s)
            cols["flight"].append(np.full(n, base + r, np.int32))
            cols["null"].append(np.r_[np.zeros(len(tb_s), bool), np.ones(n - len(tb_s), bool)])
            cols["s"].append(s)
            cols["d_start"].append(np.hypot(x - lx[a], y - ly[a]))
            for k in ("lower", "lowland", "edge"):
                cols[k].append(lookup(terrain, dmaps[k], x, y))
            cols["cls"].append(lookup(terrain, cls, x, y))
        base += nf
    return {k: np.concatenate(v) for k, v in cols.items()}


def wquantile(x_sorted, w_sorted_cum, q):
    """q-quantile of values x_sorted with cumulative weights w_sorted_cum."""
    return x_sorted[min(np.searchsorted(w_sorted_cum, q * w_sorted_cum[-1]), len(x_sorted) - 1)]


def compare(flight, null, dist, Wall):
    """Median and shares within SHARE_KM of turn-backs and of null points, with 90% bands of the two-way bootstrap. flight: row of the flight of each point;
    Wall (draws, flights): weight of each flight in each draw. The null has NULL_PER_TB points per turn-back, so each flight weighs the same in both."""
    res = {}
    for lab, mk in (("turnback", ~null), ("null", null)):
        d, fi = dist[mk], flight[mk]
        o = np.argsort(d, kind="stable")
        d, fi = d[o], fi[o]
        out = {"n": int(len(d)), "median_km": float(np.median(d) / 1e3) if len(d) else None}
        inds = {km: (d <= km * 1e3).astype(np.float32) for km in SHARE_KM}
        dr = np.full(len(Wall), np.nan)
        sh = {km: np.full(len(Wall), np.nan) for km in SHARE_KM}
        for b in range(len(Wall)):
            w = Wall[b][fi]
            tot = float(w.sum())
            if tot == 0:
                continue
            dr[b] = wquantile(d, np.cumsum(w), 0.5) / 1e3
            for km in SHARE_KM:
                sh[km][b] = float(w @ inds[km]) / tot
        out["median_band"] = [float(np.nanpercentile(dr, fz.PCT[0])), float(np.nanpercentile(dr, fz.PCT[1]))]
        for km in SHARE_KM:
            out[f"share_within_{km:g}km"] = {"value": float(inds[km].mean()) if len(d) else None, "band": [float(np.nanpercentile(sh[km], fz.PCT[0])), float(np.nanpercentile(sh[km], fz.PCT[1]))]}
        res[lab] = out
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    terrain = pop.load_map()
    cls, dmaps = distance_maps(terrain)
    print(f"distance maps {time.time() - t0:.0f} s", flush=True)
    fl = rc.load_flights(with_profile90=False)
    files = rc.chunk_files()[:a.chunks or None]
    p = collect(files, terrain, cls, dmaps, fl)
    del dmaps
    print(f"{len(p['s'])} points {time.time() - t0:.0f} s", flush=True)
    valid = np.isin(p["cls"], (1, 2, 3, 4))  # on the Hammond map with a class
    sets = rc.subsets(fl)
    out = {"params": {"null_per_turnback": NULL_PER_TB, "edge_km": EDGE_KM, "share_km": SHARE_KM, "n_draw": N_DRAW, "seed": SEED, "w_m": tbm.W_M},
           "groups": {}}
    tw = rc.TwoWay(fl, n_boot=N_DRAW)
    Wall = np.stack([tw.w(b) for b in range(N_DRAW)]).astype(np.float32)
    fid = p["flight"]
    for gi, (name, m) in enumerate(sets.items()):
        if name == "all":
            continue
        sel = m[fid]
        r = {"n_turnbacks": int((sel & ~p["null"]).sum()), "n_turnbacks_on_map": int((sel & ~p["null"] & valid).sum())}
        sv = sel & valid
        targets = ["lower", "lowland"] if name.startswith("high") else (["lowland"] if name.startswith("low mountains") else [])
        for tg in targets:
            ok = sv & np.isfinite(p[tg])
            r[tg] = compare(fid[ok], p["null"][ok], p[tg][ok], Wall)
            far = ok & (p["edge"] > EDGE_KM * 1e3)  # without the border of the DEM
            r[f"{tg}_away_from_dem_edge"] = compare(fid[far], p["null"][far], p[tg][far], Wall)
            r[f"{tg}_dem_edge_share"] = float((ok & (p["edge"] <= EDGE_KM * 1e3) & ~p["null"]).sum() / max((ok & ~p["null"]).sum(), 1))
        okd = sel
        r["take_off"] = compare(fid[okd], p["null"][okd], p["d_start"][okd], Wall)
        # the same as an arc distance from the take-off
        r["arc_from_take_off"] = compare(fid[okd], p["null"][okd], p["s"][okd], Wall)
        out["groups"][name] = r
        print(name, {k: (v["turnback"]["median_km"], v["null"]["median_km"]) for k, v in r.items() if isinstance(v, dict) and "turnback" in v}, flush=True)
    out["seconds"] = time.time() - t0
    rc.write_json("where_test" if a.chunks else "where", out)


if __name__ == "__main__":
    main()
