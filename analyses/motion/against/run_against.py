"""The routes against the crest paths: geometry (alpha*(s), C(u), the share of the bend that the crests explain), the box dimension D(r) and
the gyration tensor of the stretches, in arc length. Reads the route cache of route_cache.py and the crest paths of crests/run_paths.py,
writes out/against.json.

    common/memguard.sh 3 uv run python -m analyses.motion.against.run_against [--cache DIR] [--out DIR] [--chunks N]

A piece (a route or a crest path) enters the lag s when its length is at least s / SUPPORT, and a lag is kept while at least MIN_ENTER
pieces (routes: flights) enter it; the common s_max of a set is the last lag kept by both its routes and its crest paths. Sets: both ranges
pooled, and each range (routes by the mask of the piece). Bands: 90%, geometry.Draws.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"  # why: as the decomposition (importing aggregate sets it): one thread, set before numba is loaded

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.against import dimension, geometry, gyration, route_cache
from analyses.motion.crests import crest_geometry as cg
from analyses.motion.decomposition import aggregate, selection

OUT = Path(__file__).parent / "out"
MODEL_AUTOCORR = Path(__file__).parents[1] / "model/out/full/autocorr.json"
REGIONS = ("alps", "pyrenees")
SETS = {"pooled": None, "alps": 0, "pyrenees": 1}  # the region index of each set, None for both
DRAWS_KEPT = 6  # significant digits of the stored draws of lambda_1 and lambda_2; why: the slopes are read from them, the file stays small


def crests():
    """The crest paths of both ranges (list), their lengths, their range index, and the box results of each range."""
    paths, length, region, box = [], [], [], {}
    for r, name in enumerate(REGIONS):
        p, z = cg.load(name)
        paths += p
        length.append(z["length"])
        region.append(np.full(len(p), r))
        box[name] = cg.region_result(p, z)["box"]
    return paths, np.concatenate(length), np.concatenate(region), box


def route_pass(files, ks, ms, eps):
    """One pass over the chunks of the route cache: the columns of the pieces, and per piece the MSD and mean cosine at the lags ks, the
    gyration medians at the stretches ms, and the box counts at eps (NaN for a route shorter than the smallest class)."""
    meta, msd, cos, gy, nb = {}, [], [], [], []
    for f in files:
        m, xy, off = route_cache.read(f)
        if not len(m["L"]):
            continue
        for k, v in m.items():
            meta.setdefault(k, []).append(v)
        a, b = cg.per_path(xy, off, ks)
        msd.append(a)
        cos.append(b)
        gy.append(gyration.per_path(xy, off, ms))
        big = np.flatnonzero(m["L"] >= min(dimension.ROUTE_CLASSES_M))
        n = np.full((len(m["L"]), len(eps)), np.nan)
        if len(big):
            n[big] = cg.box_counts([xy[off[i]:off[i + 1]] for i in big], eps)
        nb.append(n)
    return {k: np.concatenate(v) for k, v in meta.items()}, np.vstack(msd), np.vstack(cos), np.concatenate(gy), np.vstack(nb)


def takeoffs():
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    return cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]


def check_model(pooled, path=MODEL_AUTOCORR):
    """The pooled routes against the model step (autocorr.json, from the per-piece sums of the model cache): the largest difference of
    C(u) over the common lags and of alpha*(s) over the lags whose window lies inside both grids."""
    if not path.exists():
        return None
    r = json.loads(path.read_text())["route"]
    u = np.array(r["u_m"])
    s = np.array(pooled["s_m"])
    mine, theirs = np.isin(s, u), np.isin(u, s)
    c = np.abs(np.array(pooled["routes"]["cos"]["value"])[mine] - np.array(r["C"]["route"]["value"])[theirs]).max()
    sa = np.array(r["msd_check"]["s_m"])
    inner = (s >= 2 * s[0]) & (s <= s[-1] / 10 ** cg.HALF_DECADE) & np.isin(s, sa)
    a = np.abs(np.array(pooled["routes"]["alpha"]["value"])[inner] - np.array(r["msd_check"]["alpha_measured"]["value"])[np.isin(sa, s[inner])]).max()
    return {"max_diff_C": float(c), "max_diff_alpha_inner": float(a), "inner_from_m": float(s[inner][0]), "inner_to_m": float(s[inner][-1])}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=route_cache.CACHE / route_cache.NAME)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--chunks", type=int, help="use only the first N chunks of the route cache (a trial)")
    args = p.parse_args()
    t0 = time.time()
    paths, Lc, region, box = crests()
    ks, s = cg.lags_m(Lc.max())
    enter_c = cg.enters(Lc, s)
    K = geometry.n_keep(enter_c.sum(0))  # the lags of the pooled crest paths: the most any set keeps
    ks, s, enter_c = ks[:K], s[:K], enter_c[:, :K]
    ms, s_g = gyration.steps(s[-1])
    off = np.r_[0, np.cumsum([len(p) for p in paths])].astype(np.int64)
    xy = np.ascontiguousarray(np.concatenate(paths))
    msd_c, cos_c = cg.per_path(xy, off, ks)
    gy_c = gyration.per_path(xy, off, ms)
    enter_gc = cg.enters(Lc, s_g)
    print(f"crests: {len(paths)} paths, {K} lags to {s[-1]:.0f} m, {len(s_g)} stretches, {time.time() - t0:.0f} s", flush=True)

    files = sorted(args.cache.glob("chunk_*.npz"))[:args.chunks]
    eps = dimension.eps_grid()
    meta, msd_r, cos_r, gy_r, nb = route_pass(files, ks, ms, eps)
    L, flight = meta["L"], meta["flight_id"]
    block, _ = aggregate.fill_blocks(meta, takeoffs())
    cell, pilot, blk = aggregate.cells(meta, block)
    draws_r = geometry.route_draws(cell, pilot, blk)
    enter_r, enter_gr = cg.enters(L, s), cg.enters(L, s_g)
    X_r = geometry.columns(msd_r, cos_r, enter_r)
    print(f"routes: {len(files)} chunks, {len(L)} pieces, {len(np.unique(flight))} flights, {len(pilot)} cells, {time.time() - t0:.0f} s", flush=True)

    out = {"cache": str(args.cache), "params": {"support": cg.SUPPORT, "min_enter": geometry.MIN_ENTER, "n_boot": geometry.N_BOOT,
                                                "step_m": cg.cp.STEP_M, "s_min_m": cg.S_MIN_M, "gyration_s_min_m": gyration.S_MIN_M,
                                                "gyration_overlap": gyration.OVERLAP},
           "counts": {"pieces": len(L), "flights": int(np.unique(flight).size), "pilots": int(pilot.max() + 1), "blocks": int(blk.max() + 1),
                      "cells": len(pilot), "crest_paths": len(paths)}, "sets": {}}
    for name, r in SETS.items():
        sc = np.ones(len(Lc), bool) if r is None else region == r
        sr = np.ones(len(L), bool) if r is None else meta["range"] == REGIONS[r]
        dc = geometry.crest_draws(int(sc.sum()))
        enter_cs, enter_rs = enter_c[sc].sum(0), geometry.flights_entering(flight[sr], enter_r[sr])
        nk = min(geometry.n_keep(enter_cs), geometry.n_keep(enter_rs))
        a_c, c_c = geometry.estimates(dc.sums(geometry.columns(msd_c[sc], cos_c[sc], enter_c[sc])), s, nk)
        a_r, c_r = geometry.estimates(draws_r.sums(X_r, sr), s, nk)
        enter_gcs, enter_grs = enter_gc[sc].sum(0), geometry.flights_entering(flight[sr], enter_gr[sr])
        ng = min(geometry.n_keep(enter_gcs), geometry.n_keep(enter_grs))
        g_c = gyration.medians(gy_c[sc], enter_gc[sc], dc, ng)
        g_r = gyration.medians(gy_r, enter_gr & sr[:, None], draws_r, ng)
        out["sets"][name] = {
            "s_m": s[:nk].tolist(), "n_crest_paths": int(sc.sum()), "n_route_pieces": int(sr.sum()), "n_route_flights": int(np.unique(flight[sr]).size),
            "enter_crests": enter_cs[:nk].tolist(), "enter_routes": enter_rs[:nk].tolist(),
            "routes": {"alpha": draws_r.quote(a_r), "cos": draws_r.quote(c_r)}, "crests": {"alpha": dc.quote(a_c), "cos": dc.quote(c_c)},
            "share": draws_r.quote(geometry.share(a_c, a_r)),
            "gyration": {"s_m": s_g[:ng].tolist(), "enter_crests": enter_gcs[:ng].tolist(), "enter_routes": enter_grs[:ng].tolist(),
                         "routes": {k: draws_r.quote(v) for k, v in g_r.items()} | {"draws": {k: np.round(g_r[k], DRAWS_KEPT).tolist() for k in ("l1", "l2")}},
                         "crests": {k: dc.quote(v) for k, v in g_c.items()} | {"draws": {k: np.round(g_c[k], DRAWS_KEPT).tolist() for k in ("l1", "l2")}}}}
        print(f"{name}: s_max {s[nk - 1]:.0f} m, gyration to {s_g[ng - 1]:.0f} m, {time.time() - t0:.0f} s", flush=True)
    out["dimension"] = {"eps": eps.tolist(), "crests": box,
                        "routes": {f"{lmin:g}": dimension.route_class(lmin, nb, X_r, L, flight, draws_r, eps, s) for lmin in dimension.ROUTE_CLASSES_M}}
    out["check_model"] = check_model(out["sets"]["pooled"])
    out["peak_rss_mb"], out["seconds"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, time.time() - t0
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "against.json").write_text(json.dumps(out))
    print(f"check against the model step: {out['check_model']}; peak {out['peak_rss_mb']:.0f} MB, {out['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
