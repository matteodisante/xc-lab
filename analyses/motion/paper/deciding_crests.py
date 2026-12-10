"""Deciding test crest_match of the judges' panel v7 (2026-12-10): do open high-mountain routes keep the heading memory of the crest paths?

Sample and measurements are those of relief80dep_crests.py (cache CACHE of its `build`: per piece the share of route length near the crest network `real`, the 2 moved nulls `null`, and cos at the lags
of C(u)). Three additions:

(a) a null that keeps where pilots fly: each open route turned by a random angle about its own centroid and NOT moved (pairing.null_route without the move; the turned route must keep MIN_MASK of its
    length in the mask, up to MAX_TRIES angles, else the piece has no null), N_NULL = 2 per piece (seeds [SEED, flight_id, piece, k, 1]). Stage `build` (resumable, cache CACHE_ROT).
    Crest share (within 250 m, as the 58.3% vs 37.8% of the paper) real minus null, open pieces that have both nulls; bands: pilots x days (the frozen bootstrap) and pilots x days x take-off site
    (three factors, sites = clusters within 2 km). Pass: excess >= 10 points with the lower band > 0.
(b) C(u) of the open routes against C(u) of the crest paths at 3 and 10 km, per range (Alps, Pyrenees) and the range difference with paired draws. Low mountains: no crest network exists there
    (the crest paths and the mask are built for the Alps and the Pyrenees only), so the test cannot be run.
(c) the crest paths rebuilt with the turn cut 120 / 135 / 150 deg (minimum 2 km) and the minimum path length 1 / 2 / 4 km (cut 135 deg): route - paths at 3 and 10 km. Stage `paths` builds the
    variants (crest_paths.decompose as run_paths.build, without the OSM score) into VARIANTS_DIR; the 4 km variant is the 2 km paths of at least 4 km.

    common/memguard.sh 1.5 uv run python -m analyses.motion.paper.deciding_crests build --workers 2
    common/memguard.sh 3 uv run python -m analyses.motion.paper.deciding_crests paths
    XC_FREEZE=1 common/memguard.sh 3 uv run python -m analyses.motion.paper.deciding_crests json     -> out/freeze/deciding_crest_match.json
"""

import os

for _k, _v in (("XC_FREEZE", "1"), ("MOTION_POPULATION", "relief80"), ("MOTION_DEPARTURE", "dep3km")):  # factors: the default of the freeze (pilot, day, site)
    os.environ.setdefault(_k, _v)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import resource
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.against import pairing
from analyses.motion.crests import crest_geometry as cg, crest_paths as cp, divides, ridges
from analyses.motion.paper import deciding_common as dc
from analyses.motion.paper import relief80dep_crests as rcr
from analyses.motion.unified import relief80_common as rc

NULL_TAG = 1  # fifth element of the null seeds: a stream of its own
CACHE_ROT = rcr.CACHE_ROOT / (rcr.NAME + "_rotnull_open")
VARIANTS_DIR = Path("/Volumes/SSD_DATA/xc-lab/motion/crests_deciding")
OUT = fz.out("deciding_crest_match.json")
TURNS = (120.0, 135.0, 150.0)
MINS_M = (1000.0, 2000.0, 4000.0)
REGIONS = rcr.REGIONS
U_AT = rcr.U_AT_M[1:]  # 3 km and 10 km
SEED_PATHS = 20261210


# ------------------------------------------------------------------------------------------------------------ (a) the null that stays
def rotated(route, mask, rng):
    """The route turned by a random angle about its centroid, kept in place; None if no angle keeps MIN_MASK of it in the mask in MAX_TRIES tries."""
    c, sub = route.mean(0), route[::pairing.SUB]
    for _ in range(pairing.MAX_TRIES):
        a = rng.random() * 2 * np.pi
        turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        if mask.share((sub - c) @ turn + c) >= pairing.MIN_MASK:
            return (route - c) @ turn + c
    return None


def measure_rot(row, runs):
    """Records (flight_id, piece, has_null, null rows) of the kept pieces of one flight: the same pieces as relief80dep_crests.measure_pieces."""
    got = rcr.read_flight(row, runs)
    if got is None:
        return []
    plist, _, t_dep, _, _ = got
    if np.isnan(t_dep):
        return []
    out = []
    for j, p in enumerate(plist):
        cut = rcr.dp.cut_piece(p["t0"], p["xy"], p["glide"], t_dep)
        if cut is None:
            continue
        made = rcr.piece_objects(cut[1], cut[2])
        if made is None:
            continue
        objects, info = made
        if info["n_glides"] < rcr.MIN_GLIDES:
            continue
        share = rcr.selection.route_share(rcr._STATE["masks"], objects["route_clock"])
        best = max(share, key=share.get)
        if share[best] < rcr.selection.MIN_MASK:
            continue
        r = rcr.corr.arc_resample(objects["route_clock"], objects["clock"])
        tr = rcr.tree(best)
        nulls = [rotated(r, rcr._STATE["pmask"][best], np.random.default_rng([rcr.ro.SEED, int(row.flight_id), j, k, NULL_TAG])) for k in range(rcr.N_NULL)]
        has = all(x is not None for x in nulls)
        out.append(dict(flight_id=int(row.flight_id), piece=j, has=has, null=np.array([rcr.route_row(tr, x) for x in nulls]) if has else np.zeros((rcr.N_NULL, rcr.COLS))))
    return out


def process_chunk(job):
    path, rows = job
    t0 = time.time()
    runs = rcr.ro.read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    recs, errors = [], 0
    for row in rows.itertuples():
        try:
            recs += measure_rot(row, runs.get(row.flight_id, empty))
        except Exception as e:
            errors += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    by = dict(flight_id=np.array([r["flight_id"] for r in recs], np.int64), piece=np.array([r["piece"] for r in recs], np.int64), has=np.array([r["has"] for r in recs], bool),
              null=np.array([r["null"] for r in recs]).reshape(-1, rcr.N_NULL, rcr.COLS))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **by, seconds=time.time() - t0, errors=errors, rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    tmp.replace(path)
    return path.name, len(recs), time.time() - t0, errors


def open_flights():
    rho = pd.read_parquet(rcr.dp.RHO, columns=["flight_id", "opening_class"]).set_index("flight_id")["opening_class"]
    return set(rho.index[rho == "open"].astype(int))


def build(workers, limit=None):
    masks = rcr.selection.load_masks()
    table, counts = rcr.sample_table(masks)
    table = table[table["flight_id"].isin(open_flights())].reset_index(drop=True)
    CACHE_ROT.mkdir(parents=True, exist_ok=True)
    jobs = [(CACHE_ROT / f"chunk_{i:05d}.npz", table.iloc[a:a + rcr.ro.CHUNK]) for i, a in enumerate(range(0, len(table), rcr.ro.CHUNK))]
    todo = [j for j in jobs if not j[0].exists()]
    todo = todo[:limit] if limit else todo
    (CACHE_ROT / "PARAMETERS.md").write_text(
        f"# Rotated-in-place null of the open high-mountain routes (deciding test crest_match, 2026-12-10)\n\n`analyses/motion/paper/deciding_crests.py build`. The open flights of the sample of `relief80dep_crests.py` "
        f"({len(table)} flights): per kept piece (same selection and route as that cache) {rcr.N_NULL} copies of the 10 m route turned by a random angle about the piece's centroid and not moved "
        f"(at least {pairing.MIN_MASK:.0%} of the turned route must stay in the mask, {pairing.MAX_TRIES} tries; else has = False). `null` rows = relief80dep_crests.route_row (distances to the network). "
        "Seeds [SEED, flight_id, piece, k, 1].\n")
    print(f"{len(table)} open flights, {len(jobs)} chunks, {len(todo)} to do", flush=True)
    t0 = time.time()
    if workers == 1:
        rcr.init()
        results, pool = map(process_chunk, todo), None
    else:
        pool = Pool(workers, initializer=rcr.init)
        results = pool.imap_unordered(process_chunk, todo)
    for k, (name, n, sec, err) in enumerate(results, 1):
        print(f"{name}: {n} pieces, {err} errors, {sec:.0f} s; {k}/{len(todo)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()


def load_rot():
    files = sorted(CACHE_ROT.glob("chunk_*.npz"))
    z = [np.load(f) for f in files]
    return {k: np.concatenate([x[k] for x in z]) for k in ("flight_id", "piece", "has", "null")}


# ------------------------------------------------------------------------------------------------------------ (c) the crest paths of other cuts
def variant_name(turn, min_m):
    return f"turn{turn:g}_min{min_m:g}"


def build_paths(region, turn, min_m):
    """Crest paths of `region` with the turn cut `turn` (deg over DIRECTION_M) and the minimum length `min_m`: as run_paths.build without the OSM score. Saved as paths_<region>.npz (xy, origin, off, length)."""
    folder = VARIANTS_DIR / variant_name(turn, min_m)
    if (folder / f"paths_{region}.npz").exists():
        return folder
    cp.turn_points.__defaults__ = (cp.DIRECTION_M, turn, ridges.CELL)  # the default of turn_points is bound at import
    d = dict(np.load(divides.network_folder() / f"divides_{region}.npz"))
    keep = cp.select(d["dd"], d["hr"])[d["seg"]]
    dec = cp.decompose(d["e"][keep], int(d["w"]), float(d["x0"]), float(d["y0"]))
    all_paths = cp.smooth(dec)
    L_all = np.array([cp.length(p) for p in all_paths])
    long = L_all >= min_m
    paths = [p for p, k in zip(all_paths, long) if k]
    pts = np.concatenate(paths)
    off = np.r_[0, np.cumsum([len(p) for p in paths])]
    origin = np.floor(pts.min(0))
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"paths_{region}.npz", xy=(pts - origin).astype(np.float32), origin=origin, off=off, length=L_all[long])
    print(f"{variant_name(turn, min_m)} {region}: {long.sum()} paths of {len(L_all)}, {L_all[long].sum() / 1e3:.0f} km", flush=True)
    return folder


def build_all_paths():
    for turn, m in ((120.0, 2000.0), (150.0, 2000.0), (135.0, 1000.0)):
        for r in REGIONS:
            build_paths(r, turn, m)


def paths_of(turn, min_m, region):
    """(list of paths, lengths) of a variant: the 4 km variant is the baseline of at least 4 km; the baseline folder is the one of run_paths."""
    if (turn, min_m) == (135.0, 2000.0):
        paths, z = cg.load(region)
    elif (turn, min_m) == (135.0, 4000.0):
        paths, z = cg.load(region)
        keep = np.flatnonzero(z["length"] >= 4000.0)
        return [paths[i] for i in keep], np.asarray(z["length"])[keep]
    else:
        paths, z = cg.load(region, VARIANTS_DIR / variant_name(turn, min_m))
    return paths, np.asarray(z["length"])


def path_C(paths, length, region_of, ks, s, cells_seed, size):
    """C(u) of crest paths at the lags s (rows: data + `size` draws of the 50 km cells of the first point of each path; per region and all): dict region -> (rows, lags), and entering counts."""
    off = np.r_[0, np.cumsum([len(p) for p in paths])].astype(np.int64)
    _, cos = cg.per_path(np.ascontiguousarray(np.concatenate(paths)), off, ks)
    ok = cg.enters(length, s) & np.isfinite(cos)
    first = np.array([p[0] for p in paths])
    cell = np.unique(np.floor(first / rcr.CELL_M).astype(int), axis=0, return_inverse=True)[1].ravel()
    n = cell.max() + 1
    counts = np.vstack([np.ones((1, n)), np.random.default_rng(cells_seed).multinomial(n, np.full(n, 1 / n), size=size).astype(float)])
    X = np.hstack([np.where(ok, cos, 0.0), ok.astype(float)])
    K = len(s)
    out, enter = {}, {}
    for name, m in {**{r: region_of == i for i, r in enumerate(REGIONS)}, "all": np.ones(len(paths), bool)}.items():
        Xm = X * m[:, None]
        S = np.vstack([counts[a:a + 50][:, cell] @ Xm for a in range(0, len(counts), 50)])
        with np.errstate(divide="ignore", invalid="ignore"):
            out[name] = S[:, :K] / S[:, K:]
        enter[name] = ok[m].sum(0)
    return out, enter


def at_u(C, s, u):
    return rcr.interp_rows(C, s, u)


def sc(x):
    return rcr.scalar(np.asarray(x, float))


# ------------------------------------------------------------------------------------------------------------ json
def region_paths(turn, min_m):
    paths, length, region = [], [], []
    for i, r in enumerate(REGIONS):
        p, L = paths_of(turn, min_m, r)
        paths += p
        length.append(L)
        region.append(np.full(len(p), i))
    return paths, np.concatenate(length), np.concatenate(region)


def make_json():
    t0 = time.time()
    d, counts, tot = rcr.load_cache()
    ks, s = rcr.lag_grid()
    rho = pd.read_parquet(rcr.dp.RHO, columns=["flight_id", "opening_class"]).set_index("flight_id")["opening_class"]
    is_open = (pd.Series(d["flight_id"]).map(rho) == "open").to_numpy()
    rot = load_rot()
    key = {(int(f), int(p)): i for i, (f, p) in enumerate(zip(rot["flight_id"], rot["piece"]))}
    idx = np.array([key.get((int(f), int(p)), -1) for f, p in zip(d["flight_id"], d["piece"])])
    in_rot = idx >= 0
    assert (in_rot | ~is_open).all() and not (in_rot & ~is_open).any(), "the rotated-null cache must cover the open pieces of the cache and nothing else"
    nrot = np.zeros_like(d["null"])
    has_rot = np.zeros(len(idx), bool)
    nrot[in_rot] = rot["null"][idx[in_rot]]
    has_rot[in_rot] = rot["has"][idx[in_rot]]
    n_boot = fz.nboot(rc.N_BOOT)
    tab = pd.DataFrame({"pilot": d["pilot"], "date": d["date"], "flight_id": d["flight_id"]})
    tw2 = rc.TwoWay(tab, n_boot=n_boot)  # the freeze bootstrap: pilots x days x take-off sites by default, pilots x days with XC_FREEZE_FACTORS=pilot,day
    if "site" in fz.FACTORS:
        site = tw2.sc  # the take-off site code of every piece's flight (the third factor of the freeze bootstrap)
        schemes, sizes = (("pilot_day_site", tw2),), [int(tw2.pc.max() + 1), int(tw2.dc.max() + 1), int(tw2.sc.max() + 1)]
    else:  # two-factor freeze: the three-factor scheme is added with the sites of deciding_common
        site = dc.sites().reindex(d["flight_id"]).to_numpy()
        tw3 = dc.Pigeon3(d["pilot"], dc.day_codes(tab), site, n_boot)
        schemes, sizes = (("pilot_day", tw2), ("pilot_day_site", tw3)), list(tw3.sizes)
    out = {"definition": "open high-mountain pieces of relief80dep_crests (dep3km): crest-share excess real - null at 250 m, route and crest-path C(u) at 3 and 10 km per range, crest paths of other cuts",
           "params": {"n_boot": n_boot, "null_rot_tries": pairing.MAX_TRIES, "n_null": rcr.N_NULL, "site_km": dc.SITE_KM, "u_at_m": list(U_AT), "factors_3way": sizes},
           "counts": {"open_pieces": int(is_open.sum()), "open_with_rotated_null": int(has_rot.sum()), "open_with_moved_null": int((is_open & d["has_null"]).sum()),
                      "open_with_both": int((has_rot & d["has_null"]).sum()), "sites_open": int(len(np.unique(site[is_open])))}}
    # (a)
    out["a_crest_share"] = {}
    both = has_rot & d["has_null"]
    for bname, tw in schemes:
        sub = rcr.tw_sub(tw, both)
        real, mv, rt = d["real"][both], d["null"][both].sum(1), nrot[both].sum(1)
        S = rcr.weighted(sub, np.hstack([real, mv, rt]))
        C = real.shape[1]
        res = {}
        for name, off in (("within", 1 + 2 * rcr.AT_250), ("follow", 2 + 2 * rcr.AT_250)):
            r = S[:, off] / S[:, 0]
            nm = S[:, C + off] / S[:, C]
            nr = S[:, 2 * C + off] / S[:, 2 * C]
            res[name] = {"real": rcr.scalar(r), "null_moved": rcr.scalar(nm), "null_rotated": rcr.scalar(nr), "excess_over_rotated": rcr.scalar(r - nr), "excess_over_moved": rcr.scalar(r - nm),
                         "excess_over_rotated_ge_0.10_and_band_above_0": bool(r[0] - nr[0] >= 0.10 and np.nanpercentile((r - nr)[1:], fz.PCT[0]) > 0)}
        out["a_crest_share"][bname] = {"pieces": int(both.sum()), **res}
    # routes' C(u), per range
    paths, length, region = region_paths(135.0, 2000.0)
    Cpath, enter = path_C(paths, length, region, ks, s, SEED_PATHS, n_boot)
    out["b_memory"] = {"low_mountains": "not testable: the crest network and the mountain mask exist for the Alps and the Pyrenees only", "per_range": {}}
    route = {}
    for name, m in {**{r: is_open & (d["range"] == r) for r in REGIONS}, "all": is_open}.items():
        Cr, fl = rcr.route_memory(d, tw2, m, ks, s)
        route[name] = Cr
        nk = min(rcr.keep_lags(fl), rcr.keep_lags(enter[name]))
        blk = {"pieces": int(m.sum()), "flights": int(np.unique(d["flight_id"][m]).size), "paths": int((region == REGIONS.index(name)).sum()) if name in REGIONS else int(len(paths))}
        for u in U_AT:
            a, b = at_u(Cr, s, u), at_u(Cpath[name], s, u)
            n = min(len(a), len(b))
            blk[f"{u:g}"] = {"route": sc(a), "paths": sc(b), "diff": sc(a[:n] - b[:n]), "lag_kept": bool(u <= s[nk - 1])}
        out["b_memory"]["per_range"][name] = blk
    for u in U_AT:
        ra = at_u(route["alps"], s, u) - at_u(route["pyrenees"], s, u)
        pa = at_u(Cpath["alps"], s, u) - at_u(Cpath["pyrenees"], s, u)
        n = min(len(ra), len(pa))
        out["b_memory"].setdefault("alps_minus_pyrenees", {})[f"{u:g}"] = {"route": sc(ra), "paths": sc(pa), "route_minus_paths": sc(ra[:n] - pa[:n])}
    # (c)
    out["c_variants"] = {}
    for turn, min_m in [(t, 2000.0) for t in TURNS] + [(135.0, m) for m in MINS_M if m != 2000.0]:
        pv, Lv, rv = region_paths(turn, min_m)
        Cv, ev = path_C(pv, Lv, rv, ks, s, SEED_PATHS, n_boot)
        blk = {"paths": int(len(pv)), "paths_by_range": {r: int((rv == i).sum()) for i, r in enumerate(REGIONS)}, "km": float(Lv.sum() / 1e3)}
        for u in U_AT:
            a, b = at_u(route["all"], s, u), at_u(Cv["all"], s, u)
            n = min(len(a), len(b))
            blk[f"{u:g}"] = {"route": sc(a), "paths": sc(b), "diff": sc(a[:n] - b[:n]), "ratio": sc(a[:n] / b[:n])}
        out["c_variants"][variant_name(turn, min_m)] = blk
    out["seconds"], out["peak_rss_mb"] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    fz.stamp(out, "relief80, dep3km, open high-mountain pieces: crest match tests")
    OUT.write_text(json.dumps(out, indent=1))
    print(OUT, f"{out['seconds']:.0f} s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("build", "paths", "json"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if a.stage == "build":
        build(a.workers, a.limit)
    elif a.stage == "paths":
        build_all_paths()
    else:
        make_json()


if __name__ == "__main__":
    main()
