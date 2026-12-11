"""Surrogate test on real tracks (data only, no simulation): is homing necessary for alpha*(tau) < 1/2 of all flights?

Every non-open flight (rho <= 0.8) keeps its real track up to the farthest point from the take-off. After it, the way home is replaced by outward legs of the same terrain: the route of a donor flight
(the outward part of an open flight of the terrain, chosen at random, mirrored at random and turned so that it leaves the farthest point in the direction the real flight arrived with) travelled with the
REAL clock of the way home (the arc length S(t) of the real piece, glides as flown and breaks along their chord: `objects.piece_objects`; the glide flags are kept). Open flights keep their real
track. alpha*(tau) of ALL flights is computed with the estimators of `estimate.py` (`piece_sum2`, `aggregate.chain`) on the real tracks and on the surrogate tracks, per terrain, with the freeze
bootstrap (pigeonhole pilot x day, 1000 draws, 95%) on the same sample of flights. If the dip of alpha* below 1/2 disappears with the way home replaced, the walk without a goal does not make it.
A random sample of `FRAC` of the flights of each terrain is read (default all flights; the pieces are read from the raw tracks, about 0.1 s per flight); the bootstrap is the three-factor freeze one
(pilot x day x take-off site, `relief80_common.TwoWay` under XC_FREEZE=1), the cell of a piece is its flight, so a draw weighs the pieces of a flight alike.

    XC_FREEZE=1 common/memguard.sh 4 python -m analyses.motion.model.surrogate --workers 4

Control variants (`--variant`, output `surrogate_<variant>.json`), against the objection that the operator has built-in pushes toward faster spreading that need no goal:
  alldonors_random: donors are the outward parts of ALL flights of the terrain (open and non-open, at least MIN_DONOR_ALL_M of outward route); the replacement leaves the farthest point in a random direction.
  alldonors_post:   the same donors; the replacement leaves in the direction the real flight left the farthest point in (displacement over the first HEAD_M of arc after it; random if under MIN_HEAD_M).
"""

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import aggregate as agg
from analyses.motion.decomposition import objects as ob
from analyses.motion.decomposition import run_objects as ro
from analyses.motion.decomposition import selection
from analyses.motion.model import estimate as es
from analyses.motion.model import outward as ou
from analyses.motion.paper import departure as dp
from analyses.motion.paper.departure_sample import read_flight
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import relief80_legs as rl

HERE = Path(__file__).parent
OUT = HERE / "out" / ("freeze" if fz.FREEZE else "")
SHARED = Path("/Volumes/SSD_DATA/xc-lab/motion/model/freeze")
FRAC = 1.0  # share of the flights read (the 2026-12-10 run used 0.25 and the two-factor bootstrap)
BLOCK = 100  # draws multiplied with the sums at a time (keeps the weights of a block in memory)
SEED = 20261212
N_DONOR = 200
MIN_DONOR_M = 20e3
MIN_DONOR_ALL_M = 3e3  # floor of outward route of a donor in the control variants
HEAD_M = 3000.0  # arc length over which a heading is read
MIN_HEAD_M = 100.0  # shortest displacement that gives a heading
# variant: (donors from all flights, floor of outward route [m], start heading: "arrival" = real heading of the way to the farthest point, "random", "post" = real heading of the way after it)
VARIANTS = {"default": (False, MIN_DONOR_M, "arrival"), "alldonors_random": (True, MIN_DONOR_ALL_M, "random"), "alldonors_post": (True, MIN_DONOR_ALL_M, "post")}
TERR = ("LL", "LM", "HM")
G = {}


# ------------------------------------------------------------------------------------------------------------ pieces of the method
def accept_donor(opening_class, l_out, all_flights, floor):
    """A flight is a donor when its outward route is at least `floor` m long and it is open (the default) or any flight (`all_flights`)."""
    return bool((all_flights or opening_class == "open") and l_out >= floor)


def pick_donors(cands, per_terrain, rng):
    """`per_terrain` of the candidate paths, at random (all of them when there are fewer)."""
    if len(cands) <= per_terrain:
        return list(cands)
    return [cands[i] for i in np.sort(rng.choice(len(cands), per_terrain, replace=False))]


def donor_paths(per_terrain=N_DONOR, seed=SEED, all_flights=False, floor=MIN_DONOR_M):
    """{terrain index: [path (n, 2) coarse points of the outward part of a flight, from its departure]}: the first `per_terrain` random open flights with at least MIN_DONOR_M of outward route (default);
    with `all_flights`, a random sample of `per_terrain` of the candidates among ALL flights of the terrain with at least `floor` of outward route (all chunks are read)."""
    fl = rc.load_flights(with_profile90=False)
    d = pd.read_parquet(dp.TABLE, columns=["flight_id", "s_dep", "opening_class"])
    terr = fl["profile_80"].map({"lowland": 0, "low mountains": 1, "high mountains": 2}).fillna(-1).to_numpy().astype(int)
    rng = np.random.default_rng(seed)
    out = {0: [], 1: [], 2: []}
    base = 0
    for f in rc.chunk_files():
        z = np.load(f)
        n = len(z["i"])
        oc, ot = np.r_[0, np.cumsum(z["n_coarse"])], np.r_[0, np.cumsum(z["n_tb"])]
        for r in range(n):
            i = base + r
            if terr[i] < 0 or (not all_flights and d["opening_class"].iat[i] != "open") or np.isnan(d["s_dep"].iat[i]) or (not all_flights and len(out[terr[i]]) >= per_terrain) or rng.random() > 0.08:
                continue
            a, b = oc[r], oc[r + 1]
            cs, cx, cy = (z[k][a:b].astype(float) for k in ("cs", "cx", "cy"))
            f_ = ou.outward_features(cs, cx, cy, np.zeros(0), np.zeros(0), d["s_dep"].iat[i])
            if f_ is None or not accept_donor(d["opening_class"].iat[i], f_["L_out"], all_flights, floor):
                continue
            k = f_["k_far"]
            cut = rl.cut_route(cs, cx, cy, np.zeros(0), np.zeros(0), d["s_dep"].iat[i])
            m = np.searchsorted(cut[0], f_["L_out"], side="right")
            out[terr[i]].append(np.c_[cut[1][:m] - cut[1][0], cut[2][:m] - cut[2][0]])
        base += n
        if not all_flights and all(len(v) >= per_terrain for v in out.values()):
            break
    if all_flights:
        out = {t: pick_donors(v, per_terrain, rng) for t, v in out.items()}
    return out


def heading(path, length=HEAD_M):
    """Angle of the displacement over the first `length` m of arc of a polyline."""
    arc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    k = min(int(np.searchsorted(arc, length)), len(path) - 1)
    v = path[k] - path[0]
    return float(np.arctan2(v[1], v[0]))


def donor_route(rng, donors, need_m, theta0):
    """A polyline of arc length >= need_m made of donor routes (mirrored at random), the first leaving in the direction theta0, each next one continuing the heading of the end of the one before."""
    pts, cur_theta, end = [np.zeros((1, 2))], theta0, np.zeros(2)
    have = 0.0
    while have < need_m:
        p = donors[rng.integers(len(donors))].copy()
        if rng.random() < 0.5:
            p[:, 1] = -p[:, 1]
        h = heading(p)
        c, s = np.cos(cur_theta - h), np.sin(cur_theta - h)
        q = p @ np.array([[c, s], [-s, c]]) + end
        pts.append(q[1:])
        have += float(np.hypot(*np.diff(p, axis=0).T).sum())
        end = q[-1]
        e = q[-1] - q[max(len(q) - 30, 0)]
        cur_theta = float(np.arctan2(e[1], e[0])) if np.hypot(*e) > 0 else cur_theta
    return np.vstack(pts)


def start_heading(xy, i_far, rng, start="arrival"):
    """Direction in which the replacement leaves xy[i_far]: "arrival" = real displacement over the last HEAD_M of arc of the way to it, "post" = real displacement over the first HEAD_M of arc after it,
    "random" = uniform; random too when the real displacement is under MIN_HEAD_M."""
    if start != "random":
        if start == "arrival":
            back = xy[: i_far + 1]
            arc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(back, axis=0).T))] if len(back) > 1 else np.zeros(1)
            j = int(np.searchsorted(arc, arc[-1] - HEAD_M))
            v = xy[i_far] - back[min(j, len(back) - 1)]
        else:
            fwd = xy[i_far:]
            arc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(fwd, axis=0).T))] if len(fwd) > 1 else np.zeros(1)
            j = int(np.searchsorted(arc, HEAD_M))
            v = fwd[min(j, len(fwd) - 1)] - fwd[0]
        if np.hypot(*v) > MIN_HEAD_M:
            return float(np.arctan2(v[1], v[0]))
    return float(rng.uniform(0, 2 * np.pi))


def replace_after(xy, glide, i_far, donors, rng, start="arrival"):
    """Positions of a piece with the part from index i_far replaced: the donor route travelled with the real arc-length clock of the part (piece_objects `clock`), starting at xy[i_far]; the heading
    at the start is given by `start_heading`. Returns xy unchanged when the part does not move."""
    made = ob.piece_objects(xy[i_far:], glide[i_far:])
    if made is None:
        return xy
    S = made[0]["clock"]
    theta0 = start_heading(xy, i_far, rng, start)
    path = donor_route(rng, donors, S[-1] + 1.0, theta0)
    parc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    new = np.c_[np.interp(S, parc, path[:, 0]), np.interp(S, parc, path[:, 1])] + xy[i_far]
    return np.vstack([xy[:i_far], new])


def far_piece(plist):
    """(piece number, index) of the point farthest from the first fix of the flight over all its pieces."""
    xy0 = plist[0]["xy"][0]
    best = (-1.0, 0, 0)
    for j, p in enumerate(plist):
        d = np.hypot(*(p["xy"] - xy0).T)
        k = int(np.argmax(d))
        if d[k] > best[0]:
            best = (d[k], j, k)
    return best[1], best[2]


def flight_records(plist, t_dep, nonopen, donors, rng, start="arrival"):
    """[(n, sum2, T, n_s, sum2_s, T_s)] one entry per piece after the cut: the real sums and the sums of the surrogate (the same piece when the flight is open)."""
    jf, kf = far_piece(plist)
    out = []
    for j, p in enumerate(plist):
        c = dp.cut_piece(p["t0"], p["xy"], p["glide"], t_dep)
        if c is None:
            continue
        t0, xy, glide = c
        r = es.piece_sum2(xy, glide)
        if r is None:
            continue
        s = r
        if nonopen and j >= jf:
            i_far = max(kf - int(round(t0 - p["t0"])), 0) if j == jf else 0
            if i_far < len(xy) - 1:
                xs = replace_after(xy, glide, i_far, donors, rng, start)
                s = es.piece_sum2(xs, glide) or r
        out.append((*r, *s))
    return out


# ------------------------------------------------------------------------------------------------------------ the pass over the flights
def init():
    G["donors"] = DONORS


def process(job):
    name, rows = job
    runs = ro.read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    rec = []
    for row in rows.itertuples():
        try:
            got = read_flight(row, runs.get(row.flight_id, empty))
            if got is None:
                continue
            plist, t_first, t_dep, duration, shift = got
            if np.isnan(t_dep) or not plist:
                continue
            rng = np.random.default_rng(np.random.SeedSequence([SEED, int(row.flight_id)]))
            for r in flight_records(plist, t_dep, G["nonopen"].get(int(row.flight_id), False), G["donors"][G["terr"][int(row.flight_id)]], rng, VARIANTS[G["variant"]][2]):
                rec.append((int(row.flight_id), *r))
        except Exception as e:  # a flight that fails is left out of both sets
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", flush=True)
    return rec


def cohort_arrays(rec, which):
    """chunk dict of `agg.stream` for the real (0) or the surrogate (1) pieces."""
    o = 3 * which
    return {"flight_id": np.array([r[0] for r in rec]), "n": np.array([r[1 + o] for r in rec]), "sum2": np.array([r[2 + o] for r in rec]), "T": np.array([r[3 + o] for r in rec])}


def alpha_rows(chunk, cell, W, n_cells, min_flights):
    """alpha*(tau) of the object flight, row 0 the point and one row per weight vector of W (draws, cells): (lags, (1 + draws, lags)). `cell`: the cell (a flight) of each piece."""
    M, _, _, _, F = agg.stream([chunk], cell, np.empty(0, int), np.inf, agg.SUPPORT, n_cells, n_objects=es.NOBJ, load=lambda f: f)
    rows = np.vstack([np.ones((1, n_cells)) @ M] + [W[i:i + BLOCK].astype(np.float64) @ M for i in range(0, len(W), BLOCK)])
    ok = (chunk["n"] > 0) & (chunk["T"][:, None] >= es.LAGS / agg.SUPPORT)
    fl = np.array([np.unique(chunk["flight_id"][ok[:, j]]).size for j in range(len(es.LAGS))])
    logs = agg.chain(rows, fl, min_flights, es.NOBJ)
    al = agg.alpha_of(logs)
    return es.LAGS[:logs.shape[1]], al[:, :, ob.OBJECTS.index("flight")], fl[:logs.shape[1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--frac", type=float, default=FRAC)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--variant", choices=list(VARIANTS), default="default")
    a = ap.parse_args()
    all_donors, floor, _ = VARIANTS[a.variant]
    G["variant"] = a.variant
    t0 = time.time()
    table, _ = selection.selected()
    dep = pd.read_parquet(dp.TABLE, columns=["flight_id", "opening_class", "terrain"])
    info = dep.set_index("flight_id")
    table = table[table["flight_id"].isin(info.index[info["opening_class"].notna()])].reset_index(drop=True)
    terr = table["label"].str.split("/").str[0].map({"lowland": 0, "low": 1, "high": 2})
    rng = np.random.default_rng(SEED)
    keep = np.sort(np.concatenate([rng.choice(np.flatnonzero(terr == t), int(round((terr == t).sum() * a.frac)), replace=False) for t in range(3)]))
    table, terr = table.iloc[keep].reset_index(drop=True), terr.iloc[keep].reset_index(drop=True)
    if a.limit:
        table, terr = table.iloc[:a.limit], terr.iloc[:a.limit]
    G["nonopen"] = {int(f): c != "open" for f, c in zip(table["flight_id"], info.loc[table["flight_id"], "opening_class"])}
    G["terr"] = dict(zip(table["flight_id"].astype(int), terr.astype(int)))
    global DONORS
    DONORS = donor_paths(all_flights=all_donors, floor=floor)
    print(f"{len(table)} flights, donors {[len(DONORS[t]) for t in range(3)]} {time.time() - t0:.0f} s", flush=True)
    jobs = [(i, table.iloc[k:k + 100]) for i, k in enumerate(range(0, len(table), 100))]
    rec = []
    with get_context("fork").Pool(a.workers, initializer=init) as pool:
        for n, r in enumerate(pool.imap_unordered(process, jobs), 1):
            rec += r
            if n % 20 == 0 or n == len(jobs):
                print(f"[{n}/{len(jobs)}] {len(rec)} pieces {(time.time() - t0) / 60:.1f} min", flush=True)
    rec.sort(key=lambda r: r[0])
    fid = np.array([r[0] for r in rec])
    pos = pd.Series(np.arange(len(table)), index=table["flight_id"].to_numpy().astype(int))
    row_of = pos.reindex(fid).to_numpy()
    n_boot = fz.nboot(200)
    tw = rc.TwoWay(table.assign(date=table["date"]), n_boot=n_boot, seed=rc.SEED)
    res = {"definition": __doc__.split("\n\n")[0], "terrains": {}, "params": {"n_boot": n_boot, "frac": a.frac, "seed": SEED, "donors": {c: len(DONORS[t]) for t, c in enumerate(TERR)}}}
    for t, code in enumerate(TERR):
        sel = np.flatnonzero(terr.to_numpy()[row_of] == t)
        sub = [rec[i] for i in sel]
        fr = np.flatnonzero(terr.to_numpy() == t)  # the flights of the terrain: one cell each
        W = np.empty((n_boot, len(fr)), np.float32)  # integer products of multinomial counts, exact in float32
        for b in range(n_boot):
            W[b] = tw.w(b)[fr]
        cell = np.searchsorted(fr, row_of[sel])
        out = {"pieces": len(sub), "flights": int(len(set(r[0] for r in sub))), "nonopen_flights": int(sum(G["nonopen"][r[0]] for r in {r[0]: r for r in sub}.values()))}
        for name, which in (("real", 0), ("surrogate", 1)):
            lags, al, fl = alpha_rows(cohort_arrays(sub, which), cell, W, len(fr), max(int(100 * a.frac), 20))
            lo, hi = fz.band(al[1:])
            out[name] = {"lags": lags.tolist(), "alpha": al[0].tolist(), "band": [lo.tolist(), hi.tolist()], "flights_at_lag": fl.tolist(),
                         "min_alpha": float(np.nanmin(al[0])), "min_lag": int(lags[int(np.nanargmin(al[0]))]), "below_half": [int(l) for l, v in zip(lags, al[0]) if v < 0.5],
                         "min_alpha_draws": fz.lo_hi(np.nanmin(al[1:], axis=1))}
        res["terrains"][code] = out
        print(code, out["pieces"], {k: (out[k]["min_alpha"], out[k]["min_lag"], out[k]["min_alpha_draws"]) for k in ("real", "surrogate")}, flush=True)
    note = f"relief80, {100 * a.frac:.0f}% of the flights with a departure; non-open flights: way home after the farthest point replaced by outward legs of the terrain"
    fname = "surrogate.json"
    if a.variant != "default":
        res["params"]["variant"] = {"name": a.variant, "donors_from_all_flights": all_donors, "donor_floor_m": floor, "start_heading": VARIANTS[a.variant][2]}
        note += f"; control variant {a.variant}"
        fname = f"surrogate_{a.variant}.json"
    if a.limit:  # a trial run never overwrites a result or reaches the shared folder
        fname = fname.replace(".json", f"_limit{a.limit}.json")
    fz.stamp(res, note, n_boot=n_boot, seeds={"seed": SEED})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / fname).write_text(json.dumps(res, indent=1))
    if fz.FREEZE and not a.limit:
        SHARED.mkdir(parents=True, exist_ok=True)
        if a.variant == "default" or not (SHARED / fname).exists():
            (SHARED / fname).write_bytes((OUT / fname).read_bytes())


if __name__ == "__main__":
    main()
