"""What the route does inside legs and across turn-backs, in the air frame and over the ground (motion paper).

Q1 (inside legs): does the heading lose memory inside legs? C_0(u) = heading memory of pairs of points with no turn-back between them, C_all(u), p_0(u) (share of such pairs), with bands.
Q2 (wind or relief): the same C_0 and C_all per wind class of the day; ground minus air per class, paired on the same draws.
Q3 (across turn-backs): C1 = direction memory D(j) = mean cos of the angle between the chords of legs k and k+j (legs with a chord >= 3 km), j = 1..4, beside D(1)^j (independent
reversals); C2 = each later complete leg projected on the first leg's chord: mean length of forward and backward legs, their ratio, net share sum(proj) / sum|proj|.

Same flights, frames, coarse route (500 m), detector (3 km / 120 deg), departure cut (dep3km) and per-flight feature vector as `air_c0.py` (whose cache sums per cell and cannot give bands);
here one row per flight. Legs = departure -> first turn-back -> ... -> landing on the coarse route after the departure; chord = end minus start of the leg on the route; the last leg
is censored at landing (its direction is valid, its length is not: it enters C1 but not C2's lengths).

Stage `build`: CACHE/chunk_<a>.npz per chunk (resumable): per flight and frame the five rows of the feature vector that give C_0, C_all, p_0 (flight-weighted sums SC, FN, P of the
no-turn-back class, A, F; 5 x 31 lags) and the legs (chord dx, dy in m, arc in m); CACHE/meta.parquet (flight id, terrain, class, pilot, day, wind of the day) + PARAMETERS.md.
Stage `analysis`: out/freeze/inside_legs.json (XC_FREEZE=1: 1000 draws, 95%; lab: 200 draws, 90%; pigeonhole bootstrap of the freeze factors, relief80_common.TwoWay) and, with
`--stage figures`, out/freeze/figures/inside_legs_{c0,wind,dirs}.{pdf,png} from that JSON.

    common/memguard.sh 2 uv run python -m analyses.motion.model.inside_legs --stage build --workers 3 [--limit-chunks N]
    XC_FREEZE=1 XC_ALLOW_DIRTY=1 common/memguard.sh 6 uv run python -m analyses.motion.model.inside_legs --stage analysis
    XC_FREEZE=1 common/memguard.sh 2 uv run python -m analyses.motion.model.inside_legs --stage figures
"""

import argparse
import glob
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np

from analyses.motion import freeze as fz
from analyses.motion.unified import relief80_legs as rl
from analyses.motion.unified import turnbacks as tb

HERE = Path(__file__).parent
OUT = HERE / "out" / ("freeze" if fz.FREEZE else "")
CACHE = Path("/Volumes/SSD_DATA/xc-lab/motion/model/inside_legs_dep3km")
FRAMES = ("g", "a")
TERRAINS = ("LL", "LM", "HM")
TERR_NAME = {"LL": "lowland", "LM": "low mountains", "HM": "high mountains"}
NL = rl.NL  # lags of the feature vector
ROWS = ("SC0", "FN0", "P0", "A", "F")  # compact vector: these five rows of NL lags, in this order
MIN_FLIGHTS = 100  # flights at a lag for it to be reported
KM_AT = (10, 30, 60, 100)
KM_WIND = (30, 60)
MIN_CHORD_M = 3000.0
JS = (1, 2, 3, 4)
MIN_CELL = 30  # a cell with fewer flights is not reported
G = {}


# ------------------------------------------------------------------------------------------------------------ 1. one route
def compact(v):
    """The five rows of the flight vector `v` (relief80_legs.flight_vector) that rebuild C_0, C_all, p_0: SC and FN and P of class 0 (no turn-back between the pair), A, F."""
    out = []
    for name in ("cache_SC", "cache_FN", "cache_P"):
        a = rl.FEATURES[name][0]
        out.append(v[a:a + NL])
    for name in ("cache_A", "cache_F"):
        a, b, _ = rl.FEATURES[name]
        out.append(v[a:b])
    return np.concatenate(out)


def legs_of(cs, cx, cy, tb_s):
    """Legs of a cut route (polyline arc cs, positions cx, cy; turn-backs at arc tb_s): chord vectors dx, dy and arc lengths (m) of departure -> turn-back -> ... -> end.
    Legs of zero arc (a turn-back at the departure) are dropped."""
    b = np.r_[0.0, np.sort(np.asarray(tb_s, float)), cs[-1]]
    px, py = np.interp(b, cs, cx), np.interp(b, cs, cy)
    arc = np.diff(b)
    keep = arc > 0
    return np.diff(px)[keep], np.diff(py)[keep], arc[keep]


def route_pieces(t, x, y, t_dep):
    """(compact vector (5 NL,), (dx, dy, arc) of the legs) of the route of fixes (t, x, y) cut at the time t_dep, as `air_c0.route_vector`; None if the route is too short after the
    departure. The vector is zeros when no tangents exist (the flight then adds nothing to the curves, as in air_c0)."""
    k = tb.coarse(t, x, y)
    px, py, pt = np.asarray(x, float)[k], np.asarray(y, float)[k], np.asarray(t, float)[k]
    s = tb.arc(px, py)
    s_tb, ang, _ = tb.turnbacks(px, py)
    i = int(np.searchsorted(pt, t_dep, side="right"))
    if i >= len(pt) or t_dep < pt[0]:
        return None
    f = (t_dep - pt[i - 1]) / (pt[i] - pt[i - 1]) if i > 0 and pt[i] > pt[i - 1] else 0.0
    s_dep = s[i - 1] + f * (s[i] - s[i - 1]) if i > 0 else 0.0
    cut = rl.cut_route(s, px, py, s_tb, ang, s_dep)
    if cut is None:
        return None
    v = rl.flight_vector(*cut)
    return (np.zeros(len(ROWS) * NL) if v is None else compact(v)), legs_of(*cut[:4])


# ------------------------------------------------------------------------------------------------------------ 2. build
def chunk(a):
    from analyses.motion.decomposition import cleaned as cl
    from analyses.motion.paper import wind_air as wa
    from analyses.motion.unified import run_turnbacks as rt
    out = CACHE / f"chunk_{a:05d}.npz"
    if out.exists():
        return a, 0
    ids, rows = [], []
    for item in cl.stream(rt.DISCIPLINE, G["ids"], a, a + rt.CHUNK):
        fid = int(item["flight"])
        t = np.asarray(item["t"], float) - item["t"][0]
        xa, ya = wa.air_positions(t, item["E"], item["N"], G["wins"].get(fid, {}), G["fb"][fid], G["shift"][fid])
        ids.append(fid)
        rows.append({f: route_pieces(t, px, py, G["t_dep"][fid]) for f, (px, py) in (("g", (item["E"], item["N"])), ("a", (xa, ya)))})
    z = {"flight_id": np.array(ids, np.int64)}
    for f in FRAMES:
        zero = np.zeros(0)
        z[f"vec_{f}"] = np.array([r[f][0] if r[f] else np.zeros(len(ROWS) * NL) for r in rows], np.float32).reshape(len(rows), len(ROWS) * NL)
        z[f"n_legs_{f}"] = np.array([len(r[f][1][0]) if r[f] else 0 for r in rows], np.int32)
        for k, name in enumerate(("dx", "dy", "arc")):
            z[f"{name}_{f}"] = np.concatenate([r[f][1][k] if r[f] else zero for r in rows] + [zero])
        z[f"ok_{f}"] = np.array([r[f] is not None for r in rows])
    tmp = CACHE / f"tmp_{a:05d}.npz"
    np.savez(tmp, **z)
    tmp.rename(out)
    return a, len(ids)


def write_parameters(n):
    (CACHE / "PARAMETERS.md").write_text(
        "# inside_legs_dep3km\n\nWritten by `analyses/motion/model/inside_legs.py --stage build` (2026-12-13). One row per flight of the cohort of `air_c0.py` / `air_legs.py` "
        f"({n} flights: open or returned, a departure (3 km), a climb-wind estimate), ground (g) and air (a) frame, route after the departure cut: coarse 500 m, detector 3 km / 120 deg.\n\n"
        "- chunk_<first row group>.npz (chunks of `unified/run_turnbacks`): flight_id (n,); per frame suffix g / a: vec (n, 5 x 31) float32 = rows SC0, FN0, P0, A, F (each 31 lags of "
        "`noturn_memory.U`) of `relief80_legs.flight_vector` (SC0, FN0, P0: class 'no turn-back between the pair', flight-weighted); n_legs (n,); dx, dy, arc (sum n_legs,) chord "
        "vector and arc length in m of the legs departure -> turn-back -> ... -> landing (the last leg of a flight is censored); ok (n,) False where the route is shorter than the departure.\n"
        "- meta.parquet: flight_id, terrain (profile_80), cls (open / returned), pilot, date, W (wind of the day, m/s), wcls (class 0-3 of 0-2, 2-3, 3-4, >4 m/s).\n")


def run_build(workers, limit=None):
    import pandas as pd
    from analyses.motion.decomposition import cleaned as cl
    from analyses.motion.paper import wind_air as wa
    from analyses.motion.paper import wind_terrain as wt
    from analyses.motion.unified import run_turnbacks as rt
    w = wt.read_windows()
    wind = wt.flight_wind(w)
    t = wt.load_table(wind)
    c, wv, fb = wa.cohort_table(t, w, wind)
    fids = c["flight_id"].astype(int)
    G.update(ids={str(f) for f in fids}, wins=wv, fb=fb, shift=dict(zip(fids, c["shift"])), t_dep=dict(zip(fids, c["t_dep"])))
    CACHE.mkdir(parents=True, exist_ok=True)
    write_parameters(len(c))
    info = t.set_index("flight_id").loc[fids]
    pd.DataFrame({"flight_id": fids.to_numpy(), "terrain": info["profile_80"].to_numpy(), "cls": info["cls"].to_numpy(), "pilot": info["pilot"].to_numpy(),
                  "date": info["date"].astype(str).to_numpy(), "W": info["W"].to_numpy(), "wcls": info["wcls"].to_numpy()}).to_parquet(CACHE / "meta.parquet")
    starts = list(range(0, cl.n_row_groups(rt.DISCIPLINE), rt.CHUNK))
    todo = [a for a in starts if not (CACHE / f"chunk_{a:05d}.npz").exists()]
    todo = todo[:limit] if limit else todo
    print(len(c), "flights;", len(starts), "chunks,", len(todo), "to do", flush=True)
    t0 = time.time()
    if workers <= 1:
        for n, a in enumerate(todo, 1):
            print(f"[{n}/{len(todo)}] chunk {a}: {chunk(a)[1]} flights {(time.time() - t0) / 60:.1f} min", flush=True)
    else:
        with get_context("fork").Pool(workers) as pool:
            for n, (a, nf) in enumerate(pool.imap_unordered(chunk, todo), 1):
                print(f"[{n}/{len(todo)}] chunk {a}: {nf} flights {(time.time() - t0) / 60:.1f} min", flush=True)


def read_cache():
    """The cache as arrays over flights: ids (n,), per frame vec (n, 5 NL) float32, ok (n,), leg arrays (flat, with the flight row of each leg in `fl`)."""
    zs = [np.load(f) for f in sorted(glob.glob(str(CACHE / "chunk_*.npz")))]
    d = {"flight_id": np.concatenate([z["flight_id"] for z in zs])}
    for f in FRAMES:
        d[f"vec_{f}"] = np.concatenate([z[f"vec_{f}"] for z in zs])
        d[f"ok_{f}"] = np.concatenate([z[f"ok_{f}"] for z in zs])
        n_legs = np.concatenate([z[f"n_legs_{f}"] for z in zs])
        d[f"fl_{f}"] = np.repeat(np.arange(len(n_legs)), n_legs)
        for k in ("dx", "dy", "arc"):
            d[f"{k}_{f}"] = np.concatenate([z[f"{k}_{f}"] for z in zs])
    return d


# ------------------------------------------------------------------------------------------------------------ 3. statistics from the legs (pure functions)
def last_leg(fl):
    """Mask of the last leg of each flight (legs of a flight are consecutive, `fl` = flight row of each leg)."""
    return np.r_[fl[1:] != fl[:-1], True] if len(fl) else np.zeros(0, bool)


def first_leg(fl):
    return np.r_[True, fl[1:] != fl[:-1]] if len(fl) else np.zeros(0, bool)


def pair_sums(fl, dx, dy, n, js=JS, min_chord=MIN_CHORD_M):
    """Per flight sums over the pairs of legs (k, k + j) of cos(angle between their chords), legs with a chord >= min_chord (the last leg included): array (n, 2 len(js)), columns
    S_j (sum of cos) then N_j (number of pairs); j counts turn-backs between the legs (leg index in the flight, short legs kept in the count)."""
    c = np.hypot(dx, dy)
    ok = c >= min_chord
    ux, uy = dx / np.where(ok, c, 1.0), dy / np.where(ok, c, 1.0)
    out = np.zeros((n, 2 * len(js)))
    for i, j in enumerate(js):
        if len(fl) <= j:
            continue
        m = (fl[:-j] == fl[j:]) & ok[:-j] & ok[j:]
        cs = ux[:-j] * ux[j:] + uy[:-j] * uy[j:]
        out[:, i] = np.bincount(fl[:-j][m], cs[m], minlength=n)
        out[:, len(js) + i] = np.bincount(fl[:-j][m], minlength=n)
    return out


FWD_COLS = ("sum_pos", "n_pos", "sum_neg", "n_neg", "chord_pos", "chord_neg")


def forward_sums(fl, dx, dy, n, min_chord=MIN_CHORD_M):
    """Per flight sums for the forward / backward legs: each complete later leg (legs 2..n-1: not the first, not the last) projected on the unit vector of the first leg's chord
    (the first leg needs a chord >= min_chord). Columns FWD_COLS: sum and number of the positive projections, sum of |projection| and number of the negative ones, and the sums of
    the chord lengths of the legs of each sign. Returns (n, 6)."""
    out = np.zeros((n, len(FWD_COLS)))
    if len(fl) == 0:
        return out
    first, last = first_leg(fl), last_leg(fl)
    c = np.hypot(dx, dy)
    ux, uy = np.full(n, np.nan), np.full(n, np.nan)
    f0 = np.flatnonzero(first & (c >= min_chord))
    ux[fl[f0]], uy[fl[f0]] = dx[f0] / c[f0], dy[f0] / c[f0]
    p = dx * ux[fl] + dy * uy[fl]
    use = ~first & ~last & np.isfinite(p)
    pos, neg = use & (p > 0), use & (p < 0)
    for i, (m, v) in enumerate(((pos, p), (pos, 1.0), (neg, -p), (neg, 1.0), (pos, c), (neg, c))):
        out[:, i] = np.bincount(fl[m], (v if isinstance(v, np.ndarray) else np.full(len(fl), v))[m], minlength=n)
    return out


def fwd_stats(S):
    """From weighted sums S (..., 6) (FWD_COLS): mean projected length of forward and backward legs, their ratio, net share sum(proj) / sum|proj|, mean chord of each; arrays over the
    leading axes."""
    sp, npos, sn, nneg, cp, cn = (S[..., i] for i in range(6))
    with np.errstate(invalid="ignore", divide="ignore"):
        mp, mn = sp / npos, sn / nneg
        return {"mean_fwd_m": mp, "mean_bwd_m": mn, "ratio": mp / mn, "net_share": (sp - sn) / (sp + sn), "chord_fwd_m": cp / npos, "chord_bwd_m": cn / nneg}


# ------------------------------------------------------------------------------------------------------------ 4. curves from the per-flight vectors
def split_rows(S):
    """Weighted sums (D, 5 NL) -> dict of the five rows (D, NL)."""
    return {r: S[:, i * NL:(i + 1) * NL] for i, r in enumerate(ROWS)}


def curves_from_sums(S):
    """C_0, C_all, p_0 of the draws (D, NL) from the weighted sums of the compact vectors (as relief80_legs.decomp_summary with flight_weighted=True)."""
    r = split_rows(S)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"C_0": r["SC0"] / r["FN0"], "C_all": r["A"] / r["F"], "p_0": r["P0"] / r["F"]}, r["F"][0]


def n_valid(F0, minf=MIN_FLIGHTS):
    """Number of lags kept: up to the first where fewer than `minf` flights enter (data row)."""
    ok = F0 >= minf
    return len(ok) if ok.all() else int(np.argmin(ok))


def pb(v):
    """{value, band} of the draws v (data first, then draws)."""
    v = np.asarray(v, float)
    return {"value": None if np.isnan(v[0]) else float(v[0]), "band": fz.lo_hi(v[1:]) if np.isfinite(v[1:]).any() else [None, None]}


def at_km(u, Y, km):
    """{value, band} of the draws Y (D, lags) interpolated at km, None beyond the valid lags."""
    if km * 1e3 > u[-1]:
        return None
    return pb(np.array([np.interp(km * 1e3, u, y) for y in Y]))


def curve_json(u_m, Y):
    lo, hi = fz.lo_hi(Y[1:], axis=0)
    return {"value": [None if np.isnan(v) else float(v) for v in Y[0]], "band": [[None if np.isnan(v) else v for v in lo], [None if np.isnan(v) else v for v in hi]]}


def cell_curves(S, with_p0=False):
    """JSON of the curves of a cell from the weighted sums S (D, 5 NL): flights, u_km, C_0, C_all (p_0), values at KM_AT; None if no lag has MIN_FLIGHTS flights."""
    from analyses.motion.model import noturn_memory as nm
    cv, F0 = curves_from_sums(S)
    nl = n_valid(F0)
    if nl == 0:
        return None
    u = nm.U[:nl]
    res = {"flights": int(F0[0]), "u_km": (u / 1e3).tolist(), "n_lags": nl}
    names = ("C_0", "C_all") + (("p_0",) if with_p0 else ())
    for k in names:
        res[k] = curve_json(u, cv[k][:, :nl])
    res["at_km"] = {str(km): {k: at_km(u, cv[k][:, :nl], km) for k in names} for km in KM_AT}
    res["_draws"] = {k: cv[k][:, :nl] for k in ("C_0", "C_all")}
    res["_u"] = u
    return res


# ------------------------------------------------------------------------------------------------------------ 5. analysis
def weights(tw, rows_idx):
    """(1 + n_boot, n) weights of the flights `rows_idx` (rows of the flight table of `tw`): ones for the data, then the pigeonhole draws (as relief80_common.TwoWay.w)."""
    w = tw.A[:, tw.pc[rows_idx]] * tw.B[:, tw.dc[rows_idx]]
    if tw.C is not None:
        w = w * tw.C[:, tw.sc[rows_idx]]
    return np.vstack([np.ones(len(rows_idx)), w.astype(np.float64)])


def analysis(n_boot=None):
    import pandas as pd
    from analyses.motion.paper import wind_air as wa
    from analyses.motion.paper import wind_terrain as wt
    from analyses.motion.unified import relief80_common as rc
    n_boot = n_boot or fz.nboot(200)
    w = wt.read_windows()
    t = wt.load_table(wt.flight_wind(w))
    d = read_cache()
    rows = wa.rows_in(t, {"flight_id": pd.Series(d["flight_id"])})
    meta = pd.read_parquet(CACHE / "meta.parquet").set_index("flight_id").loc[d["flight_id"]]
    tm = wt.terrain_masks(t)
    cls = t["cls"].to_numpy()[rows]
    wcls = t["wcls"].to_numpy()[rows]
    assert (meta["wcls"].to_numpy() == wcls).all() and (meta["cls"].to_numpy() == cls).all(), "meta.parquet disagrees with the flight table"
    pil = t["pilot"].to_numpy()[rows]
    tw = rc.TwoWay(t, n_boot=n_boot, seed=rc.SEED)
    n = len(rows)
    res = {"A": {}, "B": {}, "B_diff": {}, "C1": {}, "C2": {}}
    sel = {terr: tm[terr][rows] for terr in TERRAINS}
    sums = {f: {} for f in FRAMES}  # per frame: per-flight sums of the pairs and of the forward / backward legs
    for f in FRAMES:
        sums[f]["pairs"] = pair_sums(d[f"fl_{f}"], d[f"dx_{f}"], d[f"dy_{f}"], n)
        sums[f]["fwd"] = forward_sums(d[f"fl_{f}"], d[f"dx_{f}"], d[f"dy_{f}"], n)
    draws_store = {}

    def wsum(X, idx, W):
        return W @ np.asarray(X[idx], np.float64)

    for terr in TERRAINS:
        m_open = sel[terr] & (cls == "open")
        for f in FRAMES:
            ok = d[f"ok_{f}"]
            # A: curves of open flights
            idx = np.flatnonzero(m_open & ok)
            if len(idx) >= MIN_CELL:
                W = weights(tw, rows[idx])
                c = cell_curves(wsum(d[f"vec_{f}"], idx, W), with_p0=True)
                if c:
                    for k, v in c.pop("_draws").items():
                        draws_store[f"A/{terr}/{f}/{k}"] = v
                    c.pop("_u")
                    c["pilots"] = int(len(set(pil[idx])))
                    res["A"].setdefault(terr, {})[f] = c
            # B: per wind class
            for k in range(len(wt.WIND_CLASSES)):
                idx = np.flatnonzero(m_open & ok & (wcls == k))
                if len(idx) < MIN_CELL:
                    continue
                W = weights(tw, rows[idx])
                S = wsum(d[f"vec_{f}"], idx, W)
                c = cell_curves(S)
                if c:
                    dr = c.pop("_draws")
                    c.pop("_u")
                    u = np.array(c["u_km"]) * 1e3
                    c["at_km"] = {str(km): {kk: at_km(u, dr[kk], km) for kk in ("C_0", "C_all")} for km in KM_WIND}
                    for kk in ("C_0", "C_all"):
                        for km in KM_WIND:
                            if km * 1e3 <= u[-1]:
                                draws_store[f"B/{terr}/{f}/{k}/{kk}/{km}"] = np.array([np.interp(km * 1e3, u, y) for y in dr[kk]])
                    c["pilots"] = int(len(set(pil[idx])))
                    res["B"].setdefault(terr, {}).setdefault(f, {})[str(k)] = c
            # C1: direction memory across turn-backs, open flights
            idx = np.flatnonzero(m_open)
            if len(idx) >= MIN_CELL:
                W = weights(tw, rows[idx])
                S = W @ sums[f]["pairs"][idx]
                nj = len(JS)
                with np.errstate(invalid="ignore", divide="ignore"):
                    D = S[:, :nj] / S[:, nj:]
                    D1 = D[:, :1] ** np.array(JS)[None, :]
                P = sums[f]["pairs"][idx]
                res["C1"].setdefault(terr, {})[f] = {
                    "flights": int(len(idx)), "pilots": int(len(set(pil[idx]))),
                    "D": {str(j): pb(D[:, i]) for i, j in enumerate(JS)}, "D1_power": {str(j): pb(D1[:, i]) for i, j in enumerate(JS)},
                    "D_minus_D1_power": {str(j): pb(D[:, i] - D1[:, i]) for i, j in enumerate(JS)},
                    "pairs": {str(j): int(P[:, nj + i].sum()) for i, j in enumerate(JS)}, "flights_with_pairs": {str(j): int((P[:, nj + i] > 0).sum()) for i, j in enumerate(JS)}}
            # C2: forward against backward, open and returned flights
            for cl_ in ("open", "returned"):
                idx = np.flatnonzero(sel[terr] & (cls == cl_))
                if len(idx) < MIN_CELL:
                    continue
                W = weights(tw, rows[idx])
                st = fwd_stats(W @ sums[f]["fwd"][idx])
                X = sums[f]["fwd"][idx]
                cell = {"flights": int(len(idx)), "pilots": int(len(set(pil[idx]))), "legs_fwd": int(X[:, 1].sum()), "legs_bwd": int(X[:, 3].sum()), "flights_with_legs": int(((X[:, 1] + X[:, 3]) > 0).sum())}
                for k, v in st.items():
                    cell[k] = pb(v / 1e3 if k.endswith("_m") else v)
                res["C2"].setdefault(cl_, {}).setdefault(terr, {})[f] = cell
    # B: ground minus air per terrain x wind class, paired on the same draws
    for terr, byf in res["B"].items():
        for k in byf.get("g", {}):
            if k not in byf.get("a", {}):
                continue
            out = {"flights_g": byf["g"][k]["flights"], "flights_a": byf["a"][k]["flights"]}
            for kk in ("C_0", "C_all"):
                for km in KM_WIND:
                    gk, ak = f"B/{terr}/g/{k}/{kk}/{km}", f"B/{terr}/a/{k}/{kk}/{km}"
                    if gk in draws_store and ak in draws_store:
                        out[f"{kk}_{km}km"] = pb(draws_store[gk] - draws_store[ak])
            res["B_diff"].setdefault(terr, {})[k] = out
    res["definition"] = fz.label(
        "heading memory inside legs (C_0: pairs with no turn-back between them; C_all; p_0 = their share) and direction memory across turn-backs, of the route after the departure (500 m coarse "
        "route, detector 3 km / 120 deg), ground frame (g) and air frame (a: fixes minus the cumulative window wind), same flights as air_c0 / air_legs (open or returned, a departure, a "
        "wind estimate); curves flight-weighted (one weight per flight), lags with >= 100 flights; A, B, C1: open flights; B: per class of the day's wind (0-2, 2-3, 3-4, >4 m/s), ground minus "
        "air on the same draws; C1: D(j) = mean cos of the angle between the chords of legs k and k+j over all pairs within flights (chords >= 3 km, the last leg included), D1_power = D(1)^j; "
        "C2: each complete later leg (2..n-1) projected on the unit chord of the first leg (chord >= 3 km): mean projected length (km) of the forward (positive) and backward (negative) legs, "
        "ratio, net share = sum(proj) / sum|proj|, chord_* = mean chord length of the legs of each sign; open and returned flights; bands 90%, pigeonhole bootstrap over the freeze factors, "
        f"{n_boot} draws")
    res["params"] = {"n_boot": n_boot, "seed": rc.SEED, "flights": int(n), "cache": str(CACHE), "min_flights_lag": MIN_FLIGHTS, "min_cell": MIN_CELL, "min_chord_m": MIN_CHORD_M, "js": list(JS),
                     "km_at": list(KM_AT), "km_wind": list(KM_WIND), "wind_classes_ms": [[lo, None if hi == np.inf else hi] for lo, hi in wt.WIND_CLASSES],
                     "terrain_flights": {terr: {c_: int((sel[terr] & (cls == c_)).sum()) for c_ in ("open", "returned")} for terr in TERRAINS}}
    fz.stamp(res, "relief80, routes after the departure cut (dep3km), open and returned flights with a wind estimate, ground and air frame", n_boot=n_boot)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "inside_legs.json").write_text(json.dumps(res, indent=1))
    print(OUT / "inside_legs.json")
    return res


# ------------------------------------------------------------------------------------------------------------ 6. figures
def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common import palette
    from analyses.motion import figstyle as fs
    res = json.loads((OUT / "inside_legs.json").read_text())
    figdir = OUT / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    col = {"LL": palette.TERRAIN["lowland"], "LM": palette.TERRAIN["low"], "HM": palette.TERRAIN["high"]}
    lab = {"LL": "lowland", "LM": "low mountains", "HM": "high mountains"}
    fs.apply(8)
    arr = lambda x: np.array([np.nan if v is None else v for v in x], float)  # noqa: E731

    # inside_legs_c0: C_0(u), air solid against ground dashed, one panel per terrain
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.3), sharey=True)
    for ax, terr in zip(axes, TERRAINS):
        for f, ls, name in (("a", "-", "air"), ("g", "--", "ground")):
            c = res["A"].get(terr, {}).get(f)
            if not c:
                continue
            u = np.array(c["u_km"])
            ax.fill_between(u, arr(c["C_0"]["band"][0]), arr(c["C_0"]["band"][1]), color=col[terr], alpha=0.25, lw=0)
            ax.plot(u, arr(c["C_0"]["value"]), color=col[terr] if terr != "LL" else "#4f8f3a", ls=ls, lw=1.4, label=name)
        ax.axhline(0, color=fs.GUIDE, lw=0.6)
        ax.set(xscale="log", xlabel="lag u (km)", title=lab[terr])
        ax.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    axes[0].set_ylabel(r"$C_0(u)$")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(figdir / "inside_legs_c0.pdf")
    fig.savefig(figdir / "inside_legs_c0.png", dpi=200)
    plt.close(fig)

    # inside_legs_wind: C_0(30 km) per wind class, ground and air, terrains as markers
    ticks = ["0–2", "2–3", "3–4", ">4"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    for ax, f, title in ((axes[0], "g", "over the ground"), (axes[1], "a", "through the air")):
        for terr, off in zip(TERRAINS, (-0.18, 0.0, 0.18)):
            x, v, lo, hi = [], [], [], []
            for k in range(4):
                r = res["B"].get(terr, {}).get(f, {}).get(str(k), {}).get("at_km", {}).get("30", {})
                r = r.get("C_0") if r else None
                if not r or r["value"] is None:
                    continue
                x.append(k + off), v.append(r["value"]), lo.append(r["band"][0]), hi.append(r["band"][1])
            v, lo, hi = map(np.array, (v, lo, hi))
            ax.errorbar(x, v, yerr=[v - lo, hi - v], color=col[terr], fmt="o", ms=5, mec="0.2", mew=0.4, elinewidth=1.4, capsize=2.5, label=lab[terr])
        ax.axhline(0, color=fs.GUIDE, lw=0.8)
        ax.set_xticks(range(4), ticks)
        ax.set_xlim(-0.5, 3.5)
        ax.set_xlabel("wind of the day (m/s)")
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel(r"$C_0(30\,\mathrm{km})$")
    axes[1].legend(frameon=False, loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(figdir / "inside_legs_wind.pdf")
    fig.savefig(figdir / "inside_legs_wind.png", dpi=200)
    plt.close(fig)

    # inside_legs_dirs: D(j) against j, one panel per frame and terrain (markers), D(1)^j dashed
    fig, axes = plt.subplots(2, 3, figsize=(fs.TEXT_WIDTH_IN, 3.6), sharex=True, sharey=True)
    for r, (f, name) in enumerate((("g", "ground"), ("a", "air"))):
        for c, terr in enumerate(TERRAINS):
            ax = axes[r, c]
            cell = res["C1"].get(terr, {}).get(f)
            if not cell:
                continue
            js = np.array(JS)
            v = np.array([cell["D"][str(j)]["value"] for j in js], float)
            lo = np.array([cell["D"][str(j)]["band"][0] for j in js], float)
            hi = np.array([cell["D"][str(j)]["band"][1] for j in js], float)
            ax.plot(js, np.array([cell["D1_power"][str(j)]["value"] for j in js], float), color="0.35", ls="--", lw=1.0, label=r"$D(1)^j$")
            ax.errorbar(js, v, yerr=[v - lo, hi - v], color=col[terr], fmt="o", ms=5, mec="0.2", mew=0.4, elinewidth=1.4, capsize=2.5, label="data")
            ax.axhline(0, color=fs.GUIDE, lw=0.6)
            ax.set_xticks(js)
            if r == 0:
                ax.set_title(lab[terr])
            if c == 0:
                ax.set_ylabel(f"{name}\n" + r"$D(j)$")
            if r == 1:
                ax.set_xlabel("legs apart j")
    axes[0, 0].legend(frameon=False, loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(figdir / "inside_legs_dirs.pdf")
    fig.savefig(figdir / "inside_legs_dirs.png", dpi=200)
    plt.close(fig)
    print(figdir)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("build", "analysis", "figures"), required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit-chunks", type=int)
    ap.add_argument("--boots", type=int, default=0)
    a = ap.parse_args()
    if a.stage == "build":
        run_build(a.workers, a.limit_chunks)
    elif a.stage == "analysis":
        analysis(a.boots)
    else:
        figures()


if __name__ == "__main__":
    main()
