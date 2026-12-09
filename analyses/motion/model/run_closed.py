"""Closed mountain flights (triangle, triangle FAI, Aller-Retour, Quadrilatere): coarse route and turn-backs, then the heading memory C(u)
of their routes with and without the turn-backs, against the open flights (noturn_memory.py).

Cache (SSD_DATA, SSD_DISANTE is full): the flights of the four closed catalog types present in the cleaned fixes, kept when at least MIN_MASK
of the coarse route lies in the Alps or Pyrenees mask (decomposition/selection.py, Lambert-93), one `chunk_<first row group>.npz` per CHUNK
row groups of fixes.parquet (as unified/run_turnbacks.py, without the 10 s grid and the declared course), `flights.parquet`, `counts.json`.
Analysis: the estimators of noturn_memory.py (same lags, h, support, one weight per flight and stretch, pilot bootstrap) per type, pooled
(`closed`) and per length cohort, written to out/full/closed.json and closed.png.

    common/memguard.sh 5 uv run python -m analyses.motion.model.run_closed --build [--workers N] [--only I] [--limit N]
    common/memguard.sh 3 uv run python -m analyses.motion.model.run_closed --analyse [--workers N]
"""

import argparse
import glob
import json
import multiprocessing as mp
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.decomposition import cleaned as cl
from analyses.motion.decomposition import selection
from analyses.motion.model import autocorr, noturn_memory as nm
from analyses.motion.unified import turnbacks as tb

DISCIPLINE = "paragliders"
CACHE = Path("/Volumes/SSD_DATA/xc-lab/motion/closed_turnbacks_d0-500_W3000_thr120")
CATALOG = "/Volumes/SSD_DATA/paragliders/ffvl_cfd_igc/catalog/catalog.csv"
HERE = Path(__file__).parent
OUT = HERE / "out" / "full"
TYPES = ("triangle", "triangle FAI", "Aller-Retour", "Quadrilatère")
CHUNK = 4  # row groups per chunk (about 1 GB of fixes), as the open cache
MIN_MASK = selection.MIN_MASK
MIN_TYPE_FLIGHTS = 200  # Aller-Retour and Quadrilatere are analysed only with this many mountain flights
COHORTS = ((50, 100), (100, 150), (150, 200))  # route length L_c, km
KM_AT = (5, 10, 20, 30, 50)
KM_DIFF = (5, 10, 20, 30)
NCOUNT = 9  # sensitivity grid W {1500, 3000, 6000} x thr {90, 120, 150}
_STATE = {}


# --- the flights -----------------------------------------------------------------------------------------------------------------------

def catalog_table():
    """One row per flight of the four closed types: flight_id (int64), type, pilot, date, distance_km. A missing pilot is 'flight <id>' (as selection.candidates)."""
    c = pd.read_csv(CATALOG, usecols=["flight_id", "flight_type", "pilot", "date", "distance_km"], dtype={"pilot": str, "date": str})
    c = c[c["flight_type"].isin(TYPES)].drop_duplicates("flight_id").rename(columns={"flight_type": "type"})
    c["flight_id"] = c["flight_id"].astype(np.int64)
    c["pilot"] = c["pilot"].where(c["pilot"].notna() & (c["pilot"].str.strip() != ""), "flight " + c["flight_id"].astype(str))
    c["date"] = c["date"].fillna("")
    return c.sort_values("flight_id").reset_index(drop=True)


def mountain_label(masks, route):
    """('alps' | 'pyrenees' | None, share in each mask): the range with the larger share of the length of the route (N, 2) in Lambert-93, if >= MIN_MASK.
    As selection.piece_label in mountain mode, applied to a whole flight."""
    share = selection.route_share(masks, route)
    best = max(share, key=share.get)
    return (best if share[best] >= MIN_MASK else None), share


def one_flight(item, masks):
    """(record or None, shares): coarse route, mountain label, turn-backs and sensitivity counts of a cleaned flight (dict of cleaned.stream).
    record is None when the route has fewer than 2 coarse points or less than MIN_MASK of it is in one mask."""
    t, x, y = item["t"], item["E"], item["N"]
    k = tb.coarse(t, x, y)
    if len(k) < 2:
        return None, {r: np.nan for r in masks}
    lam = cl.lambert({"E": x[k], "N": y[k], "z": item["z"][k], "frame": item["frame"]})
    label, share = mountain_label(masks, lam)
    if label is None:
        return None, share
    px, py = x[k], y[k]
    s = tb.arc(px, py)
    ts, ang, _ = tb.turnbacks(px, py)
    return dict(label=label, s=s, x=px, y=py, t=t[k] - t[0], ts=ts, ang=ang, counts=tb.grid_counts(px, py).ravel(), L_c=s[-1],
                duration=t[-1] - t[0]), share


# --- the cache -------------------------------------------------------------------------------------------------------------------------

def _init():
    _STATE["masks"] = selection.load_masks()
    _STATE["pos"] = {str(f): i for i, f in enumerate(_STATE["table"]["flight_id"])}


def process_chunk(a):
    """Flights that start in row groups a .. a + CHUNK: written to CACHE/chunk_<a>.npz (atomically, so a killed run is resumable)."""
    out = CACHE / f"chunk_{a:05d}.npz"
    if out.exists():
        return a, 0, 0, 0.0
    t0 = time.time()
    masks, pos, table = _STATE["masks"], _STATE["pos"], _STATE["table"]
    cols = {k: [] for k in ("i", "region", "L_c", "duration", "lat0", "lon0", "n_coarse", "n_tb")}
    arr = {k: [] for k in ("cs", "cx", "cy", "ct", "tb_s", "tb_ang", "tb_flight")}
    counts, seen = [], []
    nf = 0
    for item in cl.stream(DISCIPLINE, set(pos), a, a + CHUNK):
        i = pos[item["flight"]]
        r, share = one_flight(item, masks)
        seen.append((i, share["alps"], share["pyrenees"]))
        if r is None:
            continue
        for k, v in (("i", i), ("region", int(r["label"] == "pyrenees")), ("L_c", r["L_c"]), ("duration", r["duration"]),
                     ("lat0", item["frame"][0]), ("lon0", item["frame"][1]), ("n_coarse", len(r["s"])), ("n_tb", len(r["ts"]))):
            cols[k].append(v)
        for k, v in (("cs", r["s"]), ("cx", r["x"]), ("cy", r["y"]), ("ct", r["t"]), ("tb_s", r["ts"]), ("tb_ang", r["ang"])):
            arr[k].append(np.asarray(v, np.float32))
        arr["tb_flight"].append(np.full(len(r["ts"]), nf, np.int32))
        counts.append(r["counts"].astype(np.int16))
        nf += 1
    z = {k: np.asarray(v) for k, v in cols.items()}
    z["fid"] = table["flight_id"].to_numpy()[z["i"].astype(int)] if nf else np.zeros(0, np.int64)
    z.update({k: (np.concatenate(v) if v else np.zeros(0, np.float32)) for k, v in arr.items()})
    z["counts"] = np.array(counts, np.int16).reshape(nf, NCOUNT)
    sn = np.array(seen, float).reshape(-1, 3)
    z["seen_i"], z["seen_alps"], z["seen_pyr"] = sn[:, 0].astype(np.int64), sn[:, 1], sn[:, 2]
    z["stat_seconds"] = np.float64(time.time() - t0)
    z["stat_maxrss_mb"] = np.float64(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    tmp = CACHE / f"tmp_{a:05d}.npz"
    np.savez(tmp, **z)
    tmp.rename(out)
    return a, len(sn), nf, time.time() - t0


def build(workers, only=None, limit=None):
    CACHE.mkdir(parents=True, exist_ok=True)
    _STATE["table"] = catalog_table()
    starts = list(range(0, cl.n_row_groups(DISCIPLINE), CHUNK))
    todo = [a for a in starts if not (CACHE / f"chunk_{a:05d}.npz").exists()]
    if only is not None:
        todo = [starts[only]]
    todo = todo[:limit] if limit else todo
    print(f"{len(_STATE['table'])} closed flights in the catalog; {len(starts)} chunks, {len(todo)} to do", flush=True)
    t0 = time.time()
    if workers <= 1 or len(todo) <= 1:
        _init()
        for a, ns, nf, dt in map(process_chunk, todo):
            print(f"chunk {a}: {ns} seen, {nf} kept, {dt:.0f} s", flush=True)
    else:
        with mp.get_context("fork").Pool(workers, initializer=_init) as pool:
            for n, (a, ns, nf, dt) in enumerate(pool.imap_unordered(process_chunk, todo)):
                print(f"[{n + 1}/{len(todo)}] chunk {a}: {ns} seen, {nf} kept, {dt:.0f} s; elapsed {time.time() - t0:.0f} s", flush=True)
    elapsed = time.time() - t0
    print(f"done in {elapsed:.0f} s", flush=True)
    if len(glob.glob(str(CACHE / "chunk_*.npz"))) == len(starts):
        finalize(workers, elapsed)


def finalize(workers=None, elapsed=None):
    """flights.parquet, counts.json and PARAMETERS.md from the chunks."""
    cat = catalog_table().set_index("flight_id")
    fl, seen, secs, rss, n = [], [], 0.0, 0.0, 0
    for f in sorted(glob.glob(str(CACHE / "chunk_*.npz"))):
        z = np.load(f)
        n += 1
        secs += float(z["stat_seconds"])
        rss = max(rss, float(z["stat_maxrss_mb"]))
        d = cat.loc[z["fid"]].reset_index()
        d["population"] = np.where(z["region"] == 1, "pyrenees", "alps")
        d["L_c"], d["duration"], d["n_tb"] = z["L_c"], z["duration"], z["n_tb"]
        for j, name in enumerate(f"c{w}_{th}" for w in (1500, 3000, 6000) for th in (90, 120, 150)):
            d[name] = z["counts"][:, j]
        fl.append(d)
        seen.append(pd.DataFrame({"flight_id": cat.index.to_numpy()[z["seen_i"]], "alps": z["seen_alps"], "pyr": z["seen_pyr"]}))
    fl, seen = pd.concat(fl, ignore_index=True), pd.concat(seen, ignore_index=True)
    fl = fl[["flight_id", "population", "type", "pilot", "date", "L_c", "n_tb", "duration", "distance_km"]
            + [c for c in fl.columns if c.startswith("c") and c[1:2].isdigit()]]
    fl.to_parquet(CACHE / "flights.parquet")
    seen["type"] = cat.loc[seen["flight_id"], "type"].to_numpy()
    seen["mountain"] = fl.set_index("flight_id").reindex(seen["flight_id"])["population"].to_numpy()
    counts = {t: dict(catalog=int((cat["type"] == t).sum()), in_fixes=int((seen["type"] == t).sum()),
                      alps=int(((seen["type"] == t) & (seen["mountain"] == "alps")).sum()),
                      pyrenees=int(((seen["type"] == t) & (seen["mountain"] == "pyrenees")).sum())) for t in TYPES}
    counts["all"] = {k: sum(counts[t][k] for t in TYPES) for k in ("catalog", "in_fixes", "alps", "pyrenees")}
    json.dump(counts, open(CACHE / "counts.json", "w"), indent=1)
    code = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dyn = subprocess.run(["git", "-C", str(HERE / "../../../../xc-dynamics"), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    (CACHE / "PARAMETERS.md").write_text(f"""# closed_turnbacks_d0-500_W3000_thr120

Coarse routes and turn-backs of the closed paragliding flights of the Alps and Pyrenees, from the cleaned fixes
(`analyses/motion/decomposition/cleaned.py`, discipline paragliders). Companion of the open-flight cache
`unified/turnbacks_clean_d0-500_W3000_thr120_grid10s`, without its 10 s time grid and declared course. One `chunk_<first row group>.npz` per {CHUNK}
row groups of fixes.parquet, `flights.parquet` (flight_id, population, type, pilot, date, L_c, n_tb, duration, catalog distance, sensitivity counts),
`counts.json` (flights of the catalog / present in the cleaned fixes / in the mountains, per type and region).

Flights: catalog (`ffvl_cfd_igc/catalog/catalog.csv`) flight_type in {', '.join(TYPES)} and present in the cleaned fixes.
Mountain selection: at least {MIN_MASK:.0%} of the length of the coarse route (in Lambert-93) inside the Alps or the Pyrenees mask
(`selection.route_share`, masks `{selection.MASKS.name}`), the larger share names the population; the rule of the model caches applied to the whole flight.
Pilot: the catalog pilot name (a missing one is 'flight <id>').

Per chunk: per-flight arrays (`fid` flight_id, `i` row of the catalog table, `region` 0 alps / 1 pyrenees, L_c, duration, lat0/lon0 of the frame,
n_coarse / n_tb with offsets by cumulative sum), the coarse polyline (`cs` arc s, `cx`, `cy` in the local frame of the flight, `ct` time since the first fix),
the turn-backs (`tb_flight` flight index in the chunk, `tb_s` arc position, `tb_ang` signed angle in rad), `counts` (flights x 9: turn-back counts for
W in 1500/3000/6000 m x thr in 90/120/150 deg, row-major), `seen_*` (every closed flight read, with its share in the two masks).

Parameters
- d0 = 500 m: coarse graining (next point = first fix at >= d0 from the last kept one).
- W = 3000 m, thr = 120 deg (main): chord before/after at arc +-W; reversal.
- Note: a triangle corner with an exterior turn above 120 deg (interior angle under 60 deg) counts as a turn-back.

Code: analyses/motion/model/run_closed.py at xc-lab {code} + uncommitted, imports analyses/motion/unified/turnbacks.py. xc-dynamics {dyn}.
Run: {n} chunks, {secs:.0f} s of chunk work in total{f', {elapsed:.0f} s wall with {workers} workers' if elapsed else ''}, peak RSS of a worker {rss:.0f} MB.
""")
    print(json.dumps(counts))


# --- C(u) --------------------------------------------------------------------------------------------------------------------------------

def cohort_of(L_m):
    for lo, hi in COHORTS:
        if lo * 1000 <= L_m < hi * 1000:
            return f"{lo}-{hi}"
    return None


def group_names(typ, L_m):
    """The groups a flight belongs to: its type, `closed`, and with a length cohort `<group>|<lo>-<hi>`."""
    g = [typ, "closed"]
    c = cohort_of(L_m)
    return g + [f"{x}|{c}" for x in g] if c else g


def all_groups():
    return list(TYPES) + ["closed"] + [f"{g}|{lo}-{hi}" for g in list(TYPES) + ["closed"] for lo, hi in COHORTS]


def flight_sets(cs, cx, cy, tbs):
    """{'all': [(c, ok)], 'noturn': [(c, ok), ...]} stretches of one route and its tangents (None when the route is too short)."""
    T = nm.tangents(cs, cx, cy)
    if T is None:
        return None
    return {"all": [nm.stretch_c(T)], "noturn": [nm.stretch_c(T[x:y]) for x, y in nm.runs_noturn(len(T), np.sort(tbs))]}


def chunk_stats(f):
    """One chunk: per group and set the sums per pilot (S, N, F as noturn_memory.chunk) and per group the turn-back sums per pilot
    [n_tb, length, n_flights, n_with_turnback, sum cos(angle)]."""
    d = _STATE["flights"]
    z = np.load(f)
    rows = d.index.get_indexer(z["fid"])
    typ, pil = d["type"].to_numpy()[rows], d["pcode"].to_numpy()[rows]
    n_c, n_t = z["n_coarse"], z["n_tb"]
    oc, ot = np.r_[0, np.cumsum(n_c)], np.r_[0, np.cumsum(n_t)]
    cs, cx, cy, tbs, tba = z["cs"].astype(float), z["cx"].astype(float), z["cy"].astype(float), z["tb_s"].astype(float), z["tb_ang"].astype(float)
    codes = np.unique(pil)
    loc = {p: j for j, p in enumerate(codes)}
    acc = {(g, s): [np.zeros((len(codes), nm.NL)) for _ in range(3)] for g in all_groups() for s in ("all", "noturn")}
    cnt = {(g, s): [0, 0] for g in all_groups() for s in ("all", "noturn")}  # flights, stretches
    tbacc = {g: np.zeros((len(codes), 5)) for g in all_groups()}
    for r in range(len(rows)):
        a, b = oc[r], oc[r + 1]
        tbr, angr = tbs[ot[r]:ot[r + 1]], tba[ot[r]:ot[r + 1]]
        L, p = cs[b - 1], loc[pil[r]]
        groups = group_names(typ[r], L)
        v = np.array([len(tbr), L, 1, len(tbr) > 0, np.cos(angr).sum()], float)
        for g in groups:
            tbacc[g][p] += v
        sets = flight_sets(cs[a:b], cx[a:b], cy[a:b], tbr)
        if sets is None:
            continue
        for s, lst in sets.items():
            if not lst:
                continue
            for g in groups:
                cnt[(g, s)][0] += 1
                cnt[(g, s)][1] += len(lst)
                S, N, F = acc[(g, s)]
                for cc, oo in lst:
                    S[p] += cc * oo
                    N[p] += oo
                F[p] += np.any([oo for _, oo in lst], axis=0)
    return {"codes": codes, "acc": acc, "cnt": cnt, "tb": tbacc}


def combine(parts, ncode):
    """Sum the chunk parts into dense (pilots x lags) S, N, F per (group, set), the counts and the turn-back sums per pilot."""
    S = {k: [np.zeros((ncode, nm.NL)) for _ in range(3)] for k in parts[0]["acc"]}
    cnt = {k: [0, 0] for k in parts[0]["acc"]}
    tbs = {g: np.zeros((ncode, 5)) for g in parts[0]["tb"]}
    for p in parts:
        for k, arrs in p["acc"].items():
            for dst, src in zip(S[k], arrs):
                dst[p["codes"]] += src
            cnt[k][0] += p["cnt"][k][0]
            cnt[k][1] += p["cnt"][k][1]
        for g, v in p["tb"].items():
            tbs[g][p["codes"]] += v
    return S, cnt, tbs


def curve(S, N, F, nfl, nst, seed, lag_max_m=None):
    """The curve and its draws on the lags where >= MIN_FLIGHTS flights enter (and u <= lag_max_m): dict for the json and the draws (1 + n_boot, lags)."""
    keep = N[:, 0] > 0
    S, N, F = S[keep], N[keep], F[keep]
    nl = autocorr.kept(F.sum(0))
    if lag_max_m is not None:
        nl = min(nl, int((nm.U <= lag_max_m).sum()))
    if nl == 0 or len(S) < 2:
        return None, None
    C = nm.bootstrap(S[:, :nl], N[:, :nl], seed=seed)
    u = nm.U[:nl]
    lo, hi = np.nanpercentile(C[1:], 5, axis=0), np.nanpercentile(C[1:], 95, axis=0)
    r = {"u_m": u.tolist(), "flights": F.sum(0)[:nl].astype(int).tolist(), "C": {"value": C[0].tolist(), "band": [lo.tolist(), hi.tolist()]},
         "n_flights": nfl, "n_stretches": nst, "n_pilots": int(len(S))}
    k = int(np.nanargmin(C[0]))
    r["min"] = {"C": float(C[0, k]), "band": [float(lo[k]), float(hi[k])], "u_m": float(u[k])}
    r["C_at_km"] = {str(km): at_km(C[0], u, km) for km in KM_AT}
    r["C_at_km_band"] = {str(km): [at_km(lo, u, km), at_km(hi, u, km)] for km in KM_AT}
    return r, C


def at_km(c, u, km):
    return float(np.interp(km * 1000, u, c)) if km * 1000 <= u[-1] else None


def rate_stats(v, seed, n_boot=nm.N_BOOT):
    """Turn-back facts of one group from the per-pilot sums v (pilots x [n_tb, length, n_flights, n_with, sum cos]), band over pilots."""
    v = v[v[:, 2] > 0]
    if len(v) < 2:
        return None
    w = np.random.default_rng(seed).multinomial(len(v), np.full(len(v), 1 / len(v)), size=n_boot).astype(float)
    tot = np.vstack([v.sum(0), w @ v])
    with np.errstate(invalid="ignore", divide="ignore"):
        q = {"per_100km": 1e5 * tot[:, 0] / tot[:, 1], "share_with_turnback": tot[:, 3] / tot[:, 2], "mean_cos": tot[:, 4] / tot[:, 0],
             "mean_per_flight": tot[:, 0] / tot[:, 2]}
    out = {k: {"value": float(x[0]), "band": [float(np.nanpercentile(x[1:], 5)), float(np.nanpercentile(x[1:], 95))]} for k, x in q.items()}
    out.update(n_flights=int(v[:, 2].sum()), n_pilots=int(len(v)), n_turnbacks=int(v[:, 0].sum()), length_km=float(v[:, 1].sum() / 1e3))
    return out


def open_sets(workers):
    """S, N, F per pilot of the open mountain flights (noturn_memory.chunk over its cache), for the sets all and noturn."""
    nm.table()
    files = sorted(glob.glob(str(nm.CACHE / "chunk_*.npz")))
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            parts = [p for p in pool.imap_unordered(nm.chunk, files, chunksize=2) if p is not None]
    else:
        parts = [p for p in map(nm.chunk, files) if p is not None]
    ncode = int(nm.table()["pcode"].max()) + 1
    res = {}
    for s in ("all", "noturn"):
        S, N, F = (np.zeros((ncode, nm.NL)) for _ in range(3))
        for p in parts:
            S[p["codes"]] += p["S"][s]
            N[p["codes"]] += p["N"][s]
            F[p["codes"]] += p["F"][s]
        res[s] = (S, N, F, sum(p["nflights"][s] for p in parts), sum(p["nstretch"][s] for p in parts))
    return res


def difference(Cc, Co, nl_c, nl_o):
    """closed minus open: C at KM_DIFF km, value and 90% band of the difference of independent bootstrap draws."""
    nl = min(nl_c, nl_o)
    out = {}
    for km in KM_DIFF:
        if km * 1000 > nm.U[nl - 1]:
            continue
        ic = np.array([np.interp(km * 1000, nm.U[:nl], row[:nl]) for row in Cc])
        io = np.array([np.interp(km * 1000, nm.U[:nl], row[:nl]) for row in Co])
        dd = ic - io
        out[str(km)] = {"closed": float(ic[0]), "open": float(io[0]), "diff": float(dd[0]),
                        "band": [float(np.nanpercentile(dd[1:], 5)), float(np.nanpercentile(dd[1:], 95))]}
    return out


def analyse(workers):
    t0 = time.time()
    d = pd.read_parquet(CACHE / "flights.parquet")
    d["pcode"] = pd.factorize(d["pilot"])[0]
    d = d.drop_duplicates("flight_id").set_index("flight_id", drop=False)
    _STATE["flights"] = d
    files = sorted(glob.glob(str(CACHE / "chunk_*.npz")))
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            parts = list(pool.imap_unordered(chunk_stats, files, chunksize=2))
    else:
        parts = list(map(chunk_stats, files))
    ncode = int(d["pcode"].max()) + 1
    S, cnt, tbs = combine(parts, ncode)
    del parts
    n_mtn = d.groupby("type").size().to_dict()
    todo = [t for t in TYPES if n_mtn.get(t, 0) >= (1 if t in TYPES[:2] else MIN_TYPE_FLIGHTS)] + ["closed"]
    res = {"counts": {t: dict(mountain=int(n_mtn.get(t, 0)), **{p: int(((d["type"] == t) & (d["population"] == p)).sum()) for p in ("alps", "pyrenees")})
                      for t in TYPES}, "types_analysed": todo, "sets": {}, "turnbacks": {}, "cohorts": {}, "vs_open": {}}
    res["counts"]["closed"] = dict(mountain=int(len(d)), **{p: int((d["population"] == p).sum()) for p in ("alps", "pyrenees")})
    draws = {}
    for gi, g in enumerate(todo):
        res["turnbacks"][g] = rate_stats(tbs[g], seed=nm.SEED + gi)
        res["sets"][g] = {}
        for s in ("all", "noturn"):
            r, C = curve(*S[(g, s)], *cnt[(g, s)], seed=nm.SEED + 100 * gi)
            res["sets"][g][s] = r
            draws[(g, s)] = (C, len(r["u_m"]) if r else 0)
    for g in todo:
        for lo, hi in COHORTS:
            name = f"{g}|{lo}-{hi}"
            if cnt[(name, "all")][0] < 20:
                continue
            Lm = float(d.loc[[(g == "closed" or t == g) and cohort_of(L) == f"{lo}-{hi}" for t, L in zip(d["type"], d["L_c"])], "L_c"].mean())
            res["cohorts"][name] = {"mean_L_km": Lm / 1e3, "turnbacks": rate_stats(tbs[name], seed=nm.SEED + 7)}
            for s in ("all", "noturn"):
                r, _ = curve(*S[(name, s)], *cnt[(name, s)], seed=nm.SEED + 11, lag_max_m=lo * 1000)
                if r:
                    r["u_over_L"] = (np.array(r["u_m"]) / Lm).tolist()
                    r["min"]["u_over_L"] = r["min"]["u_m"] / Lm
                res["cohorts"][name][s] = r
    op = open_sets(workers)
    open_curves = {}
    for s in ("all", "noturn"):
        r, C = curve(*op[s], seed=nm.SEED + 17)
        open_curves[s] = (r, C)
    res["open"] = {s: open_curves[s][0] for s in open_curves}
    oj = json.load(open(HERE / "out/full/noturn_memory.json"))
    res["open_turnbacks"] = {k: oj["turnbacks"][k] for k in ("n_flights", "rate_per_100km", "share_flights_with_turnback")}
    res["open_check"] = {"noturn_C_at_10km_json": oj["sets"]["noturn"]["C_at_km"]["10"],
                         "noturn_C_at_10km_here": at_km(np.array(open_curves["noturn"][0]["C"]["value"]), np.array(open_curves["noturn"][0]["u_m"]), 10)}
    for g in todo:
        res["vs_open"][g] = {}
        for s in ("all", "noturn"):
            if draws[(g, s)][0] is not None:
                res["vs_open"][g][s] = difference(draws[(g, s)][0], open_curves[s][1], draws[(g, s)][1], len(open_curves[s][0]["u_m"]))
    res["params"] = dict(h_m=nm.H_M, support=nm.SUPPORT, min_flights=nm.MIN_FLIGHTS, n_boot=nm.N_BOOT, seed=nm.SEED, cohorts_km=COHORTS,
                         cache=CACHE.name, cut_m=nm.CUT_M, min_run_m=nm.MIN_RUN_M)
    res["seconds"] = time.time() - t0
    res["peak_rss_mb"] = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 2 ** 20
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "closed.json", "w"), indent=1)
    figure(res)
    print(f"{res['seconds']:.0f} s, peak RSS {res['peak_rss_mb']:.0f} MB")
    return res


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    col = {"triangle": "C0", "triangle FAI": "C1", "Aller-Retour": "C2", "Quadrilatère": "C4", "closed": "k"}
    for a, s in zip(ax[:2], ("all", "noturn")):
        o = res["open"][s]
        u, c, (lo, hi) = np.array(o["u_m"]) / 1e3, np.array(o["C"]["value"]), np.array(o["C"]["band"])
        a.plot(u, c, "--", color="grey", label=f"open ({o['n_flights']})")
        a.fill_between(u, lo, hi, color="grey", alpha=0.25)
        for g in res["types_analysed"]:
            r = res["sets"][g][s]
            if not r:
                continue
            u, c, (lo, hi) = np.array(r["u_m"]) / 1e3, np.array(r["C"]["value"]), np.array(r["C"]["band"])
            a.plot(u, c, color=col[g], label=f"{g} ({r['n_flights']})")
            a.fill_between(u, lo, hi, color=col[g], alpha=0.2)
        a.axhline(0, color="k", lw=0.5)
        a.set_xlim(0, 100)
        a.set_xlabel("u (km)")
        a.set_ylabel("C(u)")
        a.set_title(f"({'a' if s == 'all' else 'b'}) {'whole routes' if s == 'all' else 'turn-back-free stretches'}")
        a.legend(fontsize=7)
    a = ax[2]
    for i, (name, r) in enumerate(res["cohorts"].items()):
        g = name.split("|")[0]
        if g not in ("triangle", "triangle FAI") or not r.get("all"):
            continue
        x = np.array(r["all"]["u_over_L"])
        c, (lo, hi) = np.array(r["all"]["C"]["value"]), np.array(r["all"]["C"]["band"])
        a.plot(x, c, ls="-" if g == "triangle" else ":", label=f"{name} km")
        a.fill_between(x, lo, hi, alpha=0.12)
    a.axhline(-0.5, color="grey", lw=0.6, ls="--")
    a.axvline(1 / 3, color="grey", lw=0.6, ls="--")
    a.set_xlabel("u / L")
    a.set_ylabel("C(u | L)")
    a.set_title("(c) triangles by route length (solid: triangle, dotted: FAI)")
    a.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "closed.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--only", type=int, help="process only chunk number I (for measuring)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    a = ap.parse_args()
    if a.finalize:
        finalize()
    elif a.analyse and not a.build:
        analyse(a.workers)
    else:
        build(a.workers, a.only, a.limit)
        if not a.build and a.only is None and not a.limit:
            analyse(a.workers)
