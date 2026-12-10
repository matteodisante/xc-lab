"""Sensitivity of the motion paper's headline numbers to the departure radius (3 km now; 5 and 10 km asked by referees).

Population and sample: relief80 flights of the 20% sample (every EVERY-th chunk of 200 flights, as selection_tests.py), terrain x rho class (open > 0.8,
returned < 0.2 from opening_rho02_08.parquet; the class stays that of the whole flight). For each radius R in RADII the flight starts at its departure (first time
the route is R from the first fix) and a flight that never gets R away has no cross-country and drops out. 3 km is run on the same sample as the reference.
Numbers per terrain x class and radius:
  alpha*   of the flight at 1000 and 9350 s (the lag grid's nearest lag), aggregator of decomposition/aggregate.py on pieces cut at t_dep(R) (pieces stage reads the raw
           fixes once and cuts every piece at the three radii; a piece that is the same at two radii is computed once), bands pilots x blocks as every alpha*
  tb       turn-backs per 100 km after departure: events at t >= t_dep(R) over the coarse route after s_dep(R) (departure.py), two-way 90% band rc.TwoWay (pilots x days)
  C10      route C(10 km) (C_all of relief80_legs.decomp_summary, flight-weighted pairs) of the coarse route after s_dep(R) (relief80_legs.cut_route), same bootstrap
  share    share of the flights with a departure (two-way band), and the median time to departure of the departing flights (coarse route; s)
Stages (each skips what exists, resumable): deps, pieces, alpha, legs, json.

    MOTION_POPULATION=relief80 common/memguard.sh 1.4 uv run python -m analyses.motion.paper.departure_radius --stage all
The figure: MEMGUARD_OFF=1 uv run python -m analyses.motion.paper.departure_radius_figure
Caches: /Volumes/SSD_DATA/xc-lab/motion/relief80_extra/departure_radius_sample/ (PARAMETERS.md there).
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import pieces, run_objects as ro, selection, sums
from analyses.motion.decomposition.objects import piece_objects
from analyses.motion.model import noturn_memory as nm
from analyses.motion.paper import departure as dp
from analyses.motion.paper import opening, opening_alpha, opening_legs
from analyses.motion.paper import selection_tests as st
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import relief80_legs as rl

assert selection.MODE == "relief80", "run with MOTION_POPULATION=relief80 (MOTION_DEPARTURE does not matter: the cuts are made here)"
HERE = Path(__file__).parent
ROOT = opening.EXTRA / "departure_radius_sample"
OUT = fz.out("relief80_departure_radius.json")
RADII_KM = (3, 5, 10)
EVERY = st.EVERY  # 5: every 5th chunk, 20% of the flights
CLASSES = ("open", "returned")
TERR = st.TERR
LAGS = (1000, 9350)
KM_C = "10"
N_BOOT = opening.N_BOOT
_STATE = {}


def folder(r_km):
    return ROOT / f"pieces_R{r_km}km"


def sample_chunks():
    """Indices of the chunks of the sample, and the flight rows of the table of relief80 (200 flights per chunk) they hold."""
    table, _ = selection.selected()
    idx = [i for i in range(-(-len(table) // ro.CHUNK)) if i % EVERY == 0]
    return table, idx


# ------------------------------------------------------------------------------------------------------------- departures of the coarse routes
def chunk_departures(path, radii_km=RADII_KM):
    """dict radius -> DataFrame(t_dep, s_dep, duration, L, dmax), one row per flight of a chunk file of the coarse cache."""
    z = np.load(path)
    oc = np.r_[0, np.cumsum(z["n_coarse"])]
    cs, cx, cy, ct = (z[k].astype(float) for k in ("cs", "cx", "cy", "ct"))
    return {r: pd.DataFrame([dp.flight_departure(cs[a:b], cx[a:b], cy[a:b], ct[a:b], r=r * 1e3) for a, b in zip(oc[:-1], oc[1:])]) for r in radii_km}


def sample_flight_ids():
    """flight_ids of the sample (the flights of every EVERY-th decomposition chunk), as a set."""
    table, idx = sample_chunks()
    return set(pd.concat([table.iloc[i * ro.CHUNK:(i + 1) * ro.CHUNK]["flight_id"] for i in idx]).tolist())


def coarse_population(deps):
    """{radius_km: set of the flight ids with a departure at that radius on the coarse route} (departures.parquet)."""
    return {r: set(deps.loc[deps[f"t_dep_{r}"].notna(), "flight_id"].astype(np.int64).tolist()) for r in RADII_KM}


def stage_deps():
    """departures.parquet: one row per flight of the coarse cache (row = position in load_flights), columns row, flight_id, L, dmax, in_sample, and t_dep_<R>, s_dep_<R>
    for every radius. (The coarse cache has its own chunks, not the 200 flights of the decomposition cache: the sample is by flight id.)"""
    f = ROOT / "departures.parquet"
    if f.exists():
        return pd.read_parquet(f)
    ROOT.mkdir(parents=True, exist_ok=True)
    fl = rc.load_flights(with_profile90=False)
    parts, o = [], 0
    for p in rc.chunk_files():
        d = chunk_departures(p)
        n = len(d[RADII_KM[0]])
        x = pd.DataFrame({"row": o + np.arange(n), "L": d[RADII_KM[0]]["L"].to_numpy(), "dmax": d[RADII_KM[0]]["dmax"].to_numpy()})
        for r in RADII_KM:
            x[f"t_dep_{r}"] = d[r]["t_dep"].to_numpy()
            x[f"s_dep_{r}"] = d[r]["s_dep"].to_numpy()
        parts.append(x)
        o += n
    out = pd.concat(parts, ignore_index=True)
    assert len(out) == len(fl)
    out.insert(1, "flight_id", fl["flight_id"].to_numpy())
    out["in_sample"] = out["flight_id"].isin(sample_flight_ids()).to_numpy()
    out.to_parquet(f)
    return out


# ------------------------------------------------------------------------------------------------------------- pieces cut at each radius
def read_flight(row, runs):
    """As departure_sample.read_flight, but the departure time of the raw fixes (file clock) at every radius: (pieces, t_dep {radius_km: t}), or None."""
    read = pieces.read_fixes(selection.TRACKS / row.path)
    if read is None:
        return None
    t, xy, segment, info = read
    shift = info["t_takeoff"] if np.isnan(row.shift) else row.shift
    d = np.hypot(*(xy - xy[0]).T)
    t_dep = {r: dp.crossing(t, d, r * 1e3)[0] for r in RADII_KM}
    out = []
    for seg in np.unique(segment):
        s = segment == seg
        r = runs[runs["segment_id"] == seg].sort_values("t_start")
        starts, ends = r["t_start"].to_numpy(), r["t_end"].to_numpy()
        is_glide = (r["phase"] == pieces.GLIDE).to_numpy().astype(int)
        for idx, grid, pos in pieces.grid_pieces(t[s], xy[s], row.sampling_s):
            ts = t[s][idx]
            real = pieces.fix_states(ts - shift, starts, ends, is_glide) if len(r) else np.full(len(ts), -1)
            if (real < 0).any():
                continue
            out.append(dict(segment=int(seg), t0=float(grid[0]), xy=pos, glide=pieces.grid_states(ts, real, grid) == 1))
    return out, t_dep


def record(row, j, seg, t0, xy, glide):
    """The decomposition record (as run_objects.measure_flight) of a piece, or None when dropped."""
    made = piece_objects(xy, glide)
    if made is None:
        return None
    objects, info = made
    best, share = selection.piece_label(_STATE["masks"], objects["route_clock"], row.label)
    if best is None:
        return None
    rec = dict(flight_id=row.flight_id, pilot=row.pilot, date=row.date, block=row.block, range=best, piece=j, segment=seg, t0=t0, dt=row.sampling_s,
               frac_alps=share["alps"], frac_pyrenees=share["pyrenees"], **info)
    rec["n"], rec["sum2"], rec["sumq"], rec["hist"] = sums.piece_sums(objects, info["v"])
    return rec


def flight_records(row, plist, t_dep):
    """{radius_km: [records]} of one flight. A piece that is cut the same way at several radii (same start and length) is computed once."""
    out = {r: [] for r in RADII_KM}
    memo = {}
    for j, p in enumerate(plist):
        for r in RADII_KM:
            if np.isnan(t_dep[r]):
                continue
            c = dp.cut_piece(p["t0"], p["xy"], p["glide"], t_dep[r])
            if c is None:
                continue
            key = (j, c[0], len(c[1]))
            if key not in memo:
                memo[key] = record(row, j, p["segment"], *c)
            if memo[key] is not None:
                out[r].append(memo[key])
    return out


def process_chunk(i, rows):
    start = time.time()
    runs = ro.read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    recs = {r: [] for r in RADII_KM}
    n_err = 0
    for row in rows.itertuples():
        try:
            got = read_flight(row, runs.get(row.flight_id, empty))
            if got is None:
                continue
            plist, t_dep = got
            t_dep = {r: (t if int(row.flight_id) in _STATE["coarse"][r] else np.nan) for r, t in t_dep.items()}  # a flight enters at radius r only with a departure in both senses (as departure.population)
            for r, v in flight_records(row, plist, t_dep).items():
                recs[r] += v
        except Exception as e:
            n_err += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    stat = dict.fromkeys(ro.STATS, 0.0)
    stat.update(flights=len(rows), errors=n_err, maxrss_mb=rss)
    for r in RADII_KM[:-1]:
        ro.save(folder(r) / f"chunk_{i:05d}.npz", recs[r], dict(stat, pieces=len(recs[r]), kept=len(recs[r])), True)
    r = RADII_KM[-1]
    ro.save(folder(r) / f"chunk_{i:05d}.npz", recs[r], dict(stat, pieces=len(recs[r]), kept=len(recs[r])), True)  # last: marks the chunk as done
    return time.time() - start, {r: len(v) for r, v in recs.items()}, rss


def _job(job):
    i, rows = job
    return (i, *process_chunk(i, rows))


def stage_pieces(limit=None, workers=1):
    from multiprocessing import get_context

    table, idx = sample_chunks()
    for r in RADII_KM:
        folder(r).mkdir(parents=True, exist_ok=True)
    todo = [i for i in idx if not (folder(RADII_KM[-1]) / f"chunk_{i:05d}.npz").exists()][:limit]
    print(f"{len(idx)} chunks in the sample, {len(todo)} to do, {workers} workers", flush=True)
    _STATE["masks"] = selection.load_masks()
    deps = stage_deps()
    _STATE["coarse"] = coarse_population(deps)
    jobs = [(i, table.iloc[i * ro.CHUNK:(i + 1) * ro.CHUNK]) for i in todo]
    t0 = time.time()
    results = map(_job, jobs) if workers == 1 else get_context("fork").Pool(workers).imap_unordered(_job, jobs)
    for k, (i, sec, n, rss) in enumerate(results, 1):
        print(f"chunk {i}: {sec:.0f} s, pieces {n}, peak {rss:.0f} MB; {k}/{len(todo)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    if not limit:
        write_parameters()


def write_parameters():
    (ROOT / "PARAMETERS.md").write_text(
        f"# departure_radius_sample (relief80)\n\nWritten by `analyses/motion/paper/departure_radius.py` {time.strftime('%Y-%m-%d')}. The 20% sample of the relief80 flights (every {EVERY}th chunk "
        f"of {ro.CHUNK} flights of the decomposition cache, as selection_tests.py), same code path as `decomposition/run_objects.py`.\n\n"
        f"- `pieces_R<r>km/chunk_<n>.npz` (r in {RADII_KM}): the pieces cut at t >= t_dep(r), t_dep = first time the pre-processed fixes are r km from the first fix (interpolated); a piece that ends "
        "before it is dropped, one that straddles it loses its first seconds, < 30 s left: dropped; a flight that never gets r km away has no pieces. Columns as run_objects.\n"
        "- `departures.parquet`: per sampled flight (row = position in relief80 flights.parquet), the coarse route's t_dep_<r>, s_dep_<r> (NaN: none), L, dmax.\n"
        "- `legs_R<r>km.npz`: weighted sums per cell of the route features after s_dep(r) (opening_legs.compute). `alpha_R<r>km/<terrain>_<class>.json`: aggregator outputs.\n")


# ------------------------------------------------------------------------------------------------------------- alpha*
def stage_alpha():
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    labels = opening_alpha.class_labels()
    for r in RADII_KM:
        out = ROOT / f"alpha_R{r}km{'_freeze' if fz.FREEZE else ''}"
        out.mkdir(exist_ok=True)
        files = sorted(folder(r).glob("chunk_*.npz"))
        for t in TERR:
            for c in CLASSES:
                f = out / f"{t}_{c}.json"
                if f.exists():
                    continue
                res = opening_alpha.run_one(f"{t}/{c}", labels, files, takeoff)
                f.write_text(json.dumps(res))
                print(f"R {r} km {t}/{c}: {res['counts']['flights']} flights, {res['seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB", flush=True)


# ------------------------------------------------------------------------------------------------------------- route C(10 km)
def stage_legs():
    deps = stage_deps()
    table = rc.load_flights(with_profile90=False).merge(pd.read_parquet(opening.TABLE, columns=["flight_id", "opening_class", "rho"]), on="flight_id", how="left", validate="1:1")
    files = rc.chunk_files()
    ins = deps["in_sample"].to_numpy()
    for r in RADII_KM:
        f = ROOT / f"legs_R{r}km{'_freeze' if fz.FREEZE else ''}.npz"
        if f.exists():
            continue
        sdep = np.full(len(table), np.nan)
        sdep[deps["row"].to_numpy()[ins]] = deps[f"s_dep_{r}"].to_numpy()[ins]  # NaN outside the sample: those flights are skipped
        rl._STATE["sdep"] = sdep
        t0 = time.time()
        cells = opening_legs.compute(table, files, 1)
        np.savez_compressed(f, **cells)
        print(f"R {r} km: {len(cells)} cells, {time.time() - t0:.0f} s", flush=True)
    rl._STATE["sdep"] = None


def legs_summary(r):
    """{terrain/class: {n_flights, C10 {value, band}}} from the cells of radius r."""
    z = np.load(ROOT / f"legs_R{r}km{'_freeze' if fz.FREEZE else ''}.npz")
    cells = {k: z[k] for k in z.files}
    out = {}
    for t in rc.TERRAINS:
        for cl in CLASSES:
            sums_ = rl.group_sums(cells, lambda p, rg, c, t=t, cl=cl: p == t and c == cl)
            if sums_ is None or rl.feat(sums_, "flights")[0, 0] < 60:
                continue
            rl._STATE["minf"] = int(min(nm.MIN_FLIGHTS, rl.feat(sums_, "flights")[0, 0] // 4))
            d = rl.safe(rl.decomp_summary, sums_, True)
            if not d:
                continue
            x = d["at_km"]["C_all"].get(KM_C)
            out[f"{t}/{cl}"] = {"n_flights": int(rl.feat(sums_, "flights")[0, 0]),
                                "C10": None if x is None else {"value": x["value"], "band": list(x["band"]) if x.get("band") is not None else None}}
    return out


# ------------------------------------------------------------------------------------------------------------- turn-backs, shares, medians
def group_masks(fl_ops, sample_rows, n):
    """{terrain/class: bool mask over the n flights of the table}: sampled flights of the terrain and class."""
    ins = np.zeros(n, bool)
    ins[sample_rows] = True
    return {f"{t}/{c}": ins & (fl_ops["terrain"] == t).to_numpy() & (fl_ops["opening_class"] == c).to_numpy() for t in rc.TERRAINS for c in CLASSES}


def two_way_share(dep, mask, tw):
    """(share, lo, hi): share of the flights of `mask` with a departure, 90% band of the two-way bootstrap tw (ratio of weighted sums)."""
    d, m = dep[mask].astype(float), np.ones(mask.sum())
    sh = np.empty(tw.n_boot)
    for b in range(tw.n_boot):
        w = tw.w(b)[mask]
        sh[b] = (w @ d) / (w @ m)
    return float(d.mean()), float(np.percentile(sh, fz.PCT[0])), float(np.percentile(sh, fz.PCT[1]))


def per_radius_rates(deps, events, fl, ops):
    """{radius_km: {terrain/class: {...}}}: tb per 100 km after departure, share with departure, median t_dep, flights, for the sampled flights."""
    n = len(fl)
    tw = rc.TwoWay(fl, n_boot=N_BOOT, seed=opening.SEED)
    masks = group_masks(ops, deps["row"].to_numpy()[deps["in_sample"].to_numpy()], n)
    L = np.zeros(n)
    L[deps["row"].to_numpy()] = deps["L"].to_numpy()
    out = {}
    for r in RADII_KM:
        t_dep, s_dep = np.full(n, np.nan), np.full(n, np.nan)
        t_dep[deps["row"].to_numpy()] = deps[f"t_dep_{r}"].to_numpy()
        s_dep[deps["row"].to_numpy()] = deps[f"s_dep_{r}"].to_numpy()
        tab = pd.DataFrame({"flight_id": fl["flight_id"].to_numpy(), "t_dep": t_dep})
        na = dp.tb_counts(tab, events)[1]
        dep = ~np.isnan(t_dep)
        L_after = np.where(dep, L - np.nan_to_num(s_dep), 0.0)
        out[r] = {}
        for name, m in masks.items():
            md = m & dep & (L_after > 0)
            rate, lo, hi = rc.boot_rate(na, L_after, md, tw)
            sh, slo, shi = two_way_share(dep, m, tw)
            out[r][name] = {"n_sample_flights": int(m.sum()), "n_with_departure": int(md.sum()), "n_turnbacks": int(na[md].sum()), "length_km": float(L_after[md].sum() / 1e3),
                            "per_100km": rate, "band": [lo, hi], "share_departing": sh, "share_departing_band": [slo, shi],
                            "median_t_dep_s": float(np.median(t_dep[m & dep]))}
    return out


def none_if_nan(q):
    """The {lag, value, band, flights} dict of alpha*, or None when the aggregator has no estimate at that lag (too few flights: NaN)."""
    return None if not np.isfinite(q["value"]) else q


def alpha_quotes(r):
    out = {}
    for t in TERR:
        for c in CLASSES:
            dec = json.loads((ROOT / f"alpha_R{r}km{'_freeze' if fz.FREEZE else ''}" / f"{t}_{c}.json").read_text())
            a = st.alpha_block(dec)
            out[f"{opening_alpha.LONG[t]}/{c}"] = {"alpha_1000": none_if_nan(a["1000"]), "alpha_9350": none_if_nan(a["9350"]), "flights": a["flights_total"]}
    return out


def outside_reference(v, ref):
    """True when the value `v` of a {value, band} dict lies outside the band of the reference dict `ref`; None when either is missing."""
    if v is None or ref is None:
        return None
    return bool(v["value"] < ref["band"][0] or v["value"] > ref["band"][1])


def diff(a, b):
    return None if a is None or b is None else a["value"] - b["value"]


def ratios(res):
    """Rate ratios between terrains per radius and class (point values of the rates): LM / LL and HM / LL."""
    out = {}
    for r, d in res["radii"].items():
        out[r] = {c: {"LM_over_LL": d[f"low mountains/{c}"]["turnbacks_per_100km"]["per_100km"] / d[f"lowland/{c}"]["turnbacks_per_100km"]["per_100km"],
                      "HM_over_LL": d[f"high mountains/{c}"]["turnbacks_per_100km"]["per_100km"] / d[f"lowland/{c}"]["turnbacks_per_100km"]["per_100km"]} for c in dr_classes()}
    return out


def dr_classes():
    return CLASSES


def stage_json():
    deps = stage_deps()
    fl = rc.load_flights(with_profile90=False)
    ops = fl[["flight_id", "profile_80"]].rename(columns={"profile_80": "terrain"}).merge(pd.read_parquet(opening.TABLE, columns=["flight_id", "opening_class"]), on="flight_id",
                                                                                              how="left", validate="1:1")
    ev = pd.read_parquet(rc.CACHE.parent / "turnbacks_events.parquet", columns=["flight_id", "t_since_start_s"])
    rates = per_radius_rates(deps, ev, fl, ops)
    res = {"params": {"radii_km": list(RADII_KM), "sample": f"every {EVERY}th chunk of {ro.CHUNK} flights of relief80 ({len(deps)} flights)", "classes": "rho of the whole flight: open > 0.8, returned < 0.2",
                      "alpha_bands": fz.label("90%, pilots x blocks (decomposition/aggregate.py)"), "rate_bands": fz.label(f"90%, two-way pilots x days, {N_BOOT} draws (relief80_common.TwoWay)"),
                      "C10": "C_all at 10 km of the coarse route after s_dep (relief80_legs.decomp_summary), same bootstrap as the legs",
                      "lags_s": "alpha*: nearest lag of the grid to 1000 and 9350 s",
                      "no_departure": "a flight that never gets R km from its first fix has no cross-country and drops out of that radius"},
           "radii": {}}
    for r in RADII_KM:
        legs = legs_summary(r)
        al = alpha_quotes(r)
        res["radii"][str(r)] = {k: {"alpha_1000": al[k]["alpha_1000"], "alpha_9350": al[k]["alpha_9350"], "alpha_flights": al[k]["flights"], "turnbacks_per_100km": rates[r][k],
                                    "C10": (legs.get(k) or {}).get("C10"), "C10_flights": (legs.get(k) or {}).get("n_flights")} for k in rates[r]}
    res["tb_terrain_ratios"] = ratios(res)
    ref = res["radii"]["3"]
    res["vs_3km"] = {}
    for r in RADII_KM[1:]:
        d = {}
        for k, v in res["radii"][str(r)].items():
            q = ref[k]
            a, b = v["alpha_9350"], q["alpha_9350"]
            tb, tb0 = v["turnbacks_per_100km"], q["turnbacks_per_100km"]
            d[k] = {"alpha_1000_diff": diff(v["alpha_1000"], q["alpha_1000"]), "alpha_1000_outside_3km_band": outside_reference(v["alpha_1000"], q["alpha_1000"]),
                    "alpha_9350_diff": diff(a, b), "alpha_9350_outside_3km_band": outside_reference(a, b),
                    "tb_ratio": tb["per_100km"] / tb0["per_100km"], "tb_outside_3km_band": bool(tb["per_100km"] < tb0["band"][0] or tb["per_100km"] > tb0["band"][1]),
                    "C10_diff": None if not (v["C10"] and q["C10"]) else v["C10"]["value"] - q["C10"]["value"],
                    "C10_outside_3km_band": None if not (v["C10"] and q["C10"] and q["C10"]["band"]) else bool(v["C10"]["value"] < q["C10"]["band"][0] or v["C10"]["value"] > q["C10"]["band"][1]),
                    "share_departing_diff": tb["share_departing"] - tb0["share_departing"]}
        res["vs_3km"][str(r)] = d
    fz.stamp(res, "relief80, 20% sample (every 5th chunk), routes and pieces after the departure at each radius")
    OUT.write_text(json.dumps(res, indent=1))
    print(OUT)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", default="all", choices=("deps", "pieces", "alpha", "legs", "json", "all"))
    p.add_argument("--limit-chunks", type=int)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if a.stage in ("deps", "all"):
        print(len(stage_deps()), "sampled flights with departures", flush=True)
    if a.stage in ("pieces", "all"):
        stage_pieces(a.limit_chunks, a.workers)
    if a.stage in ("alpha", "all"):
        stage_alpha()
    if a.stage in ("legs", "all"):
        stage_legs()
    if a.stage in ("json", "all"):
        stage_json()


if __name__ == "__main__":
    main()
