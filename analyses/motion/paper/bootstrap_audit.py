"""Audit of the uncertainty methods of the motion, groups and model papers: the same four headline numbers under nine ways of resampling.

Quantities (relief80, departure cut dep3km, opening classes by rho; numbers of relief80dep_opening.json and group/out/relief80/high/alpha.json):
  alpha_HM_open     alpha* of the real flight at 9350 s, high mountains, open class (decomposition cache, chain of aggregate.py, one object)
  rate_HM_open      turn-backs per 100 km after the departure, high mountains, open class (relief80dep_opening.rates_after)
  rate_LL_open      the same, lowland, open class
  GA_peak_HM        alpha*(G) - alpha*(A) of route + clock at the lag of the peak of the estimate in 500-3000 s, high mountains (group cache)

Schemes (units are flights; a draw gives every flight a weight, the statistic is a weighted sum of the flights, as in the headline code):
  a flights                     one-way, flights drawn with replacement
  b pilots / c days / d site-days    one-way, that cluster drawn with replacement
  e pilot x day pigeonhole      pilots and days drawn independently, a flight weighs a_pilot * b_day (relief80_common.TwoWay)
  f pilot x site-day pigeonhole the same with site-days
  g CGM pilot x site-day        decomposition/twoway.py: three one-way draws (pilots, site-days, cells), V = max(Vp + Vb - Vc, Vp, Vb), normal band
  g0 CGM pilot x day            the same with calendar days (isolates the cluster definition from the combination rule)
  g2 CGM pilot x block          the same with the blocks of the headline decomposition (group-run block joined with site-days, aggregate.fill_blocks)
  h three-way pilot x day x site   product of three independent draws (site = take-off site over all days)
A day is the calendar date, a site the catalogue take-off name (lower case), a site-day their pair (aggregate.fill_blocks: no site -> the day, no date -> the flight).
Every band is 95%: percentile (2.5th-97.5th of the draws) and normal (value -+ 1.96 sd; for CGM sd = sqrt(V)). N_DRAW draws per one-way bootstrap.

    MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 1.5 uv run python -m analyses.motion.paper.bootstrap_audit
Writes out/bootstrap_audit.json (and out/bootstrap_audit_draws.npz); under XC_FREEZE=1 (1000 draws, stamped, the table of the Supplementary) out/freeze/.
"""

import glob
import json
import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import aggregate, selection, sums, twoway
from analyses.motion.paper import departure as dp
from analyses.motion.paper import opening
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
OUT = fz.out("bootstrap_audit.json")  # XC_FREEZE=1: out/freeze/ (1000 draws, stamped); without it the lab audit in out/
DRAWS = fz.out("bootstrap_audit_draws.npz")
N_DRAW = fz.nboot(200)
SEED = 20261210
Z = 1.959963984540054  # the 97.5% quantile of the standard normal (a 95% normal band; twoway.Z is the 90% one of the lab)
PCT = (2.5, 97.5)  # the 95% percentile band, as the freeze (freeze.py)
LAG = 9350
PEAK_RANGE = (500, 3000)
GROUP_CACHE = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80/group/refit_declared_dt5_relief80_glide1_d120_eh500_ez300_th45_g120_q0.1_legstate_dep3km")
CATALOG = selection.PARA / "catalog/catalog.csv"
SCHEMES = ("a flights", "b pilots", "c days", "d site-days", "e pilot x day pigeonhole", "f pilot x site-day pigeonhole", "g CGM pilot x site-day",
           "g0 CGM pilot x day", "g2 CGM pilot x block", "h pilot x day x site pigeonhole")
LAGS = sums.LAGS
FLIGHT_OBJ = aggregate.INDEX["flight"]


# ------------------------------------------------------------------------------------------------------------------------ clusters
def codes(x):
    return pd.factorize(pd.Series(x).astype(str))[0]


def clusters(flight_id, pilot, date, block, takeoff):
    """Cluster codes of units (flights) with their pilot, date, block code and the catalogue take-off by flight id (Series): dict of int arrays
    flight, pilot, day, site, siteday, block. Missing date: the flight is its own day; missing site: the flight is its own site; siteday as aggregate.fill_blocks."""
    fid = np.asarray(flight_id)
    date = np.asarray(date).astype(str)
    date = np.where((date == "") | (date == "nan") | (date == "None"), ["flight %d" % i for i in fid], date)
    site = pd.Series(fid).map(takeoff).fillna("").astype(str).str.strip().str.lower().to_numpy()
    siteday = np.where(site != "", np.char.add(np.char.add(site.astype(str), "|"), date.astype(str)), date)
    site = np.where(site != "", site, ["flight %d" % i for i in fid])
    return {"flight": np.arange(len(fid)), "pilot": codes(pilot), "day": codes(date), "site": codes(site), "siteday": codes(siteday), "block": codes(block)}


def multinomial(n, rng, size):
    return rng.multinomial(n, np.full(n, 1 / n), size=size).astype(np.float32)


def weights(scheme, cl, rng, size=N_DRAW):
    """Weight matrix of the scheme: (size, units), or (3 size, units) stacked pilots, blocks, cells for a CGM scheme."""
    def one(code):
        return multinomial(code.max() + 1, rng, size)[:, code]

    key = scheme.split()[0]
    if key == "a":
        return one(cl["flight"])
    if key == "b":
        return one(cl["pilot"])
    if key == "c":
        return one(cl["day"])
    if key == "d":
        return one(cl["siteday"])
    if key == "e":
        return one(cl["pilot"]) * one(cl["day"])
    if key == "f":
        return one(cl["pilot"]) * one(cl["siteday"])
    if key == "h":
        return one(cl["pilot"]) * one(cl["day"]) * one(cl["site"])
    block = {"g": cl["siteday"], "g0": cl["day"], "g2": cl["block"]}[key]
    cell = codes([f"{p}|{b}" for p, b in zip(cl["pilot"], block)])
    return np.vstack([one(cl["pilot"]), one(block), one(cell)])


def evaluate(stat, W, chunk=100):
    """stat applied to the rows of W in chunks: array (rows, ...)"""
    return np.concatenate([np.atleast_1d(stat(W[a:a + chunk].astype(np.float64))) for a in range(0, len(W), chunk)])


def summarise(scheme, point, d):
    """Point, percentile and normal 95% bands of the draws d (3 N_DRAW for CGM, stacked pilots, blocks, cells)."""
    d = np.asarray(d, float)
    cgm = scheme.split()[0] in ("g", "g0", "g2")
    if cgm:
        p, b, c = (np.nanvar(x) for x in np.split(d, 3))
        v = max(p + b - c, p, b)
        pool = d[:N_DRAW] if p >= b else d[N_DRAW:2 * N_DRAW]  # the larger of the two one-way variances for the percentile band of the CGM variance
        out = {"var_parts": {"pilot": p, "block": b, "cell": c}, "sd": float(np.sqrt(v)), "percentile_of_widest_one_way": [float(np.nanpercentile(pool, PCT[0])), float(np.nanpercentile(pool, PCT[1]))]}
        sd = np.sqrt(v)
        out["normal_band"] = [point - Z * sd, point + Z * sd]
        out["normal_width"] = 2 * Z * sd
        out["percentile_width"] = out["percentile_of_widest_one_way"][1] - out["percentile_of_widest_one_way"][0]
    else:
        lo, hi = np.nanpercentile(d, PCT[0]), np.nanpercentile(d, PCT[1])
        sd = np.nanstd(d)
        out = {"sd": float(sd), "percentile_band": [float(lo), float(hi)], "percentile_width": float(hi - lo), "normal_band": [point - Z * sd, point + Z * sd], "normal_width": float(2 * Z * sd)}
    out["quoted_width"] = out["normal_width"] if cgm else out["percentile_width"]  # the width of the band the method quotes
    out["point"] = float(point)
    return out


def run_quantity(name, stat, cl):
    """{scheme: summary} of the statistic `stat` (rows of weights -> values) on units with clusters `cl`."""
    point = float(stat(np.ones((1, len(cl["flight"]))))[0])
    res, draws = {}, {}
    for i, s in enumerate(SCHEMES):
        rng = np.random.default_rng(SEED + i)
        d = evaluate(stat, weights(s, cl, rng))
        draws[f"{name}|{s}"] = d
        res[s] = summarise(s, point, d)
    widest = max(v["quoted_width"] for v in res.values())
    for v in res.values():
        v["width_over_widest"] = v["quoted_width"] / widest
    return {"point": point, "n_units": int(len(cl["flight"])), "n_pilots": int(cl["pilot"].max() + 1), "n_days": int(cl["day"].max() + 1),
            "n_site_days": int(cl["siteday"].max() + 1), "n_blocks": int(len(np.unique(cl["block"]))), "n_sites": int(cl["site"].max() + 1), "schemes": res}, draws


# ------------------------------------------------------------------------------------------------------------------------ data
def catalogue_takeoff():
    cat = pd.read_csv(CATALOG, usecols=["flight_id", "takeoff"], dtype=str)
    cat["flight_id"] = cat["flight_id"].astype(np.int64)
    return cat.drop_duplicates("flight_id").set_index("flight_id")["takeoff"]


def decomposition_files():
    from analyses.motion.decomposition import run_objects as ro
    return sorted((ro.CACHE / ro.NAME).glob("chunk_*.npz"))


def pilot_codes(names, book):
    """Integer code of each pilot name (a dict `book` keeps the codes across chunks; the names are long strings, the codes are not)."""
    u, inv = np.unique(names, return_inverse=True)
    return np.array([book.setdefault(p, len(book)) for p in u])[inv.ravel()]


def piece_meta(files, takeoff):
    """Per piece (all pieces of the cache): flight_id, pilot, date, block after aggregate.fill_blocks (one flight's pieces share it), n_glides."""
    parts = {k: [] for k in ("flight_id", "date", "block", "n_glides", "pilot")}
    book = {}
    for f in files:
        z = np.load(f)
        for k in ("flight_id", "date", "block", "n_glides"):
            parts[k].append(z[k])
        parts["pilot"].append(pilot_codes(z["pilot"], book))
    meta = {k: np.concatenate(v) for k, v in parts.items()}
    meta["block"], _ = aggregate.fill_blocks(meta, takeoff)
    return meta


def flight_units(fid, meta_arrays):
    """First row of every flight id of `fid` (sorted unique ids) in the per-piece arrays; returns the index array."""
    order = np.argsort(fid, kind="stable")
    u, first = np.unique(fid[order], return_index=True)
    return u, order[first]


def alpha_stat(meta, files, flights):
    """(stat, clusters, point info) of alpha* of the flight at LAG on the pieces (>= 1 glide) of the flights `flights` (set of ids); one unit per flight."""
    keep = np.isin(meta["flight_id"], flights) & (meta["n_glides"] >= aggregate.MIN_GLIDES)
    ids, first = flight_units(meta["flight_id"][keep], None)
    rows = np.flatnonzero(keep)[first]
    cell = np.full(len(keep), -1)
    cell[keep] = np.searchsorted(ids, meta["flight_id"][keep])

    def load(f):
        z = np.load(f)
        return {"flight_id": z["flight_id"], "n": z["n"], "T": z["T"], "sum2": z["sum2"][:, [FLIGHT_OBJ], :]}

    M, _, _, _, nflights = aggregate.stream(files, cell, np.empty(0, int), np.inf, aggregate.SUPPORT, len(ids), 1, load)
    j = int(np.flatnonzero(LAGS == LAG)[0])

    def stat(W):
        logs = aggregate.chain(W @ M, nflights, aggregate.MIN_FLIGHTS, 1)
        return aggregate.alpha_of(logs)[:, j, 0]

    return stat, rows, ids


def group_stat(files, flights):
    """(stat, per-flight arrays) of alpha*(G) - alpha*(A) at the lag of the peak of the estimate in PEAK_RANGE; units: the flights of `flights` with a G or A stretch."""
    parts = {k: [] for k in ("flight_id", "pilot", "date", "block", "population")}
    book = {}
    for f in files:
        z = np.load(f)
        for k in ("flight_id", "date", "block", "population"):
            parts[k].append(z[k])
        parts["pilot"].append(pilot_codes(z["pilot"], book))
    m = {k: np.concatenate(v) for k, v in parts.items()}
    inside = np.isin(m["flight_id"], flights) & (m["population"] > 0)
    ids = np.unique(m["flight_id"][inside])
    order = np.argsort(m["flight_id"][inside], kind="stable")
    sel = np.flatnonzero(inside)[order]
    _, first = np.unique(m["flight_id"][sel], return_index=True)
    rows = sel[first]
    cell = np.full(len(inside), -1)
    cell[inside] = np.searchsorted(ids, m["flight_id"][inside])
    Ms, nfl = [], []
    for p in (1, 2):  # A, G
        c = np.where(m["population"] == p, cell, -1)

        def load(f):
            z = np.load(f)
            return {"flight_id": z["flight_id"], "n": z["n"], "T": z["T"], "sum2": z["sum2"][:, None, :]}

        M, _, _, _, nflights = aggregate.stream(files, c, np.empty(0, int), np.inf, aggregate.SUPPORT, len(ids), 1, load)
        Ms.append(M)
        nfl.append(nflights)

    def alphas(W):
        return [aggregate.alpha_of(aggregate.chain(W @ M, n, aggregate.MIN_FLIGHTS, 1))[:, :, 0] for M, n in zip(Ms, nfl)]

    k0 = alphas(np.ones((1, len(ids))))
    K = min(x.shape[1] for x in k0)
    gap0 = k0[1][0, :K] - k0[0][0, :K]
    ok = (LAGS[:K] >= PEAK_RANGE[0]) & (LAGS[:K] <= PEAK_RANGE[1])
    j = int(np.flatnonzero(ok)[np.argmax(gap0[ok])])

    def stat(W):
        a = alphas(W)
        return a[1][:, j] - a[0][:, j]

    pil = {k: m[k][rows] for k in ("flight_id", "pilot", "date", "block")}
    return stat, pil, int(LAGS[j])


def rate_units(terrain, takeoff):
    """(stat, clusters) of the turn-backs per 100 km after departure of the open flights of `terrain` (relief80dep_opening.rates_after)."""
    t = pd.read_parquet(dp.TABLE)
    ev = pd.read_parquet(rc.CACHE.parent / "turnbacks_events.parquet", columns=["flight_id", "t_since_start_s"])
    nb, na = dp.tb_counts(t, ev)
    fl = rc.load_flights(with_profile90=False)
    assert (fl["flight_id"].to_numpy() == t["flight_id"].to_numpy()).all()
    dep = t["t_dep"].notna().to_numpy()
    L_after = np.where(dep, t["L"].to_numpy(float) - np.nan_to_num(t["s_dep"].to_numpy(float)), 0.0)
    m = (t["terrain"] == terrain).to_numpy() & dep & (t["opening_class"] == "open").to_numpy() & (L_after > 0)
    c, L = na[m].astype(float), L_after[m]

    def stat(W):
        return 1e5 * (W @ c) / (W @ L)

    return stat, t["flight_id"].to_numpy()[m], fl["pilot"].to_numpy()[m], fl["date"].to_numpy()[m]


SIMPLICITY = ("a flights", "b pilots", "c days", "d site-days", "e pilot x day pigeonhole", "f pilot x site-day pigeonhole", "g0 CGM pilot x day",
              "g CGM pilot x site-day", "g2 CGM pilot x block")  # from the fewest columns needed to the most; h is not a candidate (see recommend)
TOLERANCE = 0.2  # a method may be at most this much narrower than the widest reasonable one


def recommend(quantities, tolerance=TOLERANCE):
    """The simplest scheme whose quoted width is at least (1 - tolerance) times the widest reasonable scheme on every quantity.
    Reasonable: all but `h`, which draws days and sites independently although a site-day sits in both, so its variance counts the same dependence twice
    (its width is 2-4 times the others). Returns the reference scheme per quantity, the worst ratio of each scheme and the choice."""
    ref, worst = {}, {k: 1.0 for k in SIMPLICITY}
    for q, v in quantities.items():
        w = {s: v["schemes"][s]["quoted_width"] for s in SIMPLICITY}
        ref[q] = max(w, key=w.get)
        for s in SIMPLICITY:
            worst[s] = min(worst[s], w[s] / w[ref[q]])
    ok = [s for s in SIMPLICITY if worst[s] >= 1 - tolerance]
    return {"tolerance": tolerance, "widest_reasonable": ref, "worst_ratio_to_widest": worst, "choice": ok[0] if ok else None, "also_passing": ok}


def add_recommendation():
    """Adds `recommendation` to the JSON: the choice of recommend() and how its percentile and normal bands compare."""
    d = json.loads(OUT.read_text())
    r = recommend(d["quantities"])
    c = r["choice"]
    r["percentile_over_normal_width_of_choice"] = {q: v["schemes"][c]["percentile_width"] / v["schemes"][c]["normal_width"] for q, v in d["quantities"].items()}
    r["cgm_pilot_x_block_over_choice"] = {q: v["schemes"]["g2 CGM pilot x block"]["normal_width"] / v["schemes"][c]["quoted_width"] for q, v in d["quantities"].items()}
    d["recommendation"] = r
    OUT.write_text(json.dumps(d, indent=1))
    return r


def main():
    takeoff = catalogue_takeoff()
    op = pd.read_parquet(opening.TABLE, columns=["flight_id", "profile_80", "opening_class"])
    hm_open = op.loc[(op["profile_80"] == "high mountains") & (op["opening_class"] == "open"), "flight_id"].to_numpy()
    hm_all = op.loc[op["profile_80"] == "high mountains", "flight_id"].to_numpy()
    files = decomposition_files()
    meta = piece_meta(files, takeoff)
    block_of = pd.Series(meta["block"]).groupby(meta["flight_id"]).first()  # a flight's block (all its pieces share it)
    pilot_of = pd.Series(meta["pilot"]).groupby(meta["flight_id"]).first()
    date_of = pd.Series(meta["date"]).groupby(meta["flight_id"]).first()
    res, draws = {}, {}

    stat, rows, ids = alpha_stat(meta, files, hm_open)
    cl = clusters(ids, meta["pilot"][rows], meta["date"][rows], meta["block"][rows], takeoff)
    res["alpha_HM_open"], d = run_quantity("alpha_HM_open", stat, cl)
    draws.update(d)
    res["alpha_HM_open"]["lag_s"] = LAG
    del stat, rows, ids, cl

    for key, terrain in (("rate_HM_open", "high mountains"), ("rate_LL_open", "lowland")):
        stat, ids, pilot, date = rate_units(terrain, takeoff)
        block = pd.Series(ids).map(block_of)
        block = block.fillna(-1 - pd.Series(np.arange(len(ids)))).to_numpy()  # a flight outside the cache is its own block
        cl = clusters(ids, pilot, date, block, takeoff)
        res[key], d = run_quantity(key, stat, cl)
        draws.update(d)

    gfiles = sorted(glob.glob(str(GROUP_CACHE / "chunk_*.npz")))
    stat, pil, lag = group_stat(gfiles, hm_all)
    cl = clusters(pil["flight_id"], pil["pilot"], pil["date"], pil["block"], takeoff)
    res["GA_peak_HM"], d = run_quantity("GA_peak_HM", stat, cl)
    res["GA_peak_HM"]["lag_s"] = lag
    draws.update(d)
    OUT.parent.mkdir(exist_ok=True)
    out = {"params": {"n_draw": N_DRAW, "seed": SEED, "z": Z, "schemes": SCHEMES}, "quantities": res}
    fz.stamp(out, "relief80, routes after the departure cut (dep3km): the four headline numbers under ten resampling schemes", rewrite=False, scheme_comparison=True, bootstrap="the schemes of params.schemes, 95% bands, n_draw draws per one-way bootstrap",
             factors=["scheme comparison, one to three factors per scheme: flights, pilots, days, site-days, pilot x day, pilot x site-day, CGM variants, pilot x day x site"])
    OUT.write_text(json.dumps(out, indent=1))
    np.savez_compressed(DRAWS, **draws)
    add_recommendation()


if __name__ == "__main__":
    main()
