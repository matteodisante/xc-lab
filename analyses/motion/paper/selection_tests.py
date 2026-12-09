"""Two deciding tests on the opening rho = |landing - take-off| / max distance from the take-off (referees' points 2 and 3 on paper_motion_outline).

Test 1, "before the farthest point": every flight is cut at the fix where it is farthest from the take-off, and alpha* and the route C(u) are recomputed on
the outward part, per terrain x class (returned / between / open; the class stays that of the whole flight). If the terrain contrast survives on the outward
part of returned and open flights alike, the relief acts on the way out too; if the outward parts of returned flights look like open flights, the drop is the homing.
  pieces   per-piece sums of the decomposition (run_objects.process_chunk, same chunks and flights) with the pieces cut at the farthest fix (the piece that holds
           it is shortened, later pieces are dropped, a stub under pieces.MIN_PIECE_S is dropped) -> <EXTRA>/outward_dmax_pieces_<cache>/chunk_*.npz
  alpha    opening_alpha.run_one on those chunks, per terrain x class -> <EXTRA>/outward_dmax_pieces_<cache>/opening_decomposition/<terrain>_<class>.json
  legs     opening_legs.compute with the coarse route (and its turn-backs) cut at the farthest point -> <EXTRA>/outward_dmax_legs_h250_boot200/cells.npz
Test 2, "is the open plateau selection?":
  cohorts  route cohorts of fixed length (20-40, 40-80, 80-160 km, lags up to the lower edge) of ALL flights of a terrain against those with rho > 0.8, from
           out/relief80_opening_legs.json (the cells of opening_legs.py: no new run)
  synth    correlated random walk (heading diffusion, C(u) = exp(-u / ell), step 250 m), the real length distribution of the terrain, ell = the pooled memory
           length of the terrain (relief80_summary.json, memory/regime); C(u) of the walks with rho > 0.8 against all walks, 200-draw bootstrap over walks
Everything goes to out/relief80_selection.json; the figure to figures/selection.pdf / png.

Coverage of alpha*: the returned and between flights of lowland and low mountains (the thin cells) on every flight (`--stage pieces --which low`, PIECES_LOW); all other
cells (open flights, high mountains) on a 20% sample, every 5th chunk of the decomposition cache (`--stage pieces`), cut and whole alike. The route C (legs) is on every flight.
The null of the cut itself (synth stage, `cut_null`): correlated random walks cut at their farthest point, alpha* of the route and cohort C, whole against cut.

    common/memguard.sh 2.5 uv run python -m analyses.motion.paper.selection_tests --stage pieces --workers 3     (then pieces --which low, alpha, legs, synth, json; the figure:
    MEMGUARD_OFF=1 uv run python -m analyses.motion.paper.selection_figure)
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")

import numpy as np
import pandas as pd

from analyses.motion.decomposition import pieces, selection
from analyses.motion.model import noturn_memory as nm
from analyses.motion.model import turn_decomp as td
from analyses.motion.paper import opening, opening_alpha, opening_legs
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import relief80_legs as rl

HERE = Path(__file__).parent
EXTRA = opening.EXTRA
PIECES = EXTRA / "outward_dmax_pieces_refit_declared_dt5_relief80_q05-4"
PIECES_LOW = EXTRA / "outward_dmax_pieces_refit_declared_dt5_relief80_q05-4_lowland-low_returned-between_all_flights"  # every returned and between flight of lowland and low mountains
LEGS = EXTRA / "outward_dmax_legs_h250_boot200"
OUT = HERE / "out" / "relief80_selection.json"
FIG = HERE / "figures"
SUMMARY = HERE / "out" / "relief80_summary.json"
TERR = ("lowland", "low", "high")
LONG = opening_alpha.LONG  # lowland / low mountains / high mountains
CLASSES = opening.CLASSES
ALPHA_LAGS = (1000, 3000, 9350)  # s; 3000 is taken on the lag grid as the nearest lag (2760)
C_KM = (1, 3, 10, 30)  # km
COHORTS = ("20-40", "40-80", "80-160")
STEP_M = nm.H_M  # synthetic step: the 250 m of the route resampling
N_SYNTH = 6000  # walks per terrain x length class
N_BOOT = 200
EVERY = 5  # the sample of flights for alpha*: every 5th chunk of 200 consecutive flights of the decomposition cache (20%), cut and whole alike


# --- test 1: the cut ------------------------------------------------------------------------------------------------------------------

def cut_pieces(found):
    """The pieces (dicts with t0, xy, glide) of a flight up to its farthest fix from the take-off (first fix of the first piece): whole pieces before it,
    the piece that holds it cut after it, nothing later; a cut piece shorter than pieces.MIN_PIECE_S fixes is dropped."""
    if not found:
        return found
    found = sorted(found, key=lambda p: p["t0"])
    o = found[0]["xy"][0]
    best_j, best_k, best_d = 0, 0, -1.0
    for j, p in enumerate(found):
        d = np.hypot(p["xy"][:, 0] - o[0], p["xy"][:, 1] - o[1])
        k = int(np.argmax(d))
        if d[k] > best_d:
            best_j, best_k, best_d = j, k, float(d[k])
    last = dict(found[best_j], xy=found[best_j]["xy"][:best_k + 1], glide=found[best_j]["glide"][:best_k + 1])
    out = found[:best_j]
    if len(last["xy"]) >= pieces.MIN_PIECE_S:
        out.append(last)
    return out


def cut_route(cs, cx, cy, tb_s, tb_ang):
    """Coarse route and turn-backs up to the farthest point from the first point."""
    k = int(np.argmax(np.hypot(cx - cx[0], cy - cy[0])))
    tb_s, tb_ang = np.asarray(tb_s, float), np.asarray(tb_ang, float)
    keep = tb_s <= cs[k]
    return cs[:k + 1], cx[:k + 1], cy[:k + 1], tb_s[keep], tb_ang[keep]


def patch_pieces():
    """pieces.flight_pieces returns the pieces up to the farthest fix (inherited by forked workers)."""
    orig = pieces.flight_pieces

    def cut(path, k, shift, runs):
        found, n_lab, n_skip = orig(path, k, shift, runs)
        return cut_pieces(found), n_lab, n_skip

    pieces.flight_pieces = cut


def init_worker():
    from analyses.motion.decomposition import run_objects
    run_objects.init()
    patch_pieces()


def stage_pieces(workers, which="sample"):
    """which = 'sample': every EVERY-th chunk, all flights (-> PIECES); 'low': every chunk, only the returned and between flights of lowland and low mountains (-> PIECES_LOW)."""
    from multiprocessing import Pool

    from analyses.motion.decomposition import run_objects as ro
    table, counts = selection.selected()
    folder = PIECES if which == "sample" else PIECES_LOW
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(folder / f"chunk_{i:05d}.npz", table.iloc[a:a + ro.CHUNK], True) for i, a in enumerate(range(0, len(table), ro.CHUNK))]
    if which == "sample":
        jobs = [j for i, j in enumerate(jobs) if i % EVERY == 0]
    else:
        op = pd.read_parquet(opening.TABLE, columns=["flight_id", "profile_80", "opening_class"]).set_index("flight_id")
        want = op.index[op["profile_80"].isin(["lowland", "low mountains"]) & op["opening_class"].isin(["returned", "between"])]
        jobs = [(f, r[r["flight_id"].isin(want)], b) for f, r, b in jobs]
        jobs = [j for j in jobs if len(j[1])]
    todo = [j for j in jobs if not j[0].exists()]
    print(f"{len(table)} flights, {len(jobs)} chunks ({which}), {len(todo)} to do, {workers} workers -> {folder}", flush=True)
    t0 = time.time()
    with Pool(workers, initializer=init_worker) as pool:
        for k, (name, c, sec) in enumerate(pool.imap_unordered(ro.process_chunk, todo), 1):
            print(f"{name}: {int(c['flights'])} flights, {int(c['kept'])} pieces, {int(c['errors'])} errors, {sec:.0f} s, peak {c['maxrss_mb']:.0f} MB; "
                  f"{k}/{len(todo)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    (folder / "PARAMETERS.md").write_text(
        f"# {folder.name}\n\nWritten by `analyses/motion/paper/selection_tests.py --stage pieces{'' if which == 'sample' else ' --which low'}`. "
        + ("Every EVERY-th chunk (20% of the flights, systematic)" if which == "sample" else "Every chunk, only the returned and between flights of lowland and low mountains")
        + " of the same flights, chunks (200 consecutive flights, fewer here) and sums as the decomposition cache "
        f"`{ro.CACHE / ro.NAME}`, but every flight is cut at the fix farthest from its take-off (first fix of its first piece): whole pieces before it, "
        "the piece that holds it shortened to end there, later pieces dropped, a cut piece under 30 fixes dropped (`cut_pieces`).\n"
        f"Chunk files `chunk_<n>.npz` as run_objects.py; `opening_decomposition/` holds the aggregator JSON per terrain x class (stage alpha). {time.strftime('%Y-%m-%d')}.\n")


def sample_files(folder):
    """The chunk files of the 20% sample (every EVERY-th chunk) in `folder`."""
    return [f for f in sorted(folder.glob("chunk_*.npz")) if int(f.stem.split("_")[1]) % EVERY == 0]


def stage_alpha():
    """opening_alpha.run_one per terrain x class on the cut chunks. Returned and between flights of lowland and low mountains: every flight (PIECES_LOW), the whole-flight
    reference is the run of opening_alpha.py. The others (open flights, high mountains: many flights): the 20% sample, cut (PIECES) and whole (the decomposition cache, same chunks)."""
    from analyses.motion.decomposition import run_objects as ro
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    labels = opening_alpha.class_labels()
    runs = [(PIECES_LOW / "opening_decomposition", sorted(PIECES_LOW.glob("chunk_*.npz")), ("lowland", "low"), ("returned", "between")),
            (PIECES / "opening_decomposition", sample_files(PIECES), TERR, CLASSES),
            (PIECES / "opening_decomposition_whole_sample", sample_files(ro.CACHE / ro.NAME), TERR, CLASSES)]
    for folder, chunks, terrains, classes in runs:
        folder.mkdir(exist_ok=True)
        for t in terrains:
            for c in classes:
                f = folder / f"{t}_{c}.json"
                if f.exists():
                    continue
                res = opening_alpha.run_one(f"{t}/{c}", labels, chunks, takeoff)
                f.write_text(json.dumps(res))
                print(f"{folder.name} {t}/{c}: {len(chunks)} chunks, {res['counts']['flights']} flights, {res['counts']['pieces']} pieces, {res['seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB", flush=True)


def stage_legs(workers):
    orig = rl.flight_vector
    rl.flight_vector = lambda cs, cx, cy, tbs, tba: orig(*cut_route(cs, cx, cy, tbs, tba))
    table = rc.load_flights(with_profile90=False)
    table = table.merge(pd.read_parquet(opening.TABLE, columns=["flight_id", "opening_class", "rho"]), on="flight_id", how="left", validate="1:1")
    LEGS.mkdir(parents=True, exist_ok=True)
    cells_file = LEGS / "cells.npz"
    if not cells_file.exists():
        t0 = time.time()
        cells = opening_legs.compute(table, rc.chunk_files(), workers)
        np.savez_compressed(cells_file, **cells)
        print(f"{len(cells)} cells, {time.time() - t0:.0f} s", flush=True)
        (LEGS / "PARAMETERS.md").write_text(
            "# outward_dmax_legs\n\nWritten by `analyses/motion/paper/selection_tests.py --stage legs`: weighted sums per cell (terrain|region|opening class) of the route "
            "features of relief80_legs.py (250 m resampling, 1 + 200 two-way bootstrap weights, pilots x days), as opening_legs.py, but each coarse route and its turn-backs "
            "are cut at the point farthest from the take-off before the features are computed (`cut_route`).\n")
    z = np.load(cells_file)
    cells = {k: z[k] for k in z.files}
    cellcol = np.array((table["profile_80"] + "|" + table["region"] + "|" + table["opening_class"]).tolist())
    out = {}
    for name, pred in opening_legs.groups().items():
        sums = rl.group_sums(cells, pred)
        if sums is None or rl.feat(sums, "flights")[0, 0] < 60:
            continue
        rl._STATE["minf"] = int(min(nm.MIN_FLIGHTS, rl.feat(sums, "flights")[0, 0] // 4))
        d = rl.safe(rl.decomp_summary, sums, True)
        if d:
            d["n_flights"] = int(rl.feat(sums, "flights")[0, 0])
            d["route_cohorts"] = rl.safe(rl.cohort_summary, sums, "rc", rl.ROUTE_CLASSES) or {}  # classes of the OUTWARD length
            out[name] = d
    (LEGS / "decomp.json").write_text(json.dumps(opening_legs.clean(out)))


# --- quotes: whole flight against outward part -----------------------------------------------------------------------------------------

def nearest_lag(lags, target):
    return int(lags[int(np.argmin(np.abs(np.log(np.asarray(lags, float) / target))))])


def alpha_flight(series, lags, lag):
    """{lag, value, band} of the flight's alpha* series ({"value", "band": [lo list, hi list]}) at `lag`."""
    i = list(lags).index(lag)
    return {"lag": int(lag), "value": series["value"][i], "band": [series["band"][0][i], series["band"][1][i]]}


def alpha_block(dec):
    """alpha* of the flight at ALPHA_LAGS (nearest grid lag) and at the longest lag, with the number of flights at each lag."""
    lags = dec["chain"]["lags"]
    s = dec["chain"]["alpha"]["flight"]
    out = {}
    for target in ALPHA_LAGS:
        lag = nearest_lag(lags, target)
        q = alpha_flight(s, lags, lag)
        q["flights"] = int(dec["chain"]["flights"][list(lags).index(lag)])
        out[str(target)] = q
    q = alpha_flight(s, lags, lags[-1])
    q["flights"] = int(dec["chain"]["flights"][-1])
    out["longest"] = q
    out["flights_total"] = int(dec["counts"]["flights"])
    return out


def c_at(d, km):
    """{value, band, u_km} of the route C_all of a decomp_summary dict at `km` (the lag of the grid nearest on a log scale, within 30%); None beyond the lags."""
    u = np.array(d["u_m"], float)
    i = int(np.argmin(np.abs(np.log(u / (km * 1e3)))))
    if abs(np.log(u[i] / (km * 1e3))) > 0.3:
        return None
    c = d["curves"]["C_all"]
    return {"u_km": float(u[i] / 1e3), "value": c["value"][i], "band": [c["band"][0][i], c["band"][1][i]], "flights": int(d["flights"][i])}


def route_block(d, cohorts):
    """C(u) of the route at C_KM, lobe minimum with its u, flights at the first lag and at the last; and C of the length cohorts `cohorts` (route_cohorts of
    relief80_legs.summarize_group, classes of the length of the part considered) at 5, 10, 20 km."""
    coh = {k: {"n_units": r["n_units"], "mean_L_km": r["mean_L_km"], "C_at_km": {u: r["C_at_km"][u] for u in ("5", "10", "20")}} for k, r in cohorts.items() if k in COHORTS[:2]}
    return {"n_flights": d.get("n_flights"), "C_at_km": {str(k): c_at(d, k) for k in C_KM}, "lobe_min": d["min_C_all"], "last_u_km": d["u_m"][-1] / 1e3,
            "flights_first_last": [d["flights"][0], d["flights"][-1]], "cohorts": coh}


def alpha_files(t, c):
    """(whole-flight json, outward json) of one terrain x class and the basis: all flights for the returned and between flights of lowland and low mountains (the
    thin cells), the 20% sample for the others."""
    if t == "high" or c == "open":
        return PIECES / "opening_decomposition_whole_sample" / f"{t}_{c}.json", PIECES / "opening_decomposition" / f"{t}_{c}.json", "20% sample (every 5th chunk)"
    return opening_alpha.FOLDER / f"{t}_{c}.json", PIECES_LOW / "opening_decomposition" / f"{t}_{c}.json", "all flights"


def quote_test1(legs_whole_json):
    """Whole flight and outward part (alpha*: same flights, see alpha_files; route C: all flights, opening_legs.py against the cut cells), per terrain x class."""
    res = {"alpha": {}, "route": {}}
    for t in TERR:
        for c in CLASSES:
            key = f"{LONG[t]}/{c}"
            fw, f, basis = alpha_files(t, c)
            if f.exists() and fw.exists():
                res["alpha"][key] = {"basis": basis, "whole": alpha_block(json.loads(fw.read_text())), "outward": alpha_block(json.loads(f.read_text()))}
            g = legs_whole_json["groups"].get(key)
            o = LEGS / "decomp.json"
            if o.exists() and g and g.get("decomp_flight"):
                od = json.loads(o.read_text()).get(key)
                if od:
                    res["route"][key] = {"whole": route_block({**g["decomp_flight"], "n_flights": g["n_flights"]}, g["route_cohorts"]),
                                         "outward": route_block(od, od["route_cohorts"])}
    return res


# --- test 2a: cohorts of fixed length, all flights against rho > 0.8 ------------------------------------------------------------------------

def cohort_block(r):
    """C(u) curve (value, band) of a route cohort and its C at 5, 10, 20, 40 km (lags up to the lower edge only)."""
    return {"n_units": r["n_units"], "mean_L_km": r["mean_L_km"], "u_km": [u / 1e3 for u in r["u_m"]], "C": r["C"], "C_at_km": r["C_at_km"], "min": r["min"]}


def quote_cohorts(legs_json):
    out = {}
    for t in TERR:
        for cl in ("all", "open"):
            g = legs_json["groups"].get(f"{LONG[t]}/{cl}")
            if not g:
                continue
            for k in COHORTS:
                if k in g["route_cohorts"]:
                    out.setdefault(LONG[t], {}).setdefault(k, {})[cl] = cohort_block(g["route_cohorts"][k])
    return out


# --- test 2b: synthetic correlated random walk -----------------------------------------------------------------------------------------

def crw_tangents(n_steps, ell_m, rng, n_walks=1):
    """Unit steps of n_walks correlated random walks, (n_walks, n_steps, 2): the heading is a Brownian motion in arc length, <cos(delta theta)> = exp(-u / ell)."""
    sig = np.sqrt(2 * STEP_M / ell_m)
    th = rng.uniform(0, 2 * np.pi, (n_walks, 1)) + np.cumsum(rng.normal(0, sig, (n_walks, n_steps)), axis=1)
    return np.stack([np.cos(th), np.sin(th)], axis=-1)


def rho_of(T):
    """rho = |end - start| / max distance from the start of walks with unit steps T (n_walks, n_steps, 2); the start is the origin."""
    p = np.cumsum(T, axis=1)
    d = np.hypot(p[..., 0], p[..., 1])
    return d[:, -1] / np.maximum(d.max(axis=1), 1e-12)


def walk_sums(T):
    """Per-walk S(k) and N(k) of td.cohort_c on the lags KS_COH: (n_walks, lags) each."""
    S = np.zeros((len(T), len(td.KS_COH)))
    N = np.zeros_like(S)
    for i, t in enumerate(T):
        c, ok = td.cohort_c(t)
        S[i], N[i] = c * ok, ok
    return S, N


def boot_c(S, N, rng, n_boot=N_BOOT):
    """C = sum S / sum N per lag with the 90% band from resampling the walks (n_boot draws); (value, lo, hi) arrays."""
    with np.errstate(invalid="ignore", divide="ignore"):
        val = S.sum(0) / N.sum(0)
        draws = np.empty((n_boot, S.shape[1]))
        for b in range(n_boot):
            i = rng.integers(0, len(S), len(S))
            draws[b] = S[i].sum(0) / N[i].sum(0)
    return val, np.nanpercentile(draws, 5, axis=0), np.nanpercentile(draws, 95, axis=0)


def synth_class(ell_m, lengths_m, lo_km, n_walks, rng):
    """One length class: walks with lengths drawn from `lengths_m`; C(u) of all walks and of those with rho > 0.8 (lags up to the lower edge), share selected."""
    L = rng.choice(lengths_m, n_walks)
    n_steps = np.maximum((L / STEP_M).astype(int), 2)
    ks = td.KS_COH
    nl = int(np.searchsorted(ks * STEP_M, lo_km * 1e3, side="right"))
    Sall, Nall, rho = [], [], []
    for ns in np.unique(n_steps):  # walks of one length together (cheap generation), lengths are on the 250 m grid
        m = int((n_steps == ns).sum())
        T = crw_tangents(int(ns), ell_m, rng, m)
        rho.append(rho_of(T))
        S, N = walk_sums(T)
        Sall.append(S[:, :nl])
        Nall.append(N[:, :nl])
    S, N, rho = np.concatenate(Sall), np.concatenate(Nall), np.concatenate(rho)
    sel = rho > opening.HIGH
    res = {"u_km": (ks[:nl] * STEP_M / 1e3).tolist(), "share_open": float(sel.mean()), "n_walks": int(n_walks), "n_open": int(sel.sum())}
    for name, m in (("all", np.ones(len(rho), bool)), ("open", sel)):
        v, lo, hi = boot_c(S[m], N[m], rng)
        res[name] = {"value": v.tolist(), "band": [lo.tolist(), hi.tolist()]}
    res["exp_memory"] = np.exp(-ks[:nl] * STEP_M / ell_m).tolist()
    return res


def walk_msd(P, ks):
    """Per-walk sum of |P[i + k] - P[i]|^2 over all starts i, and the number of starts, at every lag k of `ks` (steps): (len(ks),) each; P has n + 1 points."""
    S2, cnt = np.zeros(len(ks)), np.zeros(len(ks))
    for j, k in enumerate(ks):
        if k < len(P):
            d = P[k:] - P[:-k]
            S2[j], cnt[j] = (d * d).sum(), len(d)
    return S2, cnt


def alpha_chain(S2, cnt, n_steps, ks, min_walks=100):
    """alpha* of the route of walks as in decomposition/aggregate.chain: log10 MSD of the first lag on the walks that support it (n_steps >= k / SUPPORT), then each
    lag added as the ratio of the two lags on the walks that support the second; alpha* = half the local slope (half-decade window). Lags kept while min_walks walks
    support them. Returns (u_km of the kept lags, alpha*)."""
    ok = n_steps[:, None] >= ks[None, :] / nm.SUPPORT
    nl = int(np.argmin(ok.sum(0) >= min_walks)) if (ok.sum(0) < min_walks).any() else len(ks)
    if nl < 4:
        return np.zeros(0), np.zeros(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = ok[:, 0]
        logm = [np.log10(S2[m, 0].sum() / cnt[m, 0].sum())]
        for j in range(1, nl):
            m = ok[:, j]
            logm.append(logm[-1] + np.log10((S2[m, j].sum() / cnt[m, j].sum()) / (S2[m, j - 1].sum() / cnt[m, j - 1].sum())))
    from analyses.motion.decomposition import aggregate as agg
    w = agg.local_weights(ks[:nl].astype(float))
    return ks[:nl] * STEP_M / 1e3, 0.5 * w @ np.array(logm)


def synth_cut(ell_m, lengths_m, n_walks, rng, n_boot=100):
    """Null of the cut: correlated random walks with the real length distribution of the terrain (all flights), cut at the point farthest from the start. Per subset of
    walks (all, returned rho < 0.2, between, open rho > 0.8; the class is that of the WHOLE walk): alpha* of the route (alpha_chain) and the C(u) of the length cohorts
    20-40 and 40-80 km (classes of the cut length, lags up to the lower edge) of the whole walk and of its outward part, at KM_NULL, with a bootstrap band over walks."""
    L = rng.choice(lengths_m, n_walks)
    n_steps = np.maximum(np.minimum((L / STEP_M).astype(int), 1600), 8)
    ks = nm.KS
    A_w, A_c, N_w, N_c, rho = [], [], [], [], []
    S_w, S_c, K_w, K_c = [], [], [], []  # cohort sums, whole and cut: (walks, lags of KS_COH)
    for ns in np.unique(n_steps):
        m = int((n_steps == ns).sum())
        T = crw_tangents(int(ns), ell_m, rng, m)
        P = np.concatenate([np.zeros((m, 1, 2)), np.cumsum(T, axis=1)], axis=1)
        d = np.hypot(P[..., 0], P[..., 1])
        kcut = d.argmax(axis=1)  # steps up to the farthest point
        rho.append(d[:, -1] / np.maximum(d.max(axis=1), 1e-12))
        for i in range(m):
            for P_i, n_i, A, Nn, S, K in ((P[i], int(ns), A_w, N_w, S_w, K_w), (P[i][:kcut[i] + 1], int(kcut[i]), A_c, N_c, S_c, K_c)):
                A.append(walk_msd(P_i, ks))
                Nn.append(n_i)
                if n_i >= 3:
                    c, ok = td.cohort_c(np.diff(P_i, axis=0))
                    S.append(c * ok)
                    K.append(ok.astype(float))
                else:
                    S.append(np.zeros(len(td.KS_COH)))
                    K.append(np.zeros(len(td.KS_COH)))
    rho = np.concatenate(rho)
    Nw, Nc = np.array(N_w), np.array(N_c)
    Sw, Sc, Kw, Kc = (np.array(x) for x in (S_w, S_c, K_w, K_c))
    A2w, Cw = np.array([a[0] for a in A_w]), np.array([a[1] for a in A_w])
    A2c, Cc = np.array([a[0] for a in A_c]), np.array([a[1] for a in A_c])
    subsets = {"all": np.ones(len(rho), bool), "returned": rho < opening.LOW, "between": (rho >= opening.LOW) & (rho <= opening.HIGH), "open": rho > opening.HIGH}
    ku = td.KS_COH * STEP_M / 1e3
    out = {"n_walks": int(n_walks), "ell_m": ell_m}
    for name, sel in subsets.items():
        r = {"n": int(sel.sum())}
        if sel.sum() >= 100:
            for part, (S2, cn, nst) in (("whole", (A2w, Cw, Nw)), ("cut", (A2c, Cc, Nc))):
                u, a = alpha_chain(S2[sel], cn[sel], nst[sel], ks)
                bs = []
                for _ in range(n_boot):
                    i = rng.integers(0, sel.sum(), sel.sum())
                    bs.append(alpha_chain(S2[sel][i], cn[sel][i], nst[sel][i], ks)[1])
                nb = min(len(b) for b in bs)
                bs = np.array([b[:nb] for b in bs])
                r[f"alpha_{part}"] = {"u_km": u.tolist(), "value": a.tolist(), "band": [np.percentile(bs, 5, axis=0).tolist(), np.percentile(bs, 95, axis=0).tolist()] if len(a) else None}
            for part, (S, K, nst) in (("whole", (Sw, Kw, Nw)), ("cut", (Sc, Kc, Nc))):
                r[f"C_{part}"] = {}
                for k in COHORTS[:2]:
                    lo, hi = (float(x) for x in k.split("-"))
                    m = sel & (nst * STEP_M >= lo * 1e3) & (nst * STEP_M < hi * 1e3)
                    if m.sum() < 30:
                        r[f"C_{part}"][k] = None
                        continue
                    with np.errstate(invalid="ignore", divide="ignore"):
                        C = S[m].sum(0) / K[m].sum(0)
                    d = {}
                    for km in (5, 10, 20):
                        i = int(np.argmin(np.abs(ku - km)))
                        if km <= lo:
                            bb = [float(S[m][j].sum(0)[i] / K[m][j].sum(0)[i]) for j in (rng.integers(0, m.sum(), m.sum()) for _ in range(n_boot))]
                            d[str(km)] = {"value": float(C[i]), "band": [float(np.percentile(bb, 5)), float(np.percentile(bb, 95))], "n": int(m.sum())}
                    r[f"C_{part}"][k] = d
        out[name] = r
    return out


def memory_lengths():
    """Pooled memory length of each terrain (relief80_summary.json terrains/<t>/memory/regime/ell_m), in m."""
    s = json.loads(SUMMARY.read_text())["terrains"]
    return {t: float(s[t]["memory"]["regime"]["ell_m"]) for t in TERR}


def stage_synth(seed=20261210):
    table = pd.read_parquet(opening.TABLE, columns=["profile_80", "L_c", "opening_class"])
    ells = memory_lengths()
    rng = np.random.default_rng(seed)
    out = {"params": {"ell_m": ells, "step_m": STEP_M, "n_walks_per_class": N_SYNTH, "n_boot": N_BOOT, "seed": seed, "rho_open": opening.HIGH,
                      "model": "heading = Brownian motion in arc length, C(u) = exp(-u / ell); route lengths drawn from the real flights of the terrain in the class"}}
    for t in TERR:
        d = table[table["profile_80"] == {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}[t]]
        out[LONG[t]] = {}
        for k in COHORTS:
            lo, hi = (float(x) for x in k.split("-"))
            L = d["L_c"].to_numpy(float)
            L = L[(L >= lo * 1e3) & (L < hi * 1e3)]
            r = synth_class(ells[t], L, lo, N_SYNTH, rng)
            r["real_share_open"] = float((d.loc[(d["L_c"] >= lo * 1e3) & (d["L_c"] < hi * 1e3), "opening_class"] == "open").mean())
            out[LONG[t]][k] = r
            print(f"{t} {k}: synthetic share open {r['share_open']:.3f} (real {r['real_share_open']:.3f})", flush=True)
        out[LONG[t]]["cut_null"] = synth_cut(ells[t], d["L_c"].to_numpy(float), N_SYNTH, rng)
        print(f"{t}: cut null done", flush=True)
    return out


# --- json, figure ------------------------------------------------------------------------------------------------------------------------

def stage_json():
    legs_whole = json.loads(opening.LEGS_JSON.read_text())
    res = {"params": {"cut": "t <= t_dmax: pieces up to the fix farthest from the take-off (alpha*), coarse route up to the farthest point (C)",
                      "alpha_lags_s": ALPHA_LAGS, "C_km": C_KM, "classes": CLASSES, "rho_open": opening.HIGH, "rho_returned": opening.LOW}}
    res["test1"] = quote_test1(legs_whole)
    res["test2a_cohorts"] = quote_cohorts(legs_whole)
    f = HERE / "out" / "relief80_selection_synth.json"
    if f.exists():
        res["test2b_synthetic"] = json.loads(f.read_text())
    OUT.write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["pieces", "alpha", "legs", "synth", "json", "figure", "all"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--which", default="sample", choices=["sample", "low"], help="pieces stage: the 20% sample of chunks, or all flights of lowland and low mountains")
    a = ap.parse_args()
    if a.stage in ("pieces", "all"):
        stage_pieces(a.workers, a.which)
    if a.stage in ("alpha", "all"):
        stage_alpha()
    if a.stage in ("legs", "all"):
        stage_legs(min(a.workers, 2))
    if a.stage in ("synth", "all"):
        (HERE / "out" / "relief80_selection_synth.json").write_text(json.dumps(stage_synth()))
    if a.stage in ("json", "all"):
        stage_json()
    if a.stage in ("figure", "all"):
        from analyses.motion.paper import selection_figure
        selection_figure.main()


if __name__ == "__main__":
    main()
