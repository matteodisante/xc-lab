"""The direction memory of the routes by declared course (FFVL flight type: "Dist libre", "Dist 1 pt", "Dist 2 pts", "Dist 3 pts"), and
the turn points of the declared course.

Part `types`: the flight type is joined to every piece of the cache of run_model.py (catalogue, by flight id). Counts of pieces, flights and
route length by type and by class of L (route_memory.EDGES_KM). C(u | L) by type on the classes of route_memory.py (fixed populations,
same estimator, same draws; the classes of a type with fewer than MIN_FLIGHTS flights are merged), the two-exponential fit, and the lobe:
the minimum of C of each class, with the lag at which it occurs over the median L of the class.

Part `legs` (needs run_legs.py): the turn points of the declared course of each flight (course.py). (a) the law of the turn angle, (b) the
laws of the leg lengths as fractions of the route length, (c) C(u | L) within the stretches of a piece between turn points (the classes of L
of route_memory.py on the stretches, same estimator and draws), one joint fit over the lags of all the classes (equal weight per class) of
C(u | L) = w e^(-u/l1) + (1 - w) e^(-u/l2) with l1 = c1 L^g1 and l2 = c2 L^g2, and w constant, or w = cw L^gw when the band of gw excludes 0 and the AIC
is lower, and the mixture of the law over the stretches against the pooled C of the stretches.

Part `sim` (needs `types`, `legs` and route_memory.json): the routes of each class of route_memory.py simulated as their stretches (the real
pieces' lengths and turn point positions, drawn with replacement), each a Gaussian-angle chain with the within-leg C(u | length) of the joint law
(asymptotic.increment_spectrum and angle_paths), joined by turns drawn from the measured angle law with a random sign. C(u) per class
and pooled, and alpha*(s), against route_memory.json, with the same estimators.

    common/memguard.sh 3 uv run python -m analyses.motion.model.route_types --part types [--out DIR]
    common/memguard.sh 3 uv run python -m analyses.motion.model.route_types --part legs
    common/memguard.sh 3 uv run python -m analyses.motion.model.route_types --part sim
    common/memguard.sh 1 uv run python -m analyses.motion.model.route_types --part plot
"""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.decomposition import aggregate, selection, twoway
from analyses.motion.model import asymptotic, corr
from analyses.motion.model import route_memory as rm
from analyses.motion.model.autocorr import N_BOOT, weighted
from analyses.motion.model.run_model import CACHE, NAME

OUT = Path(__file__).parent / "out" / "full"
LEGS = "legs_declared_dt5_mask90_glide1_h10m_dp500m_window2km_seg1km"  # the cache of run_legs.py
H_M = corr.H_M
Z = twoway.Z
TYPES = ("Dist libre", "Dist 1 pt", "Dist 2 pts", "Dist 3 pts")
SMALL_MIN_FLIGHTS = 20  # why: Dist libre and Dist 1 pt have 153 and 397 flights, too few for classes of 100 flights above 20 km; read with care
TURNS = dict(zip(TYPES, (0, 1, 2, 3)))  # turn points of the declared course


def flight_types(flight_id):
    """The catalogue type of each flight id (array of str)."""
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "flight_type"], dtype=str)
    cat = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["flight_type"]
    return cat.reindex(flight_id).to_numpy().astype(str)


def load_segments(f):
    """The arrays of a chunk of run_legs.py as route_memory.stream reads them (the stretches have no flight path: L_path = L)."""
    z = dict(np.load(f))
    z["L_path"] = z["L"]
    return z


def read_L(files):
    return np.concatenate([np.load(f)["L"] for f in files])


def counts_table(kind, L, flight_id, edges_km=rm.EDGES_KM):
    """Per type and class of L (the edges, no merging): pieces, flights and route length (km); and the totals of each type."""
    out = {}
    for t in TYPES:
        row = {}
        for a, b in zip(edges_km[:-1], edges_km[1:]):
            m = (kind == t) & (L >= a * 1e3) & (L < b * 1e3)
            row[f"{a:g}-{b:g}"] = {"pieces": int(m.sum()), "flights": int(np.unique(flight_id[m]).size), "length_km": float(L[m].sum() / 1e3)}
        m = kind == t
        row["all"] = {"pieces": int(m.sum()), "flights": int(np.unique(flight_id[m]).size), "length_km": float(L[m].sum() / 1e3)}
        out[t] = row
    return out


def by_type(files, takeoff, size=N_BOOT, min_flights=rm.MIN_FLIGHTS):
    """Counts and, per type, the classes of route_memory (quoted C, forms, minimum); a class keeps at least `min_flights` flights."""
    meta = aggregate.read_meta(files)
    L, fid = read_L(files), meta["flight_id"]
    kind = flight_types(fid)
    block, _ = aggregate.fill_blocks(meta, takeoff)
    cell, pilot, blk = aggregate.cells(meta, block)
    counts = twoway.counts(pilot, blk, np.random.default_rng(twoway.SEED), size)
    res = {"counts": counts_table(kind, L, fid), "types": {}}
    for t in TYPES:
        keep = kind == t
        classes = rm.make_classes(L[keep], fid[keep], min_flights=min_flights)
        _, M, cols = rm.stream(files, cell, classes, L, keep)
        with np.errstate(divide="ignore", invalid="ignore"):
            cls = rm.fit_classes(weighted(counts, M), cols, classes, L, fid, keep)
        for k in cls:
            k["minimum"]["u_over_L"] = k["minimum"]["u_m"] / k["median_L_m"]
            for key in ("_C", "_MSD", "_fit"):
                del k[key]
        res["types"][t] = cls
    return res


ANGLE_BINS = 12  # bins of |turn angle| between 0 and 180 degrees
N_SIM = (1000, 500, 300)  # simulated routes per class: the classes below 50 km, from 50 to 150 km, above
SIM_SEED = 20261201
C_MIN = 1e-3  # C kept above this before -2 ln C, as asymptotic.py
JOINT_START = dict(w=0.25, a1=np.log(0.2), b1=0.2, a2=np.log(3.0), b2=0.4)
LAGS_CHECK_KM = (5.0, 30.0)  # the range of the lags where the earlier law overshot the pooled C


def flight_cells(flight_id, takeoff):
    """The cell (pilot x block) of each flight id of `flight_id` and the dense pilot and block code of every cell, from the candidate table."""
    table, _ = selection.candidates()
    block, _ = aggregate.fill_blocks(dict(flight_id=table["flight_id"].to_numpy(), date=table["date"].to_numpy(), block=table["block"].to_numpy()), takeoff)
    cell, pilot, blk = aggregate.cells(dict(pilot=table["pilot"].to_numpy()), block)
    idx = pd.Series(np.arange(len(table)), index=table["flight_id"].to_numpy()).reindex(flight_id).to_numpy()
    assert not np.isnan(idx).any()
    return cell[idx.astype(int)], pilot, blk


def read_flights(files):
    """The arrays of the flights (fl_) and of the pieces (pc_) of the chunks, joined."""
    keys = ("fl_flight_id", "fl_k", "fl_angle", "fl_frac", "fl_total", "fl_n_points", "pc_flight_id", "pc_L", "pc_tp")
    parts = {k: [] for k in keys}
    for f in files:
        z = np.load(f)
        for k in keys:
            parts[k].append(z[k])
    return {k: np.concatenate(v) for k, v in parts.items()}


def course_laws(files, takeoff, size=N_BOOT):
    """The law of the turn angle and of the leg fractions of the flights, with 90% bands (pilot x block): |angle| in ANGLE_BINS bins (all
    turn points), its mean and the share above 90 degrees by K, the mean and the std of each leg fraction by K, and the quantiles of the
    fractions (point estimate)."""
    fl = read_flights(files)
    cell, pilot, blk = flight_cells(fl["fl_flight_id"], takeoff)
    counts = twoway.counts(pilot, blk, np.random.default_rng(twoway.SEED), size)
    a, k, frac = np.abs(fl["fl_angle"]), fl["fl_k"], fl["fl_frac"]
    cols = []
    edges = np.linspace(0, np.pi, ANGLE_BINS + 1)
    ok = np.isfinite(fl["fl_angle"]) & (np.arange(3)[None, :] < k[:, None])
    h = np.stack([((a >= lo) & (a < hi + 1e-9 * (hi == np.pi)) & ok).sum(1) for lo, hi in zip(edges[:-1], edges[1:])], axis=1)
    cols += [h, ok.sum(1, keepdims=True)]
    for kk in (1, 2, 3):
        m = ((k == kk)[:, None] & ok)
        cols += [np.where(m, a, 0).sum(1, keepdims=True), m.sum(1, keepdims=True), (m & (a > np.pi / 2)).sum(1, keepdims=True)]
    for kk in (1, 2, 3):
        good = (k == kk) & np.isfinite(frac[:, :kk + 1]).all(1)
        f = np.where(good[:, None], frac[:, :kk + 1], 0)
        cols += [good[:, None].astype(float), f, f ** 2]
    both = (k >= 2) & np.isfinite(fl["fl_angle"][:, :2]).all(1)
    cols += [both[:, None], (both & (np.sign(fl["fl_angle"][:, 0]) == np.sign(fl["fl_angle"][:, 1])))[:, None]]
    M = np.zeros((len(pilot), sum(c.shape[1] for c in cols)))
    aggregate.add(M, cell, np.hstack(cols).astype(float))
    R = weighted(counts, M)
    with np.errstate(divide="ignore", invalid="ignore"):
        o = ANGLE_BINS + 1
        out = {"angle_edges_deg": np.degrees(edges).tolist(), "hist_all": twoway.quote(R[:, :ANGLE_BINS] / R[:, [ANGLE_BINS]]), "n_turn_points": int(R[0, ANGLE_BINS]),
               "turn_points_without_angle": int((np.arange(3)[None, :] < k[:, None])[k > 0].sum() - ok.sum()), "by_k": {}}
        for kk in (1, 2, 3):
            n, s, g = R[:, o + 3 * (kk - 1) + 1], R[:, o + 3 * (kk - 1)], R[:, o + 3 * (kk - 1) + 2]
            out["by_k"][kk] = {"n": int(n[0]), "mean_abs_angle_deg": twoway.quote(np.degrees(s / n)[:, None]), "share_above_90": twoway.quote((g / n)[:, None])}
        o += 9
        for kk in (1, 2, 3):
            n = R[:, [o]]
            mean, sq = R[:, o + 1:o + 2 + kk] / n, R[:, o + 2 + kk:o + 3 + 2 * kk] / n
            good = (k == kk) & np.isfinite(frac[:, :kk + 1]).all(1)
            out.setdefault("fractions", {})[kk] = {"flights": int(n[0, 0]), "mean": twoway.quote(mean), "std": twoway.quote(np.sqrt(sq - mean ** 2)),
                                                  "quantiles_05_25_50_75_95": np.quantile(frac[good][:, :kk + 1], [0.05, 0.25, 0.5, 0.75, 0.95], axis=0).tolist()}
            o += 2 + 2 * kk + 1
    out["same_sign_share_first_two"] = twoway.quote(R[:, [-1]] / R[:, [-2]])
    sample = fl["fl_angle"][ok]
    out["angle_sample_n"] = int(len(sample))
    return out, sample


def joint_fit(results, rows, w_of_L=False):
    """One fit of log C over the lags of all the classes (`results` of rm.fit_classes: _C draws, n_fit, u_m, median_L_m): per draw the
    parameters of C(u | L) = w e^(-u/l1) + (1 - w) e^(-u/l2), l1 = exp(a1) L^b1, l2 = exp(a2) L^b2 (L in km), w constant or exp(aw) L^bw;
    classes weigh equally (each residual over 1 / sqrt(its lags)). Returns the parameters (rows, p), the rss (rows,), the number of points
    and the names."""
    from scipy.optimize import least_squares
    data = []
    for k in results:
        n = k["n_fit"]
        with np.errstate(divide="ignore", invalid="ignore"):
            data.append((np.array(k["u_m"][:n]) / 1e3, np.log(np.where(k["_C"][:, :n] > 0, k["_C"][:, :n], np.nan)), k["median_L_m"] / 1e3))
    names = ("aw", "bw") if w_of_L else ("w",)
    names += ("a1", "b1", "a2", "b2")

    def model(x, u, L):
        w = min(np.exp(x[0]) * L ** x[1], 0.999) if w_of_L else x[0]
        i = 2 if w_of_L else 1
        return np.log(w * np.exp(-u / (np.exp(x[i]) * L ** x[i + 1])) + (1 - w) * np.exp(-u / (np.exp(x[i + 2]) * L ** x[i + 3])) + 1e-300)

    lo = [-8, -1] if w_of_L else [0.001]
    hi = [0, 1] if w_of_L else [0.999]
    lo, hi = lo + [-8, -1, -8, -1], hi + [8, 2, 8, 2]
    x0 = ([np.log(JOINT_START["w"]), 0.0] if w_of_L else [JOINT_START["w"]]) + [JOINT_START[k] for k in ("a1", "b1", "a2", "b2")]
    params, rss = np.full((rows, len(x0)), np.nan), np.full(rows, np.nan)
    for r in range(rows):
        def res(x):
            return np.concatenate([(model(x, u, L) - lc[r])[np.isfinite(lc[r])] / np.sqrt(len(u)) for u, lc, L in data])
        fit = least_squares(res, x0 if r == 0 else params[0], bounds=(lo, hi))
        params[r], rss[r] = fit.x, 2 * fit.cost
    npoints = sum(np.isfinite(lc[0]).sum() for _, lc, _ in data)
    return params, rss, int(npoints), names


def law_of(params, names):
    """The law dict of route_memory.law_curve from the parameters of joint_fit (rows, p): {w, l1, l2: (rows, 2)} of (a, b) with p = exp(a) L_km^b."""
    d = dict(zip(names, params.T))
    w = np.column_stack([d["aw"], d["bw"]]) if "aw" in d else np.column_stack([np.log(d["w"]), np.zeros(len(params))])
    return {"w": w, "l1": np.column_stack([d["a1"], d["b1"]]), "l2": np.column_stack([d["a2"], d["b2"]])}


def within_leg(files, takeoff, size=N_BOOT):
    """C(u | L) of the stretches between turn points by class, the joint law and its checks (see the module doc)."""
    meta = aggregate.read_meta(files)
    L, fid = read_L(files), meta["flight_id"]
    block, _ = aggregate.fill_blocks(meta, takeoff)
    cell, pilot, blk = aggregate.cells(meta, block)
    counts = twoway.counts(pilot, blk, np.random.default_rng(twoway.SEED), size)
    classes = rm.make_classes(L, fid)
    pooled, M, cols = rm.stream(files, cell, classes, L, load=load_segments)
    Rp, R = weighted(counts, pooled), weighted(counts, M)
    with np.errstate(divide="ignore", invalid="ignore"):
        cls = rm.fit_classes(R, cols, classes, L, fid)
        n = len(corr.KS)
        pool = Rp[:, 2 * n:3 * n] / Rp[:, 3 * n:]
        fits = {}
        for name, w_of_L in (("w_const", False), ("w_power", True)):
            params, rss, npts, names = joint_fit(cls, len(R), w_of_L)
            fits[name] = (params, rss, npts, names)
        pc, rc, npts, names = fits["w_const"]
        pw, rw, _, namesw = fits["w_power"]
        refused = abs(pw[0, 1]) > Z * np.nanstd(pw[1:, 1]) and aic(rw[0], npts, len(namesw)) < aic(rc[0], npts, len(names))  # the data refuse a constant w
        chosen = "w_power" if refused else "w_const"
        law_draws = law_of(pw, namesw) if refused else law_of(pc, names)
        mix = rm.law_mixture(corr.KS * H_M, L, classes[0]["lo"], law_draws, len(R))
        per_class = []
        for k in cls:
            m = k["n_fit"]
            u = np.array(k["u_m"][:m]) / 1e3
            lc = np.log(np.where(k["_C"][0, :m] > 0, k["_C"][0, :m], np.nan))
            pred = np.log(rm.law_curve(u, k["median_L_m"], {n_: law_draws[n_][0] for n_ in law_draws}))
            ks, lags = corr.KS[:len(k["u_m"])], np.array(k["u_m"])
            meas = rm.alpha_of(np.log10(k["_MSD"][:1]), lags)[0]
            pa = rm.predicted_alpha(lambda x, L0=k["median_L_m"]: rm.law_curve(x, L0, {n_: law_draws[n_][0] for n_ in law_draws}), ks, lags)
            per_class.append({"rms_log_C": float(np.sqrt(np.nanmean((pred - lc) ** 2))), "max_alpha_gap": float(np.nanmax(np.abs(pa - meas))),
                              "alpha_measured": meas.tolist(), "alpha_law": pa.tolist()})
    for k in cls:
        for key in ("_C", "_MSD", "_fit"):
            del k[key]
    u = corr.KS * H_M / 1e3
    win = (u >= LAGS_CHECK_KM[0]) & (u <= LAGS_CHECK_KM[1])
    gap = np.nanmax(np.abs(pool[:, win] - mix[:, win]), axis=1)
    res = {"counts": {"segments": int(len(L)), "flights": int(np.unique(fid).size)}, "classes": cls, "per_class": per_class,
           "joint": {"w_const": {**{n_: twoway.quote(pc[:, i:i + 1]) for i, n_ in enumerate(names)}, "rss": float(rc[0]), "aic": float(aic(rc[0], npts, len(names)))},
                     "w_power": {**{n_: twoway.quote(pw[:, i:i + 1]) for i, n_ in enumerate(namesw)}, "rss": float(rw[0]), "aic": float(aic(rw[0], npts, len(namesw)))},
                     "points": npts, "chosen": chosen, "point": {n_: law_draws[n_][0].tolist() for n_ in law_draws},
                     **{f"{n_}_draws": twoway.quote(law_draws[n_]) for n_ in law_draws}},
           "pooled": {"u_m": (corr.KS * H_M).tolist(), "C": twoway.quote(pool), "mixture_law": twoway.quote(mix),
                      "gap_5_30km": twoway.quote(gap[:, None]), "gap_5_30km_signed_mean": float(np.nanmean((mix - pool)[0, win]))}}
    return res, law_draws


def aic(rss, n, k):
    return rm.aic(rss, n, k)


def crw_angles(n, length_m, law, rng):
    """The tangent angles (n,) of a Gaussian-angle chain of n steps with the memory C(u | length) of the law (point estimate)."""
    if n < 3:
        return np.full(n, rng.uniform(0, 2 * np.pi))
    c = rm.law_curve(np.arange(n + 2) * H_M / 1e3, length_m, law)
    gamma = -2 * np.log(np.clip(c, C_MIN, 1.0))
    gamma[0] = 0.0
    lam, _ = asymptotic.increment_spectrum(gamma)
    return asymptotic.angle_paths(lam, rng, n)[0]


def sim_route(L, tps, law, angles, rng):
    """The tangents (n, 2) and points (n + 1, 2) of a route of length L cut at the arc lengths `tps` (3, NaN: none), each stretch a chain
    of crw_angles; the stretch after the turn point q starts at the direction of the previous one turned by angles[q] (signed, rad); no turn
    if `angles` is None."""
    n = int(L // H_M)
    slots = np.flatnonzero(~np.isnan(tps))
    cuts = np.round(tps[slots] / H_M).astype(int)
    used = (cuts > 0) & (cuts < n)
    edges = np.r_[0, cuts[used], n]
    turn = np.r_[0.0, [0.0 if angles is None else angles[q] for q in slots[used]]]
    theta, prev = np.empty(n), None
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        seg = crw_angles(b - a, (b - a) * H_M, law, rng)
        if prev is not None:
            seg = seg + prev + turn[i] - seg[0]
        theta[a:b], prev = seg, seg[-1]
    t = np.column_stack([np.cos(theta), np.sin(theta)])
    return t, np.vstack([np.zeros(2), H_M * np.cumsum(t, axis=0)])


def draw_angles(tp, flight_angles, allowed, rng, cache):
    """The signed turn angles (3,) of a real flight among `allowed` (indices) that has an angle at every turn point slot held by a piece
    (`tp`; all the flights if none of `allowed` has), with a random overall sign (the course keeps its handedness); None if the piece holds no turn point."""
    slots = tuple(np.flatnonzero(~np.isnan(tp)))
    if not slots:
        return None
    if slots not in cache:
        both = np.isfinite(flight_angles[:, list(slots)]).all(1)
        cache[slots] = allowed[both[allowed]] if both[allowed].any() else np.flatnonzero(both)
    return flight_angles[rng.choice(cache[slots])] * rng.choice([-1.0, 1.0])


def simulate(pieces_L, pieces_tp, classes, law, flight_angles, flight_total, seed=SIM_SEED):
    """Per class of `classes` ([{lo, hi}]): the per-route mean C at corr.KS and mean MSD/(pairs) of N_SIM routes drawn with replacement
    from the real pieces of the class (their length and turn point positions), the turns those of real flights (draw_angles; none if
    `flight_angles` is None). Returns [(c, msd, L, real pieces)] per class, c and msd (routes, lags)."""
    rng = np.random.default_rng(seed)
    out = []
    for k in classes:
        allowed, cache = np.flatnonzero((flight_total >= k["lo"]) & (flight_total < k["hi"])), {}
        pool = np.flatnonzero((pieces_L >= k["lo"]) & (pieces_L < k["hi"]))
        size = N_SIM[0] if k["lo"] < 50e3 else N_SIM[1] if k["lo"] < 150e3 else N_SIM[2]
        c, m, L = np.full((size, len(corr.KS)), np.nan), np.full((size, len(corr.KS)), np.nan), np.zeros(size)
        for i, j in enumerate(rng.choice(pool, size)):
            ang = None if flight_angles is None else draw_angles(pieces_tp[j], flight_angles, allowed, rng, cache)
            t, r = sim_route(pieces_L[j], pieces_tp[j], law, ang, rng)
            num, cnt = corr.direction_sums(t)
            msd, _ = corr.msd_sums(r)
            ok = cnt > 0
            c[i, ok], m[i, ok], L[i] = num[ok] / cnt[ok], msd[ok] / (cnt[ok] + 1), pieces_L[j]
        out.append((c, m, L, len(pool)))
    return out


def sim_stats(sims, data, u_max_m, rng_seed=SIM_SEED):
    """The comparison of the simulated routes with route_memory.json (`data`): per class the C(u) and alpha*(s) of the simulation and of the data
    over the lags of the class, the max and rms gaps, the minimum of C; and the pooled C(u) (classes weighted by the real counts) up to the
    lag `u_max_m`, the last that keeps MIN_FLIGHTS flights in the data."""
    rng = np.random.default_rng(rng_seed)
    out, n = {"classes": []}, len(corr.KS)
    pool_num, pool_den = np.zeros(n), np.zeros(n)
    for (c, m, L, count), k, a in zip(sims, data["classes"], data["alpha"]):
        nk = len(k["u_m"])
        cm, mm = np.nanmean(c[:, :nk], axis=0), np.nanmean(m[:, :nk], axis=0)
        draws = rng.integers(0, len(c), (N_BOOT, len(c)))
        cd = np.array([np.nanmean(c[d][:, :nk], axis=0) for d in draws])
        md = np.array([np.nanmean(m[d][:, :nk], axis=0) for d in draws])
        lags = np.array(k["u_m"])
        al = rm.alpha_of(np.log10(np.vstack([mm, md])), lags)
        cd_data, al_data = np.array(k["C"]["value"]), np.array(a["measured"]["value"])
        out["classes"].append({"lo": k["lo"], "hi": k["hi"], "routes": len(c), "u_m": k["u_m"],
                               "C_sim": {"value": cm.tolist(), "band": [(cm - Z * cd.std(0)).tolist(), (cm + Z * cd.std(0)).tolist()]},
                               "C_data": cd_data.tolist(), "alpha_sim": {"value": al[0].tolist(), "band": [(al[0] - Z * np.nanstd(al[1:], axis=0)).tolist(), (al[0] + Z * np.nanstd(al[1:], axis=0)).tolist()]},
                               "alpha_data": al_data.tolist(), "max_gap_C": float(np.abs(cm - cd_data).max()), "rms_gap_C": float(np.sqrt(np.mean((cm - cd_data) ** 2))),
                               "max_gap_alpha": float(np.nanmax(np.abs(al[0] - al_data))),
                               "min_C_sim": {"C": float(cm.min()), "u_m": float(lags[int(np.argmin(cm))])},
                               "min_C_data": {"C": float(cd_data.min()), "u_m": float(lags[int(np.argmin(cd_data))])}})
        w = count / len(c)
        ok = (L[:, None] >= corr.KS[None, :] * H_M / rm.SUPPORT) & np.isfinite(c)
        pool_num += w * np.where(ok, c, 0).sum(0)
        pool_den += w * ok.sum(0)
    data_pool = np.array(data["pooled"]["C_from_lowest_edge"]["value"])
    pool = np.where(pool_den > 0, pool_num / np.maximum(pool_den, 1e-12), np.nan)
    u = corr.KS * H_M / 1e3
    win = (u >= LAGS_CHECK_KM[0]) & (u <= LAGS_CHECK_KM[1])
    ok = np.isfinite(pool) & np.isfinite(data_pool) & (corr.KS * H_M <= u_max_m)
    pool, data_pool = np.where(corr.KS * H_M <= u_max_m, pool, np.nan), np.where(corr.KS * H_M <= u_max_m, data_pool, np.nan)
    out["pooled"] = {"u_m": (corr.KS * H_M).tolist(), "C_sim": pool.tolist(), "C_data": data_pool.tolist(), "max_gap": float(np.abs(pool - data_pool)[ok].max()),
                     "max_gap_5_30km": float(np.abs(pool - data_pool)[ok & win].max()), "min_C_sim": {"C": float(np.nanmin(pool)), "u_m": float(corr.KS[np.nanargmin(pool)] * H_M)},
                     "min_C_data": {"C": float(np.nanmin(data_pool)), "u_m": float(corr.KS[np.nanargmin(data_pool)] * H_M)}}
    return out


def read_takeoff():
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    return cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]


def save(out, update):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "route_types.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **update}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=CACHE / NAME)
    p.add_argument("--legs", type=Path, default=CACHE / LEGS)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--part", choices=("types", "legs", "sim", "plot"), required=True)
    args = p.parse_args()
    t0 = time.time()
    if args.part == "plot":
        figure(json.loads((args.out / "route_types.json").read_text()), args.out)
        return
    takeoff = read_takeoff()
    if args.part == "types":
        res = by_type(sorted(args.cache.glob("chunk_*.npz")), takeoff)
        res["types_min20"] = by_type(sorted(args.cache.glob("chunk_*.npz")), takeoff, min_flights=SMALL_MIN_FLIGHTS)["types"]
        update = res
    elif args.part == "legs":
        files = sorted(args.legs.glob("chunk_*.npz"))
        laws, _ = course_laws(files, takeoff)
        win, _ = within_leg(files, takeoff)
        update = {"course": laws, "legs": win}
    else:
        files = sorted(args.legs.glob("chunk_*.npz"))
        res = json.loads((args.out / "route_types.json").read_text())
        data = json.loads((args.out / "route_memory.json").read_text())
        fl = read_flights(files)
        law = {n_: np.array(v) for n_, v in res["legs"]["joint"]["point"].items()}
        u_max = json.loads((args.out / "autocorr.json").read_text())["route"]["tail"]["last_supported_m"]
        angles = fl["fl_angle"]
        classes = data["classes"]
        update = {"sim": {}}
        for name, an in (("turns", angles), ("no_turns", None)):
            sims = simulate(fl["pc_L"], fl["pc_tp"], classes, law, an, fl["fl_total"])
            update["sim"][name] = sim_stats(sims, data, u_max)
    update["seconds_" + args.part], update["peak_rss_mb_" + args.part] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    save(args.out, update)
    if args.part != "types":
        figure(json.loads((args.out / "route_types.json").read_text()), args.out)
    print(f"{args.part}: {time.time() - t0:.0f} s, peak {update['peak_rss_mb_' + args.part]:.0f} MB", flush=True)


def figure(res, out):
    """route_types.pdf: (a) C(u) of the class 50-100 km by declared type; (b) the minimum of C of each class against its median L, by type;
    (c) the law of |turn angle|; (d) the mean leg fractions by K; (e) C(u | L) within the stretches with the joint law; (f) the pooled C of the
    stretches against the mixture of the law; (g) the pooled C of the routes, data and simulation; (h) alpha*(s) per class, data and simulation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analyses.motion import figstyle as fs
    fs.apply()
    fig, axes = plt.subplots(2, 4, figsize=(fs.TEXT_WIDTH_IN * 2.0, 5.6), gridspec_kw=dict(wspace=0.45, hspace=0.5))
    col = dict(zip(TYPES, ("#009E73", "#0072B2", "#E69F00", "#D55E00")))
    ax = axes[0, 0]
    for t in TYPES:
        for k in res["types_min20"][t]:
            if k["lo"] == 50e3:
                u = np.array(k["u_m"]) / 1e3
                ax.fill_between(u, *k["C"]["band"], color=col[t], alpha=0.2, lw=0)
                ax.plot(u, k["C"]["value"], color=col[t], lw=1.0, label=f"{t} ({k['flights']} flights)")
    ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
    ax.set(xscale="log", xlabel="$u$ (km)", ylabel="$C(u)$, class 50 km and above", ylim=(-0.2, 1.0))
    ax.legend(frameon=False, fontsize=5.5, loc="lower left")
    ax = axes[0, 1]
    for t in TYPES:
        cls = [k for k in res["types"][t] if k["flights"] >= 100]
        L = np.array([k["median_L_m"] for k in cls]) / 1e3
        y = np.array([k["minimum"]["C"] for k in cls])
        lo, hi = np.array([k["minimum"]["band"] for k in cls]).T
        ax.errorbar(L, y, yerr=[y - lo, hi - y], color=col[t], fmt="o-", ms=3, lw=0.8, label=t)
    ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
    ax.set(xscale="log", xlabel="median $L$ of the class (km)", ylabel="minimum of $C(u)$ in the class")
    c = res.get("course")
    if c:
        ax = axes[0, 2]
        e = np.array(c["angle_edges_deg"])
        ax.bar(e[:-1], c["hist_all"]["value"], width=np.diff(e), align="edge", color="#555555", alpha=0.8)
        ax.set(xlabel=r"$|$turn angle$|$ at a turn point (deg)", ylabel="share of the turn points")
        ax = axes[0, 3]
        for kk, off in zip(("1", "2", "3"), (-0.2, 0.0, 0.2)):
            f = c["fractions"][kk]
            m = np.array(f["mean"]["value"])
            lo, hi = np.array(f["mean"]["band"])
            ax.errorbar(np.arange(len(m)) + off, m, yerr=[m - lo, hi - m], fmt="o", ms=3, lw=0.8, label=f"K = {kk} ({f['flights']})")
        ax.set(xlabel="leg (start to first turn point, ...)", ylabel="mean leg length over route length", xticks=range(4))
        ax.legend(frameon=False, fontsize=6)
    w = res.get("legs")
    if w:
        ax = axes[1, 0]
        cls = w["classes"]
        colors = plt.cm.viridis(np.linspace(0, 0.95, len(cls)))
        pt = {n_: np.array(v) for n_, v in w["joint"]["point"].items()}
        from analyses.motion.model import route_memory as rm
        for k, cc in zip(cls, colors):
            u = np.array(k["u_m"]) / 1e3
            ax.fill_between(u, *k["C"]["band"], color=cc, alpha=0.2, lw=0)
            ax.plot(u, k["C"]["value"], color=cc, lw=0.9, label=f"{k['lo'] / 1e3:g}-{'' if np.isinf(k['hi']) else format(k['hi'] / 1e3, 'g')} km")
            ax.plot(u[:k["n_fit"]], rm.law_curve(u[:k["n_fit"]], k["median_L_m"], pt), color="k", lw=0.6, ls="--")
        ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
        ax.set(xscale="log", xlabel="$u$ (km)", ylabel="$C(u)$ within the stretches", ylim=(-0.2, 1.02))
        ax.legend(frameon=False, fontsize=5, ncol=2, loc="lower left")
        ax = axes[1, 1]
        P = w["pooled"]
        u = np.array(P["u_m"]) / 1e3
        for key, cc, lab, ls in (("C", "#000000", "pooled, stretches", "-"), ("mixture_law", "#D55E00", "mixture, joint law", "--")):
            ax.fill_between(u, *P[key]["band"], color=cc, alpha=0.15, lw=0)
            ax.plot(u, P[key]["value"], color=cc, lw=0.9, ls=ls, label=lab)
        ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
        ax.set(xscale="log", xlabel="$u$ (km)", ylabel="$C(u)$, all stretches")
        ax.legend(frameon=False, fontsize=6, loc="lower left")
    sim = res.get("sim")
    if sim:
        ax = axes[1, 2]
        P = sim["turns"]["pooled"]
        u = np.array(P["u_m"]) / 1e3
        ax.plot(u, P["C_data"], color="k", lw=1.0, label="routes")
        ax.plot(u, P["C_sim"], color="#D55E00", lw=1.0, ls="--", label="simulation, turns")
        ax.plot(u, sim["no_turns"]["pooled"]["C_sim"], color="#0072B2", lw=0.9, ls=":", label="simulation, no turns")
        ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
        ax.set(xscale="log", xlabel="$u$ (km)", ylabel="$C(u)$, all routes")
        ax.legend(frameon=False, fontsize=6, loc="lower left")
        ax = axes[1, 3]
        cls = sim["turns"]["classes"]
        colors = plt.cm.viridis(np.linspace(0, 0.95, len(cls)))
        for k, k0, cc in zip(cls, sim["no_turns"]["classes"], colors):
            s_km = np.array(k["u_m"]) / 1e3
            ax.plot(s_km, k["alpha_data"], color=cc, lw=0.9)
            ax.plot(s_km, k["alpha_sim"]["value"], color=cc, lw=0.8, ls="--")
            ax.plot(s_km, k0["alpha_sim"]["value"], color=cc, lw=0.8, ls=":")
        ax.plot([], [], "k-", lw=0.9, label="routes")
        ax.plot([], [], "k--", lw=0.8, label="simulation, turns")
        ax.plot([], [], "k:", lw=0.8, label="simulation, no turns")
        ax.set(xscale="log", xlabel="$s$ (km)", ylabel=r"$\alpha^*(s)$ of the route", ylim=(0.5, 1.02))
        ax.legend(frameon=False, fontsize=6, loc="lower left")
    for a, c_ in zip(axes.ravel(), "abcdefgh"):
        fs.letter(a, c_)
    fig.savefig(out / "route_types.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
