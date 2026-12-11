"""Feasibility gate of the two new group labels of groups v2 (story/groups/groups_v2_plan.md, step 1a). COUNTS ONLY: no outcome (speed, alpha, search time, climb rate) is computed or looked at.

A. Leader and follower on the glide. Candidates: the pair intervals of the contact table BEFORE the duration rule (`intervals_raw.parquet` of the identification run, as v6_past.py reads it),
   of two paragliders of the same relief (profile_80 of populations.parquet: lowland LL, low mountains LM, high mountains HM), both with a glide in the phase table of the paper (dep3km).
   Windows: t on the 5-min grid of UTC seconds, past window [t - D, t] with D = 10 min, entirely inside one pair interval.
   Delayed directional correlation (Nagy et al. 2010): C(delta) = mean over the common fixes of u_a(s) . u_b(s + delta), u the unit horizontal velocity of the smoothed track, delta from -60 to +60 s.
   Common clock: 2 s (UTC seconds that are even; u interpolated linearly between fixes at most 5 s apart of the same segment; flights with a native logger of 1 or 2 s are exact, coarser ones are
   interpolated: `dt_ok` marks the pairs with both loggers <= 2 s, the primary reading of the gate). Glide fixes only (glide = `transition` run of the HMM refit, phases.parquet): a common fix is a
   sample s where a glides and a sample s + delta where b glides; a lag with fewer than MIN_COMMON common fixes (2 min) is not used.
   Clear leader-follower window: peak C(delta*) >= 0.8 at |delta*| >= 6 s (the peak is the maximum over all lags, so a peak at |delta| < 6 s makes the window not clear). delta* > 0: b copies the
   heading of a later, a is the leader. Sanity: in a clear window the follower should be behind the leader along the leader's heading (mean of (p_f - p_l) . u_l over the glide fixes both fly < 0).
B. Occupied thermal (local enhancement). The motion thermal-reuse analysis (paper/thermal_reuse.py) has no list of hotspots (it compares a return climb with other climbs in a corridor), so the
   hotspots are rebuilt here: per terrain, climb phases (HMM `climb` runs after the departure) are reduced to their centre (mean position of the fixes of the run); a greedy leader clustering with
   radius R = 300 m (densest centre first, a hotspot takes all unassigned centres within R and its centre is their mean); a hotspot is kept if it has at least MIN_CLIMBS climbs on at least MIN_DAYS days.
   Arrival: a pilot entering the 300 m disc of a hotspot (track sampled every 5 s; first point inside after a point outside; re-entries within 120 s of the last point inside are the same visit), not in a
   climb phase at entry. Occupied: another pilot (other flight and other pilot) was in a climb phase inside the disc at a track point of [t - 5 min, t); empty: no other pilot had any track point inside
   the disc in [t - 5 min, t); the rest (someone flew through, nobody climbed) is `mixed` and left out. Matched set: a hotspot x day with at least one occupied and one empty arrival.

Steps (each writes to CACHE or OUT, resumable; every python command goes through common/memguard.sh):
    prep      flight table, phases, contact intervals and the spans of fixes needed per flight
    pass1     one streaming pass over the viewer fixes (1362 row groups): 5 s tracks, climb centres and the 2 s unit velocities of the contact spans
    a, hot, b the counts of A; the hotspots; the counts of B           report: the tables and the verdicts (out/v2_gate/v2_gate.json)

    common/memguard.sh 3 uv run python -m analyses.motion.group.v2_gate prep
    common/memguard.sh 3 uv run python -m analyses.motion.group.v2_gate pass1 --workers 3
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

IDENT = Path("/Volumes/SSD_DISANTE/xc-lab/group-identification/runs/d120_eh500_ez300_th45_g120_q0.1")
POP = Path("/Volumes/SSD_DATA/xc-lab/populations/hammond200_purity/populations.parquet")
PHASES = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80/durations/refit_declared_dt5_relief80_dep3km_glide1/phases.parquet")
VIEWER = Path("/Volumes/SSD_DATA/xc-viewer-data/paragliders/derived")
CACHE = Path("/Volumes/SSD_DATA/xc-lab/groups_v2_gate")
MAIN = Path("/Users/matteodisante/local_master_thesis/xc-lab")
OUT = Path(os.environ.get("V2_GATE_OUT", MAIN / "analyses/motion/group/out/v2_gate"))

TERRAINS = {"lowland": "LL", "low mountains": "LM", "high mountains": "HM"}
TERR_CODE = {"LL": 0, "LM": 1, "HM": 2}
D_S = 600  # s, the past window
STEP_S = 300  # s, the 5-min grid of t
CLOCK_S = 2  # s, the common clock
LAG_S = 60  # s, delta from -LAG_S to +LAG_S
C_MIN = 0.8
DELTA_MIN_S = 6
MIN_COMMON = 60  # common fixes (2 min on the 2 s clock) needed at a lag
H_MAX_S = 5.0  # s, fixes further apart than this are not bridged
MIN_SPEED = 1.0  # m/s, below it the heading is undefined
MIN_INTERVAL_S = D_S
R_M = 300.0
PRE_S = 300.0
TRACK_S = 5.0
REVISIT_S = 120.0
MIN_CLIMBS, MIN_DAYS = 10, 3
GO_A, GO_B = 300, 1000
SHARP_GAIN = 0.05  # diagnostic only (not part of the gate): C(delta*) - C(0)


# --- A: delayed directional correlation on a common clock ------------------------------------------------------------------------------------

def lag_products(ua, ub, max_lag):
    """P[i, k] = ua[k] . ub[k + l] with l = i - max_lag, NaN where either sample is missing or outside the arrays. ua, ub: (K, 2) unit vectors, NaN where not usable."""
    n = len(ua)
    out = np.full((2 * max_lag + 1, n), np.nan)
    for i, lag in enumerate(range(-max_lag, max_lag + 1)):
        if lag >= 0:
            out[i, : n - lag] = (ua[: n - lag] * ub[lag:]).sum(axis=1)
        else:
            out[i, -lag:] = (ua[-lag:] * ub[: n + lag]).sum(axis=1)
    return out


def window_corr(prod, k0, k1):
    """(C, n) over the lags of the products of the samples k0..k1-1: mean and count of the finite products. prod: (L, K)."""
    ok = np.isfinite(prod)
    s = np.concatenate([np.zeros((prod.shape[0], 1)), np.cumsum(np.where(ok, prod, 0.0), axis=1)], axis=1)
    c = np.concatenate([np.zeros((prod.shape[0], 1)), np.cumsum(ok, axis=1)], axis=1)
    n = c[:, k1] - c[:, k0]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n >= MIN_COMMON, (s[:, k1] - s[:, k0]) / np.maximum(n, 1), np.nan)
    return mean, n


def peak(mean, max_lag, clock_s=CLOCK_S):
    """(delta*, C*) in s: the lag of the largest C (NaN, NaN if no lag has enough common fixes)."""
    if not np.isfinite(mean).any():
        return np.nan, np.nan
    i = int(np.nanargmax(mean))
    return float((i - max_lag) * clock_s), float(mean[i])


def is_clear(delta, c):
    return bool(np.isfinite(c) and c >= C_MIN and abs(delta) >= DELTA_MIN_S)


def interval_windows(ua, ub, k_first, on, off):
    """The windows of one pair interval [on, off] (UTC s). ua, ub: unit vectors on the 2 s clock from the sample k_first (= UTC // 2), shape (K, 2), NaN where not a usable glide fix.
    Returns a list of dicts: t, delta, c, n0 (common fixes at lag 0), clear, k0, k1 (local sample range of the window)."""
    max_lag = LAG_S // CLOCK_S
    prod = lag_products(ua, ub, max_lag)
    t_first = int(np.ceil((on + D_S) / STEP_S)) * STEP_S
    rows = []
    for t in range(t_first, int(off) + 1, STEP_S):
        k0, k1 = (t - D_S) // CLOCK_S - k_first, t // CLOCK_S - k_first
        if k0 < 0 or k1 > ua.shape[0]:
            continue
        mean, n = window_corr(prod[:, k0:k1], 0, k1 - k0)
        delta, c = peak(mean, max_lag)
        fin = mean[np.isfinite(mean)]
        rows.append({"t": t, "delta": delta, "c": c, "c0": float(mean[max_lag]), "cmin": float(fin.min()) if len(fin) else np.nan, "n0": int(n[max_lag]), "clear": is_clear(delta, c), "k0": k0, "k1": k1})
    return rows


def follower_behind(pa, pb, ua, ub, delta, k0, k1):
    """Mean over the samples k0..k1-1 where both fly a glide of (p_follower - p_leader) . u_leader (m); negative = follower behind. delta > 0: a leads."""
    lead_p, fol_p, lead_u = (pa, pb, ua) if delta > 0 else (pb, pa, ub)
    both = np.isfinite(ua[k0:k1, 0]) & np.isfinite(ub[k0:k1, 0])
    if not both.any():
        return np.nan
    d = fol_p[k0:k1][both] - lead_p[k0:k1][both]
    return float((d * lead_u[k0:k1][both]).sum(axis=1).mean())


# --- B: occupied or empty arrivals --------------------------------------------------------------------------------------------------------------

OCC, EMPTY, MIXED = 1, 0, -1


def occupancy(t, flight, pilot, climb, a_t, a_flight, a_pilot, pre=PRE_S):
    """Occupied (1), empty (0) or mixed (-1) of each arrival (a_t, a_flight, a_pilot) from the track points inside the disc of ONE hotspot and day (t, flight, pilot, climb, any order).
    The window is [t_arrival - pre, t_arrival); points of the arrival's own flight or pilot do not count."""
    o = np.argsort(t, kind="stable")
    t, flight, pilot, climb = t[o], flight[o], pilot[o], climb[o]
    out = np.full(len(a_t), MIXED, np.int8)
    for i in range(len(a_t)):
        lo, hi = np.searchsorted(t, a_t[i] - pre, side="left"), np.searchsorted(t, a_t[i], side="left")
        other = (flight[lo:hi] != a_flight[i]) & (pilot[lo:hi] != a_pilot[i])
        if not other.any():
            out[i] = EMPTY
        elif (climb[lo:hi] & other).any():
            out[i] = OCC
    return out


def arrivals(t, flight, climb, tl=REVISIT_S, gap=2 * TRACK_S + 1):
    """Entries into a disc of ONE hotspot: boolean mask of the points (sorted by flight and time, `t`, `flight`, `climb` the points INSIDE the disc, and `prev_out` implied by the callers)
    that start a visit: the first point of a flight, or a point more than `tl` s after the previous point of the same flight. Entries in a climb are not arrivals."""
    new = np.r_[True, (flight[1:] != flight[:-1]) | (t[1:] - t[:-1] > tl)]
    return new & ~climb


def leader_clusters(x, y, radius=R_M):
    """Greedy leader clustering of the points: densest point first, a cluster takes the unassigned points within `radius`; centre = their mean. Returns (labels, centres)."""
    from scipy.spatial import cKDTree

    tree = cKDTree(np.c_[x, y])
    count = tree.query_ball_point(np.c_[x, y], radius, return_length=True)
    labels = np.full(len(x), -1, np.int64)
    centres = []
    for i in np.argsort(-count, kind="stable"):
        if labels[i] >= 0:
            continue
        near = np.asarray(tree.query_ball_point([x[i], y[i]], radius))
        near = near[labels[near] < 0]
        labels[near] = len(centres)
        centres.append((x[near].mean(), y[near].mean()))
    return labels, np.array(centres)


# --- the data: prep -----------------------------------------------------------------------------------------------------------------------------

def load_flights():
    """Flight table of the identification run joined with relief, pilot code, Lambert-93 frame; only paragliders with a glide in the phase table."""
    from common.lambert import lambert93

    fl = pd.read_parquet(IDENT / "flights.parquet", columns=["flight", "discipline", "flight_id", "utc0", "dt_native", "date"])
    fl = fl[fl["discipline"] == "para"].astype({"flight_id": np.int64}).rename(columns={"flight": "fidx"})
    pop = pd.read_parquet(POP, columns=["flight_id", "profile_80"])
    fl = fl.merge(pop, on="flight_id", how="inner")
    fl["terr"] = fl["profile_80"].map(lambda s: TERR_CODE.get(TERRAINS.get(s, ""), -1)).astype(np.int8)
    fl = fl[fl["terr"] >= 0]
    meta = pd.read_parquet(VIEWER / "flights_meta.parquet", columns=["flight_id", "lat0", "lon0"]).astype({"flight_id": np.int64})
    fl = fl.merge(meta, on="flight_id", how="inner")
    fl["x0"], fl["y0"] = lambert93(fl["lat0"].to_numpy(), fl["lon0"].to_numpy())
    ph = pd.read_parquet(PHASES, columns=["flight_id", "kind", "duration", "t_start", "pilot"])
    ph["flight_id"] = ph["flight_id"].astype(np.int64)
    pilot = ph.groupby("flight_id")["pilot"].first()
    fl["pilot"] = fl["flight_id"].map(pilot)
    fl = fl[fl["pilot"].notna()].astype({"pilot": np.int64})
    return fl.sort_values("flight_id").reset_index(drop=True), ph


def prep():
    CACHE.mkdir(parents=True, exist_ok=True)
    fl, ph = load_flights()
    keep = set(fl["flight_id"])
    ph = ph[ph["flight_id"].isin(keep)].astype({"duration": np.float64})
    ph["kind"] = ph["kind"].astype(str)
    out = {}
    for kind in ("glide", "climb"):
        d = ph[ph["kind"] == kind].sort_values(["flight_id", "t_start"])
        out[f"{kind}_f"], out[f"{kind}_t0"] = d["flight_id"].to_numpy(), d["t_start"].to_numpy()
        out[f"{kind}_t1"] = d["t_start"].to_numpy() + d["duration"].to_numpy()
    span = ph.groupby("flight_id").agg(t0=("t_start", "min"), t1=("t_start", "max"), dur=("duration", "last"))
    out["span_f"], out["span_t0"] = span.index.to_numpy(), span["t0"].to_numpy()
    out["span_t1"] = span["t1"].to_numpy() + span["dur"].to_numpy()
    # contact intervals (before the duration rule) of two paragliders of the same relief, with a glide each
    iv = pd.read_parquet(IDENT / "intervals_raw.parquet", columns=["a", "b", "t_on", "t_off", "date"])
    f = fl.set_index("fidx")
    glf = set(out["glide_f"])
    for c in "ab":
        iv["f" + c] = f["flight_id"].reindex(iv[c]).to_numpy()
        iv["t" + c] = f["terr"].reindex(iv[c]).to_numpy()
        iv["d" + c] = f["dt_native"].reindex(iv[c]).to_numpy()
    iv = iv[iv["fa"].notna() & iv["fb"].notna()]
    iv = iv[(iv["ta"] == iv["tb"]) & iv["fa"].astype(np.int64).isin(glf) & iv["fb"].astype(np.int64).isin(glf)]
    iv = iv.astype({"fa": np.int64, "fb": np.int64, "ta": np.int8})
    iv["dur"] = iv["t_off"] - iv["t_on"]
    iv = iv.rename(columns={"ta": "terr"}).drop(columns=["tb", "a", "b"]).reset_index(drop=True)
    iv["dt_ok"] = (iv["da"] <= 2) & (iv["db"] <= 2)
    iv.to_parquet(CACHE / "intervals.parquet")
    long = iv[iv["dur"] >= MIN_INTERVAL_S]
    # spans of fixes per flight (flight clock), merged, with the margin of the lags
    utc0 = fl.set_index("flight_id")["utc0"]
    rows = []
    for c in ("fa", "fb"):
        rows.append(pd.DataFrame({"f": long[c].to_numpy(), "s0": long["t_on"].to_numpy() - LAG_S - utc0.reindex(long[c]).to_numpy(), "s1": long["t_off"].to_numpy() + LAG_S - utc0.reindex(long[c]).to_numpy()}))
    sp = pd.concat(rows).sort_values(["f", "s0"])
    new = (sp["f"] != sp["f"].shift()) | (sp["s0"] > sp.groupby("f")["s1"].cummax().shift())
    sp["grp"] = new.cumsum()
    sp = sp.groupby("grp").agg(f=("f", "first"), s0=("s0", "min"), s1=("s1", "max"))
    out["sp_f"], out["sp_s0"], out["sp_s1"] = sp["f"].to_numpy(), sp["s0"].to_numpy(), sp["s1"].to_numpy()
    np.savez(CACHE / "prep.npz", **out)
    fl.to_parquet(CACHE / "flights.parquet")
    print(f"prep: {len(fl)} flights, {len(iv)} intervals ({len(long)} of at least {MIN_INTERVAL_S} s), {len(sp)} spans of {sp['f'].nunique()} flights")


# --- pass 1 ---------------------------------------------------------------------------------------------------------------------------------------

_S = {}


def _init():
    fl = pd.read_parquet(CACHE / "flights.parquet")
    _S["row"] = {int(f): i for i, f in enumerate(fl["flight_id"])}
    for k in ("utc0", "x0", "y0"):
        _S[k] = fl[k].to_numpy(float)
    z = np.load(CACHE / "prep.npz")
    _S["z"] = {k: z[k] for k in z.files}


def _slice(arr, f):
    return np.searchsorted(arr, f, "left"), np.searchsorted(arr, f, "right")


def one_flight(f, row, seg, t, E, N, vE, vN):
    """Per flight: (track5, climbs, a_samples) from the fixes of the flight (sorted by time)."""
    z = _S["z"]
    x, y = _S["x0"][row] + E, _S["y0"][row] + N
    utc0 = _S["utc0"][row]
    lo, hi = _slice(z["span_f"], f)
    if hi == lo:
        return None
    t_lo, t_hi = z["span_t0"][lo], z["span_t1"][lo]
    c0, c1 = _slice(z["climb_f"], f)
    cs0, cs1 = z["climb_t0"][c0:c1], z["climb_t1"][c0:c1]
    g0, g1 = _slice(z["glide_f"], f)
    gs0, gs1 = z["glide_t0"][g0:g1], z["glide_t1"][g0:g1]
    # track every TRACK_S s inside the phase span: the first fix of each 5 s bin
    ok = (t >= t_lo) & (t < t_hi)
    b = np.floor(t / TRACK_S)
    first = np.r_[True, b[1:] != b[:-1]] & ok
    tt = t[first]
    j = np.searchsorted(cs0, tt, side="right") - 1
    climbing = (j >= 0) & (tt < cs1[np.maximum(j, 0)]) if len(cs0) else np.zeros(len(tt), bool)
    track = (tt.astype(np.float32), x[first].astype(np.float32), y[first].astype(np.float32), climbing)
    # climb centres: mean position of the fixes of each climb run
    if len(cs0):
        i0, i1 = np.searchsorted(t, cs0, "left"), np.searchsorted(t, cs1, "left")
        good = i1 > i0
        cx, cy = np.r_[0.0, np.cumsum(x)], np.r_[0.0, np.cumsum(y)]
        n = np.maximum(i1 - i0, 1)
        clim = (np.full(good.sum(), f, np.int64), cs0[good].astype(np.float32), cs1[good].astype(np.float32), ((cx[i1] - cx[i0]) / n)[good].astype(np.float32), ((cy[i1] - cy[i0]) / n)[good].astype(np.float32))
    else:
        clim = None
    return track, clim


def a_samples(f, row, seg, t, x, y, vE, vN):
    """2 s samples (UTC // 2, unit velocity, position) of the contact spans of the flight where the fixes allow it and the flight glides."""
    z = _S["z"]
    lo, hi = _slice(z["sp_f"], f)
    if hi == lo:
        return None
    utc0 = _S["utc0"][row]
    ks = [np.arange(int(np.ceil((utc0 + s0) / CLOCK_S)), int(np.floor((utc0 + s1) / CLOCK_S)) + 1) for s0, s1 in zip(z["sp_s0"][lo:hi], z["sp_s1"][lo:hi])]
    k = np.unique(np.concatenate(ks))
    tg = k * CLOCK_S - utc0
    inside = (tg >= t[0]) & (tg <= t[-1])
    k, tg = k[inside], tg[inside]
    if not len(k):
        return None
    g0, g1 = _slice(z["glide_f"], f)
    gs0, gs1 = z["glide_t0"][g0:g1], z["glide_t1"][g0:g1]
    if not len(gs0):
        return None
    j = np.searchsorted(gs0, tg, side="right") - 1
    glide = (j >= 0) & (tg < gs1[np.maximum(j, 0)])
    k, tg = k[glide], tg[glide]
    if not len(k):
        return None
    sp = np.hypot(vE, vN)
    uE, uN = np.where(sp >= MIN_SPEED, vE / np.maximum(sp, 1e-9), np.nan), np.where(sp >= MIN_SPEED, vN / np.maximum(sp, 1e-9), np.nan)
    i = np.clip(np.searchsorted(t, tg, side="left"), 1, len(t) - 1)
    near_gap = (t[i] - t[i - 1] <= H_MAX_S) & (seg[i] == seg[i - 1])
    ue, un = np.interp(tg, t, uE), np.interp(tg, t, uN)
    nrm = np.hypot(ue, un)
    good = near_gap & np.isfinite(nrm) & (nrm > 0.3)
    k, ue, un, nrm, tg = k[good], ue[good], un[good], nrm[good], tg[good]
    if not len(k):
        return None
    return k.astype(np.int32), np.c_[ue / nrm, un / nrm].astype(np.float16), np.interp(tg, t, x).astype(np.float32), np.interp(tg, t, y).astype(np.float32)


def pass1_group(g):
    import pyarrow.parquet as pq

    path = CACHE / "pass1" / f"g{g:04d}.npz"
    if path.exists():
        return g, 0
    d = pq.ParquetFile(VIEWER / "fixes.parquet").read_row_group(g, columns=["flight_id", "segment_id", "t", "E", "N", "v_E", "v_N"]).to_pandas()
    fid = d["flight_id"].astype(np.int64).to_numpy()
    seg, t = d["segment_id"].to_numpy(), d["t"].to_numpy(float)
    E, N, vE, vN = (d[c].to_numpy(float) for c in ("E", "N", "v_E", "v_N"))
    cuts = np.r_[0, np.flatnonzero(fid[1:] != fid[:-1]) + 1, len(fid)]
    tr_f, tr_n, tr = [], [], [[], [], [], []]
    cl = [[], [], [], [], []]
    as_f, as_n, a = [], [], [[], [], [], []]
    n_fl = 0
    for a0, a1 in zip(cuts[:-1], cuts[1:]):
        f = int(fid[a0])
        row = _S["row"].get(f)
        if row is None:
            continue
        sl = slice(a0, a1)
        res = one_flight(f, row, seg[sl], t[sl], E[sl], N[sl], vE[sl], vN[sl])
        if res is None:
            continue
        n_fl += 1
        track, clim = res
        tr_f.append(f)
        tr_n.append(len(track[0]))
        for lst, arr in zip(tr, track):
            lst.append(arr)
        if clim is not None:
            for lst, arr in zip(cl, clim):
                lst.append(arr)
        x, y = _S["x0"][row] + E[sl], _S["y0"][row] + N[sl]
        s = a_samples(f, row, seg[sl], t[sl], x, y, vE[sl], vN[sl])
        if s is not None:
            as_f.append(f)
            as_n.append(len(s[0]))
            for lst, arr in zip(a, s):
                lst.append(arr)

    def cat(lst, dt, shape=None):
        return np.concatenate(lst) if lst else np.zeros((0,) + (shape or ()), dt)

    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, tr_f=np.array(tr_f, np.int64), tr_n=np.array(tr_n, np.int64), tr_t=cat(tr[0], np.float32), tr_x=cat(tr[1], np.float32), tr_y=cat(tr[2], np.float32), tr_c=cat(tr[3], bool),
             cl_f=cat(cl[0], np.int64), cl_t0=cat(cl[1], np.float32), cl_t1=cat(cl[2], np.float32), cl_x=cat(cl[3], np.float32), cl_y=cat(cl[4], np.float32),
             as_f=np.array(as_f, np.int64), as_n=np.array(as_n, np.int64), as_k=cat(a[0], np.int32), as_u=cat(a[1], np.float16, (2,)), as_x=cat(a[2], np.float32), as_y=cat(a[3], np.float32))
    tmp.rename(path)
    return g, n_fl


def pass1(workers, groups=None, limit=None):
    import pyarrow.parquet as pq

    (CACHE / "pass1").mkdir(parents=True, exist_ok=True)
    n = pq.ParquetFile(VIEWER / "fixes.parquet").metadata.num_row_groups
    todo = list(groups) if groups is not None else list(range(n))
    if limit:
        todo = todo[:limit]
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        for g, nf in ex.map(pass1_group, todo, chunksize=1):
            done += 1
            if done % 50 == 0 or done == len(todo):
                print(f"pass1 {done}/{len(todo)} row groups, {time.time() - t0:.0f} s", flush=True)


# --- stores ---------------------------------------------------------------------------------------------------------------------------------------

def read_store(prefix, wanted):
    """The per-flight arrays of the pass-1 chunks for the flights in `wanted` (set): {flight: dict of arrays}. Pieces of a flight cut by a row group are joined."""
    out = {}
    names = {"tr": ("t", "x", "y", "c"), "as": ("k", "u", "x", "y")}[prefix]
    for f in sorted((CACHE / "pass1").glob("g*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        ids, cnt = z[f"{prefix}_f"], z[f"{prefix}_n"]
        if not len(ids):
            continue
        sel = np.flatnonzero(np.fromiter((int(i) in wanted for i in ids), bool, len(ids)))
        if not len(sel):
            continue
        off = np.r_[0, np.cumsum(cnt)]
        cols = {n: z[f"{prefix}_{n}"] for n in names}
        for i in sel:
            piece = {n: cols[n][off[i]:off[i + 1]] for n in names}
            fid = int(ids[i])
            if fid in out:
                out[fid] = {n: np.concatenate([out[fid][n], piece[n]]) for n in names}
            else:
                out[fid] = piece
    return out


def date_batches(dates, n):
    d = sorted(set(dates))
    return [set(d[i::n]) for i in range(n)]


# --- A: the counts -------------------------------------------------------------------------------------------------------------------------------

def run_a(n_batches=8, limit=None):
    OUT.mkdir(parents=True, exist_ok=True)
    iv = pd.read_parquet(CACHE / "intervals.parquet")
    fl = pd.read_parquet(CACHE / "flights.parquet").set_index("flight_id")
    long = iv[iv["dur"] >= MIN_INTERVAL_S].reset_index(drop=True)
    rows = []
    t0 = time.time()
    for bi, dates in enumerate(date_batches(long["date"], n_batches)):
        sub = long[long["date"].isin(dates)]
        store = read_store("as", set(sub["fa"]) | set(sub["fb"]))
        for r in sub.itertuples():
            sa, sb = store.get(r.fa), store.get(r.fb)
            if sa is None or sb is None:
                continue
            kf = (int(r.t_on) - LAG_S) // CLOCK_S
            kl = (int(r.t_off) + LAG_S) // CLOCK_S + 1
            K = kl - kf
            ua, ub = (np.full((K, 2), np.nan) for _ in range(2))
            pa, pb = (np.full((K, 2), np.nan) for _ in range(2))
            for s, u, p in ((sa, ua, pa), (sb, ub, pb)):
                order = np.argsort(s["k"], kind="stable")
                k = s["k"][order].astype(np.int64) - kf
                m = (k >= 0) & (k < K)
                u[k[m]] = s["u"][order][m].astype(float)
                p[k[m]] = np.c_[s["x"][order][m], s["y"][order][m]]
            for w in interval_windows(ua, ub, kf, r.t_on, r.t_off):
                if not np.isfinite(w["c"]) and w["n0"] == 0:
                    pass
                k0, k1 = w["k0"], w["k1"]
                both = np.isfinite(ua[k0:k1, 0]) & np.isfinite(ub[k0:k1, 0])
                beh = follower_behind(pa, pb, ua, ub, w["delta"], k0, k1) if w["clear"] else np.nan
                dist = float(np.nanmedian(np.hypot(*(pa[k0:k1][both] - pb[k0:k1][both]).T))) if both.any() else np.nan
                rows.append((r.fa, r.fb, r.terr, bool(r.dt_ok), w["t"], w["delta"], w["c"], w["c0"], w["cmin"], w["n0"], w["clear"], beh, dist, 2 * int(both.sum())))
        print(f"a: batch {bi + 1}/{n_batches}, {len(rows)} windows, {time.time() - t0:.0f} s", flush=True)
        if limit and bi + 1 >= limit:
            break
    w = pd.DataFrame(rows, columns=["fa", "fb", "terr", "dt_ok", "t", "delta", "c", "c0", "cmin", "n0", "clear", "behind_m", "dist_m", "glide_s0"])
    w.to_parquet(OUT / "a_windows.parquet")
    return w


def summarize_a(w, iv):
    out = {}
    long = iv[iv["dur"] >= MIN_INTERVAL_S]
    for name, code in TERR_CODE.items():
        for variant in ("all", "dt_le2"):
            ivt = iv[iv["terr"] == code]
            lt = long[long["terr"] == code]
            wt = w[w["terr"] == code]
            if variant == "dt_le2":
                ivt, lt, wt = ivt[ivt["dt_ok"]], lt[lt["dt_ok"]], wt[wt["dt_ok"]]
            fin = wt[np.isfinite(wt["c"])]
            cl = wt[wt["clear"]]
            sharp = cl[(cl["c"] - cl["c0"] >= SHARP_GAIN)]  # diagnostic: the delayed copy beats the synchronous one by SHARP_GAIN, so the lag is identified
            pair = lambda d, a, b: len(set(zip(d[a], d[b])))
            beh = cl["behind_m"].dropna()
            out[f"{name}/{variant}"] = {
                "contact_pairs_all_intervals": pair(ivt, "fa", "fb"), "intervals_all": len(ivt), "contact_pairs_ge10min": pair(lt, "fa", "fb"), "intervals_ge10min": len(lt),
                "pair_windows": len(wt), "windows_with_corr": len(fin), "clear_windows": len(cl), "pairs_with_clear": pair(cl, "fa", "fb"),
                "clear_glide_hours": float(cl["glide_s0"].sum() / 3600) / 2,  # windows overlap by half (5 min step, 10 min window): halved = distinct time
                "clear_glide_hours_window_sum": float(cl["glide_s0"].sum() / 3600),
                "follower_behind_share": float((beh < 0).mean()) if len(beh) else None, "n_behind_checked": int(len(beh)),
                "median_dist_m": float(wt["dist_m"].median()) if len(wt) else None,
                "clear_share_of_windows_with_corr": float(len(cl) / max(len(fin), 1)),
                "sharp_windows": len(sharp), "sharp_pairs": pair(sharp, "fa", "fb"), "sharp_follower_behind_share": float((sharp["behind_m"].dropna() < 0).mean()) if len(sharp) else None,
                "clear_median_abs_delta_s": float(cl["delta"].abs().median()) if len(cl) else None, "clear_median_c0": float(cl["c0"].median()) if len(cl) else None,
                "clear_share_with_c0_ge_0.8": float((cl["c0"] >= C_MIN).mean()) if len(cl) else None,
            }
    return out


# --- B ---------------------------------------------------------------------------------------------------------------------------------------------

def climbs_table():
    parts = []
    for f in sorted((CACHE / "pass1").glob("g*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        parts.append(pd.DataFrame({k: z[f"cl_{k}"] for k in ("f", "t0", "t1", "x", "y")}))
    c = pd.concat(parts, ignore_index=True)
    fl = pd.read_parquet(CACHE / "flights.parquet").set_index("flight_id")
    c["terr"] = fl["terr"].reindex(c["f"]).to_numpy()
    c["utc"] = fl["utc0"].reindex(c["f"]).to_numpy() + c["t0"].to_numpy(float)
    c["day"] = (c["utc"] // 86400).astype(np.int64)
    return c


def run_hot():
    OUT.mkdir(parents=True, exist_ok=True)
    c = climbs_table()
    hs = []
    for name, code in TERR_CODE.items():
        d = c[c["terr"] == code]
        x, y = d["x"].to_numpy(float), d["y"].to_numpy(float)
        lab, cen = leader_clusters(x, y)
        g = pd.DataFrame({"lab": lab, "day": d["day"].to_numpy()}).groupby("lab").agg(n=("day", "size"), days=("day", "nunique"))
        g["x"], g["y"] = cen[g.index, 0], cen[g.index, 1]
        keep = g[(g["n"] >= MIN_CLIMBS) & (g["days"] >= MIN_DAYS)].copy()
        keep["terr"] = code
        hs.append(keep.reset_index(drop=True))
        print(f"hot {name}: {len(d)} climbs, {len(g)} clusters, {len(keep)} hotspots", flush=True)
    h = pd.concat(hs, ignore_index=True)
    h.to_parquet(OUT / "hotspots.parquet")
    return h, len(c)


def run_b(n_batches=8):
    from scipy.spatial import cKDTree

    h = pd.read_parquet(OUT / "hotspots.parquet")
    fl = pd.read_parquet(CACHE / "flights.parquet").set_index("flight_id")
    fl["day"] = (fl["utc0"] // 86400).astype(np.int64)
    trees = {code: (cKDTree(h.loc[h["terr"] == code, ["x", "y"]].to_numpy()), h.index[h["terr"] == code].to_numpy()) for code in TERR_CODE.values()}
    rows = []
    t0 = time.time()
    for bi, days in enumerate(date_batches(fl["day"], n_batches)):
        wanted = set(fl.index[fl["day"].isin(days)])
        store = read_store("tr", wanted)
        pts = []
        for f, s in store.items():
            code = int(fl.at[f, "terr"])
            tree, idx = trees[code]
            dist, j = tree.query(np.c_[s["x"], s["y"]], distance_upper_bound=R_M)
            ins = np.isfinite(dist)
            if not ins.any():
                continue
            pts.append(pd.DataFrame({"flight": f, "hot": idx[j[ins]], "t": s["t"][ins].astype(float) + fl.at[f, "utc0"], "climb": s["c"][ins], "first": float(s["t"][0]) + fl.at[f, "utc0"], "pilot": int(fl.at[f, "pilot"]), "terr": code, "day": int(fl.at[f, "day"])}))
        if not pts:
            continue
        p = pd.concat(pts, ignore_index=True).sort_values(["hot", "day", "flight", "t"], kind="stable")
        for (hot, day), g in p.groupby(["hot", "day"], sort=False):
            t, fl_, c = g["t"].to_numpy(), g["flight"].to_numpy(), g["climb"].to_numpy()
            # entries need a point OUTSIDE just before: the first in-disc point of a flight whose previous track point was outside is not checked here (the track of a flight starts at the departure,
            # so a first point inside the disc is a launch inside the disc and is rare: its share is counted in `first_inside`)
            new = arrivals(t, fl_, c) & (t > g["first"].to_numpy() + 1.0)
            if not new.any():
                continue
            occ = occupancy(t, fl_, g["pilot"].to_numpy(), c, t[new], fl_[new], g["pilot"].to_numpy()[new])
            for tt, ff, o in zip(t[new], fl_[new], occ):
                rows.append((int(hot), int(day), int(g["terr"].iat[0]), int(ff), float(tt), int(o)))
        print(f"b: batch {bi + 1}/{n_batches}, {len(rows)} arrivals, {time.time() - t0:.0f} s", flush=True)
    a = pd.DataFrame(rows, columns=["hot", "day", "terr", "flight", "t", "occ"])
    a.to_parquet(OUT / "b_arrivals.parquet")
    return a


def summarize_b(a, h, n_climbs):
    out = {}
    for name, code in TERR_CODE.items():
        at = a[a["terr"] == code]
        g = at.assign(occ_=at["occ"] == OCC, emp_=at["occ"] == EMPTY).groupby(["hot", "day"])[["occ_", "emp_"]].sum().rename(columns={"occ_": "occ", "emp_": "emp"})
        matched = g[(g["occ"] >= 1) & (g["emp"] >= 1)]
        out[name] = {"hotspots": int((h["terr"] == code).sum()), "arrivals": len(at), "occupied": int((at["occ"] == OCC).sum()), "empty": int((at["occ"] == EMPTY).sum()), "mixed": int((at["occ"] == MIXED).sum()),
                     "hotspot_days_with_arrival": len(g), "matched_sets": len(matched), "arrivals_in_matched_sets": int(matched["occ"].sum() + matched["emp"].sum()),
                     "hotspot_days_with_occupied": int((g["occ"] >= 1).sum()), "hotspot_days_with_empty": int((g["emp"] >= 1).sum())}
    return out


def verdicts(sa, sb):
    a_ok = [n for n in TERR_CODE if sa[f"{n}/dt_le2"]["pairs_with_clear"] >= GO_A]
    b_ok = [n for n in TERR_CODE if sb[n]["matched_sets"] >= GO_B]
    return {"A": {"terrains_ge_300_pairs": a_ok, "GO": len(a_ok) >= 2, "basis": "dt_le2 (both loggers <= 2 s)"}, "B": {"terrains_ge_1000_matched": b_ok, "GO": len(b_ok) >= 2}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prep", "pass1", "a", "hot", "b", "report"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--groups", type=str, default=None, help="pass1: first-last row groups, e.g. 500-503")
    args = ap.parse_args()
    if args.step == "prep":
        prep()
    elif args.step == "pass1":
        groups = None
        if args.groups:
            lo, hi = (int(v) for v in args.groups.split("-"))
            groups = range(lo, hi + 1)
        pass1(args.workers, groups, args.limit)
    elif args.step == "a":
        run_a(limit=args.limit)
    elif args.step == "hot":
        run_hot()
    elif args.step == "b":
        run_b()
    elif args.step == "report":
        iv = pd.read_parquet(CACHE / "intervals.parquet")
        w = pd.read_parquet(OUT / "a_windows.parquet")
        h = pd.read_parquet(OUT / "hotspots.parquet")
        a = pd.read_parquet(OUT / "b_arrivals.parquet")
        sa, sb = summarize_a(w, iv), summarize_b(a, h, 0)
        res = {"A": sa, "B": sb, "verdict": verdicts(sa, sb), "params": {"D_s": D_S, "step_s": STEP_S, "clock_s": CLOCK_S, "lag_s": LAG_S, "C_min": C_MIN, "delta_min_s": DELTA_MIN_S, "min_common": MIN_COMMON,
                                                                            "R_m": R_M, "pre_s": PRE_S, "track_s": TRACK_S, "min_climbs": MIN_CLIMBS, "min_days": MIN_DAYS}}
        (OUT / "v2_gate.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
