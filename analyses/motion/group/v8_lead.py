"""Does following another pilot pay? Leader and follower of the contact pairs, compared on route and clock after the roles are known (groups v2, story/groups/groups_v2_plan.md, step 1 A).

Windows. The windows of the gate (v2_gate.py: the past [t - 10 min, t] of a contact pair, t on the 5-min grid of UTC seconds, delayed directional correlation C(delta), Nagy et al. 2010). The label is fixed
and uses the past only (nothing of what happens after t):
  lead window       peak C(delta*) >= 0.8 at |delta*| >= 6 s (the gate's clear rule; the peak lag has at least 60 common glide fixes, or C is not defined), and the delayed copy beats the synchronous
                    one, C(delta*) - C(0) >= 0.05 (no C(0), for lack of 60 common fixes at lag 0, is not a lead). delta* > 0: the heading of a is copied later by b, a leads.
  side-by-side      C(0) >= 0.8 and the lead rule fails (the pair flies together without a visible leader): the comparison set, roles are drawn at random.

Outcomes of one pilot over [t, t + L] (viewer clock; the phases of the HMM refit, as v7_clock_past.py): share of time in glide, search and climb; searches per hour; search_found; mean search duration; climb rate;
glide height loss; glide speed; net speed (displacement over L / L, km/h); turn-backs per hour (the motion detector unified/turnbacks.py on the 5 s track of the window). A pilot must fly to t + L (the window
inside [first, last labelled phase] of the flight, and a track around both ends); the windows that fail are counted per role.

Contrasts (follower minus leader), the cell of the bootstrap is the follower's flight (the pilot's own flight in the role swap):
  role swap (primary)   pilot-pair-days where the same two pilots lead at different times: for each pilot, outcome as follower minus outcome as leader, same partner, same day (a ratio of sums over the windows
                        of the role). Mean over the pilot-pair-days, equal weights.
  DiD                   all lead windows: (follower after - follower before) - (leader after - leader before); before = [t - 10 min - L, t - 10 min], each pilot's own past. Ratio of sums over the
                        windows with the four intervals valid.
  side-by-side          the same two contrasts on the side-by-side windows with random roles (N_ASSIGN draws of the roles; the point is their mean, bootstrap draw r uses assignment r mod N_ASSIGN):
                        the contrast is zero by construction, the test of the pipeline.
Bootstrap: three-factor pigeonhole (pilot x day x take-off site) of v4.draw_matrix, 1000 draws, 95% band under XC_FREEZE=1 (lab: 200 draws, 90%). Yardstick: HM - LL and LM - LL of the same outcome at
the same L over all ITT windows (v7_clock_past.json for the nine phase outcomes; net speed and turn-backs here, from the ITT windows).
Sensitivity: without 2020; only pairs with both loggers at most 2 s (`dt_le2`, the gate's primary reading, the delay of 6 s is resolved).

Steps (stage windows, then tracks, then run, then figures):
    common/memguard.sh 3 uv run python -m analyses.motion.group.v8_lead windows
    common/memguard.sh 4 uv run python -m analyses.motion.group.v8_lead tracks
    XC_FREEZE=1 common/memguard.sh 5 uv run python -m analyses.motion.group.v8_lead run
    common/memguard.sh 1 uv run python -m analyses.motion.group.v8_lead figures
"""

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from analyses.motion import freeze as fz
from analyses.motion.group import v2_gate as gate
from analyses.motion.group import v4
from analyses.motion.group import v7_clock_past as v7
from analyses.motion.unified import turnbacks as tb

MAIN = Path("/Users/matteodisante/local_master_thesis/xc-lab")
GATE_OUT = Path(os.environ.get("V8_GATE", MAIN / "analyses/motion/group/out/v2_gate"))
OUT_DIR = Path(os.environ.get("V8_OUT", MAIN / "analyses/motion/group/out/v8_lead"))
OUT = OUT_DIR / ("lead.json" if fz.FREEZE else "lead_lab.json")
CACHE = Path("/Volumes/SSD_DATA/xc-lab/groups_v8_lead")
V7_JSON = Path(os.environ.get("V8_V7", MAIN / "analyses/motion/group/out/v7_clock/clock_past.json"))
LS = (1000, 2000)  # s, the length of the window after t
D_S = gate.D_S  # s, the past of the label (10 min)
LEAD_GAIN = 0.05  # C(delta*) - C(0) needed for a lead
C_MIN, DELTA_MIN_S, MIN_COMMON = gate.C_MIN, gate.DELTA_MIN_S, gate.MIN_COMMON
TOL_GAP_S = 15.0  # s, a position between two track samples further apart than this is not interpolated
N_ASSIGN = 50  # random assignments of the roles of the side-by-side windows
SEED = 8
TERR = {"lowland": 0, "low": 1, "high": 2}  # the gate's code of the relief of a flight (LL, LM, HM)
TERR_NAME = {"lowland": "LL", "low": "LM", "high": "HM"}
OUTCOMES = ["share_glide", "share_search", "share_climb", "rate_search", "search_found", "mean_search", "climb_rate", "glide_loss", "glide_speed", "glide_length", "glide_duration", "net_speed", "tb_rate"]
UNITS = {**v7.UNITS, "net_speed": "km/h", "tb_rate": "per hour"}
EXTRA = ["disp", "n_tb", "len_s"]  # the columns after v7.COLS of a window feature row
NCOL = len(v7.COLS) + len(EXTRA)
C_DISP, C_NTB, C_LEN = len(v7.COLS), len(v7.COLS) + 1, len(v7.COLS) + 2
SUBSETS = {"all": "all windows", "no2020": "without 2020", "dt_le2": "both loggers at most 2 s"}


# --- the label (past only) ------------------------------------------------------------------------------------------------------------------

def lead_mask(w):
    """Boolean array: the windows (DataFrame with c, c0, delta of v2_gate's a_windows) that are lead windows. A NaN comparison is False: a window without C(delta*) (fewer than 60 common fixes at every lag) or
    without C(0) is not a lead."""
    clear = (w["c"] >= C_MIN) & (w["delta"].abs() >= DELTA_MIN_S)
    return (clear & ((w["c"] - w["c0"]) >= LEAD_GAIN)).to_numpy()


def side_mask(w):
    """Boolean array: side-by-side windows, C(0) >= 0.8 and the lead rule fails."""
    return ((w["c0"] >= C_MIN) & ~lead_mask(w)).to_numpy()


def leader_is_a(delta):
    """delta* > 0: b copies the heading of a later, a leads."""
    return np.asarray(delta) > 0


# --- stage windows ----------------------------------------------------------------------------------------------------------------------------

def build_windows():
    """windows.parquet in CACHE: the lead and side-by-side windows of the gate whose two flights are in the flight table of the motion cache (cell, weights of the bootstrap)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    w = pd.read_parquet(GATE_OUT / "a_windows.parquet")
    lead, side = lead_mask(w), side_mask(w)
    w = w[lead | side].copy()
    w["lead"] = lead[lead | side]
    w["a_leads"] = w["lead"] & leader_is_a(w["delta"])
    fl = pd.read_parquet(gate.CACHE / "flights.parquet", columns=["flight_id", "utc0", "date", "pilot"]).set_index("flight_id")
    ft = v4.flight_table()
    counts = {"gate_windows": int(len(pd.read_parquet(GATE_OUT / "a_windows.parquet", columns=["t"]))), "lead_before_table": int(w["lead"].sum()), "side_before_table": int((~w["lead"]).sum())}
    for s in "ab":
        f = w["f" + s]
        w["cell_" + s] = ft["cell"].reindex(f).to_numpy()
        w["utc0_" + s] = fl["utc0"].reindex(f).to_numpy()
        w["pil_" + s] = fl["pilot"].reindex(f).to_numpy()
        w["date_" + s] = fl["date"].reindex(f).to_numpy()
    ok = w[["cell_a", "cell_b", "pil_a", "pil_b"]].notna().all(axis=1) & (w["pil_a"] != w["pil_b"])
    counts["dropped_outside_flight_table"] = {"lead": int((w["lead"] & ~ok).sum()), "side": int((~w["lead"] & ~ok).sum())}
    w = w[ok].reset_index(drop=True)
    w["day"] = pd.factorize(w["date_a"])[0].astype(np.int64)
    w["year"] = w["date_a"].str[:4].astype(int)
    w = w.astype({"cell_a": np.int64, "cell_b": np.int64, "pil_a": np.int64, "pil_b": np.int64}).drop(columns=["date_a", "date_b", "behind_m", "dist_m", "cmin", "n0", "clear", "glide_s0"])
    w.to_parquet(CACHE / "windows.parquet")
    counts.update({"lead": int(w["lead"].sum()), "side": int((~w["lead"]).sum())})
    for name, code in TERR.items():
        counts[name] = {"lead": int((w["lead"] & (w["terr"] == code)).sum()), "side": int((~w["lead"] & (w["terr"] == code)).sum())}
    (CACHE / "windows_counts.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts, indent=1), flush=True)
    return w


# --- stage tracks: displacement and turn-backs of the intervals ----------------------------------------------------------------------------------

def interval_starts(w, L):
    """(flights, starts): arrays (n, 4) of the interval [a, a + L] (viewer clock of the flight) of each window, columns a after, a before, b after, b before; before = [t - D - L, t - D]."""
    ta = w["t"].to_numpy(float) - w["utc0_a"].to_numpy()
    tbb = w["t"].to_numpy(float) - w["utc0_b"].to_numpy()
    flights = np.column_stack([w["fa"], w["fa"], w["fb"], w["fb"]]).astype(np.int64)
    starts = np.column_stack([ta, ta - D_S - L, tbb, tbb - D_S - L])
    return flights, starts


def load_tracks(wanted):
    """{flight: (t, x, y)} the 5 s tracks (viewer clock, Lambert-93, float32) of the flights in `wanted` from the pass-1 cache of the gate."""
    pieces = {}
    for f in sorted((gate.CACHE / "pass1").glob("g*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        ids, cnt = z["tr_f"], z["tr_n"]
        sel = np.flatnonzero(np.fromiter((int(i) in wanted for i in ids), bool, len(ids)))
        if not len(sel):
            continue
        off = np.r_[0, np.cumsum(cnt)]
        t, x, y = z["tr_t"], z["tr_x"], z["tr_y"]
        for i in sel:
            pieces.setdefault(int(ids[i]), []).append((t[off[i]:off[i + 1]], x[off[i]:off[i + 1]], y[off[i]:off[i + 1]]))
    out = {}
    for fid in list(pieces):
        p = pieces.pop(fid)
        t, x, y = (np.concatenate([q[k] for q in p]) for k in range(3))
        o = np.argsort(t, kind="stable")
        out[fid] = (t[o], x[o], y[o])
    return out


def pos_at(t, x, y, q):
    """(x, y, ok) at the times q by linear interpolation of the track (t, x, y, sorted); ok where q is bracketed by two samples at most TOL_GAP_S apart."""
    n = len(t)
    hi = np.searchsorted(t, q, side="right")
    lo = hi - 1
    ok = (lo >= 0) & (hi < n)
    lo_c, hi_c = np.clip(lo, 0, n - 1), np.clip(hi, 0, n - 1)
    gap = t[hi_c].astype(float) - t[lo_c].astype(float)
    ok &= gap <= TOL_GAP_S
    frac = np.where(gap > 0, (q - t[lo_c]) / np.where(gap > 0, gap, 1.0), 0.0)
    xs = x[lo_c] + frac * (x[hi_c].astype(float) - x[lo_c])
    ys = y[lo_c] + frac * (y[hi_c].astype(float) - y[lo_c])
    return xs, ys, ok


def count_turnbacks(t, x, y, a, b):
    """Number of turn-backs of the motion detector (500 m coarse route, 3 km chords, 120 degrees) on the track samples in [a, b]."""
    i0, i1 = np.searchsorted(t, a, side="left"), np.searchsorted(t, b, side="right")
    if i1 - i0 < 3:
        return 0
    xs, ys = x[i0:i1].astype(float), y[i0:i1].astype(float)
    k = tb.coarse(None, xs, ys)
    if len(k) < 3:
        return 0
    return len(tb.turnbacks(xs[k], ys[k])[0])


def interval_stats(tr, a, L):
    """(disp, n_tb, ok) of the intervals [a, a + L] (a array) of one flight with track tr = (t, x, y): straight-line displacement (m) between the interpolated ends, turn-backs inside, and whether both ends
    are in the track."""
    t, x, y = tr
    x0, y0, ok0 = pos_at(t, x, y, a)
    x1, y1, ok1 = pos_at(t, x, y, a + L)
    ok = ok0 & ok1
    ntb = np.array([count_turnbacks(t, x, y, aa, aa + L) if o else 0 for aa, o in zip(a, ok)], np.int32)
    return np.where(ok, np.hypot(x1 - x0, y1 - y0), 0.0), ntb, ok


def window_stats(w, L, tracks):
    """disp, n_tb, ok (n, 4) for the four intervals of every window at length L (the unique (flight, start) pairs are computed once)."""
    flights, starts = interval_starts(w, L)
    key = pd.DataFrame({"f": flights.ravel(), "a": starts.ravel()})
    code = key.groupby(["f", "a"], sort=True).ngroup().to_numpy()
    u = key.drop_duplicates().sort_values(["f", "a"]).reset_index(drop=True)
    disp, ntb, ok = np.zeros(len(u)), np.zeros(len(u), np.int32), np.zeros(len(u), bool)
    cuts = np.r_[0, np.flatnonzero(u["f"].to_numpy()[1:] != u["f"].to_numpy()[:-1]) + 1, len(u)]
    f_arr, a_arr = u["f"].to_numpy(), u["a"].to_numpy()
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        tr = tracks.get(int(f_arr[lo]))
        if tr is None:
            continue
        disp[lo:hi], ntb[lo:hi], ok[lo:hi] = interval_stats(tr, a_arr[lo:hi], L)
    shape = flights.shape
    return disp[code].reshape(shape), ntb[code].reshape(shape), ok[code].reshape(shape), len(u)


def yardstick_windows(ft, tracks, L):
    """The ITT windows of length L of the flights of the flight table, as the yardstick of v7_clock_past.py: DataFrame cell, terr (0, 1, 2), disp (m), ok, n_tb (the cache's count)."""
    from analyses.motion.group import load

    terr = v4.piece_terrain()
    parts = []
    for f in sorted(v4.ITT_OF[L].glob("chunk_*.npz")):
        z = np.load(f)
        s = z["L"] == L
        parts.append(pd.DataFrame({"flight_id": z["flight_id"][s].astype(np.int64), "piece": z["piece"][s].astype(np.int64), "start": z["start"][s].astype(float), "n_tb": z["n_tb"][s].astype(np.int32)}))
    d = pd.concat(parts, ignore_index=True)
    d = d[d["flight_id"].isin(ft.index)]
    key = d["flight_id"].to_numpy() * load.PIECE_KEY + d["piece"].to_numpy()
    d["terrain"] = terr.reindex(key).to_numpy()
    d = d[d["terrain"].isin(list(TERR))]
    d["terr"] = d["terrain"].map(TERR).astype(np.int8)
    d["a"] = d["start"].to_numpy() - ft["shift"].reindex(d["flight_id"]).to_numpy()
    d["cell"] = ft["cell"].reindex(d["flight_id"]).to_numpy().astype(np.int64)
    d = d.sort_values(["flight_id", "a"]).reset_index(drop=True)
    disp, ok = np.zeros(len(d)), np.zeros(len(d), bool)
    f_arr, a_arr = d["flight_id"].to_numpy(), d["a"].to_numpy()
    cuts = np.r_[0, np.flatnonzero(f_arr[1:] != f_arr[:-1]) + 1, len(d)]
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        tr = tracks.get(int(f_arr[lo]))
        if tr is None:
            continue
        t, x, y = tr
        x0, y0, ok0 = pos_at(t, x, y, a_arr[lo:hi])
        x1, y1, ok1 = pos_at(t, x, y, a_arr[lo:hi] + L)
        disp[lo:hi], ok[lo:hi] = np.hypot(x1 - x0, y1 - y0), ok0 & ok1
    d["disp"], d["ok"] = disp, ok
    return d[["cell", "terr", "disp", "ok", "n_tb"]]


def run_tracks(limit=None):
    w = pd.read_parquet(CACHE / "windows.parquet")
    if limit:
        w = w.iloc[:limit]
    ft = v4.flight_table()
    wanted = set(ft.index)
    t0 = time.time()
    tracks = load_tracks(wanted)
    print(f"tracks of {len(tracks)} flights, {sum(len(v[0]) for v in tracks.values())} samples, {time.time() - t0:.0f} s", flush=True)
    for L in LS:
        t0 = time.time()
        if limit or not (CACHE / f"win_stats_L{L}.npz").exists():
            disp, ntb, ok, nu = window_stats(w, L, tracks)
            print(f"L = {L}: {len(w)} windows, {nu} unique intervals, ok {ok.mean():.4f}, {time.time() - t0:.0f} s", flush=True)
            if not limit:
                np.savez(CACHE / f"win_stats_L{L}.npz", disp=disp, ntb=ntb, ok=ok)
        if not limit and not (CACHE / f"yard_L{L}.parquet").exists():
            t0 = time.time()
            yw = yardstick_windows(ft, tracks, L)
            yw.to_parquet(CACHE / f"yard_L{L}.parquet")
            print(f"yardstick windows L = {L}: {len(yw)}, ok {yw['ok'].mean():.4f}, {time.time() - t0:.0f} s", flush=True)


# --- outcomes of a feature row ------------------------------------------------------------------------------------------------------------------

def quantities(R):
    """{outcome: values} from the (weighted) sums R (rows, NCOL) of window features: the nine phase outcomes of v7.quantities, net speed (km/h) and turn-backs per hour."""
    q = v7.quantities(R)
    out = {k: q[k] for k in OUTCOMES if k in q}
    with np.errstate(divide="ignore", invalid="ignore"):
        out["net_speed"] = R[:, C_DISP] / R[:, C_LEN] * 3.6
        out["tb_rate"] = R[:, C_NTB] / (R[:, C_LEN] / 3600.0)
    return out


def q_matrix(R):
    """(rows, len(OUTCOMES)) array of the outcomes of the sums R."""
    q = quantities(R)
    return np.column_stack([q[k] for k in OUTCOMES])


# --- the contrasts (pure functions of arrays) ---------------------------------------------------------------------------------------------------

def group_sum(code, X, n):
    """(n, columns) sums of the rows of X by the integer code (0..n-1)."""
    M = csr_matrix((np.ones(len(code)), (code, np.arange(len(code)))), shape=(n, len(code)))
    return M @ X


def role_swap(pil_f, pil_l, day, cell_f, cell_l, X_f, X_l, ok_f, ok_l):
    """The role swap. One row per window and role (the follower's row with its own pilot, partner = the leader, the follower's outcome after t; the leader's row likewise); a pilot-pair-day is a (pilot, partner, day)
    with valid rows in both roles. Returns (delta, cell, n): delta (elements, outcomes) = outcome of the follower rows minus outcome of the leader rows of the element (a ratio of sums over its windows),
    cell the flight of the pilot (weight of the bootstrap), n (elements,) the number of windows of each role."""
    p = np.r_[pil_f, pil_l].astype(np.int64)
    q = np.r_[pil_l, pil_f].astype(np.int64)
    d = np.r_[day, day].astype(np.int64)
    role = np.r_[np.zeros(len(pil_f), np.int64), np.ones(len(pil_l), np.int64)]
    cell = np.r_[cell_f, cell_l].astype(np.int64)
    X = np.vstack([X_f, X_l])
    ok = np.r_[ok_f, ok_l]
    p, q, d, role, cell, X = p[ok], q[ok], d[ok], role[ok], cell[ok], X[ok]
    if not len(p):
        return np.zeros((0, len(OUTCOMES))), np.zeros(0, np.int64), np.zeros((0, 2), np.int64)
    pq_code = np.unique(p * (int(q.max()) + 1) + q, return_inverse=True)[1].ravel().astype(np.int64)
    elem = pq_code * (int(d.max()) + 1) + d
    ek = elem * 2 + role
    uk, first, inv = np.unique(ek, return_index=True, return_inverse=True)
    inv = inv.ravel()
    S = group_sum(inv, X, len(uk))
    cnt = np.bincount(inv, minlength=len(uk))
    ue = uk // 2
    both = np.flatnonzero((uk % 2 == 0)[:-1] & (ue[:-1] == ue[1:]))  # a follower key followed by the leader key of the same element
    if not len(both):
        return np.zeros((0, len(OUTCOMES))), np.zeros(0, np.int64), np.zeros((0, 2), np.int64)
    delta = q_matrix(S[both]) - q_matrix(S[both + 1])
    return delta, cell[first[both]], np.column_stack([cnt[both], cnt[both + 1]])


def weighted_mean(delta, cell, D):
    """Rows (the point estimate and the draws of D) of the weighted mean over the elements of each outcome: weights D[row, cell]; NaN elements of an outcome are left out of it."""
    fin = np.isfinite(delta)
    W = D[:, cell]
    num = W @ np.where(fin, delta, 0.0)
    den = W @ fin.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def did(cell_f, X_fa, X_fb, X_la, X_lb, ok, D):
    """Difference in differences over the windows with `ok` (the four intervals valid): rows (D rows) of the outcomes of the sums weighted by the draws of the follower's flight: returns
    (did, follower_change, leader_change), each (rows, outcomes), did = follower_change - leader_change, change = after - before."""
    cell = cell_f[ok]
    if not len(cell):
        nan = np.full((D.shape[0], len(OUTCOMES)), np.nan)
        return nan, nan, nan
    uc, inv = np.unique(cell, return_inverse=True)
    inv = inv.ravel()
    Dc = D[:, uc]
    Q = [q_matrix(Dc @ group_sum(inv, X[ok], len(uc))) for X in (X_fa, X_fb, X_la, X_lb)]
    fol, lead = Q[0] - Q[1], Q[2] - Q[3]
    return fol - lead, fol, lead


# --- the windows of a cell as arrays ------------------------------------------------------------------------------------------------------------

def side_arrays(wn, X, ok, a_follows):
    """Arrays by role from the windows `wn` (DataFrame) and their features X (n, 4, NCOL), ok (n, 4) of the intervals a after, a before, b after, b before: follower / leader pilot, day, cell, features after
    and before, validity. a_follows: bool (n,) the follower is a."""
    Xw, okw = X, ok
    g = lambda c: wn[c].to_numpy()
    out = {"pil_f": np.where(a_follows, g("pil_a"), g("pil_b")), "pil_l": np.where(a_follows, g("pil_b"), g("pil_a")),
           "cell_f": np.where(a_follows, g("cell_a"), g("cell_b")), "cell_l": np.where(a_follows, g("cell_b"), g("cell_a")), "day": g("day")}
    ia_f, ib_f = np.where(a_follows, 0, 2), np.where(a_follows, 2, 0)  # index of the follower's (leader's) after interval; before is +1
    r = np.arange(len(a_follows))
    out["X_fa"], out["X_fb"] = Xw[r, ia_f], Xw[r, ia_f + 1]
    out["X_la"], out["X_lb"] = Xw[r, ib_f], Xw[r, ib_f + 1]
    out["ok_fa"], out["ok_fb"], out["ok_la"], out["ok_lb"] = okw[r, ia_f], okw[r, ia_f + 1], okw[r, ib_f], okw[r, ib_f + 1]
    return out


def contrasts_of(s, D):
    """Role swap and DiD of the role arrays `s` (side_arrays) under the draws D: ({outcome: rows}, counts) with keys role_swap, did, follower_change, leader_change."""
    delta, cell_e, n = role_swap(s["pil_f"], s["pil_l"], s["day"], s["cell_f"], s["cell_l"], s["X_fa"], s["X_la"], s["ok_fa"], s["ok_la"])
    ok4 = s["ok_fa"] & s["ok_fb"] & s["ok_la"] & s["ok_lb"]
    d, fol, lead = did(s["cell_f"], s["X_fa"], s["X_fb"], s["X_la"], s["X_lb"], ok4, D)
    res = {"role_swap": weighted_mean(delta, cell_e, D) if len(delta) else np.full((D.shape[0], len(OUTCOMES)), np.nan), "did": d, "follower_change": fol, "leader_change": lead}
    counts = {"pilot_pair_days": int(len(delta)), "role_swap_windows_follower": int(n[:, 0].sum()) if len(n) else 0, "role_swap_windows_leader": int(n[:, 1].sum()) if len(n) else 0,
              "did_windows": int(ok4.sum()), "windows": int(len(s["day"]))}
    return res, counts, (delta, cell_e)


def quotes(rows):
    """{outcome: {"value", "band"}} of rows (point estimate first) (rows, outcomes)."""
    return {k: v4.q1(rows[:, i]) if np.isfinite(rows[1:, i]).sum() > 5 and np.isfinite(rows[0, i]) else {"value": float("nan"), "band": [float("nan"), float("nan")]} for i, k in enumerate(OUTCOMES)}


def random_contrasts(wn, X, ok, D, rng, n_assign=N_ASSIGN):
    """The role swap and DiD of the side-by-side windows `wn` with random roles. The assignment j serves the draws r with (r - 1) mod n_assign = j and the point estimate (row 0, averaged over the assignments).
    Returns (rows dict {name: (rows, outcomes)}, counts of the first assignment)."""
    rows = {k: np.full((D.shape[0], len(OUTCOMES)), np.nan) for k in ("role_swap", "did", "follower_change", "leader_change")}
    point = {k: [] for k in rows}
    counts = None
    flips = rng.random((n_assign, len(wn))) < 0.5
    draw_rows = np.arange(1, D.shape[0])
    for j in range(n_assign):
        s = side_arrays(wn, X, ok, flips[j])
        use = draw_rows[(draw_rows - 1) % n_assign == j]
        r, c, _ = contrasts_of(s, D[np.r_[0, use]])
        for k in rows:
            point[k].append(r[k][0])
            rows[k][use] = r[k][1:]
        counts = counts or c
    for k in rows:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # an outcome undefined in every assignment is NaN
            rows[k][0] = np.nanmean(np.vstack(point[k]), axis=0)
    return rows, counts


# --- stage run -----------------------------------------------------------------------------------------------------------------------------------

def phase_machinery(ft):
    """(PhaseWindows pw, span (first, last labelled phase) by cell as arrays (ncell,))."""
    ph = pd.read_parquet(v7.PHASES, columns=["flight_id", "kind", "cls", "duration", "t_start"])
    ph = ph[ph["flight_id"].isin(ft.index) & ph["kind"].isin(v7.KINDS)].astype({"kind": str, "cls": str})
    geom = pd.read_parquet(v7.GEOM)
    geom = geom[geom["ok"]].drop(columns="ok")
    ph = ph.merge(geom, on=["flight_id", "t_start", "kind"], how="left")
    span = ph.assign(end=ph["t_start"] + ph["duration"].astype(float)).groupby("flight_id").agg(s0=("t_start", "min"), s1=("end", "max"))
    first, last = np.full(len(ft), np.inf), np.full(len(ft), -np.inf)
    cell = ft["cell"].reindex(span.index).to_numpy()
    first[cell], last[cell] = span["s0"].to_numpy(), span["s1"].to_numpy()
    return v7.PhaseWindows(ph, ft["cell"]), first, last


def window_features(w, L, pw, first, last):
    """X (n, 4, NCOL) and ok (n, 4) of the four intervals of every window: the phase features of v7 plus displacement, turn-backs and L; ok = flies inside [first, last labelled phase] and has a track."""
    st = np.load(CACHE / f"win_stats_L{L}.npz")
    flights, starts = interval_starts(w, L)
    cells = np.column_stack([w["cell_a"], w["cell_a"], w["cell_b"], w["cell_b"]])
    n = len(w)
    X = np.zeros((n, 4, NCOL))
    ok = np.zeros((n, 4), bool)
    for k in range(4):
        a = starts[:, k]
        inside = (a >= first[cells[:, k]]) & (a + L <= last[cells[:, k]]) & st["ok"][:, k]
        A = pw.features(cells[:, k], a, L)
        X[:, k, : len(v7.COLS)] = np.where(inside[:, None], A, 0.0)
        X[:, k, C_DISP] = np.where(inside, st["disp"][:, k], 0.0)
        X[:, k, C_NTB] = np.where(inside, st["ntb"][:, k], 0.0)
        X[:, k, C_LEN] = np.where(inside, float(L), 0.0)
        ok[:, k] = inside
    return X, ok


def drops(w, ok):
    """Windows whose interval is invalid, by role (lead windows: follower and leader)."""
    lead = w[w["lead"]]
    ok_l = ok[w["lead"].to_numpy()]
    a_f = lead["a_leads"].to_numpy()
    r = np.arange(len(lead))
    ia_f, ib_f = np.where(a_f, 2, 0), np.where(a_f, 0, 2)  # the follower is b when a leads
    out = {"lead_windows": int(len(lead)),
           "follower_after_invalid": int((~ok_l[r, ia_f]).sum()), "leader_after_invalid": int((~ok_l[r, ib_f]).sum()),
           "follower_before_invalid": int((~ok_l[r, ia_f + 1]).sum()), "leader_before_invalid": int((~ok_l[r, ib_f + 1]).sum()), "did_invalid": int((~ok_l[r][:, [0, 1, 2, 3]].all(axis=1)).sum())}
    return out


def yardstick_extra(L, D, ft):
    """Contrasts HM - LL and LM - LL of net speed and turn-backs per hour over the ITT windows of length L (same draws)."""
    yw = pd.read_parquet(CACHE / f"yard_L{L}.parquet")
    yw = yw[yw["ok"]]
    q = {}
    for name, code in TERR.items():
        d = yw[yw["terr"] == code]
        uc, inv = np.unique(d["cell"].to_numpy(), return_inverse=True)
        S = group_sum(inv.ravel(), np.column_stack([d["disp"], d["n_tb"], np.full(len(d), float(L))]), len(uc))
        R = D[:, uc] @ S
        q[name] = {"net_speed": R[:, 0] / R[:, 2] * 3.6, "tb_rate": R[:, 1] / (R[:, 2] / 3600.0), "windows": int(len(d))}
    out = {name: {k: v4.q1(q[a][k] - q[b][k]) for k in ("net_speed", "tb_rate")} for name, a, b in (("HM-LL", "high", "lowland"), ("LM-LL", "low", "lowland"))}
    out["value"] = {name: {k: v4.q1(q[name][k]) for k in ("net_speed", "tb_rate")} | {"windows": q[name]["windows"]} for name in TERR}
    return out


def yardstick(L, D, ft):
    """The yardstick of L: HM - LL and LM - LL of the phase outcomes from the v7 JSON (all windows of the ITT cache), plus net speed and turn-backs from the ITT windows."""
    res = {"HM-LL": {}, "LM-LL": {}}
    if V7_JSON.exists():
        y = json.loads(V7_JSON.read_text()).get(str(L), {}).get("yardstick", {})
        for name in res:
            res[name] = {k: y[name][k] for k in OUTCOMES if name in y and k in y[name]}
    ex = yardstick_extra(L, D, ft)
    for name in res:
        res[name].update(ex[name])
    res["value_extra"] = ex["value"]
    return res


def excluded(q):
    return bool(np.isfinite(q["band"]).all() and (q["band"][0] > 0 or q["band"][1] < 0))


def run(limit_boot=None):
    t0 = time.time()
    w_all = pd.read_parquet(CACHE / "windows.parquet")
    ft = v4.flight_table()
    pilot_names = ft["pilot"].to_numpy()
    D = v4.draw_matrix(pilot_names, ft["date"].to_numpy(), flight_id=ft.index.to_numpy())
    if limit_boot:
        D = D[: limit_boot + 1]
    pw, first, last = phase_machinery(ft)
    print(f"draws {D.shape}, phases {len(pw.start)}, {time.time() - t0:.0f} s", flush=True)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["params"] = {"n_boot": v4.N_BOOT, "band": f"{fz.LEVEL}% percentile band of the pigeonhole bootstrap ({'x'.join(fz.FACTORS)})", "freeze": fz.FREEZE, "factors": list(fz.FACTORS), "Ls": list(LS), "D_s": D_S,
                     "label": {"C_min": C_MIN, "delta_min_s": DELTA_MIN_S, "min_common_fixes": MIN_COMMON, "lead_gain": LEAD_GAIN}, "n_assign": N_ASSIGN, "seed": SEED, "outcomes": OUTCOMES, "units": UNITS,
                     "subsets": SUBSETS, "windows": str(GATE_OUT / "a_windows.parquet"), "tracks": str(gate.CACHE / "pass1"), "phases": str(v7.PHASES), "geometry": str(v7.GEOM), "tol_gap_s": TOL_GAP_S}
    fz.stamp(res, "relief80, leader and follower of the contact pairs (v8)", departure=None)
    res["counts_windows"] = json.loads((CACHE / "windows_counts.json").read_text())
    res["yardstick"] = {str(L): yardstick(L, D, ft) for L in LS}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res))
    for L in LS:
        X, ok = window_features(w_all, L, pw, first, last)
        res.setdefault("drops", {})[str(L)] = drops(w_all, ok)
        print(f"L = {L}: features {X.shape}, ok {ok.mean():.4f}, {time.time() - t0:.0f} s", flush=True)
        for sname in SUBSETS:
            mask = {"all": np.ones(len(w_all), bool), "no2020": (w_all["year"] != 2020).to_numpy(), "dt_le2": w_all["dt_ok"].to_numpy()}[sname]
            for tname, code in TERR.items():
                inside = mask & (w_all["terr"] == code).to_numpy()
                lead_idx = np.flatnonzero(inside & w_all["lead"].to_numpy())
                side_idx = np.flatnonzero(inside & ~w_all["lead"].to_numpy())
                cell = res.setdefault(sname, {}).setdefault(tname, {}).setdefault(str(L), {})
                s = side_arrays(w_all.iloc[lead_idx], X[lead_idx], ok[lead_idx], ~w_all["a_leads"].to_numpy()[lead_idx])  # the follower is b when a leads
                r, c, _ = contrasts_of(s, D)
                cell["lead"] = {"counts": c, **{k: quotes(v) for k, v in r.items()}}
                rng = np.random.default_rng(SEED)
                rs, cs = random_contrasts(w_all.iloc[side_idx], X[side_idx], ok[side_idx], D, rng)
                cell["side"] = {"counts": cs, **{k: quotes(v) for k, v in rs.items()}}
                print(f"  {sname} {tname} L={L}: lead windows {len(lead_idx)} (swap elements {c['pilot_pair_days']}), side {len(side_idx)}, {time.time() - t0:.0f} s", flush=True)
                OUT.write_text(json.dumps(res))
        del X, ok
    res["excluding_zero"] = tally(res)
    OUT.write_text(json.dumps(res))
    print("written", OUT, flush=True)
    return res


def tally(res):
    """Per subset and contrast: the cells (terrain x L x outcome) whose band excludes zero, out of the cells with a band; noise alone gives (1 - level) of them."""
    out = {}
    for sname in SUBSETS:
        for src, key in (("lead", "role_swap"), ("lead", "did"), ("side", "role_swap"), ("side", "did")):
            n, k, names = 0, 0, []
            for tname in TERR:
                for L in LS:
                    cell = res.get(sname, {}).get(tname, {}).get(str(L), {}).get(src)
                    if not cell:
                        continue
                    for o, qd in cell[key].items():
                        if np.isfinite(qd["band"]).all():
                            n += 1
                            if excluded(qd):
                                k += 1
                                names.append(f"{TERR_NAME[tname]}/{L}/{o}")
            out[f"{sname}/{src}/{key}"] = {"cells": n, "exclude_zero": k, "expected_by_noise": round((1 - fz.LEVEL / 100) * n, 2), "which": names}
    return out


# --- figures -----------------------------------------------------------------------------------------------------------------------------------

NAME = {"share_glide": "share of time in glides", "share_search": "share of time in searches", "share_climb": "share of time in climbs", "rate_search": "searches per hour",
        "search_found": "searches from a glide that end in a climb", "mean_search": "mean search duration (s)", "climb_rate": "mean climb rate (m/s)", "glide_loss": "height lost per km glided (m/km)",
        "glide_speed": "glide ground speed (km/h)", "glide_length": "mean glide length (km)", "glide_duration": "mean glide duration (s)", "net_speed": "net speed over the window (km/h)", "tb_rate": "turn-backs per hour"}


def figures(res=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle as fs
    from common import palette

    res = res or json.loads(OUT.read_text())
    out_dir = OUT_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    c_swap, c_did, c_yard = palette.GAP["G-A"], palette.POP["S"], "#9a9a9a"
    series = [("lead", "role_swap", "role swap (lead windows)", c_swap, "o", True, 0.27), ("lead", "did", "difference in differences", c_did, "s", True, 0.09),
              ("side", "role_swap", "side-by-side, role swap (random roles)", c_swap, "o", False, -0.09), ("side", "did", "side-by-side, DiD (random roles)", c_did, "s", False, -0.27)]
    fs.apply(7)
    for o in OUTCOMES:
        fig, axes = plt.subplots(1, len(LS), figsize=(6.3, 3.0), sharey=True, gridspec_kw=dict(wspace=0.06))
        rows = [(t, -i) for i, t in enumerate(TERR)]
        xs = []
        for ax, L in zip(axes, LS):
            ax.axvline(0, color=fs.GUIDE, lw=0.6, zorder=0)
            for t, y in rows:
                cell = res.get("all", {}).get(t, {}).get(str(L), {})
                for src, key, _, color, marker, filled, off in series:
                    q = cell.get(src, {}).get(key, {}).get(o)
                    if not q or not np.isfinite(q["band"]).all():
                        continue
                    lo, hi = q["band"]
                    ax.plot([lo, hi], [y + off, y + off], color=color, lw=1.0, solid_capstyle="butt", zorder=2)
                    ax.plot([q["value"]], [y + off], marker=marker, ms=3.4, mfc=color if filled else "white", mec=color, mew=0.9, ls="", zorder=3)
                    xs += [lo, hi]
            ax.set_title(f"after the window, L = {L} s", fontsize=7.5)
            ax.set_yticks([y for _, y in rows] + [-2.5])
            ax.set_yticklabels([TERR_NAME[t] for t, _ in rows] + ["HM $-$ LL\nrelief"], fontsize=6)
            ax.set_xlabel("follower minus leader", fontsize=6.8)
        lim = max(np.nanmax(np.abs(xs)) * 1.15, 1e-9) if xs else 1.0  # the axis follows the contrasts; the relief contrast is read against it
        for ax, L in zip(axes, LS):
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-2.9, 0.5)
            yd = res["yardstick"][str(L)]["HM-LL"].get(o)
            if yd:
                ax.plot(yd["band"], [-2.5] * 2, color=c_yard, lw=1.6, alpha=0.6, solid_capstyle="butt")
                if abs(yd["value"]) < lim:
                    ax.plot([yd["value"]], [-2.5], marker="D", ms=3.6, mfc=c_yard, mec="0.35", mew=0.5, ls="")
                side = 1 if yd["value"] >= 0 else -1  # a value beyond the axis is written at its edge
                ax.text(side * lim * 0.97, -2.15, f"{'off scale: ' if abs(yd['value']) >= lim else ''}{yd['value']:+.3g} [{yd['band'][0]:+.3g}, {yd['band'][1]:+.3g}]", fontsize=5.5, color="0.3", ha="right" if side > 0 else "left", va="center")
        handles = [plt.Line2D([], [], color=c, marker=m, ms=3.4, mfc=c if f else "white", lw=1.0, label=lab) for _, _, lab, c, m, f, _ in series]
        handles.append(plt.Line2D([], [], color=c_yard, marker="D", ms=3.6, mec="0.35", mew=0.5, lw=1.6, alpha=0.8, label="relief contrast HM $-$ LL (same L)"))
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=5.8, bbox_to_anchor=(0.5, -0.005))
        fig.suptitle(f"{NAME[o]}: {res['params']['band'].split('%')[0]}% bands", fontsize=7.5, y=0.99)
        fig.subplots_adjust(left=0.1, right=0.985, top=0.87, bottom=0.30)
        for ext in ("pdf", "png"):
            fig.savefig(out_dir / f"lead_{o}.{ext}", dpi=200)
        plt.close(fig)
        print("wrote", out_dir / f"lead_{o}.pdf", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["windows", "tracks", "run", "figures"])
    ap.add_argument("--limit", type=int, default=None, help="tracks: only the first windows, nothing written (a trial)")
    ap.add_argument("--boot", type=int, default=None, help="run: only the first draws (a trial)")
    args = ap.parse_args()
    if args.step == "windows":
        build_windows()
    elif args.step == "tracks":
        run_tracks(args.limit)
    elif args.step == "run":
        run(args.boot)
    else:
        figures()


if __name__ == "__main__":
    main()
