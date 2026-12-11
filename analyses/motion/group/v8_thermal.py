"""Does arriving at a thermal that another pilot already marks help? (groups v2, part B, story/groups/groups_v2_plan.md). Within the same hotspot and day.

Hotspots and arrivals are those of the gate (v2_gate.py: hotspots.parquet, the 5 s tracks of pass 1, R = 300 m, an arrival = the first track point inside the disc of a visit, not in a climb, re-entries within 120 s are
one visit). The discs of neighbouring hotspots overlap: a track point is assigned to the NEAREST hotspot within 300 m (cKDTree.query with distance_upper_bound in batch_arrivals), and the disc of a variant is the radius R
around that hotspot, so an arrival and the points that classify it belong to one hotspot only. The classes of an arrival at time t use only what happened before t, by OTHER pilots (other flight and other pilot) at track points inside the disc:
    occupied (0)  another pilot was in a climb phase inside the disc in [t - PRE, t)
    recent (1)    nobody inside the disc in [t - PRE, t), but another pilot climbed inside it in [t - PAST, t - PRE)   (recently active, unmarked)
    cold (2)      nobody inside the disc in [t - PRE, t) and nobody climbed in [t - PAST, t - PRE)
    mixed (3)     someone flew through in [t - PRE, t) and nobody climbed there: left out (as the gate)
PRE = 5 min, PAST = 20 min. Variant `s200`: disc 200 m, PRE = 3 min (the arrivals are re-detected on the 200 m disc, the hotspot centres are the same).

Outcomes of an arrival (from t on, whatever happens after):
    found      1 if the arriving flight starts a climb phase (HMM) inside the disc within 300 s after t (the first such start; a flight with no track until t + 300 s is left out), else 0
    t_climb    s from t to the start of that climb (found only)
    rate3      m/s, height gained / time over the first min(180 s, climb) of that climb (found only; climbs with less than 30 s of fixes are left out)
    dz         m, height gained in that climb (z of the last fix of the climb minus z of the first; found only)
    speed      km/h, net displacement of the arriving flight over [t, t + 2000 s] / 2000 s (a flight with no track point within 11 s of t + 2000 s is left out)
Altitude and the 3 min come from the fixes (`pass2`, one more pass over the viewer fixes, with v7_clock_past.phase_geometry).

Contrasts, within hotspot x day sets (fixed effects): in each set the difference of the mean outcomes of the two classes, averaged over the sets that hold both, each set weighted by its (valid) arrivals of the two
classes: occupied - cold (`oc`), occupied - recent (`or`, the marker with the air held near equal), recent - cold (`rc`, the air alone), and above - below (`ab`, within occupied: the occupant above or below the
arriving pilot, last climbing point of another pilot in the window against the arriving pilot's altitude). Three-factor bootstrap (pilot x day x take-off site, relief80_common.TwoWay on the gate's flights,
XC_FREEZE=1: 1000 draws, 95% band; lab: 200 draws, 90%): an arrival weighs the draw weight of its flight.

    common/memguard.sh 3 uv run python -m analyses.motion.group.v8_thermal pass2 --workers 3
    common/memguard.sh 5 uv run python -m analyses.motion.group.v8_thermal arrivals --terrain HM
    XC_FREEZE=1 common/memguard.sh 4 uv run python -m analyses.motion.group.v8_thermal estimate
    common/memguard.sh 1 uv run python -m analyses.motion.group.v8_thermal figure
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.group import v2_gate as v2

CACHE = Path(os.environ.get("V8_CACHE", "/Volumes/SSD_DATA/xc-lab/groups_v8_thermal"))
OUT_DIR = Path(os.environ.get("V8_OUT", v2.MAIN / "analyses/motion/group/out/v8_thermal"))
TERR = {"LL": 0, "LM": 1, "HM": 2}
TERR_NAME = {"LL": "lowland", "LM": "low", "HM": "high"}
PAST_S = 1200.0  # s, the "recently active" window ends PAST_S before the arrival
FOUND_S = 300.0  # s, a climb must start within this after the arrival
SPEED_S = 2000.0  # s, the route outcome
RATE_S = 180.0  # s, the first minutes of the climb
MIN_RATE_SPAN_S = 30.0
NEXT_GAP_S = 2 * v2.TRACK_S + 1  # s, two track points further apart than this are not consecutive
BIG = 2e5  # s, key = group * BIG + t within the day (t from the start of the UTC day of the flight)
BIGF = 1e7  # s, key = flight_id * BIGF + t of the flight clock
DAY_RANGE = 8192
VARIANTS = {"full": (300.0, 300.0), "s200": (200.0, 180.0)}  # radius (m), PRE (s)
OCC, REC, COLD, MIX = 0, 1, 2, 3
OUTCOMES = ["found", "t_climb", "rate3", "dz", "speed"]
CONTRASTS = {"oc": ("occupied - cold", "cls", OCC, COLD), "or": ("occupied - recent", "cls", OCC, REC), "rc": ("recent - cold", "cls", REC, COLD), "ab": ("occupant above - below", "ab", 1, 0)}


# --- pass 2: altitude of the track points and the geometry of the climbs ------------------------------------------------------------------------------

def climb_geometry(code, t, z, E, N, c_code, c_t0, c_t1):
    """(dz, span, dz3, span3, ok): of the climbs (c_code, c_t0, c_t1, s) over the fixes (code, t, z, E, N) sorted by (code, t): height gained from the first to the last fix of the climb and the time between them,
    and the same over the first RATE_S s of it (v7_clock_past.phase_geometry); ok False where the climb has no fix of its flight."""
    from analyses.motion.group import v7_clock_past as v7

    dz, _, span, ok = v7.phase_geometry(code, t, z, E, N, c_code, c_t0, c_t1)
    dz3, _, span3, ok3 = v7.phase_geometry(code, t, z, E, N, c_code, c_t0, np.minimum(c_t0 + RATE_S, c_t1))
    return dz, span, dz3, span3, ok & ok3


def pass2_group(g):
    """Worker: z of the 5 s track points of row group g of the viewer fixes (aligned with pass 1's tr arrays) and the geometry of the climbs of its flights."""
    import pyarrow.parquet as pq

    path = CACHE / "pass2" / f"g{g:04d}.npz"
    if path.exists():
        return g, 0
    S = v2._S
    d = pq.ParquetFile(v2.VIEWER / "fixes.parquet").read_row_group(g, columns=["flight_id", "t", "E", "N", "z"]).to_pandas()
    fid = d["flight_id"].astype(np.int64).to_numpy()
    t, E, N, zz = (d[c].to_numpy(float) for c in ("t", "E", "N", "z"))
    cuts = np.r_[0, np.flatnonzero(fid[1:] != fid[:-1]) + 1, len(fid)]
    z_ = S["z"]
    tr_f, tr_n, tr_z = [], [], []
    keep, cf, c0_, c1_ = [], [], [], []
    for a0, a1 in zip(cuts[:-1], cuts[1:]):
        f = int(fid[a0])
        if f not in S["row"]:
            continue
        lo, hi = v2._slice(z_["span_f"], f)
        if hi == lo:
            continue
        tt = t[a0:a1]
        ok = (tt >= z_["span_t0"][lo]) & (tt < z_["span_t1"][lo])
        b = np.floor(tt / v2.TRACK_S)
        first = np.r_[True, b[1:] != b[:-1]] & ok
        tr_f.append(f)
        tr_n.append(int(first.sum()))
        tr_z.append(zz[a0:a1][first].astype(np.float32))
        c0, c1 = v2._slice(z_["climb_f"], f)
        if c1 > c0:
            keep.append(np.arange(a0, a1))
            cf.append(np.full(c1 - c0, len(keep) - 1, np.int64))
            c0_.append(np.arange(c0, c1))
    p1 = np.load(v2.CACHE / "pass1" / f"g{g:04d}.npz")
    assert np.array_equal(p1["tr_f"], np.array(tr_f, np.int64)) and np.array_equal(p1["tr_n"], np.array(tr_n, np.int64)), f"row group {g}: the tracks of pass 1 and pass 2 differ"
    out = {"tr_z": np.concatenate(tr_z) if tr_z else np.zeros(0, np.float32)}
    if keep:
        idx = np.concatenate(keep)
        code = np.repeat(np.arange(len(keep)), [len(k) for k in keep])
        ci = np.concatenate(c0_)
        c_code = np.concatenate(cf)
        tk = t[idx]
        key = code * 1e7
        o = np.argsort(key + tk, kind="stable") if np.any(np.diff(key + tk) < 0) else slice(None)
        dz, span, dz3, span3, ok = climb_geometry(code[o], tk[o], zz[idx][o], E[idx][o], N[idx][o], c_code, z_["climb_t0"][ci], z_["climb_t1"][ci])
        out.update(cg_f=z_["climb_f"][ci], cg_t0=z_["climb_t0"][ci], cg_dz=dz.astype(np.float32), cg_span=span.astype(np.float32), cg_dz3=dz3.astype(np.float32), cg_span3=span3.astype(np.float32), cg_ok=ok)
    else:
        out.update(cg_f=np.zeros(0, np.int64), cg_t0=np.zeros(0), cg_dz=np.zeros(0, np.float32), cg_span=np.zeros(0, np.float32), cg_dz3=np.zeros(0, np.float32), cg_span3=np.zeros(0, np.float32), cg_ok=np.zeros(0, bool))
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    tmp.rename(path)
    return g, len(tr_f)


def pass2(workers, limit=None):
    import pyarrow.parquet as pq

    (CACHE / "pass2").mkdir(parents=True, exist_ok=True)
    n = pq.ParquetFile(v2.VIEWER / "fixes.parquet").metadata.num_row_groups
    todo = list(range(n))[:limit] if limit else list(range(n))
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(workers, initializer=v2._init) as ex:
        for _ in ex.map(pass2_group, todo, chunksize=1):
            done += 1
            if done % 50 == 0 or done == len(todo):
                print(f"pass2 {done}/{len(todo)} row groups, {time.time() - t0:.0f} s", flush=True)


def climb_table():
    """The climb phases of the gate's flights (prep.npz, sorted by (flight, start)) with their geometry from pass 2 (NaN where missing): DataFrame f, t0, t1, dz, span, dz3, span3."""
    z = np.load(v2.CACHE / "prep.npz")
    c = pd.DataFrame({"f": z["climb_f"], "t0": z["climb_t0"], "t1": z["climb_t1"]})
    parts = []
    for p in sorted((CACHE / "pass2").glob("g*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        q = np.load(p)
        if len(q["cg_f"]):
            parts.append(pd.DataFrame({"f": q["cg_f"], "t0": q["cg_t0"], "dz": q["cg_dz"], "span": q["cg_span"], "dz3": q["cg_dz3"], "span3": q["cg_span3"], "ok": q["cg_ok"]}))
    g = pd.concat(parts, ignore_index=True)
    g = g.sort_values("ok", ascending=False, kind="stable").drop_duplicates(["f", "t0"])  # a climb cut by a row group: keep the piece that has its fixes
    c = c.merge(g, on=["f", "t0"], how="left")
    bad = ~c["ok"].fillna(False).astype(bool)
    for k in ("dz", "span", "dz3", "span3"):
        c.loc[bad, k] = np.nan
    return c.drop(columns="ok")


# --- the classes and the outcomes (vectorised over the arrivals of a batch) -------------------------------------------------------------------

def count_in(keys, lo_key, hi_key):
    """Number of entries of the sorted `keys` in [lo_key, hi_key)."""
    return np.searchsorted(keys, hi_key, side="left") - np.searchsorted(keys, lo_key, side="left")


def classify(grp, pilot, t, climb, a_grp, a_pilot, a_t, pre, past=PAST_S):
    """Class (OCC, REC, COLD, MIX) of the arrivals (a_grp, a_pilot, a_t; the group = hotspot x day, t in s of the day) from the track points inside the discs (grp, pilot, t, climb): points of the arrival's own pilot
    do not count. Windows: [a_t - pre, a_t) for occupied and mixed, [a_t - past, a_t - pre) for recent."""
    npil = int(max(pilot.max(initial=0), a_pilot.max(initial=0))) + 1
    kg = grp.astype(np.int64) * BIG + t
    kp = (grp.astype(np.int64) * npil + pilot) * BIG + t
    o, op = np.argsort(kg, kind="stable"), np.argsort(kp, kind="stable")
    kg, kp = kg[o], kp[op]
    cm = climb
    kgc, kpc = (grp[cm].astype(np.int64) * BIG + t[cm]), ((grp[cm].astype(np.int64) * npil + pilot[cm]) * BIG + t[cm])
    kgc, kpc = np.sort(kgc, kind="stable"), np.sort(kpc, kind="stable")
    qg = a_grp.astype(np.int64) * BIG
    qp = (a_grp.astype(np.int64) * npil + a_pilot) * BIG

    def other(kg_, kp_, w0, w1):  # points of other pilots in the relative window [a_t - w0, a_t - w1)
        return count_in(kg_, qg + a_t - w0, qg + a_t - w1) - count_in(kp_, qp + a_t - w0, qp + a_t - w1)

    present, climbing, recent = other(kg, kp, pre, 0.0) > 0, other(kgc, kpc, pre, 0.0) > 0, other(kgc, kpc, past, pre) > 0
    return np.where(climbing, OCC, np.where(present, MIX, np.where(recent, REC, COLD))).astype(np.int8)


def occupant_z(grp, pilot, t, z, climb, a_grp, a_pilot, a_t, pre, tries=30):
    """z of the last climbing point of another pilot in [a_t - pre, a_t) inside the same group (NaN where none; the search steps back over the arrival's own pilot's points)."""
    cm = np.flatnonzero(climb)
    key = grp[cm].astype(np.int64) * BIG + t[cm]
    o = np.argsort(key, kind="stable")
    key, cm = key[o], cm[o]
    q = a_grp.astype(np.int64) * BIG
    lo = np.searchsorted(key, q + a_t - pre, side="left")
    i = np.searchsorted(key, q + a_t, side="left") - 1
    out = np.full(len(a_t), np.nan)
    live = i >= lo
    for _ in range(tries):
        idx = np.flatnonzero(live)
        if not len(idx):
            break
        pt = cm[i[idx]]
        mine = pilot[pt] == a_pilot[idx]
        out[idx[~mine]] = z[pt[~mine]]
        live[idx[~mine]] = False
        i[idx[mine]] -= 1
        live[idx] &= i[idx] >= lo[idx]
    return out


def visits(grp, flight, t, climb, first):
    """Arrival mask of points sorted by (group, flight, t): the first point of a flight in a group, or a point more than REVISIT_S after the previous one, not in a climb, and more than 1 s after the first track
    point of its flight (as v2_gate.arrivals and run_b)."""
    new = np.r_[True, (grp[1:] != grp[:-1]) | (flight[1:] != flight[:-1]) | (t[1:] - t[:-1] > v2.REVISIT_S)]
    return new & ~climb & (t > first + 1.0)


def climb_starts(grp, flight, tf, climb):
    """Mask of the points sorted by (group, flight, t) that start a climb inside the disc: in a climb, the previous point of the same flight and group at most NEXT_GAP_S before is not."""
    prev_ok = np.r_[False, (grp[1:] == grp[:-1]) & (flight[1:] == flight[:-1]) & (tf[1:] - tf[:-1] <= NEXT_GAP_S)]
    prev_c = np.r_[False, climb[:-1]]
    return climb & prev_ok & ~prev_c


def next_start(key_starts, a_key, within=FOUND_S):
    """Index into `key_starts` (the sorted keys of the climb starts, key = (group, flight) code * BIG + t of the day) of the first start of the same group and flight after the arrival with key `a_key` and at most
    `within` + NEXT_GAP_S s later, else -1 (a start of another group or flight is at least BIG - 1.2e5 s away)."""
    if not len(key_starts):
        return np.full(len(a_key), -1)
    j = np.searchsorted(key_starts, a_key, side="right")
    jj = np.minimum(j, len(key_starts) - 1)
    return np.where((j < len(key_starts)) & (key_starts[jj] - a_key <= within + NEXT_GAP_S), jj, -1)


def outcomes_of(a_fid, a_tf, a_x, a_y, s_fid, s_tf, climbs, last_tf, full):
    """The outcomes of arrivals (flight id, flight-clock time, position) given the first climb start after each (flight id and time of the start track point; s_fid = -1 where none), the climb table and the
    last track time of each flight (`last_tf`, aligned with `full['ids']`), `full` = the whole tracks of the batch sorted by (flight, t): dict ids (unique flight ids), key (code * BIGF + t), flight (id of each
    point), tf, x, y. Returns a dict of arrays: found (1, 0, NaN where the flight ends before t + FOUND_S), t_climb, rate3, dz, speed (km/h; NaN where the flight ends)."""
    n = len(a_fid)
    res = {k: np.full(n, np.nan) for k in OUTCOMES}
    li = np.searchsorted(full["ids"], a_fid)
    seen = last_tf[li] >= a_tf + FOUND_S
    ck = climbs["f"].to_numpy() * BIGF + climbs["t0"].to_numpy()
    has = s_fid >= 0
    j = np.searchsorted(ck, np.where(has, s_fid, 0) * BIGF + s_tf + 0.05, side="right") - 1
    j = np.clip(j, 0, len(ck) - 1)
    c_ok = has & (climbs["f"].to_numpy()[j] == s_fid) & (climbs["t1"].to_numpy()[j] > s_tf - 0.05)
    cs0 = climbs["t0"].to_numpy()[j]
    found = c_ok & (cs0 - a_tf <= FOUND_S) & (cs0 > a_tf - 0.05)
    res["found"] = np.where(seen, found.astype(float), np.nan)
    f = found & seen
    res["t_climb"] = np.where(f, cs0 - a_tf, np.nan)
    span3, dz3, dz = (climbs[k].to_numpy()[j] for k in ("span3", "dz3", "dz"))
    res["rate3"] = np.where(f & (span3 >= MIN_RATE_SPAN_S), dz3 / np.maximum(span3, 1e-9), np.nan)
    res["dz"] = np.where(f, dz, np.nan)
    q = li * BIGF + a_tf + SPEED_S
    i = np.searchsorted(full["key"], q, side="left")
    c1, c2 = np.clip(i - 1, 0, len(full["key"]) - 1), np.clip(i, 0, len(full["key"]) - 1)
    c = np.where(np.abs(full["key"][c1] - q) <= np.abs(full["key"][c2] - q), c1, c2)
    dt = full["tf"][c] - a_tf
    ok = (full["flight"][c] == a_fid) & (np.abs(dt - SPEED_S) <= NEXT_GAP_S)
    res["speed"] = np.where(ok, np.hypot(full["x"][c] - a_x, full["y"][c] - a_y) / np.maximum(dt, 1.0) * 3.6, np.nan)
    return res


# --- stage 1: the arrivals of a batch of days ---------------------------------------------------------------------------------------------------------

def read_tracks(wanted):
    """The 5 s tracks of the flights `wanted` (flight ids) from the pass-1 and pass-2 chunks: dict flight, tf (s of the flight clock), x, y, c (climb), z; sorted by (flight, tf)."""
    want = np.asarray(sorted(wanted), np.int64)
    parts = {k: [] for k in ("flight", "tf", "x", "y", "c", "z")}
    for f in sorted((v2.CACHE / "pass1").glob("g*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        ids, cnt = z["tr_f"], z["tr_n"]
        sel = np.isin(ids, want)
        if not sel.any():
            continue
        m = np.repeat(sel, cnt)
        z2 = np.load(CACHE / "pass2" / f.name)
        parts["flight"].append(np.repeat(ids, cnt)[m])
        for k, name in (("tf", "tr_t"), ("x", "tr_x"), ("y", "tr_y"), ("c", "tr_c")):
            parts[k].append(z[name][m])
        parts["z"].append(z2["tr_z"][m])
    out = {k: np.concatenate(v) for k, v in parts.items()}
    o = np.lexsort((out["tf"], out["flight"]))
    return {k: v[o] for k, v in out.items()}


def batch_arrivals(code, days, h, fl, climbs, variants=VARIANTS):
    """{variant: (DataFrame of the arrivals of the batch with class and outcomes, counts)} for the paragliders of terrain `code` whose flight starts on one of the UTC `days`."""
    from scipy.spatial import cKDTree

    sub = fl[(fl["terr"] == code) & fl["day"].isin(days)]
    P = read_tracks(sub.index.to_numpy())
    fid = P["flight"]
    uid = np.unique(fid)
    li = np.searchsorted(uid, fid)
    s = sub.reindex(uid)
    utc0, day, pilot = s["utc0"].to_numpy()[li], s["day"].to_numpy()[li], s["pilot"].to_numpy()[li]
    tf = P["tf"].astype(np.float64)
    utc = tf + utc0
    trel = utc - day * 86400.0
    cut = np.r_[0, np.flatnonzero(fid[1:] != fid[:-1]) + 1, len(fid)]
    first_utc = np.repeat(utc[cut[:-1]], np.diff(cut))
    last_tf = tf[cut[1:] - 1]
    full = {"ids": uid, "key": li * BIGF + tf, "flight": fid, "tf": tf, "x": P["x"].astype(np.float64), "y": P["y"].astype(np.float64)}
    hh = h[h["terr"] == code]
    tree = cKDTree(hh[["x", "y"]].to_numpy())
    dist, jh = tree.query(np.c_[P["x"], P["y"]], distance_upper_bound=300.0)
    hot_all = np.where(np.isfinite(dist), hh.index.to_numpy()[np.minimum(jh, len(hh) - 1)], -1)
    day0 = int(fl["day"].min())
    res = {}
    for name, (R, pre) in variants.items():
        ins = np.flatnonzero(dist <= R)
        gk = hot_all[ins].astype(np.int64) * DAY_RANGE + (day[ins] - day0)
        o = ins[np.lexsort((tf[ins], fid[ins], gk))]
        gk = hot_all[o].astype(np.int64) * DAY_RANGE + (day[o] - day0)
        grp = np.unique(gk, return_inverse=True)[1].ravel().astype(np.int64)
        fc = np.unique(fid[o], return_inverse=True)[1].ravel().astype(np.int64)
        pc = np.unique(pilot[o], return_inverse=True)[1].ravel().astype(np.int64)
        c = P["c"][o]
        tr_, tf_, ut = trel[o], tf[o], utc[o]
        a = np.flatnonzero(visits(grp, fc, ut, c, first_utc[o]))
        cls = classify(grp, pc, tr_, c, grp[a], pc[a], tr_[a], pre)
        zocc = occupant_z(grp, pc, tr_, P["z"][o], c, grp[a], pc[a], tr_[a], pre)
        z_a = P["z"][o][a]
        ab = np.where((cls == OCC) & np.isfinite(zocc), (zocc > z_a).astype(np.int8), -1).astype(np.int8)
        nfc = int(fc.max(initial=0)) + 1
        key = (grp * nfc + fc) * BIG + tr_
        st = np.flatnonzero(climb_starts(grp, fc, tf_, c))
        j = next_start(key[st], key[a])
        s_idx = np.where(j >= 0, st[np.maximum(j, 0)], -1)
        o_s = np.maximum(s_idx, 0)
        out = outcomes_of(fid[o][a], tf_[a], P["x"][o][a], P["y"][o][a], np.where(s_idx >= 0, fid[o][o_s], -1), tf_[o_s], climbs, last_tf, full)
        df = pd.DataFrame({"set": gk[a], "hot": hot_all[o][a], "day": day[o][a], "flight": fid[o][a], "t": ut[a], "cls": cls, "ab": ab, "z": z_a, **{k: v.astype(np.float32) for k, v in out.items()}})
        counts = {"arrivals": int(len(df)), **{n: int((cls == k).sum()) for n, k in (("occupied", OCC), ("recent", REC), ("cold", COLD), ("mixed", MIX))}}
        df = df[df["cls"] != MIX]
        ns = np.unique(df["set"].to_numpy(), return_inverse=True)[1].ravel()
        n_set = int(ns.max(initial=-1)) + 1
        has = [np.bincount(ns, (df["cls"].to_numpy() == k), minlength=n_set) > 0 for k in (OCC, REC, COLD)]
        hab = [np.bincount(ns, (df["ab"].to_numpy() == k), minlength=n_set) > 0 for k in (0, 1)]
        keep = ((has[0].astype(int) + has[1] + has[2]) >= 2) | (hab[0] & hab[1])
        df = df[keep[ns]].reset_index(drop=True)
        counts["arrivals_in_sets"] = int(len(df))
        res[name] = (df, counts)
    return res


def arrivals_step(terrain, n_batches, force=False):
    """Stage 1 for one terrain: batches of days, parts written to CACHE/arrivals/<variant>_<T>_<b>.parquet and a counts file; resumable."""
    (CACHE / "arrivals").mkdir(parents=True, exist_ok=True)
    fl = pd.read_parquet(v2.CACHE / "flights.parquet").set_index("flight_id")
    fl["day"] = (fl["utc0"] // 86400).astype(np.int64)
    h = pd.read_parquet(v2.OUT / "hotspots.parquet")
    climbs = climb_table()
    code = TERR[terrain]
    days = fl.loc[fl["terr"] == code, "day"]
    t0 = time.time()
    for b, dset in enumerate(v2.date_batches(days, n_batches)):
        if all((CACHE / "arrivals" / f"{v}_{terrain}_{b:03d}.parquet").exists() for v in VARIANTS) and not force:
            continue
        res = batch_arrivals(code, dset, h, fl, climbs)
        for v, (df, counts) in res.items():
            df.to_parquet(CACHE / "arrivals" / f"{v}_{terrain}_{b:03d}.parquet")
            (CACHE / "arrivals" / f"{v}_{terrain}_{b:03d}.json").write_text(json.dumps(counts))
        print(f"{terrain} batch {b + 1}/{n_batches}: {res['full'][1]}, {time.time() - t0:.0f} s", flush=True)


def read_arrivals(terrain, variant):
    """(DataFrame of the arrivals kept, counts per class summed over the batches) of a terrain and variant."""
    parts = sorted((CACHE / "arrivals").glob(f"{variant}_{terrain}_*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    cs = [json.loads(p.with_suffix(".json").read_text()) for p in parts]
    return df, {k: sum(c[k] for c in cs) for k in cs[0]}


# --- stage 2: the contrasts within sets and the bootstrap ----------------------------------------------------------------------------------------

def side_of(df, kind, a, b):
    """0/1 side of each arrival for a contrast (1 = the first class `a`, 0 = `b`), -1 outside; kind 'cls' reads the class, 'ab' reads the above/below code within the occupied."""
    x = df["cls"].to_numpy() if kind == "cls" else np.where(df["cls"].to_numpy() == OCC, df["ab"].to_numpy(), -9)
    return np.where(x == a, 1, np.where(x == b, 0, -1)).astype(np.int8)


def units_of(df, side, frow):
    """Units of a contrast: arrivals of the same set, side and flight, with the number and the sum of each outcome: dict set (dense, only the sets that hold both sides), side, frow, n (outcomes x units),
    sy (outcomes x units), sets (number)."""
    m = side >= 0
    d = pd.DataFrame({"set": df["set"].to_numpy()[m], "side": side[m], "frow": frow[m]})
    for k in OUTCOMES:
        v = df[k].to_numpy(float)[m]
        d["n_" + k] = np.isfinite(v).astype(float)
        d["s_" + k] = np.where(np.isfinite(v), v, 0.0)
    u = d.groupby(["set", "side", "frow"], sort=True).sum().reset_index()
    both = u.groupby("set")["side"].agg(["min", "max"])
    u = u[u["set"].isin(both.index[(both["min"] == 0) & (both["max"] == 1)])]
    dense = np.unique(u["set"].to_numpy(), return_inverse=True)[1].ravel()
    return {"set": dense, "side": u["side"].to_numpy().astype(np.int64), "frow": u["frow"].to_numpy(), "n": np.array([u["n_" + k].to_numpy() for k in OUTCOMES]),
            "sy": np.array([u["s_" + k].to_numpy() for k in OUTCOMES]), "sets": int(dense.max(initial=-1)) + 1}


def set_estimates(U, w):
    """Per outcome: the average over the sets of the difference of the side means (side 1 minus side 0), each set weighted by its weighted valid arrivals of both sides; also the two side means over the same sets and the
    number of sets used. `w` = weight of each unit's flight (one value per unit; the arrivals of a unit share it)."""
    ns = U["sets"]
    idx = U["set"] * 2 + U["side"]
    est, m1, m0 = (np.full(len(OUTCOMES), np.nan) for _ in range(3))
    nset = np.zeros(len(OUTCOMES), int)
    for k in range(len(OUTCOMES)):
        sn = np.bincount(idx, U["n"][k] * w, minlength=2 * ns).reshape(ns, 2)
        sy = np.bincount(idx, U["sy"][k] * w, minlength=2 * ns).reshape(ns, 2)
        ok = (sn > 0).all(1)
        if not ok.any():
            continue
        mean = sy[ok] / sn[ok]
        W = sn[ok].sum(1)
        est[k] = (W * (mean[:, 1] - mean[:, 0])).sum() / W.sum()
        m1[k], m0[k] = (W * mean[:, 1]).sum() / W.sum(), (W * mean[:, 0]).sum() / W.sum()
        nset[k] = int(ok.sum())
    return est, m1, m0, nset


def contrast_table(df, tw_w, n_boot, frow):
    """{contrast: {outcome: {est, band, mean_1, mean_0, sets, n_1, n_0}}} for the arrivals `df` (one terrain and variant), `tw_w(b)` = flight weights of draw b (over the flights `frow` indexes), n_boot draws."""
    out = {}
    for key, (label, kind, a, b) in CONTRASTS.items():
        U = units_of(df, side_of(df, kind, a, b), frow)
        if U["sets"] == 0:
            out[key] = {"label": label, "sets": 0}
            continue
        est, m1, m0, nset = set_estimates(U, np.ones(len(U["set"])))
        draws = np.empty((n_boot, len(OUTCOMES)))
        for i in range(n_boot):
            draws[i] = set_estimates(U, tw_w(i)[U["frow"]])[0]
        lo, hi = fz.band(draws)
        out[key] = {"label": label, "sets": U["sets"], **{k: {"est": float(est[j]), "band": [float(lo[j]), float(hi[j])], "mean_1": float(m1[j]), "mean_0": float(m0[j]), "sets": int(nset[j]),
                                                              "n_1": int((U["n"][j] * (U["side"] == 1)).sum()), "n_0": int((U["n"][j] * (U["side"] == 0)).sum())} for j, k in enumerate(OUTCOMES)}}
    return out


def estimate_step(terrains, n_boot=None):
    from analyses.motion.unified import relief80_common as rc

    n_boot = n_boot or fz.nboot(200)
    fl = pd.read_parquet(v2.CACHE / "flights.parquet").sort_values("flight_id").reset_index(drop=True)
    tw = rc.TwoWay(pd.DataFrame({"pilot": fl["pilot"].to_numpy(), "date": fl["date"].to_numpy(), "flight_id": fl["flight_id"].to_numpy()}), n_boot=n_boot)
    ids = fl["flight_id"].to_numpy()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / ("thermal.json" if fz.FREEZE else "thermal_lab.json")
    res = json.loads(path.read_text()) if path.exists() else {}
    res["params"] = {"band": f"{fz.LEVEL}% percentile band of the pigeonhole bootstrap ({'x'.join(fz.FACTORS)})", "n_boot": n_boot, "freeze": fz.FREEZE, "factors": list(fz.FACTORS), "past_s": PAST_S,
                     "found_s": FOUND_S, "speed_s": SPEED_S, "rate_s": RATE_S, "variants": {k: list(v) for k, v in VARIANTS.items()}, "outcomes": OUTCOMES, "contrasts": {k: v[0] for k, v in CONTRASTS.items()},
                     "arrivals": str(CACHE / "arrivals"), "hotspots": str(v2.OUT / "hotspots.parquet")}
    fz.stamp(res, "relief80 paragliders, hotspot arrivals (groups v2, part B)", departure=None)
    for terrain in terrains:
        t0 = time.time()
        for variant, src, drop2020 in (("full", "full", False), ("s200", "s200", False), ("no2020", "full", True)):
            node = res.setdefault(terrain, {})
            if variant in node and not os.environ.get("V8_REDO"):
                continue
            df, counts = read_arrivals(terrain, src)
            if drop2020:
                df = df[pd.to_datetime(df["day"].to_numpy() * 86400, unit="s").year != 2020].reset_index(drop=True)
            frow = np.searchsorted(ids, df["flight"].to_numpy())
            node[variant] = {"counts_all": counts, "arrivals_kept": int(len(df)), "descriptive_only": terrain == "LL", "contrasts": contrast_table(df, tw.w, n_boot, frow)}
            path.write_text(json.dumps(res))
            print(f"{terrain} {variant}: {time.time() - t0:.0f} s", flush=True)
    print("written", path)


# --- the figure ----------------------------------------------------------------------------------------------------------------------------------

NAME = {"found": "climb found within 5 min (share)", "t_climb": "time to the climb start (s)", "rate3": "climb rate, first 3 min (m/s)", "dz": "height gained in the climb (m)", "speed": "net speed over 2000 s (km/h)"}
SERIES = {"oc": ("occupied - cold", "G-S", "o"), "or": ("occupied - recent", "G-A", "s"), "rc": ("recent - cold", "A-S", "D")}


def figure_step():
    from matplotlib import pyplot as plt

    from analyses.motion import figstyle as fs
    from common import palette

    path = OUT_DIR / ("thermal.json" if (OUT_DIR / "thermal.json").exists() else "thermal_lab.json")
    res = json.loads(path.read_text())
    fs.apply(7)
    fig, axes = plt.subplots(1, len(OUTCOMES), figsize=(7.08, 2.9), sharey=True, gridspec_kw=dict(wspace=0.12))
    rows = [("HM", True), ("LM", True), ("LL", False)]
    ypos = {t: -4.2 * i for i, (t, _) in enumerate(rows)}
    for ax, k in zip(axes, OUTCOMES):
        ax.axvline(0, color=fs.GUIDE, lw=0.6, zorder=0)
        for t, full in rows:
            node = res.get(t, {}).get("full", {}).get("contrasts", {})
            for i, (c, (lab, col, mk)) in enumerate(SERIES.items()):
                d = node.get(c, {}).get(k)
                if not d:
                    continue
                yy, color = ypos[t] - i, palette.GAP[col]
                ax.plot(d["band"], [yy, yy], color=color, lw=1.1, solid_capstyle="butt", zorder=2)
                ax.plot([d["est"]], [yy], marker=mk, ms=3.6, mfc=color if full else "white", mec=color, mew=0.9, ls="", zorder=3)
            d = node.get("ab", {}).get(k)
            if d and full:
                yy = ypos[t] - 3
                ax.plot(d["band"], [yy, yy], color="#7f7f7f", lw=1.1, solid_capstyle="butt")
                ax.plot([d["est"]], [yy], marker="^", ms=3.6, mfc="white", mec="#7f7f7f", mew=0.9, ls="")
        ax.set_title(NAME[k].replace(" (", "\n("), fontsize=6.3)
        xs = [v for t in ("HM", "LM") for c in ("oc", "or", "rc", "ab") for v in res.get(t, {}).get("full", {}).get("contrasts", {}).get(c, {}).get(k, {}).get("band", [])]
        if xs:  # the limits follow the two terrains in full; a lowland band that leaves the panel is cut at the edge
            lim = max(abs(min(xs)), abs(max(xs))) * 1.15
            ax.set_xlim(-lim, lim)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=6)
    axes[0].set_yticks([ypos[t] - 1.5 for t, _ in rows])
    axes[0].set_yticklabels(["high mountains", "low mountains", "lowland (descriptive,\nbands cut at the edge)"], fontsize=6.5)
    axes[0].set_ylim(ypos["LL"] - 4.0, 0.8)
    handles = [plt.Line2D([], [], color=palette.GAP[col], marker=mk, ms=3.6, lw=1.1, label=lab) for lab, col, mk in SERIES.values()]
    handles.append(plt.Line2D([], [], color="#7f7f7f", marker="^", ms=3.6, mfc="white", lw=1.1, label="occupant above - below (within occupied)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, -0.04))
    level = res["params"]["band"].split("%")[0]
    fig.suptitle(f"Arriving at a thermal that another pilot marks: within hotspot and day, {level}% bands (three-factor bootstrap)", fontsize=7.5, y=1.02)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.86, bottom=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"thermal_forest.{ext}", dpi=200)
    print("wrote", OUT_DIR / "thermal_forest.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["pass2", "arrivals", "estimate", "figure"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--terrain", nargs="+", default=["LL", "LM", "HM"])
    ap.add_argument("--batches", type=int, default=None)
    args = ap.parse_args()
    if args.step == "pass2":
        pass2(args.workers, args.limit)
    elif args.step == "arrivals":
        for t in args.terrain:
            arrivals_step(t, args.batches or {"LL": 2, "LM": 4, "HM": 16}[t])
    elif args.step == "estimate":
        estimate_step(args.terrain)
    else:
        figure_step()


if __name__ == "__main__":
    main()


