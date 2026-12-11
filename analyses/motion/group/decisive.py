"""Decisive tests of the groups paper (answer to the adversarial review story/groups/judges/judges_groups_v5/attack.md: H1, H2, H4, M2, M3; written 2026-12-11).

Everything reuses the engine of v4.py / v6_past.py (same windows, weights, pigeonhole bootstrap pilot x day x site, 1000 draws, 95% band) and writes ONE new JSON,
out/[freeze/]relief80_groups_decisive.json (the frozen JSONs are not touched), plus the gap draws of every cell (relief80_groups_decisive_draws.npz) so that differences between
designs are taken on the SAME draws. Cells already in the JSON are skipped (resumable).

  t1  H2, eligibility of the past-only label. The frozen estimate keeps only flights with both a G_D and an A_D window (v4.paired_idx) and windows exist only in flights with group time
      (itt_windows.py), so who is eligible depends on the future. Variants, per L, terrain, D (weights `full` of v6_past, G_D, A_D as v6_past):
        ref      the frozen estimate (paired), recomputed here (checked against relevant JSON by the test)
        nopair   all windows of the ITT cache, no pairing of flights (same weights)
        afc      A_D windows only AFTER the pilot's first contact (any raw pair interval of the identification that has started by t), no pairing: both labels then
                 condition on having met somebody, which is known at t
        lag240   the label read 240 s before t (G_D: one interval covers [t - D - 240, t - 240]; A_D: none overlaps it), paired: the contact rule looks at most 240 s ahead (see t4)
  t2  H4, known-null. Look-ahead designs on contacts where company is impossible, against the same designs on the real contacts. Frames of contacts: real (the raw pair intervals of the
      identification), plc (the time-shifted null pairs, placebo_contacts.py: few long intervals by construction, little power), near (near-miss pairs of near_miss_contacts.py: the same
      places 20-60 min apart, more intervals). "Lasting contact" = an interval of the frame whose duration is at least tau (tau* = 2285 s `tstar`, and 1200 s `t20`, which has the power).
      The placebo and near windows are alone for the whole window in reality (stretch label A at t, no real contact of any duration in [t, t + L]).
        d2   design 2 (label by the lasting contact that holds t, window followed whatever happens), weights position x hour (as v4 test 1):
               old       the frozen label (stretch G / A), recomputed (the pipeline check)
               real_*    G: t inside a real interval lasting tau; A: alone (stretch A) and in no such interval
               plc_*, near_*   G: t inside a placebo / near-miss interval lasting tau; A: no such interval holds t (both among the real-alone, clean windows)
        d1c  the mechanism of design 1 (a window is kept only while the contact lasts) on the windows of the ITT cache (the "contained" bridge of v4 test 1): G: [t, t + L] inside one lasting
             interval of the frame (and, for placebo / near, inside the pilot's real alone stretch); A: [t, t + L] stays in the real stretch A and meets no lasting interval of the frame;
             weights position x hour. `old` = the frozen q0.1_contained.
  t3  H1, paired differences on the same draws: look-ahead estimate - past-only estimate (design 2 = d2 old, from L = 1000, 2000, 4000; design 1 = the v3 windows cut inside the stretches,
      position weights, L = 1000, 2000) against ref at D = 10, 20, 38.1 min, same L.
  t4  M3 / M2. `near_past`: the near-miss label rebuilt from the past only (the rows of near_miss_contacts where the OTHER pilot passed earlier: the odd rows of the cache, the pilot j at its
      own clock on + r of the pair (i, j, r)), v6_near.py otherwise (HM and the other terrains, L = 2000, D = 10, 20; alpha* only: GA, PA, GP). The look-ahead of the contact rule is read in
      methods/group-identification/contacts.py (see decisive.md).
  t5  yardstick: the relief contrast of alpha* (all flights, motion freeze relief80dep_summary.json, three-factor 95% band) at the reading lag of each L (710, 1500, 2760 s) and at the
      paper's 1000 s, and the ratios (upper band end of the past-only gap) / contrast and |look-ahead estimate| / contrast at the same lag.

    XC_FREEZE=1 XC_ITT4000=1 common/memguard.sh 4.5 uv run python -m analyses.motion.group.decisive [--L 1000 2000 4000] [--parts t1 t2 t3 t4 t5]
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")

import argparse
import copy
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.group import equal_windows as ew
from analyses.motion.group import near_miss_contacts as nm
from analyses.motion.group import placebo_contacts as pc
from analyses.motion.group import v3_windows as vw
from analyses.motion.group import v4
from analyses.motion.group import v5_class as v5
from analyses.motion.group import v6_past as v6
from analyses.motion.unified import relief80_common as rc

OUT = v4.HERE / "out" / ("freeze" if fz.FREEZE else "") / "relief80_groups_decisive.json"
DRAWS = OUT.with_name("relief80_groups_decisive_draws.npz")
MOTION_SUMMARY = v4.HERE.parent / "paper" / "out" / "freeze" / "relief80dep_summary.json"
D_S = v6.D_S  # 600, 1200, 2285 s
TAUS = {"tstar": v6.TAU_STAR_S, "t20": 1200}  # s, the duration that makes a contact "lasting"
LAG_LABEL_S = 240  # s, the look-ahead of the contact rule (see decisive.md)
SPEC_D2 = [("pos", v4.DECILES), ("hour", v4.HOUR_BINS)]  # design 2 (v4 test 1)
SPEC_D1 = [("pos", v4.DECILES)]  # design 1 (position deciles only)
NEAR_D_S = (600, 1200)
NEAR_L = 2000
READ_LAGS = {1000: 710, 2000: 1500, 4000: 2760}  # = v4.LAG_KEY, s
YARD_LAGS = (710, 1000, 1500, 2760)
TERR = v4.TERRAINS


# --- lean draws and a comparison that holds only the flights it needs -------------------------------------------------------------------------

def draw_matrix32(pilot, date, flight_id=None, n_boot=v4.N_BOOT):
    """v4.draw_matrix as float32 (rows, flights) built row by row. The weights are products of integer counts (float32 in TwoWay.w), so float32 holds them exactly: D.astype(float64) is v4.draw_matrix."""
    table = pd.DataFrame({"pilot": pilot, "date": date})
    if flight_id is not None:
        table["flight_id"] = np.asarray(flight_id)
    tw = rc.TwoWay(table, n_boot=n_boot)
    D = np.empty((n_boot + 1, len(pilot)), np.float32)
    D[0] = 1.0
    for b in range(n_boot):
        w = tw.w(b)
        D[b + 1] = w
        assert float(np.max(w)) < 2 ** 24
    return D


def compare_sub(U, ref, oth, Dm, spec, L):
    """v4.compare_alpha of the windows ref / oth with the draw matrix cut to the flights that these windows belong to (the weights of a flight do not depend on the others: same numbers, less memory).
    Returns (JSON dict or None, draws or None)."""
    if not len(ref) or not len(oth):
        return None, None
    cells = np.unique(np.r_[U.cell[ref], U.cell[oth]])
    Dsub = Dm[:, cells].astype(np.float64)
    V = copy.copy(U)
    cell = np.zeros_like(U.cell)
    idx = np.r_[ref, oth]
    cell[idx] = np.searchsorted(cells, U.cell[idx])
    V.cell = cell
    return v4.compare_alpha(V, ref, oth, Dsub, spec, L)


def cell_result(r, draws):
    """The numbers of one comparison kept in the JSON: counts, Kish ESS (flights), gap / alpha of both sides of the flight object at the key lag, weighted and raw; and the draws of the weighted gap."""
    if r is None:
        return {"counts": None, "gap": None}, None
    out = {"counts": r["counts"], "ess_flights_point": r["ess_A_reweighted"]["flights"]["point"], "gap": None}
    if r.get("key"):
        k = r["key"]["flight"]
        out.update({"lag": r["key"]["lag"], "gap": k["w"]["gap"], "gap_raw": k["raw"]["gap"], "alpha_G": k["w"]["alpha_G"], "alpha_A": k["w"]["alpha_A"]})
    return out, (None if not draws else np.asarray(draws["flight"]["w"]["gap"], float))


# --- contacts: overlap, lasting intervals, first contact, near-miss from the past ---------------------------------------------------------------------

def overlaps(c, cell, a, b):
    """True where an interval of the Contacts `c` (merge=False) overlaps [a, b] of the pilot `cell` (arrays)."""
    cell = np.asarray(cell, np.int64)
    if not len(c.on):
        return np.zeros(cell.shape, bool)
    k = np.searchsorted(c.on, cell * v6.BIG + np.asarray(b, float), side="left") - 1
    return (k >= 0) & (c.off[np.maximum(k, 0)] > cell * v6.BIG + np.asarray(a, float))


def lasting_contacts(frame, ft, tau, drop_overlap_with=None):
    """Contacts (v6.Contacts, pair level) of the intervals of `frame` (flight_id, on, off) that last at least `tau` s; with `drop_overlap_with` (Contacts of all real intervals) the intervals that
    overlap any real contact of their pilot are left out."""
    f = frame[(frame["off"] - frame["on"]) >= tau]
    if drop_overlap_with is not None and len(f):
        cell = ft["cell"].reindex(f["flight_id"]).to_numpy()
        known = ~np.isnan(cell)
        hit = np.zeros(len(f), bool)
        hit[known] = overlaps(drop_overlap_with, cell[known].astype(np.int64), f["on"].to_numpy()[known], f["off"].to_numpy()[known])
        f = f[~hit]
    return v6.contacts_of(f, ft)


def first_contact_utc(frame, ft):
    """Array over the cells of the flight table: UTC second at which the pilot's first raw contact interval starts (inf: never in contact)."""
    first = np.full(len(ft), np.inf)
    cell = ft["cell"].reindex(frame["flight_id"]).to_numpy()
    known = ~np.isnan(cell)
    np.minimum.at(first, cell[known].astype(np.int64), frame["on"].to_numpy(float)[known])
    return first


def earlier_rows(rows):
    """The rows of a near-miss date (near_miss_contacts.near_with_times: one row for the pilot i, then one for the pilot j at its own clock on + r, per interval, in this order) in which the
    OTHER pilot passed r earlier: the odd rows. `rows` is the DataFrame as pickled (both disciplines, so the parity holds); only para rows are returned."""
    assert len(rows) % 2 == 0
    out = rows.iloc[1::2]
    return out[out["disc"] == "para"]


def near_earlier_frame():
    """DataFrame (as nm.read_all) of the near-miss intervals in which the other pilot passed 20-60 min earlier (a past-only P label)."""
    parts = []
    for f in sorted(nm.NEAR.glob("2*.pkl")):
        parts.append(earlier_rows(pickle.loads(f.read_bytes())["rows"]))
    return pd.concat(parts, ignore_index=True)


# --- the data of one L ------------------------------------------------------------------------------------------------------------------------

class Ctx:
    """What is shared by every L: flight table, draws, contacts, route features."""

    def __init__(self):
        self.ft = v4.flight_table()
        self.Dm = draw_matrix32(self.ft["pilot"].to_numpy(), self.ft["date"].to_numpy(), flight_id=self.ft.index.to_numpy())
        self.terr = v4.piece_terrain()
        self.dep = v5.departure_table()
        rows = self.dep.loc[self.dep["flight_id"].isin(self.ft.index), "row"].to_numpy()
        self.route = v5.coarse_routes(rows, len(self.dep))
        self.tracks = v6.coarse_tracks(rows, len(self.dep))
        self.fl_id, self.fl_t = v5.itt_departures()
        self.frame = v6.real_frame()
        self.real = v6.contacts_of(self.frame, self.ft)
        self.first = first_contact_utc(self.frame, self.ft)
        self.m = None
        self.plc_frame = self.near_frame = None
        self.lasting = {}

    def stretches(self):
        if self.m is None:
            self.m = ew.read_stretches()
        return self.m

    def frames(self, tau):
        """{"real": real lasting contacts, "plc": placebo (time-shifted null pairs), "near": near-miss (same place, 20-60 min apart)} lasting at least tau s, as Contacts."""
        if self.plc_frame is None:
            self.plc_frame, self.near_frame = pc.read_all(), nm.read_all()
        if tau not in self.lasting:
            self.lasting[tau] = {"real": lasting_contacts(self.frame, self.ft, tau), "plc": lasting_contacts(self.plc_frame, self.ft, tau), "near": lasting_contacts(self.near_frame, self.ft, tau)}
        return self.lasting[tau]


def load_L(ctx, L):
    U = v6.prepare(v4.read_itt(ctx.ft, ctx.terr, L), ctx.ft, ctx.dep, ctx.route, ctx.tracks, ctx.fl_id, ctx.fl_t)
    for k in ("dir_num", "dir_cnt", "route_L", "n_tb", "coarse_len", "tracks"):
        U.__dict__.pop(k, None)
    return U


def put_cell(res, draws, path, key, r, d):
    """res[path...][key] = numbers of the comparison; draws[...] saved under 'path/key'."""
    node = res
    for p in path:
        node = node.setdefault(str(p), {})
    out, dr = cell_result(r, d)
    node[key] = out
    if dr is not None:
        draws["/".join(map(str, path)) + "/" + key] = dr
    return out


def have(res, path, key):
    node = res
    for p in path:
        node = node.get(str(p), {})
    return key in node


def save(res, draws):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(res))
    tmp.replace(OUT)
    tmp = DRAWS.with_name(DRAWS.stem + ".tmp.npz")
    np.savez_compressed(tmp, **draws)
    tmp.replace(DRAWS)


# --- t1, t2 on the windows of one L ---------------------------------------------------------------------------------------------------------------

def run_itt(ctx, L, res, draws, parts):
    U = load_L(ctx, L)
    old = U.label[:, 0]
    base_ok = ~np.isnan(U.hour) & ~np.isnan(U.dist) & ~np.isnan(U.elapsed)
    print(f"ITT {L}: {U.n} windows", flush=True)
    if "t1" in parts:
        for D in D_S:
            U.sstr = v6.past_straightness(ctx.tracks, U.row, U.clock, D)
            t_real = ctx.real.touched(U.cell, U.utc, D)
            g = ctx.real.covered(U.cell, U.utc, D)
            a = ~t_real & (old != 2)
            ok = base_ok & (U.elapsed >= D) & ~np.isnan(U.sstr)
            a_afc = a & (U.utc >= ctx.first[U.cell])
            ok_lag = base_ok & (U.elapsed >= D + LAG_LABEL_S) & ~np.isnan(U.sstr)
            g_lag = ctx.real.covered(U.cell, U.utc - LAG_LABEL_S, D)
            a_lag = ~ctx.real.touched(U.cell, U.utc - LAG_LABEL_S, D) & (old != 2)
            for t in TERR:
                inside = ok & (U.terrain == t)
                variants = {"ref": (g, a, inside, True), "nopair": (g, a, inside, False), "afc": (g, a_afc, inside, False),
                            "lag240": (g_lag, a_lag, ok_lag & (U.terrain == t), True)}
                for name, (gg, aa, ins, paired) in variants.items():
                    path = ("t1", L, t, name)
                    if have(res, path, str(D)):
                        continue
                    t0 = time.time()
                    ri, oi = v4.paired_idx(U, gg & ins, aa & ins) if paired else (np.flatnonzero(gg & ins), np.flatnonzero(aa & ins))
                    r, dr = compare_sub(U, ri, oi, ctx.Dm, v6.SPECS["full"], L)
                    out = put_cell(res, draws, path, str(D), r, dr)
                    print(f"  t1 {L} {t} {name} D={D}: {out['counts'] and out['counts']['flights']} flights, gap {out['gap'] and round(out['gap']['value'], 4)}, {time.time() - t0:.0f} s", flush=True)
                    save(res, draws)
    if "t2" in parts:
        ok = ~np.isnan(U.hour)
        cont = U.start + L <= v4.stretch_end(ctx.stretches(), U.flight, U.start)
        clean = ~ctx.real.touched(U.cell, U.utc + L, L)  # no real contact (of any duration) in [t, t + L]: the placebo windows are alone for the whole window
        designs = {("d2", "old"): (old == 2, old == 1, SPEC_D2), ("d1c", "old"): ((old == 2) & cont, (old == 1) & cont, SPEC_D2)}
        for tau_name, tau in TAUS.items():
            fr = ctx.frames(tau)
            real = fr["real"]
            designs[("d2", "real_" + tau_name)] = (real.covered(U.cell, U.utc, 0), (old == 1) & ~real.covered(U.cell, U.utc, 0), SPEC_D2)
            designs[("d1c", "real_" + tau_name)] = (real.covered(U.cell, U.utc + L, L), (old == 1) & cont & ~real.touched(U.cell, U.utc + L, L), SPEC_D2)
            for k in ("plc", "near"):
                c = fr[k]
                designs[("d2", f"{k}_{tau_name}")] = (clean & (old == 1) & c.covered(U.cell, U.utc, 0), clean & (old == 1) & ~c.covered(U.cell, U.utc, 0), SPEC_D2)
                designs[("d1c", f"{k}_{tau_name}")] = (clean & (old == 1) & cont & c.covered(U.cell, U.utc + L, L), clean & (old == 1) & cont & ~c.touched(U.cell, U.utc + L, L), SPEC_D2)
        for t in TERR:
            inside = ok & (U.terrain == t)
            for (design, frame_name), (gg, aa, spec) in designs.items():
                path = ("t2", L, t, design)
                if have(res, path, frame_name):
                    continue
                t0 = time.time()
                ri, oi = v4.paired_idx(U, gg & inside, aa & inside)
                r, dr = compare_sub(U, ri, oi, ctx.Dm, spec, L)
                out = put_cell(res, draws, path, frame_name, r, dr)
                print(f"  t2 {L} {t} {design} {frame_name}: {out['counts'] and out['counts']['flights']} flights, gap {out['gap'] and round(out['gap']['value'], 4)}, {time.time() - t0:.0f} s", flush=True)
                save(res, draws)
    return U


def run_design1(ctx, L, res, draws):
    """Design 1 (v3 windows cut inside the stretches, position deciles) on the same draws (the point estimates are the frozen ones of equal_windows.py)."""
    plan = dict(np.load(vw.PLAN))
    U = v4.read_v3(ctx.ft, ctx.stretches(), plan, L, kinds=(0,))
    ok = ~np.isnan(U.hour)
    for t in TERR:
        path = ("t3", L, t, "d1")
        if have(res, path[:-1], "d1"):
            continue
        inside = ok & (U.terrain == t)
        ri, oi = v4.paired_idx(U, (U.population == 2) & inside, (U.population == 1) & inside)
        r, dr = compare_sub(U, ri, oi, ctx.Dm, SPEC_D1, L)
        out = put_cell(res, draws, ("t3", L, t), "d1", r, dr)
        print(f"  d1 {L} {t}: {out['counts'] and out['counts']['flights']} flights, gap {out['gap'] and round(out['gap']['value'], 4)}", flush=True)
        save(res, draws)


# --- t3: differences on the same draws -----------------------------------------------------------------------------------------------------------------

def diff_quote(a, b):
    """{"value", "band", "share_draws_positive", "excludes_zero"} of the draws a - b (row 0 the point estimate)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    q = v4.q1(d)
    q["share_draws_positive"] = float(np.mean(d[1:][np.isfinite(d[1:])] > 0))
    q["excludes_zero"] = bool(q["band"][0] > 0 or q["band"][1] < 0)
    return q


def differences(res, draws):
    for L in sorted({int(k.split("/")[1]) for k in draws if k.startswith("t1/")}):
        for t in TERR:
            node = res.setdefault("t3", {}).setdefault(str(L), {}).setdefault(t, {})
            for look, key in (("d2", f"t2/{L}/{t}/d2/old"), ("d1", f"t3/{L}/{t}/d1")):
                if key not in draws:
                    continue
                for D in D_S:
                    ref = f"t1/{L}/{t}/ref/{D}"
                    if ref in draws:
                        node.setdefault(f"{look}_minus_past", {})[str(D)] = diff_quote(draws[key], draws[ref])
            # the look-ahead estimate against the no-pairing and the after-first-contact past-only estimates
            for look, key in (("d2", f"t2/{L}/{t}/d2/old"), ("d1", f"t3/{L}/{t}/d1")):
                for var in ("nopair", "afc", "lag240"):
                    for D in D_S:
                        v = f"t1/{L}/{t}/{var}/{D}"
                        if key in draws and v in draws:
                            node.setdefault(f"{look}_minus_past_{var}", {})[str(D)] = diff_quote(draws[key], draws[v])
    return res


# --- t4: the near-miss label from the past only ----------------------------------------------------------------------------------------------------------

def run_near(ctx, res, draws):
    L = NEAR_L
    near_all = v6.contacts_of(nm.read_all(), ctx.ft)
    near_past = v6.contacts_of(near_earlier_frame(), ctx.ft)
    print(f"near-miss: {len(near_all.on)} intervals, {len(near_past.on)} with the other pilot earlier", flush=True)
    U = load_L(ctx, L)
    old = U.label[:, 0]
    base_ok = ~np.isnan(U.hour) & ~np.isnan(U.dist) & ~np.isnan(U.elapsed)
    for D in NEAR_D_S:
        U.sstr = v6.past_straightness(ctx.tracks, U.row, U.clock, D)
        t_real = ctx.real.touched(U.cell, U.utc, D)
        g = ctx.real.covered(U.cell, U.utc, D)
        ok = base_ok & (U.elapsed >= D) & ~np.isnan(U.sstr)
        for kind, near in (("near_all", near_all), ("near_past", near_past)):
            p = near.covered(U.cell, U.utc, D) & ~t_real & (old != 2)
            a = ~t_real & (old != 2) & ~near.touched(U.cell, U.utc, D)
            for t in TERR:
                inside = ok & (U.terrain == t)
                for comp, (gg, aa) in {"GA": (g, a), "PA": (p, a), "GP": (g, p)}.items():
                    if have(res, ("t4", L, t, kind, D), comp):
                        continue
                    ri, oi = v4.paired_idx(U, gg & inside, aa & inside)
                    r, dr = compare_sub(U, ri, oi, ctx.Dm, v6.SPECS["full"], L)
                    out = put_cell(res, draws, ("t4", L, t, kind, D), comp, r, dr)
                    print(f"  t4 {kind} {t} D={D} {comp}: {out['counts'] and out['counts']['flights']} flights, gap {out['gap'] and round(out['gap']['value'], 4)}", flush=True)
                    save(res, draws)


# --- t5: the yardstick -------------------------------------------------------------------------------------------------------------------------------

def contrast_quote(a, b, lag, lags):
    """a - b of two {value: [...], band: [lo, hi]} series at `lag`; the band combines the two bands as independent terrains (an approximation: they share pilots, days and sites)."""
    j = list(lags).index(lag)
    va, vb = a["value"][j], b["value"][j]
    up = np.hypot(a["band"][1][j] - va, vb - b["band"][0][j])
    dn = np.hypot(va - a["band"][0][j], b["band"][1][j] - vb)
    return {"value": va - vb, "band": [va - vb - dn, va - vb + up]}


def yardstick(res, summary):
    """res["t5"]: contrasts LL - HM and LL - LM of alpha* of all flights at YARD_LAGS and the ratios to the gaps of t1 (past-only: upper band end) and t3 (look-ahead: |point|)."""
    T = summary["terrains"]
    lags = T["high"]["alpha"]["lags"]
    ser = {t: T[t]["alpha"]["series"]["flight"] for t in TERR}
    out = {"contrast": {}, "ratio": {}, "source": "analyses/motion/paper/out/freeze/relief80dep_summary.json:terrains/*/alpha/series/flight (all flights, 95% three-factor band; contrast band = the two bands combined as independent, approximate)"}
    for lag in YARD_LAGS:
        out["contrast"][str(lag)] = {"LLminusHM": contrast_quote(ser["lowland"], ser["high"], lag, lags), "LLminusLM": contrast_quote(ser["lowland"], ser["low"], lag, lags)}
    for L, lag in READ_LAGS.items():
        c = {k: v["value"] for k, v in out["contrast"][str(lag)].items()}
        c1000 = {k: v["value"] for k, v in out["contrast"]["1000"].items()}
        r = out["ratio"].setdefault(str(L), {})
        for t in TERR:
            node = r.setdefault(t, {})
            for D in D_S:
                q = (res.get("t1", {}).get(str(L), {}).get(t, {}).get("ref", {}) or {}).get(str(D), {}).get("gap")
                if q:
                    node.setdefault("past_upper_over_contrast", {})[str(D)] = {k: q["band"][1] / c[k] for k in c} | {"at_1000_s": {k: q["band"][1] / c1000[k] for k in c1000}}
            for look in ("d1", "d2"):
                q = ((res.get("t3", {}).get(str(L), {}).get(t, {}) or {}).get("d1")) if look == "d1" else (res.get("t2", {}).get(str(L), {}).get(t, {}).get("d2", {}) or {}).get("old")
                if q and q.get("gap"):
                    node.setdefault(f"{look}_abs_over_contrast", {}).update({k: abs(q["gap"]["value"]) / c[k] for k in c})
                    node[f"{look}_abs_over_contrast"]["at_1000_s"] = {k: abs(q["gap"]["value"]) / c1000[k] for k in c1000}
    res["t5"] = out
    return res


# --- main --------------------------------------------------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, nargs="+", default=list(v4.LS_ITT))
    ap.add_argument("--terrains", nargs="+", default=list(v4.TERRAINS), choices=list(v4.TERRAINS), help="only these terrains (a smoke test)")
    ap.add_argument("--parts", nargs="+", default=["t1", "t2", "d1", "t3", "t4", "t5"], choices=["t1", "t2", "d1", "t3", "t4", "t5"])
    args = ap.parse_args()
    global TERR
    TERR = tuple(args.terrains)
    parts = set(args.parts)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    draws = dict(np.load(DRAWS)) if DRAWS.exists() else {}
    res["params"] = {"n_boot": v4.N_BOOT, "band": f"{fz.LEVEL}% percentile band of the v4 pigeonhole bootstrap", "freeze": fz.FREEZE, "Ls": args.L, "D_s": list(D_S), "taus_s": TAUS, "label_lag_s": LAG_LABEL_S,
                     "specs": {"t1": [[n, c] for n, c in v6.SPECS["full"]], "d2": [[n, c] for n, c in SPEC_D2], "d1": [[n, c] for n, c in SPEC_D1]}, "near_L": NEAR_L, "near_D_s": list(NEAR_D_S),
                     "read_lags": READ_LAGS, "frozen_inputs": ["relief80_groups_v6_past.json", "relief80_groups_v4.json", "relief80_groups_equal.json", "relief80_groups_v6_near.json"]}
    fz.stamp(res, "relief80, decisive tests of the groups paper (attack v5)", departure=None)
    if parts & {"t1", "t2", "d1", "t3", "t4"}:
        ctx = Ctx()
        for L in args.L:
            if parts & {"t1", "t2"}:
                U = run_itt(ctx, L, res, draws, parts)
                del U
            if "d1" in parts and L in vw.CARRY_LS:
                run_design1(ctx, L, res, draws)
        if "t4" in parts:
            run_near(ctx, res, draws)
    if "t3" in parts:
        differences(res, draws)
    if "t5" in parts:
        yardstick(res, json.loads(MOTION_SUMMARY.read_text()))
    save(res, draws)


if __name__ == "__main__":
    main()
