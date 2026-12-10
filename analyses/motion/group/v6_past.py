"""Past-only label of the ITT windows (groups paper, referee point 1: the label G/A at the start of a window must not use the future).

The label of the frozen ITT design (itt_windows.py) comes from the stretches of the grouping run, and a contact counts as a group only if the whole contact interval lasts tau* = 38.1 min
(methods/group-identification/run.py: `label` keeps `intervals[duration >= tau_star]`): a window that starts in the first tau* of a stretch is G because of what happens AFTER it. Here the label
uses only what has happened by the start t of the window, from the contact table BEFORE the duration rule (`intervals_raw.parquet` of the run: pair intervals of the contact rule of the
identification, 500 m / 300 m / 120 s, gaps < 120 s joined, restricted to the time both pilots fly between departure and landing; the raw intervals of both pilots of a pair):

  G_past(D)  the pilot has been in contact with one other pilot continuously over [t - D, t] (one pair interval of the table holds the whole past: the same pair rule as the identification, applied to
             the past; `union`: the intervals of all partners merged per pilot, so a chain of different partners covers the past, a looser G reported as a sensitivity)
  A_past(D)  no contact of the pilot overlaps [t - D, t], and the old (stretch) label at t is not G (this keeps A clean; it excludes nothing more in practice)
  D          10, 20 and tau* = 2285 s (38.1 min) of contact; windows start at least D after the departure (elapsed time since the 3 km exit >= D), so the whole past is observed
  Windows    exactly the ITT windows of the cache, L = 1000, 2000, 4000 s, whatever happens after t (intent to treat). The 2-min delay of the contact rule (a pilot is "on the path" of another within
             delta = 120 s) looks at most 2 min ahead of t; that is the only look-ahead left.

Weights of A (all fixed by t): elapsed time since departure decile x hour-of-day tercile x distance-from-take-off quintile x past-straightness quintile (net displacement / path length of the coarse
route over [t - D, t]; a window whose past route is shorter than MIN_PATH_M gets no straightness and leaves every variant). Variants of the weights, `full` (the four factors), `nostr` (without the
straightness), `pos` (the landing-normalised position decile of the frozen design instead of the elapsed time; it uses the landing, so it is not pre-treatment, shown for comparison only).

Placebo: the same pipeline with contacts of the time-shifted null pairs of the identification (placebo_contacts.py: a copy of another pilot shifted in time, so the spurious contact shares the
place and the route corridor but not the time). G_placebo(D): a placebo contact covers [t - D, t] and no REAL contact overlaps it; A_placebo(D): neither a placebo nor a real contact overlaps
[t - D, t] (and the old label at t is not G). If the design is fair the gap is ~ 0.

Outputs (out/[freeze/]relief80_groups_v6_past.json), per L, terrain and D: for `real` and `placebo`: alpha* gap (all objects at the key lag 0.8 L, and the series of gap_w), counts, ESS, the heading
memory C gap at 1, 3, 10 km, the turn-back ratio G / A; kinds `real` (pair rule), `union` (chained partners), `placebo`. Bands as v4.py (pigeonhole pilot x day; XC_FREEZE=1: 1000 draws, 95%).

    XC_FREEZE=1 XC_ITT4000=1 common/memguard.sh 8 uv run python -m analyses.motion.group.v6_past
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")

import argparse
import json
import time

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.group import itt_windows as itt
from analyses.motion.group import placebo_contacts as pc
from analyses.motion.group import v4
from analyses.motion.group import v5_class as v5
from analyses.motion.unified import relief80_common as rc

OUT = v4.HERE / "out" / ("freeze" if fz.FREEZE else "") / "relief80_groups_v6_past.json"
TAU_STAR_S = 2285  # s, tau* of the run q = 0.1 (calibration.json of the identification)
D_S = (600, 1200, TAU_STAR_S)  # s, the past that decides the label
D_NAME = {600: "10", 1200: "20", TAU_STAR_S: "38.1"}  # min
GAP_S = 120  # s, gaps of contact shorter than this are joined (the identification's g)
BIG = 10 ** 10  # key = cell * BIG + UTC seconds (int64; UTC seconds are < 2e9)
MIN_PATH_M = 100.0  # m, shortest past route over which a straightness is defined
STR_QUINTILES = 5
BASE = [("elapsed", v4.DECILES), ("hour", v4.HOUR_BINS), ("dist", v5.DIST_QUINTILES)]
SPECS = {"full": BASE + [("sstr", STR_QUINTILES)], "nostr": BASE, "pos": [("pos", v4.DECILES), ("hour", v4.HOUR_BINS), ("dist", v5.DIST_QUINTILES), ("sstr", STR_QUINTILES)]}
ALPHA_VARIANTS = {"real": ("full", "nostr", "pos"), "union": ("full",), "placebo": ("full", "nostr")}
MEM_VARIANTS = {"real": ("full", "nostr"), "union": ("full",), "placebo": ("full",)}  # memory and turn-backs
T_KEY = v5.T_KEY


# --- contacts as merged intervals per pilot -----------------------------------------------------------------------------------------------

class Contacts:
    """The contact intervals of the pilots as sorted int64 keys cell * BIG + UTC second. A window is looked up by (cell, t).

    merge=False (pair level): the intervals as they are, one per pair of pilots (the pair intervals of the identification, gaps < 120 s already joined inside a pair); `covered` asks for ONE
    interval over the whole past, so one partner all the time. merge=True (pilot level): the intervals of all partners of a pilot, gaps shorter than `gap` joined, so a chain of partners
    covers the past. `touched` (any interval overlaps the past) is the same question in both."""

    def __init__(self, cell, on, off, gap=GAP_S, merge=False):
        cell, on, off = (np.asarray(a, np.int64) for a in (cell, on, off))
        o = np.lexsort((on, cell))
        on_k, off_k = cell[o] * BIG + on[o], cell[o] * BIG + off[o]
        if not len(on_k):
            self.on = self.off = np.zeros(0, np.int64)
            return
        run_max = np.maximum.accumulate(off_k)  # the largest end among the intervals that start no later (the cell offset keeps a pilot's values from reaching the next pilot)
        if merge:
            starts = np.flatnonzero(np.r_[True, on_k[1:] - run_max[:-1] >= gap])
            self.on, self.off = on_k[starts], np.maximum.reduceat(off_k, starts)
        else:
            self.on, self.off = on_k, run_max

    def covered(self, cell, t, D):
        """True where one interval holds all of [t - D, t] (cell, t arrays; D in s)."""
        q = np.asarray(cell, np.int64) * BIG + np.asarray(t, float)
        if not len(self.on):
            return np.zeros(q.shape, bool)
        i = np.searchsorted(self.on, q - D, side="right") - 1
        return (i >= 0) & (self.off[np.maximum(i, 0)] >= q)

    def touched(self, cell, t, D):
        """True where some interval overlaps [t - D, t]."""
        q = np.asarray(cell, np.int64) * BIG + np.asarray(t, float)
        if not len(self.on):
            return np.zeros(q.shape, bool)
        k = np.searchsorted(self.on, q, side="right") - 1
        return (k >= 0) & (self.off[np.maximum(k, 0)] > q - D)


def real_frame():
    """DataFrame flight_id (para), on, off (UTC s) of the raw pair intervals of the identification run, one row per pilot of each interval (before the duration rule: run.py `intervals`)."""
    fl = pd.read_parquet(pc.IDENT / "flights.parquet", columns=["flight", "discipline", "flight_id"]).set_index("flight")
    iv = pd.read_parquet(pc.IDENT / "intervals_raw.parquet", columns=["a", "b", "t_on", "t_off"])
    parts = []
    for col in ("a", "b"):
        parts.append(pd.DataFrame({"disc": fl["discipline"].reindex(iv[col]).to_numpy(), "flight_id": fl["flight_id"].reindex(iv[col]).to_numpy(), "on": iv["t_on"].to_numpy(), "off": iv["t_off"].to_numpy()}))
    out = pd.concat(parts, ignore_index=True)
    out = out[out["disc"] == "para"].astype({"flight_id": np.int64})
    return out


def contacts_of(frame, ft, merge=False):
    """Contacts of the flights of the flight table `ft` (cell = its row) from a frame flight_id, on, off (see Contacts)."""
    cell = ft["cell"].reindex(frame["flight_id"]).to_numpy()
    ok = ~np.isnan(cell)
    return Contacts(cell[ok], frame["on"].to_numpy()[ok], frame["off"].to_numpy()[ok], merge=merge)


# --- the route of the past -------------------------------------------------------------------------------------------------------------------

def coarse_tracks(rows, n_rows):
    """(key, x, y, s, first, last): the coarse route points (m) of the flights `rows` (rows of the turn-back cache, `n_rows` in all) on the clock key = row * T_KEY + t (s since the first cleaned fix),
    s = cumulative route length (m, the offset of a flight is arbitrary), first / last = clock of its first / last point (NaN for the flights not asked)."""
    want = np.zeros(n_rows, bool)
    want[rows] = True
    keys, xs, ys, ss = [], [], [], []
    first, last = np.full(n_rows, np.nan), np.full(n_rows, np.nan)
    row0 = 0
    for f in rc.chunk_files():
        z = np.load(f)
        nc = z["n_coarse"]
        n = len(nc)
        oc = np.r_[0, np.cumsum(nc)]
        flight = np.repeat(np.arange(row0, row0 + n), nc)
        cx, cy, ct = (z[k].astype(float) for k in ("cx", "cy", "ct"))
        step = np.r_[0.0, np.hypot(np.diff(cx), np.diff(cy))]
        step[oc[:-1][nc > 0]] = 0.0
        s = np.cumsum(step)
        has = np.flatnonzero((nc > 0) & want[row0:row0 + n])
        first[row0 + has], last[row0 + has] = ct[oc[has]], ct[oc[has + 1] - 1]
        keep = want[flight]
        keys.append(flight[keep] * T_KEY + ct[keep])
        xs.append(cx[keep]), ys.append(cy[keep]), ss.append(s[keep])
        row0 += n
    assert row0 == n_rows
    return np.concatenate(keys), np.concatenate(xs), np.concatenate(ys), np.concatenate(ss), first, last


def route_at(tr, row, t):
    """(x, y, s) of the coarse route of the flights `row` at the clock t (s since the first cleaned fix), clipped to the span of the route, linear between the points."""
    key, x, y, s, first, last = tr
    q = row * T_KEY + np.clip(t, first[row], last[row])
    return np.interp(q, key, x), np.interp(q, key, y), np.interp(q, key, s)


def past_straightness(tr, row, clock, D):
    """Net displacement / path length of the coarse route over [clock - D, clock] (NaN where the path is shorter than MIN_PATH_M)."""
    x1, y1, s1 = route_at(tr, row, clock)
    x0, y0, s0 = route_at(tr, row, clock - D)
    path = s1 - s0
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(path >= MIN_PATH_M, np.hypot(x1 - x0, y1 - y0) / path, np.nan)


# --- one comparison ---------------------------------------------------------------------------------------------------------------------------

def slim_alpha(r):
    """The parts of v4.compare_alpha that the paper uses: counts, ESS, the numbers at the key lag (all objects), the series of the reweighted gap."""
    if r is None:
        return None
    return {"counts": r["counts"], "ess_A_reweighted": r["ess_A_reweighted"], "key": r.get("key"), "gap_w": r["gap_w"]}


def one_set(U, Dm, ok, t, g, a, kind, L):
    """All the results of one terrain, one L, one D and one kind (real or placebo): G = g, A = a (boolean masks over U)."""
    inside = ok & (U.terrain == t)
    ri, oi = v4.paired_idx(U, g & inside, a & inside)
    res = {"counts": {"G_windows": int(len(ri)), "A_windows": int(len(oi)), "flights": int(len(np.intersect1d(U.flight[ri], U.flight[oi]))),
                      "G_windows_before_pairing": int((g & inside).sum()), "A_windows_before_pairing": int((a & inside).sum())},
           "alpha": {}, "memory": {}, "turnbacks": {}}
    for v in ALPHA_VARIANTS[kind]:
        r, _ = v4.compare_alpha(U, ri, oi, Dm, SPECS[v], L)
        res["alpha"][v] = slim_alpha(r)
    for v in MEM_VARIANTS[kind]:
        res["memory"][v] = v4.compare_memory(U, ri, oi, Dm, SPECS[v])
        res["turnbacks"][v] = v4.compare_turnbacks(U, ri, oi, Dm, SPECS[v])
    return res


def prepare(U, ft, dep, route, tracks, fl_id, fl_t, hour_ok=True):
    """Add to the Universe U of v4.read_itt the pre-treatment fields: cell, utc (start of the window, UTC s), elapsed (s since the departure), dist (m from the take-off), row, clock (s since the first
    cleaned fix, as the coarse routes) of each window."""
    f = ft.reindex(U.flight)
    U.utc = f["utc0"].to_numpy() + (U.start - f["shift"].to_numpy())
    t_dep = pd.Series(fl_t, index=fl_id)
    U.elapsed = U.start - t_dep.reindex(U.flight).to_numpy()
    d = dep.set_index("flight_id")
    off = pd.Series(fl_t - d["t_dep"].reindex(fl_id).to_numpy(), index=fl_id)
    U.row = d["row"].reindex(U.flight).to_numpy().astype(np.int64)
    U.clock = U.start - off.reindex(U.flight).to_numpy()
    U.dist = v5.distance_at(route, U.row, U.clock)
    U.tracks = tracks
    return U


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, nargs="+", default=list(v4.LS_ITT))
    ap.add_argument("--D", type=int, nargs="+", default=list(D_S), help="past in s")
    ap.add_argument("--redo", action="store_true", help="recompute the cells already in the JSON")
    args = ap.parse_args()
    ft = v4.flight_table()
    Dm = v4.draw_matrix(ft["pilot"].to_numpy(), ft["date"].to_numpy(), flight_id=ft.index.to_numpy())
    terr = v4.piece_terrain()
    dep = v5.departure_table()
    rows = dep.loc[dep["flight_id"].isin(ft.index), "row"].to_numpy()
    route = v5.coarse_routes(rows, len(dep))
    tracks = coarse_tracks(rows, len(dep))
    fl_id, fl_t = v5.itt_departures()
    frame = real_frame()
    real, union, plc = contacts_of(frame, ft), contacts_of(frame, ft, merge=True), contacts_of(pc.read_all(), ft)
    print(f"{len(real.on)} real pair intervals ({len(union.on)} merged per pilot), {len(plc.on)} placebo ones", flush=True)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["params"] = {"n_boot": v4.N_BOOT, "band": f"{fz.LEVEL}% percentile band of the v4 pigeonhole bootstrap", "freeze": fz.FREEZE, "D_s": list(args.D), "D_min": {str(d): D_NAME.get(d, str(d / 60)) for d in args.D},
                     "tau_star_s": TAU_STAR_S, "gap_join_s": GAP_S, "min_path_m": MIN_PATH_M, "specs": {k: [[n, c] for n, c in v] for k, v in SPECS.items()},
                     "real_contacts": str(pc.IDENT / "intervals_raw.parquet"), "placebo_contacts": str(pc.PLACEBO), "Ls": args.L, "flights_in_table": len(ft), "flight_object": v4.OBJ_NAMES}
    fz.stamp(res, "relief80, group contact windows (v6, past-only label)", departure=None)
    for L in args.L:
        U = prepare(v4.read_itt(ft, terr, L), ft, dep, route, tracks, fl_id, fl_t)
        old = U.label[:, 0]
        base_ok = ~np.isnan(U.hour) & ~np.isnan(U.dist) & ~np.isnan(U.elapsed)
        print("ITT", L, U.n, "windows", flush=True)
        res.setdefault(str(L), {})
        for D in args.D:
            U.sstr = past_straightness(tracks, U.row, U.clock, D)
            t_real = real.touched(U.cell, U.utc, D)
            g_real = real.covered(U.cell, U.utc, D)
            g_union = union.covered(U.cell, U.utc, D)
            a_real = ~t_real & (old != 2)
            g_pl = plc.covered(U.cell, U.utc, D) & ~t_real & (old != 2)
            a_pl = a_real & ~plc.touched(U.cell, U.utc, D)
            ok = base_ok & (U.elapsed >= D) & ~np.isnan(U.sstr)
            print(f"  D = {D} s: windows ok {ok.sum()}, G_past {(g_real & ok).sum()}, A_past {(a_real & ok).sum()}, G_placebo {(g_pl & ok).sum()}, A_placebo {(a_pl & ok).sum()}; "
                  f"straightness undefined {(base_ok & (U.elapsed >= D) & np.isnan(U.sstr)).sum()}", flush=True)
            for t in v4.TERRAINS:
                cell = res[str(L)].setdefault(t, {}).setdefault(str(D), {})
                if all(k in cell for k in ("real", "union", "placebo")) and not args.redo:
                    continue
                t0 = time.time()
                inside = ok & (U.terrain == t)
                cell["real"] = one_set(U, Dm, ok, t, g_real, a_real, "real", L)
                cell["union"] = one_set(U, Dm, ok, t, g_union, a_real, "union", L)
                cell["placebo"] = one_set(U, Dm, ok, t, g_pl, a_pl, "placebo", L)
                gi = g_real & inside
                cell["real"]["agreement"] = {"G_past_with_old_label_G": float((old[gi] == 2).mean()) if gi.any() else None,
                                             "old_G_with_G_past": float(g_real[inside & (old == 2)].mean()) if (inside & (old == 2)).any() else None,
                                             "windows_ok": int(inside.sum()), "untouched_but_old_label_G": int((inside & ~t_real & (old == 2)).sum()), "straightness_undefined": int((base_ok & (U.terrain == t) & (U.elapsed >= D) & np.isnan(U.sstr)).sum())}
                OUT.parent.mkdir(parents=True, exist_ok=True)
                OUT.write_text(json.dumps(res))
                print(f"  {L} {t} D={D}: real {cell['real']['counts']['flights']} flights, placebo {cell['placebo']['counts']['flights']} flights, {time.time() - t0:.0f} s", flush=True)
        del U
    OUT.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
