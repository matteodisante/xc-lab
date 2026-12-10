"""The analyses of the groups outline v3, on windows of equal length (equal_windows.py) and the windows of v3_windows.py. Writes out/relief80_groups_v3.json, one key per item:

  item1_pooled     paired G - A of alpha* with the three terrains together, raw and with the A windows reweighted to the position of the G windows
  item2_terrain    the same per terrain (the headline figure figures/equal_windows), with `ratio`: reweighted gap / raw gap at 0.5 L, 0.8 L and at the peak of the reweighted gap (item 7)
  item3_team       the reweighted paired gap per terrain without the flights of the team proxy (team_proxy.py), against the same on all flights
  item4_carryover  alpha* of the A windows just before a G stretch (kind 1), just after (kind 2) and far (>= 1 h) from every G stretch (kind 3), L = 1000, 2000 s: before - far and
                   after - far, far reweighted to the position of before / after; a control with the windows of the stretches that last L + 1 h or more
  item5_memory     heading memory C(u) of the route of the paired G and A windows (A reweighted): G - A at u of about 1, 3, 10 km, L = 2000, 4000 s
  item6_turnbacks  turn-backs per 100 km of coarse route in the G and the A windows (paired, A reweighted), and G - A of alpha* in the windows with no turn-back
  item7_ratio      the `ratio` of item 2 (same draws as the gaps)

Design of a paired comparison (equal_windows.run_subset): the flights with at least one G and one A window of that L; the A windows are reweighted by the deciles of the position of the G
windows (equal_windows.decile_weights). A weight scales the sums of a window, which weights it in every ratio of the chain (equal_windows.alphas).

Bands (anything new here): the pilot x calendar-day pigeonhole bootstrap of relief80_common.TwoWay, N_BOOT = 200 draws, 90% percentile band (5-95); a flight is a cell weighted a_pilot * b_day, the same
draws for every population of one comparison, so a difference has its own band. The old bands of out/relief80_groups_equal.json are the pilot x block ones of twoway.py.

    common/memguard.sh 4 uv run python -m analyses.motion.group.v3 [--items 1 2 3 4 5 6] [--lags 1000 2000]
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")

import argparse
import json
import time
from pathlib import Path

import numpy as np

from analyses.motion.decomposition import aggregate, sums
from analyses.motion.group import equal_windows as ew
from analyses.motion.group import load, matched, summary_sag, team_proxy, v3_windows as vw
from analyses.motion.model import corr
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
OUT = HERE / "out" / "relief80_groups_v3.json"
N_BOOT = 200
PCT = (5, 95)  # 90% percentile band
TERRAINS = ew.TERRAINS
OBJ_NAMES = ew.OBJ_NAMES
AT_M = (1000, 3000, 10000)  # m; the lags of C(u) the outline reads (taken at the nearest lag of corr.KS)
MEMORY_LS = (2000, 4000)
TURNBACK_LS = ew.LS
M_PER_100KM = 1e5


# --- the bootstrap --------------------------------------------------------------------------------------------------------------------

def quote(draws):
    """{"value", "band"} of rows `draws` (row 0 the estimate, the others the bootstrap draws): the percentile band PCT of the draws, NaN left out."""
    draws = np.asarray(draws, float)
    lo, hi = np.nanpercentile(draws[1:], PCT, axis=0)
    return {"value": draws[0].tolist(), "band": [np.asarray(lo).tolist(), np.asarray(hi).tolist()]}


class Cells:
    """The flights of one comparison as cells of the two-way bootstrap: `cell` (flight code of every window), `counts` (N_BOOT, flights) = a_pilot * b_day of relief80_common.TwoWay."""

    def __init__(self, flight_id, pilot, date, n_boot=N_BOOT):
        ids, first, inv = np.unique(flight_id, return_index=True, return_inverse=True)
        import pandas as pd
        table = pd.DataFrame({"pilot": np.asarray(pilot)[first], "date": np.asarray(date)[first], "flight_id": ids})
        tw = rc.TwoWay(table, n_boot=n_boot)
        self.cell = inv.ravel()
        self.n = len(ids)
        self.counts = np.stack([tw.w(b) for b in range(n_boot)])


def alpha_chain(d, cells, mask, weights=None):
    """alpha* (rows, lags, objects), row 0 the estimate then the draws, of the windows of `mask` (None if fewer than 3 lags). `d`: windows (flight_id, n, T, sum2 as (windows, objects, lags));
    `weights`: weight of each window (scales its sums, as equal_windows.alphas)."""
    data = d if weights is None else dict(d, sum2=d["sum2"] * weights[:, None, None])
    alpha, pieces, flights = matched.chain(data, np.where(mask, cells.cell, -1), cells.counts, cells.n)
    return (alpha if alpha.shape[1] >= 3 else None), pieces, flights


def gap_of(a, b, L):
    """Per object, ew.gap_numbers of alpha_a - alpha_b over the common lags, with the draws (for ratios): ({obj: numbers}, {obj: difference rows}); (None, None) if one is missing."""
    if a is None or b is None:
        return None, None
    K = min(a.shape[1], b.shape[1])
    diff = {obj: a[:, :K, o] - b[:, :K, o] for o, obj in enumerate(OBJ_NAMES)}
    return {obj: ew.gap_numbers(sums.LAGS[:K], quote(x), L) for obj, x in diff.items()}, diff


def ratio_numbers(raw, weighted, lags, L):
    """The ratio weighted gap / raw gap at 0.5 L, 0.8 L and the peak lag of the weighted gap (nearest lags of the series), per object: value and band from the draws of both gaps."""
    out = {}
    for obj in raw:
        lg = np.asarray(lags[:raw[obj].shape[1]], float)
        pts = {"0.5_L": 0.5 * L, "0.8_L": 0.8 * L}
        win = (lg >= ew.PEAK_FROM) & (lg <= 0.8 * L)
        if win.any():
            pts["peak"] = float(lg[np.flatnonzero(win)[np.argmax(weighted[obj][0, win])]])
        out[obj] = {}
        for name, tau in pts.items():
            j = int(np.argmin(np.abs(np.log(lg) - np.log(tau))))
            if abs(np.log(lg[j]) - np.log(tau)) > summary_sag.TOL:  # the grid is about 0.2 apart in ln at long lags
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                r = weighted[obj][:, j] / raw[obj][:, j]
            q = quote(r[:, None])
            out[obj][name] = {"lag": int(lg[j]), "value": q["value"][0], "band": [q["band"][0][0], q["band"][1][0]], "raw_gap": float(raw[obj][0, j]),
                              "weighted_gap": float(weighted[obj][0, j]), "share_draws_raw_gap_positive": float((raw[obj][1:, j] > 0).mean())}
    return out


# --- the windows ----------------------------------------------------------------------------------------------------------------------

def load_dates():
    """The date of every stretch of the group cache (strings), in the order of equal_windows.read_stretches."""
    return np.concatenate([np.load(f)["date"] for f in load.files()])


def stretch_meta():
    """The stretches (ew.read_stretches) with their date."""
    m = ew.read_stretches()
    m["date"] = load_dates()
    return m


def window_meta(m, rows, L, d, extra=None):
    """The arrays of the windows of one L over `rows` (rows of the stretches they are cut from) that the designs use: dict with the sums `d` and flight, pilot, date, terrain, population, position."""
    r = np.asarray(rows)
    pos = (extra["start"] + L / 2 - m["a"][r]) / (m["b"][r] - m["a"][r])
    out = {"d": d, "flight": m["flight_id"][r], "pilot": m["pilot"][r], "date": m["date"][r], "terrain": m["terrain"][r], "P": m["population"][r], "pos": pos, "ok": d["ok"]}
    out.update({k: v for k, v in (extra or {}).items() if k != "start"})
    return out


def equal_set(m, plan, d, L):
    """The equal windows of one L: window_meta with the stretch row and the sums of the L windows."""
    sel = np.flatnonzero(plan["L"] == L)
    dl = {k: v[sel] for k, v in d.items()}
    return window_meta(m, plan["row"][sel], L, dl, {"start": plan["start"][sel], "row": plan["row"][sel]})


# --- one paired comparison ------------------------------------------------------------------------------------------------------------

def paired(W, inside, L):
    """The paired comparison G - A of the windows of `W` in `inside` (mask over its windows): dict with counts, alpha*, raw gap and reweighted gap of every object, and the ratio (item 7).
    Returns None if there is no pair."""
    ok = W["ok"] & inside
    g, a = ok & (W["P"] == 2), ok & (W["P"] == 1)
    gp, ap = g & ew.paired_flights(W["flight"], g, a), a & ew.paired_flights(W["flight"], g, a)
    if not (gp.any() and ap.any()):
        return None
    use = gp | ap
    cells = Cells(W["flight"][use], W["pilot"][use], W["date"][use])
    cells = remap(cells, use)
    w, edges = ew.decile_weights(W["pos"][gp], W["pos"][ap])
    wa = np.zeros(len(gp))
    wa[ap] = w
    G, _, _ = alpha_chain(W["d"], cells, gp)
    A, _, _ = alpha_chain(W["d"], cells, ap)
    Aw, _, _ = alpha_chain(W["d"], cells, ap, wa)
    raw, raw_d = gap_of(G, A, L)
    wgt, wgt_d = gap_of(G, Aw, L)
    res = {"counts": {"flights": int(np.unique(W["flight"][gp]).size), "G_windows": int(gp.sum()), "A_windows": int(ap.sum()), "A_windows_weight_zero": int((w == 0).sum()),
                      "pilots": int(np.unique(W["pilot"][use]).size), "days": int(np.unique(W["date"][use]).size)},
           "position_median": {"G": float(np.median(W["pos"][gp])), "A": float(np.median(W["pos"][ap]))},
           "gap_raw": raw, "gap_w": wgt}
    if raw is not None and wgt is not None:
        res["ratio"] = ratio_numbers(raw_d, wgt_d, sums.LAGS, L)
    return res


def remap(cells, use):
    """Cells built on the windows `use` only, as cells over all the windows (-1 outside): `cell` of the others is -1."""
    full = np.full(len(use), -1)
    full[use] = cells.cell
    cells.cell = full
    return cells


# --- item 1, 2, 7: pooled and per terrain; item 3: without the team proxy ------------------------------------------------------------

def terrain_masks(W):
    out = {"pooled": np.ones(len(W["P"]), bool)}
    for t in TERRAINS:
        out[t] = W["terrain"] == t
    return out


def items_equal(items, Ls):
    m = stretch_meta()
    plan = dict(np.load(ew.PLAN))
    d = ew.read_windows(plan)
    team = np.isin(m["flight_id"], team_proxy.team_flights())
    res = {k: {} for k in ("item1_pooled", "item2_terrain", "item3_team", "item7_ratio")}
    for L in Ls:
        W = equal_set(m, plan, d, L)
        W["team"] = team[W["row"]]
        for name, inside in terrain_masks(W).items():
            t0 = time.time()
            if name == "pooled" and 1 in items:
                res["item1_pooled"][str(L)] = paired(W, inside, L)
            if name != "pooled" and (2 in items or 7 in items):
                r = paired(W, inside, L)
                res["item2_terrain"].setdefault(str(L), {})[name] = r
                res["item7_ratio"].setdefault(str(L), {})[name] = r.get("ratio") if r else None
            if 3 in items and name != "pooled":
                r = paired(W, inside & ~W["team"], L)
                allr = res["item2_terrain"].get(str(L), {}).get(name) or paired(W, inside, L)
                res["item3_team"].setdefault(str(L), {})[name] = {"without_team": r, "flights_with_team_in_pairs": (
                    allr["counts"]["flights"] - r["counts"]["flights"] if r and allr else None)}
            print("equal", L, name, f"{time.time() - t0:.0f} s", flush=True)
    return res


# --- the windows of the v3 cache ----------------------------------------------------------------------------------------------------

def read_v3(plan):
    """The windows of the v3 cache as arrays over the rows of the plan: flight_id, T, n, sum2 (windows, objects, lags), dir_num, dir_cnt, route_L, n_tb, coarse_len, ok."""
    P, K, Kd = len(plan["kind"]), len(sums.LAGS), len(corr.KS)
    d = {"flight_id": np.zeros(P, np.int64), "T": np.zeros(P), "n": np.zeros((P, K), np.int32), "sum2": np.zeros((P, len(ew.OBJECTS), K)), "dir_num": np.zeros((P, Kd)),
         "dir_cnt": np.zeros((P, Kd), np.int32), "route_L": np.zeros(P), "n_tb": np.zeros(P, np.int16), "coarse_len": np.zeros(P), "ok": np.zeros(P, bool)}
    for f in sorted(vw.V3.glob("chunk_*.npz")):
        z = np.load(f)
        w = z["win_id"]
        for k in ("flight_id", "T", "n", "dir_num", "dir_cnt", "route_L", "n_tb", "coarse_len"):
            d[k][w] = z[k]
        d["ok"][w] = True
        d["sum2"][w] = np.stack([z[a] for _, a in ew.OBJECTS], 1)
    return d


def v3_set(m, plan, d, sel, L):
    """window_meta of the windows `sel` (indices of the v3 plan) of one L, with their stretch row, kind, G row and the sums, direction sums, turn-backs."""
    dl = {k: v[sel] for k, v in d.items()}
    W = window_meta(m, plan["row"][sel], L, dl, {"start": plan["start"][sel], "row": plan["row"][sel], "kind": plan["kind"][sel], "g_row": plan["g_row"][sel]})
    return W


# --- item 4: carry-over ------------------------------------------------------------------------------------------------------------------

def carry_design(W, inside, L, kinds=(1, 2, 3), long_stretch=None):
    """alpha* of the A windows before (kind 1), after (2) and far (3) from G, and the differences before - far, after - far with far reweighted to the position of before / after.
    `long_stretch`: if given (stretch durations of the windows), the before / after windows are the ones of stretches of at least L + FAR_S."""
    ok = W["ok"] & inside
    b, a, f = ok & (W["kind"] == 1), ok & (W["kind"] == 2), ok & (W["kind"] == 3)
    if long_stretch is not None:
        b, a = b & long_stretch, a & long_stretch
    if not (b.any() and a.any() and f.any()):
        return None
    use = b | a | f
    cells = remap(Cells(W["flight"][use], W["pilot"][use], W["date"][use]), use)
    out = {"counts": {k: {"windows": int(x.sum()), "flights": int(np.unique(W["flight"][x]).size)} for k, x in (("before", b), ("after", a), ("far", f))},
           "position_median": {k: float(np.median(W["pos"][x])) for k, x in (("before", b), ("after", a), ("far", f))}}
    A = {k: alpha_chain(W["d"], cells, x)[0] for k, x in (("before", b), ("after", a), ("far", f))}
    out["gap"] = {}
    for name, x, key in (("before-far", b, "before"), ("after-far", a, "after")):
        w, _ = ew.decile_weights(W["pos"][x], W["pos"][f])
        wf = np.zeros(len(f))
        wf[f] = w
        Fw, _, _ = alpha_chain(W["d"], cells, f, wf)
        raw, _ = gap_of(A[key], A["far"], L)
        wg, _ = gap_of(A[key], Fw, L)
        out["gap"][name] = {"raw": raw, "far_reweighted": wg, "far_windows_weight_zero": int((w == 0).sum())}
    return out


def item4(m, plan, d, Ls):
    res = {}
    T_stretch = m["T"]
    for L in Ls:
        sel = np.flatnonzero((plan["L"] == L) & (plan["kind"] >= 1))
        W = v3_set(m, plan, d, sel, L)
        long_ = T_stretch[W["row"]] >= L + vw.FAR_S
        for name, inside in terrain_masks(W).items():
            t0 = time.time()
            res.setdefault(str(L), {})[name] = {"all": carry_design(W, inside, L), "long_stretches": carry_design(W, inside, L, long_stretch=long_)}
            print("carry", L, name, f"{time.time() - t0:.0f} s", flush=True)
    return res


# --- item 5: heading memory ----------------------------------------------------------------------------------------------------------

def memory_curves(W, cells, mask, weights=None):
    """C(u) at every lag of corr.KS of the windows of `mask` (weights `weights`): rows (estimate, draws) x lags, and the flights that enter each lag. A window enters the lag u when its route
    is at least u / SUPPORT long and holds pairs at it (as memory.columns)."""
    U = corr.KS * corr.H_M
    d = W["d"]
    ok = (d["dir_cnt"] > 0) & (d["route_L"][:, None] >= U / load.SUPPORT)
    X = np.hstack([d["dir_num"] / np.maximum(d["dir_cnt"], 1) * ok, ok.astype(float)])
    idx = np.flatnonzero(mask)
    X = X[idx] if weights is None else X[idx] * weights[idx, None]
    M = np.zeros((cells.n, X.shape[1]))
    aggregate.add(M, cells.cell[idx], X)
    R = np.vstack([M.sum(0), cells.counts @ M])
    n = len(U)
    with np.errstate(divide="ignore", invalid="ignore"):
        C = R[:, :n] / R[:, n:]
    fid = W["flight"][idx]
    flights = np.array([np.unique(fid[ok[idx][:, j]]).size for j in range(n)])
    return C, flights


def kept(flights):
    return len(flights) if (flights >= load.MIN_FLIGHTS).all() else int(np.argmin(flights >= load.MIN_FLIGHTS))


def memory_design(W, inside, L):
    """C_G(u) - C_A(u) of the paired G and A windows (A reweighted by position), with the curves read at AT_M."""
    ok = W["ok"] & inside
    g, a = ok & (W["P"] == 2), ok & (W["P"] == 1)
    pair = ew.paired_flights(W["flight"], g, a)
    gp, ap = g & pair, a & pair
    if not (gp.any() and ap.any()):
        return None
    use = gp | ap
    cells = remap(Cells(W["flight"][use], W["pilot"][use], W["date"][use]), use)
    w, _ = ew.decile_weights(W["pos"][gp], W["pos"][ap])
    wa = np.zeros(len(gp))
    wa[ap] = w
    Cg, fg = memory_curves(W, cells, gp)
    Ca, fa = memory_curves(W, cells, ap, wa)
    Cr, _ = memory_curves(W, cells, ap)
    K = min(kept(fg), kept(fa))
    U = corr.KS * corr.H_M
    out = {"counts": {"flights": int(np.unique(W["flight"][gp]).size), "G_windows": int(gp.sum()), "A_windows": int(ap.sum())}, "last_lag_m": float(U[K - 1]) if K else None, "at": {}}
    if K == 0:
        return out
    gap_w, gap_raw = quote(Cg[:, :K] - Ca[:, :K]), quote(Cg[:, :K] - Cr[:, :K])
    out["series"] = {"u_m": U[:K].tolist(), "gap_w": gap_w, "gap_raw": gap_raw}
    for target in AT_M:
        j = int(np.argmin(np.abs(U[:K] - target)))
        if abs(np.log(U[j] / target)) > 0.1:
            continue
        cg, ca = quote(Cg[:, [j]]), quote(Ca[:, [j]])
        out["at"][str(target)] = {"u_m": float(U[j]), "gap_w": {"value": gap_w["value"][j], "band": [gap_w["band"][0][j], gap_w["band"][1][j]]},
                                  "gap_raw": {"value": gap_raw["value"][j], "band": [gap_raw["band"][0][j], gap_raw["band"][1][j]]},
                                  "C_G": {"value": cg["value"][0], "band": [cg["band"][0][0], cg["band"][1][0]]}, "C_A_w": {"value": ca["value"][0], "band": [ca["band"][0][0], ca["band"][1][0]]},
                                  "flights_G": int(fg[j]), "flights_A": int(fa[j])}
    return out


def item5(m, plan, d, Ls):
    res = {}
    for L in Ls:
        sel = np.flatnonzero((plan["L"] == L) & (plan["kind"] == 0))
        W = v3_set(m, plan, d, sel, L)
        for name, inside in terrain_masks(W).items():
            t0 = time.time()
            res.setdefault(str(L), {})[name] = memory_design(W, inside, L)
            print("memory", L, name, f"{time.time() - t0:.0f} s", flush=True)
    return res


# --- item 6: turn-backs ---------------------------------------------------------------------------------------------------------------

def rate_rows(W, cells, mask, weights=None):
    """Turn-backs per 100 km of coarse route of the windows of `mask` (weights `weights`): rows (estimate, draws)."""
    idx = np.flatnonzero(mask)
    w = np.ones(len(idx)) if weights is None else weights[idx]
    X = np.column_stack([W["d"]["n_tb"][idx] * w, W["d"]["coarse_len"][idx] * w])
    M = np.zeros((cells.n, 2))
    aggregate.add(M, cells.cell[idx], X)
    R = np.vstack([M.sum(0), cells.counts @ M])
    return R[:, 0] / R[:, 1] * M_PER_100KM


def turnback_design(W, inside, L):
    ok = W["ok"] & inside
    g, a = ok & (W["P"] == 2), ok & (W["P"] == 1)
    pair = ew.paired_flights(W["flight"], g, a)
    gp, ap = g & pair, a & pair
    if not (gp.any() and ap.any()):
        return None
    use = gp | ap
    cells = remap(Cells(W["flight"][use], W["pilot"][use], W["date"][use]), use)
    w, _ = ew.decile_weights(W["pos"][gp], W["pos"][ap])
    wa = np.zeros(len(gp))
    wa[ap] = w
    rg, ra_raw, ra = rate_rows(W, cells, gp), rate_rows(W, cells, ap), rate_rows(W, cells, ap, wa)
    nt = W["d"]["n_tb"]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {"counts": {"flights": int(np.unique(W["flight"][gp]).size), "G_windows": int(gp.sum()), "A_windows": int(ap.sum()),
                          "turnbacks_G": int(nt[gp].sum()), "turnbacks_A": int(nt[ap].sum()), "km_G": float(W["d"]["coarse_len"][gp].sum() / 1e3), "km_A": float(W["d"]["coarse_len"][ap].sum() / 1e3),
                          "share_windows_with_turnback": {"G": float((nt[gp] > 0).mean()), "A": float((nt[ap] > 0).mean())}},
               "rate_per_100km": {"G": quote(rg[:, None]), "A": quote(ra_raw[:, None]), "A_reweighted": quote(ra[:, None])},
               "difference_per_100km": {"raw": quote((rg - ra_raw)[:, None]), "reweighted": quote((rg - ra)[:, None])},
               "ratio_G_over_A": {"raw": quote((rg / ra_raw)[:, None]), "reweighted": quote((rg / ra)[:, None])}}
    for k in ("rate_per_100km", "difference_per_100km", "ratio_G_over_A"):
        out[k] = {n: {"value": q["value"][0], "band": [q["band"][0][0], q["band"][1][0]]} for n, q in out[k].items()}
    # G - A of alpha* in the windows with no turn-back inside (the pairs, the position weights and the bootstrap are redone on them)
    out["alpha_no_turnback"] = paired(W, inside & (nt == 0), L)
    out["alpha_all_windows"] = paired(W, inside, L)
    return out


def item6(m, plan, d, Ls):
    res = {}
    for L in Ls:
        sel = np.flatnonzero((plan["L"] == L) & (plan["kind"] == 0))
        W = v3_set(m, plan, d, sel, L)
        for name, inside in terrain_masks(W).items():
            t0 = time.time()
            res.setdefault(str(L), {})[name] = turnback_design(W, inside, L)
            print("turnbacks", L, name, f"{time.time() - t0:.0f} s", flush=True)
    return res


# --- main ------------------------------------------------------------------------------------------------------------------------------

def merge(res):
    """Write `res` into the JSON, keeping the keys of earlier runs that it does not hold."""
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    old.update(res)
    OUT.write_text(json.dumps(old))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--items", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--lags", type=int, nargs="+", help="window lengths of the items 1-3 and 6 (default equal_windows.LS)")
    args = p.parse_args()
    items = set(args.items)
    Ls = tuple(args.lags or ew.LS)
    params = {"seed_bootstrap": rc.SEED, "n_boot": N_BOOT, "band": "90% percentile band of the pilot x calendar-day pigeonhole bootstrap (relief80_common.TwoWay), a flight is a cell",
              "Ls": list(ew.LS), "carry_Ls": list(vw.CARRY_LS), "far_s": vw.FAR_S, "memory_Ls": list(MEMORY_LS), "at_m": list(AT_M), "deciles": ew.DECILES, "peak_from": ew.PEAK_FROM,
              "turnbacks": "unified/turnbacks.py: coarse route 500 m, chords 3 km, >= 120 deg, merge within 3 km; rate per 100 km of the coarse route of the window",
              "equal_cache": str(ew.EQUAL), "v3_cache": str(vw.V3)}
    merge({"params": params})
    if items & {1, 2, 3, 7}:
        merge(items_equal(items, Ls))
    if items & {4, 5, 6}:
        m = stretch_meta()
        plan = dict(np.load(vw.PLAN))
        d = read_v3(plan)
        if 4 in items:
            merge({"item4_carryover": item4(m, plan, d, vw.CARRY_LS)})
        if 5 in items:
            merge({"item5_memory": item5(m, plan, d, MEMORY_LS)})
        if 6 in items:
            merge({"item6_turnbacks": item6(m, plan, d, TURNBACK_LS)})


if __name__ == "__main__":
    main()
