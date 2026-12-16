"""Survival curves of the phase durations (glide, search, climb) of the windows of G_past, P_past and A_past (groups paper, follow-up of v7_clock_past.py).

Question: does company change the clock of the flight, i.e. how long glides, searches and climbs last, over the whole distribution and not only the mean? The comparison that isolates company is
G - P (same place, no company beyond it), the terrain contrast high - lowland is the scale.

Everything but the outcome is v7_clock_past.py, imported and called unchanged: the flight table, the draws (three-factor bootstrap under XC_FREEZE=1: 1000 draws, 95% band; lab: 200 draws, 90%), the ITT
windows [t, t + L] of L = 2000 s, the labels of the past D = 600 s (`v7.labels`: G_past, A_past, P_past, A clean of near misses), the pairing of flights (`v4.paired_idx`), the weights of the other set
reweighted to the reference on the bins `v6.SPECS["full"]` and the ratio of weighted sums (`v4.weighted_sums`). Comparisons per terrain: real = G - A, near = P - A_clean, GP = G - P.

Outcome of a kind (glide, search, climb) and a threshold d of the grid:
  S_kind(d) = (sum over windows of the number of phases of that kind that START in the window with duration > d, strictly) / (sum over windows of the number of phases of that kind that start in it),
both sums weighted by the draws (and the bin weights), as every v7 quantity. The denominator is `n_<kind>` of v7. Durations are those of v7 (`phase_states.parquet`, viewer clock): a phase cut by a gap
counts with its cut length. Grid: GRID_N = 60 thresholds per kind, log-spaced from 10 s to the longest duration (100th percentile) of the durations of that kind over the distinct phases that start in any window of the L
(all terrains, no label); stored in the JSON. `median` = the d where S crosses 0.5, linear in log d between the two grid points around it (NaN where S is already <= 0.5 at the first threshold or
stays above 0.5 at the last one), per draw; `diff` = ref - oth with the same draws.

Output out/v11_survival/survival.json (frozen) or survival_lab.json (lab): per terrain and comparison S and median of ref and oth, their difference (value + band at every d), raw and reweighted
("w", the one to read); `yardstick`: S and median per terrain over ALL windows (hour, distance and elapsed time defined, no label) and the contrasts HM - LL, LM - LL.

`--label lookahead` (2026-12-16): the same flights, windows, phases, grid, draws and bands, only the label is the NOVEMBER (look-ahead) one of decisive.py (design d1c, `real_tstar`, spec SPEC_D2): G = the
whole window [t, t + L] inside ONE contact lasting >= tau* (2285 s); A = alone-labelled windows (old == 1) that stay in their stretch for L seconds and that no lasting contact touches in [t, t + L]. Only
the comparison "real" (G - A); no past D, so no D requirement. Output survival_lookahead.json (frozen) / survival_lookahead_lab.json (lab), same layout, plus the yardstick.

    MOTION_POPULATION=relief80 XC_ITT4000=1 common/memguard.sh 6 uv run python -m analyses.motion.group.v11_survival [--terrains high]
    XC_FREEZE=1 MOTION_POPULATION=relief80 XC_ITT4000=1 common/memguard.sh 7 uv run python -m analyses.motion.group.v11_survival --label lookahead --terrains high
    XC_FREEZE=1 MOTION_POPULATION=relief80 XC_ITT4000=1 common/memguard.sh 6 uv run python -m analyses.motion.group.v11_survival
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("XC_ITT4000", "1")

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.group import decisive as dec
from analyses.motion.group import equal_windows as ew
from analyses.motion.group import near_miss_contacts as nm
from analyses.motion.group import v4
from analyses.motion.group import v5_class as v5
from analyses.motion.group import v6_past as v6
from analyses.motion.group import v7_clock_past as v7

HERE = Path(__file__).parent
OUT_DIR = Path(os.environ.get("V11_OUT", HERE / "out" / "v11_survival"))
OUT = OUT_DIR / ("survival.json" if fz.FREEZE else "survival_lab.json")
OUT_LOOKAHEAD = OUT_DIR / ("survival_lookahead.json" if fz.FREEZE else "survival_lookahead_lab.json")
KINDS = v7.KINDS
L_S, D_S = 2000, 600
GRID_N, GRID_MIN_S, GRID_PCT = 60, 10.0, 100.0  # 2026-12-16: grid to the longest phase (was 25 points to the 99th percentile)
COMPARISONS = v7.COMPARISONS
N_KIND = {k: f"n_{k}" for k in KINDS}


# --- the window features -------------------------------------------------------------------------------------------------------------------------

def distinct_durations(pw, kind, cell, a, L):
    """Durations (s) of the distinct phases of `kind` that start in at least one of the windows [a, a + L) of the flights `cell` (a phase in two overlapping windows counts once), as
    `PhaseWindows.glide_lengths`."""
    _, hi, s_lo = pw.ranges(cell, a, L)
    d = np.zeros(len(pw.start) + 1)
    np.add.at(d, s_lo, 1.0)
    np.add.at(d, hi, -1.0)
    seen = np.cumsum(d)[:-1] > 0.5
    return pw.dur[seen & (pw.kind == KINDS.index(kind))]


def make_grid(pw, cell, a, L):
    """{kind: GRID_N thresholds (s)}, log-spaced from GRID_MIN_S to the GRID_PCT-th percentile of the durations of the distinct phases of that kind starting in the windows."""
    grid = {}
    for k in KINDS:
        d = distinct_durations(pw, k, cell, a, L)
        grid[k] = np.geomspace(GRID_MIN_S, max(float(np.percentile(d, GRID_PCT)), 2 * GRID_MIN_S), GRID_N)
    return grid


def survival_features(pw, cell, a, L, grid):
    """(windows, 3 + 3 + 3 * GRID_N): o_glide, o_search, o_climb (the labelled time, as v7, first three columns, used for the hours), n_glide, n_search, n_climb (the phases that start in the window),
    then for each kind and each threshold d of `grid[kind]` the number of those phases with duration > d (strictly)."""
    cell = np.asarray(cell, np.int64)
    a = np.asarray(a, float)
    _, hi, s_lo = pw.ranges(cell, a, L)
    base = pw.features(cell, a, L)  # v7 features, no tail thresholds
    cols = [base[:, [v7.COL["o_glide"], v7.COL["o_search"], v7.COL["o_climb"]]]]
    cols.append(base[:, [v7.COL["n_glide"], v7.COL["n_search"], v7.COL["n_climb"]]])
    for j, k in enumerate(KINDS):
        is_k = pw.kind == j
        for d in grid[k]:
            cs = np.r_[0.0, np.cumsum(is_k & (pw.dur > d))]
            cols.append((cs[hi] - cs[s_lo])[:, None])
    return np.hstack(cols)


def col_names(grid):
    return ["o_glide", "o_search", "o_climb"] + [N_KIND[k] for k in KINDS] + [f"gt_{k}_{i}" for k in KINDS for i in range(len(grid[k]))]


def split_sums(R, grid):
    """{kind: (S (rows, K), n (rows,))} from the weighted sums R (rows, columns of survival_features): S = (weighted number of phases longer than d) / (weighted number of phases)."""
    out, pos = {}, 6
    for j, k in enumerate(KINDS):
        K = len(grid[k])
        n = R[:, 3 + j]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[k] = (R[:, pos:pos + K] / n[:, None], n)
        pos += K
    return out


def median_from_S(d, S):
    """(rows,) the d where S (rows, K; non-increasing along the thresholds d) crosses 0.5, linear in log d between the two grid points around the crossing; NaN where S[:, 0] <= 0.5 (the median is
    below the grid) or S[:, -1] > 0.5 (above it), or S is undefined."""
    S = np.asarray(S, float)
    ld = np.log(np.asarray(d, float))
    below = S <= 0.5
    j = np.argmax(below, axis=1)
    has = below.any(axis=1) & (j > 0) & np.isfinite(S[:, 0])
    jm = np.maximum(j, 1)
    r = np.arange(len(S))
    s0, s1 = S[r, jm - 1], S[r, jm]
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = (s0 - 0.5) / (s0 - s1)
    return np.where(has, np.exp(ld[jm - 1] + frac * (ld[jm] - ld[jm - 1])), np.nan)


def quote_curve(x):
    """{"value": [K], "band": [[K], [K]]} of the rows (estimate, draws) x (rows, K), NaN left out of the band."""
    return v4.quote(x)


def curves(R, grid):
    """{kind: {"S": rows x K, "median": rows}} from the weighted sums R."""
    sp = split_sums(R, grid)
    return {k: {"S": S, "median": median_from_S(grid[k], S)} for k, (S, _) in sp.items()}


def quote_pair(cr, co):
    """{kind: {"S": {ref, oth, diff}, "median": {ref, oth, diff}}}: the quotes of the curves of the reference and the other set and of ref - oth (same draws)."""
    out = {}
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k in KINDS:
            out[k] = {"S": {"ref": quote_curve(cr[k]["S"]), "oth": quote_curve(co[k]["S"]), "diff": quote_curve(cr[k]["S"] - co[k]["S"])},
                      "median": {"ref": v4.q1(cr[k]["median"]), "oth": v4.q1(co[k]["median"]), "diff": v4.q1(cr[k]["median"] - co[k]["median"])}}
    return out


def compare(U, A, ref_idx, oth_idx, D, spec, grid):
    """As v7.compare for the survival curves: raw and reweighted (the other set reweighted to the reference on the bins `spec`, the same draws). None where a set is empty."""
    if not len(ref_idx) or not len(oth_idx):
        return None
    cell_r, cell_o = U.cell[ref_idx], U.cell[oth_idx]
    br, bo, nbins, _ = v4.make_bins({k: getattr(U, k)[ref_idx] for k, _ in spec}, {k: getattr(U, k)[oth_idx] for k, _ in spec}, spec)
    w_oth, w_ref, ess, _, _ = v4.bin_weights(D, cell_r, br, cell_o, bo, nbins)
    X = lambda idx: A[idx]
    Rr_raw, Rr_w = v4.weighted_sums(X, ref_idx, cell_r, br, D, (None, w_ref))
    Ra_raw, Ra_w = v4.weighted_sums(X, oth_idx, cell_o, bo, D, (None, w_oth))
    out = {"counts": {"flights": int(len(np.intersect1d(U.flight[ref_idx], U.flight[oth_idx]))), "ref_windows": int(len(ref_idx)), "oth_windows": int(len(oth_idx)),
                      "ref_hours": float(A[ref_idx][:, :3].sum() / 3600), "oth_hours": float(A[oth_idx][:, :3].sum() / 3600)}, "ess_other_reweighted": v4.ess_numbers(ess)}
    for name, (Rg, Ra) in (("raw", (Rr_raw, Ra_raw)), ("w", (Rr_w, Ra_w))):
        out[name] = quote_pair(curves(Rg, grid), curves(Ra, grid))
    return out


def yardstick(U, A, Dm, ok, grid):
    """Per terrain S and median over all windows with `ok` (no label), and the contrasts HM - LL, LM - LL (same draws)."""
    X = lambda idx: A[idx]
    res, cv = {}, {}
    for t in v4.TERRAINS:
        idx = np.flatnonzero(ok & (U.terrain == t))
        (R,) = v4.weighted_sums(X, idx, U.cell[idx], np.zeros(len(idx), np.int64), Dm, (None,))
        cv[t] = curves(R, grid)
        res[t] = {k: {"S": quote_curve(cv[t][k]["S"]), "median": v4.q1(cv[t][k]["median"])} for k in KINDS}
        res[t]["windows"] = int(len(idx))
    for name, a, b in (("HM-LL", "high", "lowland"), ("LM-LL", "low", "lowland")):
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res[name] = {k: {"S": quote_curve(cv[a][k]["S"] - cv[b][k]["S"]), "median": v4.q1(cv[a][k]["median"] - cv[b][k]["median"])} for k in KINDS}
    return res


def lookahead_masks(lasting, cell, utc, start, old, L, stretch_end):
    """(g, a) of the November (look-ahead) label, as decisive.run_itt design ("d1c", "real_tstar"): G = [t, t + L] inside one lasting contact (`lasting` = v6.Contacts of the intervals >= tau*; the
    window is the past of t + L); A = alone label (old == 1), the window stays in its stretch (start + L <= stretch_end, False where there is none) and no lasting contact touches [t, t + L]."""
    cont = start + L <= stretch_end
    g = lasting.covered(cell, utc + L, L)
    a = (old == 1) & cont & ~lasting.touched(cell, utc + L, L)
    return g, a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--terrains", nargs="+", default=list(v4.TERRAINS), help="comparisons only for these terrains (the yardstick always has all)")
    ap.add_argument("--label", choices=("past", "lookahead"), default="past", help="past: G_past/A_past (default); lookahead: the November label of decisive.py (comparison real only)")
    ap.add_argument("--redo", action="store_true", help="recompute the cells already in the JSON")
    args = ap.parse_args()
    out_path = OUT_LOOKAHEAD if args.label == "lookahead" else OUT
    L, D = L_S, D_S
    ft = v4.flight_table()
    Dm = v4.draw_matrix(ft["pilot"].to_numpy(), ft["date"].to_numpy(), flight_id=ft.index.to_numpy())
    terr = v4.piece_terrain()
    dep = v5.departure_table()
    rows = dep.loc[dep["flight_id"].isin(ft.index), "row"].to_numpy()
    route = v5.coarse_routes(rows, len(dep))
    tracks = v6.coarse_tracks(rows, len(dep))
    fl_id, fl_t = v5.itt_departures()
    frame = v6.real_frame()
    real, near = v6.contacts_of(frame, ft), v6.contacts_of(nm.read_all(), ft)
    ph = pd.read_parquet(v7.PHASES, columns=["flight_id", "kind", "cls", "duration", "t_start"])
    ph = ph[ph["flight_id"].isin(ft.index) & ph["kind"].isin(KINDS)].astype({"kind": str, "cls": str})
    pw = v7.PhaseWindows(ph, ft["cell"])  # the durations only: no geometry needed
    del ph
    print(f"{len(real.on)} real pair intervals, {len(near.on)} near-miss ones, {len(pw.start)} phases", flush=True)
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    U = v6.prepare(v4.read_itt(ft, terr, L), ft, dep, route, tracks, fl_id, fl_t)
    old = U.label[:, 0]
    a_win = U.start - ft["shift"].reindex(U.flight).to_numpy()
    base_ok = ~np.isnan(U.hour) & ~np.isnan(U.dist) & ~np.isnan(U.elapsed)
    grid = make_grid(pw, U.cell[base_ok], a_win[base_ok], L)
    A = survival_features(pw, U.cell, a_win, L, grid)
    print("ITT", L, U.n, "windows, features", A.shape, f"{A.nbytes / 1e6:.0f} MB; grid ends (s):", {k: round(float(g[-1])) for k, g in grid.items()}, flush=True)
    res["params"] = {"n_boot": v4.N_BOOT, "band": f"{fz.LEVEL}% percentile band of the v4 pigeonhole bootstrap ({'x'.join(fz.FACTORS)})", "freeze": fz.FREEZE, "factors": list(fz.FACTORS), "L_s": L, "D_s": D,
                     "specs": {v7.VARIANT: [[n, c] for n, c in v6.SPECS[v7.VARIANT]]}, "flights_in_table": len(ft), "comparisons": COMPARISONS, "kinds": list(KINDS),
                     "grid_s": {k: g.tolist() for k, g in grid.items()}, "grid": f"{GRID_N} thresholds per kind, log-spaced from {GRID_MIN_S:.0f} s to the {GRID_PCT:g}th percentile of the durations of that kind",
                     "S": "weighted number of phases of the kind starting in the window with duration > d over the weighted number starting in it; ratio of sums",
                     "median": "d where S crosses 0.5, linear in log d between grid points; NaN outside the grid", "phases": str(v7.PHASES)}
    if args.label == "lookahead":
        res["params"].update({"label": "november look-ahead (decisive.py design d1c, real_tstar)", "tau_star_s": dec.TAUS["tstar"], "specs": {"d2": [[n, c] for n, c in dec.SPEC_D2]},
                              "comparisons": ["real"], "D_s": None,
                              "G": "[t, t + L] inside one real contact lasting >= tau* (real.covered(cell, utc + L, L))",
                              "A": "old == 1, start + L <= end of the q = 0.1 stretch, no real contact lasting >= tau* touching [t, t + L]"})
    fz.stamp(res, "relief80, group contact windows, survival of the phase durations of the " + ("November look-ahead label" if args.label == "lookahead" else "past-only label") + " (v11)", departure=None)
    if "yardstick" not in res or args.redo:
        res["yardstick"] = yardstick(U, A, Dm, base_ok, grid)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res))
    if args.label == "lookahead":
        lasting = dec.lasting_contacts(frame, ft, dec.TAUS["tstar"])
        g, a = lookahead_masks(lasting, U.cell, U.utc, U.start, old, L, v4.stretch_end(ew.read_stretches(), U.flight, U.start))
        print(f"look-ahead label (tau* {dec.TAUS['tstar']} s): windows with hour/dist/elapsed {base_ok.sum()}, G {(g & base_ok).sum()}, A {(a & base_ok).sum()}", flush=True)
        for t in args.terrains:
            cell = res.setdefault(t, {})
            if "real" in cell and not args.redo:
                continue
            t0 = time.time()
            inside = base_ok & (U.terrain == t)
            ri, oi = v4.paired_idx(U, g & inside, a & inside)
            cell["real"] = compare(U, A, ri, oi, Dm, dec.SPEC_D2, grid)
            out_path.write_text(json.dumps(res))
            print(f"  {L} {t} look-ahead: flights {(cell['real'] or {'counts': {'flights': 0}})['counts']['flights']}, {time.time() - t0:.0f} s", flush=True)
        print("written", out_path, flush=True)
        return
    U.sstr = v6.past_straightness(tracks, U.row, U.clock, D)
    t_real, g, a, p, a_clean = v7.labels(real, near, U.cell, U.utc, old, D)
    ok = base_ok & (U.elapsed >= D) & ~np.isnan(U.sstr)
    print(f"D = {D} s: windows ok {ok.sum()}, G_past {(g & ok).sum()}, A_past {(a & ok).sum()}, P_past {(p & ok).sum()}, A clean {(a_clean & ok).sum()}", flush=True)
    spec = v6.SPECS[v7.VARIANT]
    for t in args.terrains:
        cell = res.setdefault(t, {})
        if all(k in cell for k in COMPARISONS) and not args.redo:
            continue
        t0 = time.time()
        inside = ok & (U.terrain == t)
        for kind, (ref, oth) in {"real": (g, a), "near": (p, a_clean), "GP": (g, p)}.items():
            ri, oi = v4.paired_idx(U, ref & inside, oth & inside)
            cell[kind] = compare(U, A, ri, oi, Dm, spec, grid)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(res))
        n = {k: (cell[k] or {"counts": {"flights": 0}})["counts"]["flights"] for k in COMPARISONS}
        print(f"  {L} {t} D={D}: flights {n}, {time.time() - t0:.0f} s", flush=True)
    OUT.write_text(json.dumps(res))
    print("written", OUT, flush=True)


if __name__ == "__main__":
    main()
