"""Extra motion analyses of the paper outline v3 on the relief80 population (profile_80: lowland / low mountains / high mountains, open and closed).

Per-flight features come from `extra_features.py` (coarse routes), turn-backs from the cache flights table and `turnbacks_events.parquet`. Every band is the 90% band
(5th and 95th percentile) of the two-way bootstrap of `relief80_common.TwoWay`: pilots and days drawn with replacement, a flight weighs a_pilot * b_day.
Output: out/relief80_extra.json, one key per analysis:

  first_passage   per cell (terrain/course): F_r(t) = share of the flights that reach r km from the take-off before landing, by time t (cumulative incidence: landing is a
                  competing risk, so no Kaplan-Meier), its plateau (share that ever reaches r) and the median time to r among those that reach it (and the same at purity 0.9)
  range_growth    per cell: net displacement D and radius of gyration R of the route against the elapsed time tau and the path length s: quartiles over the flights that
                  reach the lag, band of the median, log-log slope of the median on a window
  same_pilots     pilots with >= 3 flights in each of two terrains: turn-back rate, C(u), end-to-start / path compared between the two terrains for those pilots and for all pilots
  wind            lowland and high-mountain open flights of 40-80 km by median |W| of the day (climb drift, windows of 60 min): rate and C(u) per class
  near_takeoff    turn-backs within 3 km of the take-off or in the first 15 min: shares, height above the launch, rate with and without them

    common/memguard.sh 3 uv run python -m analyses.motion.paper.run_extra [--only first_passage ...] [--boots 1000]
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.paper import extra_features as ef
from analyses.motion.paper import launch
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
OUT = fz.out("relief80_extra.json")
WIND = Path("/Volumes/SSD_DATA/xc-lab/motion/lowland/wind_climb60_win60/chunks")
EVENTS = launch.EVENTS
TERRAINS = rc.TERRAINS
COURSES = ("open", "closed")
GRID_S = np.geomspace(200.0, 36000.0, 70)  # s; time grid of F_r(t)
SUPPORT = 0.8  # a flight enters the lag u when its route length >= u / SUPPORT, as the memory runs (model/autocorr.py)
WINDOWS = {"tau": (1800, 14400), "s": (5, 100)}  # the log-log slope of the median is fitted between these lags
NEAR_M, EARLY_S = 3000.0, 900.0
WIND_CLASSES = ((0, 2), (2, 3), (3, 4), (4, np.inf))
WIND_COHORT_KM = (40, 80)
MIN_PER_TERRAIN = 3  # flights of a pilot in each of the two terrains
PAIRS = (("lowland", "low mountains"), ("low mountains", "high mountains"), ("lowland", "high mountains"))


# ---------------------------------------------------------------------------------------------------------------- helpers
def band(draws, value=None):
    """{"value", "band": [lo, hi]} of the draws along axis 0 (5th and 95th percentiles); value = the point estimate."""
    d = np.asarray(draws, float)
    lo, hi = np.nanpercentile(d, list(fz.PCT), axis=0)
    return {"value": None if value is None else value, "band": [lo, hi]}


def cells(fl, p90=False):
    """{"terrain/course": mask}; the terrain is profile_80 (profile_90 for the robustness)."""
    col = fl["profile_90"] if p90 else fl["profile_80"]
    closed = fl["closed"].to_numpy(bool)
    out = {}
    for t in TERRAINS:
        m = (col == t).to_numpy()
        out[f"{t}/open"], out[f"{t}/closed"] = m & ~closed, m & closed
    return out


def weighted_quantile_prep(x):
    """Sorted finite values of x and their indices, for weighted medians."""
    i = np.flatnonzero(np.isfinite(x))
    o = np.argsort(x[i], kind="stable")
    return i[o], x[i[o]]


def wmedian(order, xs, w):
    """Weighted median of the sorted values xs with the weights w[order]."""
    cw = np.cumsum(w[order])
    return xs[min(np.searchsorted(cw, 0.5 * cw[-1]), len(xs) - 1)]


def wratio(w, num, den):
    """Weighted ratio w @ num / w @ den per column, NaN where the denominator is 0 (an empty group)."""
    a, b = w @ num, w @ den
    return np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)


def loglog_slope(x, y):
    """Slope of log y on log x over the finite pairs (NaN if fewer than 3)."""
    ok = np.isfinite(y) & (y > 0)
    return float(np.polyfit(np.log(np.asarray(x)[ok]), np.log(y[ok]), 1)[0]) if ok.sum() >= 3 else np.nan


# ------------------------------------------------------------------------------------------------ 1. first passage
def fp_prepare(T, idx):
    """For the flights `idx` of a cell and the first-passage times T (NaN never): the reaching flights sorted by time and their times."""
    r = idx[np.isfinite(T[idx])]
    o = np.argsort(T[r], kind="stable")
    return r[o], T[r[o]]


def fp_stats(reach, ts, w_cell_total, w, grid=GRID_S):
    """(F on grid, plateau, median time among the reaching flights) for the weights w (indexed like the table)."""
    cw = np.cumsum(w[reach])
    j = np.searchsorted(ts, grid, side="right")
    F = np.where(j > 0, cw[np.maximum(j - 1, 0)], 0.0) / w_cell_total if len(ts) else np.zeros(len(grid))
    med = ts[min(np.searchsorted(cw, 0.5 * cw[-1]), len(ts) - 1)] if len(ts) else np.nan
    return F, (cw[-1] / w_cell_total if len(ts) else 0.0), med


def first_passage(fl, tw, masks, n_boot, p90_masks=None):
    out = {"r_km": list(ef.R_KM), "t_s": GRID_S.tolist(), "cells": {}, "p90": {}}
    for tag, ms in (("cells", masks), ("p90", p90_masks)):
        if ms is None:
            continue
        prep = {}
        for name, m in ms.items():
            idx = np.flatnonzero(m)
            prep[name] = {r: fp_prepare(fl[f"T_{r}km"].to_numpy(), idx) for r in ef.R_KM}
        pt = {name: {r: fp_stats(*prep[name][r], float(ms[name].sum()), np.ones(len(fl))) for r in ef.R_KM} for name in ms}
        draws = {name: {r: [np.empty((n_boot, len(GRID_S))), np.empty(n_boot), np.empty(n_boot)] for r in ef.R_KM} for name in ms}
        for b in range(n_boot):
            w = tw.w(b)
            for name in ms:
                tot = w[ms[name]].sum()
                for r in ef.R_KM:
                    F, pl, md = fp_stats(*prep[name][r], tot, w)
                    draws[name][r][0][b], draws[name][r][1][b], draws[name][r][2][b] = F, pl, md
        for name, m in ms.items():
            cell = {"flights": int(m.sum()), "pilots": int(fl.loc[m, "pilot"].nunique()), "F": {}, "plateau": {}, "median_s": {}}
            for r in ef.R_KM:
                F, pl, md = pt[name][r]
                cell["F"][str(r)] = band(draws[name][r][0], F.tolist())
                cell["plateau"][str(r)] = band(draws[name][r][1], float(pl))
                cell["median_s"][str(r)] = band(draws[name][r][2], float(md))
            out[tag][name] = cell
    return out


# ---------------------------------------------------------------------------------------------------- 2. range growth
def range_growth(fl, tw, masks, n_boot):
    cols = {"tau": [f"{k}_t{t}" for t in ef.TAU_S for k in "D"], "s": [f"{k}_s{s}" for s in ef.S_KM for k in "D"]}
    lags = {"tau": list(ef.TAU_S), "s": list(ef.S_KM)}
    out = {"tau_s": list(ef.TAU_S), "s_km": list(ef.S_KM), "cells": {}, "slope_window": WINDOWS}
    for name, m in masks.items():
        idx = np.flatnonzero(m)
        cell = {"flights": int(m.sum())}
        for ax in ("tau", "s"):
            lo, hi = WINDOWS[ax]
            sel = [i for i, v in enumerate(lags[ax]) if lo <= v <= hi]
            for obj in "DR":
                names = [f"{obj}_{'t' if ax == 'tau' else 's'}{v}" for v in lags[ax]]
                X = np.column_stack([fl[c].to_numpy()[idx] for c in names])
                n = np.isfinite(X).sum(0)
                q = np.array([np.nanpercentile(X[:, j], [25, 50, 75]) if n[j] >= 30 else [np.nan] * 3 for j in range(X.shape[1])])
                prep = [weighted_quantile_prep(X[:, j]) if n[j] >= 30 else None for j in range(X.shape[1])]
                med = np.full((n_boot, X.shape[1]), np.nan)
                slope = np.empty(n_boot)
                for b in range(n_boot):
                    w = tw.w(b)[idx]
                    for j, p in enumerate(prep):
                        if p is not None:
                            med[b, j] = wmedian(p[0], p[1], w)
                    slope[b] = loglog_slope(np.array(lags[ax], float)[sel], med[b, sel])
                cell[f"{obj}_{ax}"] = {"n": n.tolist(), "q25": q[:, 0].tolist(), "median": band(med, q[:, 1].tolist()), "q75": q[:, 2].tolist(),
                                       "slope": band(slope, loglog_slope(np.array(lags[ax], float)[sel], q[sel, 1]))}
        out["cells"][name] = cell
    return out


# ---------------------------------------------------------------------------------------------------- 3. same pilots
def ratio_columns(fl):
    """Numerator and denominator columns (n flights x m statistics) of the ratio statistics, and their names."""
    L = fl["L_c"].to_numpy(float)
    num, den, names = [], [], []
    num.append(1e5 * fl["n_tb"].to_numpy(float)), den.append(L), names.append("rate_per_100km")
    for u in (10, 30):
        ok = (L >= u * 1e3 / SUPPORT) & (fl[f"cc_{u}"].to_numpy() > 0)
        num.append(np.where(ok, fl[f"cn_{u}"].to_numpy(), 0.0)), den.append(np.where(ok, fl[f"cc_{u}"].to_numpy(), 0.0)), names.append(f"C_{u}km")
        okc = ok & (L >= WIND_COHORT_KM[0] * 1e3) & (L < WIND_COHORT_KM[1] * 1e3)
        num.append(np.where(okc, fl[f"cn_{u}"].to_numpy(), 0.0)), den.append(np.where(okc, fl[f"cc_{u}"].to_numpy(), 0.0)), names.append(f"C_{u}km_40-80")
    num.append(fl["chord"].to_numpy(float) / L), den.append(np.ones(len(fl))), names.append("end_to_start_over_path")
    return np.column_stack(num), np.column_stack(den), names


def same_pilots(fl, tw, n_boot):
    N, D, names = ratio_columns(fl)
    closed = fl["closed"].to_numpy(bool)
    out = {"stats": names, "min_flights": MIN_PER_TERRAIN, "pairs": {}}
    for course in ("open", "all"):
        inc = ~closed if course == "open" else np.ones(len(fl), bool)
        use = list(range(len(names))) if course == "open" else list(range(len(names) - 1))  # end-to-start is not defined for closed courses
        for a, b in PAIRS:
            ma, mb = inc & (fl["profile_80"] == a).to_numpy(), inc & (fl["profile_80"] == b).to_numpy()
            ca, cb = fl.loc[ma, "pilot"].value_counts(), fl.loc[mb, "pilot"].value_counts()
            same = set(ca[ca >= MIN_PER_TERRAIN].index) & set(cb[cb >= MIN_PER_TERRAIN].index)
            sm = fl["pilot"].isin(same).to_numpy()
            groups = {"all_A": ma, "all_B": mb, "same_A": ma & sm, "same_B": mb & sm}

            sub = {k: (np.flatnonzero(m), N[m][:, use], D[m][:, use]) for k, m in groups.items()}

            def val(w):
                return {k: wratio(w[i], n, d) for k, (i, n, d) in sub.items()}

            pt = val(np.ones(len(fl)))
            dr = {k: np.empty((n_boot, len(use))) for k in groups}
            for i in range(n_boot):
                v = val(tw.w(i))
                for k in groups:
                    dr[k][i] = v[k]
            # per pilot: sign of B - A, among the same pilots, against the sign of the contrast of all pilots
            pil = {}
            for s, j in zip(use, range(len(use))):
                sa = pd.Series(N[ma & sm][:, s]).groupby(fl.loc[ma & sm, "pilot"].to_numpy()).sum() / pd.Series(D[ma & sm][:, s]).groupby(fl.loc[ma & sm, "pilot"].to_numpy()).sum()
                sb = pd.Series(N[mb & sm][:, s]).groupby(fl.loc[mb & sm, "pilot"].to_numpy()).sum() / pd.Series(D[mb & sm][:, s]).groupby(fl.loc[mb & sm, "pilot"].to_numpy()).sum()
                dd = (sb - sa).dropna()
                pil[names[s]] = {"pilots": int(len(dd)), "median_diff": float(dd.median()) if len(dd) else None,
                                 "share_same_sign_as_all": float((np.sign(dd) == np.sign(pt["all_B"][j] - pt["all_A"][j])).mean()) if len(dd) else None}
            res = {"pilots_same": len(same), "flights": {k: int(m.sum()) for k, m in groups.items()}, "per_pilot": pil, "stats": {}}
            for j, s in enumerate(use):
                st = {}
                for k in groups:
                    st[k] = band(dr[k][:, j], float(pt[k][j]))
                st["diff_all"] = band(dr["all_B"][:, j] - dr["all_A"][:, j], float(pt["all_B"][j] - pt["all_A"][j]))
                st["diff_same"] = band(dr["same_B"][:, j] - dr["same_A"][:, j], float(pt["same_B"][j] - pt["same_A"][j]))
                st["diff_same_minus_all"] = band((dr["same_B"][:, j] - dr["same_A"][:, j]) - (dr["all_B"][:, j] - dr["all_A"][:, j]),
                                                 float((pt["same_B"][j] - pt["same_A"][j]) - (pt["all_B"][j] - pt["all_A"][j])))
                if names[s] == "rate_per_100km":
                    st["ratio_all"] = band(dr["all_B"][:, j] / dr["all_A"][:, j], float(pt["all_B"][j] / pt["all_A"][j]))
                    st["ratio_same"] = band(dr["same_B"][:, j] / dr["same_A"][:, j], float(pt["same_B"][j] / pt["same_A"][j]))
                res["stats"][names[s]] = st
            out["pairs"][f"{course}/{a}|{b}"] = res
    return out


# ------------------------------------------------------------------------------------------------------------ 4. wind
def flight_wind():
    """Median |W| (m/s) of the climb-drift wind of each flight of the wind cache (windows with >= 2 climbs): Series by flight_id."""
    w = pd.concat([pd.read_parquet(f, columns=["flight_id", "n_climbs", "climb_wx", "climb_wy"]) for f in sorted(glob.glob(str(WIND / "chunk_*_windows.parquet")))])
    w = w[(w["n_climbs"] >= 2) & w["climb_wx"].notna()]
    return np.hypot(w["climb_wx"], w["climb_wy"]).groupby(w["flight_id"].to_numpy()).median()


def wind_class(W):
    """Index of the class WIND_CLASSES of each wind speed (-1 where W is NaN)."""
    k = np.full(len(W), -1)
    for i, (lo, hi) in enumerate(WIND_CLASSES):
        k[np.isfinite(W) & (W >= lo) & (W < hi)] = i
    return k


def wind_analysis(fl, tw, n_boot):
    W = fl["flight_id"].map(flight_wind()).to_numpy(float)
    cls = wind_class(W)
    N, D, names = ratio_columns(fl)
    keep = [names.index(n) for n in ("rate_per_100km", "C_10km", "C_30km")]
    L = fl["L_c"].to_numpy(float)
    coh = (L >= WIND_COHORT_KM[0] * 1e3) & (L < WIND_COHORT_KM[1] * 1e3) & ~fl["closed"].to_numpy(bool)
    out = {"classes_ms": [[lo, None if hi == np.inf else hi] for lo, hi in WIND_CLASSES], "cohort_km": list(WIND_COHORT_KM), "stats": [names[k] for k in keep] + ["C_20km"],
           "wind_source": str(WIND), "cells": {}}
    # C at 20 km is not in ratio_columns (it serves 10 and 30): add it here
    ok20 = (L >= 20e3 / SUPPORT) & (fl["cc_20"].to_numpy() > 0)
    Nw = np.column_stack([N[:, keep], np.where(ok20, fl["cn_20"].to_numpy(), 0.0)])
    Dw = np.column_stack([D[:, keep], np.where(ok20, fl["cc_20"].to_numpy(), 0.0)])
    for terr in ("lowland", "high mountains"):
        base = coh & (fl["profile_80"] == terr).to_numpy()
        covered = base & (cls >= 0)
        cell = {"flights_in_cohort": int(base.sum()), "flights_with_wind": int(covered.sum()), "classes": {}}
        groups = {f"{lo}-{hi if hi != np.inf else 'inf'}": covered & (cls == i) for i, (lo, hi) in enumerate(WIND_CLASSES)}
        groups["calm_<3"] = covered & (cls <= 1)
        groups["windy_>=3"] = covered & (cls >= 2)
        sm = {}
        cp, wp = fl.loc[groups["calm_<3"], "pilot"].value_counts(), fl.loc[groups["windy_>=3"], "pilot"].value_counts()
        same = set(cp[cp >= MIN_PER_TERRAIN].index) & set(wp[wp >= MIN_PER_TERRAIN].index)
        sp = fl["pilot"].isin(same).to_numpy()
        groups["same_calm"], groups["same_windy"] = groups["calm_<3"] & sp, groups["windy_>=3"] & sp

        sub = {k: (np.flatnonzero(m), Nw[m], Dw[m]) for k, m in groups.items()}

        def val(w):
            return {k: wratio(w[i], n, d) for k, (i, n, d) in sub.items()}

        pt = val(np.ones(len(fl)))
        dr = {k: np.empty((n_boot, Nw.shape[1])) for k in groups}
        for i in range(n_boot):
            v = val(tw.w(i))
            for k in groups:
                dr[k][i] = v[k]
        sn = out["stats"]
        for k, m in groups.items():
            cell["classes"][k] = {"flights": int(m.sum()), "pilots": int(fl.loc[m, "pilot"].nunique()), "median_W": float(np.nanmedian(W[m])) if m.any() else None,
                                  **{sn[j]: band(dr[k][:, j], float(pt[k][j])) for j in range(len(sn))}}
        cell["windy_minus_calm"] = {sn[j]: band(dr["windy_>=3"][:, j] - dr["calm_<3"][:, j], float(pt["windy_>=3"][j] - pt["calm_<3"][j])) for j in range(len(sn))}
        cell["same_pilots_windy_minus_calm"] = {"pilots": len(same), **{sn[j]: band(dr["same_windy"][:, j] - dr["same_calm"][:, j],
                                                                                    float(pt["same_windy"][j] - pt["same_calm"][j])) for j in range(len(sn))}}
        out["cells"][terr] = cell
    out["coverage"] = {t: {"flights_open_all": int(((fl["profile_80"] == t) & ~fl["closed"]).sum()),
                           "with_wind": int((((fl["profile_80"] == t) & ~fl["closed"]).to_numpy() & (cls >= 0)).sum())} for t in TERRAINS}
    return out


# ------------------------------------------------------------------------------------------------- 5. near the take-off
def near_takeoff(fl, tw, n_boot):
    ev = pd.read_parquet(EVENTS)
    near = ev["dist_takeoff_m"] < NEAR_M
    early = ev["t_since_start_s"] < EARLY_S
    ev["near"], ev["early"] = near.to_numpy(), early.to_numpy()
    try:
        h = pd.read_parquet(launch.OUT)
        ev = ev.merge(h, on=["flight_id", "k"], how="left")
    except FileNotFoundError:
        ev["h_tb_m"] = ev["hmax_before_m"] = ev["gain300_m"] = np.nan
    pos = pd.Series(np.arange(len(fl)), index=fl["flight_id"].to_numpy())
    L, ms = fl["L_c"].to_numpy(float), cells(fl)
    cnt = lambda sel: np.bincount(pos[ev.loc[sel, "flight_id"].to_numpy()].to_numpy(), minlength=len(fl)).astype(float)
    variants = {"all": np.ones(len(ev), bool), "without_near_3km": ~ev["near"].to_numpy(), "without_first_15min": ~ev["early"].to_numpy(),
                "without_either": ~(ev["near"] | ev["early"]).to_numpy(), "near_3km_only": ev["near"].to_numpy()}
    C = {k: cnt(v) for k, v in variants.items()}
    boot = {name: {k: np.empty(n_boot) for k in C} for name in ms}
    for b in range(n_boot):
        w = tw.w(b)
        for name, m in ms.items():
            for k in C:
                boot[name][k][b] = rc.rate100(w[m] @ C[k][m], w[m] @ L[m])
    out = {"near_m": NEAR_M, "early_s": EARLY_S, "cells": {}}
    for name, m in ms.items():
        t, c = name.split("/")
        g = ev[(ev["terrain"] == t) & (ev["closed"] == (c == "closed"))]
        low = g["h_tb_m"].notna()
        cell = {"turnbacks": int(len(g)), "share_near_3km": float(g["near"].mean()), "share_first_15min": float(g["early"].mean()),
                "share_both": float((g["near"] & g["early"]).mean()), "share_either": float((g["near"] | g["early"]).mean()),
                "median_time_s_near": float(g.loc[g["near"], "t_since_start_s"].median()), "median_time_s_far": float(g.loc[~g["near"], "t_since_start_s"].median()),
                "median_arc_km_near": float(g.loc[g["near"], "s_m"].median() / 1e3), "median_dist_km_near": float(g.loc[g["near"], "dist_takeoff_m"].median() / 1e3),
                "share_return_near": float((g.loc[g["near"], "outcome"] == "return").mean()), "share_return_far": float((g.loc[~g["near"], "outcome"] == "return").mean()),
                "types_near": g.loc[g["near"], "type"].value_counts(normalize=True).round(3).to_dict(),
                "rate_per_100km": {k: band(boot[name][k], float(rc.rate100(C[k][m].sum(), L[m].sum()))) for k in C}}
        tp = fl["type"].to_numpy()
        cell["by_declared_type"] = {str(t_): {"flights": int((m & (tp == t_)).sum()), "turnbacks": int(C["all"][m & (tp == t_)].sum()),
                                              "rate_all": float(rc.rate100(C["all"][m & (tp == t_)].sum(), L[m & (tp == t_)].sum())),
                                              "rate_without_near_3km": float(rc.rate100(C["without_near_3km"][m & (tp == t_)].sum(), L[m & (tp == t_)].sum())),
                                              "share_near_3km": float(C["near_3km_only"][m & (tp == t_)].sum() / max(C["all"][m & (tp == t_)].sum(), 1))}
                                    for t_ in pd.unique(tp[m])}
        if low.any():
            for nm, sel in (("near", g["near"]), ("far", ~g["near"]), ("early", g["early"])):
                s = g[sel & low]
                cell[f"height_{nm}"] = {"n": int(len(s)), "median_h_tb_m": float(s["h_tb_m"].median()), "q25_q75_h_tb_m": [float(s["h_tb_m"].quantile(.25)), float(s["h_tb_m"].quantile(.75))],
                                        "median_hmax_before_m": float(s["hmax_before_m"].median()), "share_h_tb_below_300m": float((s["h_tb_m"] < 300).mean()),
                                        "median_gain300_m": float(s["gain300_m"].median()), "share_tow_like_gain300_above_200m": float((s["gain300_m"] > 200).mean())}
        out["cells"][name] = cell
    return out


# -------------------------------------------------------------------------------------------------------------- main
def load_table():
    return ef.load()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="*", choices=("first_passage", "range_growth", "same_pilots", "wind", "near_takeoff"))
    p.add_argument("--boots", type=int, default=rc.N_BOOT)
    p.add_argument("--boots_range", type=int, default=200)
    a = p.parse_args()
    fl = load_table()
    tw = rc.TwoWay(fl, n_boot=max(a.boots, a.boots_range))
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = a.only or ("first_passage", "range_growth", "same_pilots", "wind", "near_takeoff")
    p90 = cells(fl, p90=True) if "profile_90" in fl and fl["profile_90"].notna().any() else None
    for name in todo:
        if name == "first_passage":
            res[name] = first_passage(fl, tw, cells(fl), a.boots, p90)
        elif name == "range_growth":
            res[name] = range_growth(fl, tw, cells(fl), a.boots_range)
        elif name == "same_pilots":
            res[name] = same_pilots(fl, tw, a.boots)
        elif name == "wind":
            res[name] = wind_analysis(fl, tw, a.boots)
        elif name == "near_takeoff":
            res[name] = near_takeoff(fl, tw, a.boots)
        print("done", name, flush=True)
    res["params"] = {"boots": a.boots, "boots_range": a.boots_range, "bootstrap": fz.label("two-way (pilots x days), 90% band"), "seed": rc.SEED, "n_flights": int(len(fl)),
                     "grid_t_s": [float(GRID_S[0]), float(GRID_S[-1]), len(GRID_S)], "support": SUPPORT}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = json.dumps(res, indent=1, default=lambda o: None if (isinstance(o, float) and not np.isfinite(o)) else (o.tolist() if isinstance(o, np.ndarray) else float(o)))
    OUT.write_text(tmp.replace("NaN", "null").replace("Infinity", "null"))
    print(OUT)


if __name__ == "__main__":
    main()
