"""Same pilots across terrains, on the headline pipeline: rho-open flights, turn-backs after departure (referee fix 1).

The old result (relief80dep_rest.py --stage same, out/relief80dep_same_pilots.json) selects the flights by the CFD label (~closed) and counts the turn-backs of the cut chunks (arc
s >= s_dep). Here the class is rho > 0.8 (opening_rho02_08.parquet, via the departure table) and the turn-backs are counted as the headline rates
(relief80dep_opening.rates_after): events at t >= t_dep over the route after s_dep, flights with a departure only, so the all-pilots rates are the headline ones
(out/relief80dep_opening_rates.json, up to the number of bootstrap draws). C(10 km), C(30 km) are the tangent sums of the cut routes (features_dep3km.parquet).

Per pair (A, B) of terrains, among the open flights: pilots with >= 3 flights in each terrain are the same pilots. Per statistic (rate per 100 km, C(10 km), C(30 km)):
  all_A, all_B, same_A, same_B   value and 90% band (two-way bootstrap, pilots x days, relief80_common.TwoWay, as the headline bands) of the ratio of sums
  diff_all, diff_same, ratio_all, ratio_same   B - A and B / A of the pooled values
  paired    within-pilot difference B - A: each same pilot's own value (sum of numerators / sum of denominators of his flights) in B minus in A; `mean_diff` the mean over the
            pilots (equal weight, in a draw weighted by the pilot's bootstrap count a_p, pilots absent from the draw or without a day left out) with its 90% band;
            `median_diff`, `share_B_greater` (point values over the pilots)
Output out/relief80dep_same_pilots_rho.json.

    MOTION_POPULATION=relief80 common/memguard.sh 3 uv run python -m analyses.motion.paper.same_pilots_rho [--boots 1000]
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.paper import departure as dp
from analyses.motion.paper import relief80dep_chunks as ch
from analyses.motion.paper import run_extra as rex
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
OUT = fz.out("relief80dep_same_pilots_rho.json")
STATS = ("rate_per_100km", "C_10km", "C_30km")
MIN_PER_TERRAIN = rex.MIN_PER_TERRAIN
PAIRS = rex.PAIRS
N_BOOT = 1000


def build_table():
    """Per-flight table (rows of rc.load_flights): pilot, date, terrain (profile_80), opening_class, dep (has a departure), and the columns ratio_columns wants with the headline
    counting: n_tb = turn-backs at t >= t_dep, L_c = route after s_dep (m), chord, cn_u, cc_u of the cut route."""
    fl = rc.load_flights(with_profile90=False)
    t = pd.read_parquet(dp.TABLE)
    f = pd.read_parquet(ch.FEATURES)
    assert (t["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all() and (f["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    ev = pd.read_parquet(rc.CACHE.parent / "turnbacks_events.parquet", columns=["flight_id", "t_since_start_s"])
    _, na = dp.tb_counts(t, ev)
    dep = t["t_dep"].notna().to_numpy()
    L_after = np.where(dep, t["L"].to_numpy(float) - np.nan_to_num(t["s_dep"].to_numpy(float)), 0.0)
    assert np.allclose(L_after[dep], f["L_c"].to_numpy(float)[dep], rtol=1e-4, atol=1.0)  # the cut chunks and the departure table cut at the same place
    d = fl[["flight_id", "pilot", "date"]].copy()
    d["terrain"], d["opening_class"], d["dep"] = t["terrain"].to_numpy(), t["opening_class"].to_numpy(), dep
    d["n_tb"], d["L_c"], d["chord"] = na, L_after, f["chord"].to_numpy(float)
    for c in ("cn_10", "cc_10", "cn_30", "cc_30"):
        d[c] = f[c].to_numpy(float)
    d["closed"] = False  # ratio_columns does not use it
    return d


def pilot_values(code, w, N, D, mask, n_pilots):
    """Per-pilot ratio sum(w N) / sum(w D) over the flights of `mask` (NaN where the pilot has no denominator), and the denominators."""
    num = np.bincount(code[mask], weights=(w * N)[mask], minlength=n_pilots)
    den = np.bincount(code[mask], weights=(w * D)[mask], minlength=n_pilots)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def paired_mean(vA, vB, a):
    """Mean of vB - vA over the pilots with both values, weighted by the bootstrap count a of the pilot (pilots with a = 0 are out); NaN if none."""
    ok = np.isfinite(vA) & np.isfinite(vB) & (a > 0)
    return float((a[ok] * (vB[ok] - vA[ok])).sum() / a[ok].sum()) if ok.any() else np.nan


def same_class(d, tw, cls="open", n_boot=N_BOOT):
    """The block of the module docstring for the flights of opening class `cls` (rows of `d`; `tw` = TwoWay of `d`)."""
    N, D, names = rex.ratio_columns(d)
    use = [names.index(s) for s in STATS]
    N, D = N[:, use], D[:, use]
    ok = d["dep"].to_numpy(bool) & (d["L_c"].to_numpy(float) > 0) & (d["opening_class"] == cls).to_numpy()
    codes = tw.pc  # pilot code of every flight, the one of the bootstrap counts tw.A
    n_pilots = codes.max() + 1
    out = {"stats": list(STATS), "class": cls, "min_flights_per_terrain": MIN_PER_TERRAIN, "pairs": {}}
    for a, b in PAIRS:
        ma, mb = ok & (d["terrain"] == a).to_numpy(), ok & (d["terrain"] == b).to_numpy()
        ca, cb = d.loc[ma, "pilot"].value_counts(), d.loc[mb, "pilot"].value_counts()
        same = sorted(set(ca[ca >= MIN_PER_TERRAIN].index) & set(cb[cb >= MIN_PER_TERRAIN].index))
        sm = d["pilot"].isin(same).to_numpy()
        groups = {"all_A": ma, "all_B": mb, "same_A": ma & sm, "same_B": mb & sm}
        sub = {k: (N[m], D[m]) for k, m in groups.items()}

        def val(w):
            return {k: rex.wratio(w[groups[k]], n, dd) for k, (n, dd) in sub.items()}

        pt = val(np.ones(len(d)))
        dr = {k: np.empty((n_boot, len(use))) for k in groups}
        pm = np.empty((n_boot, len(use)))
        same_codes = np.unique(codes[sm])
        for i in range(n_boot):
            w = tw.w(i)
            v = val(w)
            for k in groups:
                dr[k][i] = v[k]
            av = tw.A[i][same_codes].astype(float)
            for j in range(len(use)):
                vA = pilot_values(codes, w, N[:, j], D[:, j], groups["same_A"], n_pilots)[same_codes]
                vB = pilot_values(codes, w, N[:, j], D[:, j], groups["same_B"], n_pilots)[same_codes]
                pm[i, j] = paired_mean(vA, vB, av)
        res = {"pilots_same": len(same), "flights": {k: int(m.sum()) for k, m in groups.items()}, "stats": {}}
        for j, s in enumerate(STATS):
            st = {k: rex.band(dr[k][:, j], float(pt[k][j])) for k in groups}
            st["diff_all"] = rex.band(dr["all_B"][:, j] - dr["all_A"][:, j], float(pt["all_B"][j] - pt["all_A"][j]))
            st["diff_same"] = rex.band(dr["same_B"][:, j] - dr["same_A"][:, j], float(pt["same_B"][j] - pt["same_A"][j]))
            st["ratio_all"] = rex.band(dr["all_B"][:, j] / dr["all_A"][:, j], float(pt["all_B"][j] / pt["all_A"][j]))
            st["ratio_same"] = rex.band(dr["same_B"][:, j] / dr["same_A"][:, j], float(pt["same_B"][j] / pt["same_A"][j]))
            ones = np.ones(len(d))
            vA = pilot_values(codes, ones, N[:, j], D[:, j], groups["same_A"], n_pilots)[same_codes]
            vB = pilot_values(codes, ones, N[:, j], D[:, j], groups["same_B"], n_pilots)[same_codes]
            dd = vB - vA
            dd = dd[np.isfinite(dd)]
            st["paired"] = {"pilots": int(len(dd)), "mean_diff": rex.band(pm[:, j], float(dd.mean()) if len(dd) else None),
                            "median_diff": float(np.median(dd)) if len(dd) else None, "share_B_greater": float((dd > 0).mean()) if len(dd) else None}
            res["stats"][s] = st
        out["pairs"][f"{a}|{b}"] = res
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boots", type=int, default=N_BOOT)
    a = ap.parse_args()
    d = build_table()
    tw = rc.TwoWay(d, n_boot=a.boots)
    res = same_class(d, tw, "open", a.boots)
    res["params"] = {"n_boot": a.boots, "flights": int(len(d)), "flights_with_departure": int(d["dep"].sum()),
                     "class": "rho > 0.8 (opening_rho02_08.parquet) on the whole flight",
                     "cut": "turn-backs at t >= t_dep over the route after s_dep (relief80dep_opening.rates_after); C(u) of the cut route (features_dep3km.parquet)",
                     "band": fz.label("90%, two-way bootstrap pilots x days (relief80_common.TwoWay)")}
    fz.stamp(res, "relief80, routes after the departure cut (dep3km), flights with a departure")
    OUT.write_text(json.dumps(json.loads(json.dumps(res, default=lambda o: o.item() if hasattr(o, "item") else str(o))), indent=1))
    for k, p in res["pairs"].items():
        r = p["stats"]["rate_per_100km"]
        print(k, p["pilots_same"], p["flights"], "rate all", round(r["all_A"]["value"], 3), round(r["all_B"]["value"], 3), "same", round(r["same_A"]["value"], 3), round(r["same_B"]["value"], 3),
              "paired", round(r["paired"]["mean_diff"]["value"], 3), r["paired"]["mean_diff"]["band"])


if __name__ == "__main__":
    main()
