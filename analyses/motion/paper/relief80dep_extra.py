"""out/relief80dep_extra.json: the turn-back decomposition, the fixed-length cohorts and the rate by flown Hammond class of the motion paper, on the flights cut at departure.

Keys mirror the uncut files they come from (unified/out/relief80/*.json merged into relief80_turns.json by unified/relief80_figures.py, and relief80_opening_legs.json):
  legs_and_decomposition  per terrain x rho class (`<terrain>/<all|returned|between|open>`, as relief80_opening_legs.json) with the layout of relief80_turns.json
                          `legs_and_decomposition`: C(u) = sum_n p_n C_n(u) by the number n of turn-backs between the two points of a pair (C_all, C_sum, C_0, C_1, C_2, C_3p,
                          p_0, p_1 at 3-150 km, one weight per flight), the axial memory, the legs C(u), the cohorts of legs 10-20 ... 80-160 km and of routes 20-40 ... 160-320 km
                          (lobe minimum). Source: out/relief80dep_opening_legs.json (relief80dep_opening.py --stage legs: routes cut at s_dep by relief80_legs.cut_route).
  flown                   turn-backs per 100 km flown over each Hammond class (the class under the midpoint of each coarse step, unified/relief80_flown.py), by terrain of the flight
                          (`by_profile_80`) and over all three terrains (`by_class_flown`: all, declared open / closed, rho class), on the route after s_dep and, on the same flights,
                          on the whole route (`uncut`). Two-way bootstrap (pilots x days) 90% band. Cache: relief80_extra/flown_dep3km.parquet.
  vs_uncut                the key numbers of both, uncut (relief80_opening_legs.json, uncut flown on the same flights) against cut, with the shift.

    MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 3 uv run python -m analyses.motion.paper.relief80dep_extra 
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.paper import departure as dp
from analyses.motion.paper import opening
from analyses.motion.paper import summary as sm
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import relief80_flown as rf
from analyses.motion.unified import relief80_legs as rl
from common import populations as pop

HERE = Path(__file__).parent
OUT = fz.out("relief80dep_extra.json")
LEGS_CUT = fz.out("relief80dep_opening_legs.json")
LEGS_UNCUT = HERE / "out" / "relief80_opening_legs.json"  # lab (uncut, 90%) numbers: the freeze reruns only the cut ones
FLOWN = opening.EXTRA / "flown_dep3km.parquet"
KM = "10"  # the lag of the headline comparison
AT_KM = ("C_all", "C_sum", "C_pred", "C_0", "C_1", "C_2", "C_3p", "p_0", "p_1")
GROUPS = tuple(f"{t}/{c}" for t in ("lowland", "low mountains", "high mountains") for c in ("all", "returned", "between", "open"))
PROFILES = ("lowland", "low mountains", "high mountains")


def val(x):
    return None if x is None else x["value"]


def legs_block(v):
    """The layout of relief80_turns.json `legs_and_decomposition` for one group of an opening_legs file."""
    d = v["decomp_flight"]
    return {"n_flights": v["n_flights"], "n_pilots": v["n_pilots"], "m_mean_cos": d["m"], "n_turnbacks": d["n_turnbacks"],
            "at_km_flight_weighted": {k: {km: val(x) for km, x in d["at_km"][k].items()} for k in AT_KM},
            "first_nonpositive_u_km": {k: (x["value"] / 1e3 if x["value"] is not None else None) for k, x in d["first_nonpositive_u_m"].items()},
            "lobe_start_u_km": d["lobe_start_u_m"]["value"] / 1e3 if d["lobe_start_u_m"]["value"] is not None else None,
            "min_C_all": d["min_C_all"],
            "legs_C_at_km": {km: val(x) for km, x in (v["legs"] or {}).get("C_at_km", {}).items()},
            "axial_route_at_km": {km: val(x) for km, x in (v["axial_route"] or {}).get("C_at_km", {}).items()},
            "axial_legs_at_km": {km: val(x) for km, x in (v["axial_legs"] or {}).get("C_at_km", {}).items()},
            "leg_cohorts_C_at_km": {k: {km: val(x) for km, x in c["C_at_km"].items()} for k, c in v["leg_cohorts"].items()},
            "route_cohorts": {k: {"mean_L_km": c["mean_L_km"], "n": c["n_units"], "lobe_min": c["min"]["C"], "lobe_min_u_over_L": c["min"]["u_over_L"],
                                  "C_at_km": {km: val(x) for km, x in c["C_at_km"].items()}} for k, c in v["route_cohorts"].items()}}


def legs_section(path):
    g = json.loads(path.read_text())["groups"]
    return {k: legs_block(v) for k, v in g.items() if v["decomp_flight"]}


# ------------------------------------------------------------------------------------------------ flown
def flown_rows(cs, cx, cy, tbs, s_dep, terrain):
    """(km per class [6], turn-backs per class [6]) of the route after arc position s_dep (cut_route), the class under the midpoint of each coarse step and under each turn-back.
    s_dep = 0: the whole route. (zeros, zeros) when no route is left."""
    cut = rl.cut_route(cs, cx, cy, tbs, np.zeros_like(tbs), s_dep)
    if cut is None:
        return np.zeros(6), np.zeros(6)
    s, x, y, ts, _ = cut
    code = pop.cell_class(terrain, (x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2)
    km = np.bincount(code, weights=np.diff(s), minlength=6) / 1e3
    tb = np.bincount(pop.cell_class(terrain, np.interp(ts, s, x), np.interp(ts, s, y)), minlength=6) if len(ts) else np.zeros(6, int)
    return km, tb


def build_flown():
    t = pd.read_parquet(dp.TABLE, columns=["flight_id", "s_dep", "t_dep", "terrain", "opening_class"])
    fl = pd.read_parquet(rc.CACHE / "flights.parquet")
    assert (fl["flight_id"].to_numpy() == t["flight_id"].to_numpy()).all()
    sdep = t["s_dep"].to_numpy(float)
    terrain = pop.load_map()
    rows, i0, t0 = [], 0, time.time()
    for f in sorted(glob.glob(str(rc.CACHE / "chunk_*.npz"))):
        z = np.load(f)
        n_c, n_t = z["n_coarse"], z["n_tb"]
        oc, ot = np.r_[0, np.cumsum(n_c)], np.r_[0, np.cumsum(n_t)]
        cs, lx, ly, tbs = z["cs"].astype(float), z["lx"], z["ly"], z["tb_s"].astype(float)
        for r in range(len(z["i"])):
            a, b = oc[r], oc[r + 1]
            ts = tbs[ot[r]:ot[r + 1]]
            ku, tu = flown_rows(cs[a:b], lx[a:b], ly[a:b], ts, 0.0, terrain)
            kc, tc = (np.zeros(6), np.zeros(6)) if np.isnan(sdep[i0 + r]) else flown_rows(cs[a:b], lx[a:b], ly[a:b], ts, sdep[i0 + r], terrain)
            rows.append(np.r_[ku, tu, kc, tc])
        i0 += len(z["i"])
        print(f"{i0} flights, {time.time() - t0:.0f} s", flush=True)
    assert i0 == len(fl)
    v = np.array(rows)
    for j, pre in enumerate(("u", "c")):
        for c in range(6):
            fl[f"km{pre}{c}"], fl[f"tb{pre}{c}"] = v[:, 12 * j + c], v[:, 12 * j + 6 + c]
    fl["terrain"], fl["opening_class"], fl["dep"] = t["terrain"].to_numpy(), t["opening_class"].to_numpy(), t["t_dep"].notna().to_numpy()
    FLOWN.parent.mkdir(parents=True, exist_ok=True)
    fl.to_parquet(FLOWN)
    print(len(fl), "flights ->", FLOWN)


def flown_block(fl, pre, tw, dep_only):
    """by_class_flown and by_profile_80 of the flights `fl` with the km / turn-back columns of prefix `pre` ('u' whole route, 'c' after departure); tw = TwoWay of fl."""
    km = np.column_stack([fl[f"km{pre}{c}"].to_numpy(float) for c in range(6)])
    tb = np.column_stack([fl[f"tb{pre}{c}"].to_numpy(float) for c in range(6)])
    closed = fl["closed"].to_numpy(bool)
    keep = fl["dep"].to_numpy(bool) if dep_only else np.ones(len(fl), bool)
    cls = fl["opening_class"].to_numpy()
    res = {"by_class_flown": {}, "by_profile_80": {}}
    for name, m in (("all", keep), ("declared_open", keep & ~closed), ("declared_closed", keep & closed), ("rho_returned", keep & (cls == "returned")),
                    ("rho_between", keep & (cls == "between")), ("rho_open", keep & (cls == "open"))):
        res["by_class_flown"][name] = {rf.CLASSES[c]: rf.rate_with_band(tb[:, c], km[:, c], m & (km[:, c] > 0), tw) for c in rf.CLASSES}
    L, ntb = km.sum(1), tb.sum(1)
    res["by_profile_80"] = {k: rf.rate_with_band(ntb, L, keep & (fl["terrain"] == k).to_numpy() & (L > 0), tw) for k in PROFILES}
    return res


def stage_flown():
    if not FLOWN.exists():
        build_flown()
    fl = pd.read_parquet(FLOWN)
    tw = rc.TwoWay(fl, n_boot=rf.N_BOOT)
    return {"uncut": flown_block(fl, "u", tw, False), "cut": flown_block(fl, "c", tw, True),
            "params": {"n_boot": rf.N_BOOT, "classes": rf.CLASSES, "flights": int(len(fl)), "flights_with_departure": int(fl["dep"].sum()), "source": str(FLOWN),
                       "note": "uncut = the same flights, whole route (flights without departure included); cut = route after s_dep, flights with a departure only; turn-backs with s >= s_dep"}}


# ------------------------------------------------------------------------------------------------ comparison
def pair(u, c):
    return {"uncut": u, "cut": c, "shift": None if u is None or c is None else c - u}


def compare(legs_u, legs_c, flown):
    out = {"legs": {}, "flown": {}}
    for g in GROUPS:
        if g not in legs_u or g not in legs_c:
            continue
        u, c = legs_u[g], legs_c[g]
        r = {"n_flights": pair(u["n_flights"], c["n_flights"]), "m_mean_cos": pair(val(u["m_mean_cos"]), val(c["m_mean_cos"])),
             "lobe_min_C_all": pair(val(u["min_C_all"]["C"]) if "C" in u["min_C_all"] else None, val(c["min_C_all"]["C"]) if "C" in c["min_C_all"] else None)}
        for k in AT_KM:
            r[f"{k}_{KM}km"] = pair(u["at_km_flight_weighted"][k].get(KM), c["at_km_flight_weighted"][k].get(KM))
        r[f"C_2_axial_route_{KM}km"] = pair(u["axial_route_at_km"].get(KM), c["axial_route_at_km"].get(KM))
        r[f"legs_C_{KM}km"] = pair(u["legs_C_at_km"].get(KM), c["legs_C_at_km"].get(KM))
        r["leg_cohorts_C_10km"] = {k: pair(u["leg_cohorts_C_at_km"][k].get(KM), c["leg_cohorts_C_at_km"][k].get(KM)) for k in u["leg_cohorts_C_at_km"] if k in c["leg_cohorts_C_at_km"]}
        r["route_cohorts_lobe_min"] = {k: pair(u["route_cohorts"][k]["lobe_min"]["value"] if isinstance(u["route_cohorts"][k]["lobe_min"], dict) else u["route_cohorts"][k]["lobe_min"],
                                               c["route_cohorts"][k]["lobe_min"]["value"] if isinstance(c["route_cohorts"][k]["lobe_min"], dict) else c["route_cohorts"][k]["lobe_min"])
                                       for k in u["route_cohorts"] if k in c["route_cohorts"]}
        out["legs"][g] = r
    for name in flown["cut"]["by_class_flown"]:
        out["flown"][name] = {k: pair(flown["uncut"]["by_class_flown"][name][k]["per_100km"] if flown["uncut"]["by_class_flown"][name].get(k) else None,
                                      flown["cut"]["by_class_flown"][name][k]["per_100km"] if flown["cut"]["by_class_flown"][name].get(k) else None)
                              for k in flown["cut"]["by_class_flown"][name]}
    out["flown"]["by_profile_80"] = {k: pair(flown["uncut"]["by_profile_80"][k]["per_100km"], flown["cut"]["by_profile_80"][k]["per_100km"]) for k in PROFILES}
    return out


def regions_terms():
    """The split terms (-ln alpha*: topology, dynamics, breaks, composition, flight) of Alps and Pyrenees at 1000 s and 9350 s, whole flights against cut (value and 90% band)."""
    out = {}
    for reg in ("high/alps", "high/pyrenees"):
        out[reg] = {}
        for mode, folder in (("uncut", "relief80"), ("cut", sm.selection.OUT_MODE)):  # OUT_MODE: relief80dep3km, relief80dep3km_freeze under XC_FREEZE
            dec = json.loads((HERE.parent / "decomposition" / "out" / folder / reg.replace("/", "_") / "decomposition.json").read_text())
            lags = dec["chain"]["lags"]
            out[reg][mode] = {"flights": dec["counts"]["flights"], "longest_lag_s": lags[-1],
                              "terms": {k: {str(l): sm.at(dec["terms"][k], lags, l) for l in (1000, 9350)} for k in (*sm.TERMS, "composition", "flight")}}
    return out


def stage_merge(flown):
    lu, lc = legs_section(LEGS_UNCUT), legs_section(LEGS_CUT)
    res = {"params": {"departure": "dep3km", "legs_source": LEGS_CUT.name, "uncut_legs_source": LEGS_UNCUT.name, "km": KM, "groups": GROUPS},
           "legs_and_decomposition": lc, "legs_and_decomposition_uncut": lu, "flown": flown, "regions_terms": regions_terms(), "vs_uncut": compare(lu, lc, flown)}
    fz.stamp(res, "relief80, routes after the departure cut (dep3km); the uncut blocks are the whole flights")
    OUT.write_text(json.dumps(json.loads(json.dumps(res, default=lambda o: o.item() if hasattr(o, "item") else str(o))), indent=1))
    print("->", OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    flown = stage_flown()
    stage_merge(flown)


if __name__ == "__main__":
    main()
