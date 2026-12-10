"""relief80_summary.json: every number and series that the figures of the motion paper show (figures.py reads only this file).

Reads the JSONs of the runs on the relief80 population (out/relief80/<subset>/ of decomposition, durations and model, paper/out/clock, paper/out/cohort.json)
and collects, per terrain (lowland, low, high; the subset names of run_relief80.py), the splits and the purity-0.9 check:

  populations   flights, pieces, pilots, blocks per subset
  alpha         alpha*(tau) of flight, route + clock, route, clock (value and 90% band) and at 60 s, 1000 s, 9350 s (2.6 h) and the longest lag
  terms         -ln alpha*: topology (route), dynamics (clock), breaks, composition (the factorization error); at the same lags; the dominant of
                topology, dynamics and breaks at every lag (the map of Fig. 3b)
  zeta          zeta(q), H, flatness of the cohort of pieces of at least one hour
  memory        C(u) of the route; at 1, 10, 30, 60 km (the nearest lag of the grid); fits of log C from the start of the tail to the regime break
                (autocorr.regime_break, one rule for every terrain); first lag with C <= 0
  cohorts       C(u) of fixed route-length classes (paper/cohort.py)
  clock         rates per hour and time shares of glide, search, climb, mean speed (paper/clock.py)
  durations     events, Kaplan-Meier median / mean / q99 and the best law by AIC above 15 s, per phase
  asymptotic    alpha*(tau) of the model with the data's C and clocks beyond the flights (exp and power tails, Gaussian simulation), limits
  open_closed   alpha* and C of open against closed flights per terrain, and whether the bands overlap
  robust_p90    the same alpha* and C on the flights with purity >= 0.9, minus the purity-0.8 values

    common/memguard.sh 1 uv run python -m analyses.motion.paper.summary
"""

import json
from pathlib import Path

import numpy as np

from analyses.motion import freeze as fz
from analyses.motion.decomposition import selection
from analyses.motion.model import autocorr, corr
from analyses.motion.paper import run_relief80 as rr

HERE = Path(__file__).parent
DEP = selection.DEP  # MOTION_DEPARTURE=dep3km: the run cut at departure, to relief80dep_summary.json
OUT = fz.out("relief80dep_summary.json" if DEP else "relief80_summary.json")
MOTION = HERE.parent
LAGS_S = (60, 1000, 9350)  # s; the lags the outline quotes, plus the longest of each population
KM = (1, 10, 30, 60)  # km; the lags of C the outline quotes
OBJECTS = ("flight", "route_clock", "route", "clock")
TERMS = ("topology", "dynamics", "breaks")
PHASES = ("glide", "search", "climb", "break")
X0 = "15"
TERRAIN_NAME = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}


def load(part, subset, name):
    path = MOTION / part / "out" / selection.OUT_MODE / (subset.replace("/", "_") if subset else "all") / name
    if not path.exists() and fz.FREEZE:  # durations and the asymptotic tails are not bootstrapped again in the freeze: the lab run
        path = MOTION / part / "out" / selection.OUT_MODE.replace("_freeze", "") / (subset.replace("/", "_") if subset else "all") / name
    return json.loads(path.read_text()) if path.exists() else None


def at(q, lags, lag):
    """{"lag", "value", "band": [lo, hi]} of the quote q ({"value", "band": [lo list, hi list]}) at `lag` of `lags`."""
    i = list(lags).index(lag)
    return {"lag": int(lag), "value": q["value"][i], "band": [q["band"][0][i], q["band"][1][i]]}


def nearest(u, target):
    """Index of the lag of the grid `u` closest to `target` on a log scale."""
    return int(np.argmin(np.abs(np.log(np.asarray(u, float) / target))))


def at_lags(chain_q, lags):
    """The quote at LAGS_S and at the longest lag, {"60": ..., "1000": ..., "9350": ..., "longest": ...}."""
    out = {str(l): at(chain_q, lags, l) for l in LAGS_S}
    out["longest"] = at(chain_q, lags, lags[-1])
    return out


def alpha_block(dec):
    lags = dec["chain"]["lags"]
    return {"lags": lags, "flights_at_lag": dec["chain"]["flights"],
            "series": {k: dec["chain"]["alpha"][k] for k in OBJECTS},
            "at": {k: at_lags(dec["chain"]["alpha"][k], lags) for k in OBJECTS}}


def term_block(dec):
    """The terms of -ln alpha*: series, values at the quoted lags, and per lag which of topology, dynamics, breaks is the largest."""
    lags = dec["chain"]["lags"]
    t = dec["terms"]
    value = {k: np.array(t[k]["value"]) for k in (*TERMS, "composition", "flight")}
    dominant = [TERMS[int(np.argmax([abs(value[k][i]) for k in TERMS]))] if all(np.isfinite(value[k][i]) for k in TERMS) else None for i in range(len(lags))]
    # None where alpha* <= 0 (the MSD of the flight falls: -ln alpha* is undefined)
    return {"series": {k: t[k] for k in (*TERMS, "composition", "flight")}, "at": {k: at_lags(t[k], lags) for k in (*TERMS, "composition", "flight")},
            "dominant": dominant, "topology_share": dec["topology_share"], "dynamics_share": dec["dynamics_share"]}


def zeta_block(dec):
    z = dec["zeta"]
    return {"q": dec["q"], "lags": z["lags"], "zeta": z["zeta"]["flight"], "dev": z["dev"]["flight"], "H": z["H"]["flight"], "flatness": z["flatness"]["flight"],
            "zeta_route_clock": z["zeta"]["route_clock"], "H_window": dec["window"]["H"],
            "counts": {"cohort_pieces": dec["counts"]["cohort_pieces"], "cohort_flights": dec["counts"]["cohort_flights"]}}


def regime(route):
    """The exponential and power-law fits of log C of the route on the window from the start of the tail to the regime break (one rule for every terrain)."""
    u, c = np.array(route["u_m"]), np.array(route["C"]["route"]["value"])
    i0 = int(np.flatnonzero(u >= route["tail"]["first_lag_m"])[0])
    j = autocorr.regime_break(u, c, i0)
    f = autocorr.tail_fits(u, c[None, :], i0, j)
    nonpos = np.flatnonzero(c <= 0)
    return {"first_lag_m": float(u[i0]), "break_lag_m": float(u[j]), "tol": autocorr.BREAK_TOL, "lags": int(j - i0 + 1),
            "ell_m": float(f["exp"][0][0]), "intercept_exp": float(f["exp"][1][0]), "intercept_power": float(f["power"][1][0]), "rms_exp": float(f["exp"][2][0]), "beta": float(f["power"][0][0]), "rms_power": float(f["power"][2][0]),
            "better": "exp" if f["exp"][2][0] < f["power"][2][0] else "power",
            "first_not_positive_m": float(u[nonpos[0]]) if len(nonpos) else None, "min_C": float(c.min()), "u_min_m": float(u[int(np.argmin(c))])}


def memory_block(ac):
    r = ac["route"]
    u = r["u_m"]
    c = r["C"]["route"]
    at_km = {}
    for km in KM:
        i = nearest(u, km * 1e3)
        if u[i] > 1.5 * km * 1e3 or u[i] < km * 1e3 / 1.5:  # the lag is beyond the supported lags
            continue
        at_km[str(km)] = {"u_m": u[i], "value": c["value"][i], "band": [c["band"][0][i], c["band"][1][i]]}
    return {"u_m": u, "C": c, "C_path": r["C"]["path"], "flights_at_lag": r["flights"], "at": at_km, "regime": regime(r),
            "tail_window": {"first_lag_m": r["tail"]["first_lag_m"], "last_lag_m": r["tail"]["last_lag_m"]},
            "tail_better": r["tail"]["better"], "counts": ac["counts"]}


def clock_block(name):
    path = fz.out("x.json").parent / ("clock_" + DEP if DEP else "clock") / (name.replace("/", "_") + ".json")
    return json.loads(path.read_text()) if path.exists() else None


def duration_block(d):
    out = {"population": d["population"], "phases": {}}
    for ph in PHASES:
        p = d["phases"][ph]
        f = p["fits"][X0]
        out["phases"][ph] = {"events": p["events"], "share_censored": p["share_censored"], "km": p["km"], "best_aic": f["best_aic"], "best_tail": f["best_tail"],
                             "agree": f["agree"], "params": {n: f["laws"][n]["params"] for n in f["laws"]}, "limit": f["limit"]}
    return out


def asymptotic_block(a, dec):
    s, sim = a["semi"], a.get("sim")
    pos = s["variants"]["positive"]["forms"]
    out = {"lags": s["lags"], "asymptote": s["asymptote"], "last_data_lag_s": dec["chain"]["lags"][-1],
           "positive": {f: {"alpha": pos[f]["alpha"], "at": pos[f]["at"], "ell_inf_m": pos[f]["ell_inf_m"]} for f in pos},
           "lobe": {f: {"at": v["at"], "msd_not_positive_from_m": v["msd_not_positive_from_m"]} for f, v in s["variants"]["lobe"]["forms"].items()},
           "last_lag_positive_m": s["variants"]["positive"]["last_lag_m"]}
    if sim:
        out["sim"] = {"alpha": sim["alpha"], "at": sim["at"], "ell_m": sim["params"]["ell_m"], "max_abs_gap_semi": sim["max_abs_gap"]}
    return out


def split_block(dec, ac):
    return {"alpha": alpha_block(dec), "memory": memory_block(ac), "counts": dec["counts"]}


def overlap(a, b):
    """True where the bands [lo, hi] of two quotes overlap, per lag (NaN bands count as overlapping)."""
    lo = np.maximum(np.array(a["band"][0]), np.array(b["band"][0]))
    hi = np.minimum(np.array(a["band"][1]), np.array(b["band"][1]))
    return [bool(x) for x in ~(lo > hi)]


def compare_block(x, y):
    """alpha* of the flight and C(u) of the subsets x and y (dicts of split_block): the values at the quoted points and the difference y - x."""
    out = {"alpha_flight": {}, "C": {}}
    qx, qy = x["alpha"]["series"]["flight"], y["alpha"]["series"]["flight"]
    lx, ly = x["alpha"]["lags"], y["alpha"]["lags"]
    last = min(lx[-1], ly[-1])  # the longest lag that both subsets reach (their own longest lags differ)
    for name, lag in (*((str(l), l) for l in LAGS_S if l in lx and l in ly), ("longest_common", last)):
        i, j = lx.index(lag), ly.index(lag)
        v, w = x["alpha"]["series"]["flight"], y["alpha"]["series"]["flight"]
        bx, by = [v["band"][0][i], v["band"][1][i]], [w["band"][0][j], w["band"][1][j]]
        out["alpha_flight"][name] = {"lag": int(lag), "x": v["value"][i], "y": w["value"][j], "diff": w["value"][j] - v["value"][i],
                                     "bands_overlap": not (bx[0] > by[1] or by[0] > bx[1])}
    for k, v in x["memory"]["at"].items():
        if k in y["memory"]["at"]:
            w = y["memory"]["at"][k]
            out["C"][k] = {"x": v["value"], "y": w["value"], "diff": w["value"] - v["value"], "bands_overlap": not (v["band"][0] > w["band"][1] or w["band"][0] > v["band"][1])}
    common = [l for l in lx if l in ly]
    ix, iy = [lx.index(l) for l in common], [ly.index(l) for l in common]
    out["alpha_flight_series"] = {"lags": common, "x": [qx["value"][i] for i in ix], "y": [qy["value"][i] for i in iy],
                                  "x_band": [[qx["band"][0][i] for i in ix], [qx["band"][1][i] for i in ix]],
                                  "y_band": [[qy["band"][0][i] for i in iy], [qy["band"][1][i] for i in iy]]}
    return out


def build():
    subsets = {}
    for s in rr.MAIN + rr.ROBUST:
        dec, ac = load("decomposition", s, "decomposition.json"), load("model", s, "autocorr.json")
        if dec is None or ac is None:
            continue
        subsets[s] = (dec, ac)
    terrains = {}
    for t in rr.TERRAINS:
        dec, ac = subsets[t]
        d = load("durations", t, "durations.json")
        a = load("model", t, "asymptotic.json")
        terrains[t] = {"name": TERRAIN_NAME[t], "counts": dec["counts"], "alpha": alpha_block(dec), "terms": term_block(dec), "zeta": zeta_block(dec),
                       "memory": memory_block(ac), "clock": clock_block(t), "durations": duration_block(d) if d else None,
                       "asymptotic": asymptotic_block(a, dec) if a and "semi" in a else None,
                       "dropped": dec["dropped"]}
    cohort = fz.out("cohort_" + DEP + ".json") if DEP else HERE / "out" / "cohort.json"  # the freeze reads its own cohort run (cohort.py under XC_FREEZE), the lab its lab one
    res = {"params": {"lags_s": LAGS_S, "km": KM, "break_tol": autocorr.BREAK_TOL, "population": "relief80 (profile_80), every declared flight" + (", each flight cut at its departure (3 km from the first fix)" if DEP else ""),
                      "source": selection.POPULATIONS.name, "departure": DEP or None},
           "terrains": terrains,
           "regions": {s: split_block(*subsets[s]) for s in rr.REGIONS if s in subsets},
           "cohorts": json.loads(cohort.read_text()) if cohort.exists() else None}
    res["open_closed"] = {t: {oc: split_block(*subsets[f"{t}/all/{oc}"]) for oc in ("open", "closed")} for t in rr.TERRAINS
                          if f"{t}/all/open" in subsets and f"{t}/all/closed" in subsets}
    for t, v in res["open_closed"].items():
        v["clock"] = {oc: clock_block(f"{t}/all/{oc}") for oc in ("open", "closed")}
        v["compare_closed_minus_open"] = compare_block(v["open"], v["closed"])
        v["durations"] = {oc: (lambda d: duration_block(d) if d else None)(load("durations", f"{t}/all/{oc}", "durations.json")) for oc in ("open", "closed")}
    res["robust_p90"] = {}
    for t in rr.TERRAINS:
        k = f"{t}/all/all/p90"
        if k in subsets:
            r = split_block(*subsets[k])
            res["robust_p90"][t] = {"p90": r, "compare_p90_minus_p80": compare_block(split_block(*subsets[t]), r), "clock": clock_block(k)}
    res["populations"] = {s: {"flights": d["counts"]["flights"], "pieces": d["counts"]["pieces"], "pilots": d["counts"]["pilots"], "blocks": d["counts"]["blocks"]}
                          for s, (d, _) in subsets.items()}
    fz.stamp(res, "relief80, routes after the departure cut (dep3km); durations and asymptotic tails are the lab runs (point estimates)")
    return res


def main():
    res = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res))
    print(OUT, {s: v["flights"] for s, v in res["populations"].items()})


if __name__ == "__main__":
    main()
