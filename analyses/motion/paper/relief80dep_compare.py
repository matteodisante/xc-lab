"""out/relief80dep_vs_uncut.json: the headline numbers of the motion paper on the whole flights (relief80_summary.json, relief80_opening.json) against the same numbers on the
flights cut at departure (relief80dep_summary.json, relief80dep_opening.json): for each, uncut value and band, cut value and band, shift = cut - uncut, and whether the cut value
lies inside the uncut 90% band (`inside_band`; the band is the one of the uncut run, the comparison is of the Methods section).

  alpha         alpha* of flight, route + clock, route, clock per terrain at 60 s, 1000 s, 9350 s and the longest lag of each run
  terms         -ln alpha* terms (topology, dynamics, breaks, composition) at the lag nearest to 150 s, 1000 s, 9350 s
  clock_leads   per terrain: the lag runs where the clock term (dynamics) exceeds the topology term, and where the clock is the largest of the three terms
  memory        C(u) of the route at 1, 10, 30, 60 km; fit of the tail (ell, beta, better), minimum of C and its u, first lag with C <= 0
  clock_rates   rates per hour, time shares and speed of the clock block
  durations     Kaplan-Meier median of glide, search, climb, break
  opening       alpha* at the quoted lags, lobe minimum of C(u) and turn-backs per 100 km per terrain x rho class

    MEMGUARD_OFF=1 uv run python -m analyses.motion.paper.relief80dep_compare
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "out"
LAGS_QUOTED = (60, 1000, 9350)
LAG_TERM = 150  # the nearest lag of the grid is used
OBJECTS = ("flight", "route_clock", "route", "clock")
TERMS = ("topology", "dynamics", "breaks", "composition")
TERRAINS = ("lowland", "low", "high")
CLASSES = ("returned", "between", "open")
LONG = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}


def pair(u, c, ub=None, cb=None):
    """{uncut, cut, shift, band_uncut, band_cut, inside_band}: values and bands; None where one of them is missing."""
    if u is None or c is None:
        return {"uncut": u, "cut": c, "shift": None, "band_uncut": ub, "band_cut": cb, "inside_band": None}
    return {"uncut": float(u), "cut": float(c), "shift": float(c) - float(u), "band_uncut": ub, "band_cut": cb,
            "inside_band": bool(ub[0] <= c <= ub[1]) if ub else None}


def quote(q, lags, lag):
    """(value, [lo, hi]) of the series quote q ({"value", "band": [lo list, hi list]}) at `lag`, or (None, None) when the grid does not hold it."""
    if lag not in lags:
        return None, None
    i = list(lags).index(lag)
    v = q["value"][i]
    if v is None or not np.isfinite(v):
        return None, None
    return v, [q["band"][0][i], q["band"][1][i]]


def nearest_lag(lags, target):
    return int(lags[int(np.argmin(np.abs(np.log(np.asarray(lags, float) / target))))])


def pair_series(qu, lu, qc, lc, lag):
    """pair() of the series qu (lags lu) and qc (lags lc) at `lag`."""
    (vu, bu), (vc, bc) = quote(qu, lu, lag), quote(qc, lc, lag)
    return {"lag": int(lag), **pair(vu, vc, bu, bc)}


def runs(lags, mask):
    """[[first lag, last lag], ...] of the maximal runs of consecutive grid lags where mask is True."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if start is not None and (not m or i == len(mask) - 1):
            out.append([int(lags[start]), int(lags[i if m else i - 1])])
            start = None
    return out


def clock_leads(t):
    """From the terms block of a terrain (summary): lag runs where dynamics > topology, and where dynamics is the dominant term (summary['dominant'])."""
    lags = t["alpha"]["lags"]
    top, dyn = np.array(t["terms"]["series"]["topology"]["value"], float), np.array(t["terms"]["series"]["dynamics"]["value"], float)
    ok = np.isfinite(top) & np.isfinite(dyn)
    return {"dynamics_above_topology": runs(lags, ok & (dyn > top)), "dynamics_dominant": runs(lags, [d == "dynamics" for d in t["terms"]["dominant"]]),
            "last_lag": int(lags[-1])}


def compare_summary(U, C):
    out = {"alpha": {}, "terms": {}, "clock_leads": {}, "memory": {}, "clock_rates": {}, "durations": {}, "counts": {}}
    for t in TERRAINS:
        u, c = U["terrains"][t], C["terrains"][t]
        lu, lc = u["alpha"]["lags"], c["alpha"]["lags"]
        out["counts"][t] = {"flights": pair(u["counts"]["flights"], c["counts"]["flights"]), "pieces": pair(u["counts"]["pieces"], c["counts"]["pieces"]),
                            "pilots": pair(u["counts"]["pilots"], c["counts"]["pilots"])}
        out["alpha"][t] = {}
        for k in OBJECTS:
            d = {str(l): pair_series(u["alpha"]["series"][k], lu, c["alpha"]["series"][k], lc, l) for l in LAGS_QUOTED}
            d["longest"] = {"lag_uncut": int(lu[-1]), "lag_cut": int(lc[-1]), "uncut": quote(u["alpha"]["series"][k], lu, lu[-1])[0], "cut": quote(c["alpha"]["series"][k], lc, lc[-1])[0],
                            "band_uncut": quote(u["alpha"]["series"][k], lu, lu[-1])[1], "band_cut": quote(c["alpha"]["series"][k], lc, lc[-1])[1]}
            d["longest"]["same_lag"] = lu[-1] == lc[-1]
            d["longest"]["shift"] = None if d["longest"]["uncut"] is None or d["longest"]["cut"] is None else d["longest"]["cut"] - d["longest"]["uncut"]
            out["alpha"][t][k] = d
        lag = nearest_lag(lu, LAG_TERM)
        out["terms"][t] = {k: {str(l): pair_series(u["terms"]["series"][k], lu, c["terms"]["series"][k], lc, l) for l in (lag, *LAGS_QUOTED)} for k in TERMS}
        out["clock_leads"][t] = {"uncut": clock_leads(u), "cut": clock_leads(c)}
        mu, mc = u["memory"], c["memory"]
        m = {"at_km": {}}
        for km in sorted(set(mu["at"]) | set(mc["at"]), key=int):
            a, b = mu["at"].get(km), mc["at"].get(km)
            m["at_km"][km] = pair(a and a["value"], b and b["value"], a and a["band"], b and b["band"])
        ru, rc = mu["regime"], mc["regime"]
        for k in ("ell_m", "beta", "rms_exp", "rms_power", "min_C", "u_min_m", "break_lag_m", "first_lag_m"):
            m[k] = pair(ru[k], rc[k])
        m["better"] = {"uncut": ru["better"], "cut": rc["better"]}
        m["first_not_positive_m"] = {"uncut": ru["first_not_positive_m"], "cut": rc["first_not_positive_m"]}
        out["memory"][t] = m
        if u["clock"] and c["clock"]:
            out["clock_rates"][t] = {k: pair(u["clock"]["quantities"][k]["value"], c["clock"]["quantities"][k]["value"], u["clock"]["quantities"][k]["band"], c["clock"]["quantities"][k]["band"])
                                     for k in u["clock"]["quantities"]}
        if u["durations"] and c["durations"]:
            out["durations"][t] = {ph: {**pair(u["durations"]["phases"][ph]["km"]["median"]["value"], c["durations"]["phases"][ph]["km"]["median"]["value"],
                                          u["durations"]["phases"][ph]["km"]["median"]["band"], c["durations"]["phases"][ph]["km"]["median"]["band"]),
                                        "events": pair(u["durations"]["phases"][ph]["events"], c["durations"]["phases"][ph]["events"]),
                                        "best_aic": {"uncut": u["durations"]["phases"][ph]["best_aic"], "cut": c["durations"]["phases"][ph]["best_aic"]}}
                                   for ph in u["durations"]["phases"]}
    return out


def compare_opening(U, C):
    out = {"alpha": {}, "lobe": {}, "rates": {}, "counts": {}}
    for key, a in U["alpha"].items():
        b = C["alpha"].get(key)
        if b is None:
            continue
        d = {}
        for k in OBJECTS:
            d[k] = {}
            for lag in (*(str(l) for l in LAGS_QUOTED), "longest"):
                x, y = a["alpha"][k].get(lag), b["alpha"][k].get(lag)
                d[k][lag] = pair(x and x["value"], y and y["value"], x and x["band"], y and y["band"])
                if x and y:
                    d[k][lag]["lag_uncut"], d[k][lag]["lag_cut"] = x["lag"], y["lag"]
                    d[k][lag]["same_lag"] = x["lag"] == y["lag"]  # the longest lag of a population can differ between the runs (the cut flights are shorter)
        out["alpha"][key] = d
        out["counts"][key] = {"flights": pair(a["counts"]["flights"], b["counts"]["flights"]), "pieces": pair(a["counts"]["pieces"], b["counts"]["pieces"])}
    gu, gc = U["legs"]["groups"], C["legs"]["groups"]
    for key in gu:
        if key not in gc or not gu[key].get("decomp_flight") or not gc[key].get("decomp_flight"):
            continue
        mu, mc = gu[key]["decomp_flight"]["min_C_all"], gc[key]["decomp_flight"]["min_C_all"]
        out["lobe"][key] = {"flights": pair(gu[key]["n_flights"], gc[key]["n_flights"]),
                            "min_C": pair(mu["C"]["value"], mc["C"]["value"], mu["C"]["band"], mc["C"]["band"]), "u_min_m": pair(mu["u_m"], mc["u_m"])}
        for km in ("10", "30", "65"):
            a, b = gu[key]["decomp_flight"]["at_km"]["C_all"].get(km), gc[key]["decomp_flight"]["at_km"]["C_all"].get(km)
            out["lobe"][key][f"C_at_{km}km"] = pair(a and a["value"], b and b["value"], a and a["band"], b and b["band"])
    for key, a in U["rate_per_100km"].items():
        b = C["rate_per_100km"].get(key)
        if b:
            out["rates"][key] = {**pair(a["per_100km"], b["per_100km"], a["band90"], b["band90"]), "flights": pair(a["n_flights"], b["n_flights"]),
                                 "share_with_turnback": pair(a["share_with_turnback"], b["share_with_turnback"])}
    return out


def main():
    U, C = (json.loads((OUT / f"relief80{x}_summary.json").read_text()) for x in ("", "dep"))
    OU, OC = (json.loads((OUT / f"relief80{x}_opening.json").read_text()) for x in ("", "dep"))
    res = {"definition": "cut = from departure (first exit beyond 3 km from the first fix) on; band = 90% band of the UNCUT run; inside_band: the cut value lies in it; shift = cut - uncut",
           "summary": compare_summary(U, C), "opening": compare_opening(OU, OC)}
    (OUT / "relief80dep_vs_uncut.json").write_text(json.dumps(res, indent=1))
    print(OUT / "relief80dep_vs_uncut.json")


if __name__ == "__main__":
    main()
