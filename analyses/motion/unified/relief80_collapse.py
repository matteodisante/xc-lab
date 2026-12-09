"""Collapse test of the relief80 study: do the C(u) of all terrains x length cohorts fall on one curve when u is scaled by a rate per km?

Curves: the route cohorts of relief80_legs.py (routes of 20-40 / 40-80 / 80-160 / 160-320 km, lags u <= the lower edge) for the groups lowland, low mountains, high mountains by region
(Alps, Pyrenees), pooled and split open / closed. Scaling variables: u (none), r_tb u, r_return u, r_resume u, with r the rate per km of the cohort's own flights
(relief80_outcome.py, by length class). Dispersion = mean over a log grid of x of the standard deviation across curves of C (curves evaluated where they exist, at least MIN_CURVES of them).
Result: collapse.json with the dispersion of each scaling (lower = better collapse), for the pooled and the open / closed split sets, and the curves in the scaled variable.

    common/memguard.sh 1 uv run python -m analyses.motion.unified.relief80_collapse
"""

import json

import numpy as np

from analyses.motion.unified import relief80_common as rc

MIN_CURVES = 6
SCALINGS = {"u": None, "r_tb u": "rate_tb", "r_return u": "rate_return", "r_resume u": "rate_resume"}
SETS = {"pooled": ["lowland", "low mountains", "high mountains/alps", "high mountains/pyrenees"],
        "split": [f"{b}/{oc}" for b in ("lowland", "low mountains", "high mountains/alps", "high mountains/pyrenees") for oc in ("open", "closed")]}


def collect(names, legs, outc):
    cur = []
    for g in names:
        for lo, hi in rc.LENGTH_CLASSES_KM:
            lg = legs.get(g, {}).get("route_cohorts", {}).get(f"{lo}-{hi}")
            ob = outc["by_length"].get(f"{g}|{lo}-{hi}")
            if lg and ob:
                cur.append({"group": g, "class_km": [lo, hi], "u_km": np.array(lg["u_m"]) / 1e3, "C": np.array(lg["C"]["value"]),
                            "rates": {k: ob[k]["value"] / 100.0 for k in ("rate_tb", "rate_return", "rate_resume")}})  # per km
    return cur


def dispersion(cur, key):
    xs = [(c["u_km"] * (c["rates"][key] if key else 1.0)) for c in cur]
    ok = [(x > 0) for x in xs]
    lo = np.median([x[o].min() for x, o in zip(xs, ok)])
    hi = np.median([x[o].max() for x, o in zip(xs, ok)])
    grid = np.geomspace(lo, hi, 30)
    Y = np.full((len(cur), len(grid)), np.nan)
    for i, (x, c) in enumerate(zip(xs, cur)):
        o = x > 0
        inside = (grid >= x[o].min()) & (grid <= x[o].max())
        Y[i, inside] = np.interp(grid[inside], x[o], c["C"][o])
    n = np.sum(~np.isnan(Y), axis=0)
    good = n >= MIN_CURVES
    sd = np.nanstd(Y[:, good], axis=0)
    return {"mean_sd": float(sd.mean()) if good.any() else None, "n_grid": int(good.sum()), "x_range": [float(lo), float(hi)], "n_curves": int(len(cur)),
            "mean_n_curves_per_x": float(n[good].mean()) if good.any() else None}


def main():
    legs = json.load(open(rc.OUT / "legs.json"))["groups"]
    outc = json.load(open(rc.OUT / "outcome.json"))
    res = {}
    for sname, names in SETS.items():
        cur = collect(names, legs, outc)
        res[sname] = {k: dispersion(cur, v) for k, v in SCALINGS.items()}
        res[sname]["curves"] = [{"group": c["group"], "class_km": c["class_km"], "rates_per_km": c["rates"], "u_km": c["u_km"].tolist(), "C": c["C"].tolist()} for c in cur]
        print(sname, {k: (None if v["mean_sd"] is None else round(v["mean_sd"], 3)) for k, v in res[sname].items() if k != "curves"})
    rc.write_json("collapse", res)


if __name__ == "__main__":
    main()
