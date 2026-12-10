"""Are the "between" flights (0.2 <= rho <= 0.8) short loops that land near the take-off? out/freeze/relief80dep_between_check.json.

rho = chord / dmax_m is scale free: a loop that reaches 9 km and lands 3 km away has rho 0.36 (between), the same loop landing on the take-off is "returned". Here d_land = chord
(|landing - take-off|), d_max = dmax_m, on the flights with a departure (the population of relief80dep_opening.json). Per terrain (lowland / low mountains / high mountains):
  - share of the between (and, for reference, of the open) flights with d_land < 3 km and < 5 km; median and quartiles of d_max of the between flights with d_land < 3 km
  - class shares (of all flights of the terrain) under the paper's rule (returned rho < 0.2, open rho > 0.8, between the rest) and under the alternative rule (returned if rho < 0.2 OR
    d_land < 3 km, then open rho > 0.8, between the rest)
Bands: pigeonhole bootstrap (pilots x days, relief80_common.TwoWay), 1000 draws, 95% percentiles (XC_FREEZE=1). The quartiles of d_max are weighted quantiles of the draw.

    XC_FREEZE=1 common/memguard.sh 1.5 uv run python -m analyses.motion.paper.between_check
"""

import os

os.environ.setdefault("XC_FREEZE", "1")
os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import json

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.paper import departure as dp
from analyses.motion.paper import opening
from analyses.motion.unified import relief80_common as rc

OUT = fz.out("relief80dep_between_check.json")
CLOSE_M = 3000.0
FAR_M = 5000.0
CLASSES = opening.CLASSES


def alt_classes(rho, d_land, close_m=CLOSE_M, low=opening.LOW, high=opening.HIGH):
    """Alternative rule: returned if rho < low OR d_land < close_m; then open if rho > high; between the rest. NaN rho stays 'unknown'."""
    rho, d_land = np.asarray(rho, float), np.asarray(d_land, float)
    c = np.where((rho < low) | (d_land < close_m), "returned", np.where(rho > high, "open", "between"))
    return np.where(np.isnan(rho), "unknown", c)


def wquantile(x, w, qs):
    """Weighted quantiles (smallest x whose cumulative weight reaches q of the total); NaN if the total weight is 0."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    if len(x) == 0 or w.sum() <= 0:
        return [np.nan] * len(qs)
    o = np.argsort(x, kind="stable")
    cw = np.cumsum(w[o])
    return [float(x[o][min(np.searchsorted(cw, q * cw[-1]), len(x) - 1)]) for q in qs]


def scalars(cls, alt, d_land, d_max, w):
    """Flat {key: value} of one (sub)table with weights w: shares of between / open flights below 3 and 5 km (`between_lt3`, ...), quartiles of d_max (km) of the between flights
    below 3 km, class shares of the flights of the three classes under the paper's rule (`paper/<class>`) and the alternative rule (`alt/<class>`)."""
    out = {}
    tot = (w * np.isin(cls, CLASSES)).sum()
    for name in ("between", "open"):
        m = cls == name
        den = (w * m).sum()
        for tag, lim in (("lt3", CLOSE_M), ("lt5", FAR_M)):
            out[f"{name}_{tag}"] = float((w * (m & (d_land < lim))).sum() / den) if den > 0 else np.nan
    mb = (cls == "between") & (d_land < CLOSE_M)
    q = wquantile(d_max[mb] / 1e3, w[mb], (0.25, 0.5, 0.75))
    out.update({"dmax_between_lt3_q25_km": q[0], "dmax_between_lt3_median_km": q[1], "dmax_between_lt3_q75_km": q[2]})
    for rule, c in (("paper", cls), ("alt", alt)):
        for k in CLASSES:
            out[f"{rule}/{k}"] = float((w * (c == k)).sum() / tot) if tot > 0 else np.nan
    return out


def table(d):
    """Arrays of the check from the opening table `d` (columns profile_80, rho, chord, dmax_m, opening_class)."""
    return {"terrain": d["profile_80"].to_numpy(), "cls": d["opening_class"].to_numpy(), "alt": alt_classes(d["rho"], d["chord"]),
            "d_land": d["chord"].to_numpy(float), "d_max": d["dmax_m"].to_numpy(float)}


def run(d, n_boot=fz.N_FREEZE, seed=opening.SEED, terrains=opening.TERRAINS):
    """{terrain: {counts, "stats": {key: {"value", "band"}}}} of the opening table `d`; band = percentiles fz.PCT of `n_boot` draws of the two-way pigeonhole bootstrap."""
    a = table(d)
    tw = rc.TwoWay(d, n_boot=n_boot, seed=seed)
    ones = np.ones(len(d))
    res, draws, masks = {}, {}, {t: a["terrain"] == t for t in terrains}
    for t in terrains:
        m = masks[t]
        cls, dl = a["cls"][m], a["d_land"][m]
        pt = scalars(cls, a["alt"][m], dl, a["d_max"][m], ones[m])
        res[t] = {"n_flights": int(m.sum()), **{f"n_{c}{tag}": int(((cls == c) & (dl < lim)).sum() if lim else (cls == c).sum())
                                              for c in ("between", "open") for tag, lim in (("", None), ("_lt3", CLOSE_M), ("_lt5", FAR_M))}, "point": pt}
        draws[t] = {k: np.empty(n_boot) for k in pt}
    for b in range(n_boot):
        w = tw.w(b)
        for t in terrains:
            m = masks[t]
            for k, v in scalars(a["cls"][m], a["alt"][m], a["d_land"][m], a["d_max"][m], w[m]).items():
                draws[t][k][b] = v
    for t in terrains:
        res[t]["stats"] = {k: {"value": v, "band": [float(x) for x in np.nanpercentile(draws[t][k], fz.PCT)]} for k, v in res[t].pop("point").items()}
    return res


def population_table():
    """The opening table restricted to the flights with a departure (same rows as the `merge` stage of relief80dep_opening.py)."""
    d = pd.read_parquet(opening.TABLE)
    t = pd.read_parquet(dp.TABLE, columns=["flight_id", "t_dep"])
    assert (d["flight_id"].to_numpy() == t["flight_id"].to_numpy()).all()
    return d[t["t_dep"].notna().to_numpy()].reset_index(drop=True)


def main():
    assert fz.FREEZE, "run with XC_FREEZE=1"
    res = {"by_terrain": run(population_table()),
           "params": {"low": opening.LOW, "high": opening.HIGH, "close_m": CLOSE_M, "far_m": FAR_M, "seed": opening.SEED, "bootstrap": fz.label("two-way, pilots x days, 90% band"),
                      "d_land": "chord = |landing - take-off|", "d_max": "dmax_m", "table": str(opening.TABLE), "departure_table": str(dp.TABLE),
                      "rules": {"paper": "returned rho < 0.2, open rho > 0.8, between the rest",
                                "alt": "returned rho < 0.2 or d_land < 3 km; then open rho > 0.8; between the rest"}}}
    fz.stamp(res, "relief80, flights with a departure (dep3km), whole-flight rho and d_land")
    OUT.write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
