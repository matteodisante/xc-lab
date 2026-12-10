"""Turn-backs per 100 km flown over each Hammond relief class, for rho-open and rho-returned flights apart, next to all flights (referee fix 3).

relief80dep_extra.py already holds the numbers (key flown.cut.by_class_flown: `all`, `rho_open`, `rho_returned`, ...): the class under the midpoint of every coarse step after
departure and under every turn-back, flights with a departure, two-way 90% band. This module reads the same per-flight cache (relief80_extra/flown_dep3km.parquet), recomputes
them through relief80dep_extra.flown_block (the numbers are the same) and adds the contrast the referees ask for: per Hammond class, the ratio returned / open of the rate and the
share of the kilometres of each opening class that lies over the class. Output out/relief80dep_extra_v2.json, key `flown_rho`.

    MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 3 uv run python -m analyses.motion.paper.flown_rho
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import json

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.paper import relief80dep_extra as rx
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import relief80_flown as rf

OUT = fz.out("relief80dep_extra_v2.json")
GROUPS = ("all", "rho_open", "rho_returned")


def ratio_block(fl, tw):
    """Per Hammond class: rate of rho-returned / rate of rho-open flights after departure (value and 90% band of the two-way bootstrap), and the share of the kilometres flown over
    the class in each opening class (the kilometres of the class / all kilometres of the opening class; `other` = outside the four Hammond classes)."""
    km = np.column_stack([fl[f"kmc{c}"].to_numpy(float) for c in range(6)])
    tb = np.column_stack([fl[f"tbc{c}"].to_numpy(float) for c in range(6)])
    dep = fl["dep"].to_numpy(bool)
    cls = fl["opening_class"].to_numpy()
    mo, mr = dep & (cls == "open"), dep & (cls == "returned")
    out = {"ratio_returned_over_open": {}, "km_share": {"rho_open": {}, "rho_returned": {}}}
    for c, name in rf.CLASSES.items():
        a, b = mr & (km[:, c] > 0), mo & (km[:, c] > 0)
        d = np.empty(len(tw.A))
        for i in range(len(d)):
            w = tw.w(i)
            d[i] = (w[a] @ tb[a, c] / (w[a] @ km[a, c])) / (w[b] @ tb[b, c] / (w[b] @ km[b, c])) if (w[a] @ km[a, c]) > 0 and (w[b] @ tb[b, c]) > 0 else np.nan
        pt = (tb[a, c].sum() / km[a, c].sum()) / (tb[b, c].sum() / km[b, c].sum())
        out["ratio_returned_over_open"][name] = {"value": float(pt), "band": [float(x) for x in np.nanpercentile(d, list(fz.PCT))]}
        for g, m in (("rho_open", mo), ("rho_returned", mr)):
            out["km_share"][g][name] = float(km[m, c].sum() / km[m].sum())
    for g, m in (("rho_open", mo), ("rho_returned", mr)):
        out["km_share"][g]["other"] = float(km[m][:, [c for c in range(6) if c not in rf.CLASSES]].sum() / km[m].sum())  # outside the four Hammond classes
    return out


def build():
    fl = pd.read_parquet(rx.FLOWN)
    tw = rc.TwoWay(fl, n_boot=rf.N_BOOT)
    block = rx.flown_block(fl, "c", tw, True)
    return {"per_100km_by_class": {g: block["by_class_flown"][g] for g in GROUPS}, **ratio_block(fl, tw),
            "params": {"n_boot": rf.N_BOOT, "classes": rf.CLASSES, "flights": int(len(fl)), "flights_with_departure": int(fl["dep"].sum()), "source": str(rx.FLOWN),
                       "note": "turn-backs with s >= s_dep (arc), the class under each turn-back; route after s_dep; flights with a departure only"}}


def main():
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["flown_rho"] = build()
    fz.stamp(res, "relief80, routes after the departure cut (dep3km), flights with a departure")
    OUT.write_text(json.dumps(json.loads(json.dumps(res, default=lambda o: o.item() if hasattr(o, "item") else str(o))), indent=1))
    for g in GROUPS:
        print(g, {k: round(v["per_100km"], 3) for k, v in res["flown_rho"]["per_100km_by_class"][g].items()})
    print("ratio", {k: round(v["value"], 2) for k, v in res["flown_rho"]["ratio_returned_over_open"].items()})


if __name__ == "__main__":
    main()
