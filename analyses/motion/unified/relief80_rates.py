"""Step 1 of the relief80 turn-back study: turn-back rate per 100 km with bands, share of flights with >= 1, position u/L, angle, sensitivity grid.

Subsets: relief80_common.subsets (terrains, x open/closed, high mountains by region). Rate = total turn-backs / total route length (coarse route, m); 90% band of
1000 draws of FLIGHTS with replacement (`band90`), and of PILOTS (`band90_pilot`: a pilot brings all its flights). By declared type inside each terrain.
Sensitivity grid W {1.5, 3, 6} km x thr {90, 120, 150} deg on the rates of the terrains. Robustness: terrains at purity 0.9 (profile_90 of populations.parquet,
when present), rates only.

    common/memguard.sh 2 uv run python -m analyses.motion.unified.relief80_rates
"""

import numpy as np
import pandas as pd

from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import run_relief80 as rb

FULL = {}
POS_BINS = 20
ANG_EDGES = np.arange(120, 181, 5)


def rate_block(d, tw):
    """Facts of the flights d (rows of the full flight table, index = position in it, L_c > 0); tw = TwoWay of the full table."""
    c, L = d["n_tb"].to_numpy(float), d["L_c"].to_numpy(float)
    mask = np.zeros(len(tw.pc), bool)
    mask[d.index.to_numpy()] = True
    r, plo, phi = rc.boot_rate(FULL["n_tb"], FULL["L_c"], mask, tw)
    _, lo, hi = rc.boot_rate_flights(c, L, n_boot=500)
    return {"n_flights": int(len(d)), "n_pilots": int(d["pcode"].nunique()), "n_turnbacks": int(c.sum()), "length_km": float(L.sum() / 1e3),
            "per_100km": r, "band90": [plo, phi], "band90_flights": [lo, hi], "share_with_turnback": float((c > 0).mean()),
            "mean_per_flight": float(c.mean()), "median_length_km": float(np.median(L) / 1e3)}


def main():
    fl = rc.load_flights()
    tw = rc.TwoWay(fl, n_boot=500)
    FULL["n_tb"], FULL["L_c"] = fl["n_tb"].to_numpy(float), fl["L_c"].to_numpy(float)
    tbs = rc.load_turnbacks(len(fl))
    ok = (fl["L_c"] > 0).to_numpy()  # masks keep the row positions of the flight table (tbs["flight"] indexes them)
    sets = {k: m & ok for k, m in rc.subsets(fl).items()}
    out = {"rate": {}, "by_type": {}, "position": {}, "angle": {}, "grid": {}, "purity90": {}, "n_flights": {}}
    tbs = tbs.assign(u=tbs["s"] / fl["L_c"].to_numpy()[tbs["flight"]], abs_deg=np.rad2deg(np.abs(tbs["ang"])))
    for gi, (name, m) in enumerate(sets.items()):
        d = fl[m]
        if len(d) < 20:
            continue
        out["n_flights"][name] = int(len(d))
        out["rate"][name] = rate_block(d, tw)
        t = tbs[m[tbs["flight"].to_numpy()]]
        h, _ = np.histogram(t["u"], bins=POS_BINS, range=(0, 1))
        out["position"][name] = {"hist": h.tolist(), "median": float(t["u"].median()) if len(t) else None, "n": int(len(t))}
        ha, _ = np.histogram(t["abs_deg"], bins=ANG_EDGES)
        out["angle"][name] = {"hist": ha.tolist(), "edges_deg": ANG_EDGES.tolist(), "median_deg": float(t["abs_deg"].median()) if len(t) else None,
                              "mean_cos": float(np.cos(t["ang"]).mean()) if len(t) else None, "n": int(len(t))}
        out["grid"][name] = {g[1:].replace("_", "/"): float(rc.rate100(d[g].sum(), d["L_c"].sum())) for g in rb.GRID}
    for ti, t in enumerate(rc.TERRAINS):
        for typ in rc.OPEN_TYPES + rc.CLOSED_TYPES:
            d = fl[(fl["profile_80"] == t) & (fl["type"] == typ) & ok]
            if len(d) >= 30:
                out["by_type"][f"{t}/{typ}"] = rate_block(d, tw)
    if "profile_90" in fl.columns:
        for t in rc.TERRAINS:
            d = fl[(fl["profile_90"] == t) & ok]
            if len(d):
                out["purity90"][t] = rate_block(d, tw)
        out["purity90"]["_note"] = "terrain at purity 0.9 (profile_90 of populations.parquet), rates only"
    # the three rates at equal length: classes of route length (rates per 100 km are length-biased: longer flights are straighter)
    k = rc.length_class(fl["L_c"].to_numpy())
    out["by_length"] = {}
    for name in list(rc.TERRAINS) + ["high mountains/alps", "high mountains/pyrenees"]:
        for oc in ("all", "open", "closed"):
            key = name if oc == "all" else f"{name}/{oc}"
            for i, (lo, hi) in enumerate(rc.LENGTH_CLASSES_KM):
                d = fl[sets[key] & (k == i)]
                if len(d) >= 50:
                    out["by_length"][f"{key}|{lo}-{hi}"] = rate_block(d, tw)
    out["params"] = {"d0_m": 500, "W_m": 3000, "thr_deg": 120, "n_boot": rc.N_BOOT, "seed": rc.SEED,
                     "note": "closed flights: a triangle corner with an interior angle under 60 deg is a turn-back"}
    rc.write_json("rates", out)
    for k_, v in out["rate"].items():
        print(f"{k_:42s} n={v['n_flights']:6d} rate {v['per_100km']:.2f} {v['band90']} share>=1 {v['share_with_turnback']:.2f}")


if __name__ == "__main__":
    main()
