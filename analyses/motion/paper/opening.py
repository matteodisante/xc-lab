"""Measured opening of every flight of the relief80 population, and the course splits of the motion paper on it.

rho = |landing - take-off| / max distance from the take-off (chord / dmax_m: a flight that comes home has rho near 0, a straight one rho = 1).
Classes: returned rho < 0.2, open rho > 0.8, between (reported apart). The CFD label (`closed`: the track holds a scored loop) is kept as a check only.
Terrain: the relief80 label (lowland / low mountains / high mountains), region alps / pyrenees inside high.

Stages (each skips what it has):
  table    per-flight rho + class -> /Volumes/SSD_DATA/xc-lab/motion/relief80_extra/opening_rho02_08.parquet (+ PARAMETERS.md)
  rates    counts per terrain x class, cross-tab with the CFD label, turn-backs per 100 km (two-way bootstrap, pilots x days, 200 draws)
  merge    adds the lobe / C(u) (opening_legs.py) and alpha* + split (opening_alpha.py) and writes out/relief80_opening.json
  figure   figures/opening.pdf / png (a: histogram of rho, b: C(u) of the route, returned against open)

    common/memguard.sh 3 uv run python -m analyses.motion.paper.opening [--stage table|rates|merge|figure|all]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
EXTRA = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80_extra")
TABLE = EXTRA / "opening_rho02_08.parquet"
LEGS_JSON = fz.out("relief80_opening_legs.json")
ALPHA_JSON = fz.out("relief80_opening_alpha.json")
RATES_JSON = fz.out("relief80_opening_rates.json")
OUT = fz.out("relief80_opening.json")
LOW, HIGH = 0.2, 0.8
CLASSES = ("returned", "between", "open")
TERRAINS = rc.TERRAINS  # lowland, low mountains, high mountains
SHORT = {"lowland": "lowland", "low mountains": "low", "high mountains": "high"}
N_BOOT = fz.nboot(200)
SEED = rc.SEED


def classify(rho, low=LOW, high=HIGH):
    """returned (rho < low), open (rho > high), between."""
    rho = np.asarray(rho, float)
    return np.where(rho < low, "returned", np.where(rho > high, "open", "between"))


def build_table():
    """Per-flight table of the relief80 cache flights with rho = chord / dmax_m and its class."""
    fl = rc.load_flights(with_profile90=False)[["flight_id", "profile_80", "region", "type", "closed", "pilot", "date", "L_c", "n_tb", "chord"]]
    x = pd.read_parquet(EXTRA / "features.parquet", columns=["flight_id", "dmax_m"])
    d = fl.merge(x, on="flight_id", how="left", validate="1:1")
    d["rho"] = (d["chord"] / d["dmax_m"]).clip(upper=1.0)
    d["opening_class"] = classify(d["rho"])
    d.loc[~(d["dmax_m"] > 0), ["rho", "opening_class"]] = [np.nan, "unknown"]
    return d


def write_parameters():
    (EXTRA / "opening_rho02_08.PARAMETERS.md").write_text(
        "# opening_rho02_08.parquet\n\nWritten by `analyses/motion/paper/opening.py --stage table`: one row per flight of the relief80 population "
        f"({len(pd.read_parquet(TABLE, columns=['flight_id']))} flights, order of the cache `turnbacks_d0-500_W3000_thr120`).\n\n"
        "- `rho` = chord / dmax_m: `chord` = |landing - take-off| (relief80/flown.parquet, from the coarse route), `dmax_m` = maximum distance from the take-off "
        "(relief80_extra/features.parquet); clipped to 1.\n"
        f"- `opening_class`: returned rho < {LOW}, open rho > {HIGH}, between otherwise. `closed` is the CFD label (a scored loop in the track), kept as a check.\n"
        "- other columns: flight_id, profile_80 (terrain), region, type, pilot, date, L_c (coarse route length, m), n_tb (turn-backs, W = 3 km, 120 deg).\n")


def counts(d):
    """{terrain: {class: n}} with a total, plus the regions of high mountains, and the cross-tab class x CFD label."""
    out = {"n_flights": int(len(d)), "by_terrain": {}, "by_region_high": {}, "crosstab_cfd": {}}
    for t in TERRAINS:
        x = d[d["profile_80"] == t]
        out["by_terrain"][t] = {"all": int(len(x)), **{c: int((x["opening_class"] == c).sum()) for c in CLASSES}}
        out["crosstab_cfd"][t] = {c: {"closed_label": int(x["closed"][x["opening_class"] == c].sum()),
                                      "open_label": int((~x["closed"][x["opening_class"] == c]).sum())} for c in CLASSES}
        n = out["by_terrain"][t]
        out["crosstab_cfd"][t]["agreement"] = {
            "returned_given_closed_label": float(((x["opening_class"] == "returned") & x["closed"]).sum() / max(x["closed"].sum(), 1)),
            "open_given_open_label": float(((x["opening_class"] == "open") & ~x["closed"]).sum() / max((~x["closed"]).sum(), 1)),
            "closed_label_given_returned": float(x["closed"][x["opening_class"] == "returned"].mean()) if n["returned"] else None,
            "open_label_given_open": float((~x["closed"][x["opening_class"] == "open"]).mean()) if n["open"] else None}
    h = d[d["profile_80"] == "high mountains"]
    for r in ("alps", "pyrenees"):
        x = h[h["region"] == r]
        out["by_region_high"][r] = {"all": int(len(x)), **{c: int((x["opening_class"] == c).sum()) for c in CLASSES}}
    return out


def rho_histogram(d, bins=20):
    e = np.linspace(0, 1, bins + 1)
    return {"edges": e.tolist(), **{t: np.histogram(d.loc[d["profile_80"] == t, "rho"].dropna(), bins=e)[0].tolist() for t in TERRAINS}}


def rate_by_class(d, tw):
    """Turn-backs per 100 km of every terrain x class (total count / total route length), 90% band of the two-way bootstrap `tw` of the table `d`."""
    c, L = d["n_tb"].to_numpy(float), d["L_c"].to_numpy(float)
    out = {}
    for t in TERRAINS:
        for cl in ("all",) + CLASSES:
            m = (d["profile_80"] == t).to_numpy() & ((d["opening_class"] == cl).to_numpy() if cl != "all" else True) & (L > 0)
            if m.sum() < 30:
                continue
            r, lo, hi = rc.boot_rate(c, L, m, tw)
            out[f"{t}/{cl}"] = {"n_flights": int(m.sum()), "n_turnbacks": int(c[m].sum()), "length_km": float(L[m].sum() / 1e3), "per_100km": r, "band90": [lo, hi],
                                "share_with_turnback": float((c[m] > 0).mean())}
    return out


def main_table():
    if not TABLE.exists():
        EXTRA.mkdir(parents=True, exist_ok=True)
        build_table().to_parquet(TABLE)
    write_parameters()


def main_rates():
    d = pd.read_parquet(TABLE)
    tw = rc.TwoWay(d, n_boot=N_BOOT, seed=SEED)
    res = {"counts": counts(d), "rho_hist": rho_histogram(d), "rate_per_100km": rate_by_class(d, tw),
           "params": {"low": LOW, "high": HIGH, "n_boot": N_BOOT, "seed": SEED, "bootstrap": fz.label("two-way, pilots x days, 90% band"),
                      "rho": "chord / dmax_m", "table": str(TABLE)}}
    RATES_JSON.parent.mkdir(exist_ok=True)
    RATES_JSON.write_text(json.dumps(res, indent=1))
    return res


def main_merge():
    res = json.loads(RATES_JSON.read_text())
    for key, path in (("legs", LEGS_JSON), ("alpha", ALPHA_JSON)):
        if path.exists():
            res[key] = json.loads(path.read_text())
    OUT.write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=("table", "rates", "merge", "figure", "all"))
    a = ap.parse_args()
    if a.stage in ("table", "all"):
        main_table()
    if a.stage in ("rates", "all"):
        r = main_rates()
        for k, v in r["rate_per_100km"].items():
            print(f"{k:28s} n={v['n_flights']:6d} {v['per_100km']:.2f} {v['band90']}")
        print(json.dumps(r["counts"]["by_terrain"]))
    if a.stage in ("merge", "all"):
        main_merge()
    if a.stage == "figure":
        from analyses.motion.paper import opening_figure
        opening_figure.main()


if __name__ == "__main__":
    main()
