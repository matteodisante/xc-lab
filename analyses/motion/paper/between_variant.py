"""Robustness variant of the opening classes: a flight that lands within 3 km of take-off is called returned whatever its rho. out/freeze/relief80dep_between_variant.json.

rho = chord / dmax_m is scale free, so about a third of the "between" flights (0.2 <= rho <= 0.8) land within 3 km of take-off (relief80dep_between_check.json). Rule "abs":
returned if d_land < 3 km or rho < 0.2; open if rho > 0.8 and d_land >= 3 km; between otherwise (between_check.alt_classes); d_land = chord = |landing - take-off|. Rule "paper":
the classes of relief80dep_opening.json (rho alone). For each terrain x class, under both rules:
  - alpha* of the flight at 9350 s (flight-chained, decomposition aggregator on the cut pieces, as opening_alpha.py / relief80dep_opening.py: same cache, same pigeonhole draws),
  - turn-backs per 100 km after the departure (relief80dep_opening.rates_after, same events and draws),
  - the class sizes: flights with a departure (the population of relief80dep_opening.json), and the flights behind alpha* and behind the rate.
The "paper" values are read from relief80dep_opening.json (not recomputed). Aggregator JSONs of the abs rule: relief80_extra/between_variant_dep3km_freeze/ (skipped when they exist).
Figure figures/between_variant.png/.pdf: per terrain, alpha*(9350 s) and the turn-back rate of the three classes, paper rule against abs rule.

    XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 2.8 uv run python -m analyses.motion.paper.between_variant [--only lowland] [--figure-only]
"""

import os

os.environ.setdefault("XC_FREEZE", "1")
os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import argparse
import json

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import selection
from analyses.motion.paper import between_check as bc
from analyses.motion.paper import departure as dp
from analyses.motion.paper import opening
from analyses.motion.paper import opening_alpha as oa
from analyses.motion.paper import relief80dep_opening as ro
from analyses.motion.unified import relief80_common as rc

OUT = fz.out("relief80dep_between_variant.json")
FOLDER = opening.EXTRA / "between_variant_dep3km_freeze"
CLASSES = opening.CLASSES
TERRAINS = opening.TERRAINS  # long names
LAG = "9350"
LABEL = {"lowland": "lowland", "low mountains": "low mountains", "high mountains": "high mountains"}


def abs_classes(d):
    """Class of every row of the opening table `d` (columns rho, chord) under the rule abs (strict d_land < 3 km: between_check.alt_classes)."""
    return bc.alt_classes(d["rho"], d["chord"])


def abs_labels(d, cls):
    """Series flight_id -> `<terrain short>/<class>` of the abs rule (the labels opening_alpha.class_labels gives for the paper rule)."""
    return pd.Series(d["profile_80"].map(opening.SHORT).to_numpy() + "/" + cls, index=d["flight_id"].to_numpy())


def quote(q):
    """{value, band} of an aggregator quote; None (the class has fewer than 100 flights at the lag) gives value and band None."""
    return {"value": q["value"], "band": q["band"]} if q else {"value": None, "band": None}


def paper_values(O, terrain, k):
    """The paper rule's values of one cell, from relief80dep_opening.json: alpha*(9350 s) {value, band}, rate {value, band}, n flights (departure), n behind alpha, n behind rate."""
    a, r = O["alpha"][f"{terrain}/{k}"], O["rate_per_100km"][f"{terrain}/{k}"]
    return {"alpha": quote(a["alpha"]["flight"][LAG]),
            "rate": {"value": r["per_100km"], "band": r["band90"]}, "n_flights": O["counts"]["by_terrain"][terrain][k],
            "n_alpha_flights": a["counts"]["flights"], "n_rate_flights": r["n_flights"]}


def alpha_abs(labels, subsets):
    """{subset 'low/between': quotes} of the aggregator on the abs classes; each subset is computed once (file in FOLDER)."""
    from analyses.motion.decomposition.run_objects import CACHE, NAME

    files = sorted((CACHE / NAME).glob("chunk_*.npz"))
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda x: x["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    FOLDER.mkdir(parents=True, exist_ok=True)
    out = {}
    for s in subsets:
        f = FOLDER / (s.replace("/", "_") + ".json")
        if not f.exists():
            res = oa.run_one(s, labels, files, takeoff)
            f.write_text(json.dumps(res))
            print(f"{s}: {res['counts']['flights']} flights, {res['counts']['pieces']} pieces, {res['seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB", flush=True)
        out[s] = oa.quotes(json.loads(f.read_text()))
    return out


def rates_abs(d_all, cls, terrains):
    """rates_after of the departure table with the abs classes: {`<terrain>/<class>`: cell}."""
    t = pd.read_parquet(dp.TABLE)
    assert (d_all["flight_id"].to_numpy() == t["flight_id"].to_numpy()).all()
    t["opening_class"] = cls
    ev = pd.read_parquet(rc.CACHE.parent / "turnbacks_events.parquet", columns=["flight_id", "t_since_start_s"])
    all_rates = ro.rates_after(t, ev)
    return {k: v for k, v in all_rates.items() if k.split("/")[0] in terrains}


def compute(terrains):
    O = json.loads(fz.out("relief80dep_opening.json").read_text())
    d = pd.read_parquet(opening.TABLE)
    cls = abs_classes(d)
    dep = pd.read_parquet(dp.TABLE, columns=["flight_id", "t_dep"])["t_dep"].notna().to_numpy()
    labels = abs_labels(d, cls)
    A = alpha_abs(labels, [f"{opening.SHORT[t]}/{k}" for t in terrains for k in CLASSES])
    R = rates_abs(d, cls, terrains)
    res = {"by_terrain": {}}
    for t in terrains:
        res["by_terrain"][t] = {}
        m = (d["profile_80"] == t).to_numpy() & dep
        for k in CLASSES:
            a, r = A[f"{opening.SHORT[t]}/{k}"], R[f"{t}/{k}"]
            q = a["alpha"]["flight"][LAG]
            res["by_terrain"][t][k] = {
                "paper": paper_values(O, t, k),
                "abs": {"alpha": quote(q), "rate": {"value": r["per_100km"], "band": r["band90"]},
                        "n_flights": int((m & (cls == k)).sum()), "n_alpha_flights": a["counts"]["flights"], "n_rate_flights": r["n_flights"]}}
    res["params"] = {"lag_s": int(LAG), "close_m": bc.CLOSE_M, "low": opening.LOW, "high": opening.HIGH, "seed": opening.SEED, "bootstrap": fz.label("two-way, pilots x days, 90% band"),
                     "rules": {"paper": "returned rho < 0.2, open rho > 0.8, between the rest (relief80dep_opening.json)",
                               "abs": "returned if d_land < 3 km or rho < 0.2; open if rho > 0.8 and d_land >= 3 km; between otherwise"},
                     "rate_per_100km": "turn-backs at t >= t_dep per 100 km of route after s_dep, flights with a departure (relief80dep_opening.rates_after)",
                     "alpha": "alpha* of the flight at 9350 s, chained (decomposition aggregator, cut pieces)", "aggregators": str(FOLDER)}
    return fz.stamp(res, "relief80, routes after the departure cut (dep3km), classes under the paper rule and the abs rule", departure="dep3km")


def figure(res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle as fs

    fs.apply()
    fig, axes = plt.subplots(2, 3, figsize=(fs.TEXT_WIDTH_IN, 3.6), sharex=True, gridspec_kw={"wspace": 0.5, "hspace": 0.12})
    series = (("paper", "rule on rho", fs.KIND_COLOR["geo"], "o", -0.12), ("abs", "also d_land < 3 km: returned", fs.KIND_COLOR["dyn"], "s", 0.12))
    for j, t in enumerate(TERRAINS):
        for i, (key, ylabel) in enumerate((("alpha", r"$\alpha^*$ at 9350 s"), ("rate", "turn-backs per 100 km"))):
            ax = axes[i, j]
            for rule, lab, col, mk, dx in series:
                v = np.array([res["by_terrain"][t][k][rule][key]["value"] or np.nan for k in CLASSES], float)  # None: too few flights at 9350 s
                b = np.array([res["by_terrain"][t][k][rule][key]["band"] or [np.nan, np.nan] for k in CLASSES], float)
                x = np.arange(len(CLASSES)) + dx
                ax.errorbar(x, v, yerr=[v - b[:, 0], b[:, 1] - v], fmt=mk, color=col, ms=3.5, lw=0.9, capsize=2, label=lab)
            ax.set_xlim(-0.5, len(CLASSES) - 0.5)
            ax.set_xticks(range(len(CLASSES)), CLASSES)
            if i == 0:
                ax.set_title(LABEL[t])
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 0:
                ax.set_ylim(-0.4, 1.05)
            if i == 0 and j == 0:
                ax.legend(frameon=False, fontsize=6, loc="center left")
                ax.text(0.5, 0.12, "returned, between: fewer than\n100 flights at 9350 s", transform=ax.transAxes, fontsize=6, ha="center", va="center")
            ax.tick_params(axis="x", labelsize=6)
    for ax, s in zip(axes.ravel(), "abcdef"):
        fs.letter(ax, s, x=-0.2)
    fz.FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(fz.FIGURES / f"between_variant.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("drawn between_variant", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="one terrain (lowland, low mountains, high mountains): timing run, no JSON, no figure")
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    assert fz.FREEZE, "run with XC_FREEZE=1"
    if a.figure_only:
        figure(json.loads(OUT.read_text()))
        return
    res = compute((a.only,) if a.only else TERRAINS)
    if a.only:
        print(json.dumps(res["by_terrain"], indent=1))
        return
    OUT.write_text(json.dumps(res, indent=1))
    print("->", OUT)
    figure(res)


if __name__ == "__main__":
    main()
