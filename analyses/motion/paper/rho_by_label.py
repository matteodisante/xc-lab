"""Why the CFD open/closed label cannot replace the opening rho (Supplementary figure rho_by_label).

The CFD label describes the scored course (type and turn points picked after the flight to maximise the score), not what the flight did, so a CFD-closed flight
can land far from take-off and a CFD-open one can come home. On the frozen departure population (flights with a departure, as relief80dep_opening.json) this
script writes, per terrain, the histogram of rho (bins of 0.05) of the CFD-open and of the CFD-closed flights, each as shares within its label, and two shares
with their pigeonhole (pilot x day) bootstrap band: CFD-closed flights that are not returned (rho >= 0.2) and CFD-open flights that are not open (rho <= 0.8).
Out: out/freeze/relief80dep_rho_by_label.json and figures/rho_by_label.pdf / png. The shares equal the macros CfdClosedNotRet* / CfdOpenNotOpen*.

    common/memguard.sh 1.5 uv run python -m analyses.motion.paper.rho_by_label
"""

import os

os.environ.setdefault("XC_FREEZE", "1")
os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from analyses.motion import figstyle as fs
from analyses.motion import freeze as fz
from analyses.motion.paper import departure as dp
from analyses.motion.paper import opening
from analyses.motion.unified import relief80_common as rc
from common import palette

OUT = fz.out("relief80dep_rho_by_label.json")
LOW, HIGH = opening.LOW, opening.HIGH
EDGES = np.round(np.linspace(0, 1, 21), 2)
SHORT = {"lowland": "lowland", "low mountains": "low", "high mountains": "high"}
LABELS = {"lowland": "lowland", "low mountains": "low mountains", "high mountains": "high mountains"}
LABEL_COLOR = {"open": "#D55E00", "closed": "#0072B2"}  # CFD label: orange = open, blue = closed (Okabe-Ito)


def hist_shares(rho, edges=EDGES):
    """Shares per bin of the values `rho` (sum 1; the last bin includes 1.0). Empty input gives zeros."""
    h = np.histogram(np.asarray(rho, float), bins=edges)[0].astype(float)
    return (h / h.sum() if h.sum() else h).tolist()


def not_returned_share(rho, closed, w=None):
    """Weighted share of the CFD-closed flights with rho >= LOW (`w` = flight weights, default 1)."""
    rho, closed = np.asarray(rho, float), np.asarray(closed, bool)
    w = np.ones(len(rho)) if w is None else w
    m = closed
    return float(w[m] @ (rho[m] >= LOW) / w[m].sum())


def not_open_share(rho, closed, w=None):
    """Weighted share of the CFD-open flights with rho <= HIGH."""
    rho, closed = np.asarray(rho, float), np.asarray(closed, bool)
    w = np.ones(len(rho)) if w is None else w
    m = ~closed
    return float(w[m] @ (rho[m] <= HIGH) / w[m].sum())


def boot_share(fn, d, tw):
    """(value, lo, hi): `fn(rho, closed, w)` of the table `d` and its band (fz.PCT) over the draws of the two-way (pilot x day) bootstrap `tw`."""
    rho, closed = d["rho"].to_numpy(float), d["closed"].to_numpy(bool)
    r = np.array([fn(rho, closed, tw.w(b)) for b in range(tw.n_boot)])
    return fn(rho, closed), float(np.percentile(r, fz.PCT[0])), float(np.percentile(r, fz.PCT[1]))


def population():
    """Flights of the opening table that have a departure (the population of relief80dep_opening.json), with a rho."""
    t = pd.read_parquet(dp.TABLE, columns=["flight_id", "t_dep"])
    d = pd.read_parquet(opening.TABLE)
    assert (d["flight_id"].to_numpy() == t["flight_id"].to_numpy()).all()
    d = d[t["t_dep"].notna().to_numpy()]
    return d[d["rho"].notna()].reset_index(drop=True)


def compute(d, n_boot=fz.nboot(200)):
    res = {"edges": EDGES.tolist(), "terrains": {}}
    for t in rc.TERRAINS:
        x = d[d["profile_80"] == t].reset_index(drop=True)
        tw = rc.TwoWay(x, n_boot=n_boot, seed=opening.SEED)
        cl = x["closed"].to_numpy(bool)
        nr, nr_lo, nr_hi = boot_share(not_returned_share, x, tw)
        no, no_lo, no_hi = boot_share(not_open_share, x, tw)
        res["terrains"][t] = {
            "n_closed": int(cl.sum()), "n_open": int((~cl).sum()),
            "hist_closed": hist_shares(x.loc[cl, "rho"]), "hist_open": hist_shares(x.loc[~cl, "rho"]),
            "closed_not_returned": {"value": nr, "band": [nr_lo, nr_hi]}, "open_not_open": {"value": no, "band": [no_lo, no_hi]}}
    res["params"] = {"level": fz.LEVEL / 100, "n_boot": n_boot, "population": f"flights with a departure of {opening.TABLE.name}, rho defined",
                     "departure": "dep3km", "departure_table": str(dp.TABLE), "bins": 0.05, "low": LOW, "high": HIGH, "seed": opening.SEED,
                     "bootstrap": f"pigeonhole pilots x days, {fz.LEVEL}% percentile band",
                     "closed_not_returned": f"share of CFD-closed flights with rho >= {LOW}", "open_not_open": f"share of CFD-open flights with rho <= {HIGH}"}
    return res


def draw(res, name="rho_by_label"):
    fs.apply(8)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.0), sharey=True, gridspec_kw={"wspace": 0.12})
    mid = (EDGES[:-1] + EDGES[1:]) / 2
    for j, (ax, t) in enumerate(zip(axes, rc.TERRAINS)):
        r = res["terrains"][t]
        for key, lab in (("open", "CFD open"), ("closed", "CFD closed")):
            ax.stairs(np.clip(r[f"hist_{key}"], 1e-4, None), EDGES, color=LABEL_COLOR[key], lw=1.3, label=lab)
        for v in (LOW, HIGH):
            ax.axvline(v, color=fs.GUIDE, lw=0.6, ls=":", zorder=0)
        ax.set(xlim=(0, 1), yscale="log", ylim=(2e-3, 6))
        ax.set_xlabel(r"$\rho$")
        ax.set_title(LABELS[t], color="black", fontsize=8)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.tick_params(axis="x", labelsize=7)
        a, b = r["closed_not_returned"], r["open_not_open"]
        txt = (f"closed, $\\rho\\geq0.2$: {100 * a['value']:.0f}% [{100 * a['band'][0]:.0f}, {100 * a['band'][1]:.0f}]\n"
               f"open, $\\rho\\leq0.8$: {100 * b['value']:.0f}% [{100 * b['band'][0]:.0f}, {100 * b['band'][1]:.0f}]")
        ax.text(0.5, 0.97, txt, transform=ax.transAxes, fontsize=6.5, va="top", ha="center", linespacing=1.4,
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": fs.GUIDE, "lw": 0.5, "alpha": 0.9})
        if j == 0:
            ax.set_ylabel("share of the flights of the label")
    fig.legend(handles=[Line2D([], [], color=LABEL_COLOR[k], lw=1.3, label=f"CFD {k}") for k in ("open", "closed")], frameon=False, loc="lower center", ncol=2, fontsize=7.5)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.25, top=0.9)
    fz.FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(fz.FIGURES / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def main():
    res = compute(population())
    OUT.write_text(json.dumps(fz.stamp(res, res["params"]["population"], n_boot=res["params"]["n_boot"]), indent=1))
    draw(res)
    for t, r in res["terrains"].items():
        print(t, r["n_closed"], r["n_open"], r["closed_not_returned"], r["open_not_open"])


if __name__ == "__main__":
    main()
