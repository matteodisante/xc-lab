"""Aggregate the per-turn-back come-back statistics (comeback.py) per cell and opening class, with two-way bootstrap bands, and draw the figure.

Cells: lowland, low mountains, high/alps, high/pyrenees. Classes: all flights, returned (rho < 0.2), open (rho > 0.8) of relief80_extra/opening_rho02_08.parquet.
Figure: turn-backs whose outcome is `return` (relief80_outcome); the JSON has every outcome. Rows: data (src 0) and detector null (src 1). Mean of a statistic = weighted mean over the turn-backs of the cell, weight of a turn-back = pilot x day weight of its flight
(relief80_common.TwoWay, N_BOOT draws, 90% band); a difference data - null is taken on the same draw.
Output: out/relief80_comeback.json, figures/comeback.pdf/png.

    common/memguard.sh 3 uv run python -m analyses.motion.paper.run_comeback [--thermal]
"""

import argparse
import glob
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

from analyses.motion import freeze as fz
from analyses.motion.paper import comeback as cb
from analyses.motion.unified import relief80_common as rc

HERE = cb.Path(__file__).parent
OUT = fz.out("relief80_comeback.json")
FIG = HERE / "figures"
EVENTS = "/Volumes/SSD_DATA/xc-lab/motion/relief80/turnbacks_events.parquet"
OPENING = "/Volumes/SSD_DATA/xc-lab/motion/relief80_extra/opening_rho02_08.parquet"
CELLS = ("lowland", "low mountains", "high mountains/alps", "high mountains/pyrenees")
CLASSES = ("all", "returned", "open")
OUTCOMES = ("all", "return")  # turn-back outcome of the events table (data rows only); null rows are always `all`
N_BOOT = fz.nboot(200)


def cell_of(fl):
    """Cell name of each flight (None outside the four cells)."""
    t, r = fl["profile_80"].to_numpy(), fl["region"].to_numpy()
    out = np.full(len(fl), None, object)
    out[t == "lowland"] = "lowland"
    out[t == "low mountains"] = "low mountains"
    out[(t == "high mountains") & (r == "alps")] = "high mountains/alps"
    out[(t == "high mountains") & (r == "pyrenees")] = "high mountains/pyrenees"
    return out


def load_rows():
    """Per-turn-back table (all chunks): arrays of comeback.COLS plus the outcome of the data rows."""
    fs = sorted(glob.glob(str(cb.CACHE / "comeback_*.npz")))
    Z = [np.load(f) for f in fs]
    d = {k: np.concatenate([z[k] for z in Z]) for k in cb.COLS}
    return d, len(fs)


def stat_matrix(d):
    """Columns averaged per group: idx1, idx3, rot1, rot3, prof1 x4, C x16 (diagonal and the rest)."""
    return np.column_stack([d["idx1"][:, 0], d["idx3"][:, 0], d["rot1"][:, 0], d["rot3"][:, 0], d["prof1"], d["C"], d["th"]])


NAMES = (["idx1", "idx3", "rot1", "rot3"] + [f"prof1_{i}" for i in range(cb.SLICES)] + [f"C_{a}_{b}" for a in cb.X_KM for b in cb.X_KM]
         + ["th_n_after", "th_h500", "th_h1000", "th_r500", "th_r1000", "th_n_before"])
# thermal reuse = share of the climbs after the turn within r of a climb before it: ratio of two weighted means (data, and after-climbs rotated)
DERIVED = {"reuse500": ("th_h500", "th_n_after"), "reuse1000": ("th_h1000", "th_n_after"), "reuse500_rot": ("th_r500", "th_n_after"), "reuse1000_rot": ("th_r1000", "th_n_after")}


def groups(fl, op, rows, outcome):
    """Boolean masks over the rows for every (cell, class, outcome) and the matching flight masks (for the number of turn-backs)."""
    cell = cell_of(fl)
    cls = op["opening_class"].to_numpy()
    f = rows["flight"]
    out = {}
    for c in CELLS:
        for k in CLASSES:
            fm = (cell == c) & ((cls == k) if k != "all" else True)
            for o in OUTCOMES:
                rm = fm[f] & ((rows["src"] == 1) | (outcome == o) | (o == "all"))
                out[(c, k, o)] = (rm, fm)
    return out


def band(x):
    return [float(np.nanpercentile(x, fz.PCT[0])), float(np.nanpercentile(x, fz.PCT[1]))]


def aggregate(n_boot=N_BOOT):
    fl = rc.load_flights()
    op = pd.read_parquet(OPENING)
    assert (op["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    rows, nchunks = load_rows()
    ev = pd.read_parquet(EVENTS, columns=["flight_id", "k", "outcome"])
    key = pd.DataFrame({"flight_id": fl["flight_id"].to_numpy()[rows["flight"]], "k": rows["k"]})
    outcome = key.merge(ev, on=["flight_id", "k"], how="left")["outcome"].fillna("").to_numpy()
    outcome = np.where(rows["src"] == 0, outcome, "all")
    X = stat_matrix(rows)
    tw = rc.TwoWay(fl, n_boot=n_boot)
    G = groups(fl, op, rows, outcome)
    names = list(G)
    # indicator matrices (groups x rows), separately for the data (src 0) and the detector null (src 1)
    M = {s: sp.csr_matrix(np.array([G[n][0] & (rows["src"] == s) for n in names], dtype=np.float64)) for s in (0, 1)}
    f = rows["flight"]
    mean = {s: np.empty((n_boot + 1, len(names), X.shape[1])) for s in (0, 1)}
    for b in range(n_boot + 1):
        w = np.ones(len(fl)) if b == 0 else tw.w(b - 1)
        wr = w[f]
        for s in (0, 1):
            num = M[s] @ (X * wr[:, None])
            den = M[s] @ wr
            mean[s][b] = num / np.where(den > 0, den, np.nan)[:, None]
    for s_ in (0, 1):  # append the derived ratios as extra columns
        mean[s_] = np.concatenate([mean[s_]] + [(mean[s_][:, :, NAMES.index(a)] / mean[s_][:, :, NAMES.index(b)])[:, :, None] for a, b in DERIVED.values()], axis=2)
    names_all = NAMES + list(DERIVED)
    res = {"params": {"span_km": cb.SPAN_M / 1e3, "tol_km": [t / 1e3 for t in cb.TOL_M], "step_m": cb.STEP_M, "x_km": list(cb.X_KM), "heading_half_km": cb.HALF_M / 1e3,
                      "n_rot": cb.N_ROT, "n_boot": n_boot, "bootstrap": fz.label("pilots x days (relief80_common.TwoWay), 90% band, differences on the same draw"),
                      "null_A": "after-segment turned about the turn point by a uniform random angle (mean of 4 draws)",
                      "null_B": "detector null: legs re-joined with random-sign headings (relief80_legs.rejoin_random_sign), detector rerun, same statistics",
                      "chunks": nchunks},
           "cells": {}}
    n_tb_all = fl["n_tb"].to_numpy()
    for gi, (c, k, o) in enumerate(names):
        rm, fm = G[(c, k, o)]
        n_total = int(n_tb_all[fm].sum()) if o == "all" else int((ev.merge(pd.DataFrame({"flight_id": fl["flight_id"].to_numpy()[fm]}), on="flight_id")["outcome"] == o).sum())
        n_kept = int((rm & (rows["src"] == 0)).sum())
        r = {"n_flights": int(fm.sum()), "n_turnbacks": n_total, "n_kept": n_kept, "share_kept": n_kept / max(n_total, 1), "n_kept_null": int((rm & (rows["src"] == 1)).sum())}
        for j, nme in enumerate(names_all):
            dat, nul = mean[0][:, gi, j], mean[1][:, gi, j]
            r[nme] = {"data": [float(dat[0]), band(dat[1:])], "null": [float(nul[0]), band(nul[1:])], "diff": [float(dat[0] - nul[0]), band(dat[1:] - nul[1:])]}
        # null A is a per-turn-back baseline of the data rows
        r["null_A"] = {"tol1": [r["rot1"]["data"][0], r["rot1"]["data"][1]], "tol3": [r["rot3"]["data"][0], r["rot3"]["data"][1]]}
        res["cells"][f"{c}|{k}|{o}"] = r
    # diagonal and off-diagonal of C per group
    ix = lambda a, b: NAMES.index(f"C_{a}_{b}")
    diag = [ix(a, a) for a in cb.X_KM]
    off = [ix(a, b) for a in cb.X_KM for b in cb.X_KM if a != b]
    for gi, (c, k, o) in enumerate(names):
        r = res["cells"][f"{c}|{k}|{o}"]
        for lab, cols in (("C_diag_mean", diag), ("C_off_mean", off)):
            dat, nul = mean[0][:, gi, cols].mean(1), mean[1][:, gi, cols].mean(1)
            r[lab] = {"data": [float(dat[0]), band(dat[1:])], "null": [float(nul[0]), band(nul[1:])], "diff": [float(dat[0] - nul[0]), band(dat[1:] - nul[1:])]}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    return res


# --- figure --------------------------------------------------------------------------------------------------------------------------------

def figure(res, show=("returned", "open")):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from common import palette

    col = {"lowland": palette.TERRAIN["lowland"], "low mountains": palette.TERRAIN["low"], "high mountains/alps": palette.TERRAIN["high"],
           "high mountains/pyrenees": palette.TERRAIN["high"]}
    lab = {"lowland": "lowland", "low mountains": "low", "high mountains/alps": "high/Alps", "high mountains/pyrenees": "high/Pyr."}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    a = ax[0]
    for ci, c in enumerate(CELLS):
        for ki, k in enumerate(show):
            x0 = ci * 3 + ki * 1.25
            r = res["cells"][f"{c}|{k}|return"]
            v, (lo, hi) = r["idx1"]["data"]
            ls = "-" if k == "open" else "--"
            a.errorbar(x0, v, [[v - lo], [hi - v]], fmt="o", color=col[c], mec="k", capsize=2, ms=7, label="data" if ci == 0 and ki == 0 else None)
            nb, (nlo, nhi) = r["idx1"]["null"]
            a.errorbar(x0 + 0.3, nb, [[nb - nlo], [nhi - nb]], fmt="s", color="0.5", capsize=2, ms=5, label="detector null" if ci == 0 and ki == 0 else None)
            na, (alo, ahi) = r["rot1"]["data"]
            a.errorbar(x0 + 0.55, na, [[na - alo], [ahi - na]], fmt="^", color="w", mec="0.3", ecolor="0.3", capsize=2, ms=5, label="random rotation" if ci == 0 and ki == 0 else None)
            a.text(x0 + 0.25, -0.045, k[0].upper(), ha="center", fontsize=7, transform=a.get_xaxis_transform())
    a.set_xticks([ci * 3 + 0.6 for ci in range(len(CELLS))], [lab[c] for c in CELLS])
    a.tick_params(axis="x", pad=11)
    a.set_ylabel("share of the 20 km after the turn\nwithin 1 km of the 20 km before")
    a.set_title("(a) retracing index of the turn-backs that return (R returned, O open flights)", fontsize=9)
    a.legend(fontsize=7, loc="upper left", ncol=3)
    a.set_ylim(0, 0.8)
    b = ax[1]
    xs = np.array(cb.X_KM, float)
    for c in CELLS:
        r = res["cells"][f"{c}|all|return"]
        dv = [r[f"C_{x}_{x}"]["data"] for x in cb.X_KM]
        nv = [r[f"C_{x}_{x}"]["null"] for x in cb.X_KM]
        ls = "-" if c != "high mountains/pyrenees" else ":"
        v = -np.array([d[0] for d in dv])
        b.plot(xs, v, ls, color=col[c], marker="o", mec="k", label=lab[c])
        b.fill_between(xs, -np.array([d[1][1] for d in dv]), -np.array([d[1][0] for d in dv]), color=col[c], alpha=0.25)
        b.plot(xs, -np.array([n[0] for n in nv]), "--", color=col[c], lw=1)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xticks(xs, [f"{int(x)}" for x in xs])
    b.set_xlabel("x = x1 = x2 (km)")
    b.set_ylabel("-C(x, x): heading before vs after")
    b.set_title("(b) mirrored heading reversal (dashed: null)", fontsize=9)
    b.legend(fontsize=7)
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "comeback.pdf")
    fig.savefig(FIG / "comeback.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    res = json.loads(OUT.read_text()) if a.figure_only else aggregate()
    figure(res)
