"""Come-back section of the motion paper, round 2 (relief80 with the 3 km departure cut): out/relief80dep_comeback_v2.json and figures/comeback.{pdf,png}.

Inputs: out/relief80dep_comeback.json (cut cells, made by relief80dep_rest.py --stage back), out/relief80dep_thermals.json, and the per-turn-back rows of the cut come-back cache.
Bands: 90% band of the two-way bootstrap (pilots x days) of relief80_common.TwoWay, 200 draws, differences taken on the same draw (as run_comeback.aggregate); the synthetic tests
have no pilots, so their band is the 90% band of a bootstrap over the way-out segments (flights drawn with replacement).

  lowland   per cell, class (all / returned / open) and outcome (return / all): N and idx1, C(10,10) data vs detector null with the difference (copied from the cut JSON)
  mirror    synthetic mirror test on real Alps way-out segments (MIRROR_N returning turn-backs, 20 km before the turn); the way back is built from the way out and the same
            retrace_one (C(x1, x2) on X_KM x X_KM, retrace index idx1/idx3, random-rotation null) is run on it:
              mirror        the way out retraced point by point in reverse
              mirror_lat    the mirror with a smooth lateral offset (OU, sd 1 km, correlation length 5 km, zero at the turn)
              mirror_white  the mirror with an independent lateral offset of sd 1 km on every 500 m node
              corridor      the way out reversed, the steps cut in blocks of 2 km and the blocks shuffled (same directions, same length, same end point, place along the route lost)
            D = mean of the diagonal C(x, x) minus mean of the off-diagonal C(x1, x2), x1 != x2 (D < 0: the heading reversal is sharper at equal distance than at unequal distance);
            D_adj uses only the neighbouring off-diagonals (|x1 - x2| next in the list X_KM). The real Alps data and the detector null (same statistic) are in the same block.
  thermal   own minus same-day and own minus other-day, per region and set, from relief80dep_thermals.json

    common/memguard.sh 2 uv run python -m analyses.motion.paper.comeback_v2 [--stage figure|lowland|mirror|thermal|merge|all]
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.paper import comeback as cb
from analyses.motion.paper import relief80dep_rest as rest
from analyses.motion.paper import run_comeback as rcb
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
OUTD = fz.out("x.json").parent
CUT_JSON = OUTD / "relief80dep_comeback.json"
THERM_JSON = OUTD / "relief80dep_thermals.json"
OUT = OUTD / "relief80dep_comeback_v2.json"
FIG = fz.FIGURES
MIN_N = 50  # cells with fewer turn-backs are drawn hollow
MIRROR_N = 3000
MIRROR_REGION = "high mountains/alps"
GRID_M = 500.0
LAT_SD_M, LAT_CORR_M = 1000.0, 5000.0
BLOCK_M = 2000.0
N_BOOT = fz.nboot(200)
SEED = 20261210
NX = len(cb.X_KM)
DIAG = [i * NX + i for i in range(NX)]
OFF = [i * NX + j for i in range(NX) for j in range(NX) if i != j]
ADJ = [i * NX + j for i in range(NX) for j in range(NX) if abs(i - j) == 1]


def band(x):
    return [float(np.nanpercentile(x, fz.PCT[0])), float(np.nanpercentile(x, fz.PCT[1]))]


def d_of_c(C, cols=OFF):
    """Per-row D: mean of the diagonal of C (n, NX*NX) minus mean of the columns `cols`."""
    return C[:, DIAG].mean(1) - C[:, cols].mean(1)


# --------------------------------------------------------------------------------------------------------------- figure
def figure_v2(res, min_n=MIN_N):
    """comeback figure from the cut JSON `res` (relief80dep_comeback.json): (a) retrace index data vs detector null per cell and class (returning turn-backs), n written, hollow below
    `min_n`; (b) -C(x, x) vs x, data vs detector null, log-log."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from common import palette

    col = {"lowland": palette.TERRAIN["lowland"], "low mountains": palette.TERRAIN["low"], "high mountains/alps": palette.TERRAIN["high"],
           "high mountains/pyrenees": palette.TERRAIN["high"]}
    lab = {"lowland": "lowland", "low mountains": "low", "high mountains/alps": "high/Alps", "high mountains/pyrenees": "high/Pyr."}
    from analyses.motion import figstyle as fs

    plt.rcParams.update(fs.rc(8))  # drawn at its printed width (0.8 of the text width = 408 pt = 5.7 in): the 8 pt text prints at 8 pt
    fig = plt.figure(figsize=(5.7, 5.8))
    ga = fig.add_gridspec(1, 1, left=0.13, right=0.995, top=0.965, bottom=0.65)
    gb = fig.add_gridspec(2, 2, left=0.13, right=0.995, top=0.455, bottom=0.085, hspace=0.55, wspace=0.1)
    a = fig.add_subplot(ga[0, 0])
    ticks, tl = [], []
    for ci, c in enumerate(rcb.CELLS):
        for ki, k in enumerate(("returned", "open")):
            x0 = ci * 3.6 + ki * 1.6
            r = res["cells"][f"{c}|{k}|return"]
            n = r["n_kept"]
            hollow = n < min_n
            v, (lo, hi) = r["idx1"]["data"]
            a.errorbar(x0, v, [[v - lo], [hi - v]], fmt="o", color="w" if hollow else col[c], mec="k", ecolor="k", capsize=2, ms=6, label="data" if ci == 0 and ki == 0 else None)
            nb, (nlo, nhi) = r["idx1"]["null"]
            a.errorbar(x0 + 0.45, nb, [[nb - nlo], [nhi - nb]], fmt="s", color="0.55", mec="0.3", ecolor="0.3", capsize=2, ms=4.5, label="detector null" if ci == 0 and ki == 0 else None)
            ticks.append(x0 + 0.22)
            tl.append(f"{'returned' if k == 'returned' else 'open'}\nn={n}")
    a.set_xticks(ticks, tl)
    for ci, c in enumerate(rcb.CELLS):
        a.plot([ci * 3.6 - 0.45, ci * 3.6 + 2.1], [-0.285, -0.285], color=col[c], lw=3, solid_capstyle="butt", clip_on=False, transform=a.get_xaxis_transform())
        a.text(ci * 3.6 + 0.825, -0.31, lab[c], ha="center", va="top", fontsize=9, fontweight="bold", transform=a.get_xaxis_transform())
    a.set_ylabel("share of the 20 km after the turn\nwithin 1 km of the 20 km before")
    a.legend(loc="upper left", ncol=2, frameon=False, fontsize=8)
    a.set_ylim(0, 0.8)
    a.set_xlim(-0.6, 3 * 3.6 + 2.4)
    fs.letter(a, "a", x=-0.11, y=1.02)
    xs = np.array(cb.X_KM, float)
    b_axes = []
    for i, c in enumerate(rcb.CELLS):  # (b): one small panel per cell, shared axes: data (line + band) against the detector null (dashed)
        b = fig.add_subplot(gb[i // 2, i % 2], sharex=b_axes[0] if b_axes else None, sharey=b_axes[0] if b_axes else None)
        b_axes.append(b)
        r = res["cells"][f"{c}|all|return"]
        dv = [r[f"C_{x}_{x}"]["data"] for x in cb.X_KM]
        nv = [r[f"C_{x}_{x}"]["null"] for x in cb.X_KM]
        b.fill_between(xs, -np.array([d[1][1] for d in dv]), -np.array([d[1][0] for d in dv]), color=col[c], alpha=0.25, lw=0)
        b.plot(xs, -np.array([d[0] for d in dv]), "-", color=col[c], marker="o", ms=4, mec="k", mew=0.5, label="data")
        b.plot(xs, -np.array([n_[0] for n_ in nv]), "--", color="0.3", lw=1.2, label="detector null")
        b.set_title(f"{lab[c]} (n={r['n_kept']})", fontsize=8.5, pad=3)
        b.set_xscale("log")
        b.set_yscale("log")
        b.set_xticks(xs, [f"{int(x)}" for x in xs])
        b.minorticks_off()
        b.set_ylim(0.1, 1.0)
        b.set_yticks([0.1, 0.2, 0.5, 1.0], ["0.1", "0.2", "0.5", "1"])
        if i % 2:
            b.tick_params(labelleft=False)
        if i < 2:
            b.tick_params(labelbottom=False)
        else:
            b.set_xlabel("x = x1 = x2 (km)")
    for r_ in (0, 1):
        b_axes[2 * r_].set_ylabel("−C(x, x)")
    fs.letter(b_axes[0], "b", x=-0.24, y=1.12)
    b_axes[3].legend(loc="lower left", frameon=False, handlelength=1.6, fontsize=8)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "comeback.pdf", bbox_inches="tight")
    fig.savefig(FIG / "comeback.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------------------------------------------- lowland reading
def lowland_block(res):
    """Per cell, class and outcome: N, idx1 and C(10,10) data vs detector null and their difference (values and bands as in the cut JSON)."""
    out = {}
    for c in rcb.CELLS:
        for k in rcb.CLASSES:
            for o in rcb.OUTCOMES:
                r = res["cells"][f"{c}|{k}|{o}"]
                out[f"{c}|{k}|{o}"] = {"n_flights": r["n_flights"], "n_turnbacks": r["n_turnbacks"], "n_kept": r["n_kept"], "n_kept_null": r["n_kept_null"],
                                       "idx1": {s: r["idx1"][s] for s in ("data", "null", "diff")}, "C_10_10": {s: r["C_10_10"][s] for s in ("data", "null", "diff")},
                                       "C_diag_mean": r["C_diag_mean"], "C_off_mean": r["C_off_mean"]}
    return out


# --------------------------------------------------------------------------------------------------------------- synthetic mirror
def out_segment(cs, cx, cy, s):
    """The 20 km of route before arc s on a regular GRID_M grid: (n, 2) points, n = SPAN/GRID + 1."""
    a = np.arange(s - cb.SPAN_M, s + 1e-6, GRID_M)
    return np.column_stack([np.interp(a, cs, cx), np.interp(a, cs, cy)])


def perp(P):
    """Unit left normals along the polyline P (central differences)."""
    d = np.gradient(P, axis=0)
    n = np.hypot(d[:, 0], d[:, 1])
    d = d / np.where(n > 0, n, 1.0)[:, None]
    return np.column_stack([-d[:, 1], d[:, 0]])


def lateral_ou(n, rng, sd=LAT_SD_M, corr=LAT_CORR_M, step=GRID_M):
    """AR(1) series of n nodes, stationary sd `sd`, correlation length `corr`, first node 0."""
    r = np.exp(-step / corr)
    z = np.zeros(n)
    for j in range(1, n):
        z[j] = r * z[j - 1] + sd * np.sqrt(1 - r * r) * rng.standard_normal()
    return z


def make_route(out, kind, rng):
    """Route (cs, cx, cy, s) made of the way out `out` (n, 2) and a built way back; the turn is at the last point of `out`."""
    back = out[::-1][1:].copy()  # point by point, reversed
    if kind == "mirror_lat":
        back += lateral_ou(len(back) + 1, rng)[1:, None] * perp(out[::-1])[1:]
    elif kind == "mirror_white":
        back += (LAT_SD_M * rng.standard_normal(len(back)))[:, None] * perp(out[::-1])[1:]
    elif kind == "corridor":
        steps = -np.diff(out, axis=0)[::-1]  # steps of the reversed route
        nb = int(round(BLOCK_M / GRID_M))
        blocks = steps[: len(steps) // nb * nb].reshape(-1, nb, 2)
        blocks = blocks[rng.permutation(len(blocks))]
        back = out[-1] + np.cumsum(blocks.reshape(-1, 2), axis=0)
    elif kind != "mirror":
        raise ValueError(kind)
    P = np.vstack([out, back])
    cs = np.arange(len(P)) * GRID_M
    return cs, P[:, 0], P[:, 1], cs[len(out) - 1]


def synthetic_rows(segments, kind, seed=SEED):
    """retrace_one of every way-out segment of the list, with the way back built as `kind`: (idx1, idx3, rot1, rot3, C (n, NX*NX))."""
    rng = np.random.default_rng(seed)
    rows = []
    for out in segments:
        cs, x, y, s = make_route(out, kind, rng)
        rows.append(cb.retrace_one(cs, x, y, s, rng))
    return np.array([[r[0], r[1], r[3], r[4]] for r in rows]), np.array([r[5] for r in rows])


def seg_summary(S, C, flights, rng, n_boot=N_BOOT):
    """Means of the statistics of the rows (S: idx1, idx3, rot1, rot3) with a 90% band of a bootstrap over flights; C matrices, D and D_adj."""
    u, inv = np.unique(flights, return_inverse=True)
    cnt = np.bincount(inv)
    Dr, Da = d_of_c(C), d_of_c(C, ADJ)
    X = np.column_stack([S, C, Dr, Da])
    draws = np.empty((n_boot + 1, X.shape[1]))
    draws[0] = X.mean(0)
    for b in range(n_boot):
        k = rng.multinomial(len(u), np.full(len(u), 1 / len(u)))[inv]  # flights drawn with replacement
        draws[b + 1] = (k @ X) / k.sum()
    names = ["idx1", "idx3", "rot1", "rot3"] + [f"C_{a}_{b}" for a in cb.X_KM for b in cb.X_KM] + ["D", "D_adj"]
    out = {n: [float(draws[0, j]), band(draws[1:, j])] for j, n in enumerate(names)}
    out["C_diag_mean"] = [float(draws[0, 4 + np.array(DIAG)].mean()), band(draws[1:, 4 + np.array(DIAG)].mean(1))]
    out["C_off_mean"] = [float(draws[0, 4 + np.array(OFF)].mean()), band(draws[1:, 4 + np.array(OFF)].mean(1))]
    out["n"] = int(len(S))
    out["n_flights"] = int(len(u))
    return out


def rows_with_outcome(fl):
    """Cut come-back rows (comeback.COLS arrays) and the outcome of their turn-back (data rows; the null rows are `all`)."""
    rest.use_cut()
    rows, _ = rcb.load_rows()
    ev = pd.read_parquet(rest.EVENTS_CUT, columns=["flight_id", "k", "outcome"])
    key = pd.DataFrame({"flight_id": fl["flight_id"].to_numpy()[rows["flight"]], "k": rows["k"]})
    outcome = key.merge(ev, on=["flight_id", "k"], how="left")["outcome"].fillna("").to_numpy()
    return rows, np.where(rows["src"] == 0, outcome, "all")


def real_block(fl, rows, outcome, tw, n_boot=N_BOOT):
    """Real data and detector null, per cell (outcome `return` for the data), the same statistics as the synthetic block with the two-way band: idx1, D, D_adj, diag and off means."""
    cell = rcb.cell_of(fl)
    C = rows["C"]
    X = np.column_stack([rows["idx1"][:, 0], rows["idx3"][:, 0], d_of_c(C), d_of_c(C, ADJ), C[:, DIAG].mean(1), C[:, OFF].mean(1)])
    names = ["idx1", "idx3", "D", "D_adj", "C_diag_mean", "C_off_mean"]
    out = {}
    for c in rcb.CELLS:
        fm = cell[rows["flight"]] == c
        m = {"data": fm & (rows["src"] == 0) & (outcome == "return"), "null": fm & (rows["src"] == 1)}
        e = {"n_data": int(m["data"].sum()), "n_null": int(m["null"].sum())}
        draws = {}
        for s in ("data", "null"):
            f, Xs = rows["flight"][m[s]], X[m[s]]
            dr = np.empty((n_boot + 1, X.shape[1]))
            for b in range(n_boot + 1):
                w = (np.ones(len(fl)) if b == 0 else tw.w(b - 1))[f]
                dr[b] = (w @ Xs) / w.sum()
            draws[s] = dr
            for j, n in enumerate(names):
                e.setdefault(n, {})[s] = [float(dr[0, j]), band(dr[1:, j])]
        for j, n in enumerate(names):
            d = draws["data"][:, j] - draws["null"][:, j]
            e[n]["diff"] = [float(d[0]), band(d[1:])]
        out[c] = e
    return out


def mirror_block(fl, rows, outcome, tw):
    """The synthetic mirror test (module docstring)."""
    cell = rcb.cell_of(fl)
    sel = np.flatnonzero((rows["src"] == 0) & (outcome == "return") & (cell[rows["flight"]] == MIRROR_REGION))
    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(sel, size=min(MIRROR_N, len(sel)), replace=False))
    files = rc.chunk_files()
    base, off = [], 0
    for f in files:
        base.append(off)
        off += len(np.load(f)["i"])
    base = np.array(base)
    segs, flights = [], []
    gi, s_ = rows["flight"][pick], rows["s"][pick]
    chunk_of = np.searchsorted(base, gi, side="right") - 1
    for ch in np.unique(chunk_of):
        z = np.load(files[ch])
        oc = np.r_[0, np.cumsum(z["n_coarse"])]
        cs, cx, cy = (z[k].astype(float) for k in ("cs", "cx", "cy"))
        for j in np.flatnonzero(chunk_of == ch):
            r = gi[j] - base[ch]
            a, b = oc[r], oc[r + 1]
            segs.append(out_segment(cs[a:b], cx[a:b], cy[a:b], s_[j]))
            flights.append(gi[j])
    flights = np.array(flights)
    brng = np.random.default_rng(SEED + 1)
    out = {"n_segments": len(segs), "region": MIRROR_REGION, "grid_m": GRID_M, "lateral_ou": {"sd_km": LAT_SD_M / 1e3, "corr_km": LAT_CORR_M / 1e3},
           "corridor_block_km": BLOCK_M / 1e3, "x_km": list(cb.X_KM), "synthetic": {}}
    for kind in ("mirror", "mirror_lat", "mirror_white", "corridor"):
        S, C = synthetic_rows(segs, kind)
        out["synthetic"][kind] = seg_summary(S, C, flights, brng)
    # the real data on the same way-out segments' turn-backs, same estimators: the whole Alps set with the two-way band, and the unweighted sample of the segments
    sub = {"idx": [rows["idx1"][pick, 0], rows["idx3"][pick, 0], rows["rot1"][pick, 0], rows["rot3"][pick, 0]]}
    S = np.column_stack(sub["idx"])
    out["real_sample"] = seg_summary(S, rows["C"][pick], rows["flight"][pick], brng)
    out["real_and_null"] = real_block(fl, rows, outcome, tw)
    out["mirror_fraction_bound"] = mirror_fraction_bound(out)
    return out


def mirror_fraction_bound(m):
    """Rough upper bound on the share of Alpine returning turn-backs that retrace their way out: D is linear in the turn-backs, so a share f of mirrors lowers D of the data below that of
    the detector null by about f * (D_mirror - D_corridor): f <= (lower end of the 90% band of D_data - D_null) / (D_mirror - D_corridor), for the perfect mirror and the lateral-noise mirror."""
    lo = m["real_and_null"][MIRROR_REGION]["D"]["diff"][1][0]
    syn = m["synthetic"]
    return {"D_diff_band_low": lo, **{f"f_max_{k}": float(min(1.0, max(0.0, lo / (syn[k]["D"][0] - syn["corridor"]["D"][0])))) for k in ("mirror", "mirror_lat")}}


# --------------------------------------------------------------------------------------------------------------- thermal
def thermal_block(th):
    """Per cell and set: N, own, same-day, other-day shares (500 m and 1 km) and own minus same-day / other-day with bands (copied from the thermals JSON)."""
    out = {}
    for c, sets in th["cells"].items():
        out[c] = {}
        for s, e in sets.items():
            keys = ["n_turnbacks", "n_flights", "n_return_climbs", "n_own_outward_climbs", "mean_corridor_pool_same_day", "mean_corridor_pool_other_day"]
            keys += [f"{n}{r}" for n in ("own", "same_day", "other_day", "null") for r in (500, 1000)]
            keys += [f"diff_own{r}_minus_{o}{r}" for r in (500, 1000) for o in ("same_day", "other_day")]
            out[c][s] = {k: e[k] for k in keys}
    return out


# --------------------------------------------------------------------------------------------------------------- main
def run(stages):
    res = json.loads(CUT_JSON.read_text())
    if "figure" in stages:
        for ext in ("pdf", "png"):  # keep the previous figure beside the new one
            p = FIG / f"comeback.{ext}"
            if p.exists() and not (FIG / f"comeback_uncut.{ext}").exists():
                (FIG / f"comeback_uncut.{ext}").write_bytes(p.read_bytes())
        figure_v2(res)
        print("figure done", flush=True)
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out["params"] = {"source": {"comeback": CUT_JSON.name, "thermals": THERM_JSON.name}, "min_n_hollow": MIN_N, "n_boot": N_BOOT,
                     "bootstrap": fz.label("two-way pilots x days (relief80_common.TwoWay), 90% band, differences on the same draw; synthetic: bootstrap over flights"),
                     "D": "mean C(x, x) minus mean C(x1, x2), x1 != x2, x in 4, 6, 10, 15 km; D_adj with neighbouring off-diagonals only"}
    if "lowland" in stages:
        out["lowland"] = lowland_block(res)
    if "thermal" in stages:
        out["thermal"] = thermal_block(json.loads(THERM_JSON.read_text()))
    if "mirror" in stages:
        fl = rc.load_flights()
        rows, outcome = rows_with_outcome(fl)
        out["mirror"] = mirror_block(fl, rows, outcome, rc.TwoWay(fl, n_boot=N_BOOT))
    fz.stamp(out, "relief80, routes after the departure cut (dep3km)")
    OUT.write_text(json.dumps(out, indent=1))
    print("->", OUT, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    a = ap.parse_args()
    run({"figure", "lowland", "mirror", "thermal"} if a.stage == "all" else set(a.stage.split(",")))
