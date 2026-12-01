"""The parametric synthetic clock (synclock.py, the laws of fit_synclock.py) against the real clock and the empirical synthetic clock:
alpha*_clock(tau), its dip and zeta_S(q), with the estimators of decomposition/aggregate.py, the same pieces, lags and draws of the
pilot x block bands as aggregate_synclock.py.

  (i)  parametric phases and speeds on the real (T, v) of every piece (`par1` files), with the real and the empirical clock;
  (ii) everything parametric, (T, v) drawn from the laws of the pieces (`par2` files), as many pieces per chunk as the real ones: each takes
       the pilot and block of the real piece of its place, so the draws of the bands are the same; the cohort and the pieces that
       enter a lag are those of the drawn T. Against the real clock on the lags both chains share.

Writes out/full/synclock_param.json (the laws and their checks of synclock_laws.json, the tests, the survival of T drawn against real,
S_syn(T) / (v T)) and synclock_param.pdf.

    common/memguard.sh 1.5 uv run python -m analyses.motion.model.aggregate_synclock_param
"""

import argparse
import json
import resource
import time
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyses.motion import figstyle as fs
from analyses.motion.decomposition import aggregate, selection, twoway
from analyses.motion.decomposition.figures import AXIS_TAU, BAND_ALPHA, at_guide, curve
from analyses.motion.decomposition.run_objects import CACHE as DECOMPOSITION_CACHE, NAME as DECOMPOSITION_NAME
from analyses.motion.model import synclock as sc
from analyses.motion.model.aggregate_synclock import dip, interval_overlap
from analyses.motion.model.route_memory import EDGES_KM
from analyses.motion.model.run_synclock import CACHE, LAWS_JSON, NAME, STAGES

OUT = Path(__file__).parent / "out" / "full"
OBJECTS = ("real", "syn", "par1")
COLOR = {"real": "#009E73", "syn": "#D55E00", "par1": "#0072B2", "par2": "#CC79A7", "par3": "#56B4E9"}
LABEL = {"real": "real clock", "syn": "empirical synthetic", "par1": "parametric (i): real T, v", "par2": "parametric (ii): T, v drawn", "par3": "(iii): simple regressions"}
WINDOWS = (1000, 3600)  # s: the summaries of the gap are also given up to these lags
KEYS = ("flight_id", "piece")
T_BINS = 4  # bins of T (quartiles of the real T) of the check of L given T
FROM_S = 200  # s: the lags below it are not judged (no motion inside the breaks); the gap from FROM_S to WINDOWS[-1] is
TOLERANCE = 0.002  # the change of alpha* up to WINDOWS[-1] s that a simplification may cause
SIMPLE_COLOR = {"par3": "#56B4E9", "par4": "#E69F00", "par5": "#D55E00", "par6": "#0072B2", "par7": "#CC79A7", "par46": "#000000", "par47": "#999999", "par56": "#882255", "par57": "#44AA99",
                "par9": "#E69F00", "par10": "#000000", "par10v": "#0072B2", "par10u": "#CC79A7", "par10g": "#009E73", "par10vu": "#D55E00", "par10vg": "#56B4E9", "par10ug": "#882255"}
SIMPLE_LABEL = {"par3": "(iii) simple", "par4": "(iv) v indep. of T", "par5": "(v) v constant", "par6": "(vi) u indep. of d", "par7": "(vii) u constant",
                "par46": "(iv)+(vi)", "par47": "(iv)+(vii)", "par56": "(v)+(vi)", "par57": "(v)+(vii)",
                "par9": "(ix) glide u const.", "par10": "(x) all const.", "par10v": "(x)+v", "par10u": "(x)+u", "par10g": "(x)+g", "par10vu": "(x)+v+u",
                "par10vg": "(x)+v+g", "par10ug": "(x)+u+g"}


def check_keys(main, others, keep):
    for r in others:
        for k in KEYS:
            assert (main[k][keep] == r[k]).all(), f"the caches disagree on {k}"


def load_a(files):
    """Chunk of the pieces with a glide: the real clock (legs file), the empirical synthetic clock and the parametric clock on the real
    (T, v) as three objects."""
    main, *rest = (np.load(f) for f in files)
    check_keys(main, rest, main["n_glides"] >= aggregate.MIN_GLIDES)
    for r in rest:
        assert (r["T"] == rest[0]["T"]).all() and (r["n"] == rest[0]["n"]).all()
    return {k: np.concatenate([r[k] for r in rest], 1) for k in ("sum2", "sumq", "hist")} | dict(flight_id=rest[0]["flight_id"], T=rest[0]["T"], n=rest[0]["n"])


def load_b(files):
    """Chunk of the pieces drawn from the laws (par2 file, with its own T), one object."""
    main, _, par = (np.load(f) for f in files)
    check_keys(main, [par], main["n_glides"] >= aggregate.MIN_GLIDES)
    return {k: par[k] for k in ("sum2", "sumq", "hist", "flight_id", "T", "n")}


def estimates(R, Rc, flights, n_objects):
    """alpha*(rows, lags, objects), the lags, zeta(q) and zeta - q H (rows, objects, q) of the weighted sums."""
    logs = aggregate.chain(R, flights, n_objects=n_objects)
    zeta, _ = aggregate.structure(Rc, n_objects=n_objects, n_q=len(sc.ZQ))
    q = np.array(sc.ZQ)
    h = zeta[:, :, sc.ZQ.index(2.0)] / 2
    return aggregate.alpha_of(logs), aggregate.LAGS[:logs.shape[1]], zeta, zeta - q * h[:, :, None], h


def gap(alpha_a, alpha_b, lags):
    """alpha*_b - alpha*_a (rows, lags) on `lags`: the quote, the largest gap and where, the same up to WINDOWS, the dips of both and their
    difference, the lags where the bands of a and b overlap and where the band of the difference excludes 0."""
    d = twoway.quote(alpha_b - alpha_a)
    v, lo, hi = np.array(d["value"]), np.array(d["band"][0]), np.array(d["band"][1])
    worst = lambda m: {"max_abs_diff": float(np.abs(v[m]).max()), "lag_of_max": int(lags[m][np.abs(v[m]).argmax()])}
    a, b = twoway.quote(alpha_a), twoway.quote(alpha_b)
    return {"diff": d, "all": worst(np.ones(len(lags), bool)) | {"diff_at_max": [float(v[np.abs(v).argmax()]), float(lo[np.abs(v).argmax()]), float(hi[np.abs(v).argmax()])]},
            "up_to": {str(w): worst(lags <= w) for w in WINDOWS},
            "from_200": worst((lags >= FROM_S) & (lags <= WINDOWS[-1])), "below_200": worst(lags < FROM_S), "mean_diff": float(v.mean()), "mean_abs_diff": float(np.abs(v).mean()),
            "dip": {"a": dip(alpha_a, lags), "b": dip(alpha_b, lags), "depth_diff": twoway.quote(alpha_b.min(1) - alpha_a.min(1))},
            "lags": int(len(lags)), "bands_overlap": int(interval_overlap(a, b).sum()), "diff_excludes_zero": int(((lo > 0) | (hi < 0)).sum())}


def zeta_gap(dev_a, dev_b, zeta_a, zeta_b):
    """The differences b - a of zeta - qH and of zeta (rows, q) with their bands, and of H."""
    return {"dev_diff": twoway.quote(dev_b - dev_a), "zeta_diff": twoway.quote(zeta_b - zeta_a)}


def ratio_summary(folder, prefix):
    r = np.concatenate([np.load(f)["end_ratio"] for f in sorted(folder.glob(f"{prefix}_*.npz"))])
    return {"mean": float(r.mean()), "median": float(np.median(r)), "std": float(r.std()),
            "quantiles": dict(zip(("1", "5", "25", "50", "75", "95", "99"), np.quantile(r, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).tolist()))}


def survival_of_T(real, drawn):
    """The survival of T of the real and of the drawn pieces on common points (log-spaced in rank of the real), the two-sample Kolmogorov
    distance, the pieces of at least COHORT_S s and the longest."""
    xs = np.unique(np.geomspace(real.min(), real.max(), 200).round())
    sf = lambda a: [(a >= x).mean() for x in xs]
    r, d = np.sort(real), np.sort(drawn)
    grid = np.union1d(r, d)
    ks = float(np.abs(np.searchsorted(r, grid, side="right") / len(r) - np.searchsorted(d, grid, side="right") / len(d)).max())
    return {"x": xs.tolist(), "real": sf(real), "drawn": sf(drawn), "ks": ks,
            "cohort_pieces": {"real": int((real >= aggregate.COHORT_S).sum()), "drawn": int((drawn >= aggregate.COHORT_S).sum())},
            "longest": {"real": float(real.max()), "drawn": float(drawn.max())}, "mean": {"real": float(real.mean()), "drawn": float(drawn.mean())}}


def length_check(real, drawn):
    """The length L = S(T) of the pieces, `real` and `drawn` ({name: ...}) as (T, L): per class of L (EDGES_KM, with one class below the first
    edge) the share of the pieces and of the route length; the Kolmogorov distance between the L of the real and of the drawn pieces in
    each of T_BINS bins of T (the quartiles of the real T), and the largest of them."""
    from scipy.stats import ks_2samp
    edges = np.r_[0, np.array(EDGES_KM) * 1e3]
    tq = np.quantile(real[0], np.linspace(0, 1, T_BINS + 1))[1:-1]

    def summary(T, L):
        k = np.searchsorted(edges, L, side="right") - 1
        return {"pieces": (np.bincount(k, minlength=len(edges) - 1) / len(L)).tolist(), "length": (np.bincount(k, weights=L, minlength=len(edges) - 1) / L.sum()).tolist()}

    out = {"edges_km": [0.0] + [float(e) for e in EDGES_KM], "t_edges": tq.tolist(), "real": summary(*real)}
    bin_real = np.searchsorted(tq, real[0])
    for name, (T, L) in drawn.items():
        ks = [float(ks_2samp(real[1][bin_real == i], L[np.searchsorted(tq, T) == i]).statistic) for i in range(T_BINS)]
        s = summary(T, L)
        out[name] = s | {"ks_by_T_bin": ks, "ks_max": max(ks), "ks_all": float(ks_2samp(real[1], L).statistic),
                         "max_gap_pieces": float(np.abs(np.array(s["pieces"]) - out["real"]["pieces"]).max()), "max_gap_length": float(np.abs(np.array(s["length"]) - out["real"]["length"]).max())}
    return out


def compare(main_files, real, syn, par1, drawn, takeoff, size=twoway.N_BOOT):
    """`drawn`: {name: the files of a stage with T and v drawn from the laws}, `par2` first."""
    t0 = time.time()
    meta = aggregate.read_meta(main_files)
    keep = meta["n_glides"] >= aggregate.MIN_GLIDES
    meta = {k: v[keep] for k, v in meta.items()}
    block, _ = aggregate.fill_blocks(meta, takeoff)
    cell, pilot, blk = aggregate.cells(meta, block)
    counts = twoway.counts(pilot, blk, np.random.default_rng(twoway.SEED), size)
    cohort_a = np.unique(cell[meta["T"] >= aggregate.COHORT_S])
    M, Mc, _, pieces, flights = aggregate.stream(list(zip(main_files, real, syn, par1)), cell, cohort_a, n_objects=len(OBJECTS), load=load_a, n_q=len(sc.ZQ))
    R, Rc = aggregate.weighted(counts, M, Mc, cohort_a)
    del M, Mc
    alpha, lags, zeta, dev, h = estimates(R, Rc, flights, len(OBJECTS))
    est, T_drawn, pieces_b = {}, {}, {}
    for name, files in drawn.items():
        T_drawn[name] = np.concatenate([np.load(f)["T"] for f in files])
        cohort_b = np.unique(cell[T_drawn[name] >= aggregate.COHORT_S])
        Mb, Mcb, _, pb, fb = aggregate.stream(list(zip(main_files, real, files)), cell, cohort_b, n_objects=1, load=load_b, n_q=len(sc.ZQ))
        Rb, Rcb = aggregate.weighted(counts, Mb, Mcb, cohort_b)
        del Mb, Mcb
        est[name] = estimates(Rb, Rcb, fb, 1)
        pieces_b[name] = pb[:len(est[name][1])].tolist()
    each = lambda x, axis, names: {n: twoway.quote(np.take(x, i, axis=axis)) for i, n in enumerate(names)}
    idx = {n: i for i, n in enumerate(OBJECTS)}
    res = {"lags": lags.tolist(), "lags_ii": est["par2"][1].tolist(), "pieces": pieces[:len(lags)].tolist(), "pieces_ii": pieces_b["par2"],
           "counts": {"pieces": int(len(cell)), "cohort_pieces": int((meta["T"] >= aggregate.COHORT_S).sum()),
                      **{f"cohort_pieces_{n}": int((t >= aggregate.COHORT_S).sum()) for n, t in T_drawn.items()}},
           "params": {"n_boot": size, "seed": twoway.SEED, "synclock_seed": sc.SEED, "x0": sc.X0, "h_start_s": aggregate.H_START_S, "cohort_s": aggregate.COHORT_S},
           "alpha": each(alpha, 2, OBJECTS) | {n: twoway.quote(e[0][:, :, 0]) for n, e in est.items()},
           "q": list(sc.ZQ), "zeta_lags": aggregate.LAGS[(aggregate.LAGS >= aggregate.H_START_S) & (aggregate.LAGS <= aggregate.COHORT_S)].tolist(),
           "zeta": each(zeta, 1, OBJECTS) | {n: twoway.quote(e[2][:, 0]) for n, e in est.items()},
           "dev": each(dev, 1, OBJECTS) | {n: twoway.quote(e[3][:, 0]) for n, e in est.items()},
           "H": each(h, 1, OBJECTS) | {n: twoway.quote(e[4][:, 0]) for n, e in est.items()}, "gaps": {}, "zeta_gaps": {}}
    for name, a, b in (("syn_real", "real", "syn"), ("par1_real", "real", "par1"), ("par1_syn", "syn", "par1")):
        res["gaps"][name] = gap(alpha[:, :, idx[a]], alpha[:, :, idx[b]], lags)
        res["zeta_gaps"][name] = zeta_gap(dev[:, idx[a]], dev[:, idx[b]], zeta[:, idx[a]], zeta[:, idx[b]]) | {"H_diff": twoway.quote(h[:, idx[b]] - h[:, idx[a]])}
    for n, (alpha_b, lags_b, zeta_b, dev_b, h_b) in est.items():
        for ref in ["real", "syn"] + list(est)[:list(est).index(n)]:  # against the real clock, the empirical one and the earlier drawn variants
            label = ref
            if ref in est:
                a_alpha, a_lags, a_zeta, a_dev, a_h = est[ref]
                a_alpha, a_zeta, a_dev, a_h = a_alpha[:, :, 0], a_zeta[:, 0], a_dev[:, 0], a_h[:, 0]
            else:
                a_alpha, a_lags, a_zeta, a_dev, a_h = alpha[:, :, idx[ref]], lags, zeta[:, idx[ref]], dev[:, idx[ref]], h[:, idx[ref]]
            k = min(len(a_lags), len(lags_b))
            res["gaps"][f"{n}_{label}"] = gap(a_alpha[:, :k], alpha_b[:, :k, 0], a_lags[:k])
            res["zeta_gaps"][f"{n}_{label}"] = zeta_gap(a_dev, dev_b[:, 0], a_zeta, zeta_b[:, 0]) | {"H_diff": twoway.quote(h_b[:, 0] - a_h)}
    res["seconds"], res["peak_rss_mb"] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    return res, T_drawn["par2"]


def figure(res, laws, path):
    """(a-d) the laws against their data: T, v given T, the speed of a glide, the speed of a break given the duration; (e) QQ of the residuals;
    (f) alpha*_clock; (g) its gap to the real clock; (h) zeta_S(q) - qH."""
    fs.apply()
    fig, ax = plt.subplots(2, 4, figsize=(fs.TEXT_WIDTH_IN * 1.7, 5.4), constrained_layout=True)
    ax = ax.ravel()
    c = laws["checks"]
    s = res["T_survival"]
    ax[0].plot(s["x"], s["real"], color=COLOR["real"], lw=fs.LW, label="pieces")
    ax[0].plot(c["pieces_T"]["check"]["curve"]["x"], c["pieces_T"]["check"]["curve"]["model"], color="k", lw=0.8, ls="--", label=c["pieces_T"]["best"])
    ax[0].plot(s["x"], s["drawn"], color=COLOR["par2"], lw=0.8, label="drawn")
    ax[0].set(xscale="log", yscale="log", xlabel="$T$ (s)", ylabel="survival of $T$", ylim=(1e-5, 1.2))
    ax[0].legend(frameon=False, fontsize=6)
    for a, key, xl, yl in ((ax[1], "pieces_v", "$T$ (s)", "$v$ (m/s)"), (ax[3], "break_u", "duration of a break (s)", "$u$ of a break")):
        k = c[key]["check"]
        x = np.array(k["x_median"])
        for j, (ls, lw) in enumerate((("-", 0.8), ("-", 1.4), ("-", 0.8))):
            a.plot(x, np.array(k["data"])[:, j], color=COLOR["real"], lw=lw, ls=ls, label="data" if j == 1 else None)
            a.plot(x, np.array(k["model"])[:, j], color="k", lw=lw, ls="--", label="law" if j == 1 else None)
        a.set(xscale="log", yscale="log", xlabel=xl, ylabel=yl)
        a.xaxis.set_major_formatter(matplotlib.ticker.LogFormatterSciNotation(minor_thresholds=(0, 0)))
        a.legend(frameon=False, fontsize=6)
    g = c["glide_u"]["check"]["survival"]
    ax[2].plot(g["x"], g["empirical"], color=COLOR["real"], lw=fs.LW, label="glides")
    ax[2].plot(g["x"], g["model"], color="k", lw=0.8, ls="--", label=c["glide_u"]["best"])
    ax[2].set(xscale="log", yscale="log", xlabel="$u$ of a glide", ylabel="survival", ylim=(1e-6, 1.2))
    ax[2].legend(frameon=False, fontsize=6)
    for key, lab, col in (("pieces_v", "log v given T", COLOR["syn"]), ("break_u", "log u of a break", COLOR["par1"])):
        k = c[key]["check"]
        ax[4].plot(k["qq_model"], k["qq_empirical"], color=col, lw=fs.LW, label=lab)
    lim = ax[4].get_xlim()
    ax[4].plot(lim, lim, color=fs.GUIDE, lw=0.6, zorder=0)
    ax[4].set(xlabel="law quantile (standardised residual)", ylabel="data quantile")
    ax[4].legend(frameon=False, fontsize=6)
    lags, lags_b = np.array(res["lags"]), np.array(res["lags_ii"])
    at_guide(ax[5])
    for k in ("real", "syn", "par1"):
        curve(ax[5], lags, res["alpha"][k], COLOR[k], LABEL[k])
    for k in ("par2", "par3"):
        curve(ax[5], lags_b, res["alpha"][k], COLOR[k], LABEL[k])
    ax[5].set(xscale="log", xlabel=AXIS_TAU, ylabel=r"$\alpha^*_{clock}(\tau)$")
    ax[5].legend(frameon=False, fontsize=6, loc="lower right")
    at_guide(ax[6], 0.0)
    for name, col, x in (("syn_real", COLOR["syn"], lags), ("par1_real", COLOR["par1"], lags), ("par2_real", COLOR["par2"], lags[:len(res["gaps"]["par2_real"]["diff"]["value"])]),
                         ("par3_real", COLOR["par3"], lags[:len(res["gaps"]["par3_real"]["diff"]["value"])])):
        curve(ax[6], x, res["gaps"][name]["diff"], col)
    ax[6].set(xscale="log", xlabel=AXIS_TAU, ylabel=r"$\alpha^*_{synthetic}-\alpha^*_{real}$")
    q = np.array(res["q"])
    at_guide(ax[7], 0.0)
    for k in ("real", "syn", "par1", "par2", "par3"):
        d = res["dev"][k]
        ax[7].fill_between(q, *d["band"], color=COLOR[k], alpha=BAND_ALPHA, lw=0)
        ax[7].plot(q, d["value"], color=COLOR[k], lw=fs.LW, marker="o", ms=3)
    ax[7].set(xlabel="$q$", ylabel=r"$\zeta_S(q)-qH$")
    for a, ch in zip(ax, "abcdefgh"):
        fs.letter(a, ch)
    fig.savefig(path)
    plt.close(fig)


def variant_table(res):
    """One row per drawn variant: against the real clock and against (iii) the largest gap of alpha* from FROM_S to WINDOWS[-1] s (and its lag),
    below FROM_S s (for the record), the dip, the difference of zeta_S(q) - qH at q = 1, whether the gap passes TOLERANCE, the mean of
    S_syn(T) / (v T), and the length checks of res["length"]."""
    rows = []
    for n in res["alpha"]:
        if n in ("real", "syn", "par1"):
            continue
        row = {"variant": n, "dip": res["gaps"][f"{n}_real"]["dip"]["b"]["depth"]["value"], "dip_lag": res["gaps"][f"{n}_real"]["dip"]["b"]["lag"]["value"],
               "end_ratio_mean": res["end_ratio"][n]["mean"]}
        for ref in ("real", "par3"):
            g = res["gaps"].get(f"{n}_{ref}")
            if g:
                row[ref] = {"from_200": g["from_200"], "below_200": g["below_200"], "pass": g["from_200"]["max_abs_diff"] <= TOLERANCE,
                            "dev_diff_q1": res["zeta_gaps"][f"{n}_{ref}"]["dev_diff"]["value"][0], "dev_diff_q1_band": [res["zeta_gaps"][f"{n}_{ref}"]["dev_diff"]["band"][i][0] for i in (0, 1)]}
        if n in res["length"]:
            row["length"] = {k: res["length"][n][k] for k in ("ks_max", "ks_all", "max_gap_pieces", "max_gap_length")}
        rows.append(row)
    return rows


def simple_figure(res, path):
    """The simplified regressions: (a) alpha* of each variant minus (iii), the tolerance in grey; (b) minus the real clock; (c) zeta_S(q) - qH;
    (d, e) the share of the pieces and of the route length per class of L; (f) the Kolmogorov distance of L given T by bin of T."""
    fs.apply()
    fig, ax = plt.subplots(2, 3, figsize=(fs.TEXT_WIDTH_IN * 1.4, 4.6), constrained_layout=True)
    ax = ax.ravel()
    names = [n for n in SIMPLE_COLOR if n != "par3" and n in res["alpha"]]
    lags = np.array(res["lags"])
    for a, ref, ylab in ((ax[0], "par3", r"$\alpha^*-\alpha^*_{(iii)}$"), (ax[1], "real", r"$\alpha^*-\alpha^*_{real}$")):
        for t in (-TOLERANCE, TOLERANCE):
            a.axhline(t, color=fs.GUIDE, lw=0.6, ls=":")
        for n in names:
            g = res["gaps"][f"{n}_{ref}"]["diff"]
            curve(a, lags[:len(g["value"])], g, SIMPLE_COLOR[n], SIMPLE_LABEL[n] if a is ax[0] else None, shade=0.15)
        a.set(xscale="log", xlabel=AXIS_TAU, ylabel=ylab)
    ax[0].legend(frameon=False, fontsize=5, ncol=1)
    q = np.array(res["q"])
    at_guide(ax[2], 0.0)
    for n in ["real", "par3"] + names:
        d = res["dev"][n]
        ax[2].plot(q, d["value"], color=COLOR["real"] if n == "real" else SIMPLE_COLOR[n], lw=fs.LW, marker="o", ms=2.5)
    ax[2].set(xlabel="$q$", ylabel=r"$\zeta_S(q)-qH$")
    L = res["length"]
    x = np.arange(len(L["edges_km"]) - 1)
    for a, key, yl in ((ax[3], "pieces", "share of pieces"), (ax[4], "length", "share of route length")):
        a.plot(x, L["real"][key], color=COLOR["real"], lw=fs.LW, marker="o", ms=3, label="real")
        for n in ["par3"] + names:
            if n in L:
                a.plot(x, L[n][key], color=SIMPLE_COLOR[n], lw=0.8, marker="o", ms=2)
        a.set(yscale="log", xlabel="class of $L$", ylabel=yl, xticks=x, xticklabels=[f"{e:g}" for e in L["edges_km"][:-1]])
        a.tick_params(axis="x", labelsize=5)
    for j, n in enumerate(["par1", "par3"] + names):
        if n in L:
            ax[5].plot(np.arange(T_BINS), L[n]["ks_by_T_bin"], color=COLOR["par1"] if n == "par1" else SIMPLE_COLOR[n], lw=0.8, marker="o", ms=3)
    ax[5].set(xlabel="bin of $T$ (quartiles)", ylabel="KS of $L$ given $T$", xticks=range(T_BINS))
    for a, ch in zip(ax, "abcdef"):
        fs.letter(a, ch)
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=CACHE / NAME)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--plot", action="store_true", help="redraw the figure from the JSON")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    laws = json.loads(LAWS_JSON.read_text())
    if args.plot:
        res = json.loads((args.out / "synclock_param.json").read_text())
        figure(res, laws, args.out / "synclock_param.pdf")
        simple_figure(res, args.out / "synclock_simple.pdf")
        return
    main_files = sorted((DECOMPOSITION_CACHE / DECOMPOSITION_NAME).glob("chunk_*.npz"))
    names = STAGES
    sets = [sorted(args.cache.glob(f"{pre}_*.npz")) for pre in ("legs", "chunk", "par1") + names]
    done = [len(s) == len(main_files) for s in sets]  # a stage still running is left out
    present = [n for n, s, d in zip(("legs", "chunk", "par1") + names, sets, done) if d]
    sets = [s for s, d in zip(sets, done) if d]
    assert all([f.name[-9:] for f in main_files] == [f.name[-9:] for f in s] for s in sets), "the caches do not have the same chunks"
    drawn = {n: s for n, s in zip(present[3:], sets[3:])}
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    res, T_drawn = compare(main_files, *sets[:3], drawn, takeoff)
    T_real = np.concatenate([np.load(f)["T"] for f in sets[0]])
    res["T_survival"] = survival_of_T(T_real, T_drawn)
    res["end_ratio"] = {k: ratio_summary(args.cache, pre) for k, pre in (("syn", "chunk"), ("par1", "par1")) + tuple((n, n) for n in drawn)}
    Tr, vr = (np.concatenate([np.load(f)[k] for f in sets[0]]) for k in ("T", "v"))
    lengths = {}
    for n, files in (("par1", sets[2]),) + tuple(drawn.items()):
        z = {k: np.concatenate([np.load(f)[k] for f in files]) for k in ("T", "v", "end_ratio")}
        lengths[n] = (z["T"], z["end_ratio"] * z["v"] * z["T"])
    res["length"] = length_check((Tr, vr * Tr), lengths)
    res["laws"], res["checks"] = laws["laws"], laws["checks"]
    res["table"] = variant_table(res)
    (args.out / "synclock_param.json").write_text(json.dumps(res))
    figure(res, laws, args.out / "synclock_param.pdf")
    simple_figure(res, args.out / "synclock_simple.pdf")
    print(f"{res['counts']['pieces']} pieces, {res['seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB", flush=True)
    for r in res["table"]:
        f = lambda x: f"{x['max_abs_diff']:.4f}@{x['lag_of_max']}"
        print(r["variant"], "vs real", f(r["real"]["from_200"]), "(<200:", f(r["real"]["below_200"]) + ")", "dip", round(r["dip"], 4), r["dip_lag"],
              "| vs iii", f(r["par3"]["from_200"]) if "par3" in r else "-", "ok" if r.get("par3", {}).get("pass") else "no", "| zeta q1 vs real", round(r["real"]["dev_diff_q1"], 4),
              "| ratio", round(r["end_ratio_mean"], 3), "| L", {k: round(v, 3) for k, v in r.get("length", {}).items()}, flush=True)
    for name, g in []:
        print(name, json.dumps(g["all"]), json.dumps(g["up_to"]), "dip", g["dip"]["a"]["depth"]["value"], g["dip"]["b"]["depth"]["value"], g["dip"]["a"]["lag"]["value"], g["dip"]["b"]["lag"]["value"], flush=True)


if __name__ == "__main__":
    main()
