"""Model (out/mc/<pop>.json of kinetic_mc.py) against the data: alpha*(tau), turn-backs, direction memory C(u).

- alpha*(tau) of route, route + clock and flight, from decomposition/out/<mode>/<pop>/decomposition.json (chain.alpha.<object>, chain.lags): model - data at every
  lag, the max |diff| over the lags >= 60 s, the lags where |diff| exceeds the tolerance max(0.01, half-width of the data band); H of the flight on the
  data's window (window.lags), refitted by aggregate.fit_weights on the model's chained MSD*.
- turn-backs: rate per 100 km of coarse route, share with at least one, median and histogram of u / L, by K, model against out/turnbacks.json.
- pooled C(u) at 1, 10, 29, 63 km against model/out/<mode>/<pop>/autocorr.json (and the analytic pooled prediction of fits.json); the fixed-L cohort C
  of the model against the cohort C of fits.json (data and analytic fit).

    common/memguard.sh 2 uv run python -m analyses.motion.unified.compare_mc          # out/mc/compare.json, alpha.pdf, turnbacks.pdf, C.pdf
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyses.motion import figstyle as fs
from analyses.motion.decomposition import aggregate as ag
from analyses.motion.unified import kinetic_mc as mc

HERE = Path(__file__).parent
OUT = HERE / "out" / "mc"
DEC = HERE.parent / "decomposition" / "out"
MODEL_OUT = HERE.parent / "model" / "out"
MODE = {"alps": "mountain", "pyrenees": "mountain", "plain": "lowland", "hill": "lowland"}
POPS = mc.POPS
OBJ = ("route", "route_clock", "flight")
COLOR = {"route": "#E69F00", "route_clock": "#D55E00", "flight": "#000000"}
POP_COLOR = {"alps": "#1f77b4", "pyrenees": "#d62728", "plain": "#2ca02c", "hill": "#7fbf3f"}
LAG_MIN = 60
TOL_MIN = 0.01
KEYS = ("all", "0", "1", "2", "3")


def alpha_compare(model, data):
    """Per object: lags, data, model, band, diff, max |diff| over lags >= LAG_MIN, the lags above the tolerance; H of the flight on the data's window."""
    lm, ld = np.array(model["chain"]["lags"]), np.array(data["chain"]["lags"])
    common = np.intersect1d(lm, ld)
    im, idd = [np.flatnonzero(np.isin(x, common)) for x in (lm, ld)]
    out = {"lags": common.tolist(), "model_pieces": np.array(model["chain"]["pieces"])[im].tolist(), "data_pieces": np.array(data["chain"]["pieces"])[idd].tolist()}
    for o in OBJ:
        d = np.array(data["chain"]["alpha"][o]["value"])[idd]
        band = np.array(data["chain"]["alpha"][o]["band"])[:, idd]
        m = np.array(model["chain"]["alpha"][o]["value"])[im]
        tol = np.maximum(TOL_MIN, 0.5 * (band[1] - band[0]))
        diff = m - d
        sel = common >= LAG_MIN
        j = int(np.argmax(np.abs(diff[sel])))
        out[o] = {"data": d.tolist(), "data_band": band.tolist(), "model": m.tolist(), "model_band": np.array(model["chain"]["alpha"][o]["band"])[:, im].tolist(),
                  "diff": diff.tolist(), "tol": tol.tolist(), "max_abs_diff": float(np.abs(diff[sel]).max()), "lag_of_max": int(common[sel][j]),
                  "lags_above_tol": common[sel & (np.abs(diff) > tol)].tolist()}
    win = np.array(data["window"]["lags"])
    k = np.flatnonzero(np.isin(lm, win))
    w = np.isin(win, lm)
    out["H"] = {}
    for o in OBJ:
        logs = np.array(model["chain"]["log10_msd"][o])[k]
        hm = 0.5 * float(ag.fit_weights(lm[k], np.ones(len(k), bool)) @ logs)
        hd = data["window"]["H"][o]
        out["H"][o] = {"data": hd["value"], "data_band": hd["band"], "model": hm, "diff": hm - hd["value"], "window_lags_used": [int(lm[k][0]), int(lm[k][-1])],
                       "window_complete": bool(w.all())}
    return out


def turnback_compare(model, tbj, pop):
    out = {}
    for key in KEYS + ("all_L20km",):
        m = model["turnbacks"].get(key)
        d = tbj["rate"].get(f"{pop}/{'all' if key == 'all_L20km' else key}")
        if m is None or d is None:
            continue
        pos = tbj["position"].get(f"{pop}/{'all' if key == 'all_L20km' else key}")
        out[key] = {"rate_data": d["per_100km"], "rate_data_band": d["band90"], "rate_model": m["per_100km"], "ratio": m["per_100km"] / d["per_100km"],
                    "share_data": d["share_with_turnback"], "share_model": m["share_with_turnback"],
                    "mean_per_flight_data": d["mean_per_flight"], "mean_per_piece_model": m["mean_per_piece"],
                    "median_u_data": pos["median"] if pos else None, "median_u_model": m["median_u"],
                    "hist_u_data": pos["hist"] if pos else None, "hist_u_model": m["hist_u"], "n_data": d["n_flights"], "n_model": m["n_pieces"]}
    return out


def c_compare(model, pop, fits):
    ref = json.loads((MODEL_OUT / MODE[pop] / pop / "autocorr.json").read_text())["route"]
    ur = np.array(ref["u_m"])
    cd, band = np.array(ref["C"]["route"]["value"]), np.array(ref["C"]["route"]["band"])
    um, cm = np.array(model["C_pooled"]["u_m"]), np.array(model["C_pooled"]["value"])
    fp = fits["route"]["populations"][pop]["pooled"]
    out = {"u_m": [], "data": [], "data_band": [], "model": [], "analytic_model": []}
    for q in mc.POOLED_KM:
        k = int(np.argmin(np.abs(np.log(ur / (q * 1e3)))))
        j = int(np.argmin(np.abs(np.log(um / ur[k])))) if len(um) else None
        out["u_m"].append(float(ur[k]))
        out["data"].append(float(cd[k]))
        out["data_band"].append(band[:, k].tolist())
        out["model"].append(float(cm[j]) if j is not None and abs(um[j] - ur[k]) < 1 else None)
        i = [x for x, u in enumerate(fp["u_m"]) if abs(u - ur[k]) < 1]
        out["analytic_model"].append(float(fp["model"][i[0]]) if i else None)
    out["curve"] = {"u_m": ur.tolist(), "data": cd.tolist(), "band": band.tolist(), "model_u_m": um.tolist(), "model": cm.tolist()}
    fc = fits["route"]["populations"][pop]["classes"]
    coh = {}
    for key, c in model["C_cohort"].items():
        if key in fc:
            u = np.array(c["u_m"])
            cdat, can = np.array(fc[key]["C_data"]), np.array(fc[key]["C_model"])
            if len(u) == len(cdat):
                coh[key] = {"u_m": u.tolist(), "model_mc": c["C"], "data": cdat.tolist(), "analytic_fit": can.tolist(),
                            "rms_mc_minus_data": float(np.sqrt(np.mean((np.array(c["C"]) - cdat) ** 2))),
                            "rms_mc_minus_analytic": float(np.sqrt(np.mean((np.array(c["C"]) - can) ** 2))),
                            "rms_analytic_minus_data": float(np.sqrt(np.mean((can - cdat) ** 2)))}
    out["cohort"] = coh
    return out


# ---- figures --------------------------------------------------------------------------------------------------------------------------

def fig_alpha(res):
    fs.apply(7)
    fig, axes = plt.subplots(2, 2, figsize=(fs.TEXT_WIDTH_IN, 4.6), sharex=True, sharey=True)
    for ax, pop in zip(axes.ravel(), POPS):
        r = res[pop]["alpha"]
        lag = np.array(r["lags"])
        for o in OBJ:
            ax.fill_between(lag, *r[o]["data_band"], color=COLOR[o], alpha=0.25, lw=0)
            ax.plot(lag, r[o]["data"], color=COLOR[o], lw=fs.LW, label=f"{o} data")
            ax.plot(lag, r[o]["model"], color=COLOR[o], lw=fs.LW, ls="--", label=f"{o} model" if o != "flight" else "flight = route_clock model")
        ax.axvline(LAG_MIN, color=fs.GUIDE, lw=0.5)
        ax.set_xscale("log")
        ax.set_title(pop)
        ax.set_ylim(0.2, 1.05)
    for ax in axes[1]:
        ax.set_xlabel(r"$\tau$ (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\alpha^*(\tau)$")
    axes[0, 0].legend(frameon=False, fontsize=5.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "alpha.pdf")
    plt.close(fig)


def fig_turnbacks(res):
    fs.apply(7)
    fig, axes = plt.subplots(1, 5, figsize=(fs.TEXT_WIDTH_IN * 1.5, 2.3))
    ax = axes[0]
    for j, pop in enumerate(POPS):
        t = res[pop]["turnbacks"]
        xs = [i + 0.15 * (j - 1.5) for i, k in enumerate(KEYS) if k in t]
        ks = [k for k in KEYS if k in t]
        lo = [t[k]["rate_data"] - t[k]["rate_data_band"][0] for k in ks]
        hi = [t[k]["rate_data_band"][1] - t[k]["rate_data"] for k in ks]
        ax.errorbar(xs, [t[k]["rate_data"] for k in ks], [lo, hi], fmt="o", ms=3, color=POP_COLOR[pop], capsize=1.5, label=f"{pop} data")
        ax.plot(xs, [t[k]["rate_model"] for k in ks], "x", ms=5, color=POP_COLOR[pop])
    ax.set_xticks(range(len(KEYS)), ["all", "free", "1 pt", "2 pts", "3 pts"])
    ax.set_ylabel("turn-backs per 100 km")
    ax.set_title("rate (dots data, x model)")
    ax.legend(frameon=False, fontsize=5.5)
    for ax, pop in zip(axes[1:], POPS):
        t = res[pop]["turnbacks"].get("3") or res[pop]["turnbacks"]["all"]
        for name, col in (("data", "k"), ("model", POP_COLOR[pop])):
            h = np.array(t[f"hist_u_{name}"], float)
            ax.step(np.linspace(0, 1, 21), np.r_[h, h[-1]] / h.sum() * 20, where="post", color=col, lw=fs.LW, label=name)
        ax.set_title(f"{pop}, K = 3: u / L")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=5.5)
    fig.tight_layout()
    fig.savefig(OUT / "turnbacks.pdf")
    plt.close(fig)


def fig_c(res):
    fs.apply(7)
    fig, axes = plt.subplots(2, 4, figsize=(fs.TEXT_WIDTH_IN * 1.5, 4.0), sharey=True)
    for ax, pop in zip(axes[0], POPS):
        c = res[pop]["C"]["curve"]
        u = np.array(c["u_m"]) / 1e3
        ax.fill_between(u, *c["band"], color="0.6", alpha=0.4, lw=0)
        ax.plot(u, c["data"], color="k", lw=fs.LW, label="data")
        ax.plot(np.array(c["model_u_m"]) / 1e3, c["model"], color=POP_COLOR[pop], ls="--", lw=fs.LW, label="MC model")
        ax.set_xscale("log")
        ax.set_title(f"{pop}: pooled C(u)")
        ax.axhline(0, color=fs.GUIDE, lw=0.4)
        ax.legend(frameon=False, fontsize=5.5)
    for ax, pop in zip(axes[1], POPS):
        for (key, c), g in zip(res[pop]["C"]["cohort"].items(), ("#BDBDBD", "#8C8C8C", "#525252")):
            u = np.array(c["u_m"]) / 1e3
            ax.plot(u, c["data"], color=g, lw=fs.LW)
            ax.plot(u, c["model_mc"], color=POP_COLOR[pop], ls="--", lw=fs.LW)
        ax.set_xscale("log")
        ax.set_xlabel("u (km)")
        ax.set_title(f"{pop}: cohort C(u), L 20-160 km")
        ax.axhline(0, color=fs.GUIDE, lw=0.4)
    axes[0, 0].set_ylabel("C(u)")
    axes[1, 0].set_ylabel("C(u), grey data, dashed MC")
    fig.tight_layout()
    fig.savefig(OUT / "C.pdf")
    plt.close(fig)


def main():
    fits = json.loads(mc.FITS.read_text())
    tbj = json.loads(mc.TURNBACKS.read_text())
    res = {}
    for pop in POPS:
        model = json.loads((OUT / f"{pop}.json").read_text())
        data = json.loads((DEC / MODE[pop] / pop / "decomposition.json").read_text())
        res[pop] = {"alpha": alpha_compare(model, data), "turnbacks": turnback_compare(model, tbj, pop), "C": c_compare(model, pop, fits),
                    "n_pieces": model["n_pieces"], "T_mean_s": model["T_mean_s"], "route_params": model["route_params"], "clock": model["clock"],
                    "seconds_sim": model["seconds_sim"]}
    (OUT / "compare.json").write_text(json.dumps(res))
    fig_alpha(res)
    fig_turnbacks(res)
    fig_c(res)
    for pop in POPS:
        a = res[pop]["alpha"]
        print(pop, {o: (round(a[o]["max_abs_diff"], 3), a[o]["lag_of_max"], len(a[o]["lags_above_tol"])) for o in OBJ},
              "H flight", round(a["H"]["flight"]["model"], 3), round(a["H"]["flight"]["data"], 3),
              "tb all", round(res[pop]["turnbacks"]["all"]["rate_model"], 2), round(res[pop]["turnbacks"]["all"]["rate_data"], 2))
    print(OUT / "compare.json")


if __name__ == "__main__":
    main()
