"""The ablation ladder against the facts (round 2): out/mc_v3/<pop>_<M>.json of kinetic_mc.py --v3 -> out/mc_v3/ladder.json, ladder.pdf, alpha.pdf.

Models: M0 straight line at the mean speed (alpha* = 1, H = 1, C = 1, no turn-backs; not simulated), M1 straight route at the two-speed clock, M2 + detours,
M3 + course wander, M4 + turn-backs (full), M4_b0 (full, b = 0), M5 = M4 with p(L_F)
(alps and pyrenees; for plain and hill p = 0 in M4 and M5 is an alias of M4). Facts, each a yes/no, with the max deviation:
  F1  alpha*_flight at 60-600 s: every lag within tol = max(0.01, half-width of the data band)
  F2  H of the flight on the data window (window.lags): |H model - H data| <= max(0.01, half band of the data H)
  F3  alpha*_flight at lags >= 3600 s: every common lag within tol; also model_below_half, data_below_half, agree_below_half (the mountains: data below 1/2)
  F4  cohort C(u) of the classes 5-10 ... 160-320 km (those of fits_v3.json with data): rms of model - data over all their points <= 0.05, and the lobe
      value (minimum of C over the classes 80-160 and 160-320 km) within 0.05 of the data's (the sign alone let a model at -0.009 pass a lobe at -0.12)
  F5  turn-back rate per 100 km of coarse route (all K): within 20% of the data
  F6  median u / L of the turn-backs for K = 2 and 3: both within 0.05 of the data
  F7  pooled C(u) at 1, 10, 29, 63 km: all within 0.05 of model/out/<mode>/<pop>/autocorr.json
    common/memguard.sh 2 uv run python -m analyses.motion.unified.compare_ladder
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from analyses.motion import figstyle as fs
from analyses.motion.decomposition import aggregate as ag
from analyses.motion.unified import kinetic_mc as mc

HERE = Path(__file__).parent
OUT = mc.OUT3
DEC = HERE.parent / "decomposition" / "out"
MODEL_OUT = HERE.parent / "model" / "out"
MODE = {"alps": "mountain", "pyrenees": "mountain", "plain": "lowland", "hill": "lowland"}
POPS = mc.POPS
MODELS = ("M0", "M1", "M2", "M3", "M4", "M4_b0", "M5")
ALIAS_OF_M4 = ("plain", "hill")  # M5 = M4 there: p = 0, so p(L_F) changes nothing
FACTS = ("F1", "F2", "F3", "F4", "F5", "F6", "F7")
FACT_LABEL = {"F1": "alpha* 60-600 s", "F2": "H flight", "F3": "alpha* >= 3600 s", "F4": "cohort C, lobe", "F5": "turn-back rate", "F6": "median u/L", "F7": "pooled C"}
TOL_MIN = 0.01
C_TOL = 0.05
RATE_TOL = 0.20
U_TOL = 0.05
COLOR = {"M1": "#56B4E9", "M2": "#009E73", "M3": "#CC79A7", "M4": "#D55E00", "M4_b0": "#E69F00", "M5": "#0072B2"}


def load_model(pop, m):
    if m == "M5" and pop in ALIAS_OF_M4:
        m = "M4"
    return json.loads((OUT / f"{pop}_{m}.json").read_text())


def data_alpha(data, lags):
    """Data alpha* of the flight at the common lags: values, half band."""
    ld = np.array(data["chain"]["lags"])
    i = np.array([int(np.flatnonzero(ld == l)[0]) for l in lags])
    v = np.array(data["chain"]["alpha"]["flight"]["value"])[i]
    b = np.array(data["chain"]["alpha"]["flight"]["band"])[:, i]
    return v, np.maximum(TOL_MIN, 0.5 * (b[1] - b[0]))


def model_alpha(r, data):
    """(common lags, model alpha*_flight at them), M0: 1."""
    ld = np.array(data["chain"]["lags"])
    if r is None:
        return ld, np.ones(len(ld))
    lm = np.array(r["chain"]["lags"])
    common = np.intersect1d(lm, ld)
    return common, np.array(r["chain"]["alpha"]["flight"]["value"])[np.isin(lm, common)]


def f_alpha(r, data, lo, hi):
    lags, a = model_alpha(r, data)
    sel = (lags >= lo) & (lags <= hi)
    if not sel.any():
        return {"pass": False, "model": None, "data": None, "dev": None, "note": "no common lag"}
    lg = lags[sel]
    d, tol = data_alpha(data, lg)
    diff = a[sel] - d
    return {"model": float(a[sel].mean()), "data": float(d.mean()), "dev": float(np.abs(diff).max()), "tol_at_max": float(tol[np.argmax(np.abs(diff))]),
            "lag_of_max": int(lg[np.argmax(np.abs(diff))]), "lags": [int(lg[0]), int(lg[-1])], "pass": bool(np.all(np.abs(diff) <= tol)),
            "model_min": float(a[sel].min()), "data_min": float(d.min()), "model_below_half": bool(a[sel].min() < 0.5), "data_below_half": bool(d.min() < 0.5),
            "agree_below_half": bool((a[sel].min() < 0.5) == (d.min() < 0.5)),
            "model_curve": a[sel].tolist(), "data_curve": d.tolist(), "lags_list": lg.tolist()}


def f_h(r, data):
    win = np.array(data["window"]["lags"])
    hd = data["window"]["H"]["flight"]
    tol = max(TOL_MIN, 0.5 * (hd["band"][1] - hd["band"][0]))
    if r is None:
        hm = 1.0
    else:
        lm = np.array(r["chain"]["lags"])
        k = np.flatnonzero(np.isin(lm, win))
        hm = 0.5 * float(ag.fit_weights(lm[k], np.ones(len(k), bool)) @ np.array(r["chain"]["log10_msd"]["flight"])[k])
    return {"model": float(hm), "data": hd["value"], "dev": float(hm - hd["value"]), "tol": tol, "pass": bool(abs(hm - hd["value"]) <= tol)}


def f_cohort(r, classes):
    """classes: fits_v3 route.populations.<pop>.classes (C_data, u_m)."""
    dev, lo_d, lo_m, n = [], [], [], 0
    for key, c in classes.items():
        cd = np.array(c["C_data"])
        if r is None:
            cm = np.ones(len(cd))
        else:
            m = r["C_cohort"].get(key)
            if m is None or len(m["C"]) != len(cd):
                continue
            cm = np.array(m["C"])
        dev.append(cm - cd)
        if key in ("80-160", "160-320"):
            lo_d.append(cd.min()), lo_m.append(cm.min())
    if not dev:
        return {"pass": False, "model": None, "data": None, "dev": None, "note": "no class"}
    rms = float(np.sqrt(np.mean(np.concatenate(dev) ** 2)))
    lobe_d = bool(min(lo_d) < 0) if lo_d else None
    lobe_m = bool(min(lo_m) < 0) if lo_m else None
    min_m, min_d = (float(min(x)) if x else None for x in (lo_m, lo_d))
    lobe_ok = min_m is None and min_d is None or (min_m is not None and min_d is not None and abs(min_m - min_d) <= C_TOL)
    return {"model": rms, "data": 0.0, "dev": rms, "rms": rms, "min_C_model": min_m, "min_C_data": min_d, "lobe_dev": None if min_m is None or min_d is None else min_m - min_d,
            "lobe_model": lobe_m, "lobe_data": lobe_d, "classes": len(dev), "pass": bool(rms <= C_TOL and lobe_ok)}


def f_rate(r, tbj, pop):
    d = tbj["rate"][f"{pop}/all"]
    m = 0.0 if r is None else r["turnbacks"]["all"]["per_100km"]
    return {"model": float(m), "data": d["per_100km"], "data_band": d["band90"], "dev": float(m - d["per_100km"]), "ratio": float(m / d["per_100km"]),
            "pass": bool(abs(m - d["per_100km"]) <= RATE_TOL * d["per_100km"])}


def f_median_u(r, tbj, pop):
    out, ok = {}, True
    for k in ("2", "3"):
        d = tbj["position"].get(f"{pop}/{k}", {}).get("median")
        m = None if r is None else (r["turnbacks"].get(k) or {}).get("median_u")
        out[f"K{k}"] = {"model": m, "data": d, "dev": None if m is None or d is None else float(m - d)}
        ok &= m is not None and d is not None and abs(m - d) <= U_TOL
    devs = [v["dev"] for v in out.values() if v["dev"] is not None]
    return {"model": out["K3"]["model"], "data": out["K3"]["data"], "dev": float(max(np.abs(devs))) if devs else None, "by_K": out, "pass": bool(ok)}


def f_pooled(r, pop):
    ref = json.loads((MODEL_OUT / MODE[pop] / pop / "autocorr.json").read_text())["route"]
    ur, cd = np.array(ref["u_m"]), np.array(ref["C"]["route"]["value"])
    rows = []
    for q in mc.POOLED_KM:
        k = int(np.argmin(np.abs(np.log(ur / (q * 1e3)))))
        if r is None:
            m = 1.0
        else:
            um, cm = np.array(r["C_pooled"]["u_m"]), np.array(r["C_pooled"]["value"])
            j = int(np.argmin(np.abs(np.log(um / ur[k]))))
            m = float(cm[j]) if abs(um[j] - ur[k]) < 1 else None
        rows.append({"km": q, "u_m": float(ur[k]), "model": m, "data": float(cd[k])})
    devs = [abs(x["model"] - x["data"]) for x in rows if x["model"] is not None]
    return {"model": rows[1]["model"], "data": rows[1]["data"], "dev": float(max(devs)) if devs else None, "at": rows,
            "pass": bool(len(devs) == len(rows) and max(devs) <= C_TOL)}


def ladder(pop, tbj, fits):
    data = json.loads((DEC / MODE[pop] / pop / "decomposition.json").read_text())
    classes = fits["route"]["populations"][pop]["classes"]
    out = {}
    for m in MODELS:
        r = None if m == "M0" else load_model(pop, m)
        out[m] = {"F1": f_alpha(r, data, 60, 600), "F2": f_h(r, data), "F3": f_alpha(r, data, 3600, 1e9), "F4": f_cohort(r, classes),
                  "F5": f_rate(r, tbj, pop), "F6": f_median_u(r, tbj, pop), "F7": f_pooled(r, pop)}
        if m == "M5" and pop in ALIAS_OF_M4:
            out[m]["alias"] = "alias of M4: p = 0"
    return out, data


def fig_ladder(res):
    fs.apply(7)
    fig, axes = plt.subplots(1, 4, figsize=(fs.TEXT_WIDTH_IN * 1.5, 2.6), sharey=True)
    for ax, pop in zip(axes, POPS):
        for i, f in enumerate(FACTS):
            for j, m in enumerate(MODELS):
                ok = res[pop][m][f]["pass"]
                ax.add_patch(Rectangle((j, len(FACTS) - 1 - i), 0.92, 0.92, color="#2ca02c" if ok else "#BDBDBD"))
        ax.set_xlim(0, len(MODELS))
        ax.set_ylim(0, len(FACTS))
        ax.set_xticks(np.arange(len(MODELS)) + 0.46, MODELS, rotation=60)
        ax.set_title(pop)
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_yticks(np.arange(len(FACTS)) + 0.46, [f"{f} {FACT_LABEL[f]}" for f in reversed(FACTS)])
    fig.tight_layout()
    fig.savefig(OUT / "ladder.pdf")
    plt.close(fig)


def fig_alpha(data_by_pop):
    fs.apply(7)
    fig, axes = plt.subplots(2, 2, figsize=(fs.TEXT_WIDTH_IN, 4.6), sharex=True, sharey=True)
    for ax, pop in zip(axes.ravel(), POPS):
        d = data_by_pop[pop]
        lag = np.array(d["chain"]["lags"])
        ax.fill_between(lag, *d["chain"]["alpha"]["flight"]["band"], color="k", alpha=0.2, lw=0)
        ax.plot(lag, d["chain"]["alpha"]["flight"]["value"], color="k", lw=fs.LW, label="data")
        for m in ("M1", "M2", "M3", "M4", "M5"):
            if m == "M5" and pop in ALIAS_OF_M4:
                continue
            r = load_model(pop, m)
            ax.plot(r["chain"]["lags"], r["chain"]["alpha"]["flight"]["value"], color=COLOR[m], lw=fs.LW, ls="--", label=m)
        ax.axvline(60, color=fs.GUIDE, lw=0.5)
        ax.axhline(0.5, color=fs.GUIDE, lw=0.5)
        ax.set_xscale("log")
        ax.set_title(pop)
        ax.set_ylim(0.2, 1.05)
    for ax in axes[1]:
        ax.set_xlabel(r"$\tau$ (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\alpha^*_{flight}(\tau)$")
    axes[0, 0].legend(frameon=False, fontsize=5.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "alpha.pdf")
    plt.close(fig)


def main():
    tbj = json.loads(mc.TURNBACKS.read_text())
    fits = json.loads(mc.FITS3.read_text())
    res, data = {}, {}
    for pop in POPS:
        res[pop], data[pop] = ladder(pop, tbj, fits)
    summary = {pop: {m: {"F1_max_dev": res[pop][m]["F1"]["dev"], "F3_max_dev": res[pop][m]["F3"]["dev"], "passes": [f for f in FACTS if res[pop][m][f]["pass"]], **({"alias": res[pop][m]["alias"]} if "alias" in res[pop][m] else {})}
                     for m in MODELS} for pop in POPS}
    (OUT / "ladder.json").write_text(json.dumps({"tolerances": {"alpha": f"max({TOL_MIN}, half data band)", "cohort_rms": C_TOL, "rate": RATE_TOL, "median_u": U_TOL,
                                                                 "pooled_C": C_TOL}, "summary": summary, "facts": res}))
    fig_ladder(res)
    fig_alpha(data)
    for pop in POPS:
        for m in MODELS:
            s = summary[pop][m]
            print(pop, m, "F1 dev", None if s["F1_max_dev"] is None else round(s["F1_max_dev"], 3), "F3 dev", None if s["F3_max_dev"] is None else round(s["F3_max_dev"], 3),
                  "pass", ",".join(s["passes"]))
    print(OUT / "ladder.json")


if __name__ == "__main__":
    main()
