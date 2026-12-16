"""Round 4 of the minimal walk: simplify K2 and test the honesty of the calibration.

All rungs keep K2's way home (turn rule with u_h, straight home, loiter; `minimal_r3`). K3 = K2 with phi0 uniform (no beta), EXPONENTIAL glide and break durations with the means of the measured
quantile tables, and one lambda per terrain (no lambda_ret); (kappa, l_d, lambda) calibrated as in K2 on C(1 km), C(10 km) and the detected ground turn-back rate of the open flights, no home.
K3s = K3 calibrated on SHORT range only: C(1 km), C(3 km), rate; C(10 km) and C(20 km) are then predictions. K3s-noW = K3s without the wind drift (ground speeds), recalibrated the same way.
Data C(20 km): interpolation of the curve C_u.<code>.data_g (u_m, C) of icrw_open.json.

    MOTION_POPULATION=relief80 common/memguard.sh 8 .venv/bin/python -m analyses.motion.model.minimal.minimal_r4 --stage calibrate --workers 7
"""

import argparse
import json
import os
import resource
import sys
import time
from multiprocessing import get_context

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
from scipy import optimize

from analyses.motion.model import ladder as ld
from analyses.motion.model.minimal import minimal as mm
from analyses.motion.model.minimal import minimal_k as mk
from analyses.motion.model.minimal import minimal_r3 as m3

G = mm.G
TERR = mm.TERR
SEED0 = mm.SEED0
KMS = (1.0, 3.0, 10.0, 20.0)
mk.KM = KMS  # mk.heading_cs then returns C at these distances
# calibration rungs (no home): K3 / K3s with the wind drift, K3sW without; exponential clock (rung names start with K3)
mk.K_RUNGS.update({"K3-cal": (1, 0, 1, 0, 0, "K3"), "K3s-cal": (1, 0, 1, 0, 0, "K3s"), "K3sW-cal": (0, 0, 1, 0, 0, "K3sW")})
FAMILIES4 = {"K3": ("K3-cal", (0, 2)), "K3s": ("K3s-cal", (0, 1)), "K3sW": ("K3sW-cal", (0, 1))}  # family: (rung, indices of KMS used as targets besides the rate)
TOL = mk.TOL


def data_c():
    """{code: {km: C}} of the data (open flights, ground) at KMS: 1, 3, 10 from at_km, 20 by interpolation of the curve."""
    z = json.loads(mm.ICRW_OPEN.read_text())["C_u"]
    out = {}
    for c in TERR:
        d = z[c]["data_g"]
        out[c] = {str(k): float(np.interp(k * 1e3, d["u_m"], np.array(d["C"], float))) for k in KMS}
        out[c].update({str(k): float(d["at_km"][str(int(k))]) for k in (1.0, 3.0, 10.0)})
    return out


def stage_calibrate(workers):
    cache, pop = m3.setup()
    t0 = time.time()
    sub = ld.subsample(pop, mm.FRAC_CAL, seed=SEED0 + 2)
    G["cal_idx"] = {code: sub[pop["ti"][sub] == t] for t, code in enumerate(TERR)}
    tg = mm.data_targets()
    dc = data_c()
    f = cache / "calibration_r4.json"
    res = json.loads(f.read_text()) if f.exists() else {"families": {}}
    res.update({"data_C": dc, "rate_data": {c: tg[c]["rate"] for c in TERR}, "clock_means_s": {c: {"glide": v[0], "break": v[1]} for c, v in G["clock_means"].items()},
                "source": f"{mm.ICRW_OPEN} C_u.<code>.data_g (at_km 1, 3, 10; u_m, C interpolated at 20 km), terrains.<code>.rates.ground.data.value"})
    mk.kmc2(1, 100.0, 10.0, 2.0, 3.0, 1.0, 0.01, np.nan, G["clock"]["LL"][0], G["clock"]["LL"][1], -1.0, 1.0, 1.0, 0.0, False)

    def resid(c, r, code, use):
        return [(c[i] - dc[code][str(KMS[i])]) / TOL["C"] for i in use] + [(np.log(max(r, 1e-9)) - np.log(tg[code]["rate"])) / TOL["rate"]]

    with get_context("fork").Pool(workers) as pool:
        for fam, (rung, use) in FAMILIES4.items():
            if fam in res["families"]:
                continue
            res["families"][fam] = {"rung": rung, "targets_km": [KMS[i] for i in use], "terrains": {}}
            for code in TERR:
                rate0 = tg[code]["rate"] / 100.0
                grid = []
                for kap in (2.0, 5.0, 12.0):
                    for ldk in (0.5, 2.0, 6.0):
                        for lam in rate0 * np.array([1.0, 3.0]):
                            c, r, no, nf = mk.cal_eval(pool, code, kap, ldk, lam, rung)
                            grid.append({"kappa": kap, "ld": ldk, "lam": float(lam), "C": c, "rate": r, "open": no})
                ok = [g for g in grid if all(np.isfinite(g["C"][i]) for i in use) and np.isfinite(g["rate"])]
                best = min(ok, key=lambda g: sum(v * v for v in resid(g["C"], g["rate"], code, use)))
                x0 = np.log([best["kappa"], best["ld"], best["lam"]])

                def fun(p):
                    k_, l_, la_ = np.exp(p)
                    c, r, _, _ = mk.cal_eval(pool, code, k_, l_, la_, rung)
                    return resid([v if np.isfinite(v) else 0.0 for v in c], r if np.isfinite(r) else 1e-9, code, use)

                sol = optimize.least_squares(fun, x0, bounds=(np.log([0.05, 0.05, 1e-6]), np.log([200.0, 500.0, 1.0])), diff_step=0.05, max_nfev=15)
                kap, ldk, lam = (float(v) for v in np.exp(sol.x))
                c, r, no, nf = mk.cal_eval(pool, code, kap, ldk, lam, rung)
                res["families"][fam]["terrains"][code] = {"kappa": kap, "ld": ldk, "lam": lam, "C_sim": {str(k): v for k, v in zip(KMS, c)}, "rate_sim": r, "open_flights": no, "flights": nf,
                                                          "nfev": int(sol.nfev), "grid": grid}
                print(fam, code, f"kappa {kap:.2f} l_d {ldk:.2f} km lambda {lam:.5f}/km  C(1/3/10/20) " + "/".join(f"{v:.3f}" for v in c) + " (data " + "/".join(f"{dc[code][str(k)]:.3f}" for k in KMS)
                      + f")  rate {r:.2f} (data {tg[code]['rate']:.2f})  {time.time() - t0:.0f} s", flush=True)
                f.write_text(json.dumps(res, indent=1))


def stage_analysis():
    m3.stage_analysis()
    res = json.loads((mm.OUT / "minimal.json").read_text())
    cache = mm.cache_dir()
    cal = json.loads((cache / "calibration_r4.json").read_text())
    res["round4"] = {"calibration": {fam: {"rung": v["rung"], "targets_km": v["targets_km"], "terrains": {c: {k: x for k, x in t.items() if k != "grid"} for c, t in v["terrains"].items()}}
                                     for fam, v in cal["families"].items()}, "data_C": cal["data_C"], "rate_data": cal["rate_data"], "clock_means_s": cal["clock_means_s"], "k3_vs_k2": {}}
    for cell, c3 in res["rungs"]["K3"]["cells"].items():
        c2 = res["rungs"]["K2"]["cells"][cell]
        a2 = dict(zip(c2["lags"], c2["alpha"]))
        d = [abs(v - a2[t]) for t, v in zip(c3["lags"], c3["alpha"]) if t in a2 and v is not None and a2[t] is not None and t >= mm.TAU_MIN and t <= mm.LAG_HI]
        res["round4"]["k3_vs_k2"][cell] = float(max(d))
    (mm.OUT / "minimal.json").write_text(json.dumps(res, indent=1))


def stage_figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from common import palette as pal

    res = json.loads((mm.OUT / "minimal.json").read_text())
    tcol = (pal.TERRAIN["lowland"], pal.TERRAIN["low"], pal.TERRAIN["high"])
    style = {"K2": ("0.5", "--", "K2"), "K3": ("#b0303a", "-", "K3 (simplified)"), "K3s": ("#1f5fa8", "-", "K3s (short-range calibration)")}
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True, sharey=True)
    for j, c in enumerate(TERR):
        for i, w in enumerate(("all", "open")):
            ax = axs[i, j]
            d = res["data"][f"{c}/{w}"]
            ax.fill_between(d["lags"], d["lo"], d["hi"], color=tcol[j], alpha=0.35, lw=0)
            ax.plot(d["lags"], d["alpha"], color=tcol[j], lw=2.2, label="data (90% band)")
            for r, (col, ls, lab) in style.items():
                cell = res["rungs"][r]["cells"][f"{c}/{w}"]
                ax.plot(cell["lags"], [np.nan if v is None else v for v in cell["alpha"]], color=col, ls=ls, lw=1.6, label=lab)
            ax.axvline(mm.TAU_MIN, color="0.75", lw=0.8, ls=":")
            ax.set_xscale("log")
            ax.set_ylim(0.0, 1.05)
            ax.grid(alpha=0.25)
            if i == 0:
                ax.set_title(mm.TERR_LONG[c])
            if i == 1:
                ax.set_xlabel(r"$\tau$ (s)")
            if j == 0:
                ax.set_ylabel(r"$\alpha^*$ " + ("all flights" if w == "all" else "open flights"))
    axs[0, 0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(mm.OUT / f"minimal_alpha_r4.{ext}", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("calibrate", "sim", "analysis", "figure"))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    if a.stage == "calibrate":
        stage_calibrate(a.workers)
    elif a.stage == "sim":
        m3.stage_sim(a.workers, list(m3.RUNGS4))
    elif a.stage == "analysis":
        stage_analysis()
    else:
        stage_figure()
    print(f"{a.stage} done, {time.time() - t0:.0f} s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f} MB", flush=True)


if __name__ == "__main__":
    sys.exit(main())
