"""The macros of the section "Memory and long lags" of the note, from out/full/autocorr.json, out/full/asymptotic.json and the data
alpha*(tau) of decomposition.json: story/generated/memory_macros.tex (one \\newcommand per number, names of letters only, prefix me).

    uv run python -m analyses.motion.model.macros [--out DIR]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from analyses.motion.decomposition.macros import count, est, num, percent, signed
from analyses.motion.model import corr

HERE = Path(__file__).parent
GENERATED = HERE.parent / "story" / "generated"
DECOMPOSITION = HERE.parent / "decomposition" / "out" / "full" / "decomposition.json"
FORM = {"exp": "Exp", "power": "Power", "none": "None"}
C_AT = {"HundredM": 100, "OneKm": 1000, "TenKm": 10_000, "FortySixKm": 46_000, "HundredKm": 100_000}  # m; the lags of C(u) the note reads
LONG = {"TenThousand": 1e4, "HundredThousand": 1e5, "Million": 1e6}  # s; the lags beyond the flights
ERROR_AT = {"Thousand": 1e3, "FiveThousand": 5e3, "ElevenThousand": 1.1e4, "TwentySixThousand": 2.6e4}  # s; the data lags nearest to these
VELOCITY = {"flight": "Flight", "route_clock": "RouteClock", "route": "Route", "clock": "Clock"}


def km(x):
    """Metres as km to one decimal."""
    return num(x / 1e3, 1)


def nearest(grid, x):
    """Index of the point of grid nearest to x on a log scale."""
    return int(np.argmin(np.abs(np.log(np.asarray(grid, float)) - np.log(x))))


def alpha_at(lags, alpha, tau):
    """alpha* at the lag tau, linear in log tau between the lags."""
    return float(np.interp(np.log(tau), np.log(lags), alpha))


def route_macros(m, a):
    r, t = a["route"], a["route"]["tail"]
    u = np.array(r["u_m"])
    for name, lag in C_AT.items():
        j = nearest(u, lag)
        m[f"U{name}"] = km(u[j])
        q = r["C"]["route"]
        est(m, f"CRoute{name}", q["value"][j], (q["band"][0][j], q["band"][1][j]))
        if name in ("HundredM", "OneKm"):
            q = r["C"]["path"]
            est(m, f"CPath{name}", q["value"][j], (q["band"][0][j], q["band"][1][j]))
    m.update(TailFirstKm=km(t["first_lag_m"]), TailLastKm=km(t["last_lag_m"]), LastPositiveKm=km(t["last_lag_m"]), TailLags=count(t["lags"]),
             LastSupportedKm=km(t["last_supported_m"]), TailStart=f"{a['params']['tail_start']:g}", NBoot=count(a["params"]["n_boot"]),
             StepM=f"{a['params']['h_m']:g}", Support=f"{a['params']['support']:g}", MinFlights=count(a["params"]["min_flights"]),
             ExpBetterShare=percent(t["exp_better_share"]))
    est(m, "RmsExp", t["exp"]["rms"]["value"], t["exp"]["rms"]["band"])
    est(m, "RmsPower", t["power"]["rms"]["value"], t["power"]["rms"]["band"])
    est(m, "EllFit", t["exp"]["ell_m"]["value"], t["exp"]["ell_m"]["band"], km)
    est(m, "Beta", t["power"]["beta"]["value"], t["power"]["beta"]["band"])
    est(m, "EllPositive", r["ell_to_last_positive_m"]["value"], r["ell_to_last_positive_m"]["band"], km)
    est(m, "EllLobe", r["ell_integral_m"]["value"], r["ell_integral_m"]["band"], km)
    c = r["msd_check"]
    s, diff = np.array(c["s_m"]), np.array(c["alpha_predicted"]["value"]) - np.array(c["alpha_measured"]["value"])
    m.update(CheckLobeGap=num(np.abs(diff).max()), CheckLobeGapAtKm=km(s[int(np.argmax(np.abs(diff)))]),
             CheckScaleLoM=count(s[0]), CheckScaleHiKm=km(s[-1]))
    for name, v in a["velocity"].items():
        f, tag = v["features"], VELOCITY[name]
        m[f"Vel{tag}EFold"] = count(round(f["e_fold"]))
        m[f"Vel{tag}Zero"] = count(round(f["first_zero"]))
    lo, hi = a["velocity"]["flight"]["features"]["first_min"], a["velocity"]["flight"]["features"]["next_max"]
    m.update(SpiralMinLag=count(lo[0]), SpiralMinValue=num(lo[1]), SpiralPeriod=count(hi[0]), SpiralMaxValue=num(hi[1]))


def model_macros(m, s, sim, data):
    lags = np.array(s["lags"])
    pos = s["variants"]["positive"]["forms"]
    lobe = s["variants"]["lobe"]["forms"]["none"]
    m["CheckGap"] = num(pos["exp"]["arc_vs_measured"]["max_abs_gap"])
    m["CheckGapAtKm"] = km(pos["exp"]["arc_vs_measured"]["at"])
    d_lags, d_alpha = np.array(data["lags"]), np.array(data["alpha"]["route_clock"]["value"])
    m["DataBelowHalfLag"] = count(d_lags[int(np.flatnonzero(d_alpha < 0.5)[0])])
    for form, ftag in FORM.items():
        alpha = np.array(pos[form]["alpha"]["value"])
        for name, tau in LONG.items():
            m[f"Alpha{ftag}{name}"] = num(alpha_at(lags, alpha, tau))
        for name, tau in ERROR_AT.items():
            j = nearest(d_lags, tau)
            k = nearest(lags, d_lags[j])
            m[f"Err{ftag}{name}"] = signed(100 * (alpha[k] - d_alpha[j]) / d_alpha[j], 0) + "\\%"
            m[f"ErrLag{name}"] = count(d_lags[j])
    for form, ftag in (("exp", "Exp"), ("none", "None")):
        m[f"EllTail{ftag}"] = km(pos[form]["ell_inf_m"])
    first_nan = int(np.flatnonzero(np.isnan(lobe["alpha"]["value"]))[0])
    m.update(LobeUndefinedLag=count(lags[first_nan]), LobeUndefinedKm=km(lobe["msd_not_positive_from_m"]),
             SimGap=num(sim["max_abs_gap"]), SimGapLag=count(sim["max_gap_lag"]), NPaths=count(s["params"]["n_paths"]),
             SynSeconds=count(s["params"]["t_syn_s"]), SynDays=num(s["params"]["t_syn_s"] / 86400, 0), Clocks=count(s["params"]["clocks"]),
             ClockCoverS=count(corr.CLOCK_MIN_S), TauMax=count(s["params"]["tau_max_s"]), SimClocks=count(sim["params"]["clocks"]),
             SimClockShare=percent(sim["params"]["clocks"] / s["params"]["clocks"]))


def macros(a, asym, data):
    m = {}
    route_macros(m, a)
    model_macros(m, asym["semi"], asym["sim"], data)
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=GENERATED)
    args = p.parse_args()
    a = json.loads((HERE / "out" / "full" / "autocorr.json").read_text())
    asym = json.loads((HERE / "out" / "full" / "asymptotic.json").read_text())
    data = json.loads(DECOMPOSITION.read_text())["chain"]
    m = macros(a, asym, data)
    assert all(k.isalpha() for k in m), [k for k in m if not k.isalpha()]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "memory_macros.tex").write_text("".join(f"\\newcommand{{\\me{k}}}{{{v}}}\n" for k, v in sorted(m.items())))
    print(f"{len(m)} macros in {args.out}")


if __name__ == "__main__":
    main()
