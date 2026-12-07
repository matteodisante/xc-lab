"""The model by population: the direction memory C(u) of A or G with the clocks of A or G.

With the route independent of the clock, X(t) = R(S(t)) has MSD_X(tau) = E[M_R(Delta S(tau))], M_R(s) = 2 int_0^s (s - u) C(u) du
(model/autocorr.msd_from_c) and Delta S(tau) = S(t + tau) - S(t) the increments of the clocks.

Part `semi`. In the range of the data, each stretch of a population keeps its own clock (its 1 s speeds, no concatenation): its model MSD at
the lag tau is the mean over its origins of M_R(Delta S(tau)), for the two tables M_R of C_A and of C_G (the point estimates of memory.py,
log-linear in u between the lags of C up to its last lag with the 90% band above 0, then the exponential fit, as model/asymptotic.py). These
sums replace those of the data in the chained MSD* and alpha* of alpha.py, on the same stretches and the same draws. The bands hold the
sampling of the clocks, not the uncertainty of C. Gives, for the clocks of A and of G, alpha* with C_A and with C_G, the gap of the model
G - A (C_G with the clocks of G against C_A with the clocks of A), and the two swaps: C_G with the clocks of A against C_A with the clocks
of A (the route), C_A with the clocks of G against C_A with the clocks of A (the clock); each as a share of the measured gap.

Part `far`. alpha*(tau) of the model far beyond the flights as in model/asymptotic.py (clocks of the stretches that cover CLOCK_MIN_S, in random
order and end to end, N_PATHS paths, exponential tail), for A with C_A and G with C_G, and for the exponential tail with l at the ends of
the 90% interval (the envelope of memory.py). The band of a curve is the 90% interval of the bootstrap over the paths.

    common/memguard.sh 2 uv run python -m analyses.motion.group.model --part semi
    common/memguard.sh 2 uv run python -m analyses.motion.group.model --part far

`--subset <prefix>` (as in load.py) restricts the stretches to the pieces whose `range` label is the prefix or under it.
"""

import argparse
import time

import numpy as np

from analyses.motion.decomposition import aggregate, sums, twoway
from analyses.motion.group import alpha as alpha_mod
from analyses.motion.group import load
from analyses.motion.group import populations as pop
from analyses.motion.model import asymptotic, autocorr, corr

H = corr.H_M
LAGS = sums.LAGS
A, G = 1, 2  # indices in pop.NAMES
CLOCK_MIN_S = corr.CLOCK_MIN_S  # s; as step 8: the clocks kept are those of the stretches that cover 1 h
N_PATHS = asymptotic.N_PATHS
CROSSOVER = 0.75  # alpha* halfway between the ballistic 1 and the diffusive 1/2; why: the lag where the model leaves the ballistic regime
TABLE_MARGIN = 1.01  # the table of M_R reaches 1% beyond the longest route; why: the 1 s speeds are float16, so the sum of a clock differs from L by a few parts in 1e4
SEED = asymptotic.SEED
ENDS = ("low", "estimate", "high")  # the tail of the far part: l at the 5% end, the estimate, the 95% end of its 90% interval


def table(mem, n):
    """The table of M_R at the steps 0..n of the population of `mem` (an entry of memory.json): C as in model/asymptotic.semi, exponential tail."""
    t = mem["tail"]
    c = np.array(mem["C"]["value"])
    kept = int((corr.KS * H <= t["last_lag_m"]).sum())
    return autocorr.msd_from_c(asymptotic.extended_c(c[:kept], "exp", t, n))


def piece_model(speed, tables):
    """Per table, the mean over the origins of M_R(S(t + tau) - S(t)) at every lag tau <= SUPPORT x T of a stretch with 1 s speeds `speed`
    (M_R linear between its steps), (tables, lags); 0 at the other lags."""
    s = np.r_[0.0, np.cumsum(speed, dtype=float)]
    out = np.zeros((len(tables), len(LAGS)))
    for j, tau in enumerate(LAGS):
        if tau > load.SUPPORT * (len(s) - 1):
            break
        k = (s[tau:] - s[:-tau]) / H
        i = k.astype(np.int64)
        assert i.max() < len(tables[0]) - 1, "the table of M_R is too short for the increments of the clock"
        f = k - i
        for m, tab in enumerate(tables):
            out[m, j] = (tab[i] + f * (tab[i + 1] - tab[i])).mean()
    return out


def model_chunk(f, population, tables):
    """The chunk as aggregate.stream reads it, with the model sums of the stretches of `population` in sum2 (stretches, tables, lags)."""
    z = np.load(f)
    pops, speeds, start, T, n = z["population"], z["clock_speed"], z["clock_start"], z["T"], z["n"]
    sum2 = np.zeros((len(T), len(tables), len(LAGS)))
    for r in np.flatnonzero(pops == population):
        sum2[r] = piece_model(speeds[start[r]:start[r] + int(T[r])], tables) * n[r]
    return {"flight_id": z["flight_id"], "n": n, "T": T, "sum2": sum2}


def semi(fl, meta, cell, pilot, counts, mem):
    t0 = time.time()
    n = int(np.ceil(TABLE_MARGIN * meta["L"][meta["population"] > 0].max() / H)) + 2
    tables = [table(mem[k], n) for k in ("A", "G")]  # C_A, C_G
    draws = np.load(load.OUT / "alpha_draws.npz")
    out = {}
    for clocks, name in ((A, "A"), (G, "G")):
        cached = {f: model_chunk(f, clocks, tables) for f in fl}
        logs, _, flights = alpha_mod.chain(fl, load.only(meta, cell, clocks), counts, len(pilot), lambda f: cached[f], n_objects=2)
        out[name] = aggregate.alpha_of(logs)  # (rows, lags, [C_A, C_G])
        print(f"clocks of {name}: {time.time() - t0:.0f} s", flush=True)
    K = min(out["A"].shape[1], out["G"].shape[1])
    a = {k: out[k][:, :K] for k in out}
    lags = LAGS[:K]
    data = {k: draws[k][:, :K] for k in "AG"}
    curves = {"model_A": a["A"][:, :, 0], "model_G": a["G"][:, :, 1],  # C_A with the clocks of A, C_G with the clocks of G
              "route_swap": a["A"][:, :, 1] - a["A"][:, :, 0],  # C_G with the clocks of A, against C_A with the clocks of A
              "clock_swap": a["G"][:, :, 0] - a["A"][:, :, 0]}  # C_A with the clocks of G, against C_A with the clocks of A
    curves["model_gap"] = curves["model_G"] - curves["model_A"]
    curves["data_gap"] = data["G"] - data["A"]
    res = {"lags": lags.tolist(), "params": {"clock": "stretches' own", "tail": "exp", "table_steps": n},
           "quote": {k: twoway.quote(v) for k, v in curves.items()},
           "alpha": {f"clocks{c}_C{m}": twoway.quote(out[c][:, :K, i]) for c in "AG" for i, m in enumerate("AG")},
           "error": {k: twoway.quote((curves[f"model_{k}"] - data[k]) / data[k]) for k in "AG"}, "at": {}}
    res["peak"] = {k: alpha_mod.peak(lags, res["quote"][k]) for k in ("data_gap", "model_gap")}
    for tau in alpha_mod.AT:
        j = alpha_mod.nearest(lags, tau)
        entry = {"lag": int(lags[j])}
        for k in ("data_gap", "model_gap", "route_swap", "clock_swap"):
            q = res["quote"][k]
            entry[k] = {"value": q["value"][j], "band": [q["band"][0][j], q["band"][1][j]]}
        for k in ("route_swap", "clock_swap", "model_gap"):
            q = twoway.quote((curves[k][:, j] / curves["data_gap"][:, j])[:, None])  # share of the measured gap
            entry[f"{k}_share"] = {"value": q["value"][0], "band": [q["band"][0][0], q["band"][1][0]]}
        res["at"][str(tau)] = entry
    res["seconds"] = time.time() - t0
    load.write("model.json", res)
    for tau, e in res["at"].items():
        print(tau, e["lag"], {k: round(e[k]["value"], 4) for k in ("data_gap", "model_gap", "route_swap", "clock_swap")},
              {k: round(e[f"{k}_share"]["value"], 2) for k in ("route_swap", "clock_swap", "model_gap")})
    print("peak", res["peak"])


def clocks_of(fl, population, inside):
    """The 1 s speeds of the stretches of `population` that last at least CLOCK_MIN_S, one float16 array each; `inside`: which stretches
    (in the order of the chunks) are in the subset."""
    out, first = [], 0
    for f in fl:
        z = np.load(f)
        pops, speeds, start, T = z["population"], z["clock_speed"], z["clock_start"], z["T"].astype(int)
        ok = (pops == population) & (T >= CLOCK_MIN_S) & inside[first:first + len(pops)]
        first += len(pops)
        out += [speeds[start[r]:start[r] + T[r]] for r in np.flatnonzero(ok)]
    return out


def tail_variants(mem):
    """The exponential tails of a population in the order of ENDS: l at the low end, the estimate and the high end of its 90% interval,
    each with its own intercept."""
    e = mem["tail"]["exp"]
    low, high = e["envelope"]
    return [dict(mem["tail"], exp={"ell_m": {"value": x["ell_m"]}, "intercept": x["intercept"]})
            for x in (low, {"ell_m": e["ell_m"]["value"], "intercept": e["intercept"]}, high)]


def crossover(lags, alpha, level=CROSSOVER):
    """The lag, linear in log lag, where alpha first falls below `level`, or None."""
    alpha = np.asarray(alpha, float)
    below = np.flatnonzero(alpha < level)
    if not len(below) or below[0] == 0:
        return None
    i = below[0]
    x = np.log(lags[i - 1]) + (alpha[i - 1] - level) / (alpha[i - 1] - alpha[i]) * (np.log(lags[i]) - np.log(lags[i - 1]))
    return float(np.exp(x))


def far(fl, mem, inside):
    t0 = time.time()
    res = {"lags": asymptotic.LAGS.tolist(), "params": {"n_paths": N_PATHS, "clock_min_s": CLOCK_MIN_S, "t_syn_s": asymptotic.T_SYN_S, "crossover": CROSSOVER,
                                                       "seed": SEED}, "population": {}}
    for index, name in ((A, "A"), (G, "G")):
        clocks = clocks_of(fl, index, inside)
        v = asymptotic.mean_speed_of(clocks)
        n = int(asymptotic.TABLE_FACTOR * asymptotic.TAU_MAX_S * v / H)
        tails = tail_variants(mem[name])
        tables = np.array([autocorr.msd_from_c(asymptotic.extended_c(np.array(mem[name]["C"]["value"])[:int((corr.KS * H <= mem[name]["tail"]["last_lag_m"]).sum())], "exp", t, n))
                           for t in tails])
        msd = asymptotic.clock_expectation(tables, clocks, N_PATHS, SEED)
        entry = {"clocks": len(clocks), "clock_seconds": int(sum(len(c) for c in clocks)), "mean_speed": v, "table_steps": n,
                 "ell_m": [t["exp"]["ell_m"]["value"] for t in tails], "curves": {}}
        for m, end in enumerate(ENDS):
            rows = asymptotic.alpha_paths(msd[:, m])
            entry["curves"][end] = {"alpha": asymptotic.quote_paths(rows), "at": asymptotic.at(rows), "crossover_s": crossover(asymptotic.LAGS, rows[0])}
        res["population"][name] = entry
        print(name, len(clocks), "clocks,", entry["clock_seconds"], "s, mean speed", round(v, 2), f"{time.time() - t0:.0f} s", flush=True)
    res["seconds"] = time.time() - t0
    load.write("far.json", res)
    for name, e in res["population"].items():
        c = e["curves"]["estimate"]
        print(name, "ell", [round(x) for x in e["ell_m"]], "crossover", {k: v["crossover_s"] for k, v in e["curves"].items()},
              {k: round(v["value"], 3) for k, v in c["at"].items()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=("semi", "far"), required=True)
    p.add_argument("--sample", action="store_true", help="the trial cache and out/sample")
    p.add_argument("--subset", help="the stretches of the pieces whose range label is this prefix or under it (read in load.py)")
    args = p.parse_args()
    fl = load.files()
    mem = load.read("memory.json")["population"]
    meta = load.read_meta(fl)
    if args.part == "far":
        far(fl, mem, meta["inside"])
        return
    cell, pilot, _, counts = load.cells(meta)
    semi(fl, meta, cell, pilot, counts, mem)


if __name__ == "__main__":
    main()
