"""The macros of the section "An intermittent correlated random walk" of the note, from the JSONs read by model_results.py:
story/generated/model_macros.tex (one \\newcommand per number, names of letters only, prefix mo).

    uv run python -m analyses.motion.model.model_macros [--out DIR]
"""

import argparse
from pathlib import Path

import numpy as np

from analyses.motion.decomposition.macros import at, count, est, num, signed
from analyses.motion.model import model_results as res

GENERATED = res.HERE.parent / "story" / "generated"
LAG_NAME = {60: "Sixty", 1000: "Thousand", 2760: "TwoSevenSixty", 5080: "FiveZeroEighty", 9350: "NineThreeFifty", 11450: "ElevenFourFifty"}
ALPHA_AT = (60, 1000, 2760, 9350)  # s; why: the bends of alpha* of step 1
SHARE_AT = (60, 1000, 5080, 11450)  # s; why: the lags where the model leaves the data in the section on memory
NAME = {"flight": "Flight", "route_clock": "RouteClock", "other_clock": "Other", "model": "Model"}
STRETCH = (("Lo", "5"), ("Hi", "95"))  # the quantiles of the stretch T' / T of the donors that the note quotes
pct = lambda x: signed(100 * x, 0) + "\\%"
pct1 = lambda x: num(100 * x, 1) + "\\%"
pct2 = lambda x: num(100 * x, 2) + "\\%"
diff3 = lambda x: signed(x, 3)


def rolled_macros(d, q, lags):
    """The macros of the route + own clock rolled (rolled_clock.json `q`, the decomposition `d`), in %, one decimal (two for the clock):
    the gap (rolled - own) / own at the lag where the factorization with the real clock is worst; the largest gap of the factorization with
    the rolled clock and its lag; the largest gap of the rolled and the own curve up to 300 s; the largest change of alpha*_clock by the roll."""
    m, cl = {}, d["clock"]
    rel = np.array(cl["product_minus_route_clock"]["value"]) / np.array(cl["route_clock"]["value"])
    j = int(np.argmax(np.abs(rel)))  # the lag of dcProductRelErrMaxLag
    est(m, "RollGapPeak", *at(q["rolled_gap"], j), pct1)
    # the roll is faithful while it keeps alpha*_clock within ROLL_CLOCK_TOL; near the piece length the circular cut changes the clock
    n = rolled_valid(q)
    prod = q["product_rolled"]
    k = int(np.argmax(np.abs(prod["value"][:n])))
    sign = np.sign(prod["value"][k])  # a magnitude: its band is flipped with it
    est(m, "RollProductMax", abs(prod["value"][k]), sorted(sign * b for b in (prod["band"][0][k], prod["band"][1][k])), pct1)
    m["RollProductMaxLag"] = count(lags[k])
    m["RollValidLag"] = count(lags[n - 1])
    m["RollShortMax"] = pct1(np.max(np.abs(np.array(q["rolled_gap"]["value"])[np.array(lags) <= 300])))
    m["RollClockDiffMax"] = pct2(np.max(np.abs(q["clock_gap"]["value"][:n])))
    return m


ROLL_CLOCK_TOL = 0.01


def rolled_valid(q):
    """The number of leading lags where the rolled clock keeps alpha*_clock within ROLL_CLOCK_TOL of the own clock."""
    bad = np.flatnonzero(np.abs(np.array(q["clock_gap"]["value"])) > ROLL_CLOCK_TOL)
    return int(bad[0]) if bad.size else len(q["clock_gap"]["value"])


def macros(r):
    m, d, o, z, lags = {}, r["d"], r["o"], r["z"], r["lags"]
    where = {t: lags.index(t) for t in LAG_NAME}
    c, don = o["counts"], o["donors"]
    m.update(Pieces=count(c["pieces"]), Flights=count(c["flights"]), CohortPieces=count(c["cohort_pieces"]), CohortSeconds=count(o["params"]["cohort_s"]),
             Draws=count(o["params"]["draws_per_piece"]), NBoot=count(o["params"]["n_boot"]), WindowStart=count(o["params"]["h_start_s"]),
             ZetaEnd=count(o["zeta_lags"][-1]), LagEnd=count(lags[-1]), LagStart=count(res.TAU_MIN_S),
             Classes=count(don["classes"]), ClassPerOctave=count(round(np.log(2) / np.log(don["class_ratio"]))), ClassMinPieces=count(don["min_class"]),
             ClassSizeMin=count(don["size_min"]), ClassSizeMax=count(don["size_max"]),
             ModelPaths=count(r["a"]["sim"]["params"]["n_paths"]), ModelClocks=count(r["a"]["sim"]["params"]["clocks"]),
             ModelSemiGap=num(r["semi_gap"], 3), SynPaths=count(z["params"]["n_paths"]), SynPieces=count(z["params"]["pieces"]),
             SynPathSeconds=count(z["params"]["path_s"]), SynBoot=count(z["params"]["n_boot"]))
    for tag, q in STRETCH:
        m[f"Stretch{tag}"] = num(don["stretch_quantiles"][q])
    for t, n in LAG_NAME.items():
        m[f"Lag{n}"] = count(t)
    for k in ("route_clock", "other_clock"):
        est(m, f"H{NAME[k]}", o["H"][k]["value"], o["H"][k]["band"])
    est(m, "HDiff", o["H_diff"]["value"], o["H_diff"]["band"], diff3)
    est(m, "HDataRouteClock", d["window"]["H"]["route_clock"]["value"], d["window"]["H"]["route_clock"]["band"])
    diff, j0 = o["alpha_diff"], lags.index(res.TAU_MIN_S)
    value, lo, hi = (np.array(x) for x in (diff["value"], *diff["band"]))
    j = j0 + int(np.argmax(np.abs(value[j0:])))
    sign = np.sign(value[j])  # the largest gap as a magnitude: its band is flipped with it
    est(m, "MaxDiff", abs(value[j]), sorted(sign * b for b in (lo[j], hi[j])), lambda x: num(x, 3))
    m["MaxDiffLag"], m["MaxDiffSide"] = count(lags[j]), "below" if sign < 0 else "above"
    outside = (lo[j0:] > 0) | (hi[j0:] < 0)
    m.update(DiffOutside=count(outside.sum()), DiffLags=count(len(outside)), DiffMeanAbs=num(np.abs(value[j0:]).mean(), 3))
    for k, n in NAME.items():
        for t in ALPHA_AT:
            est(m, f"Alpha{n}{LAG_NAME[t]}", *at(r["alpha"][k], where[t]))
    for ref, n in (("flight", "Flight"), ("route_clock", "RouteClock")):
        for t in SHARE_AT:
            est(m, f"Err{n}{LAG_NAME[t]}", *at(r["share"][ref], where[t]), pct)
        s = np.array(r["share"][ref]["value"])[j0:]
        k = int(np.argmax(np.abs(s)))
        m[f"Err{n}Max"], m[f"Err{n}MaxLag"] = pct(s[k]), count(lags[j0 + k])
    i4, i2 = o["q"].index(4.0), o["q"].index(2.0)
    for k, n in (("route_clock", "RouteClock"), ("other_clock", "Other")):
        est(m, f"DevFour{n}", o["dev"][k]["value"][i4], (o["dev"][k]["band"][0][i4], o["dev"][k]["band"][1][i4]), signed)
        m[f"ZetaFour{n}"], m[f"HObject{n}"] = num(o["zeta"][k]["value"][i4]), num(o["H_object"][k]["value"])
    est(m, "DevFourModel", z["dev"]["value"][i4], (z["dev"]["band"][0][i4], z["dev"]["band"][1][i4]), signed)
    m["ZetaFourModel"], m["HObjectModel"] = num(z["zeta"]["value"][i4]), num(z["H_object"]["value"][0])
    est(m, "DevFourDiff", o["dev_diff"]["value"][i4], (o["dev_diff"]["band"][0][i4], o["dev_diff"]["band"][1][i4]), signed)
    if r["rolled"] is not None:
        m.update(rolled_macros(d, r["rolled"], lags))
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=GENERATED)
    args = p.parse_args()
    m = macros(res.load())
    assert all(k.isalpha() for k in m), [k for k in m if not k.isalpha()]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "model_macros.tex").write_text("".join(f"\\newcommand{{\\mo{k}}}{{{v}}}\n" for k, v in sorted(m.items())))
    print(f"{len(m)} macros in {args.out}")


if __name__ == "__main__":
    main()
