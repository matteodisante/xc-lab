"""The macros and the table of the decomposition for the note, from out/full/decomposition.json (aggregate.py):
story/generated/decomposition_macros.tex (one \\newcommand per number, names of letters only, prefix dc) and
story/generated/decomposition_table.tex.

    uv run python -m analyses.motion.decomposition.macros [--json PATH] [--out DIR]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from analyses.motion import freeze as fz
from analyses.motion.decomposition import selection
from analyses.motion.decomposition.aggregate import width_collapse

HERE = Path(__file__).parent
GENERATED = HERE.parent / "story" / "generated"
NAME = {"flight": "Flight", "route_clock": "RouteClock", "route": "Route", "clock": "Clock", "stasis_jump": "StasisJump"}
LABEL = {"flight": "flight", "route_clock": "route + clock", "route": "route", "clock": "clock", "stasis_jump": "stasis + jump"}
MAIN = ("flight", "route_clock", "route", "clock")
LAG_NAME = {60: "Sixty", 320: "ThreeTwenty", 1000: "Thousand", 2760: "TwoSevenSixty", 6220: "SixTwoTwenty", 9350: "NineThreeFifty"}
# the lags the note reads (the end of the window is "End"); why: the grid lags that mark the bends of alpha*
GAP_RANGE = (60, 9350)  # s; why: the range of lags over which the note reads the gap of the product rule
LAG_VALUE = {n: t for t, n in LAG_NAME.items()}
OPENING_AT = {"open": ("SixTwoTwenty", "NineThreeFifty", "End"), "closed": ("TwoSevenSixty", "SixTwoTwenty")}  # why: where the two curves differ
Q_NAME = {1: "One", 2: "Two", 3: "Three", 4: "Four"}


def num(x, d=2):
    """A number to d decimals with a true minus sign."""
    s = f"{abs(x):.{d}f}"
    return f"$-${s}" if x < 0 and float(s) != 0 else s


def signed(x, d=2):
    s = f"{abs(x):.{d}f}"
    return s if float(s) == 0 else (f"$+${s}" if x > 0 else f"$-${s}")


def count(n):
    return f"{int(n):,}".replace(",", "\\,")


def percent(x, d=0):
    return num(100 * x, d) + "\\%"


def est(m, name, value, band, fmt=num):
    """name, nameLo and nameHi: an estimate and the ends of its band (90%, or 95% under XC_FREEZE)."""
    m[name], m[name + "Lo"], m[name + "Hi"] = fmt(value), fmt(band[0]), fmt(band[1])


def at(q, j):
    """The value and the band of the quote q ({"value", "band"} over the lags) at the lag index j."""
    return q["value"][j], (q["band"][0][j], q["band"][1][j])


def macros(r):
    m, c, w, ch, cl, d = {}, r["counts"], r["window"], r["chain"], r["clock"], r["dropped"]
    lags = ch["lags"]
    where = {n: lags.index(t) for t, n in LAG_NAME.items()} | {"End": len(lags) - 1}
    m.update(Pieces=count(c["pieces"]), Flights=count(c["flights"]), Pilots=count(c["pilots"]), Blocks=count(c["blocks"]),
             Cells=count(c["cells"]), CohortPieces=count(c["cohort_pieces"]), CohortFlights=count(c["cohort_flights"]),
             CohortSeconds=count(r["params"]["cohort_s"]), MinMask=percent(selection.MIN_MASK), MinFlights=count(r["params"]["min_flights"]), Support=f"{r['params']['support']:g}",
             WindowStart=count(w["start"]), WindowEnd=count(w["end"]), LagEnd=count(lags[-1]),
             CachePieces=count(d["cache_pieces"]), DroppedPieces=count(d["pieces"]),
             DroppedPiecesShare=percent(d["pieces"] / d["cache_pieces"]), DroppedTimeShare=percent(d["time_share"]),
             OutsideFlights=count(c["outside_run_flights"]), OutsidePieces=count(c["outside_run_pieces"]),
             OutsideFlightsShare=percent(c["outside_run_flights"] / c["flights"]),
             OutsidePiecesShare=percent(c["outside_run_pieces"] / c["pieces"]),
             BlockSiteDayShare=percent(c["block_kind_flights"]["site-day"] / c["outside_run_flights"]),
             BlockDayShare=percent(c["block_kind_flights"]["day"] / c["outside_run_flights"]))
    for t, n in LAG_NAME.items():
        m[f"Lag{n}"] = count(t)
    for k, n in NAME.items():
        h, z, dev = w["H"][k], r["zeta"]["zeta"][k], r["zeta"]["dev"][k]
        i4 = r["q"].index(4.0)
        est(m, f"H{n}", h["value"], h["band"])
        for lag, j in where.items():
            est(m, f"Alpha{n}{lag}", *at(ch["alpha"][k], j))
        for q, name in Q_NAME.items():
            if float(q) in r["q"]:
                m[f"Zeta{name}{n}"] = num(z["value"][r["q"].index(float(q))])
        m[f"HObject{n}"] = num(r["zeta"]["H"][k]["value"])
        est(m, f"DevFour{n}", dev["value"][i4], (dev["band"][0][i4], dev["band"][1][i4]), signed)
        hq = np.array(r["q"]) * r["zeta"]["H"][k]["value"]  # the line q zeta(2)/2 of a self-similar motion
        m[f"DevRelMax{n}"] = percent(np.max(np.abs(np.array(dev["value"]) / hq)))
        if "flatness" in r["zeta"]:  # S_4 / S_2^2 at the first and last lag of the fit of zeta
            f = r["zeta"]["flatness"][k]["value"]
            m[f"FlatStart{n}"], m[f"FlatEnd{n}"] = num(f[0]), num(f[-1])
        if k in r["collapse"]:
            m[f"Ks{n}"], m[f"Sup{n}"] = num(r["collapse"][k]["ks"]), num(r["collapse"][k]["sup_density"])
            m[f"KsWidth{n}"] = num(width_collapse(r["collapse"][k])["ks"])  # rescaled by the measured width: the shape alone
    for lag, j in where.items():
        est(m, f"Smallh{lag}", *at(cl["h"], j))
        est(m, f"Product{lag}", *at(cl["product"], j))
        est(m, f"ProductGap{lag}", *at(cl["product_minus_route_clock"], j), signed)
        est(m, f"ErrRouteClock{lag}", *at(r["error"]["route_clock"], j), lambda x: percent(x, 1))
        est(m, f"ErrRoute{lag}", *at(r["error"]["route"], j), lambda x: percent(x, 1))
        est(m, f"ErrClockTerm{lag}", *at(r["error"]["clock_term"], j), lambda x: percent(x, 1))
        est(m, f"ErrProductTerm{lag}", *at(r["error"]["product_term"], j), lambda x: percent(x, 1))
        est(m, f"Topology{lag}", *at(r["topology_share"], j), percent)
        est(m, f"Dynamics{lag}", *at(r["dynamics_share"], j), percent)
        est(m, f"Breaks{lag}", *at(r["breaks_share"], j), percent)
        est(m, f"GapShare{lag}", *at(r["gap_share"], j), percent)
        est(m, f"AddDynRouteFirst{lag}", *at(r["additive_dynamics"]["route_first"], j), percent)
        est(m, f"AddDynClockFirst{lag}", *at(r["additive_dynamics"]["clock_first"], j), percent)
    first = lags.index(w["start"])
    for tag, pick in (("Min", np.argmin), ("Max", np.argmax)):  # the extremes of h over the window of H
        j = first + int(pick(cl["h"]["value"][first:]))
        est(m, f"Smallh{tag}", *at(cl["h"], j))
        m[f"Smallh{tag}Lag"] = count(lags[j])
    j = int(np.argmax(r["error"]["route"]["value"]))  # the peak of the error of the route
    est(m, "ErrRouteMax", *at(r["error"]["route"], j), lambda x: percent(x, 1))
    m["ErrRouteMaxLag"] = count(lags[j])
    for k, n in (("route_clock", "RouteClock"), ("clock_term", "ClockTerm"), ("product_term", "ProductTerm")):  # its three parts there
        est(m, f"Err{n}AtRouteMax", *at(r["error"][k], j), lambda x: percent(x, 1))
    j = int(np.argmax(r["dynamics_share"]["value"]))
    est(m, "DynamicsMax", *at(r["dynamics_share"], j), percent)
    m["DynamicsMaxLag"] = count(lags[j])
    j = int(np.argmax(r["error"]["clock_term"]["value"]))
    est(m, "ErrClockTermMax", *at(r["error"]["clock_term"], j), lambda x: percent(x, 1))
    m["ErrClockTermMaxLag"] = count(lags[j])
    lo, hi = (lags.index(t) for t in GAP_RANGE)
    gap = cl["product_minus_route_clock"]
    j = lo + int(np.argmax(np.abs(gap["value"][lo:hi + 1])))
    sign = np.sign(gap["value"][j])  # the gap as a magnitude: the band is flipped with it
    value, band = at(gap, j)
    est(m, "ProductGapMax", abs(value), sorted(sign * b for b in band))
    m["ProductGapMaxLag"] = count(lags[j])
    rel = np.array(gap["value"]) / np.array(cl["route_clock"]["value"])  # (product - route + clock) / route + clock
    j = int(np.argmax(np.abs(rel)))
    m["ProductRelErrMax"], m["ProductRelErrMaxLag"] = percent(abs(rel[j]), 1), count(lags[j])
    m["ProductRelErrShortMax"] = percent(np.max(np.abs(rel[np.array(lags) <= 300])), 1)  # why: below 5 min the rule is exact
    if ch["flight_below_half_lag"] is not None:
        m["FlightBelowHalfLag"] = count(ch["flight_below_half_lag"])
    if "opening" in r:
        op = r["opening"]
        m.update(OpeningThreshold=num(op["threshold"], 1), OpeningClosedShare=percent(op["cohort_closed_share"]))
        for part, names in OPENING_AT.items():
            sub, tag = op[part], part.capitalize()
            for lag in names:  # "End" is the last lag the pieces of this part keep enough flights for
                t = sub["lags"][-1] if lag == "End" else LAG_VALUE[lag]
                est(m, f"AlphaFlight{tag}{lag}", *at(sub["alpha"]["flight"], sub["lags"].index(t)))
                if lag == "End":
                    m[f"Lag{tag}End"] = count(t)
    return m


def table(r, m):
    """The table of the exponents: H, alpha* at three lags, zeta(2) and zeta(4) of every object."""
    rows = []
    for k, n in NAME.items():
        rows.append(f"{LABEL[k]} & {m[f'H{n}']} [{m[f'H{n}Lo']}, {m[f'H{n}Hi']}] & {m[f'Alpha{n}Sixty']} & {m[f'Alpha{n}Thousand']} & "
                    f"{m[f'Alpha{n}End']} & {m[f'ZetaTwo{n}']} & {m[f'ZetaFour{n}']} \\\\")
    rows.insert(len(MAIN), "\\midrule")
    return "\n".join([
        "\\begin{table}[H]", "\\centering\\small",
        "\\caption{Exponents of the five objects. $H$: one fit of $\\mathrm{MSD}^*$ on the lags from \\dcWindowStart{} to \\dcWindowEnd~s, with its " + f"{fz.LEVEL}" + "\\% band; "
        "$\\alpha^*$ at \\dcLagSixty, \\dcLagThousand{} and \\dcLagEnd~s; $\\zeta(q)$ on the \\dcCohortPieces{} pieces of at least \\dcCohortSeconds~s.}",
        "\\label{tab:decomposition}",
        "\\begin{tabular}{lcccccc}", "\\toprule",
        "object & $H$ [" + f"{fz.LEVEL}" + "\\% band] & $\\alpha^*(\\dcLagSixty)$ & $\\alpha^*(\\dcLagThousand)$ & $\\alpha^*(\\dcLagEnd)$ & $\\zeta(2)$ & $\\zeta(4)$ \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", "\\end{table}", ""])


LONG = HERE / "out" / "full" / "decomposition_cohort12500.json"  # aggregate.py --cohort 12500: the flatness beyond 10^4 s


CONTROL_S = 10000  # s; the lag of the collapse left out of the fit of H (sums.HIST_TAUS)


def long_macros(r, hour_s):
    """The cohort of the long pieces and the flatness of each object on it: at the first lag, at the lag nearest hour_s (the end of
    the main cohort), its minimum and lag, the last lag."""
    c, z = r["counts"], r["zeta"]
    lags = np.array(z["lags"])
    h = int(np.abs(lags - hour_s).argmin())
    m = dict(LongCohortPieces=count(c["cohort_pieces"]), LongCohortFlights=count(c["cohort_flights"]),
             LongCohortSeconds=count(r["params"]["cohort_s"]), LongLagEnd=count(lags[-1]), LongLagHour=count(lags[h]))
    control = int(np.abs(lags - CONTROL_S).argmin())
    m.update(LongControlLag=count(CONTROL_S), LongAlphaControlLag=count(lags[control]))
    for k in MAIN:
        f, n = np.array(z["flatness"][k]["value"]), NAME[k]
        a = z["alpha"][k]
        m[f"LongH{n}"] = num(z["H"][k]["value"])
        est(m, f"LongAlphaHour{n}", *at(a, h))
        est(m, f"LongAlphaControl{n}", *at(a, control))
        m.update({f"FlatLongStart{n}": num(f[0]), f"FlatLongHour{n}": num(f[h]), f"FlatLongMin{n}": num(f.min()), f"FlatLongMinLag{n}": count(lags[f.argmin()]),
                  f"FlatLongEnd{n}": num(f[-1])})
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", type=Path, default=HERE / "out" / "full" / "decomposition.json")
    p.add_argument("--out", type=Path, default=GENERATED)
    args = p.parse_args()
    r = json.loads(args.json.read_text())
    m = macros(r)
    if LONG.exists():
        m.update(long_macros(json.loads(LONG.read_text()), r["params"]["cohort_s"]))
    assert all(k.isalpha() for k in m), [k for k in m if not k.isalpha()]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "decomposition_macros.tex").write_text("".join(f"\\newcommand{{\\dc{k}}}{{{v}}}\n" for k, v in sorted(m.items())))
    (args.out / "decomposition_table.tex").write_text(table(r, m))
    print(f"{len(m)} macros and the table in {args.out}")


if __name__ == "__main__":
    main()
