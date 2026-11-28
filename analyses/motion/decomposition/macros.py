"""The macros and the table of the decomposition for the note, from out/full/decomposition.json (aggregate.py):
story/generated/decomposition_macros.tex (one \\newcommand per number, names of letters only, prefix dc) and
story/generated/decomposition_table.tex.

    uv run python -m analyses.motion.decomposition.macros [--json PATH] [--out DIR]
"""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
GENERATED = HERE.parent / "story" / "generated"
NAME = {"flight": "Flight", "route_clock": "RouteClock", "route": "Route", "clock": "Clock", "stasis_jump": "StasisJump"}
LABEL = {"flight": "flight", "route_clock": "route + clock", "route": "route", "clock": "clock", "stasis_jump": "stasis + jump"}
MAIN = ("flight", "route_clock", "route", "clock")
LAG_NAME = {60: "Sixty", 1000: "Thousand"}  # the other lag is the end of the window, "End"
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


def percent(x, d=1):
    return num(100 * x, d) + "\\%"


def macros(r):
    m, c, w, ch = {}, r["counts"], r["window"], r["chain"]
    lags = ch["lags"]
    at = {t: lags.index(t) for t in LAG_NAME} | {"End": len(lags) - 1}
    m.update(Pieces=count(c["pieces"]), Flights=count(c["flights"]), Pilots=count(c["pilots"]), Blocks=count(c["blocks"]),
             Cells=count(c["cells"]), CohortPieces=count(c["cohort_pieces"]), CohortFlights=count(c["cohort_flights"]),
             CohortSeconds=count(r["params"]["cohort_s"]), MinFlights=count(r["params"]["min_flights"]),
             WindowStart=count(w["start"]), WindowEnd=count(w["end"]), LagSixty=count(60), LagThousand=count(1000),
             LagEnd=count(lags[-1]),
             OutsideFlights=count(c["outside_run_flights"]), OutsidePieces=count(c["outside_run_pieces"]),
             OutsideFlightsShare=percent(c["outside_run_flights"] / c["flights"]),
             OutsidePiecesShare=percent(c["outside_run_pieces"] / c["pieces"]),
             BlockSiteDayShare=percent(c["block_kind_flights"]["site-day"] / c["outside_run_flights"]),
             BlockDayShare=percent(c["block_kind_flights"]["day"] / c["outside_run_flights"]))
    for k, n in NAME.items():
        h, z, d = w["H"][k], r["zeta"]["zeta"][k], r["zeta"]["dev"][k]
        i2, i4 = r["q"].index(2.0), r["q"].index(4.0)
        m[f"H{n}"], m[f"H{n}Lo"], m[f"H{n}Hi"] = num(h["value"]), num(h["band"][0]), num(h["band"][1])
        for t, j in at.items():
            m[f"Alpha{n}{LAG_NAME.get(t, t)}"] = num(ch["alpha"][k]["value"][j])
        for q, name in Q_NAME.items():
            if float(q) in r["q"]:
                m[f"Zeta{name}{n}"] = num(z["value"][r["q"].index(float(q))])
        m[f"HObject{n}"] = num(r["zeta"]["H"][k]["value"])
        m[f"DevFour{n}"], m[f"DevFour{n}Lo"], m[f"DevFour{n}Hi"] = (signed(d["value"][i4]), signed(d["band"][0][i4]), signed(d["band"][1][i4]))
        if k in r["collapse"]:
            m[f"Ks{n}"], m[f"Sup{n}"] = num(r["collapse"][k]["ks"]), num(r["collapse"][k]["sup_density"])
    cl = r["clock"]
    for t, j in at.items():
        name = LAG_NAME.get(t, t)
        m[f"Smallh{name}"] = num(cl["h"]["value"][j])
        m[f"Product{name}"] = num(cl["product"]["value"][j])
        m[f"ProductGap{name}"] = signed(cl["product_minus_route_clock"]["value"][j])
        m[f"Chord{name}"] = percent(cl["chord_error"]["value"][j])
        m[f"Chord{name}Lo"], m[f"Chord{name}Hi"] = (percent(cl["chord_error"]["band"][b][j]) for b in (0, 1))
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
        "\\caption{Exponents of the five objects. $H$: one fit of $\\mathrm{MSD}^*$ on the lags from \\dcWindowStart{} to \\dcWindowEnd~s, with its 90\\% band; "
        "$\\alpha^*$ at \\dcLagSixty, \\dcLagThousand{} and \\dcLagEnd~s; $\\zeta(q)$ on the \\dcCohortPieces{} pieces of at least \\dcCohortSeconds~s.}",
        "\\label{tab:decomposition}",
        "\\begin{tabular}{lcccccc}", "\\toprule",
        "object & $H$ [90\\% band] & $\\alpha^*(\\dcLagSixty)$ & $\\alpha^*(\\dcLagThousand)$ & $\\alpha^*(\\dcLagEnd)$ & $\\zeta(2)$ & $\\zeta(4)$ \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", "\\end{table}", ""])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", type=Path, default=HERE / "out" / "full" / "decomposition.json")
    p.add_argument("--out", type=Path, default=GENERATED)
    args = p.parse_args()
    r = json.loads(args.json.read_text())
    m = macros(r)
    assert all(k.isalpha() for k in m), [k for k in m if not k.isalpha()]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "decomposition_macros.tex").write_text("".join(f"\\newcommand{{\\dc{k}}}{{{v}}}\n" for k, v in sorted(m.items())))
    (args.out / "decomposition_table.tex").write_text(table(r, m))
    print(f"{len(m)} macros and the table in {args.out}")


if __name__ == "__main__":
    main()
