"""The macros of the section "The group" of the note, from the JSON of alpha.py, memory.py, crest_memory.py, model.py,
durations.py and the far part of model.py: story/generated/group_macros.tex (one \\newcommand per number, names of letters only, prefix gr).

    uv run python -m analyses.motion.group.macros
"""

import json

import numpy as np

from analyses.motion.decomposition.macros import count, est, num, percent, signed
from analyses.motion.durations.fit import PHASES
from analyses.motion.group import load
from analyses.motion.group import populations as pop
from analyses.motion.model.macros import km, nearest

GENERATED = load.OUT.parent.parent.parent / "story" / "generated"
LAG = {"Short": 300, "Mid": 1000, "Long": 3000}  # s; the lags the note reads, at the nearest lag of the grid
FAR = {"TenThousand": 1e4, "HundredThousand": 1e5, "Million": 1e6}  # s; the lags beyond the flights
C_AT = {"OneKm": 1000, "ThreeKm": 3000, "TenKm": 10_000, "TwentyOneKm": 21_540}  # m; 21.5 km: the last lag of the crest paths
PHASE = {"glide": "Glide", "search": "Search", "climb": "Climb", "break": "Break"}


def at(q, j):
    return q["value"][j], (q["band"][0][j], q["band"][1][j])


def macros(a, mem, m, d, far, crest):
    out = {}
    out.update(Pilots=count(a["cells"]["pilots"]), Blocks=count(a["cells"]["blocks"]), Cells=count(a["cells"]["cells"]), NBoot=count(a["params"]["n_boot"]),
               MinFlights=count(a["params"]["min_flights"]), PeakLo=count(a["params"]["peak_range"][0]), PeakHi=count(a["params"]["peak_range"][1]))
    r = a["run"]
    out.update(CandidateFlights=count(r["flights"] + r["outside_run"]), OutsideFlights=count(r["outside_run"]), OutsideShare=percent(r["outside_run"] / (r["flights"] + r["outside_run"])),
               ParentPieces=count(r["kept_pieces"]), Stretches=count(r["stretches"]), DroppedNoGlide=count(r["dropped_no_glide"]), DroppedNoState=count(r["dropped_no_state"]))
    for k in pop.NAMES:
        c = a["counts"][k]
        out.update({f"Stretches{k}": count(c["stretches"]), f"Flights{k}": count(c["flights"]), f"Pilots{k}": count(c["pilots"]), f"Hours{k}": count(round(c["hours"])),
                    f"MedianMin{k}": num(c["median_s"] / 60, 0), f"OverHour{k}": count(c["over_one_hour"])})
        p = a["population"][k]
        out.update({f"LastLag{k}": count(p["last_lag"]), f"FlightsAtLast{k}": count(p["flights"][-1]), f"LastKm{k}": km(mem["population"][k]["u_m"][-1])})
    # the gaps in the data and the model
    for name, tau in LAG.items():
        j = nearest(m["lags"], tau)
        out[f"Lag{name}"] = count(m["lags"][j])
        for key, tag in (("data_gap", "GapData"), ("model_gap", "GapModel"), ("route_swap", "SwapRoute"), ("clock_swap", "SwapClock")):
            est(out, f"{tag}{name}", *at(m["quote"][key], j), fmt=lambda x: signed(x, 3))
        for key, tag in (("route_swap", "ShareRoute"), ("clock_swap", "ShareClock"), ("model_gap", "ShareModel")):
            s = m["at"][str(tau)][f"{key}_share"]
            est(out, f"{tag}{name}", s["value"], s["band"], lambda x: percent(x))
        for k in "AG":
            est(out, f"Alpha{k}{name}", *at(a["population"][k]["alpha"], nearest(a["population"][k]["lags"], tau)))
        est(out, f"GapAS{name}", *at(a["gap"]["S-A"]["gap"], nearest(a["gap"]["S-A"]["lags"], tau)), fmt=lambda x: signed(x, 3))
    for key, tag in (("data_gap", "PeakData"), ("model_gap", "PeakModel")):
        p = m["peak"][key]
        out[f"{tag}Lag"] = count(p["lag"])
        est(out, f"{tag}Size", p["value"], p["band"], lambda x: signed(x, 3))
    j = nearest(m["lags"], m["peak"]["data_gap"]["lag"])
    est(out, "ModelAtPeak", *at(m["quote"]["model_gap"], j), fmt=lambda x: signed(x, 3))
    p = a["gap"]["S-A"]["peak"]
    out[f"PeakSALag"], out["PeakSASize"] = count(p["lag"]), signed(p["value"], 3)
    for k in "AG":
        e = m["error"][k]
        out[f"ModelError{k}Max"] = percent(float(np.nanmax(np.abs(e["value"]))))
    # the direction memory
    for k in pop.NAMES:
        r = mem["population"][k]
        u = np.array(r["u_m"])
        for name, metres in C_AT.items():
            est(out, f"C{k}{name}", *at(r["C"], nearest(u, metres)))
        t = r["tail"]
        est(out, f"Ell{k}", t["exp"]["ell_m"]["value"], t["exp"]["ell_m"]["band"], km)
        out[f"TailFirstKm{k}"], out[f"TailLastKm{k}"], out[f"TailLags{k}"] = km(t["first_lag_m"]), km(t["last_lag_m"]), count(t["lags"])
        out[f"ExpBetter{k}"] = percent(t["exp_better_share"])
        est(out, f"EllPos{k}", r["ell_to_last_positive_m"]["value"], r["ell_to_last_positive_m"]["band"], km)
    # the crests, the reference of the memory
    r = crest["crests"]
    u = np.array(r["u_m"])
    for name, metres in C_AT.items():
        est(out, f"CCrest{name}", *at(r["C"], nearest(u, metres)))
    t = r["tail"]
    est(out, "EllCrest", t["exp"]["ell_m"]["value"], t["exp"]["ell_m"]["band"], km)
    out["TailFirstKmCrest"], out["TailLastKmCrest"], out["CrestPaths"] = km(t["first_lag_m"]), km(t["last_lag_m"]), count(crest["params"]["paths"])
    out["CrestMinPaths"] = count(crest["params"]["min_paths"])
    # the durations
    for phase, tag in PHASE.items():
        v = d["phases"][phase]
        out[f"Horizon{tag}"] = count(d["params"]["horizon"][phase])
        for k in pop.NAMES:
            out[f"Law{tag}{k}"] = v[k]["best_law"]
            est(out, f"Median{tag}{k}", v[k]["median"]["value"], v[k]["median"]["band"], lambda x: num(x, 0))
            est(out, f"Mean{tag}{k}", v[k]["mean"]["value"], v[k]["mean"]["band"], lambda x: num(x, 0))
            out[f"Events{tag}{k}"] = count(v[k]["events"])
        for diff in ("G-A", "A-S"):
            for key in ("median", "mean"):
                q = v[diff][key]
                est(out, f"{key.capitalize()}{tag}{diff.replace('-', '')}", q["value"], q["band"], lambda x: signed(x, 0))
    out["PhasesS"], out["PhasesA"], out["PhasesG"] = (count(d["counts"][k]["phases"]) for k in pop.NAMES)
    out["XZero"] = count(d["params"]["x0"])
    # the far part
    lags = np.array(far["lags"])
    out.update(NPaths=count(far["params"]["n_paths"]), ClockMin=count(far["params"]["clock_min_s"]), Crossover=f"{far['params']['crossover']:g}")
    for k in "AG":
        e = far["population"][k]
        c = e["curves"]
        out.update({f"Clocks{k}": count(e["clocks"]), f"MeanSpeed{k}": num(e["mean_speed"], 1), f"EllFar{k}": km(e["ell_m"][1]),
                    f"EllFarLow{k}": km(e["ell_m"][0]), f"EllFarHigh{k}": km(e["ell_m"][2]), f"CrossoverLag{k}": count(round(c["estimate"]["crossover_s"], -1)),
                    f"CrossoverLow{k}": count(round(c["low"]["crossover_s"], -1)), f"CrossoverHigh{k}": count(round(c["high"]["crossover_s"], -1)),
                    f"EllOverV{k}": count(round(e["ell_m"][1] / e["mean_speed"], -1))})
        for name, tau in FAR.items():
            j = nearest(lags, tau)
            est(out, f"AlphaFar{k}{name}", *at(c["estimate"]["alpha"], j))
    for name, tau in FAR.items():
        j = nearest(lags, tau)
        v = {k: np.array(far["population"][k]["curves"]["estimate"]["alpha"]["value"])[j] for k in "AG"}
        sd = np.hypot(*[(far["population"][k]["curves"]["estimate"]["alpha"]["band"][1][j] - v[k]) / 1.6448536269514722 for k in "AG"])
        spread = [far["population"]["G"]["curves"][e]["alpha"]["value"][j] - far["population"]["A"]["curves"][f]["alpha"]["value"][j] for e in ("low", "estimate", "high") for f in ("low", "estimate", "high")]
        out[f"GapFar{name}"] = signed(v["G"] - v["A"], 3)
        out[f"GapFarSd{name}"] = num(1.6448536269514722 * sd, 3)
        out[f"GapFarMin{name}"], out[f"GapFarMax{name}"] = signed(min(spread), 3), signed(max(spread), 3)
    assert all(k.isalpha() for k in out), [k for k in out if not k.isalpha()]
    return out


def counts_table(a, mem):
    """The populations side by side: what they hold and how far their curves go."""
    rows = [("Pieces", lambda k: count(a["counts"][k]["stretches"])), ("Flights", lambda k: count(a["counts"][k]["flights"])),
            ("Pilots", lambda k: count(a["counts"][k]["pilots"])), ("Time (h)", lambda k: count(round(a["counts"][k]["hours"]))),
            ("Median duration (min)", lambda k: num(a["counts"][k]["median_s"] / 60, 0)),
            ("Pieces of 1~h or more", lambda k: count(a["counts"][k]["over_one_hour"])),
            ("Last lag of $\\alpha^*$ (s)", lambda k: count(a["population"][k]["last_lag"])),
            ("Flights at that lag", lambda k: count(a["population"][k]["flights"][-1])),
            ("Last arc length of $C(u)$ (km)", lambda k: km(mem["population"][k]["u_m"][-1])),
            ("$\\ell$ (km)", lambda k: km(mem["population"][k]["tail"]["exp"]["ell_m"]["value"]))]
    lines = ["\\begin{tabular}{@{}lrrr@{}}", "\\toprule", " & S & A & G \\\\", "\\midrule"]
    lines += [f"{name} & " + " & ".join(f(k) for k in pop.NAMES) + " \\\\" for name, f in rows]
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}", ""])


def durations_table(d):
    """The four phases: the law of lowest AIC, the Kaplan-Meier median and the restricted mean of S, A, G."""
    lines = ["\\begin{tabular}{@{}lr rrr rrr lll@{}}", "\\toprule",
             " & horizon & \\multicolumn{3}{c}{median (s)} & \\multicolumn{3}{c}{restricted mean (s)} & \\multicolumn{3}{c}{law of lowest AIC} \\\\",
             "phase & (s) & S & A & G & S & A & G & S & A & G \\\\", "\\midrule"]
    for phase in PHASES:
        v = d["phases"][phase]
        lines.append(" & ".join([phase, count(d["params"]["horizon"][phase])] + [num(v[k]["median"]["value"], 0) for k in pop.NAMES]
                                + [num(v[k]["mean"]["value"], 0) for k in pop.NAMES] + [v[k]["best_law"] for k in pop.NAMES]) + " \\\\")
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}", ""])


def main():
    a, mem, m, d, far, crest = (load.read(f"{n}.json") for n in ("alpha", "memory", "model", "durations", "far", "crest_memory"))
    out = macros(a, mem, m, d, far, crest)
    GENERATED.mkdir(parents=True, exist_ok=True)
    (GENERATED / "group_macros.tex").write_text("".join(f"\\newcommand{{\\gr{k}}}{{{v}}}\n" for k, v in sorted(out.items())))
    (GENERATED / "group_table.tex").write_text(counts_table(a, mem))
    (GENERATED / "group_durations_table.tex").write_text(durations_table(d))
    print(f"{len(out)} macros and two tables in {GENERATED}")


if __name__ == "__main__":
    main()
