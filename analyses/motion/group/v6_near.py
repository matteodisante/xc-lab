"""Near-miss placebo of the past-only label: is the high-mountain gain company, or only sharing a place, a corridor and a day with other pilots? (groups paper, v6_past.py follow-up)

Three states of a window starting at t, from the past [t - D, t] only (D = 10, 20, 38.1 min; windows, weights, pairing and bands exactly as v6_past.py):
  G_past  one real contact over the whole past (v6_past.Contacts.covered on the raw pair intervals of the identification);
  P_past  the pilot's track met the track of another pilot of the same day within the contact distance, at a fixed time offset |r| of 20 to 60 min (near_miss_contacts.py: the shifted copy of
          the other pilot passes the contact rule over the whole past), and NO real contact overlaps the past (so never in real company); the old stretch label at t is not G;
  A_past  no real contact and no near-miss contact overlaps the past (A_past excludes the P_past states; the old label at t is not G).
Comparisons (alpha* gap of the flight at lag 0.8 L, heading-memory gap at 1, 3, 10 km, turn-back ratio; the reference group is the first of each name, the other group is reweighted to it on elapsed
time x hour x distance from the take-off x past straightness):
  GA  G_past - A_past (the v6 gain, with the cleaner A)    PA  P_past - A_past (place, corridor, day)    GP  G_past - P_past (company beyond the place)

Decision rule (stored in the JSON, `decision`): a metric "shows a gain" when its band excludes 0 on the side of the company gain (alpha* gap > 0, C gap > 0, turn-back ratio < 1) at 95%.
Per cell (terrain, L, D) the HM gain is COMPANY if GP shows a gain in alpha* OR C(3 km) OR turn-backs; it is PLACE if PA shows a gain in some metric that GA also shows and GP shows none. The
overall verdict of a terrain is `company` when GP shows a gain in at least half of the cells that have both G and P with at least MIN_FLIGHTS flights, `place` when PA reproduces the gain in at least
half of them and GP in none, `unresolved` otherwise (a power-limited P_past gives wide GP bands: the cell list is the evidence).

    XC_FREEZE=1 XC_ITT4000=1 common/memguard.sh 8 uv run python -m analyses.motion.group.v6_near
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")

import argparse
import json
import time
from pathlib import Path

import numpy as np

from analyses.motion import freeze as fz
from analyses.motion.group import near_miss_contacts as nm
from analyses.motion.group import v4
from analyses.motion.group import v5_class as v5
from analyses.motion.group import v6_past as v6

OUT = v4.HERE / "out" / ("freeze" if fz.FREEZE else "") / "relief80_groups_v6_near.json"
MIN_FLIGHTS = 100  # flights of G and of P (paired) for a cell to count in the verdict
VARIANT = "full"
U_KM = {"1000": "1 km", "2930": "3 km", "10000": "10 km"}
COMPARISONS = {"GA": "G_past vs A_past", "PA": "P_past vs A_past", "GP": "G_past vs P_past"}


def one(U, Dm, ok, t, g, a, L):
    """alpha* (flight, key lag 0.8 L, `full` weights), heading memory and turn-backs of one comparison of terrain t: reference g, other a (boolean masks over U)."""
    inside = ok & (U.terrain == t)
    ri, oi = v4.paired_idx(U, g & inside, a & inside)
    res = {"counts": {"G_windows": int(len(ri)), "A_windows": int(len(oi)), "flights": int(len(np.intersect1d(U.flight[ri], U.flight[oi]))),
                      "ref_windows_before_pairing": int((g & inside).sum()), "other_windows_before_pairing": int((a & inside).sum())}}
    if not len(ri) or not len(oi):
        return res
    spec = v6.SPECS[VARIANT]
    r, _ = v4.compare_alpha(U, ri, oi, Dm, spec, L)
    res["alpha"] = v6.slim_alpha(r)
    res["memory"] = v4.compare_memory(U, ri, oi, Dm, spec)
    res["turnbacks"] = v4.compare_turnbacks(U, ri, oi, Dm, spec)
    return res


def metrics(c):
    """The three decision metrics of a comparison (quote {value, band} or None): alpha* gap, C gap at 3 km, turn-back ratio ref / other."""
    if not c or "alpha" not in c or not c["alpha"] or not c["alpha"].get("key"):
        return {}
    out = {"alpha_gap": c["alpha"]["key"]["flight"]["w"]["gap"]}
    for u, name in U_KM.items():
        m = (c.get("memory") or {}).get(u)
        out["C_gap_" + name.replace(" ", "")] = m["gap_w"] if m else None
    tb = c.get("turnbacks")
    out["tb_ratio"] = tb["w"]["ratio_G_over_A"] if tb and "w" in tb else None
    return out


def shows_gain(metric, q):
    """True when the band of the quote q excludes the no-effect value on the side of the company gain."""
    if q is None or not np.all(np.isfinite(q["band"])):
        return None
    return bool(q["band"][1] < 1) if metric == "tb_ratio" else bool(q["band"][0] > 0)


def decide_cell(cell):
    """Flags of one cell {GA, PA, GP: comparison}: per comparison the metrics that show a gain, and the cell verdict."""
    flags = {}
    for k in COMPARISONS:
        m = metrics(cell.get(k))
        flags[k] = {name: shows_gain(name, q) for name, q in m.items()}
    key3 = ("alpha_gap", "C_gap_3km", "tb_ratio")
    gp = any(flags["GP"].get(k) for k in key3)
    ga = {k for k in key3 if flags["GA"].get(k)}
    pa = {k for k in key3 if flags["PA"].get(k)}
    enough = min(cell["GP"]["counts"]["flights"], cell["PA"]["counts"]["flights"]) >= MIN_FLIGHTS if "GP" in cell and "PA" in cell else False
    verdict = "company" if gp else "place" if (ga & pa) else "none"
    return {"flags": flags, "GP_shows_gain": gp, "GA_gain_metrics": sorted(ga), "PA_gain_metrics": sorted(pa), "enough_support": bool(enough), "verdict": verdict}


def terrain_verdict(res, t):
    """Overall verdict of terrain t over the cells with enough support (see the module docstring)."""
    cells = [(L, D, c["decision"]) for L in res if L != "params" for D, c in res[L].get(t, {}).items() if "decision" in c and c["decision"]["enough_support"]]
    n = len(cells)
    n_company = sum(d["GP_shows_gain"] for _, _, d in cells)
    n_place = sum(bool(set(d["PA_gain_metrics"]) & set(d["GA_gain_metrics"])) and not d["GP_shows_gain"] for _, _, d in cells)
    verdict = "no cell with enough support" if not n else "company" if n_company * 2 >= n else "place" if n_place * 2 >= n and n_company == 0 else "unresolved"
    return {"cells_with_support": [f"{L}/{D}" for L, D, _ in cells], "n_cells": n, "n_GP_gain": n_company, "n_PA_reproduces_GA_and_GP_none": n_place, "verdict": verdict}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, nargs="+", default=list(v4.LS_ITT))
    ap.add_argument("--D", type=int, nargs="+", default=list(v6.D_S), help="past in s")
    ap.add_argument("--redo", action="store_true", help="recompute the cells already in the JSON")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    ft = v4.flight_table()
    Dm = v4.draw_matrix(ft["pilot"].to_numpy(), ft["date"].to_numpy(), flight_id=ft.index.to_numpy())
    terr = v4.piece_terrain()
    dep = v5.departure_table()
    rows = dep.loc[dep["flight_id"].isin(ft.index), "row"].to_numpy()
    route = v5.coarse_routes(rows, len(dep))
    tracks = v6.coarse_tracks(rows, len(dep))
    fl_id, fl_t = v5.itt_departures()
    real = v6.contacts_of(v6.real_frame(), ft)
    near = v6.contacts_of(nm.read_all(), ft)
    print(f"{len(real.on)} real pair intervals, {len(near.on)} near-miss ones", flush=True)
    res = json.loads(args.out.read_text()) if args.out.exists() else {}
    res["params"] = {"n_boot": v4.N_BOOT, "band": f"{fz.LEVEL}% percentile band of the v4 pigeonhole bootstrap", "freeze": fz.FREEZE, "D_s": list(args.D), "Ls": args.L, "tau_star_s": v6.TAU_STAR_S,
                     "offsets_min": list(nm.OFFSETS_MIN), "near_cap": nm.NEAR_CAP, "near_contacts": str(nm.NEAR), "real_contacts": str(v6.pc.IDENT / "intervals_raw.parquet"), "min_flights": MIN_FLIGHTS,
                     "comparisons": COMPARISONS, "specs": {VARIANT: [[n, c] for n, c in v6.SPECS[VARIANT]]}, "flights_in_table": len(ft),
                     "decision_rule": __doc__.split("Decision rule (stored in the JSON, `decision`):")[1].split("\n\n")[0].strip()}
    fz.stamp(res, "relief80, group contact windows vs near-miss windows (v6)", departure=None)
    for L in args.L:
        U = v6.prepare(v4.read_itt(ft, terr, L), ft, dep, route, tracks, fl_id, fl_t)
        old = U.label[:, 0]
        base_ok = ~np.isnan(U.hour) & ~np.isnan(U.dist) & ~np.isnan(U.elapsed)
        print("ITT", L, U.n, "windows", flush=True)
        res.setdefault(str(L), {})
        for D in args.D:
            U.sstr = v6.past_straightness(tracks, U.row, U.clock, D)
            t_real = real.touched(U.cell, U.utc, D)
            g = real.covered(U.cell, U.utc, D)
            p = near.covered(U.cell, U.utc, D) & ~t_real & (old != 2)
            a = ~t_real & (old != 2) & ~near.touched(U.cell, U.utc, D)
            ok = base_ok & (U.elapsed >= D) & ~np.isnan(U.sstr)
            print(f"  D = {D} s: windows ok {ok.sum()}, G {(g & ok).sum()}, P {(p & ok).sum()}, A {(a & ok).sum()}", flush=True)
            for t in v4.TERRAINS:
                cell = res[str(L)].setdefault(t, {}).setdefault(str(D), {})
                if "decision" in cell and not args.redo:
                    continue
                t0 = time.time()
                cell["GA"], cell["PA"], cell["GP"] = one(U, Dm, ok, t, g, a, L), one(U, Dm, ok, t, p, a, L), one(U, Dm, ok, t, g, p, L)
                cell["decision"] = decide_cell(cell)
                cell["excluded_by_old_label"] = {"windows_ok": int((ok & (U.terrain == t)).sum()), "untouched_but_old_label_G": int((ok & (U.terrain == t) & ~t_real & (old == 2)).sum())}  # windows kept out of A_past and P_past only by the stretch label at t
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(res))
                n = {k: cell[k]["counts"]["flights"] for k in COMPARISONS}
                print(f"  {L} {t} D={D}: flights {n}, verdict {cell['decision']['verdict']}, {time.time() - t0:.0f} s", flush=True)
        del U
    res["verdict"] = {t: terrain_verdict(res, t) for t in v4.TERRAINS}
    args.out.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
