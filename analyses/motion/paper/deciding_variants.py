"""Deciding tests wind_scale, detector_sens and (turn-back part of) takeoff_cluster of the judges' panel v7 (2026-12-10).

One pass over the cleaned fixes of the open flights of the wind-air cohort (40-80 km after departure, with a wind estimate: the cohort of every cell of relief80_wind_air.json), computing
the turn-back numbers of every variant of the air-frame route and of the detector; a second set of flights (returned, with a departure) only gets the time of its maximum distance (test returned_duration).

Variants (frame, wind scale, chord W, threshold): the frame is ground (g) or air (a: fixes minus the cumulative wind displacement of wind_air.air_positions, the wind of every window and the fallback
multiplied by the scale). The detector is the headline one (unified/turnbacks: coarse route of 500 m, angle between the chords of W m before and after each point, local maxima above the threshold,
merged within W m; run on the whole route, counted at or after the ground departure time t_dep). Default = scale 1, W = 3000 m, 120 deg: it reproduces the cache of wind_air.py (tested).
  wind_scale     air, scale 0.8 / 1.0 / 1.2 (default detector)
  detector_sens  ground and air (scale 1): W = 1500 / 6000 m (merge distance W as in turnbacks.grid_counts) and threshold 100 / 140 deg (W = 3000 m)

    stage build:    common/memguard.sh 3 uv run python -m analyses.motion.paper.deciding_variants --stage build --workers 2   -> cache EXTRA/deciding_variants/chunk_<a>.parquet
    stage analysis: XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 3 uv run python -m analyses.motion.paper.deciding_variants --stage analysis
                    -> out/freeze/deciding_wind_scale.json, deciding_detector_sens.json, deciding_takeoff_rate.json
"""

import argparse
import glob
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

# factors: the default of the freeze (pilot, day, site) unless XC_FREEZE_FACTORS says otherwise; the take-off scheme comparison (takeoff_rate) builds its own two-factor weights (deciding_common.schemes)

from analyses.motion import freeze as fz
from analyses.motion.paper import deciding_common as dc
from analyses.motion.paper import wind_air as wa
from analyses.motion.paper import wind_terrain as wt
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import turnbacks as tb

CACHE = dc.EXTRA / "deciding_variants"
W0, THR0 = 3000.0, 120.0
SCALES = (0.8, 1.0, 1.2)
DETECTORS = ((1500.0, 120.0), (6000.0, 120.0), (3000.0, 100.0), (3000.0, 140.0))
FRAMES = tuple([("g", 1.0)] + [("a", s) for s in SCALES])  # the routes: (frame, wind scale)
# variant name -> (frame, scale, W, threshold)
VARIANTS = {f"{f}{s:g}_W{W:g}_T{thr:g}": (f, s, W, thr) for (f, s) in FRAMES for (W, thr) in ((W0, THR0),)}
for (f, s) in (("g", 1.0), ("a", 1.0)):
    for (W, thr) in DETECTORS:
        VARIANTS[f"{f}{s:g}_W{W:g}_T{thr:g}"] = (f, s, W, thr)
COHORT_KM = (40e3, 80e3)
G = {}


def frame_name(f, s):
    return f"{f}{s:g}"


def l_after(pt, px, py, s, t_dep):
    """Route length (m) of the coarse route after t_dep (as wind_air.route_numbers)."""
    i = int(np.searchsorted(pt, t_dep, side="right"))
    if i >= len(pt) or t_dep < pt[0]:
        return 0.0
    f = (t_dep - pt[i - 1]) / (pt[i] - pt[i - 1]) if i > 0 and pt[i] > pt[i - 1] else 0.0
    return float(s[-1] - (s[i - 1] + f * (s[i] - s[i - 1]) if i > 0 else 0.0))


def scaled(wins, fallback, scale):
    return {k: (v[0] * scale, v[1] * scale) for k, v in wins.items()}, (fallback[0] * scale, fallback[1] * scale)


def flight_variants(t, x, y, wins, fallback, shift, t_dep):
    """dict of the numbers of one flight: L_<frame> (m after departure) and n_<variant> (turn-backs at or after t_dep) for every variant."""
    t = np.asarray(t, float) - t[0]
    row = {}
    routes = {}
    for f, s in FRAMES:
        if f == "g":
            px, py = x, y
        else:
            w2, fb2 = scaled(wins, fallback, s)
            px, py = wa.air_positions(t, x, y, w2, fb2, shift)
        k = tb.coarse(t, px, py)
        routes[(f, s)] = (np.asarray(px)[k], np.asarray(py)[k], t[k])
    for (f, s), (cx, cy, ct) in routes.items():
        arc = tb.arc(cx, cy)
        row[f"L_{frame_name(f, s)}"] = l_after(ct, cx, cy, arc, t_dep)
        angs = {}
        for name, (vf, vs, W, thr) in VARIANTS.items():
            if (vf, vs) != (f, s):
                continue
            if W not in angs:
                angs[W] = tb.angles(cx, cy, W, arc)
            idx = tb.pick(angs[W], arc, W, thr)
            row[f"n_{name}"] = float((ct[idx] >= t_dep).sum())
    return row


def return_row(t, x, y):
    """Time (s since the first fix) and distance (m) of the maximum distance from the first point of the coarse route, and the end time."""
    t = np.asarray(t, float) - t[0]
    k = tb.coarse(t, x, y)
    px, py, pt = np.asarray(x)[k], np.asarray(y)[k], t[k]
    d = np.hypot(px - px[0], py - py[0])
    i = int(np.argmax(d))
    return {"t_dmax": float(pt[i]), "d_max": float(d[i]), "t_end": float(t[-1])}


def chunk(a):
    from analyses.motion.decomposition import cleaned as cl
    from analyses.motion.unified import run_turnbacks as rt
    out = CACHE / f"chunk_{a:05d}.parquet"
    if out.exists():
        return a, 0
    rows = []
    for item in cl.stream(rt.DISCIPLINE, G["ids"], a, a + rt.CHUNK):
        fid = int(item["flight"])
        if fid in G["A"]:
            rows.append(dict(flight_id=fid, kind="A", **flight_variants(item["t"], item["E"], item["N"], G["wins"].get(fid, {}), G["fb"][fid], G["shift"][fid], G["t_dep"][fid])))
        else:
            rows.append(dict(flight_id=fid, kind="B", **return_row(item["t"], item["E"], item["N"])))
    df = pd.DataFrame(rows)
    tmp = CACHE / f"tmp_{a:05d}.parquet"
    df.to_parquet(tmp)
    tmp.rename(out)
    return a, len(df)


def setup():
    """Fill G: the flights of set A (open, 40-80 km after departure, wind estimate) and set B (returned with a departure)."""
    w = wt.read_windows()
    wind = wt.flight_wind(w)
    t = wt.load_table(wind)
    c, wv, fb = wa.cohort_table(t, w, wind)
    air = wa.read_air()
    Lg = air.set_index("flight_id")["L_after_g"]
    c = c[c["flight_id"].isin(t.loc[t["cls"] == "open", "flight_id"])]
    lo, hi = COHORT_KM
    L = Lg.reindex(c["flight_id"].to_numpy()).to_numpy()
    c = c[(L >= lo) & (L < hi)].reset_index(drop=True)
    A = set(c["flight_id"].astype(int))
    B = set(t.loc[(t["cls"] == "returned") & t["t_dep"].notna(), "flight_id"].astype(int))
    G.update(A=A, ids={str(f) for f in A | B}, wins=wv, fb=fb, shift=dict(zip(c["flight_id"].astype(int), c["shift"])), t_dep=dict(zip(c["flight_id"].astype(int), c["t_dep"])))
    return len(A), len(B)


def run_build(workers, limit=None):
    from analyses.motion.decomposition import cleaned as cl
    from analyses.motion.unified import run_turnbacks as rt
    nA, nB = setup()
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "PARAMETERS.md").write_text(
        "# deciding_variants\n\nWritten by `analyses/motion/paper/deciding_variants.py --stage build` (2026-12-10). One row per flight; chunks = chunks of `unified/run_turnbacks`.\n\n"
        f"- kind A ({nA} flights): open (rho > 0.8), 40-80 km after the departure (ground), with a wind estimate. Columns L_<frame> (m of the coarse route after departure; frame g = ground, a<scale> = air with the wind "
        "multiplied by the scale) and n_<frame>_W<chord m>_T<threshold deg> (turn-backs of the detector at or after the ground departure, detected on the whole route; merge distance = chord).\n"
        f"- kind B ({nB} flights): returned (rho < 0.2) with a departure. Columns t_dmax (s since the first fix of the maximum distance from the first coarse point), d_max (m), t_end.\n")
    starts = list(range(0, cl.n_row_groups(rt.DISCIPLINE), rt.CHUNK))
    todo = [a for a in starts if not (CACHE / f"chunk_{a:05d}.parquet").exists()]
    todo = todo[:limit] if limit else todo
    print(nA, "A flights,", nB, "B flights;", len(starts), "chunks,", len(todo), "to do", flush=True)
    t0 = time.time()
    if workers <= 1:
        for n, a in enumerate(todo, 1):
            print(f"[{n}/{len(todo)}] chunk {a}: {chunk(a)[1]} flights {(time.time() - t0) / 60:.1f} min", flush=True)
    else:
        with get_context("fork").Pool(workers) as pool:
            for n, (a, nf) in enumerate(pool.imap_unordered(chunk, todo), 1):
                print(f"[{n}/{len(todo)}] chunk {a}: {nf} flights {(time.time() - t0) / 60:.1f} min", flush=True)


def read_cache():
    files = sorted(glob.glob(str(CACHE / "chunk_*.parquet")))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


# ------------------------------------------------------------------------------------------------------------ statistics
TERR = ("LL", "LM", "HM")
CELL = ("open", "40-80km")


def stat_set(df, names):
    """{stat: (numerator, denominator, "ratio")} per variant name: turn-backs per 100 km of the route of its frame after departure."""
    S = {}
    for name in names:
        f, s, _, _ = VARIANTS[name]
        S[name] = (1e5 * df[f"n_{name}"].to_numpy(float), df[f"L_{frame_name(f, s)}"].to_numpy(float), "ratio")
    return S


def quote(draws, value):
    return {"value": wt.num(value), "band": dc.band(draws)}


def variant_block(S, point, draws, cells, name):
    """Rates per terrain (covered and per wind class), HM/LL and LM/LL ratios (covered, per class, at the HM wind), and the share of draws with LL < LM < HM."""
    out = {"rate": {}, "ratio": {}}
    cls = [str(k) for k in range(len(wt.WIND_CLASSES))] + ["covered"]
    cname = {str(k): wt.CLASS_NAMES[k] for k in range(len(wt.CLASS_NAMES))} | {"covered": "covered"}
    for terr in TERR:
        out["rate"][terr] = {cname[k]: {**quote(draws[name][(terr, *CELL, k)], point[name][(terr, *CELL, k)]), "flights": int(len(cells[(terr, *CELL, k)]))}
                             for k in cls if (terr, *CELL, k) in point[name]}
    for num in ("HM", "LM"):
        r = {}
        for k in cls:
            a, b = (num, *CELL, k), ("LL", *CELL, k)
            if a in point[name] and b in point[name] and len(cells[a]) >= wt.MIN_FLIGHTS and len(cells[b]) >= wt.MIN_FLIGHTS:
                r[cname[k]] = quote(draws[name][a] / draws[name][b], point[name][a] / point[name][b])
        for ref in ("HM", "LL"):
            use, pt, dr = wa.standardised(S, name, point, draws, cells, num, CELL[0], CELL[1], ref)
            if pt is not None:
                r[f"at_{ref}_wind"] = {**quote(dr[0] / dr[1], pt[0] / pt[1]), "classes": [wt.CLASS_NAMES[k] for k in use]}
        out["ratio"][f"{num}/LL"] = r
    c = {t: draws[name][(t, *CELL, "covered")] for t in TERR}
    out["order_LL<LM<HM_share_of_draws"] = float(np.mean((c["LL"] < c["LM"]) & (c["LM"] < c["HM"])))
    out["ratio_above_1_share_of_draws"] = {f"{n}/LL": {k: float(np.mean(draws[name][(n, *CELL, k)] / draws[name][("LL", *CELL, k)] > 1)) for k in cls
                                                        if (n, *CELL, k) in point[name] and ("LL", *CELL, k) in point[name]} for n in ("HM", "LM")}
    return out


def analyse(df, t, tw, names, n_boot):
    """The blocks of the variants `names` on the flights of df with the weights tw (a pigeonhole object) over the table t."""
    air_like = pd.DataFrame({"flight_id": df["flight_id"].to_numpy(), "L_after_g": df["L_g1"].to_numpy(float)})
    rows = wa.rows_in(t, air_like)
    S = stat_set(df, names)
    cells = wa.build_cells(t, air_like, rows, courses=("open",), cohorts={"40-80km": COHORT_KM})
    point, draws = wa.draw_stats(S, cells, tw, rows, n_boot)
    return {n: variant_block(S, point, draws, cells, n) for n in names}, {"flights": {terr: int(len(cells[(terr, *CELL, "covered")])) for terr in TERR}}


def summary_scale(blocks):
    """Compact verdict lines of the wind-scale test: HM/LL at the HM wind and covered, per scale."""
    out = {}
    for s in SCALES:
        b = blocks[f"a{s:g}_W{W0:g}_T{THR0:g}"]
        out[f"x{s:g}"] = {"HM_rate": b["rate"]["HM"]["covered"], "LL_rate": b["rate"]["LL"]["covered"], "HM/LL_covered": b["ratio"]["HM/LL"]["covered"],
                          "HM/LL_at_HM_wind": b["ratio"]["HM/LL"].get("at_HM_wind"), "HM/LL_share_of_draws_above_1": b["ratio_above_1_share_of_draws"]["HM/LL"]}
    return out


def analysis(n_boot):
    w = wt.read_windows()
    t = wt.load_table(wt.flight_wind(w))
    df = read_cache()
    df = df[df["kind"] == "A"].copy()
    df["L_g1"] = df["L_g1"].astype(float)
    tw = rc.TwoWay(t, n_boot=n_boot)
    scale_names = [f"{f}{s:g}_W{W0:g}_T{THR0:g}" for f, s in FRAMES]
    det_names = [n for n, (f, s, W, thr) in VARIANTS.items() if s == 1.0]
    out_s = {"definition": "air-frame turn-back rate (per 100 km of the air route after departure) of the open flights of 40-80 km after departure with a wind estimate (relief80, dep3km), "
                           "wind of every window and the fallback multiplied by 0.8 / 1.0 / 1.2; HM/LL ratios covered (all wind classes), per class and standardised at the HM wind distribution "
                           "(wind_air.standardised); pigeonhole bootstrap pilots x days"}
    blocks, meta = analyse(df, t, tw, sorted(set(scale_names + det_names)), n_boot)
    out_s.update(meta)
    out_s["scales"] = {f"{f}{s:g}": blocks[f"{f}{s:g}_W{W0:g}_T{THR0:g}"] for f, s in FRAMES}
    out_s["summary"] = summary_scale(blocks)
    out_s["frozen_check"] = frozen_check(blocks)
    fz.stamp(out_s, "relief80, dep3km, open flights 40-80 km with a wind estimate: wind scale test")
    fz.out("deciding_wind_scale.json").write_text(json.dumps(out_s, indent=1))
    out_d = {"definition": "turn-back rate per 100 km after departure of the open flights of 40-80 km after departure with a wind estimate, ground and air (scale 1), detector chord W = 1500 / 3000 / 6000 m "
                           "(threshold 120 deg) and threshold 100 / 120 / 140 deg (W = 3000 m); merge distance = chord; HM/LL and LM/LL ratios as in deciding_wind_scale.json; pigeonhole bootstrap pilots x days",
             **meta, "variants": {n: {"frame": VARIANTS[n][0], "chord_m": VARIANTS[n][2], "thr_deg": VARIANTS[n][3], **blocks[n]} for n in det_names}}
    fz.stamp(out_d, "relief80, dep3km, open flights 40-80 km with a wind estimate: detector sensitivity")
    fz.out("deciding_detector_sens.json").write_text(json.dumps(out_d, indent=1))
    # take-off site bootstrap of the turn-back rates (default air and ground variants)
    names = [f"a1_W{W0:g}_T{THR0:g}", f"g1_W{W0:g}_T{THR0:g}"]
    out_t = {"definition": "air and ground turn-back rates of the open 40-80 km flights, HM/LL ratio, with three bootstrap schemes: pilots x days (the two-factor scheme of the earlier freeze, the baseline of this comparison), take-off site x days, pilots x take-off site "
                           f"(sites = clusters of take-offs within {dc.SITE_KM:g} km)", "schemes": {}}
    for sch, tws in dc.schemes(t, n_boot).items():
        b, _ = analyse(df, t, tws, names, n_boot)
        out_t["schemes"][sch] = {"factors": list(tws.sizes), **{n: {"rate": b[n]["rate"], "ratio": b[n]["ratio"]} for n in names}}
    fz.stamp(out_t, "relief80, dep3km, open flights 40-80 km with a wind estimate: take-off site bootstrap, turn-back rates",
             rewrite=False, scheme_comparison=True, factors=["scheme comparison, each two-factor: pilot x day, site x day, pilot x site"])
    fz.out("deciding_takeoff_rate.json").write_text(json.dumps(out_t, indent=1))
    print("done")


def frozen_check(blocks):
    """The scale-1 air rates against the frozen relief80_wind_air.json (same flights, same draws: values and bands must agree)."""
    f = json.loads((fz.PAPER_OUT / "freeze" / "relief80_wind_air.json").read_text())["cells"]
    b = blocks[f"a1_W{W0:g}_T{THR0:g}"]["rate"]
    out = {}
    for terr in TERR:
        for k in ("0-2", "2-3", "3-4", ">4", "covered"):
            if k in b[terr] and k in f[terr]["open"]["40-80km"]:
                q = f[terr]["open"]["40-80km"][k]["a_rate_per_100km"]
                out[f"{terr}/{k}"] = {"here": b[terr][k]["value"], "frozen": q["value"], "band_here": b[terr][k]["band"], "band_frozen": q["band"]}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("build", "analysis"), required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit-chunks", type=int)
    p.add_argument("--boots", type=int, default=fz.nboot(200))
    a = p.parse_args()
    if a.stage == "build":
        run_build(a.workers, a.limit_chunks)
    else:
        analysis(a.boots)


if __name__ == "__main__":
    main()
