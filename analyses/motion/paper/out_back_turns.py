"""Why do the way out and the way back of returned flights spread differently from open flights? Turn-backs and trimmed alpha*(tau).

Hypothesis: in high mountains returned flights turn like open ones and differ only through the turn at the farthest point (and partial returns); in lowland and low mountains
they zigzag along the whole route. Returned flights (rho < 0.2) are cut at their farthest fix from the take-off, as out_back.py (way out = departure -> farthest fix, way back =
farthest fix -> landing).

  rates   (a) turn-backs per 100 km of route of the way out and the way back of the returned flights, and of the open flights (after the departure, as RateTb of
          relief80dep_opening.json), per terrain: with no exclusion (a check against RateTb) and without the turn-backs within EXCL_KM (route arc length) of the farthest fix
          (the route within that distance leaves the denominator too). Coarse route and turn-backs of the cache chunks (arc position tb_s), farthest fix = the point of the
          coarse route farthest from its first point (selection_tests.cut_route). Pigeonhole bootstrap of the freeze (pilots x days x take-off sites, 1000 draws, 95%).
  pieces  (b) the way out with the last TRIM_KM of its route removed and the way back with the first TRIM_KM removed (route length along the 1 s pieces), per-piece sums as
          out_back.py, one pass over the returned flights
          -> relief80_extra/way_out_trim10_returned_dep3km_pieces_<cache>/ and way_back_trim10_.../   (resumable)
  alpha   opening_alpha.run_one per terrain on each folder (as out_back.py)
  json    out/freeze/relief80dep_out_back_turns.json: (a) and (b) with the open curve of relief80dep_opening.json; (b) says whether the trimmed curves stay inside the open band
          up to 9350 s
  figure  meetings/2026-12/motion_paper/fig/out_back_turns_slide.pdf: left (a) bars per terrain (open / way out / way back, turn-backs excluded), right (b) alpha*(tau) of
          high mountains (open, way out trimmed, way back trimmed)

    XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 3 uv run python -m analyses.motion.paper.out_back_turns --stage rates
    ... --stage pieces --workers 3 [--limit N]; --stage alpha; --stage json; --stage figure
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import resource
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import pieces as pc
from analyses.motion.decomposition import run_objects as ro, selection
from analyses.motion.paper import departure as dp
from analyses.motion.paper import opening, opening_alpha, out_back as ob
from analyses.motion.paper import run_dep3km as rd
from analyses.motion.paper import selection_tests as st
from analyses.motion.paper.departure_sample import read_flight
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
EXCL_KM, TRIM_KM = 5.0, 10.0
FOLDERS = {"way_out": opening.EXTRA / f"way_out_trim10_returned_dep3km_pieces_{ro.NAME}", "way_back": opening.EXTRA / f"way_back_trim10_returned_dep3km_pieces_{ro.NAME}"}
FZ = "_freeze" if fz.FREEZE else ""
OUT = fz.out("relief80dep_out_back_turns.json")
SLIDE = HERE.parents[2] / "meetings" / "2026-12" / "motion_paper" / "fig" / "out_back_turns_slide.pdf"
TERR, LONG = opening_alpha.TERR, opening_alpha.LONG  # lowland / low / high -> long names
RATE_TERR = {LONG[t]: t for t in TERR}
PARTS = ("open", "way_out", "way_back")
QUOTE_LAGS = (2760, 9350)  # s
N_BOOT = fz.nboot(200)


# --- (a) turn-back rates -------------------------------------------------------------------------------------------------------------------------

def far_arc(cs, cx, cy):
    """Arc position of the point of the coarse route farthest from its first point (the first one if tied), as selection_tests.cut_route."""
    return float(cs[int(np.argmax(np.hypot(cx - cx[0], cy - cy[0])))])


def part_counts(s_dep, s_far, L, tb_s, excl_m=EXCL_KM * 1e3):
    """Turn-backs and route length of the parts of one flight, as a dict (count, length in m):
    out / back: turn-backs at s_dep <= s < s_far (way out), s_far <= s <= L (way back), route lengths s_far - s_dep and L - s_far;
    out_ex / back_ex: the same without everything within excl_m of s_far (turn-backs strictly farther than excl_m on the route, and that stretch of route);
    whole: turn-backs at s >= s_dep over L - s_dep (what RateTb counts)."""
    tb = np.asarray(tb_s, float)
    n_out = int(((tb >= s_dep) & (tb < s_far)).sum())
    n_back = int((tb >= s_far).sum())
    return {"out": (n_out, s_far - s_dep), "back": (n_back, L - s_far),
            "out_ex": (int(((tb >= s_dep) & (tb < s_far - excl_m)).sum()), max(0.0, s_far - excl_m - s_dep)),
            "back_ex": (int((tb > s_far + excl_m).sum()), max(0.0, L - s_far - excl_m)),
            "whole": (int((tb >= s_dep).sum()), L - s_dep)}


KEYS = ("out", "back", "out_ex", "back_ex", "whole")


def flight_table():
    """DataFrame (rows of the departure table / cache order): flight_id, terrain, class, dep (bool), and n_<k>, L_<k> for the KEYS of part_counts (0 without departure)."""
    t = pd.read_parquet(dp.TABLE)
    fl = rc.load_flights(with_profile90=False)
    assert (fl["flight_id"].to_numpy() == t["flight_id"].to_numpy()).all()
    sdep = t["s_dep"].to_numpy(float)
    cols = {f"{p}_{k}": np.zeros(len(t)) for k in KEYS for p in ("n", "L")}
    row = 0
    for f in rc.chunk_files():
        z = np.load(f)
        oc, ot = np.r_[0, np.cumsum(z["n_coarse"])], None
        cs, cx, cy = (z[k].astype(float) for k in ("cs", "cx", "cy"))
        tb_s, tb_f = z["tb_s"].astype(float), z["tb_flight"]
        order = np.argsort(tb_f, kind="stable")
        tb_s, tb_f = tb_s[order], tb_f[order]
        bounds = np.searchsorted(tb_f, np.arange(len(z["i"]) + 1))
        for r in range(len(z["i"])):
            i = row + r
            if np.isnan(sdep[i]):
                continue
            a, b = oc[r], oc[r + 1]
            L = float(cs[b - 1])
            got = part_counts(sdep[i], far_arc(cs[a:b], cx[a:b], cy[a:b]), L, tb_s[bounds[r]:bounds[r + 1]])
            for k in KEYS:
                cols[f"n_{k}"][i], cols[f"L_{k}"][i] = got[k]
        row += len(z["i"])
    assert row == len(t)
    out = pd.concat([t[["flight_id", "terrain", "opening_class", "t_dep"]], pd.DataFrame(cols)], axis=1)
    out["dep"] = out["t_dep"].notna()
    return out, fl


def rate_table(d, fl, n_boot=None, seed=opening.SEED):
    """{terrain long name: {open/way_out/way_back: {excluded, all}}}: each a dict(per_100km, band, n_turnbacks, length_km, n_flights). open = flights of the class open, whole route
    after the departure; way out / back = returned flights, its part of the route. Band: pigeonhole bootstrap of the freeze (TwoWay on the flight table)."""
    tw = rc.TwoWay(fl, n_boot=n_boot or fz.nboot(200), seed=seed)
    groups = {}
    for t in TERR:
        name = LONG[t]
        base = (d["terrain"] == name).to_numpy() & d["dep"].to_numpy()
        ret, opn = base & (d["opening_class"] == "returned").to_numpy(), base & (d["opening_class"] == "open").to_numpy()
        groups[name] = {("open", "all"): (opn, "whole"), ("open", "excluded"): (opn, "whole"),
                        ("way_out", "all"): (ret, "out"), ("way_out", "excluded"): (ret, "out_ex"),
                        ("way_back", "all"): (ret, "back"), ("way_back", "excluded"): (ret, "back_ex")}
    n_b = tw.n_boot
    draws = {(name, k): np.empty(n_b) for name, g in groups.items() for k in g}
    arr = {k: (d[f"n_{k}"].to_numpy(float), d[f"L_{k}"].to_numpy(float)) for k in KEYS}
    for b in range(n_b):
        w = tw.w(b)
        for name, g in groups.items():
            for k, (m, key) in g.items():
                c, L = arr[key]
                draws[(name, k)][b] = rc.rate100(w[m] @ c[m], w[m] @ L[m])
    out = {}
    for name, g in groups.items():
        out[name] = {}
        for k, (m, key) in g.items():
            c, L = arr[key]
            part, kind = k
            lo, hi = fz.lo_hi(draws[(name, k)])
            out[name].setdefault(part, {})[kind] = {"per_100km": float(rc.rate100(c[m].sum(), L[m].sum())), "band": [lo, hi], "n_turnbacks": int(c[m].sum()),
                                                  "length_km": float(L[m].sum() / 1e3), "n_flights": int(m.sum())}
    return out


def stage_rates():
    d, fl = flight_table()
    return rate_table(d, fl)


# --- (b) trimmed pieces ---------------------------------------------------------------------------------------------------------------------------

def arcs(p):
    """Length (m) of each step between the fixes of a piece (1 s grid)."""
    return np.hypot(*np.diff(p["xy"], axis=0).T)


def trim_end(plist, m, min_len=pc.MIN_PIECE_S):
    """The pieces with the last m metres of route (arc along the 1 s fixes, over the pieces taken from the end) removed; a piece left under min_len fixes is dropped."""
    out, rem = list(plist), float(m)
    while out and rem > 0:
        p = out[-1]
        s = arcs(p)
        if s.sum() <= rem:
            rem -= s.sum()
            out.pop()
            continue
        j = int(np.searchsorted(np.cumsum(s[::-1]), rem)) + 1  # steps removed: the first j whose length reaches rem
        keep = len(p["xy"]) - j
        out[-1] = dict(p, xy=p["xy"][:keep], glide=p["glide"][:keep]) if keep >= min_len else None
        if out[-1] is None:
            out.pop()
        rem = 0.0
    return out


def trim_start(plist, m, min_len=pc.MIN_PIECE_S):
    """The pieces with the first m metres of route removed (as trim_end, from the start); the first piece that is cut gets its t0 moved."""
    out, rem = list(plist), float(m)
    while out and rem > 0:
        p = out[0]
        s = arcs(p)
        if s.sum() <= rem:
            rem -= s.sum()
            out.pop(0)
            continue
        j = int(np.searchsorted(np.cumsum(s), rem)) + 1
        out[0] = dict(p, t0=p["t0"] + j, xy=p["xy"][j:], glide=p["glide"][j:]) if len(p["xy"]) - j >= min_len else None
        if out[0] is None:
            out.pop(0)
        rem = 0.0
    return out


def part_records(row, got, part):
    """Decomposition records of the trimmed way out (last TRIM_KM removed) or way back (first TRIM_KM removed) of a flight (read_flight output)."""
    plist, t_first, t_dep_file, duration, shift = got
    if part == "way_out":
        cut = trim_end(st.cut_pieces(plist), TRIM_KM * 1e3)
    else:
        cut = trim_start(ob.cut_pieces_back(plist), TRIM_KM * 1e3)
    return rd.flight_records(row, cut, t_dep_file)[0]


def process_chunk(job):
    name, rows = job
    start = time.time()
    runs = ro.read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    recs, n_err = {p: [] for p in FOLDERS}, 0
    for row in rows.itertuples():
        try:
            got = read_flight(row, runs.get(row.flight_id, empty))
            if got is not None:
                for p in FOLDERS:
                    recs[p] += part_records(row, got, p)
        except Exception as e:
            n_err += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    for p, folder in FOLDERS.items():
        sd = dict.fromkeys(ro.STATS, 0.0)
        sd.update(flights=len(rows), errors=n_err, pieces=len(recs[p]), kept=len(recs[p]), maxrss_mb=rss)
        ro.save(folder / name, recs[p], sd, True)  # the way-back file is written last: its existence marks the chunk as done
    return name, len(rows), len(recs["way_out"]), len(recs["way_back"]), n_err, time.time() - start, rss


def stage_pieces(workers, limit=None):
    for f in FOLDERS.values():
        f.mkdir(parents=True, exist_ok=True)
    allj = ob.jobs()
    todo = [j for j in allj if not (FOLDERS["way_back"] / j[0]).exists()][:limit]
    print(f"{len(allj)} chunks, {sum(len(j[1]) for j in allj)} returned flights, {len(todo)} chunks to do, {workers} workers -> {FOLDERS['way_out'].parent}", flush=True)
    t0 = time.time()
    with Pool(workers, initializer=ob.init) as pool:
        for k, (name, n, po, pb, e, sec, rss) in enumerate(pool.imap_unordered(process_chunk, todo), 1):
            print(f"{name}: {n} flights, {po} out / {pb} back pieces, {e} errors, {sec:.0f} s, peak {rss:.0f} MB; {k}/{len(todo)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    if not limit:
        for p, folder in FOLDERS.items():
            (folder / "PARAMETERS.md").write_text(
                f"# {folder.name}\n\nWritten by `analyses/motion/paper/out_back_turns.py --stage pieces` ({time.strftime('%Y-%m-%d')}). Same flights, chunks and sums as "
                f"`{ob.FOLDERS[p].name}` (out_back.py), but "
                + (f"the last {TRIM_KM:g} km of route of the WAY OUT (before the farthest fix) are removed" if p == "way_out" else
                   f"the first {TRIM_KM:g} km of route of the WAY BACK (after the farthest fix) are removed")
                + " (route length along the 1 s fixes, over the pieces; a piece left under 30 fixes is dropped); the departure cut is applied afterwards.\n")


def stage_alpha(only=None):
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    labels = opening_alpha.class_labels()
    for part, folder in FOLDERS.items():
        if only and part != only:
            continue
        chunks = sorted(folder.glob("chunk_*.npz"))
        res_dir = folder / f"opening_decomposition{FZ}"
        res_dir.mkdir(exist_ok=True)
        for t in TERR:
            f = res_dir / f"{t}_returned.json"
            if f.exists():
                continue
            res = opening_alpha.run_one(f"{t}/returned", labels, chunks, takeoff)
            f.write_text(json.dumps(res))
            print(f"{part} {t}/returned: {len(chunks)} chunks, {res['counts']['flights']} flights, {res['counts']['pieces']} pieces, {res['seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB", flush=True)


# --- json -----------------------------------------------------------------------------------------------------------------------------------------

def inside(curve, open_curve):
    """Up to 9350 s: share of the lags of `curve` whose value is inside the band of `open_curve` (same lags), whether all are, and the first lag outside (None if none)."""
    ol = {l: i for i, l in enumerate(open_curve["lags"])}
    rows = [(l, v, ol[l]) for l, v in zip(curve["lags"], curve["alpha"]["value"]) if l in ol and l <= QUOTE_LAGS[-1]]
    flags = [open_curve["alpha"]["band"][0][i] <= v <= open_curve["alpha"]["band"][1][i] for _, v, i in rows]
    first = next((int(l) for (l, _, _), f in zip(rows, flags) if not f), None)
    return {"n_lags": len(flags), "share_inside": float(np.mean(flags)) if flags else None, "all_inside": bool(all(flags)) if flags else None, "first_lag_outside_s": first,
            "last_lag_s": int(rows[-1][0]) if rows else None}


def stage_json(rates):
    op = json.loads(ob.OPENING_JSON.read_text())
    res = {"params": {"cut": "returned flights (rho < 0.2) cut at the farthest fix from the take-off (out_back.py): way out = departure to that fix, way back = that fix to the landing; "
                             "open = whole flights (rho > 0.8) after the departure",
                      "rates": f"turn-backs per 100 km of route; 'excluded' leaves out the turn-backs within {EXCL_KM:g} km (coarse-route arc length) of the farthest fix and that stretch of route "
                               "(both sides of it); 'all' = no exclusion (out + back = RateTb of relief80dep_opening.json, check); open flights: whole route after the departure",
                      "rates_bootstrap": fz.label("pigeonhole bootstrap, pilots x days, 95% band") , "n_boot": int(N_BOOT),
                      "trim": f"alpha*: way out without its last {TRIM_KM:g} km of route, way back without its first {TRIM_KM:g} km (arc along the 1 s fixes)",
                      "alpha": "alpha*(tau) of the flight (chained estimator, chain stopped before the first lag with fewer than 100 flights), pigeonhole bootstrap, 95% band; as out_back.py",
                      "lags_quoted_s": list(QUOTE_LAGS), "inside": f"share of the lags up to {QUOTE_LAGS[-1]} s where the trimmed value is inside the band of the open curve"},
           "terrains": {}}
    for t in TERR:
        name = LONG[t]
        o = op["alpha"][f"{name}/open"]
        block = {"open": ob.block(o["lags"], o["alpha_series"]["flight"], o["flights_at_lag"], o["counts"])}
        for part in ("way_out", "way_back"):
            dec = json.loads((FOLDERS[part] / f"opening_decomposition{FZ}" / f"{t}_returned.json").read_text())
            block[part] = ob.from_decomposition(dec)
        for part in ("way_out", "way_back"):
            block[part]["at"] = {str(l): ob.at(block[part]["lags"], block[part]["alpha"], block[part]["flights_at_lag"], l) for l in QUOTE_LAGS}
            block[part]["inside_open_band"] = inside(block[part], block["open"])
        block["open"]["at"] = {str(l): ob.at(block["open"]["lags"], block["open"]["alpha"], block["open"]["flights_at_lag"], l) for l in QUOTE_LAGS}
        res["terrains"][name] = {"alpha": block, "rates": rates[name]}
    fz.stamp(res, "relief80, routes after the departure cut (dep3km); returned flights split at the farthest fix; turn-back rates and trimmed alpha*")
    OUT.write_text(json.dumps(ob.nan_to_none(res), indent=1))
    print("->", OUT, flush=True)


# --- figure ---------------------------------------------------------------------------------------------------------------------------------------

def stage_figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from analyses.motion.paper import figures_v7 as fv
    from common import palette

    data = json.loads(OUT.read_text())["terrains"]
    size = 11
    plt.rcParams.update({"font.size": size, "axes.labelsize": size, "xtick.labelsize": size, "ytick.labelsize": size, "legend.fontsize": size - 1, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.7, "savefig.bbox": "tight", "mathtext.default": "regular", "pdf.fonttype": 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.6), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.28})
    hatch = {"open": None, "way_out": "///", "way_back": "..."}
    w = 0.26
    for i, t in enumerate(TERR):
        col = palette.TERRAIN[t]
        for j, part in enumerate(PARTS):
            r = data[LONG[t]]["rates"][part]["excluded"]
            x = i + (j - 1) * (w + 0.02)
            a.bar(x, r["per_100km"], w, color=col, edgecolor="black", lw=0.7, hatch=hatch[part], alpha=0.9 if part == "open" else 0.75)
            a.errorbar(x, r["per_100km"], yerr=[[r["per_100km"] - r["band"][0]], [r["band"][1] - r["per_100km"]]], color="black", lw=1.1, capsize=3)
    a.set_xticks(range(3))
    a.set_xticklabels(["lowland", "low mountains", "high mountains"])
    a.set_ylabel(f"turn-backs per 100 km\n(without {EXCL_KM:g} km around the farthest fix)")
    a.legend(handles=[Patch(facecolor="0.75", edgecolor="black", hatch=hatch[p], label=l) for p, l in zip(PARTS, ("open flights", "returned, way out", "returned, way back"))],
             frameon=False, loc="upper right")
    a.set_title("(a) turn-back rate", loc="left", fontsize=size)
    d = data[LONG["high"]]["alpha"]
    col = palette.TERRAIN["high"]
    spec = {"open": ("-", "open flights"), "way_out": ("--", f"way out, last {TRIM_KM:g} km removed"), "way_back": (":", f"way back, first {TRIM_KM:g} km removed")}
    for part in PARTS:
        c = d[part]
        lo, hi = c["alpha"]["band"]
        fv.band_curve(b, c["lags"], c["alpha"]["value"], lo, hi, col, spec[part][0], lw=2.2, label=spec[part][1])
    for y, text in ((1.0, "ballistic"), (0.5, "diffusion")):
        b.axhline(y, color="0.45", lw=0.8, ls=(0, (4, 3)), zorder=0)
        b.text(11, y + 0.015, text, fontsize=size - 1, color="0.35", va="bottom", ha="left")
    b.set_xscale("log")
    b.set_xlim(10, 3e4)
    b.set_ylim(0.1, 1.08)
    fv.plain_log_ticks(b.xaxis)
    b.set_xlabel(r"lag $\tau$ (s)")
    b.set_ylabel(r"$\alpha^*(\tau)$, high mountains")
    b.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.0), handlelength=2.6)
    b.set_title("(b) trimmed way out and way back", loc="left", fontsize=size)
    SLIDE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SLIDE)
    plt.close(fig)
    print("->", SLIDE, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("rates", "pieces", "alpha", "json", "figure"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--part", choices=tuple(FOLDERS))
    a = ap.parse_args()
    if a.stage == "rates":
        t0 = time.time()
        r = stage_rates()
        f = OUT.with_name("relief80dep_out_back_turns_rates.json")
        f.write_text(json.dumps(r, indent=1))
        print("->", f, f"{time.time() - t0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f} MB", flush=True)
    elif a.stage == "pieces":
        stage_pieces(a.workers, a.limit)
    elif a.stage == "alpha":
        stage_alpha(a.part)
    elif a.stage == "json":
        stage_json(json.loads(OUT.with_name("relief80dep_out_back_turns_rates.json").read_text()))
    else:
        stage_figure()


if __name__ == "__main__":
    main()
