"""Way out and way back of the returned flights against the open flights: alpha*(tau) as a full curve per terrain.

Returned flights (rho < 0.2: they land near the take-off) are split at their farthest fix from the take-off (the first fix of the first piece, as selection_tests.cut_pieces)
into the WAY OUT (departure -> farthest fix) and the WAY BACK (farthest fix -> landing). The question: do the way out and the way back each spread like an open flight (rho > 0.8)?

  pieces   per-piece sums of both parts of every returned flight of every terrain, in one pass over the flights of each chunk of the dep3km decomposition cache (same flights,
           chunks, sums as relief80dep_selection.py): way out = selection_tests.cut_pieces then departure.cut_piece (as run_dep3km.flight_records); way back = the piece that holds
           the farthest fix cut to start there (fix included, a stub under 30 fixes dropped), every later piece whole; the departure cut is a no-op there (the farthest fix is beyond
           3 km) and a flight outside the departure population has no pieces, as for the way out
           -> relief80_extra/way_out_returned_dep3km_pieces_<cache>/chunk_*.npz and .../way_back_returned_dep3km_pieces_<cache>/chunk_*.npz   (resumable)
  alpha    opening_alpha.run_one per terrain on each folder (class returned, pieces of at least one glide, support 0.8, bootstrap of the freeze) -> <folder>/opening_decomposition[_freeze]/<terrain>_returned.json
  json     out/freeze/relief80dep_out_back.json: per terrain, `open` (whole flight after departure, copied from relief80dep_opening.json), `way_out` and `way_back`: lags,
           flights_at_lag, alpha {value, band} (the whole series, chain stopped before the first lag with < 100 flights), alpha at 1000 and 2760 s, counts; for the way back
           the first lag where alpha* < 1/2 (null if never); basis (all returned flights of the terrain); the comparison with relief80dep_selection.json
  figure   out/freeze/figures/out_back.{pdf,png} (three panels, one per terrain) and meetings/2026-12/motion_paper/fig/out_back_slide.pdf (wide and low)

    XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 1.5 uv run python -m analyses.motion.paper.out_back --stage pieces --workers 3
    (then --stage alpha, --stage json, --stage figure; the figure and the json need no pieces once the alpha JSONs exist)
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
from analyses.motion.paper import opening, opening_alpha
from analyses.motion.paper import run_dep3km as rd
from analyses.motion.paper import selection_tests as st
from analyses.motion.paper.departure_sample import read_flight

assert selection.MODE == "relief80" and selection.DEP == "dep3km", "run with MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km"
HERE = Path(__file__).parent
EXTRA = opening.EXTRA
FOLDERS = {"way_out": EXTRA / f"way_out_returned_dep3km_pieces_{ro.NAME}", "way_back": EXTRA / f"way_back_returned_dep3km_pieces_{ro.NAME}"}
FZ = "_freeze" if fz.FREEZE else ""
OUT = fz.out("relief80dep_out_back.json")
OPENING_JSON = HERE / "out" / "freeze" / "relief80dep_opening.json"
SELECTION_JSON = HERE / "out" / "freeze" / "relief80dep_selection.json"
SLIDE = HERE.parents[2] / "meetings" / "2026-12" / "motion_paper" / "fig" / "out_back_slide.pdf"
TERR, LONG = opening_alpha.TERR, opening_alpha.LONG
PARTS = ("open", "way_out", "way_back")
MIN_FLIGHTS = 100  # a curve ends at its last lag with this many flights (aggregate.MIN_FLIGHTS)
QUOTE_LAGS = (1000, 2760)  # s; 2760 = the lag of the 3000 s target


# --- the cut ---------------------------------------------------------------------------------------------------------------------------

def farthest(found):
    """(index of the piece, index of the fix) of the fix farthest from the first fix of the first piece (pieces sorted by t0), as selection_tests.cut_pieces."""
    o = found[0]["xy"][0]
    best_j, best_k, best_d = 0, 0, -1.0
    for j, p in enumerate(found):
        d = np.hypot(p["xy"][:, 0] - o[0], p["xy"][:, 1] - o[1])
        k = int(np.argmax(d))
        if d[k] > best_d:
            best_j, best_k, best_d = j, k, float(d[k])
    return best_j, best_k


def cut_pieces_back(found):
    """The pieces (dicts with t0, xy, glide, on a 1 s grid) of a flight from its farthest fix from the take-off to its end: the piece that holds the fix cut to start there (the
    fix included, as the way out ends on it; dropped if under pieces.MIN_PIECE_S fixes are left), every later piece whole."""
    if not found:
        return found
    found = sorted(found, key=lambda p: p["t0"])
    j, k = farthest(found)
    p = found[j]
    first = dict(p, t0=p["t0"] + k, xy=p["xy"][k:], glide=p["glide"][k:])
    out = [first] if len(first["xy"]) >= pc.MIN_PIECE_S else []
    return out + found[j + 1:]


def part_records(row, got, part):
    """Decomposition records of the pieces of `part` ('way_out' or 'way_back') of a flight (read_flight output); the departure cut as run_dep3km.flight_records."""
    plist, t_first, t_dep_file, duration, shift = got
    cut = st.cut_pieces(plist) if part == "way_out" else cut_pieces_back(plist)
    rec_d, _, n_cut = rd.flight_records(row, cut, t_dep_file)
    return rec_d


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


def init():
    rd.init(False)


def jobs():
    table, _ = selection.selected()
    op = pd.read_parquet(opening.TABLE, columns=["flight_id", "opening_class"]).set_index("flight_id")
    want = op.index[op["opening_class"] == "returned"]
    out = [(f"chunk_{i:05d}.npz", table.iloc[a:a + ro.CHUNK]) for i, a in enumerate(range(0, len(table), ro.CHUNK))]
    out = [(n, r[r["flight_id"].isin(want)]) for n, r in out]
    return [j for j in out if len(j[1])]


def stage_pieces(workers, limit=None):
    for f in FOLDERS.values():
        f.mkdir(parents=True, exist_ok=True)
    allj = jobs()
    todo = [j for j in allj if not (FOLDERS["way_back"] / j[0]).exists()][:limit]
    print(f"{len(allj)} chunks, {sum(len(j[1]) for j in allj)} returned flights, {len(todo)} chunks to do, {workers} workers -> {FOLDERS['way_out'].parent}", flush=True)
    t0 = time.time()
    with Pool(workers, initializer=init) as pool:
        for k, (name, n, po, pb, e, sec, rss) in enumerate(pool.imap_unordered(process_chunk, todo), 1):
            print(f"{name}: {n} flights, {po} out / {pb} back pieces, {e} errors, {sec:.0f} s, peak {rss:.0f} MB; {k}/{len(todo)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    if not limit:
        for p, folder in FOLDERS.items():
            (folder / "PARAMETERS.md").write_text(
                f"# {folder.name}\n\nWritten by `analyses/motion/paper/out_back.py --stage pieces` ({time.strftime('%Y-%m-%d')}). Every chunk of the dep3km decomposition cache "
                f"`{ro.CACHE / ro.NAME}` (same flights, chunks, sums), only the returned flights (rho < 0.2, `opening_rho02_08.parquet`) of all three terrains. Each flight is cut at the "
                "fix farthest from its take-off (the first fix of its first piece, `selection_tests.cut_pieces`): "
                + ("this folder holds the WAY OUT, from the departure (3 km from the first fix) to that fix (`selection_tests.cut_pieces`, then `departure.cut_piece`; "
                   "pieces under 30 fixes dropped)." if p == "way_out" else
                   "this folder holds the WAY BACK, from that fix to the end of the flight (`out_back.cut_pieces_back`: the piece with the fix cut to start there, later pieces whole; "
                   "pieces under 30 fixes dropped; a flight outside the departure population has no pieces, as for the way out).")
                + "\n")


# --- alpha* ----------------------------------------------------------------------------------------------------------------------------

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


# --- json ------------------------------------------------------------------------------------------------------------------------------

def at(lags, series, flights, lag):
    """{lag, value, band, flights} of an alpha* series ({"value", "band": [lo list, hi list]}) at `lag`, or None if the series stops before it."""
    if lag not in lags:
        return None
    i = list(lags).index(lag)
    return {"lag": int(lag), "value": series["value"][i], "band": [series["band"][0][i], series["band"][1][i]], "flights": int(flights[i])}


def clean(x):
    """A list of numbers with None for a missing one, as floats with NaN."""
    return [float("nan") if v is None else float(v) for v in x]


def block(lags, series, flights, counts):
    """One part of one terrain: the whole curve (lags with at least MIN_FLIGHTS flights), its values at QUOTE_LAGS and the first lag under 1/2."""
    keep = [i for i, n in enumerate(flights) if n >= MIN_FLIGHTS]
    lags, flights = [lags[i] for i in keep], [flights[i] for i in keep]
    series = {"value": [clean(series["value"])[i] for i in keep], "band": [[clean(b)[i] for i in keep] for b in series["band"]]}
    below = next((int(l) for l, v in zip(lags, series["value"]) if v < 0.5), None)
    return {"lags": [int(x) for x in lags], "flights_at_lag": [int(x) for x in flights], "alpha": series,
            "at": {str(l): at(lags, series, flights, l) for l in QUOTE_LAGS}, "below_half_lag_s": below, "counts": {"flights": counts["flights"], "pieces": counts["pieces"]}}


def from_decomposition(dec):
    ch = dec["chain"]
    return block(ch["lags"], ch["alpha"]["flight"], ch["flights"], dec["counts"])


def nan_to_none(x):
    """The object with every NaN float replaced by None (strict JSON)."""
    if isinstance(x, float):
        return None if x != x else x
    if isinstance(x, dict):
        return {k: nan_to_none(v) for k, v in x.items()}
    if isinstance(x, list):
        return [nan_to_none(v) for v in x]
    return x


def stage_json():
    op = json.loads(OPENING_JSON.read_text())
    sel = json.loads(SELECTION_JSON.read_text())["alpha"]
    res = {"params": {"cut": "returned flights (rho < 0.2, class of the whole flight) cut at the fix farthest from the take-off: way out = departure (3 km) to that fix, way back = that fix to the landing; "
                             "open = whole flights (rho > 0.8) after the departure",
                      "basis": "every returned flight of the terrain (way out and way back); every open flight (relief80dep_opening.json)",
                      "alpha": "alpha*(tau) of the flight (the chained estimator, chain stopped before the first lag with fewer than 100 flights), pigeonhole bootstrap, 95% band",
                      "lags_quoted_s": list(QUOTE_LAGS), "lag_2760": "the lag of the 3000 s target",
                      "below_half_lag_s": "first lag where alpha* of the way back is under 1/2, null if the curve never gets there"},
           "terrains": {}}
    for t in TERR:
        name = LONG[t]
        o = op["alpha"][f"{name}/open"]
        res["terrains"][name] = {"open": block(o["lags"], o["alpha_series"]["flight"], o["flights_at_lag"], o["counts"])}
        for part in ("way_out", "way_back"):
            dec = json.loads((FOLDERS[part] / f"opening_decomposition{FZ}" / f"{t}_returned.json").read_text())
            res["terrains"][name][part] = from_decomposition(dec)
        # the way out against the outward part of relief80dep_selection.json (20% sample for high mountains)
        s = sel[f"{name}/returned"]["cut"]
        res["terrains"][name]["selection_check"] = {"basis_selection_json": s["basis"], "outward": {k: {"lag": s["outward"][k]["lag"], "value": s["outward"][k]["value"], "band": s["outward"][k]["band"],
                                                                                                         "flights": s["outward"][k]["flights"]} for k in ("1000", "3000")}}
    fz.stamp(res, "relief80, routes after the departure cut (dep3km); returned flights split at the farthest fix from the take-off")
    OUT.write_text(json.dumps(nan_to_none(res), indent=1))
    print("->", OUT, flush=True)


# --- figures ---------------------------------------------------------------------------------------------------------------------------

def stage_figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from analyses.motion import figstyle as fs
    from analyses.motion.paper import figures_v7 as fv
    from common import palette

    data = json.loads(OUT.read_text())["terrains"]
    styles = {"open": ("-", "open flights, whole"), "way_out": ("--", "returned, way out"), "way_back": (":", "returned, way back")}

    def draw(fig, axes, size, legend_ax):
        for ax, t in zip(axes, TERR):
            d = data[LONG[t]]
            col = palette.TERRAIN[t] if t in palette.TERRAIN else palette.TERRAIN[LONG[t]]
            for part in PARTS:
                lags = np.array(d[part]["lags"], float)
                v = np.array(d[part]["alpha"]["value"], float)
                lo, hi = (np.array(x, float) for x in d[part]["alpha"]["band"])
                fv.band_curve(ax, lags, v, lo, hi, col, styles[part][0], lw=1.6 if part != "way_back" else 2.0)
            for y, text in ((1.0, "ballistic"), (0.5, "diffusion")):
                ax.axhline(y, color="0.45", lw=0.8, ls=(0, (4, 3)), zorder=0)
                ax.text(11, y + 0.015, text, fontsize=size - 1, color="0.35", va="bottom", ha="left")
            ax.set_xscale("log")
            ax.set_xlim(10, 3e4)
            ax.set_ylim(0.1, 1.08)
            ax.set_xlabel(r"lag $\tau$ (s)")
            fv.plain_log_ticks(ax.xaxis)
            ax.set_title(LONG[t], color=col, fontsize=size + 1)
        axes[0].set_ylabel(r"$\alpha^*(\tau)$")
        handles = [Line2D([], [], color="0.2", ls=styles[p][0], lw=1.8, label=styles[p][1]) for p in PARTS]
        legend_ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.02), frameon=False, fontsize=size - 0.5, handlelength=2.6)

    with plt.rc_context(fs.rc(7.5)):
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
        draw(fig, axes, 7.5, axes[0])
        for ax, l in zip(axes, "abc"):
            fs.letter(ax, l)
        fig.subplots_adjust(wspace=0.08)
        fv.save(fig, "out_back")
    with plt.rc_context(fs.rc(11)):
        fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.0), sharey=True)
        draw(fig, axes, 11, axes[0])
        fig.subplots_adjust(wspace=0.08)
        SLIDE.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(SLIDE, bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("pieces", "alpha", "json", "figure"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--part", choices=tuple(FOLDERS), help="stage alpha: only this part (the two parts can run side by side)")
    a = ap.parse_args()
    {"pieces": lambda: stage_pieces(a.workers, a.limit), "alpha": lambda: stage_alpha(a.part), "json": stage_json, "figure": stage_figure}[a.stage]()


if __name__ == "__main__":
    main()
