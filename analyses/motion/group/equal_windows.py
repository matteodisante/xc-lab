"""Symmetric control of the group effect on alpha*: G, A and S pass through the same cut into windows of equal length.

matched.py compares G with A* windows taken from longer A stretches, which are straighter, so that control is biased against G. Here, for each L in LS, every
natural stretch (S, A and G) with T >= L gives ONE window of exactly L seconds at a seeded random position inside it (one window per stretch: the weight of a
stretch in alpha.py, so a flight weighs as many times as it has long stretches). alpha* of the windows is the chained MSD of step 1 with the 90% pilot x block
bootstrap of alpha.py, so its lags stop at 0.8 L (a window enters the lag tau when L >= tau / 0.8).

Designs, for each L and subset (terrain, terrain x opening class, the two massifs of high mountains):
  paired    only the flights with at least one G window and one A window of that L (primary): G - A
  all       every window: G - A, A - S (S windows come from the solo flights of the same subset)
  paired w  paired G - A again with the A windows reweighted to the position distribution of the G windows (deciles of G): does the position in the flight matter?
Position of a window = (middle - first start) / (last end - first start) over the stretches of its flight in the cache (the post-departure span).

Stages (resumable; the heavy one reads the tracks again, with the machinery of matched.py):
  plan      one window per stretch with T >= L -> <EQUAL>/plan.npz
  windows   per flight: the sums of its windows -> <EQUAL>/chunk_*.npz
  analyze   alpha* and gaps, out/relief80_groups_equal.json

    common/memguard.sh 1 uv run python -m analyses.motion.group.equal_windows --stage plan
    common/memguard.sh 4 uv run python -m analyses.motion.group.equal_windows --stage windows --workers 7
    common/memguard.sh 4 uv run python -m analyses.motion.group.equal_windows --stage analyze
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import aggregate, selection, sums, twoway
from analyses.motion.group import load, matched, run_group, summary_sag
from analyses.motion.group import populations as pop

HERE = Path(__file__).parent
SEED = 20261211
LS = (1000, 2000, 4000)  # s, window lengths
NAME = run_group.NAME
EQUAL = run_group.CACHE / f"equal_{NAME}_seed{SEED}_L{'-'.join(map(str, LS))}"
PLAN = EQUAL / "plan.npz"
OUT = HERE / "out" / ("freeze" if fz.FREEZE else "") / "relief80_groups_equal.json"  # the number freeze (XC_FREEZE=1) writes to out/freeze/
CHUNK = matched.CHUNK
TERRAINS = matched.TERRAINS
OBJECTS = matched.OBJECTS
OBJ_NAMES = tuple(o for o, _ in OBJECTS)
REGIONS = ("alps", "pyrenees")
PEAK_FROM = 250  # s; the peak of a gap is searched from this lag to 0.8 L (shorter lags are not in question)
DECILES = 10
DESIGNS = ("paired", "all", "paired_w")


# --- the stretches and the plan -------------------------------------------------------------------------------------------------------

def read_stretches(files=None):
    """matched.read_stretches (copied) with the massif of high mountains ('alps', 'pyrenees', else 'other') of each stretch."""
    m = matched.read_stretches(files)
    ranges = selection.piece_ranges(load.STEP1 / load.STEP1_NAME)
    label = pd.Series(ranges["range"].to_numpy(), index=ranges["flight_id"].to_numpy(np.int64) * load.PIECE_KEY + ranges["piece"].to_numpy(np.int64))
    key = m["flight_id"].astype(np.int64) * load.PIECE_KEY + m["piece"].astype(np.int64)
    part = pd.Series(label.reindex(key).to_numpy()).str.split("/")
    m["region"] = part.str[1].where(part.str[0] == "high", "other").to_numpy()
    return m


def subset_masks(m):
    """{name: boolean mask over the stretches}: each terrain, each terrain x class (returned, open), and the massifs of high mountains."""
    out = matched.subset_masks(m)
    for r in REGIONS:
        out[f"high_{r}"] = (m["terrain"] == "high") & (m["region"] == r)
    return out


def make_plan(m, seed=SEED, Ls=LS):
    """One window of L seconds in every stretch with T >= L, at a seeded random start inside it (whole seconds): arrays L, row (of the stretch), start, flight, win_id."""
    out = {k: [] for k in ("L", "row", "start")}
    for L in Ls:
        rng = np.random.default_rng([seed, L])
        rows = np.flatnonzero(m["T"] >= L)
        start = matched.clip_window(m["t0"][rows] + rng.random(len(rows)) * (m["T"][rows] - L), m["t0"][rows], m["T"][rows], L)
        out["L"].append(np.full(len(rows), L))
        out["row"].append(rows)
        out["start"].append(start)
    plan = {k: np.concatenate(v) for k, v in out.items()}
    plan["win_id"] = np.arange(len(plan["L"]))
    plan["flight"] = m["flight_id"][plan["row"]]
    return plan


def position(plan, m):
    """Position of the middle of each window in the post-departure span of its flight."""
    r = plan["row"]
    return (plan["start"] + plan["L"] / 2 - m["a"][r]) / (m["b"][r] - m["a"][r])


def stage_plan():
    m = read_stretches()
    plan = make_plan(m)
    EQUAL.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PLAN, **plan, read_flights=np.unique(plan["flight"]))
    print(json.dumps({"windows": {int(L): int((plan["L"] == L).sum()) for L in LS}, "flights_to_read": int(np.unique(plan["flight"]).size)}))


# --- the windows ----------------------------------------------------------------------------------------------------------------------

def stage_windows(workers, sample):
    plan = dict(np.load(PLAN))
    table, _ = selection.selected()
    table = table.set_index("flight_id", drop=False)
    flights = plan["read_flights"]
    flights = flights[np.isin(flights, table.index)]
    by_flight = {}
    for w, fl, s, L in zip(plan["win_id"], plan["flight"], plan["start"], plan["L"]):
        by_flight.setdefault(int(fl), []).append((int(w), float(s), float(L)))
    jobs = []
    for i, a in enumerate(range(0, len(flights), CHUNK)):
        ids = flights[a:a + CHUNK]
        jobs.append((EQUAL / f"chunk_{i:05d}.npz", table.loc[ids].reset_index(drop=True), {int(f): by_flight.get(int(f), []) for f in ids}))
    todo = [j for j in jobs if not j[0].exists()]
    if sample:
        todo = todo[:sample]
    print(f"{len(flights)} flights, {len(jobs)} chunks, {len(todo)} to do, {workers} workers -> {EQUAL}", flush=True)
    t0 = time.time()
    if workers == 1:
        results, pool = map(matched.process_job, todo), None
    else:
        pool = Pool(workers)
        results = pool.imap_unordered(matched.process_job, todo)
    for k, (name, nf, nw, s) in enumerate(results, 1):
        print(f"{name}: {nf} flights, {nw} windows, {s:.0f} s; {k}/{len(todo)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()
    files = sorted(EQUAL.glob("chunk_*.npz"))
    if len(files) == len(jobs):
        z = [np.load(f) for f in files]
        write_parameters({"chunks": len(files), "windows": int(sum(len(x["win_id"]) for x in z)), "flights_read": int(sum(len(x["fl_id"]) for x in z)),
                          "errors": int(sum(x["stat_errors"] for x in z)), "cpu_hours": float(sum(x["stat_seconds"] for x in z) / 3600)})


def write_parameters(tot):
    dirty = " (uncommitted changes)" if matched.git(run_group.LAB, "status", "--porcelain", "--untracked-files=no") else ""
    (EQUAL / "PARAMETERS.md").write_text(f"""# Equal-length windows of S, A and G for the symmetric control of the group effect

Written by `xc-lab/analyses/motion/group/equal_windows.py --stage windows` on {time.strftime("%Y-%m-%d %H:%M")}; xc-lab `{matched.git(run_group.LAB, "rev-parse", "--short", "HEAD")}`{dirty}.

- **Source.** The group cache `{run_group.CACHE / NAME}` (stretches S, A, G of the departure-cut pieces).
- **Plan.** `plan.npz` (seed {SEED}): for each L in {LS} s, one window of exactly L seconds at a seeded random start inside every stretch (S, A and G) with T >= L.
- **Files.** `chunk_<n>.npz`, {CHUNK} flights each: as the chunks of `matched_*` (win_id = row of the plan, flight_id, T = L, n, sum2, sum2_flight, sum2_route over `sums.LAGS`,
  n_glides, fl_id, fl_t_dmax). A window with no route or no glide is absent.
- **Run.** {json.dumps(tot)}.
""")


def read_windows(plan):
    """The windows of the chunks as arrays over the rows of the plan (flight_id, T, n, sum2 as (windows, objects, lags); the ones with no sums have ok False)."""
    P, K = len(plan["L"]), len(sums.LAGS)
    d = {"flight_id": np.zeros(P, np.int64), "T": np.zeros(P), "n": np.zeros((P, K), np.int32), "sum2": np.zeros((P, len(OBJECTS), K)), "ok": np.zeros(P, bool)}
    for f in sorted(EQUAL.glob("chunk_*.npz")):
        z = np.load(f)
        w = z["win_id"]
        d["flight_id"][w], d["T"][w], d["n"][w], d["ok"][w] = z["flight_id"], z["T"], z["n"], True
        d["sum2"][w] = np.stack([z[a] for _, a in OBJECTS], 1)
    return d


# --- the analysis ---------------------------------------------------------------------------------------------------------------------

def decile_weights(pos_g, pos_a, deciles=DECILES):
    """Weight of each A window so that the A windows follow the position distribution of the G windows: the edges are the deciles of `pos_g`, the weight of a decile
    is (share of G) / (share of A), 0 where there are no A windows. Returns (weights of pos_a, edges)."""
    edges = np.quantile(pos_g, np.linspace(0, 1, deciles + 1)[1:-1])
    g = np.bincount(np.searchsorted(edges, pos_g, side="right"), minlength=deciles) / len(pos_g)
    a = np.bincount(np.searchsorted(edges, pos_a, side="right"), minlength=deciles) / len(pos_a)
    w = np.divide(g, a, out=np.zeros(deciles), where=a > 0)
    return w[np.searchsorted(edges, pos_a, side="right")], edges


def alphas(d, meta, groups, weights=None):
    """alpha* (draws, lags, objects) of each group of windows of one L. `d`: the windows (matched.read_windows, one L); `meta`: pilot, block of each window;
    `groups`: {name: boolean mask over the windows}; `weights`: {name: weight of each window} for the groups to reweight: the sums of
    a window are scaled by its weight, which weights it in every ratio of the chain; the first lag is then off by a factor that is the same at all lags, and alpha*, a slope, does not see it. The cells of the bootstrap are
    those of the union of the groups, the same draws for all of them. Returns {name: (alpha or None, stretches, flights at each lag)}."""
    inside = np.any(list(groups.values()), axis=0)
    cell, pilot, block = aggregate.cells_inside(meta, meta["block"], inside)
    counts = twoway.counts(pilot, block, np.random.default_rng(twoway.SEED), load.N_BOOT, day=aggregate.cell_days(meta, cell) if fz.FREEZE else None)
    out = {}
    for name, mask in groups.items():
        data = d
        if weights and name in weights:
            data = dict(d, sum2=d["sum2"] * weights[name][:, None, None])
        alpha, pieces, flights = matched.chain(data, np.where(mask, cell, -1), counts, len(pilot))
        out[name] = (alpha if alpha.shape[1] >= 3 else None, pieces, flights)
    return out


def gap_numbers(lags, q, L):
    """The series of a gap quote and its numbers: peak over PEAK_FROM..0.8 L, the value at 0.5 L and at 0.8 L (nearest lag of the series, see summary_sag.at_lag)."""
    lags, v = np.asarray(lags, float), np.asarray(q["value"], float)
    lo, hi = np.asarray(q["band"][0], float), np.asarray(q["band"][1], float)
    win = (lags >= PEAK_FROM) & (lags <= 0.8 * L)
    peak = None
    if win.any():
        j = int(np.flatnonzero(win)[np.argmax(v[win])])
        peak = {"lag": int(lags[j]), "value": float(v[j]), "band": [float(lo[j]), float(hi[j])]}
    return {"series": {"lags": lags.tolist(), "value": v.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}, "peak": peak,
            "at_half_L": summary_sag.at_lag(lags, q, 0.5 * L), "at_0.8_L": summary_sag.at_lag(lags, q, 0.8 * L)}


def gap(a, b, L):
    """gap_numbers of the difference of two alpha* results of `alphas` (draws, lags, objects), per object, over their common lags; None if one is missing."""
    if a[0] is None or b[0] is None:
        return None
    K = min(a[0].shape[1], b[0].shape[1])
    return {obj: gap_numbers(sums.LAGS[:K], twoway.quote(a[0][:, :K, o] - b[0][:, :K, o]), L) for o, obj in enumerate(OBJ_NAMES)}


def pop_numbers(alpha, mask, flight_id):
    """Windows and flights of a group, the last lag of its alpha* and alpha* of the flight object (value and band)."""
    out = {"windows": int(mask.sum()), "flights": int(np.unique(flight_id[mask]).size)}
    if alpha[0] is not None:
        K = alpha[0].shape[1]
        out["last_lag"] = int(sums.LAGS[K - 1])
        out["alpha"] = {obj: twoway.quote(alpha[0][:, :, o]) for o, obj in enumerate(OBJ_NAMES)}
        out["alpha"]["lags"] = sums.LAGS[:K].tolist()
    return out


def paired_flights(flight_id, is_g, is_a):
    """Boolean mask of the windows whose flight has at least one G window and one A window."""
    both = np.intersect1d(flight_id[is_g], flight_id[is_a])
    return np.isin(flight_id, both)


def run_subset(L, name, inside, d, m, pos, pl):
    """All designs of one L and one subset. `d`, `pl`, `pos`: the windows of L (sums, plan rows, position); `inside`: mask of the windows in the subset."""
    ok = d["ok"] & inside
    P = m["population"][pl["row"]]
    meta = {"pilot": m["pilot"][pl["row"]], "block": m["block"][pl["row"]], "date": m["date"][pl["row"]], "flight_id": m["flight_id"][pl["row"]]}
    fl = pl["flight"]
    g, a, s = ok & (P == 2), ok & (P == 1), ok & (P == 0)
    pair = paired_flights(fl, g, a)
    gp, ap = g & pair, a & pair
    res = {"windows_in_subset": int(inside.sum()), "windows_without_sums": int((inside & ~d["ok"]).sum())}
    res["counts"] = {"all": {k: {"windows": int(x.sum()), "flights": int(np.unique(fl[x]).size)} for k, x in (("S", s), ("A", a), ("G", g))},
                     "paired": {"flights": int(np.unique(fl[gp]).size), "G_windows": int(gp.sum()), "A_windows": int(ap.sum())}}
    res["position_median"] = {"all": {k: float(np.median(pos[x])) if x.any() else None for k, x in (("S", s), ("A", a), ("G", g))},
                              "paired": {"G": float(np.median(pos[gp])) if gp.any() else None, "A": float(np.median(pos[ap])) if ap.any() else None}}
    res["alpha"], res["gap"] = {}, {}
    if gp.any() and ap.any():
        w, edges = decile_weights(pos[gp], pos[ap])
        res["position_deciles_G"] = edges.tolist()
        res["paired_a_windows_weight_zero"] = int((w == 0).sum())
        al = alphas(d, meta, {"G": gp, "A": ap})
        res["alpha"]["paired"] = {k: pop_numbers(al[k], x, fl) for k, x in (("G", gp), ("A", ap))}
        res["gap"]["paired G-A"] = gap(al["G"], al["A"], L)
        wa = np.zeros(len(pos))
        wa[ap] = w
        aw = alphas(d, meta, {"G": gp, "A": ap}, {"A": wa})
        res["alpha"]["paired_w"] = {k: pop_numbers(aw[k], x, fl) for k, x in (("G", gp), ("A", ap & (wa > 0)))}
        res["gap"]["paired_w G-A"] = gap(aw["G"], aw["A"], L)
    if g.any() and a.any() and s.any():
        al = alphas(d, meta, {"S": s, "A": a, "G": g})
        res["alpha"]["all"] = {k: pop_numbers(al[k], x, fl) for k, x in (("S", s), ("A", a), ("G", g))}
        res["gap"]["all G-A"] = gap(al["G"], al["A"], L)
        res["gap"]["all A-S"] = gap(al["A"], al["S"], L)
    return res


def stage_analyze():
    m = read_stretches()
    plan = dict(np.load(PLAN))
    d = read_windows(plan)
    pos = position(plan, m)
    masks = subset_masks(m)
    res = {"params": {"seed": SEED, "Ls": list(LS), "peak_from": PEAK_FROM, "deciles": DECILES, "min_flights": load.MIN_FLIGHTS, "n_boot": load.N_BOOT, "cache": str(EQUAL),
                      "objects": list(OBJ_NAMES), "window": "one per stretch with T >= L, seeded random start; lags up to 0.8 L",
                      "position": "middle of the window, fraction of the post-departure span of the flight (first start to last end of the stretches in the cache)"},
           "results": {}}
    fz.stamp(res, "relief80, equal-length windows (equal_windows.py)", departure=None)
    for L in LS:
        sel = np.flatnonzero(plan["L"] == L)
        dl = {k: v[sel] for k, v in d.items()}
        pl = {k: v[sel] for k, v in plan.items() if k in ("row", "flight", "start", "L")}
        res["results"][str(L)] = {}
        for name, inside in masks.items():
            t0 = time.time()
            r = run_subset(L, name, inside[pl["row"]], dl, m, pos[sel], pl)
            res["results"][str(L)][name] = r
            g = r["gap"].get("paired G-A")
            print(L, name, r["counts"]["paired"], g["flight"]["peak"] if g else None, f"{time.time() - t0:.0f} s", flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(res))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=("plan", "windows", "analyze"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--sample", type=int, help="windows stage: only this many chunks")
    args = p.parse_args()
    {"plan": stage_plan, "windows": lambda: stage_windows(args.workers, args.sample), "analyze": stage_analyze}[args.stage]()


if __name__ == "__main__":
    main()
