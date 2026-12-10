"""The results of the motion paper outline v4 still marked "(uncut)", rerun on the routes after the 3 km departure (cut), beside the uncut ones: out/relief80dep_rest.json.

Every stage reads the cut chunks of relief80dep_chunks.py (the coarse routes and turn-backs after departure; flights without a departure are out) and reuses the module that made
the uncut number, through its module-level switches (cache folders, `rc.chunk_files`, output paths). Uncut outputs are never touched; every cut output has a `dep3km` / `_dep` name.

  same     same pilots across terrains (run_extra.same_pilots on the cut features of relief80dep_chunks.py): out/relief80dep_same_pilots.json
  null     detector null C_1, real against legs re-joined with random-sign headings, on the cut routes (relief80_legs.batch copied with a skip for empty routes):
           cells in relief80_extra/legs_cells_{legs,null}_dep3km.npz, out/relief80dep_null_compare.json (the uncut counterpart: unified/out/relief80/null_compare.json; "all" computed
           here from the uncut cells legs_cells_{legs,null}.npz)
  back     come-back (comeback.py rows per turn-back on the cut chunks, run_comeback.aggregate): out/relief80dep_comeback.json. The outcome of a turn-back (`return`, ...) is that of the
           uncut events table, with k shifted by the turn-backs cut away (turnbacks_events_dep3km.parquet)
  thermal  thermal reuse (thermal_reuse.py: climbs of the cut phases, rows, aggregate): out/relief80dep_thermals.json
  merge    out/relief80dep_rest.json: per item the headline numbers cut and uncut with the 90% band (selection test 1 from relief80dep_selection.py when its JSON exists)

    MOTION_POPULATION=relief80 common/memguard.sh 2 uv run python -m analyses.motion.paper.relief80dep_rest --stage same|null|events|back|thermal|merge [--workers 2]
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.model import noturn_memory as nm
from analyses.motion.paper import comeback as cb
from analyses.motion.paper import departure as dp
from analyses.motion.paper import relief80dep_chunks as ch
from analyses.motion.paper import run_comeback as rcb
from analyses.motion.paper import run_extra as rex
from analyses.motion.paper import thermal_reuse as tr
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import relief80_compare_null as cn
from analyses.motion.unified import relief80_legs as rl
from analyses.motion.unified import turnbacks as tbm

HERE = Path(__file__).parent
OUTD = fz.out("x.json").parent
LABD = HERE / "out"  # the lab (uncut, 90%) outputs that the merge sets beside the cut ones
FZ = "_freeze" if fz.FREEZE else ""  # the freeze has its own cells (bootstrap draws): the come-back and thermal row caches have none
SAME = OUTD / "relief80dep_same_pilots.json"
NULL = OUTD / "relief80dep_null_compare.json"
BACK = OUTD / "relief80dep_comeback.json"
THERM = OUTD / "relief80dep_thermals.json"
SELECTION = OUTD / "relief80dep_selection.json"
OUT = OUTD / "relief80dep_rest.json"
EVENTS_CUT = ch.EXTRA / "turnbacks_events_dep3km.parquet"
CELLS = ch.EXTRA  # legs_cells_<tag>_dep3km.npz
BACK_CACHE = ch.EXTRA / "comeback_dep3km_span20_tol1-3km_x4-15"
THERM_CACHE = ch.EXTRA / "thermal_reuse_dep3km_span20_corr1km_r500-1000_sub10"
PHASES_CUT = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80/durations/refit_declared_dt5_relief80_dep3km_glide1/phases.parquet")
NULL_GROUPS = ["all", "lowland", "low mountains", "high mountains", "high mountains/alps", "high mountains/pyrenees"]
PAIRS = rex.PAIRS


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def dump(path, obj):
    if isinstance(obj, dict):
        fz.stamp(obj, "relief80, routes after the departure cut (dep3km)")
    path.write_text(json.dumps(clean(obj), indent=1))
    print("->", path, flush=True)


# ------------------------------------------------------------------------------------------------ same pilots
def cut_table():
    """Flight table of the flights with a departure, with the columns of the cut routes (n_tb, L_c, chord, cn_u, cc_u) instead of the uncut ones, as run_extra.same_pilots wants it."""
    fl = rc.load_flights()
    f = pd.read_parquet(ch.FEATURES)
    assert (f["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    for c in f.columns[1:]:
        fl[c] = f[c].to_numpy()
    return fl[fl["L_c"] > 0].reset_index(drop=True)


def stage_same():
    fl = cut_table()
    tw = rc.TwoWay(fl, n_boot=rc.N_BOOT)
    res = rex.same_pilots(fl, tw, rc.N_BOOT)
    res["params"] = {"flights": int(len(fl)), "n_boot": rc.N_BOOT, "cut": "routes after departure (3 km from the first fix); flights without departure out"}
    dump(SAME, res)


# ------------------------------------------------------------------------------------------------ detector null
def batch_cut(files):
    """relief80_legs.batch on routes that may be empty (flights without a departure): {cell: (1 + n_boot, NFEAT)}."""
    acc = {}
    for f in files:
        z = np.load(f)
        rows = rl._STATE["base"][f] + np.arange(len(z["i"]))
        oc, ot = np.r_[0, np.cumsum(z["n_coarse"])], np.r_[0, np.cumsum(z["n_tb"])]
        cs, cx, cy, tbs, tba = (z[k].astype(float) for k in ("cs", "cx", "cy", "tb_s", "tb_ang"))
        V, idx = [], []
        for r, i in enumerate(rows):
            a, b, c, e = oc[r], oc[r + 1], ot[r], ot[r + 1]
            if b - a < 2:
                continue
            o = np.argsort(tbs[c:e])
            if rl._STATE.get("null"):
                rng = np.random.default_rng(nm.SEED + int(i))
                nx, ny = rl.rejoin_random_sign(cx[a:b], cy[a:b], tbs[c:e][o], rng)
                ts, ta, _ = tbm.turnbacks(nx, ny)
                v = rl.flight_vector(tbm.arc(nx, ny), nx, ny, ts, ta)
            else:
                v = rl.flight_vector(cs[a:b], cx[a:b], cy[a:b], tbs[c:e][o], tba[c:e][o])
            if v is not None:
                V.append(v)
                idx.append(i)
        if not V:
            continue
        V, idx = np.array(V), np.array(idx)
        W = (rl._STATE["A"][:, rl._STATE["pc"][idx]] * rl._STATE["B"][:, rl._STATE["dc"][idx]]).astype(np.float64)
        cells = np.array([rl._STATE["cell"][i] for i in idx])
        for cell in np.unique(cells):
            m = cells == cell
            s = W[:, m] @ V[m]
            acc[cell] = acc[cell] + s if cell in acc else s
    return acc


def build_cells(null, workers):
    out = CELLS / f"legs_cells_{'null' if null else 'legs'}_dep3km{FZ}.npz"
    if out.exists():
        return
    table = rc.load_flights(with_profile90=False)
    files = rc.chunk_files()
    base, o = {}, 0
    for f in files:
        base[f] = o
        o += len(np.load(f)["i"])
    assert o == len(table)
    pc, dc, A, B = rl.draw_weights(table)
    rl._STATE.update(null=null, table=table, base=base, cell=[rl.cell_of(r) for r in table.to_dict("records")], pc=pc, dc=dc, A=A, B=B)
    nb = max(1, workers * 4)
    batches = [files[i::nb] for i in range(nb)]
    cells, t0 = {}, time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        for p in pool.imap_unordered(batch_cut, batches):
            for k, v in p.items():
                cells[k] = cells[k] + v if k in cells else v
    np.savez_compressed(out, **cells)
    print(f"{'null' if null else 'real'}: {len(cells)} cells, {time.time() - t0:.0f} s -> {out}", flush=True)


def null_groups(real, null, groups=NULL_GROUPS):
    """cn.main on the cells `real`, `null` (dicts): {group: {"real", "null", "at_km": {key: {km: {real, null, diff}}}}} for C_1 and C_0, p_1 at 3, 10, 30 km."""
    preds = rl.cell_groups()
    out = {}
    for g in groups:
        sr, sn = rl.group_sums(real, preds[g]), rl.group_sums(null, preds[g])
        if sr is None or sn is None or rl.feat(sr, "flights")[0, 0] < 60:
            continue
        rl._STATE["minf"] = int(min(nm.MIN_FLIGHTS, rl.feat(sr, "flights")[0, 0] // 4))
        ur, cr, ir = cn.curves(sr)
        un, cnn, inn = cn.curves(sn)
        nl = min(len(ur), len(un))
        u = ur[:nl]
        r = {"real": ir, "null": inn, "at_km": {}}
        for k in ("C_1", "C_0", "p_1", "C_all"):
            a, b = cr[k][:, :nl], cnn[k][:, :nl]
            r["at_km"][k] = {str(km): {"real": rl.at_km(u, a, km), "null": rl.at_km(u, b, km), "diff": rl.at_km(u, a - b, km)} for km in (3, 10, 30)}
        out[g] = r
    return out


def load_cells(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def stage_null(workers):
    ch.use_cut_cache()  # the cells of the cut routes; the uncut cells are read from their files
    build_cells(False, workers)
    build_cells(True, workers)
    cut = null_groups(load_cells(CELLS / f"legs_cells_legs_dep3km{FZ}.npz"), load_cells(CELLS / f"legs_cells_null_dep3km{FZ}.npz"))
    unc = null_groups(load_cells(rc.CACHE.parent / "legs_cells_legs.npz"), load_cells(rc.CACHE.parent / "legs_cells_null.npz"))
    dump(NULL, {"cut": cut, "uncut": unc, "params": {"null": "legs re-joined with random-sign headings, same detector; two-way bootstrap, pilots x days, " + f"{rc.N_BOOT if fz.FREEZE else 200} draws, {fz.LEVEL}% band", "groups": NULL_GROUPS}})


# ------------------------------------------------------------------------------------------------ come-back and thermals
def stage_events():
    """turnbacks_events_dep3km.parquet: the events of the flights with a departure, k shifted by the turn-backs cut away (the chunks of both caches count the same n_tb per flight)."""
    ev = pd.read_parquet(rcb.EVENTS)
    ids = rc.load_flights(with_profile90=False)["flight_id"].to_numpy()
    n_unc = np.concatenate([np.load(f)["n_tb"] for f in sorted(Path(rc.CACHE).glob("chunk_*.npz"))])
    n_cut = np.concatenate([np.load(f)["n_tb"] for f in sorted(ch.CUT_CHUNKS.glob("chunk_*.npz"))])
    removed = pd.Series(n_unc - n_cut, index=ids)
    ev = ev.assign(k=ev["k"].to_numpy() - removed.reindex(ev["flight_id"]).to_numpy())
    ev = ev[ev["k"] >= 0].reset_index(drop=True)
    ev.to_parquet(EVENTS_CUT)
    print(len(ev), "events ->", EVENTS_CUT, flush=True)


def stamp_file(path):
    """The provenance record into the `params` of a JSON written by the come-back / thermal aggregators."""
    p = Path(path)
    d = json.loads(p.read_text())
    p.write_text(json.dumps(fz.stamp(d, "relief80, routes after the departure cut (dep3km)"), indent=1))


def use_cut(back_only=False):
    ch.use_cut_cache()
    cb.CACHE, cb.PHASES = BACK_CACHE, PHASES_CUT
    rcb.OUT, rcb.EVENTS = BACK, str(EVENTS_CUT)
    tr.CACHE, tr.EVENTS, tr.OUT = THERM_CACHE, str(EVENTS_CUT), THERM
    orig = cb.load_climbs

    def load_climbs():
        """cb.load_climbs without the flights that have no route after departure (the phases cut at the raw-fix departure keep a few of them)."""
        orig()
        ids = rc.load_flights(with_profile90=False)["flight_id"].to_numpy()
        n = np.concatenate([np.load(f)["n_coarse"] for f in rc.chunk_files()])
        for fid in ids[n < 2]:
            cb.CLIMBS.pop(int(fid), None)

    cb.load_climbs = load_climbs


def stage_back(workers, limit=None):
    use_cut()
    cb.build(workers, limit)
    if not limit:
        rcb.aggregate()
        stamp_file(BACK)
        print("->", BACK, flush=True)


def stage_thermal(workers, limit=None):
    use_cut()
    tr.build_climbs()
    tr.build_rows(workers, limit)
    tr.build_shift(workers, limit)  # the corridor-keeping null (shifted climbs), same rows
    tr.build_exclusion(workers, limit)  # the same with the climbs within 2 and 5 km of the turn-back point ignored (rows in the ex<D>m folders)
    if not limit:
        tr.aggregate(zones=tr.EXCLUSIONS_M)
        stamp_file(THERM)
        print("->", THERM, flush=True)


# ------------------------------------------------------------------------------------------------ merge
def v(x):
    """value of {"value", "band"} or [value, band] -> (value, band)."""
    if x is None:
        return None, None
    if isinstance(x, dict):
        return x["value"], x["band"]
    return x[0], x[1]


def pair(u, c):
    """{"uncut": (value, band), "cut": (value, band)} from two {"value", "band"} / [value, band] items."""
    return {"uncut": dict(zip(("value", "band"), v(u))), "cut": dict(zip(("value", "band"), v(c)))}


def same_block():
    cut, unc = json.loads(SAME.read_text())["pairs"], json.loads((LABD / "relief80_extra.json").read_text())["same_pilots"]["pairs"]
    out = {}
    for k in cut:
        if not k.startswith("open/"):
            continue
        c, u = cut[k], unc[k]
        e = {"pilots_same": pair([u["pilots_same"], None], [c["pilots_same"], None]), "flights_same": pair([u["flights"]["same_B"], None], [c["flights"]["same_B"], None])}
        for s in ("C_30km", "C_10km"):
            e[f"{s}_diff_all"] = pair(u["stats"][s]["diff_all"], c["stats"][s]["diff_all"])
            e[f"{s}_diff_same"] = pair(u["stats"][s]["diff_same"], c["stats"][s]["diff_same"])
        for s in ("ratio_all", "ratio_same"):
            e[f"rate_{s}"] = pair(u["stats"]["rate_per_100km"][s], c["stats"]["rate_per_100km"][s])
        out[k] = e
    return out


def null_block():
    d = json.loads(NULL.read_text())
    out = {}
    for g in NULL_GROUPS:
        if g in d["cut"] and g in d["uncut"]:
            r = {}
            for km in ("10", "30"):
                for part in ("real", "null", "diff"):
                    r[f"C_1_{km}km_{part}"] = pair(d["uncut"][g]["at_km"]["C_1"][km][part], d["cut"][g]["at_km"]["C_1"][km][part])
            r["n_flights"] = {"uncut": d["uncut"][g]["real"]["n_flights"], "cut": d["cut"][g]["real"]["n_flights"]}
            out[g] = r
    return out


def back_block():
    cut, unc = json.loads(BACK.read_text())["cells"], json.loads((LABD / "relief80_comeback.json").read_text())["cells"]
    out = {}
    for c in rcb.CELLS:
        for k in ("all", "returned", "open"):
            key = f"{c}|{k}|return"
            if key not in cut or key not in unc:
                continue
            e = {"n_kept": {"uncut": unc[key]["n_kept"], "cut": cut[key]["n_kept"]}}
            for s in ("idx1", "idx3", "C_10_10", "C_diag_mean", "C_off_mean"):
                for part in ("data", "null", "diff"):
                    e[f"{s}_{part}"] = pair(unc[key][s][part], cut[key][s][part])
            out[f"{c}|{k}"] = e
    return out


def thermal_block():
    cut, unc = json.loads(THERM.read_text())["cells"], json.loads((LABD / "relief80_thermals.json").read_text())["cells"]
    out = {}
    for c in tr.CELLS:
        e = {"n_turnbacks": {"uncut": unc[c]["matched"]["n_turnbacks"], "cut": cut[c]["matched"]["n_turnbacks"]}}
        for s in ("own500", "same_day500", "other_day500", "null500", "diff_own500_minus_other_day500", "diff_own500_minus_same_day500"):
            e[s] = pair(unc[c]["matched"][s], cut[c]["matched"][s])
        out[c] = e
    return out


def selection_block():
    if not SELECTION.exists():
        return None
    return json.loads(SELECTION.read_text())


def stage_merge():
    res = {"params": {"cut": "routes (and pieces) after departure, first exit beyond 3 km from the first fix (departure_3km.parquet); uncut = the whole flight, as the earlier outputs",
                      "band": f"{fz.LEVEL}% for the cut numbers, two-way bootstrap pilots x days ({'1000 draws' if fz.FREEZE else 'same_pilots 1000 draws, null 200, come-back 200, thermals 200'}); the uncut numbers are the lab 90%",
                      "files": {"same_pilots": SAME.name, "null": NULL.name, "comeback": BACK.name, "thermals": THERM.name, "selection": SELECTION.name}},
           "same_pilots": same_block(), "detector_null": null_block(), "comeback": back_block(), "thermal_reuse": thermal_block()}
    sel = selection_block()
    if sel is not None:
        res["selection_test1"] = sel
    dump(OUT, res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("same", "null", "events", "back", "thermal", "merge"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    {"same": stage_same, "null": lambda: stage_null(a.workers), "events": stage_events, "back": lambda: stage_back(a.workers, a.limit),
     "thermal": lambda: stage_thermal(a.workers, a.limit), "merge": stage_merge}[a.stage]()


if __name__ == "__main__":
    main()
