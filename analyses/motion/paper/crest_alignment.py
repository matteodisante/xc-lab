"""Do the routes of the high-mountain flights run along the crest lines? Where a route is within 250 m of a crest line, |cos| between the route direction and the crest tangent
(motion deck, after the slide "Do the routes lie near crest lines?").

Sample: exactly that of relief80dep_crests.py (relief80 high-mountain flights, routes cut at the departure, thermal pauses replaced by their chord, 10 m of arc, at least 90% of the route in the
Alps or Pyrenees mask; `sample_table` and the piece recipe are those of that file). Sets: open (rho > 0.8), closed (rho < 0.2, opening_class "returned"; paper/opening.py), all (every kept piece).
Crest lines: the crest paths of against/crest_set.py (main branches of at least 2 km), with their unit tangent.

Probe points: every PROBE_M (50 m) of the route arc, keeping those with CHORD_M / 2 of route on both sides. Route direction = unit chord from s - 125 m to s + 125 m. The probe is "near" when
its distance to the nearest crest point (KD-tree) is under NEAR_M (250 m); then |cos| = |chord . tangent at that crest point| (crests have no orientation). Null: the route turned by a random angle
about its centroid and moved to a random place of the mask (pairing.null_route, the same seeds as relief80dep_crests.py, N_NULL = 2), measured the same way; the two nulls are pooled. Data and null
are compared on the pieces that have a null. Isotropic reference: 2 / pi for a direction independent of the crest.

    common/memguard.sh 1.5 uv run python -m analyses.motion.paper.crest_alignment build --workers 3     # resumable by chunk of 200 flights
    common/memguard.sh 2 uv run python -m analyses.motion.paper.crest_alignment json                    # bands, JSON, figure

JSON (fz.out("crest_alignment.json"); a quote is {"value", "band": [lo, hi]}, a curve {"value": [...], "band": [[lo...], [hi...]]}):
  params                  probe, chord, near distance, null count, draws, band level, sources
  <set>.<range>           set = open, closed, all; range = alps, pyrenees, pooled
    n_pieces, n_flights, n_pilots, n_days (pieces that have a null), n_probe_real / n_near_real / n_near_null (points)
    mean_abs_cos {real, null, diff}, share_gt09 {real, null, diff} (share of near points with |cos| > 0.9, i.e. within 25.8 deg), share_within_250 {real, null, diff} (near probes / probes)
    hist_cos {edges, real, null}: share of the near points per |cos| bin (10 bins of 0.1); hist_angle {edges_deg, real, null}: per bin of 5 deg of the angle (0-90) between route and crest
  isotropic_mean_abs_cos  2 / pi
  network_share_250       share of route within 250 m of the crest network (slide: relief80dep_crests.json share.<set>.at_250.within_real / within_null), for comparison
Bands: pilots x days bootstrap (relief80_common.TwoWay), weights per piece, so a flight weighs by its near points; differences on the same draw.
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"  # why: one thread per worker, the pool is the parallelism

import argparse
import json
import resource
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.against import crest_set, pairing
from analyses.motion.decomposition import selection, run_objects as ro
from analyses.motion.decomposition.objects import piece_objects
from analyses.motion.model import corr
from analyses.motion.paper import departure as dp
from analyses.motion.paper import relief80dep_crests as rcr
from analyses.motion.paper.departure_sample import read_flight
from analyses.motion.unified import relief80_common as rc
from common import palette

HERE = Path(__file__).parent
LAB = HERE.parents[2]
REGIONS = selection.REGIONS
PROBE_M = 50.0
CHORD_M = 250.0
NEAR_M = 250.0
N_NULL = rcr.N_NULL
N_BOOT = 200
COS_EDGES = np.linspace(0, 1, 11)
ANG_EDGES = np.linspace(0, 90, 19)  # deg
COS_HI = 0.9  # share "aligned": |cos| > 0.9
N_COS, N_ANG = len(COS_EDGES) - 1, len(ANG_EDGES) - 1
COLS = 4 + N_COS + N_ANG  # probes, near, sum |cos| (near), near with |cos| > COS_HI, hist cos, hist angle
CACHE = Path("/Volumes/SSD_DISANTE/xc-lab/motion") / "crest_alignment_d250_chord250_probe50"
OUT = fz.out("crest_alignment.json")
FROZEN = fz.PAPER_OUT / "freeze" / "relief80dep_crests.json"
SETS = ("open", "closed", "all")
RANGES = ("alps", "pyrenees", "pooled")
_STATE = {}


# --- one route ------------------------------------------------------------------------------------------------------

def route_row(tree, tangent, route, h=corr.H_M):
    """The COLS numbers of a route (n, 2) sampled every `h` m of arc: probes (with a full chord), near probes (distance < NEAR_M to the crest points of `tree`), sum of |cos| of the near
    probes, near probes with |cos| > COS_HI, their histogram on COS_EDGES and of the angle on ANG_EDGES (deg). `tangent` (N, 2): unit tangent at the points of `tree`."""
    s = np.arange(len(route)) * h
    row = np.zeros(COLS)
    half = CHORD_M / 2
    if len(route) < 2 or s[-1] < CHORD_M:
        return row
    sp = np.arange(half, s[-1] - half + 1e-9, PROBE_M)
    p = np.column_stack([np.interp(sp, s, route[:, 0]), np.interp(sp, s, route[:, 1])])
    a = np.column_stack([np.interp(sp - half, s, route[:, 0]), np.interp(sp - half, s, route[:, 1])])
    b = np.column_stack([np.interp(sp + half, s, route[:, 0]), np.interp(sp + half, s, route[:, 1])])
    chord = b - a
    norm = np.hypot(chord[:, 0], chord[:, 1])
    ok = norm > 1.0  # a chord that did not move has no direction
    p, chord, norm = p[ok], chord[ok], norm[ok]
    d, j = tree.query(p)
    near = d < NEAR_M
    c = np.abs(np.einsum("ij,ij->i", chord[near], tangent[j[near]].astype(np.float64)) / norm[near]).clip(0, 1)
    row[0], row[1], row[2], row[3] = len(p), near.sum(), c.sum(), (c > COS_HI).sum()
    row[4:4 + N_COS] = np.histogram(c, COS_EDGES)[0]
    row[4 + N_COS:] = np.histogram(np.degrees(np.arccos(c)), ANG_EDGES)[0]
    return row


# --- build ----------------------------------------------------------------------------------------------------------

def init():
    masks = selection.load_masks()
    _STATE["masks"] = masks
    _STATE["pmask"] = {r: pairing.Mask(*m) for r, m in masks.items()}
    _STATE["crests"] = {}


def crests(region):
    if region not in _STATE["crests"]:
        c = crest_set.Crests(region)
        _STATE["crests"][region] = (c.tree, c.tangent)
    return _STATE["crests"][region]


def measure_pieces(row, runs):
    """The kept pieces of one flight (as relief80dep_crests.measure_pieces): [record], with the `real` row, the `null` rows and has_null."""
    got = read_flight(row, runs)
    if got is None:
        return []
    plist, _, t_dep, _, _ = got
    if np.isnan(t_dep):
        return []
    out = []
    for j, p in enumerate(plist):
        cut = dp.cut_piece(p["t0"], p["xy"], p["glide"], t_dep)
        if cut is None:
            continue
        made = piece_objects(cut[1], cut[2])
        if made is None:
            continue
        objects, info = made
        if info["n_glides"] < rcr.MIN_GLIDES:
            continue
        share = selection.route_share(_STATE["masks"], objects["route_clock"])
        best = max(share, key=share.get)
        if share[best] < selection.MIN_MASK:
            continue
        r = corr.arc_resample(objects["route_clock"], objects["clock"])
        tree, tan = crests(best)
        nulls = [pairing.null_route(r, _STATE["pmask"][best], np.random.default_rng([ro.SEED, int(row.flight_id), j, k])) for k in range(N_NULL)]
        has = all(x is not None for x in nulls)
        out.append(dict(flight_id=int(row.flight_id), piece=j, range=best, L=float((len(r) - 1) * corr.H_M), has_null=has, real=route_row(tree, tan, r),
                        null=np.array([route_row(tree, tan, x) for x in nulls]) if has else np.zeros((N_NULL, COLS))))
    return out


def process_chunk(job):
    path, rows = job
    start = time.time()
    runs = ro.read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    recs, tot = [], dict(flights=0, errors=0, pieces=0)
    for row in rows.itertuples():
        try:
            got = measure_pieces(row, runs.get(row.flight_id, empty))
        except Exception as e:  # a flight that fails is counted and named, the chunk goes on
            tot["errors"] += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            continue
        recs += got
        tot["flights"] += 1
        tot["pieces"] += len(got)
    tot["seconds"] = time.time() - start
    tot["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    by = {k: np.array([r[k] for r in recs]) for k in ("flight_id", "piece", "range", "L", "has_null")}
    rw = rows.set_index("flight_id")
    by["pilot"] = rw.loc[by["flight_id"], "pilot"].to_numpy().astype(str)
    by["date"] = rw.loc[by["flight_id"], "date"].to_numpy().astype(str)
    by["real"] = np.array([r["real"] for r in recs]).reshape(-1, COLS)
    by["null"] = np.array([r["null"] for r in recs]).reshape(-1, N_NULL, COLS)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **by, **{f"stat_{k}": np.array(v) for k, v in tot.items()})
    tmp.replace(path)
    return path.name, tot


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout.strip()


def totals(folder):
    t = {}
    for f in sorted(folder.glob("chunk_*.npz")):
        z = np.load(f)
        for k in z.files:
            if k.startswith("stat_"):
                t[k[5:]] = max(t.get(k[5:], 0.0), float(z[k])) if k == "stat_maxrss_mb" else t.get(k[5:], 0.0) + float(z[k])
    return t


def write_parameters(counts, tot):
    (CACHE / "PARAMETERS.md").write_text(f"""# Alignment of the routes with the crest lines (motion paper, deck slide after "Do the routes lie near crest lines?")

Written by `xc-lab/analyses/motion/paper/crest_alignment.py` on {time.strftime("%Y-%m-%d %H:%M")}; xc-lab `{git(LAB, 'rev-parse', '--short', 'HEAD')}`, xc-dynamics `{git(LAB / '../xc-dynamics', 'rev-parse', '--short', 'HEAD')}`.

- **Flights, routes.** The sample of `relief80dep_crests.py` (`sample_table`: HM flights, coarse cut route >= {rcr.PRE_MASK:.0%} in a mask; pieces cut at the departure, `piece_objects` route, {corr.H_M:g} m of arc,
  >= {selection.MIN_MASK:.0%} in the mask, >= {rcr.MIN_GLIDES} glide); {json.dumps(counts)}.
- **Crest lines.** `against/crest_set.Crests(region)` (crest paths of at least 2 km), nearest crest point by KD-tree, its unit tangent.
- **Probes.** Every {PROBE_M:g} m of arc with {CHORD_M / 2:g} m of route on both sides; direction = unit chord from s - {CHORD_M / 2:g} to s + {CHORD_M / 2:g} m; near when the distance is under {NEAR_M:g} m.
- **Null.** {N_NULL} per route, `pairing.null_route`, seeds [{ro.SEED}, flight_id, piece, k] (as `relief80dep_crests.py`).
- **Files.** `chunk_<n>.npz` (200 flights): flight_id, piece, range, L, has_null, pilot, date, `real` (P, {COLS}), `null` (P, {N_NULL}, {COLS}), `stat_*`. Row = probes, near, sum |cos| of the near probes, near with |cos| > {COS_HI},
  hist of |cos| ({N_COS} bins of 0.1), hist of the angle ({N_ANG} bins of 5 deg).
- **Run.** {json.dumps(tot)}.
""")


def table_rows():
    masks = selection.load_masks()
    return rcr.sample_table(masks)


def build(args):
    table, counts = table_rows()
    print(json.dumps(counts), flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "counts.json").write_text(json.dumps(counts))
    if args.trial:
        init()
        t0 = time.time()
        name, tot = process_chunk((Path("/private/tmp/claude-501/s/064462955377/scratchpad/trial.npz"), table.iloc[:args.trial]))
        print(f"trial {args.trial} flights: {json.dumps(tot)}, {time.time() - t0:.1f} s", flush=True)
        return
    jobs = [(CACHE / f"chunk_{i:05d}.npz", table.iloc[a:a + ro.CHUNK]) for i, a in enumerate(range(0, len(table), ro.CHUNK))]
    todo = [j for j in jobs if not j[0].exists()]
    print(f"{len(table)} flights, {len(jobs)} chunks, {len(todo)} to do, {args.workers} workers -> {CACHE}", flush=True)
    t0 = time.time()
    pool = Pool(args.workers, initializer=init)
    for k, (name, c) in enumerate(pool.imap_unordered(process_chunk, todo), 1):
        print(f"{name}: {int(c['flights'])} flights, {int(c['pieces'])} pieces, {int(c['errors'])} errors, {c['seconds']:.0f} s, peak {c['maxrss_mb']:.0f} MB; {k}/{len(todo)}, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
    pool.close()
    pool.join()
    tot = totals(CACHE)
    if len(list(CACHE.glob("chunk_*.npz"))) == len(jobs):
        write_parameters(counts, tot)
    print(json.dumps(tot), flush=True)


# --- the statistics -------------------------------------------------------------------------------------------------

def load_cache():
    z = [np.load(f) for f in sorted(CACHE.glob("chunk_*.npz"))]
    keys = ("flight_id", "piece", "range", "L", "has_null", "pilot", "date", "real", "null")
    d = {k: np.concatenate([x[k] for x in z]) for k in keys}
    keep = d["L"] > 0
    return {k: v[keep] for k, v in d.items()}


def stats_from_sums(S_real, S_null):
    """The quantities of one set from the weighted sums of the `real` and (pooled) `null` rows, rows = data + draws: dict name -> {real, null, diff} of arrays (rows,) or (rows, bins)."""
    out = {}
    for name, f in (("mean_abs_cos", lambda S: S[:, 2] / S[:, 1]), ("share_gt09", lambda S: S[:, 3] / S[:, 1]), ("share_within_250", lambda S: S[:, 1] / S[:, 0]),
                    ("hist_cos", lambda S: S[:, 4:4 + N_COS] / S[:, 1:2]), ("hist_angle", lambda S: S[:, 4 + N_COS:] / S[:, 1:2])):
        with np.errstate(divide="ignore", invalid="ignore"):
            r, n = f(S_real), f(S_null)
        out[name] = dict(real=r, null=n, diff=r - n)
    return out


def scalar(x):
    return {"value": float(x[0]), "band": [float(np.nanpercentile(x[1:], fz.PCT[0])), float(np.nanpercentile(x[1:], fz.PCT[1]))]}


def curve(x):
    lo, hi = fz.band(x[1:], axis=0)
    return {"value": np.asarray(x[0]).tolist(), "band": [np.asarray(lo).tolist(), np.asarray(hi).tolist()]}


def block(d, tw, m):
    """The JSON block of the pieces `m` (boolean over d) that have a null."""
    m = m & d["has_null"]
    if m.sum() == 0:
        return None
    S = rcr.weighted(rcr.tw_sub(tw, m), np.hstack([d["real"][m], d["null"][m].sum(1)]))
    st = stats_from_sums(S[:, :COLS], S[:, COLS:])
    out = dict(n_pieces=int(m.sum()), n_flights=int(np.unique(d["flight_id"][m]).size), n_pilots=int(np.unique(d["pilot"][m]).size), n_days=int(np.unique(d["date"][m]).size),
               n_probe_real=int(S[0, 0]), n_near_real=int(S[0, 1]), n_near_null=int(S[0, COLS + 1]))
    for name in ("mean_abs_cos", "share_gt09", "share_within_250"):
        out[name] = {k: scalar(v) for k, v in st[name].items()}
    out["hist_cos"] = dict(edges=COS_EDGES.tolist(), **{k: curve(st["hist_cos"][k]) for k in ("real", "null")})
    out["hist_angle"] = dict(edges_deg=ANG_EDGES.tolist(), **{k: curve(st["hist_angle"][k]) for k in ("real", "null")})
    return out


def make_json():
    t0 = time.time()
    d = load_cache()
    counts = json.loads((CACHE / "counts.json").read_text())
    rho = pd.read_parquet(dp.RHO, columns=["flight_id", "opening_class"]).set_index("flight_id")["opening_class"]
    cls = pd.Series(d["flight_id"]).map(rho).to_numpy()
    tw = rc.TwoWay(pd.DataFrame({"pilot": d["pilot"], "date": d["date"], "flight_id": d["flight_id"]}), n_boot=fz.nboot(N_BOOT))
    sets = {"open": cls == "open", "closed": cls == "returned", "all": np.ones(len(cls), bool)}
    ranges = {"alps": d["range"] == "alps", "pyrenees": d["range"] == "pyrenees", "pooled": np.ones(len(cls), bool)}
    out = {"params": dict(probe_m=PROBE_M, chord_m=CHORD_M, near_m=NEAR_M, n_null=N_NULL, n_boot=tw.n_boot, band_percent=fz.LEVEL, cos_hi=COS_HI, cache=str(CACHE),
                          open="opening_class == open (rho > 0.8)", closed="opening_class == returned (rho < 0.2)", sample=counts, build=totals(CACHE)),
           "isotropic_mean_abs_cos": 2 / np.pi}
    for s, ms in sets.items():
        out[s] = {r: block(d, tw, ms & mr) for r, mr in ranges.items()}
    if FROZEN.exists():
        fr = json.loads(FROZEN.read_text())["share"]
        out["network_share_250"] = {s: {k: fr[s]["at_250"][f"within_{k}"] for k in ("real", "null")} for s in ("all", "open") if s in fr}
    out["seconds"], out["peak_rss_mb"] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    OUT.write_text(json.dumps(fz.stamp(out, "relief80, high-mountain routes after the departure cut (dep3km) against the crest paths"), indent=1))
    print(f"{OUT}: {out['seconds']:.0f} s", flush=True)
    figure(out)


# --- the figure -----------------------------------------------------------------------------------------------------

def figure(res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle as fs

    fs.apply(9)
    brown, grey = palette.TERRAIN["high"], "#8c8c8c"
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 3.5), gridspec_kw=dict(width_ratios=[1.15, 1]))
    e = np.array(ANG_EDGES)
    x = np.r_[e[0], np.repeat(e[1:-1], 2), e[-1]]
    for cl, ls in (("open", palette.COURSE_STYLE["open"]), ("closed", palette.COURSE_STYLE["closed"])):
        h = res[cl]["pooled"]["hist_angle"]
        for k, col in (("real", brown), ("null", grey)):
            y = np.repeat(np.array(h[k]["value"]) / 5.0 * 100, 2)  # % of the near points per degree
            a.plot(x, y, ls=ls, color=col, lw=1.4, label=f"{cl}, {'flights' if k == 'real' else 'null'}")
    a.axhline(100 / 90, color=fs.GUIDE, lw=0.8, zorder=0)
    a.set_xlim(0, 90)
    a.set_xticks([0, 30, 60, 90])
    a.set_xlabel("angle route - crest (deg)")
    a.set_ylabel("share of near points (% per deg)")
    a.set_ylim(bottom=0)
    a.legend(frameon=False, fontsize=8, loc="upper right")
    fs.letter(a, "a")
    labels = [("open", "open"), ("closed", "closed"), ("all", "all")]
    for i, (s, lab) in enumerate(labels):
        q = res[s]["pooled"]["share_gt09"]
        for k, col, dx, filled in (("real", brown, -0.12, True), ("null", grey, 0.12, False)):
            v, (lo, hi) = q[k]["value"] * 100, [t * 100 for t in q[k]["band"]]
            b.errorbar(i + dx, v, yerr=[[v - lo], [hi - v]], fmt="o", ms=6, color=col, mfc=col if filled else "white", mew=1.4, capsize=3, lw=1.4)
    b.axhline(100 * np.arccos(COS_HI) / (np.pi / 2), color=fs.GUIDE, lw=0.8, zorder=0)
    b.set_xticks(range(3))
    b.set_xticklabels([l for _, l in labels])
    b.set_xlim(-0.6, 2.6)
    b.set_ylabel("near points with |cos| > 0.9 (%)")
    b.set_ylim(0, 62)
    fs.letter(b, "b")
    b.plot([], [], "o", color=brown, label="flights")
    b.plot([], [], "o", color=grey, mfc="white", mew=1.4, label="null")
    b.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fz.FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(fz.FIGURES / f"crest_alignment.{ext}", dpi=200)
    plt.close(fig)
    print(f"{fz.FIGURES / 'crest_alignment.pdf'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("build", "json"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--trial", type=int, help="build: measure this many flights in this process, write nothing to the cache (timing)")
    args = p.parse_args()
    {"build": build, "json": lambda a: make_json()}[args.stage](args)


if __name__ == "__main__":
    main()
