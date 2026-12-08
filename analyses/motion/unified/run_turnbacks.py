"""Streaming pass over the cleaned fixes: coarse route, turn-backs and 10 s time grid of every paragliding flight of the four populations
(alps, pyrenees, plain, hill), cached per chunk of row groups; then the aggregate (turnbacks.json, turnbacks.pdf).

    common/memguard.sh <GB> uv run python -m analyses.motion.unified.run_turnbacks [--workers N] [--only I] [--limit N]
    common/memguard.sh 4 uv run python -m analyses.motion.unified.run_turnbacks --aggregate
"""

import argparse
import glob
import json
import multiprocessing as mp
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.decomposition import cleaned as cl
from analyses.motion.unified import turnbacks as tb

DISCIPLINE = "paragliders"
CACHE = Path("/Volumes/SSD_DATA/xc-lab/motion/unified/turnbacks_clean_d0-500_W3000_thr120_grid10s")
HERE = Path(__file__).parent
OUT = HERE / "out"
MOUNTAIN = "/Volumes/SSD_DISANTE/xc-lab/motion/model/refit_declared_dt5_mask90_glide1_h10m_u15_v1-300s_clock3600"
LOWLAND = "/Volumes/SSD_DATA/xc-lab/motion/lowland/model/refit_declared_dt5_lowland90_glide1_h10m_u15_v1-300s_clock3600"
CATALOG = "/Volumes/SSD_DATA/paragliders/ffvl_cfd_igc/catalog/catalog.csv"
KOF = {"Dist libre": 0, "Dist 1 pt": 1, "Dist 2 pts": 2, "Dist 3 pts": 3}
POPS = ["alps", "pyrenees", "plain", "hill"]
CHUNK = 4  # row groups per chunk (about 1 GB of fixes)


# --- flights and their population ----------------------------------------------------------------------------------------------------

def population_table():
    """One row per flight of the four populations: flight_id, population, region, pilot, date, block, L_pieces, n_pieces, type, K, distance_km.
    Cached in CACHE/flights.parquet (built from the per-piece fields of the model caches)."""
    f = CACHE / "flights.parquet"
    if f.exists():
        return pd.read_parquet(f)
    parts = []
    for folder in (MOUNTAIN, LOWLAND):
        rows = []
        for c in sorted(glob.glob(f"{folder}/chunk_*.npz")):
            z = np.load(c)
            rows.append(pd.DataFrame({k: z[k] for k in ("flight_id", "range", "L", "pilot", "date", "block")}))
        parts.append(pd.concat(rows))
    d = pd.concat(parts)
    d["population"] = d["range"].str.split("/").str[0]
    d = d[d["population"].isin(POPS)]
    g = d.groupby("flight_id", sort=True)
    t = g.agg(region=("range", "first"), population=("population", "first"), pilot=("pilot", "first"), date=("date", "first"),
              block=("block", "first"), L_pieces=("L", "sum"), n_pieces=("L", "size")).reset_index()
    cat = pd.read_csv(CATALOG, usecols=["flight_id", "flight_type", "distance_km"]).drop_duplicates("flight_id")
    t = t.merge(cat, on="flight_id", how="left")
    t["type"] = t["flight_type"].fillna("").astype(str)
    t["K"] = t["type"].map(KOF).fillna(-1).astype(int)
    t = t.drop(columns="flight_type")
    CACHE.mkdir(parents=True, exist_ok=True)
    t.to_parquet(f)
    return t


# --- one flight, one chunk -----------------------------------------------------------------------------------------------------------

def one_flight(item, row):
    """Coarse route, turn-backs, sensitivity counts, near-course flags and time grid of a cleaned flight (dict of cleaned.stream)."""
    t, x, y = item["t"], item["E"], item["N"]
    k = tb.coarse(t, x, y)
    px, py, pt = x[k], y[k], t[k]
    s = tb.arc(px, py)
    ts, ang, idx = tb.turnbacks(px, py)
    K = int(row["K"])
    near = np.full(len(ts), -1, np.int8)  # -1: no scored turn point (not a declared type with K >= 1, or too short a route)
    if K >= 1:
        course = tb.best_course(np.column_stack([px, py]), K)
        if course is not None:
            near = tb.near_course(ts, s, course).astype(np.int8)
    g, gx, gy = tb.time_grid(t, x, y)
    return dict(s=s, x=px, y=py, t=pt - t[0], ts=ts, ang=ang, near=near, counts=tb.grid_counts(px, py).ravel(),
                g=g, gx=gx, gy=gy, L_c=s[-1], duration=t[-1] - t[0])


def process_chunk(a):
    """Flights that start in row groups a .. a + CHUNK: written to CACHE/chunk_<a>.npz (atomically, so a killed run is resumable)."""
    out = CACHE / f"chunk_{a:05d}.npz"
    if out.exists():
        return a, 0, 0.0
    t0 = time.time()
    table = TABLE
    pos = {str(f): i for i, f in enumerate(table["flight_id"])}
    cols = {k: [] for k in ("i", "L_c", "duration", "lat0", "lon0", "n_coarse", "n_grid", "n_tb")}
    arr = {k: [] for k in ("cs", "cx", "cy", "ct", "gt", "gx", "gy", "tb_s", "tb_ang", "tb_near", "tb_flight", "counts")}
    nf = 0
    for item in cl.stream(DISCIPLINE, set(pos), a, a + CHUNK):
        i = pos[item["flight"]]
        r = one_flight(item, table.iloc[i])
        cols["i"].append(i)
        cols["L_c"].append(r["L_c"])
        cols["duration"].append(r["duration"])
        cols["lat0"].append(item["frame"][0])
        cols["lon0"].append(item["frame"][1])
        cols["n_coarse"].append(len(r["s"]))
        cols["n_grid"].append(len(r["g"]))
        cols["n_tb"].append(len(r["ts"]))
        for k, v in (("cs", r["s"]), ("cx", r["x"]), ("cy", r["y"]), ("ct", r["t"]), ("gt", r["g"]), ("gx", r["gx"]), ("gy", r["gy"]),
                     ("tb_s", r["ts"]), ("tb_ang", r["ang"]), ("tb_near", r["near"])):
            arr[k].append(np.asarray(v, np.float32 if k not in ("tb_near",) else np.int8))
        arr["tb_flight"].append(np.full(len(r["ts"]), nf, np.int32))
        arr["counts"].append(r["counts"].astype(np.int16))
        nf += 1
    z = {k: np.asarray(v) for k, v in cols.items()}
    z.update({k: (np.concatenate(v) if v else np.zeros(0)) for k, v in arr.items() if k != "counts"})
    z["counts"] = np.array(arr["counts"]).reshape(nf, -1)
    z["tb_ang"] = z["tb_ang"].astype(np.float32)
    z["stat_seconds"] = np.float64(time.time() - t0)
    z["stat_maxrss_mb"] = np.float64(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    tmp = CACHE / f"tmp_{a:05d}.npz"
    np.savez(tmp, **z)
    tmp.rename(out)
    return a, nf, time.time() - t0


TABLE = None


def _init():
    global TABLE
    TABLE = population_table()


def run(workers, only, limit):
    global TABLE
    CACHE.mkdir(parents=True, exist_ok=True)
    TABLE = population_table()
    starts = list(range(0, cl.n_row_groups(DISCIPLINE), CHUNK))
    todo = [a for a in starts if not (CACHE / f"chunk_{a:05d}.npz").exists()]
    if only is not None:
        todo = [starts[only]]
    todo = todo[:limit] if limit else todo
    print(f"{len(TABLE)} flights; {len(starts)} chunks, {len(todo)} to do", flush=True)
    t0 = time.time()
    if workers <= 1 or len(todo) == 1:
        res = map(process_chunk, todo)
        for a, nf, dt in res:
            print(f"chunk {a}: {nf} flights, {dt:.0f} s", flush=True)
    else:
        with mp.get_context("fork").Pool(workers, initializer=_init) as pool:
            for n, (a, nf, dt) in enumerate(pool.imap_unordered(process_chunk, todo)):
                print(f"[{n + 1}/{len(todo)}] chunk {a}: {nf} flights, {dt:.0f} s; elapsed {time.time() - t0:.0f} s", flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    if len(glob.glob(str(CACHE / "chunk_*.npz"))) == len(starts):
        write_parameters(workers, time.time() - t0)


def write_parameters(workers=None, elapsed=None):
    code = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    files = sorted(glob.glob(str(CACHE / "chunk_*.npz")))
    secs = rss = 0.0
    for f in files:
        z = np.load(f)
        secs += float(z["stat_seconds"])
        rss = max(rss, float(z["stat_maxrss_mb"]))
    (CACHE / "PARAMETERS.md").write_text(f"""# turnbacks_clean_d0-500_W3000_thr120_grid10s

Turn-backs and coarse routes of the paragliding flights of the four populations (alps, pyrenees, plain, hill) of the model caches
(coast dropped), from the cleaned fixes (`analyses/motion/decomposition/cleaned.py`, discipline paragliders). One `chunk_<first row group>.npz`
per {CHUNK} row groups of fixes.parquet, plus `flights.parquet` (population, pilot, date, block, declared type, K, distance, summed piece length).

Per chunk: per-flight arrays (`i` = row of flights.parquet, L_c, duration, lat0/lon0 of the frame, n_coarse/n_grid/n_tb with offsets
by cumulative sum), the coarse polyline (`cs` arc s, `cx`, `cy`, `ct` time since the first fix), the 10 s time grid (`gt`, `gx`, `gy`,
float32, time and local frame of the flight), the turn-backs (`tb_flight` = flight index in the chunk, `tb_s` arc position, `tb_ang`
signed angle in rad, `tb_near` 1/0 whether a scored turn point of the best course is within W, -1 when none), `counts` (flights x 9: turn-back
counts for W in 1500/3000/6000 m x thr in 90/120/150 deg, row-major).

Parameters
- d0 = 500 m: coarse graining, next point = first fix at >= d0 from the last kept one; removes the circles of the climbs (100-200 m wide).
- W = 3000 m, thr = 120 deg (main): chord before/after at arc +-W; above the detours and the drift of one climb, below a leg; reversal.
- sensitivity grid W in {{1500, 3000, 6000}} m x thr in {{90, 120, 150}} deg: counts only.
- time grid 10 s, linear interpolation, for first passages.
- best course: K turn points from the declared type (Dist libre 0, 1 pt 1, 2 pts 2, 3 pts 3; other types skipped) maximising
  start -> TP1 -> ... -> end on the coarse points (`course.best_course` of branch motion-second-round).

Code: analyses/motion/unified/turnbacks.py, run_turnbacks.py at xc-lab {code} + uncommitted. xc-dynamics 057283c.
Run: {len(files)} chunks, {secs:.0f} s of chunk work in total{f', {elapsed:.0f} s wall with {workers} workers' if elapsed else ''}, peak RSS of a worker {rss:.0f} MB.
""")


# --- aggregate -------------------------------------------------------------------------------------------------------------------------

def load_all():
    """Per-flight table (meta + L_c, duration, counts), the turn-back table, from the chunks. Row i of flights.parquet is the flight `i`."""
    table = population_table()
    fl, tbs, off = [], [], 0
    for f in sorted(glob.glob(str(CACHE / "chunk_*.npz"))):
        z = np.load(f)
        n = len(z["i"])
        d = table.iloc[z["i"]].reset_index(drop=True)
        d["L_c"], d["duration"] = z["L_c"], z["duration"]
        d["n_tb"] = z["n_tb"]
        for j, name in enumerate(f"c{w}_{th}" for w in (1500, 3000, 6000) for th in (90, 120, 150)):
            d[name] = z["counts"][:, j]
        fl.append(d)
        tbs.append(pd.DataFrame({"flight": z["tb_flight"] + off, "s": z["tb_s"], "ang": z["tb_ang"], "near": z["tb_near"]}))
        off += n
    return pd.concat(fl, ignore_index=True), pd.concat(tbs, ignore_index=True)


GRID = [f"c{w}_{th}" for w in (1500, 3000, 6000) for th in (90, 120, 150)]
KEYS = ["all", "0", "1", "2", "3", "other"]


def select(df, pop, key):
    m = df["population"] == pop
    if key == "other":
        return m & (df["K"] < 0)
    return m if key == "all" else m & (df["K"] == int(key))


def rate(count, length):
    return 1e5 * count / length  # per 100 km, length in m


def boot_band(d, col="n_tb", n=1000, seed=1):
    """90% band of the rate (total count / total length) over pilots drawn with replacement, all their flights."""
    g = d.groupby("pilot").agg(c=(col, "sum"), L=("L_c", "sum"))
    if len(g) < 2:
        return [None, None]
    w = np.random.default_rng(seed).multinomial(len(g), np.full(len(g), 1 / len(g)), size=n)
    r = rate(w @ g["c"].to_numpy(float), w @ g["L"].to_numpy(float))
    return [float(np.nanpercentile(r, 5)), float(np.nanpercentile(r, 95))]


def aggregate():
    out = {"rate": {}, "grid": {}, "position": {}, "angle": {}, "near_course": {}, "coverage": {}, "n_flights": {}}
    fl_all, tbs = load_all()  # tbs["flight"] indexes the rows of fl_all
    tbs["pop"], tbs["K"], tbs["L_c"] = (fl_all[c].to_numpy()[tbs["flight"]] for c in ("population", "K", "L_c"))
    tbs["u"] = tbs["s"] / tbs["L_c"]
    tbs["abs_deg"] = np.rad2deg(np.abs(tbs["ang"]))
    fl = fl_all[fl_all["L_c"] > 0]
    for pop in POPS:
        for key in KEYS:
            d = fl[select(fl, pop, key)]
            name = f"{pop}/{key}"
            if len(d) == 0:
                continue
            c, L = d["n_tb"].sum(), d["L_c"].sum()
            out["rate"][name] = dict(n_flights=int(len(d)), n_pilots=int(d["pilot"].nunique()), n_turnbacks=int(c), length_km=float(L / 1e3),
                                     per_100km=float(rate(c, L)), band90=boot_band(d), share_with_turnback=float((d["n_tb"] > 0).mean()),
                                     mean_per_flight=float(d["n_tb"].mean()))
            out["grid"][name] = {g[1:].replace("_", "/"): float(rate(d[g].sum(), L)) for g in GRID}  # "W/thr"
            t = tbs[(tbs["pop"] == pop) & (tbs["L_c"] > 0) & ((tbs["K"] < 0) if key == "other" else (tbs["K"] == int(key) if key != "all" else True))]
            h, _ = np.histogram(t["u"], bins=20, range=(0, 1))
            out["position"][name] = dict(hist=h.tolist(), median=float(t["u"].median()) if len(t) else None, n=int(len(t)))
            ok = t[t["near"] >= 0]
            if key in ("all", "1", "2", "3") and len(ok):
                kk = fl_all["K"].to_numpy()[ok["flight"]]
                chance = np.minimum(1.0, kk * 2 * tb.W_M / ok["L_c"].to_numpy()).mean()  # K windows of 2W on a route of length L_c
                out["near_course"][name] = dict(n=int(len(ok)), share=float((ok["near"] == 1).mean()), chance=float(chance))
        d = fl[select(fl, pop, "all")]
        out["coverage"][pop] = dict(median_Lpieces_over_Lc=float((d["L_pieces"] / d["L_c"]).median()), mean_Lpieces_over_Lc=float((d["L_pieces"] / d["L_c"]).mean()))
    for pop in POPS + ["pooled"]:
        t = tbs if pop == "pooled" else tbs[tbs["pop"] == pop]
        h, _ = np.histogram(t["abs_deg"], bins=12, range=(120, 180))
        out["angle"][pop] = dict(hist=h.tolist(), edges_deg=list(range(120, 181, 5)), n=int(len(t)), median_deg=float(t["abs_deg"].median()),
                                 share_left=float((t["ang"] > 0).mean()))
    out["n_flights"] = {p: int((fl["population"] == p).sum()) for p in POPS}
    out["params"] = dict(d0=tb.D0_M, W=tb.W_M, thr_deg=tb.THR_DEG, bootstrap="1000 draws of pilots with replacement, 90% band")
    OUT.mkdir(exist_ok=True)
    (OUT / "turnbacks.json").write_text(json.dumps(out, indent=1))
    figure(out)
    return out


def figure(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = dict(zip(POPS, ["tab:blue", "tab:cyan", "tab:orange", "tab:green"]))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    keys = ["all", "0", "1", "2", "3", "other"]
    labels = ["all", "free", "1 pt", "2 pts", "3 pts", "other"]
    for j, pop in enumerate(POPS):
        xs, ys, lo, hi = [], [], [], []
        for i, k in enumerate(keys):
            r = out["rate"].get(f"{pop}/{k}")
            if r and r["band90"][0] is not None:
                xs.append(i + 0.15 * (j - 1.5)), ys.append(r["per_100km"]), lo.append(r["per_100km"] - r["band90"][0]), hi.append(r["band90"][1] - r["per_100km"])
        ax[0].errorbar(xs, ys, [lo, hi], fmt="o", color=col[pop], label=pop, capsize=2)
    ax[0].set_xticks(range(len(keys)), labels)
    ax[0].set_ylabel("turn-backs per 100 km")
    ax[0].set_title("(a) rate (90% band over pilots)")
    ax[0].legend(fontsize=7)
    for a, k in zip(ax[1:], ("2", "3")):
        for pop in POPS:
            p = out["position"].get(f"{pop}/{k}")
            if p and p["n"]:
                h = np.array(p["hist"], float)
                a.step(np.linspace(0, 1, 21), np.r_[h, h[-1]] / h.sum() * 20, where="post", color=col[pop], label=f"{pop} (n={p['n']})")
        a.set_xlabel("u / L")
        a.set_ylabel("density")
        a.set_title(f"(b) position of the turn-backs, K = {k}")
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "turnbacks.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--only", type=int, help="process only chunk number I (for measuring)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--parameters", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate()
    elif a.parameters:
        write_parameters()
    else:
        run(a.workers, a.only, a.limit)
