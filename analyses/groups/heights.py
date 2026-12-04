"""Heights of the phase runs above the ground: step 1 of analyses/motion/ceiling_plan.md.

Runs: those of phase_terms.processed (label set `refit` by default, rule `context`), of the declared open flights with
a logger interval up to longlags.MAX_DT s (phase_terms.kept_flights; France and outside, plains included). Every run
of every phase is measured, so that a glide can be chained to its climbs downstream.

Per run, from one pass over the fixes: z_a and z_b, the GNSS z (absolute, alt0 is not added) at its start and end; z_top,
the highest z in [t_start, t_end] and t_top, its time (first fix at the maximum); the Lambert-93 positions x, y of the
start (_a), end (_b) and top (_top), and the ground under them g_a, g_b, g_top (universality/terrain.py `ground()`:
IGN BD ALTI 25 m averaged on 200 m blocks, mainland France only, NaN outside). An end of a run is read on the fix nearest
to it; `ok` is false where that fix is more than one logger interval away (the labels reach past the cleaned track):
then every term is NaN. phase_terms is stricter, it wants both ends on fixes, and loses up to 70% of the runs of
2-5 s loggers, whose fix times jitter around the labels. Positions go E, N -> latitude,
longitude with the frame of the flight (lat0, lon0, alt0 of flights_meta, as groups/ground.py) -> Lambert-93
(common/lambert.py).

Heights above ground are z - g (h_top = z_top - g_top, ...); they are left to the steps that use them.

    uv run python heights.py --declared-open --dt5 [--recompute] [--sample N] [--workers W]
        # CACHE/heights_<labels>.parquet (heights_<labels>_sample<N>.parquet with --sample), about 10 min
"""

import importlib.util
import os
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd

import phase_terms
from common.lambert import lambert93
from common.legacy import LocalFrame, enu_to_geodetic, stream_flights
from tamsd import CACHE, FIXES

_spec = importlib.util.spec_from_file_location("universality_terrain", Path(__file__).parents[1] / "universality/terrain.py")
terrain = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(terrain)

POINTS = ("a", "b", "top")
TERMS = ["z_a", "z_b", "z_top", "t_top", *(f"{c}_{p}" for p in POINTS for c in ("x", "y", "g"))]
_STATE = {}


def nearest(t, times):
    """Index of the fix of `t` (sorted) nearest to each of `times`."""
    if len(t) == 1:
        return np.zeros(len(times), int)
    i = np.clip(np.searchsorted(t, times), 1, len(t) - 1)
    return np.where(np.abs(t[i - 1] - times) <= np.abs(t[i] - times), i - 1, i)


def run_heights(t, z, starts, ends, dt):
    """For runs [starts, ends] of one flight with fixes t, z (sorted by t) and logger interval dt: ok (each end has a
    fix within dt), the indices a, b of those nearest fixes and top of the highest z between them (first at the maximum)."""
    a, b = nearest(t, starts), nearest(t, ends)
    tol = dt + 1e-6
    ok = (np.abs(t[a] - starts) <= tol) & (np.abs(t[b] - ends) <= tol) & (b >= a)
    top = np.array([a[i] + int(np.argmax(z[a[i]:b[i] + 1])) if ok[i] else 0 for i in range(len(a))], dtype=np.int64)
    return ok, a, b, top


def positions(e, n, z, frame):
    """Lambert-93 x, y of the local E, N (and z) of a flight in `frame` (lat0, lon0, alt0)."""
    lat, lon = enu_to_geodetic(e, n, z, LocalFrame(*frame))
    return lambert93(np.asarray(lat, float), np.asarray(lon, float))


def flight_terms(fixes, starts, ends, dt, frame, dem):
    """The TERMS of the runs [starts, ends] of one flight as a dict of arrays (NaN where not ok)."""
    fixes = fixes.sort_values("t", kind="stable")
    t, z, e, n = (fixes[c].to_numpy(float) for c in ("t", "z", "E", "N"))
    ok, a, b, top = run_heights(t, z, np.asarray(starts, float), np.asarray(ends, float), dt)
    out = {"z_a": z[a], "z_b": z[b], "z_top": z[top], "t_top": t[top]}
    for p, i in zip(POINTS, (a, b, top)):
        x, y = positions(e[i], n[i], z[i], frame)
        out[f"x_{p}"], out[f"y_{p}"], out[f"g_{p}"] = x, y, terrain.ground(dem, x, y)
    return {k: np.where(ok, np.asarray(v, float), np.nan) for k, v in out.items()} | {"ok": ok}


def _init():
    _STATE["dem"] = terrain.load()


def _job(flight, fixes, starts, ends, dt, frame):
    return flight, flight_terms(fixes, starts, ends, dt, frame, _STATE["dem"])


def measure(runs, flights, limit=None, workers=os.cpu_count()):
    """The runs of `runs` (phase_terms.processed) with ok and TERMS; `flights` is phase_terms.kept_flights()."""
    meta = pd.read_parquet(FIXES["para"].parent / "flights_meta.parquet", columns=["flight_id", "lat0", "lon0", "alt0"])
    meta = meta.set_index(meta["flight_id"].astype("int64"))
    number = flights["flight"]
    bounds = runs.groupby("flight", sort=False).indices
    found = {}

    def store(future):
        flight, terms = future.result()
        found[flight] = terms

    with ProcessPoolExecutor(workers, initializer=_init) as pool:
        pending, sent = set(), 0
        for fixes in stream_flights(FIXES["para"], ["t", "E", "N", "z"]):
            fid = int(fixes["flight_id"].iat[0])
            flight = number.get(fid)
            if flight is None or flight not in bounds:
                continue
            m = meta.loc[fid]
            frame = (m["lat0"], m["lon0"], 0.0 if pd.isna(m["alt0"]) else m["alt0"])
            idx = bounds[flight]
            pending.add(pool.submit(_job, flight, fixes, runs["t_start"].to_numpy()[idx], runs["t_end"].to_numpy()[idx],
                                    float(runs["dt"].iat[idx[0]]), frame))
            sent += 1
            if sent % 10000 == 0:
                print(sent, "flights sent", flush=True)
            if len(pending) >= 3 * workers:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    store(future)
            if limit and sent >= limit:
                break
        for future in pending:
            store(future)
    cols = {k: np.full(len(runs), np.nan) for k in TERMS}
    ok = np.zeros(len(runs), bool)
    for flight, terms in found.items():
        idx = bounds[flight]
        ok[idx] = terms["ok"]
        for k in TERMS:
            cols[k][idx] = terms[k]
    out = runs[["flight", "fid", "seg", "phase", "t_start", "t_end", "dt", "s"]].assign(ok=ok, **cols)
    out["phase"] = out["phase"].astype("category")
    for k in TERMS:
        if not k.startswith(("x_", "y_")):
            out[k] = out[k].astype(np.float32)
    return out if not limit else out[out["flight"].isin(list(found))]


if __name__ == "__main__":
    sample = int(sys.argv[sys.argv.index("--sample") + 1]) if "--sample" in sys.argv else None
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else os.cpu_count()
    path = CACHE / (f"heights_{phase_terms.SET}" + (f"_sample{sample}" if sample else "") + ".parquet")
    if path.exists() and "--recompute" not in sys.argv:
        out = pd.read_parquet(path)
    else:
        kept = phase_terms.kept_flights()
        out = measure(phase_terms.processed(phase_terms.SET, kept), kept, sample, workers)
        out.to_parquet(path, index=False)
    on = out["ok"] & out["g_a"].notna()
    print(path.name, len(out), "runs,", out["flight"].nunique(), "flights; ok", f"{out['ok'].mean():.3f},",
          "start on the DEM", f"{on.mean():.3f}")
    for phase in ("climb", "transition"):
        r = out[on & (out["phase"] == phase)]
        print(phase, len(r), "runs; median h_a, h_b, h_top (m):",
              *(round(float((r[f"z_{p}"] - r[f"g_{p}"]).median())) for p in POINTS))
