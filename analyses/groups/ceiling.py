"""The ceiling of the air, not of the pilot: step 2 of analyses/motion/ceiling_plan.md.

Climbs: those of heights.py (refit, measured, top on the DEM). A cell is 25 km x 25 km of Lambert-93 (squares
aligned on multiples of CELL_M) x local day (Europe/Paris) x 2-h bin of the local hour, all read at the top of the
climb. The ground of a cell is the mean of the 200 m DEM blocks of its square (NaN when less than half of them are on
the DEM); its terrain class is that mean read with the edges of universality/terrain.py (plains < 300 m <= hills <
800 m <= low mountains < 1500 m <= high mountains), so the class belongs to the cell, not to the flight.

In a cell, a flight with at least MIN_CLIMBS climbs there has its own top: the highest of them, as top_c = z_top -
ground of the cell (the height above the mean terrain, the ceiling used downstream), top_h = z_top - ground under
that top, and top_z = z_top. top_h is kept only for comparison: in the mountains the ground under a top spreads by
500-700 m within a cell (crest or valley), so top_h records where the top sat more than the air. A flight with one
climb in a cell sits about 18% below the others (it only passes through), hence MIN_CLIMBS. The ceiling seen by
flight f is the median of the tops of the OTHER flights of the cell (leave one flight out, each flight weighs one);
it is kept where the cell has at least MIN_OTHERS other flights.

Checks, per cell class, in metres (ceiling.json):
- halves: in cells with at least 2 MIN_OTHERS flights, two random halves of the flights; the median |a - b| should be
  small against the same between two random cells of the class (this one mixes places, seasons and days);
- days: a half of a cell against a half of another day at the same square and slot: does the ceiling tell days
  apart at a fixed place? (between days >> between halves);
- the halves by cell size, 6-9 and 10 or more flights.

    uv run python ceiling.py --declared-open --dt5    # after heights.py; seconds
        # CACHE/ceiling_refit.parquet (flight, cell and its columns, tops, ceilings), out/<run>/open_declared_dt5/ceiling.json
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

import phase_terms
from tamsd import CACHE, LABELS, OUT

_spec = importlib.util.spec_from_file_location("universality_terrain", Path(__file__).parents[1] / "universality/terrain.py")
terrain = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(terrain)

CELL_M = 25_000.0
HOURS = 2
MIN_OTHERS = 3
MIN_CLIMBS = 2
SEED = 20261204


def cell_keys(x, y, utc):
    """Integer columns of the cell of Lambert-93 x, y at UTC seconds: ix, iy, day (local date as YYYYMMDD), slot
    (local hour // HOURS)."""
    local = pd.to_datetime(np.asarray(utc, float), unit="s", utc=True).tz_convert("Europe/Paris")
    return pd.DataFrame({"ix": np.floor(np.asarray(x) / CELL_M).astype(np.int64), "iy": np.floor(np.asarray(y) / CELL_M).astype(np.int64),
                         "day": (local.year * 10000 + local.month * 100 + local.day).to_numpy(np.int64),
                         "slot": (local.hour // HOURS).to_numpy(np.int64)})


def leave_one_out_median(cell, value):
    """For each row, the median of `value` over the other rows of its `cell` (NaN when it is alone)."""
    order = np.lexsort((value, cell))
    c, v = np.asarray(cell)[order], np.asarray(value, float)[order]
    starts = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
    out = np.full(len(v), np.nan)
    for s, e in zip(starts, np.r_[starts[1:], len(v)]):
        vals = v[s:e]
        m = len(vals)
        if m < 2:
            continue
        # without the j-th of a sorted array of m: median of m - 1 values
        k = m - 1
        lo, hi = (k - 1) // 2, k // 2  # positions in the reduced array
        j = np.arange(m)
        pick = lambda p: vals[np.where(p < j, p, p + 1)]
        out[s:e] = (pick(lo) + pick(hi)) / 2
    res = np.empty(len(v))
    res[order] = out
    return res


def cell_ground(ix, iy, dem):
    """Mean ground of the 25 km squares (ix, iy) on the DEM grid `dem` (terrain.load()); NaN where less than half
    of the blocks are on the DEM."""
    z, k = dem["z"], int(round(CELL_M / dem["cell"]))
    out = np.full(len(ix), np.nan)
    for i, (a, b) in enumerate(zip(np.asarray(ix), np.asarray(iy))):
        c0 = int(round((a * CELL_M - dem["x0"]) / dem["cell"]))
        r0 = int(round((dem["y0"] - (b + 1) * CELL_M) / dem["cell"]))
        block = np.asarray(z[max(r0, 0):max(r0 + k, 0), max(c0, 0):max(c0 + k, 0)], float)
        ok = np.isfinite(block)
        if ok.sum() >= 0.5 * k * k:
            out[i] = block[ok].mean()
    return out


def cell_class(ground):
    """Terrain class names of mean cell grounds (edges of universality/terrain.py; unknown where NaN)."""
    names = np.array(terrain.CLASSES + (terrain.UNKNOWN,))
    return names[np.where(np.isfinite(ground), np.digitize(ground, terrain.EDGES_M), len(terrain.CLASSES))]


def tops(climbs, min_climbs=MIN_CLIMBS):
    """Per (cell, flight) with at least `min_climbs` climbs in the cell: top_c, top_h, top_z (the highest climb), and
    n_flights of the cell."""
    t = climbs.groupby(["cell", "flight"], sort=False).agg(n=("z_top", "size"), top_z=("z_top", "max"), top_h=("h_top", "max"),
                                                           ground=("ground", "first")).reset_index()
    t = t[t["n"] >= min_climbs].drop(columns="n")
    t["top_c"] = t["top_z"] - t["ground"]
    t["n_flights"] = t.groupby("cell")["flight"].transform("size")
    return t.reset_index(drop=True)


def split_halves(t, rng, column="top_c", min_flights=2 * MIN_OTHERS):
    """Median `column` of two random halves of the flights of each cell with at least `min_flights`: cell, a, b."""
    t = t[t["n_flights"] >= min_flights].copy()
    t["half"] = t.groupby("cell")["flight"].transform(lambda s: rng.permutation(len(s)) % 2)
    m = t.groupby(["cell", "half"])[column].median().unstack()
    return m.rename(columns={0: "a", 1: "b"}).reset_index()


def other_day(halves, zone):
    """For each cell of `halves`, the index of another cell of the same `zone` (square and slot, another day) in a
    cyclic order of the zone; -1 when the zone has one cell."""
    z = np.asarray(zone)
    order = np.lexsort((np.arange(len(z)), z))
    zs = z[order]
    starts = np.flatnonzero(np.r_[True, zs[1:] != zs[:-1]])
    ends = np.r_[starts[1:], len(zs)]
    nxt = np.full(len(z), -1)
    for s, e in zip(starts, ends):
        if e - s > 1:
            nxt[order[s:e]] = order[np.r_[s + 1:e, s]]
    return nxt


def metres(halves, nxt, rng):
    """Median |a - b| of the halves, of a half against a half of another day at the same place (nxt), and of two
    random cells; with the counts."""
    a, b = halves["a"].to_numpy(), halves["b"].to_numpy()
    days = nxt >= 0
    return {"cells": int(len(a)), "halves_m": float(np.median(np.abs(a - b))),
            "other_day_cells": int(days.sum()), "other_day_m": float(np.median(np.abs(a[days] - b[nxt[days]]))) if days.any() else None,
            "random_cells_m": float(np.median(np.abs(a - b[rng.permutation(len(b))])))}


def climbs_table():
    """The measured climbs with their top on the DEM: flight, z_top, h_top, the cell columns, cell (integer key),
    ground and cls of the cell."""
    h = pd.read_parquet(CACHE / f"heights_{phase_terms.SET}.parquet",
                        columns=["flight", "phase", "ok", "t_top", "z_top", "g_top", "x_top", "y_top"])
    c = h[(h["phase"] == "climb") & h["ok"] & h["g_top"].notna()].reset_index(drop=True)
    utc0 = pd.read_parquet(LABELS / "flights.parquet", columns=["flight", "utc0"]).set_index("flight")["utc0"]
    keys = cell_keys(c["x_top"], c["y_top"], utc0.reindex(c["flight"]).to_numpy() + c["t_top"].to_numpy())
    c = pd.concat([c[["flight", "z_top"]], keys], axis=1).assign(h_top=(c["z_top"] - c["g_top"]).to_numpy())
    c["cell"] = c.groupby(["ix", "iy", "day", "slot"], sort=True).ngroup()
    squares = c[["ix", "iy"]].drop_duplicates().reset_index(drop=True)
    squares["ground"] = cell_ground(squares["ix"], squares["iy"], terrain.load())
    squares["cls"] = cell_class(squares["ground"].to_numpy())
    return c.merge(squares, on=["ix", "iy"], how="left")


def checks(t, rng):
    """The checks of the module docstring per cell class, for top_c and top_h."""
    out = {}
    for cls, g in t[t["cls"] != terrain.UNKNOWN].groupby("cls"):
        res = {}
        for col in ("top_c", "top_h"):
            halves = split_halves(g, rng, col)
            if not len(halves):
                continue
            info = g.drop_duplicates("cell").set_index("cell").reindex(halves["cell"])
            zone = (info["ix"].astype(str) + "_" + info["iy"].astype(str) + "_" + info["slot"].astype(str)).to_numpy()
            size = info["n_flights"].to_numpy()
            res[col] = metres(halves, other_day(halves, zone), rng)
            if col == "top_c":
                for name, keep in (("6-9", size < 10), ("10+", size >= 10)):
                    h = halves[keep].reset_index(drop=True)
                    res[f"top_c_size_{name}"] = metres(h, other_day(h, zone[keep]), rng) if len(h) else None
        out[cls] = res
    return out


if __name__ == "__main__":
    c = climbs_table()
    t = tops(c).merge(c.drop_duplicates("cell")[["cell", "ix", "iy", "day", "slot", "cls"]], on="cell")
    for col in ("c", "h", "z"):
        t[f"ceil_{col}"] = leave_one_out_median(t["cell"].to_numpy(), t[f"top_{col}"].to_numpy())
        t.loc[t["n_flights"] < MIN_OTHERS + 1, f"ceil_{col}"] = np.nan
    t.to_parquet(CACHE / f"ceiling_{phase_terms.SET}.parquet", index=False)
    kept = t[t["ceil_c"].notna()]
    result = {"min_climbs": MIN_CLIMBS, "min_others": MIN_OTHERS, "cells": int(t["cell"].nunique()),
              "cells_kept": int(kept["cell"].nunique()), "flight_cells_kept": int(len(kept)), "flights_kept": int(kept["flight"].nunique()),
              "by_class": {k: {"cells": int(g["cell"].nunique()), "flight_cells": int(len(g)), "median_ground": float(g["ground"].median()),
                               "median_ceil_c": float(g["ceil_c"].median()), "median_ceil_h": float(g["ceil_h"].median()),
                               "median_ceil_z": float(g["ceil_z"].median())} for k, g in kept.groupby("cls")},
              "checks": checks(t, np.random.default_rng(SEED))}
    out = OUT.with_name(OUT.name + "_dt5")
    out.mkdir(parents=True, exist_ok=True)
    (out / "ceiling.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
