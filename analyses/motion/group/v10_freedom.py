"""Freedom-of-choice test of the group effect (groups v10): does company help where the place leaves the pilot free to choose, and not where it is a corridor?

Intuition under test: where motion is constrained to one dimension (ridge, valley, wind) a group cannot help; with freedom of choice (2D) it could. The group effects G - A (company) and G - P (company beyond
the place; P = near miss, v7 labels) are compared between windows whose PLACE is a corridor and windows whose place is open, with a measure of the place that company cannot change.

Place anisotropy S (steps `map`): the coarse routes of every flight of the relief80 cache (Lambert-93) give at every coarse point the heading theta of the chord to the point CHORD_M further along the route.
Per (5 km cell, date) the sums of cos 2theta, sin 2theta and the number of points are stored (axial order: a ridge flown both ways has theta and theta + pi, the same axis). For a window that starts at (x, y)
on date d: S = |sum (cos 2theta + i sin 2theta)| / n over the 3 x 3 block of cells around (x, y), summing every date EXCEPT d (leave-day-out: the window's own day, and so its own company, never enters).
S = 1: a corridor flown along one axis; S = 0: headings in every direction. NaN where the block holds fewer than MIN_N points of other days.

Lowland (step `wind`): there are no ridges to follow, the constraint is the wind: the day-region wind of a flight = median of the day winds (wind_terrain, median |W| of the flight's climb-wind windows)
of the OTHER flights of the same date whose take-off is within WIND_KM (never the flight's own wind; NaN with fewer than MIN_OTHERS such flights). Low tercile = calm = open ("2D").

Run (step `run`): per terrain (high, low mountains: terciles of S; lowland: terciles of the day-region wind) the terciles are cut on all ok windows of the terrain, with no label. In each tercile and in
`all`: G - A (g, a), P - A (p, a_clean), G - P (g, p), the weights `full` of v6_past, the pigeonhole draws of v4. Outcomes: net speed |position(t + L) - position(t)| / L (km/h, coarse route), mean_search
(s), search_found (share), both from the phase windows of v7. Interaction I = diff(2D tercile = lowest S) - diff(1D tercile = highest S), per bootstrap draw, same draws. Quotes: value and bands at 95%
and 98.3% (Bonferroni over the 3 outcomes). Counts per tercile are printed before the bootstrap. `yardstick`: contrast HM - LL (and LM - LL) of each outcome over all ok windows, to read a result as
a share of the relief contrast.

    common/memguard.sh 2 uv run python -m analyses.motion.group.v10_freedom map
    common/memguard.sh 2 uv run python -m analyses.motion.group.v10_freedom wind
    [XC_FREEZE=1] common/memguard.sh 6 uv run python -m analyses.motion.group.v10_freedom run [--terrains high low lowland] [--Ls 2000 1000]
    common/memguard.sh 1 uv run python -m analyses.motion.group.v10_freedom report

Step `alpha` (2026-12-14, high and low mountains, L = 2000 s, D = 600 s; JSON freedom_alpha.json, the freedom.json of the run is not touched): the same cells with the alpha* of the ITT windows
(v4.read_itt, v6.prepare, the same labels, ok mask and S, so the same windows as the net-speed cells; the net speed of `all`, t1, t3 is recomputed and must equal freedom.json). Per stratum (all, t1, t2, t3) and kind
GA, GP: net speed (compare_rows) and alpha* G - A, G - P at the key lag 0.8 L of v4 (1500 s), design `w` (the other side reweighted on `full`), all three objects of v4.OBJ_NAMES, headline `flight` (numbers_tex.KEY_OBJ);
interaction I = gap(t1) - gap(t3) per draw, on the draws of v4.compare_alpha (aligned with Dm). Each value also as a share of the relief contrast: alpha* |LL - HM| (LL - LM) of all flights at the key lag
(relief80_groups_decisive.json:t5/contrast, flight object), net speed |HM - LL| (freedom.json yardstick). `control_quintiles`: a control DECLARED AFTER seeing the tercile result, NOT pre-registered: the same
comparisons in the lowest 20% (q1, S <= 20th percentile) and the highest 20% (q5, S >= 80th percentile) of S, cuts on the same ok windows, with the counts of G, A, P, the mean S of each quintile and I = diff(q1) - diff(q5).

    [XC_FREEZE=1] common/memguard.sh 8 uv run python -m analyses.motion.group.v10_freedom alpha [--terrains high low] [--Ls 2000]
    common/memguard.sh 1 uv run python -m analyses.motion.group.v10_freedom alpha-report
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("XC_ITT4000", "1")

import argparse
import json
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.group import v4
from analyses.motion.group import v6_past as v6
from analyses.motion.group import v7_clock_past as v7
from analyses.motion.group import v9_decisive as v9
from analyses.motion.paper import wind_terrain as wt
from analyses.motion.unified import relief80_common as rc

MAIN = Path("/Users/matteodisante/local_master_thesis/xc-lab")
HERE = Path(__file__).parent
OUT_DIR = Path(os.environ.get("V10_OUT", HERE / "out" / "v10_freedom"))
OUT = OUT_DIR / ("freedom.json" if fz.FREEZE else "freedom_lab.json")
OUT_ALPHA = OUT_DIR / ("freedom_alpha.json" if fz.FREEZE else "freedom_alpha_lab.json")
DECISIVE_JSON = v4.HERE / "out" / "freeze" / "relief80_groups_decisive.json"
CELL_M = 5000.0  # m, cell of the anisotropy map
CHORD_M = 5000.0  # m, route length of the chord that gives the heading
MIN_N = 50  # points of other days under which S is NaN
BLOCK = 1  # the block is (2 BLOCK + 1)^2 cells
GRID = 2048  # key = (day * GRID + ix) * GRID + iy
WIND_KM = 50.0  # km, take-offs of the same day that count as the region
MIN_OTHERS = 3
SPACE = Path(os.environ.get("V10_CACHE", f"/Volumes/SSD_DISANTE/xc-lab/groups_v10_freedom_cell{int(CELL_M / 1000)}km_chord{int(CHORD_M / 1000)}km"))
MAP, TAKEOFFS, WIND = SPACE / "map.parquet", SPACE / "takeoffs.parquet", SPACE / "wind.parquet"
V7_JSON = v9.V7_JSON
LEAD_JSON = v9.LEAD_JSON
MIN_FLIGHTS = v9.MIN_FLIGHTS
COMPARISONS = {"GA": "G_past - A_past (company)", "PA": "P_past - A_past (place: near miss)", "GP": "G_past - P_past (company beyond place)"}
OUTCOMES = ("net_speed", "mean_search", "search_found")
UNITS = {"net_speed": "km/h", "mean_search": "s", "search_found": "share"}
LEVELS = {"b95": (2.5, 97.5), "b983": (100 * 0.05 / 3 / 2, 100 - 100 * 0.05 / 3 / 2)}  # 95% and 98.3% (Bonferroni over 3 outcomes)
QUINTILES = ("q1", "q5")  # lowest and highest fifth of S (the declared control of step `alpha`)
KEY_OBJ = "flight"  # the object the groups paper quotes (numbers_tex.KEY_OBJ)
ALPHA_TERRAINS = ("high", "low")  # S terrains (the lowland has the wind)
ALPHA_LS = (2000,)
TERCILES = ("t1", "t2", "t3")  # lowest to highest S (lowland: wind); t1 = 2D (open, calm), t3 = 1D (corridor, windy)
SORT = {"high": "S", "low": "S", "lowland": "wind"}
D_S = (600,)
LS = (2000, 1000)
# the columns of the small window matrix: the phase columns the outcomes need, then the displacement and the count of windows with one
SMALL = ["d_search", "n_search", "n_found", "n_failed"]
STAMP = {}  # provenance of the run (fz.stamp)
SC = {c: i for i, c in enumerate(SMALL + ["disp", "n_win"])}


def commit():
    try:
        return subprocess.run(["git", "-C", str(MAIN), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return "unknown"


# =====================================================================================================================================================
# the anisotropy map
# =====================================================================================================================================================

def axial_terms(dx, dy):
    """(cos 2 theta, sin 2 theta) of the directions (dx, dy), theta = atan2(dy, dx), without trigonometry; (0, 0) for a zero vector."""
    d2 = np.asarray(dx, float) ** 2 + np.asarray(dy, float) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(d2 > 0, (dx ** 2 - dy ** 2) / d2, 0.0)
        s = np.where(d2 > 0, 2 * dx * dy / d2, 0.0)
    return c, s


def chord_headings(x, y, flight, chord=CHORD_M):
    """For the points (x, y) of the routes (flight = flight index, increasing; points in route order): (valid, dx, dy) of the chord from each point to the first point at least `chord` further along the
    route (path length of the steps); valid = False where the route ends earlier."""
    n = len(x)
    step = np.r_[0.0, np.hypot(np.diff(x), np.diff(y))]
    new = np.r_[True, flight[1:] != flight[:-1]]
    step[new] = 0.0
    s = np.cumsum(step)
    start = np.maximum.accumulate(np.where(new, s, 0.0))
    key = flight.astype(float) * 1e9 + (s - start)
    j = np.searchsorted(key, key + chord, side="left")
    jj = np.minimum(j, n - 1)
    valid = (j < n) & (flight[jj] == flight)
    return valid, x[jj] - x, y[jj] - y


def day_number(date):
    """Days since 1970-01-01 of dates (anything pandas reads); -1 for a date that does not exist (a few flights carry 2000-00-00)."""
    d = pd.to_datetime(pd.Series(np.asarray(date)), errors="coerce")
    return np.where(d.isna(), -1, d.to_numpy().astype("datetime64[D]").astype(np.int64)).astype(np.int64)


def accumulate(ix, iy, day, c, s):
    """DataFrame ix, iy, day, c2, s2, n: sums per (cell, day) of the axial terms c, s."""
    key = (day.astype(np.int64) * GRID + ix) * GRID + iy
    u, inv = np.unique(key, return_inverse=True)
    inv = inv.ravel()
    return pd.DataFrame({"iy": u % GRID, "ix": (u // GRID) % GRID, "day": u // GRID // GRID, "c2": np.bincount(inv, c, len(u)), "s2": np.bincount(inv, s, len(u)), "n": np.bincount(inv, None, len(u)).astype(np.int64)})


def build_map(limit=None):
    """The map and the take-off table of every flight of the relief80 cache (chunk files in the order of flights.parquet); written to SPACE."""
    t0 = time.time()
    fl = rc.load_flights(with_profile90=False)
    days = day_number(fl["date"])
    parts, takeoffs = [], []
    row0 = 0
    for k, f in enumerate(rc.chunk_files()):
        if limit and k >= limit:
            break
        z = np.load(f)
        nc = z["n_coarse"]
        n = len(nc)
        oc = np.r_[0, np.cumsum(nc)]
        flight = np.repeat(np.arange(n), nc)
        lx, ly = z["lx"], z["ly"]
        valid, dx, dy = chord_headings(lx, ly, flight)
        c, s = axial_terms(dx, dy)
        has = np.flatnonzero(nc > 0)
        takeoffs.append(pd.DataFrame({"row": row0 + has, "flight_id": fl["flight_id"].to_numpy()[row0 + has], "day": days[row0 + has], "x0": lx[oc[has]], "y0": ly[oc[has]]}))
        ix, iy = np.floor(lx / CELL_M).astype(np.int64), np.floor(ly / CELL_M).astype(np.int64)
        valid &= days[row0 + flight] >= 0  # a flight without a date has no day to leave out: it is not in the map
        parts.append(accumulate(ix[valid], iy[valid], days[row0 + flight[valid]], c[valid], s[valid]))
        row0 += n
        if k % 40 == 0:
            print(f"chunk {k}: {time.time() - t0:.0f} s", flush=True)
    assert limit or row0 == len(fl)
    m = pd.concat(parts, ignore_index=True).groupby(["day", "ix", "iy"], as_index=False).sum()
    SPACE.mkdir(parents=True, exist_ok=True)
    m.astype({"day": np.int32, "ix": np.int32, "iy": np.int32}).to_parquet(MAP if not limit else SPACE / "map_trial.parquet")
    pd.concat(takeoffs, ignore_index=True).to_parquet(TAKEOFFS if not limit else SPACE / "takeoffs_trial.parquet")
    if not limit:
        (SPACE / "PARAMETERS.md").write_text(
            f"# groups_v10_freedom_cell{int(CELL_M / 1000)}km_chord{int(CHORD_M / 1000)}km\n\n"
            f"Place anisotropy map of the freedom-of-choice test (analyses/motion/group/v10_freedom.py, step `map`), written {time.strftime('%Y-%m-%d')}.\n\n"
            f"- cell {CELL_M:.0f} m (Lambert-93, ix = floor(x / cell)), chord {CHORD_M:.0f} m of route length (heading of the chord from each coarse point to the first point at least that far along the route; no heading where the route ends earlier)\n"
            f"- axial order: per (date, cell) the sums of cos 2theta, sin 2theta and the number of points (columns c2, s2, n; day = days since 1970-01-01)\n"
            f"- source: every flight of the relief80 chunks {rc.CACHE} ({len(fl)} flights, {len(m)} (date, cell) rows, {int(m['n'].sum())} headings), coarse points lx, ly (d0 = 500 m coarse graining)\n"
            f"- takeoffs.parquet: row, flight_id, day, x0, y0 (first coarse point, Lambert-93) of every flight; wind.parquet (step `wind`): day-region wind of each flight (median over the other flights of the day within {WIND_KM:.0f} km)\n"
            f"- S of a window = |sum (c2 + i s2)| / sum n over the 3 x 3 block of cells around its start, every date except its own (leave-day-out); NaN under {MIN_N} points\n"
            f"- code: analyses/motion/group/v10_freedom.py at xc-lab {commit()}\n")
    print(f"map: {len(m)} rows, {time.time() - t0:.0f} s", flush=True)


class Anisotropy:
    """S of a window from the map: the 3 x 3 block of cells around (x, y), every day except the window's own."""

    def __init__(self, m, cell=CELL_M, block=BLOCK, min_n=MIN_N):
        m = m.astype({"day": np.int64, "ix": np.int64, "iy": np.int64})
        self.cell, self.block, self.min_n = cell, block, min_n
        self.ix0, self.iy0 = int(m["ix"].min()) - block, int(m["iy"].min()) - block
        nx, ny = int(m["ix"].max()) + block - self.ix0 + 1, int(m["iy"].max()) + block - self.iy0 + 1
        tot = np.zeros((3, nx, ny))
        np.add.at(tot, (0, m["ix"].to_numpy() - self.ix0, m["iy"].to_numpy() - self.iy0), m["c2"].to_numpy())
        np.add.at(tot, (1, m["ix"].to_numpy() - self.ix0, m["iy"].to_numpy() - self.iy0), m["s2"].to_numpy())
        np.add.at(tot, (2, m["ix"].to_numpy() - self.ix0, m["iy"].to_numpy() - self.iy0), m["n"].to_numpy())
        blk = np.zeros_like(tot)
        for di in range(-block, block + 1):
            for dj in range(-block, block + 1):
                blk += np.roll(np.roll(tot, di, axis=1), dj, axis=2)  # the border cells are empty (padded), so the wrap-around adds nothing
        self.block_sums = blk
        key = (m["day"].to_numpy() * GRID + m["ix"].to_numpy()) * GRID + m["iy"].to_numpy()
        o = np.argsort(key)
        self.key, self.vals = key[o], np.column_stack([m["c2"].to_numpy(), m["s2"].to_numpy(), m["n"].to_numpy()])[o]

    def day_block(self, ix, iy, day):
        """(len, 3): sums (c2, s2, n) over the block of the cells (ix, iy) on `day`."""
        out = np.zeros((len(ix), 3))
        for di in range(-self.block, self.block + 1):
            for dj in range(-self.block, self.block + 1):
                q = (day.astype(np.int64) * GRID + ix + di) * GRID + iy + dj
                p = np.minimum(np.searchsorted(self.key, q), len(self.key) - 1)
                hit = self.key[p] == q
                out[hit] += self.vals[p[hit]]
        return out

    def __call__(self, x, y, day):
        """S of windows starting at the Lambert-93 positions (x, y) on `day` (days since 1970); NaN where the other days hold fewer than min_n points or the cell is off the map."""
        ix, iy = np.floor(np.asarray(x, float) / self.cell).astype(np.int64), np.floor(np.asarray(y, float) / self.cell).astype(np.int64)
        day = np.asarray(day, np.int64)
        inside = (ix >= self.ix0) & (iy >= self.iy0) & (ix < self.ix0 + self.block_sums.shape[1]) & (iy < self.iy0 + self.block_sums.shape[2])
        i, j = np.where(inside, ix - self.ix0, 0), np.where(inside, iy - self.iy0, 0)
        tot = self.block_sums[:, i, j].T
        dy = self.day_block(ix, iy, day)
        rest = tot - dy
        with np.errstate(divide="ignore", invalid="ignore"):
            S = np.hypot(rest[:, 0], rest[:, 1]) / rest[:, 2]
        return np.where(inside & (day >= 0) & (rest[:, 2] >= self.min_n), S, np.nan)


# =====================================================================================================================================================
# the day-region wind of the lowland
# =====================================================================================================================================================

def region_wind(day, x, y, W, km=WIND_KM, min_others=MIN_OTHERS):
    """(wday, n_others) per flight: median of W (m/s, NaN = no wind) of the OTHER flights on the same `day` whose take-off (x, y; m) is within `km`; NaN with fewer than `min_others` such flights with a wind."""
    day, x, y, W = (np.asarray(a) for a in (day, x, y, W))
    out, nn = np.full(len(day), np.nan), np.zeros(len(day), np.int64)
    order = np.argsort(day, kind="stable")
    cuts = np.r_[0, np.flatnonzero(np.diff(day[order])) + 1, len(day)]
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        idx = order[lo:hi]
        has = np.isfinite(W[idx])
        if has.sum() < min_others:
            continue
        d = np.hypot(x[idx][:, None] - x[idx][None, :], y[idx][:, None] - y[idx][None, :]) <= km * 1000
        d &= has[None, :]
        np.fill_diagonal(d, False)  # never the flight's own wind
        n = d.sum(1)
        w = np.where(d, W[idx][None, :], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(w, axis=1)
        out[idx] = np.where(n >= min_others, med, np.nan)
        nn[idx] = n
    return out, nn


def build_wind():
    to = pd.read_parquet(TAKEOFFS)
    fw = wt.flight_wind(wt.read_windows())
    W = fw["W"].reindex(to["flight_id"].to_numpy()).to_numpy(float)
    wday, n = region_wind(to["day"].to_numpy(), to["x0"].to_numpy(), to["y0"].to_numpy(), W)
    out = pd.DataFrame({"flight_id": to["flight_id"].to_numpy(), "W_own": W, "wday": wday, "n_others": n})
    out.to_parquet(WIND)
    print(f"wind: {len(to)} flights, own wind for {np.isfinite(W).sum()}, day-region wind for {np.isfinite(wday).sum()}", flush=True)


# =====================================================================================================================================================
# positions, net speed and the comparison with per-draw rows
# =====================================================================================================================================================

def lambert_at(rows, clock, first, last, n_rows):
    """(x, y) Lambert-93 (m) of the coarse route of the flights `rows` (rows of the chunk table) at the clock (s since the first cleaned fix), clipped to the span `first`, `last` of the route, linear between points
    (as v6_past.route_at, on the Lambert coordinates lx, ly of the chunks instead of the local frame)."""
    rows = np.asarray(rows, np.int64)
    x, y = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    order = np.argsort(rows, kind="stable")
    srt = rows[order]
    row0 = 0
    for f in rc.chunk_files():
        z = np.load(f)
        nc = z["n_coarse"]
        n = len(nc)
        lo, hi = np.searchsorted(srt, [row0, row0 + n])
        if hi > lo:
            sel = order[lo:hi]
            flight = np.repeat(np.arange(n), nc)
            key = flight * v6.T_KEY + z["ct"].astype(float)
            r = rows[sel]
            q = (r - row0) * v6.T_KEY + np.clip(clock[sel], first[r], last[r])
            x[sel], y[sel] = np.interp(q, key, z["lx"]), np.interp(q, key, z["ly"])
        row0 += n
    assert row0 == n_rows
    return x, y


def net_displacement(tracks, row, clock, L):
    """|position(clock + L) - position(clock)| (m) along the coarse route (local frame; the distance does not depend on it)."""
    x0, y0, _ = v6.route_at(tracks, row, clock)
    x1, y1, _ = v6.route_at(tracks, row, clock + L)
    return np.hypot(x1 - x0, y1 - y0)


def outcomes(R, L):
    """{outcome: rows} from the weighted sums R (rows, len(SC)) of the small window matrix."""
    c = lambda name: R[:, SC[name]]
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"net_speed": c("disp") / (c("n_win") * L) * 3.6, "mean_search": c("d_search") / c("n_search"), "search_found": c("n_found") / (c("n_found") + c("n_failed"))}


def compare_rows(U, A, ref_idx, oth_idx, Dm, spec, L):
    """As v9.compare_cols with the per-draw rows kept: counts and, with the other set reweighted to the reference on `spec` (v4.bin_weights), per outcome the rows (point, draws) of ref, oth and ref - oth."""
    if not len(ref_idx) or not len(oth_idx):
        return None
    cell_r, cell_o = U.cell[ref_idx], U.cell[oth_idx]
    br, bo, nbins, _ = v4.make_bins({k: getattr(U, k)[ref_idx] for k, _ in spec}, {k: getattr(U, k)[oth_idx] for k, _ in spec}, spec)
    w_oth, w_ref, ess, _, _ = v4.bin_weights(Dm, cell_r, br, cell_o, bo, nbins)
    X = lambda idx: A[idx]
    (Rr,) = v4.weighted_sums(X, ref_idx, cell_r, br, Dm, (w_ref,))
    (Ra,) = v4.weighted_sums(X, oth_idx, cell_o, bo, Dm, (w_oth,))
    qr, qa = outcomes(Rr, L), outcomes(Ra, L)
    counts = {"flights": int(len(np.intersect1d(U.flight[ref_idx], U.flight[oth_idx]))), "ref_windows": int(len(ref_idx)), "oth_windows": int(len(oth_idx))}
    return {"counts": counts, "ess_other_reweighted": v4.ess_numbers(ess), "ref": qr, "oth": qa, "diff": {k: qr[k] - qa[k] for k in qr}}


def quote(rows):
    """{"value", "b95", "b983"} of rows (row 0 the point, then the draws); the bands are the percentiles LEVELS of the draws, NaN left out."""
    rows = np.asarray(rows, float)
    d = rows[1:]
    if not np.isfinite(rows[0]) or np.isfinite(d).sum() < 5:
        return {"value": None, "b95": [None, None], "b983": [None, None], "n_draws": int(np.isfinite(d).sum())}
    out = {"value": float(rows[0])}
    for k, (lo, hi) in LEVELS.items():
        a, b = np.nanpercentile(d, [lo, hi])
        out[k] = [float(a), float(b)]
    out["n_draws"] = int(np.isfinite(d).sum())
    return out


def interaction_rows(rows_2d, rows_1d):
    """I = value(2D) - value(1D), per draw (the point row included): the rows of the two terciles come from the same draws."""
    return np.asarray(rows_2d, float) - np.asarray(rows_1d, float)


def excludes_zero(q, key="b95"):
    b = q[key]
    return bool(q["value"] is not None and np.isfinite(b).all() and (b[0] > 0 or b[1] < 0))


def tercile_masks(sort_value, valid, cuts=None):
    """({t1, t2, t3}: masks over the windows, cuts): terciles (equal-share classes by quantiles of sort_value over the windows `valid`, no label) of the finite sort values."""
    v = valid & np.isfinite(sort_value)
    if cuts is None:
        cuts = np.quantile(sort_value[v], [1 / 3, 2 / 3])
    cls = np.searchsorted(cuts, sort_value, side="right")
    return {t: v & (cls == i) for i, t in enumerate(TERCILES)}, [float(c) for c in cuts]


def quantile_masks(sort_value, valid, q=0.2):
    """({q1, q5}: masks, cuts [lo, hi]): the lowest and the highest share q of the finite sort values over the windows `valid` (q1: sort_value <= the q-quantile, q5: >= the (1 - q)-quantile; no label)."""
    v = valid & np.isfinite(sort_value)
    lo, hi = np.quantile(sort_value[v], [q, 1 - q])
    with np.errstate(invalid="ignore"):
        return {"q1": v & (sort_value <= lo), "q5": v & (sort_value >= hi)}, [float(lo), float(hi)]


def pct(value, ref):
    """100 * value / |ref| (None if either is missing or ref is 0)."""
    return None if value is None or not ref else 100 * value / abs(ref)


# =====================================================================================================================================================
# the run
# =====================================================================================================================================================

def load_state(phases=True):
    """Everything the cells share: flight table, draws, coarse routes and tracks, contacts, phase windows, the anisotropy and the wind."""
    from analyses.motion.group import near_miss_contacts as nm
    from analyses.motion.group import v5_class as v5

    st = {}
    st["ft"] = ft = v4.flight_table()
    st["Dm"] = v4.draw_matrix(ft["pilot"].to_numpy(), ft["date"].to_numpy(), flight_id=ft.index.to_numpy())
    st["terr"] = v4.piece_terrain()
    st["dep"] = dep = v5.departure_table()
    rows = dep.loc[dep["flight_id"].isin(ft.index), "row"].to_numpy()
    st["route"] = v5.coarse_routes(rows, len(dep))
    st["tracks"] = v6.coarse_tracks(rows, len(dep))
    st["fl_id"], st["fl_t"] = v5.itt_departures()
    st["n_rows"] = len(dep)
    frame = v6.real_frame()
    st["real"], st["near"] = v6.contacts_of(frame, ft), v6.contacts_of(nm.read_all(), ft)
    if phases:  # the net-speed-only step `alpha` does not need the phase windows
        ph = pd.read_parquet(v7.PHASES, columns=["flight_id", "kind", "cls", "duration", "t_start"])
        ph = ph[ph["flight_id"].isin(ft.index) & ph["kind"].isin(v7.KINDS)].astype({"kind": str, "cls": str})
        geom = pd.read_parquet(v7.GEOM)
        geom = geom[geom["ok"]].drop(columns="ok")
        st["pw"] = v7.PhaseWindows(ph.merge(geom, on=["flight_id", "t_start", "kind"], how="left"), ft["cell"])
        del ph, geom
    st["aniso"] = Anisotropy(pd.read_parquet(MAP))
    st["wind"] = pd.read_parquet(WIND).set_index("flight_id")["wday"]
    st["day"] = pd.Series(day_number(ft["date"]), index=ft.index)
    return st


def save_cell(path, key, cell, params=None):
    """Read the JSON afresh, set res['cells'][key] = cell and write it back (runs of other terrains may write the same file)."""
    res = json.loads(path.read_text()) if path.exists() else {}
    if params is not None:
        res.setdefault("params", {}).update({k: v for k, v in params.items() if k not in res.get("params", {})})
    res.setdefault("cells", {})[key] = cell
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.replace(path)


def run_terrain(st, t, L, Ds=D_S, redo=False):
    """All the cells of terrain `t` at window length L: the windows of the terrain, the sort variable (S or day-region wind), the yardstick rows, then per D the labels, terciles and comparisons."""
    ft, Dm, pw, aniso = st["ft"], st["Dm"], st["pw"], st["aniso"]
    todo = [D for D in Ds if redo or not (OUT.exists() and f"{L}/{t}/{D}" in json.loads(OUT.read_text()).get("cells", {}))]
    if not todo:
        print(f"{L}/{t}: done already", flush=True)
        return
    t0 = time.time()
    U = v9.light_itt(ft, st["terr"], L)
    U = v6.prepare(U.take(U.terrain == t), ft, st["dep"], st["route"], st["tracks"], st["fl_id"], st["fl_t"])
    old = U.label[:, 0]
    base_ok = ~np.isnan(U.hour) & ~np.isnan(U.dist) & ~np.isnan(U.elapsed)
    disp = net_displacement(st["tracks"], U.row, U.clock, L)
    a_win = U.start - ft["shift"].reindex(U.flight).to_numpy()
    F = pw.features(U.cell, a_win, L)
    fin = np.isfinite(disp)
    A = np.column_stack([F[:, [v7.COL[c] for c in SMALL]], np.where(fin, disp, 0.0), fin.astype(float)])
    del F
    if SORT[t] == "S":
        x, y = lambert_at(U.row, U.clock, st["tracks"][4], st["tracks"][5], st["n_rows"])
        sort_value = aniso(x, y, st["day"].reindex(U.flight).to_numpy())
    else:
        sort_value = st["wind"].reindex(U.flight).to_numpy(float)
    print(f"{L}/{t}: {U.n} windows, sort variable defined for {np.isfinite(sort_value).mean():.3f} of the ok ones, {time.time() - t0:.0f} s", flush=True)
    # the yardstick rows of the terrain: all base-ok windows, no label
    idx = np.flatnonzero(base_ok)
    (R,) = v4.weighted_sums(lambda i: A[i], idx, U.cell[idx], np.zeros(len(idx), np.int64), Dm, (None,))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / f"yard_{'lab_' if not fz.FREEZE else ''}L{L}_{t}.npy", np.column_stack([outcomes(R, L)[k] for k in OUTCOMES]))
    for D in todo:
        t1 = time.time()
        U.sstr = v6.past_straightness(st["tracks"], U.row, U.clock, D)
        t_real, g, a, p, a_clean = v7.labels(st["real"], st["near"], U.cell, U.utc, old, D)
        ok = base_ok & (U.elapsed >= D) & ~np.isnan(U.sstr)
        terc, cuts = tercile_masks(sort_value, ok)
        strata = {"all": ok, **terc}
        pairs = {"GA": (g, a), "PA": (p, a_clean), "GP": (g, p)}
        counts = {s: {"G": {"windows": int((g & m).sum()), "flights": int(len(np.unique(U.flight[g & m])))}, "A": {"windows": int((a & m).sum()), "flights": int(len(np.unique(U.flight[a & m])))},
                      "P": {"windows": int((p & m).sum()), "flights": int(len(np.unique(U.flight[p & m])))}, "windows_ok": int(m.sum())} for s, m in strata.items()}
        print(f"  {L}/{t}/D={D}: ok windows {ok.sum()}, sort variable NaN {(ok & ~np.isfinite(sort_value)).sum()}, cuts {cuts}", flush=True)
        for s in strata:
            c = counts[s]
            print(f"    {s}: G {c['G']['flights']} fl / {c['G']['windows']} w, A {c['A']['flights']} / {c['A']['windows']}, P {c['P']['flights']} / {c['P']['windows']}", flush=True)
        rows, cell = {}, {"sorting": SORT[t], "cuts": cuts, "L": L, "D": D, "terrain": t, "ok_windows": int(ok.sum()), "ok_sort_nan": int((ok & ~np.isfinite(sort_value)).sum()), "counts": counts, "strata": {}}
        for s, m in strata.items():
            cell["strata"][s] = {}
            for kind, (ref, oth) in pairs.items():
                ri, oi = v4.paired_idx(U, ref & m, oth & m)
                r = compare_rows(U, A, ri, oi, Dm, v6.SPECS["full"], L)
                rows[(s, kind)] = None if r is None else r["diff"]
                cell["strata"][s][kind] = None if r is None else {"counts": r["counts"], "flag_small": bool(r["counts"]["flights"] < MIN_FLIGHTS), "ess_other_reweighted": r["ess_other_reweighted"],
                                                                  "diff": {k: quote(r["diff"][k]) for k in OUTCOMES}, "ref": {k: quote(r["ref"][k]) for k in OUTCOMES}, "oth": {k: quote(r["oth"][k]) for k in OUTCOMES}}
                print(f"    {s} {kind}: flights {0 if r is None else r['counts']['flights']}, {time.time() - t1:.0f} s", flush=True)
        cell["interaction"] = {}
        for kind in pairs:
            r2, r1 = rows[("t1", kind)], rows[("t3", kind)]
            cell["interaction"][kind] = None if r2 is None or r1 is None else {k: quote(interaction_rows(r2[k], r1[k])) for k in OUTCOMES}
        save_cell(OUT, f"{L}/{t}/{D}", cell, params={**run_params(), **STAMP})
        print(f"  {L}/{t}/D={D} written, {time.time() - t1:.0f} s", flush=True)
    del U, A


def run_params():
    p = {"band": f"{fz.LEVEL}% percentile band of the pigeonhole bootstrap ({'x'.join(fz.FACTORS)}) is in the yardstick only; the cells quote the 95% and 98.3% bands (percentiles {LEVELS})", "n_boot": v4.N_BOOT, "freeze": fz.FREEZE,
         "cell_m": CELL_M, "chord_m": CHORD_M, "min_points": MIN_N, "block_cells": 2 * BLOCK + 1, "wind_km": WIND_KM, "min_others": MIN_OTHERS, "D_s": list(D_S), "Ls": list(LS), "spec_full": [[n, c] for n, c in v6.SPECS["full"]],
         "terciles": "cut on all ok windows of the terrain with a defined sort variable, no label; t1 = lowest S (lowland: calmest day-region wind) = 2D, t3 = highest = 1D; interaction = diff(t1) - diff(t3) per draw",
         "outcomes": {k: UNITS[k] for k in OUTCOMES}, "net_speed": "|position(t + L) - position(t)| / L along the coarse route, ratio of sums over windows", "comparisons": COMPARISONS, "map": str(MAP), "wind_table": str(WIND), "min_flights": MIN_FLIGHTS,
         "code_commit": commit()}
    return p


def add_yardstick(L):
    """The relief yardstick of L into the JSON: HM - LL and LM - LL of net speed (own windows, rows saved by run_terrain, same draws), of mean_search and search_found (the v7 JSON of all windows); and `pct`:
    the G - A, P - A, G - P value of every cell as a share of |HM - LL| in percent."""
    rows = {}
    for t in ("high", "low", "lowland"):
        f = OUT_DIR / f"yard_{'lab_' if not fz.FREEZE else ''}L{L}_{t}.npy"
        if f.exists():
            rows[t] = np.load(f)
    v7y = json.loads(V7_JSON.read_text())[str(L)]["yardstick"] if V7_JSON.exists() else {}
    lead = json.loads(LEAD_JSON.read_text())["yardstick"].get(str(L), {}) if LEAD_JSON.exists() else {}
    y = {"source": {"net_speed": "own windows (this script), HM - LL and LM - LL on the same draws", "mean_search": str(V7_JSON), "search_found": str(V7_JSON)}}
    for name, a in (("HM-LL", "high"), ("LM-LL", "low")):
        node = {}
        if a in rows and "lowland" in rows:
            node["net_speed"] = quote(rows[a][:, 0] - rows["lowland"][:, 0])
        for k in ("mean_search", "search_found"):
            if name in v7y:
                node[k] = {"value": v7y[name][k]["value"], "b95": v7y[name][k]["band"], "source": "v7 yardstick (its own draws and band level)"}
        if lead.get(name, {}).get("net_speed"):
            node["net_speed_v8_lead"] = lead[name]["net_speed"]
        y[name] = node
    res = json.loads(OUT.read_text())
    res.setdefault("yardstick", {})[str(L)] = y
    for key, cell in res["cells"].items():
        if cell["L"] != L:
            continue
        yard = y["HM-LL"]
        cell["pct_of_yardstick"] = {}
        for s, kinds in cell["strata"].items():
            for kind, c in kinds.items():
                if c is None:
                    continue
                for k in OUTCOMES:
                    if k in yard and yard[k].get("value"):
                        cell["pct_of_yardstick"].setdefault(s, {}).setdefault(kind, {})[k] = 100 * c["diff"][k]["value"] / abs(yard[k]["value"]) if c["diff"][k]["value"] is not None else None
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.replace(OUT)


def run(terrains, Ls, redo=False):
    STAMP.update(fz.stamp({}, "relief80, freedom-of-choice test (v10)", departure=None)["params"])
    st = load_state()
    for L in Ls:
        for t in terrains:
            run_terrain(st, t, L, redo=redo)
            if OUT.exists():
                add_yardstick(L)
    print("written", OUT, flush=True)


# =====================================================================================================================================================
# the report: every number read from the JSON
# =====================================================================================================================================================

def fmt(q, nd=2):
    if q is None or q.get("value") is None:
        return "NA"
    f = lambda v: f"{v:.{nd}f}"
    return f"{f(q['value'])} [{f(q['b95'][0])}, {f(q['b95'][1])}] [{f(q['b983'][0])}, {f(q['b983'][1])}]"


def report(path=None):
    res = json.loads((path or OUT).read_text())
    lines = []
    for key, c in sorted(res["cells"].items(), key=lambda kv: (-kv[1]["L"], kv[1]["terrain"])):
        lines.append(f"== {key} ({c['sorting']}, cuts {np.round(c['cuts'], 3).tolist()}, ok windows {c['ok_windows']}, sort NaN {c['ok_sort_nan']})")
        for s in ("all",) + TERCILES:
            n = c["counts"][s]
            lines.append(f"  {s}: flights G {n['G']['flights']} A {n['A']['flights']} P {n['P']['flights']}; windows G {n['G']['windows']} A {n['A']['windows']} P {n['P']['windows']}")
        for kind in ("GA", "GP", "PA"):
            for k in OUTCOMES:
                parts = []
                for s in ("t1", "t3"):
                    cs = c["strata"][s][kind]
                    parts.append(f"{s} {fmt(cs['diff'][k]) if cs else 'NA'}" + (" (small)" if cs and cs["flag_small"] else ""))
                i = c["interaction"][kind]
                lines.append(f"  {kind} {k}: " + "; ".join(parts) + f"; I {fmt(i[k]) if i else 'NA'}")
    return "\n".join(lines)


# =====================================================================================================================================================
# step alpha: alpha* per tercile and the declared control on the extreme quintiles of S
# =====================================================================================================================================================

def stratum_counts(U, g, a, p, m):
    f = lambda x: {"windows": int((x & m).sum()), "flights": int(len(np.unique(U.flight[x & m])))}
    return {"G": f(g), "A": f(a), "P": f(p), "windows_ok": int(m.sum())}


def alpha_gap_rows(r, draws):
    """{obj: rows (point, draws)} of the reweighted (`w`) alpha* gap at the key lag, from the result of v4.compare_alpha; None if there is no result."""
    if r is None or not draws:
        return None
    return {obj: np.asarray(draws[obj]["w"]["gap"], float) for obj in v4.OBJ_NAMES}


def compare_stratum(U, A, ref_idx, oth_idx, Dm, L):
    """(record, rows): net speed (compare_rows) and alpha* (v4.compare_alpha) of one stratum and kind; rows = {"net_speed": rows, "alpha": {obj: rows}} for the interactions; (None, None) without a pair."""
    rn = compare_rows(U, A, ref_idx, oth_idx, Dm, v6.SPECS["full"], L)
    if rn is None:
        return None, None
    ra, draws = v4.compare_alpha(U, ref_idx, oth_idx, Dm, v6.SPECS["full"], L)
    rows = alpha_gap_rows(ra, draws)
    rec = {"counts": rn["counts"], "flag_small": bool(rn["counts"]["flights"] < MIN_FLIGHTS), "net_speed": quote(rn["diff"]["net_speed"]), "net_speed_ref": quote(rn["ref"]["net_speed"]), "net_speed_oth": quote(rn["oth"]["net_speed"]),
           "alpha": None if rows is None else {"counts": ra["counts"], "ess_A_reweighted": ra["ess_A_reweighted"], "key_lag": ra["key"]["lag"], "gap": {obj: quote(rows[obj]) for obj in v4.OBJ_NAMES},
                                               "alpha_G": {obj: ra["key"][obj]["w"]["alpha_G"] for obj in v4.OBJ_NAMES}, "alpha_A": {obj: ra["key"][obj]["w"]["alpha_A"] for obj in v4.OBJ_NAMES}}}
    return rec, {"net_speed": rn["diff"]["net_speed"], "alpha": rows}


def interaction_of(rows_a, rows_b):
    """I = rows_a - rows_b per draw for net speed and every object of alpha*; None if one side is missing."""
    if rows_a is None or rows_b is None:
        return None
    out = {"net_speed": quote(interaction_rows(rows_a["net_speed"], rows_b["net_speed"]))}
    out["alpha"] = None if rows_a["alpha"] is None or rows_b["alpha"] is None else {obj: quote(interaction_rows(rows_a["alpha"][obj], rows_b["alpha"][obj])) for obj in v4.OBJ_NAMES}
    return out


def relief_contrast(t, L):
    """The relief contrast the gaps are read against: alpha* |LL - HM| (LL - LM) of all flights at the key lag (decisive t5, flight object) and net speed |HM - LL| (|LM - LL|) of freedom.json (yardstick)."""
    name, ys = {"high": ("LLminusHM", "HM-LL"), "low": ("LLminusLM", "LM-LL")}[t]
    lag = v4.LAG_KEY[L]
    d = json.loads(DECISIVE_JSON.read_text())["t5"]["contrast"][str(lag)][name]
    y = json.loads(OUT.read_text())["yardstick"][str(L)][ys]["net_speed"]
    return {"alpha": {"value": d["value"], "band": d["band"], "lag": lag, "source": f"{DECISIVE_JSON.name}:t5/contrast/{lag}/{name} (flight object, all flights)"},
            "net_speed": {"value": y["value"], "b95": y["b95"], "source": f"{OUT.name}:yardstick/{L}/{ys}/net_speed"}}


def run_alpha_terrain(st, t, L, D=600, redo=False):
    """The cell L/t/D of freedom_alpha.json: strata all, t1-t3 and the declared control q1, q5; kinds GA and GP; net speed and alpha*."""
    key = f"{L}/{t}/{D}"
    if not redo and OUT_ALPHA.exists() and key in json.loads(OUT_ALPHA.read_text()).get("cells", {}):
        print(f"{key}: done already", flush=True)
        return
    t0 = time.time()
    ft, Dm, aniso = st["ft"], st["Dm"], st["aniso"]
    U = v4.read_itt(ft, st["terr"], L)
    U = v6.prepare(U.take(U.terrain == t), ft, st["dep"], st["route"], st["tracks"], st["fl_id"], st["fl_t"])
    old = U.label[:, 0]
    base_ok = ~np.isnan(U.hour) & ~np.isnan(U.dist) & ~np.isnan(U.elapsed)
    disp = net_displacement(st["tracks"], U.row, U.clock, L)
    fin = np.isfinite(disp)
    A = np.column_stack([np.zeros((U.n, len(SMALL))), np.where(fin, disp, 0.0), fin.astype(float)])  # only net speed is asked: the phase columns stay 0
    x, y = lambert_at(U.row, U.clock, st["tracks"][4], st["tracks"][5], st["n_rows"])
    sort_value = aniso(x, y, st["day"].reindex(U.flight).to_numpy())
    U.sstr = v6.past_straightness(st["tracks"], U.row, U.clock, D)
    _, g, a, p, a_clean = v7.labels(st["real"], st["near"], U.cell, U.utc, old, D)
    ok = base_ok & (U.elapsed >= D) & ~np.isnan(U.sstr)
    terc, cuts = tercile_masks(sort_value, ok)
    quin, qcuts = quantile_masks(sort_value, ok)
    print(f"{key}: {U.n} windows, ok {ok.sum()}, {time.time() - t0:.0f} s; tercile cuts {cuts}, quintile cuts {qcuts}", flush=True)
    strata = {"all": ok, **terc, **quin}
    counts = {s: stratum_counts(U, g, a, p, m) for s, m in strata.items()}
    mean_S = {s: float(np.nanmean(sort_value[m])) for s, m in strata.items()}  # `all` holds the windows whose S is NaN
    for s in strata:
        c = counts[s]
        print(f"    {s}: windows {c['windows_ok']}, mean S {mean_S[s]:.3f}; G {c['G']['flights']} fl / {c['G']['windows']} w, A {c['A']['flights']} / {c['A']['windows']}, P {c['P']['flights']} / {c['P']['windows']}", flush=True)
    pairs = {"GA": (g, a), "GP": (g, p)}
    recs, rows = {}, {}
    for s, m in strata.items():
        for kind, (ref, oth) in pairs.items():
            ri, oi = v4.paired_idx(U, ref & m, oth & m)
            recs[(s, kind)], rows[(s, kind)] = compare_stratum(U, A, ri, oi, Dm, L)
            print(f"    {s} {kind}: flights {0 if recs[(s, kind)] is None else recs[(s, kind)]['counts']['flights']}, {time.time() - t0:.0f} s", flush=True)
    pack = lambda names: {s: {kind: recs[(s, kind)] for kind in pairs} for s in names}
    inter = lambda sa, sb: {kind: interaction_of(rows[(sa, kind)], rows[(sb, kind)]) for kind in pairs}
    cell = {"terrain": t, "L": L, "D": D, "sorting": "S", "key_lag": v4.LAG_KEY[L], "headline_object": KEY_OBJ, "design": "w (the other side reweighted to the reference on spec full of v6_past)", "cuts": cuts, "ok_windows": int(ok.sum()),
            "ok_sort_nan": int((ok & ~np.isfinite(sort_value)).sum()), "counts": {s: counts[s] for s in ("all",) + TERCILES}, "mean_S": {s: mean_S[s] for s in ("all",) + TERCILES},
            "strata": pack(("all",) + TERCILES), "interaction": inter("t1", "t3"), "relief_contrast": relief_contrast(t, L),
            "control_quintiles": {"declared": "a control declared after the tercile result, NOT pre-registered: the lowest and the highest 20% of S, cuts on the same ok windows (no label); I = diff(q1) - diff(q5), per draw",
                                  "cuts": qcuts, "counts": {s: counts[s] for s in QUINTILES}, "mean_S": {s: mean_S[s] for s in QUINTILES}, "strata": pack(QUINTILES), "interaction": inter("q1", "q5")}}
    save_cell(OUT_ALPHA, key, cell, params={**run_params(), **STAMP, "step": "alpha", "alpha_design": cell["design"], "key_object": KEY_OBJ, "relief_contrast_source": str(DECISIVE_JSON)})
    print(f"{key} written, {time.time() - t0:.0f} s", flush=True)
    del U, A


def run_alpha(terrains, Ls, redo=False):
    STAMP.update(fz.stamp({}, "relief80, freedom-of-choice test (v10), alpha* and the quintile control", departure=None)["params"])
    st = load_state(phases=False)
    for L in Ls:
        for t in terrains:
            run_alpha_terrain(st, t, L, redo=redo)
    print("written", OUT_ALPHA, flush=True)


def report_alpha(path=None):
    """Text of freedom_alpha.json: per cell the counts, mean S, then net speed and alpha* (headline object) per stratum and the interactions, each also as a percent of the relief contrast."""
    res = json.loads((path or OUT_ALPHA).read_text())
    lines = []

    def line(label, q, ref):
        return f"{label} {fmt(q, 3)}" + ("" if q is None or q.get("value") is None else f" = {pct(q['value'], ref):.0f}% of contrast")

    for key, c in sorted(res["cells"].items(), key=lambda kv: (-kv[1]["L"], kv[1]["terrain"])):
        rc_a, rc_n = c["relief_contrast"]["alpha"]["value"], c["relief_contrast"]["net_speed"]["value"]
        lines.append(f"== {key} (key lag {c['key_lag']} s, object {c['headline_object']}, relief contrast alpha* {rc_a:.3f}, net speed {rc_n:.2f} km/h)")
        for part, node in (("terciles", c), ("control_quintiles (declared, not pre-registered)", c["control_quintiles"])):
            names = ("all",) + TERCILES if part == "terciles" else QUINTILES
            lines.append(f"  -- {part}: cuts {np.round(node['cuts'], 3).tolist()}")
            for s in names:
                n = node["counts"].get(s) or c["counts"][s]
                lines.append(f"  {s}: mean S {node['mean_S'][s]:.3f}; flights G {n['G']['flights']} A {n['A']['flights']} P {n['P']['flights']}; windows G {n['G']['windows']} A {n['A']['windows']} P {n['P']['windows']}")
            for kind in ("GA", "GP"):
                for s in names:
                    r = node["strata"][s][kind]
                    if r is None:
                        lines.append(f"  {kind} {s}: NA")
                        continue
                    lines.append(f"  {kind} {s}: " + line("net speed", r["net_speed"], rc_n) + "; " + (line("alpha*", r["alpha"]["gap"][KEY_OBJ], rc_a) if r["alpha"] else "alpha* NA"))
                i = node["interaction"][kind]
                if i is None:
                    continue
                lines.append(f"  {kind} I: " + line("net speed", i["net_speed"], rc_n) + "; " + (line("alpha*", i["alpha"][KEY_OBJ], rc_a) if i["alpha"] else "alpha* NA"))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("map", "wind", "run", "report", "yardstick", "alpha", "alpha-report"))
    ap.add_argument("--limit", type=int, help="map: only the first chunks (a trial)")
    ap.add_argument("--terrains", nargs="+", default=None)
    ap.add_argument("--Ls", type=int, nargs="+", default=None)
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    if args.step == "map":
        build_map(args.limit)
    elif args.step == "wind":
        build_wind()
    elif args.step == "run":
        run(args.terrains or ["high", "low", "lowland"], args.Ls or list(LS), args.redo)
    elif args.step == "alpha":
        run_alpha(args.terrains or list(ALPHA_TERRAINS), args.Ls or list(ALPHA_LS), args.redo)
    elif args.step == "yardstick":
        for L in args.Ls or list(LS):
            add_yardstick(L)
    elif args.step == "alpha-report":
        print(report_alpha())
    else:
        print(report())
        if OUT_ALPHA.exists():
            print(report_alpha())


if __name__ == "__main__":
    main()
