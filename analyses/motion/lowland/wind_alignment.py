"""Do routes follow the wind? (lowland plan, step 7, Part II.) Alignment of the route with the climb wind against |W|.

Hypothesis, not a claim: in the mountains the route follows the relief, in the lowland the wind gives the direction.

Definitions (nothing else is corrected):
- wind of a 60 min window = vector mean of its climb winds, at least 2 climbs (wind.py, run_wind.py --full);
- route of a window = net ground displacement from its first to its last fix, windows with less than 2 km skipped;
- alignment a = cos(angle between that displacement and the direction the wind blows to): 1 downwind, 0 crosswind, -1 upwind;
- per flight: displacement from takeoff to the farthest point against the mean climb wind of the flight (at least 2 climbs).
Because the climb wind is the drift of the same track, (a) is partly circular (circling in place with the drift gives a = 1). Two
routes made of the glides only (refit state glide) close that: (b) ground frame, the sum of the net ground displacements of the
glides of the window; (c) air frame, each glide minus W times its duration, summed (what the pilot flew through the air). Same
2 km rule, bins, bands, null and differences; keys `*_glide_ground`, `*_glide_air`; per flight, all glides of the flight.
Curves are the mean a (and the share of a > cos 45 deg) in bins of |W|, bands are 90% from bootstrap draws over pilots. The null
pairs each window with the wind of a random window of another flight on another day, of the same population and the same |W|
bin (only the direction is shuffled). Differences at equal wind: bins with at least MIN_WINDOWS windows in both populations,
pilots drawn jointly.

    common/memguard.sh 3 uv run python -m analyses.motion.lowland.wind_alignment [--trial 0.02]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.lowland import wind

OUT = Path(__file__).resolve().parent / "out/wind/full"
SEED = 2026
POPS = ("plain", "hill", "Alps", "Pyrenees")
LOWLAND, MOUNTAIN = ("plain", "hill"), ("Alps", "Pyrenees")
EDGES = np.array([0, 1, 2, 3, 4, 6, np.inf])
BIN_LABELS = ["0-1", "1-2", "2-3", "3-4", "4-6", "6+"]
MIN_DISP_M = 2000.0
MIN_CLIMBS = 2
COS45 = float(np.cos(np.pi / 4))
N_BOOT = 200
N_NULL = 20
MIN_WINDOWS = 100
SPLIT_MS = 3.0  # the two bins of the per-region numbers: |W| below and from 3 m/s
BIG_MS = 3.0  # the per-flight histogram
GLIDE_VARIANTS = ("glide_ground", "glide_air")  # b: sum of the ground displacements of the glides; c: the same minus W T (air frame)
VECTORS = {"glide_ground": ("gg_x", "gg_y"), "glide_air": ("ga_x", "ga_y")}  # columns of the route vector of a window or flight


# ---- geometry (pure, tested) ----

def alignment(dx, dy, wx, wy):
    """Cosine of the angle between the displacement (dx, dy) and the wind vector (wx, wy) (the direction the wind blows to);
    NaN where either is zero."""
    dx, dy, wx, wy = (np.asarray(a, float) for a in (dx, dy, wx, wy))
    n = np.hypot(dx, dy) * np.hypot(wx, wy)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(n > 0, (dx * wx + dy * wy) / n, np.nan)


def bin_index(speed, edges=EDGES):
    """Bin of each |W| (0 for [edges[0], edges[1]), ...); -1 where it is NaN or outside."""
    s = np.asarray(speed, float)
    b = np.searchsorted(edges, s, side="right") - 1
    return np.where(np.isfinite(s) & (b >= 0) & (b < len(edges) - 1), b, -1)


def window_displacements(pcs, window_s=wind.WINDOW_S):
    """Net ground displacement from the first to the last fix of each window of a flight: {window: (dx, dy)}. `pcs` is the list
    of (grid, pos, st) of wind.flight_estimates; the window of a fix is grid // window_s."""
    first, last = {}, {}
    for grid, pos, _ in pcs:
        if len(grid) == 0:
            continue
        w = (np.asarray(grid) // window_s).astype(int)
        for k in np.unique(w):
            idx = np.flatnonzero(w == k)
            a, b = idx[0], idx[-1]
            if k not in first or grid[a] < first[k][0]:
                first[k] = (grid[a], pos[a])
            if k not in last or grid[b] > last[k][0]:
                last[k] = (grid[b], pos[b])
    return {int(k): (float(last[k][1][0] - first[k][1][0]), float(last[k][1][1] - first[k][1][1])) for k in first}


def glide_vectors(pcs, window_s=wind.WINDOW_S):
    """Glide segments (runs of state 0 in `pcs`), cut at the window boundaries. Returns ({window: (gx, gy, T)}, (gx, gy, T)) with
    the sum of the net ground displacements of the segments (m) and their total duration T (s), per window and for the flight.
    The air-frame vector of a window with wind W is (gx, gy) - W T."""
    win, tot = {}, np.zeros(3)
    for grid, pos, st in pcs:
        d = np.diff(np.concatenate([[0], (np.asarray(st) == 0).astype(int), [0]]))
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            idx = np.arange(a, min(b, len(pos) - 1) + 1)  # the segment and the fix that ends it
            w = (np.asarray(grid)[idx] // window_s).astype(int)
            for k in np.unique(w):
                m = idx[w == k]
                v = np.append(pos[m[-1]] - pos[m[0]], grid[m[-1]] - grid[m[0]])
                win[int(k)] = win.get(int(k), np.zeros(3)) + v
                tot = tot + v
    return {k: tuple(float(x) for x in v) for k, v in win.items()}, tuple(float(x) for x in tot)


def farthest(pcs):
    """Displacement (dx, dy) from the takeoff (first fix of the flight) to the farthest fix; (NaN, NaN) with no fix."""
    pcs = [p for p in pcs if len(p[0])]
    if not pcs:
        return float("nan"), float("nan")
    p0 = min(pcs, key=lambda p: p[0][0])[1][0]
    best = np.zeros(2)
    for _, pos, _ in pcs:
        d = pos - p0
        i = np.argmax(np.hypot(d[:, 0], d[:, 1]))
        if np.hypot(*d[i]) > np.hypot(*best):
            best = d[i]
    return float(best[0]), float(best[1])


# ---- tallies and bootstrap over pilots (pure, tested) ----

def tally(pilot, b, a, n_pilots, nb):
    """(n_pilots, nb, 3): per pilot and bin the count, the sum of a and the count of a > cos 45 deg. Items with b < 0 or a NaN are dropped."""
    pilot, b, a = np.asarray(pilot), np.asarray(b), np.asarray(a, float)
    ok = (b >= 0) & np.isfinite(a)
    flat = pilot[ok] * nb + b[ok]
    size = n_pilots * nb
    out = np.stack([np.bincount(flat, minlength=size), np.bincount(flat, weights=a[ok], minlength=size),
                    np.bincount(flat, weights=(a[ok] > COS45).astype(float), minlength=size)], axis=-1)
    return out.reshape(n_pilots, nb, 3)


def boot_weights(mask, rng, n_draw=N_BOOT):
    """(n_draw, P) counts of a resampling with replacement of the pilots where mask is True (zeros elsewhere)."""
    idx = np.flatnonzero(mask)
    w = np.zeros((n_draw, len(mask)))
    if not len(idx):
        return w
    for d in range(n_draw):
        w[d] = np.bincount(rng.choice(idx, len(idx)), minlength=len(mask))
    return w


def _means(sums):
    """(..., nb, 3) sums -> mean a and share of a > cos 45 deg; NaN in an empty bin."""
    n = sums[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(n > 0, sums[..., 1] / n, np.nan), np.where(n > 0, sums[..., 2] / n, np.nan)


def band(x):
    """90% band over the draws (axis 0), NaN-aware, all-NaN columns give NaN."""
    with np.errstate(all="ignore"):
        return np.nanpercentile(x, 5, axis=0), np.nanpercentile(x, 95, axis=0)


def curve(S, weights, labels):
    """Curve of the tally S (P, nb, 3) with its bootstrap band: one dict per bin."""
    tot = S.sum(axis=0)
    mean, share = _means(tot)
    bm, bs = _means(np.einsum("dp,pbk->dbk", weights, S))
    (lo, hi), (slo, shi) = band(bm), band(bs)
    return [dict(bin=lab, n=int(tot[i, 0]), mean=mean[i], lo=lo[i], hi=hi[i], share=share[i], share_lo=slo[i], share_hi=shi[i])
            for i, lab in enumerate(labels)]


def difference(SA, SB, weights, labels, min_n=MIN_WINDOWS):
    """Mean(A) - mean(B) per bin where both have at least min_n items, with the band of the joint draws `weights`."""
    ta, tb = SA.sum(axis=0), SB.sum(axis=0)
    ma, sa = _means(ta)
    mb, sb = _means(tb)
    da, dsa = _means(np.einsum("dp,pbk->dbk", weights, SA))
    db, dsb = _means(np.einsum("dp,pbk->dbk", weights, SB))
    (lo, hi), (slo, shi) = band(da - db), band(dsa - dsb)
    return [dict(bin=lab, n_a=int(ta[i, 0]), n_b=int(tb[i, 0]), diff=ma[i] - mb[i], lo=lo[i], hi=hi[i],
                 diff_share=sa[i] - sb[i], share_lo=slo[i], share_hi=shi[i])
            for i, lab in enumerate(labels) if ta[i, 0] >= min_n and tb[i, 0] >= min_n]


def null_draw(b, fid, date, pool_b, pool_fid, pool_date, rng, tries=40):
    """For each item (bin b, flight fid, day date) the index of a random item of the pool in the same bin from another flight on
    another day; -1 where none was found."""
    out = np.full(len(b), -1)
    for k in np.unique(b[b >= 0]):
        i = np.flatnonzero(b == k)
        cand = np.flatnonzero(pool_b == k)
        if not len(cand):
            continue
        j = cand[rng.integers(0, len(cand), len(i))]
        for _ in range(tries):
            bad = (pool_fid[j] == fid[i]) | (pool_date[j] == date[i])
            if not bad.any():
                break
            j[bad] = cand[rng.integers(0, len(cand), bad.sum())]
        bad = (pool_fid[j] == fid[i]) | (pool_date[j] == date[i])
        out[i[~bad]] = j[~bad]
    return out


# ---- tables ----

def add_glide_alignment(t, wx, wy):
    """Columns gg_x/gg_y (ground-frame glide vector), ga_x/ga_y (air frame: minus W T) and a_glide_ground, a_glide_air (NaN where the
    vector is under MIN_DISP_M) of a table with gl_gx, gl_gy, gl_T and a wind in the columns wx, wy."""
    t["gg_x"], t["gg_y"] = t["gl_gx"], t["gl_gy"]
    t["ga_x"], t["ga_y"] = t["gl_gx"] - t[wx] * t["gl_T"], t["gl_gy"] - t[wy] * t["gl_T"]
    for name, (vx, vy) in VECTORS.items():
        t["a_" + name] = np.where(np.hypot(t[vx], t[vy]) >= MIN_DISP_M, alignment(t[vx], t[vy], t[wx], t[wy]), np.nan)


def window_table(c, w, meta):
    """Windows with a climb wind: columns pop, pilot, flight_id, date, label, W (|W|), a (NaN under MIN_DISP_M or without direction)."""
    w = w[w["n_climbs"] >= MIN_CLIMBS].merge(meta[["flight_id", "pilot", "label"]], on="flight_id", how="left")
    w["W"] = np.hypot(w["climb_wx"], w["climb_wy"])
    disp = np.hypot(w["disp_dx"], w["disp_dy"])
    a = alignment(w["disp_dx"], w["disp_dy"], w["climb_wx"], w["climb_wy"])
    w["a"] = np.where(disp >= MIN_DISP_M, a, np.nan)
    add_glide_alignment(w, "climb_wx", "climb_wy")
    return w.rename(columns={"group": "pop"})


def flight_table(c, f, meta):
    """Flights with at least MIN_CLIMBS climb winds: mean climb wind, takeoff-to-farthest displacement and its alignment."""
    m = c.groupby("flight_id").agg(wx=("wx", "mean"), wy=("wy", "mean"), n=("wx", "size"))
    f = f.merge(m, left_on="flight_id", right_index=True).merge(meta[["flight_id", "pilot", "label"]], on="flight_id", how="left")
    f = f[f["n"] >= MIN_CLIMBS].copy()
    f["W"] = np.hypot(f["wx"], f["wy"])
    disp = np.hypot(f["far_dx"], f["far_dy"])
    f["a"] = np.where(disp >= MIN_DISP_M, alignment(f["far_dx"], f["far_dy"], f["wx"], f["wy"]), np.nan)
    add_glide_alignment(f, "wx", "wy")
    return f.rename(columns={"group": "pop"})


def quart(x):
    x = pd.Series(x).dropna()
    return None if x.empty else dict(median=float(x.median()), q1=float(x.quantile(0.25)), q3=float(x.quantile(0.75)), n=int(len(x)))


def clean(o):
    """JSON-ready: numpy to python, NaN to None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    return o


# ---- the analysis ----

def window_variant(wt, name, S_ref, pmask_ref, P, nb, rng):
    """Curves, null and lowland - mountain differences of the route vector `name` (glide_ground or glide_air) of the windows.
    The null pairs the vector of a window with the wind of a random window of another flight on another day, same population and
    |W| bin; for the air frame the vector keeps the wind of its own window. Returns a dict."""
    vx, vy = VECTORS[name]
    col = "a_" + name
    S, pm, Sn, out = {}, {}, {}, dict(counts={}, curves={}, null={})
    for pop in POPS:
        t = wt[wt["pop"] == pop]
        used = t[np.isfinite(t[col])]
        S[pop] = tally(used["pc"].to_numpy(), used["b"].to_numpy(), used[col].to_numpy(), P, nb)
        pm[pop] = np.bincount(used["pc"], minlength=P) > 0
        out["counts"][pop] = dict(windows_used=len(used), flights_used=int(used["flight_id"].nunique()), pilots_used=int(pm[pop].sum()),
                                  mean_a=float(used[col].mean()) if len(used) else None,
                                  share_a_gt_cos45=float((used[col] > COS45).mean()) if len(used) else None,
                                  glide_vector_km=quart(np.hypot(used[vx], used[vy]) / 1000))
        reps = []
        for _ in range(N_NULL):
            j = null_draw(used["b"].to_numpy(), used["flight_id"].to_numpy(), used["date"].to_numpy(),
                          t["b"].to_numpy(), t["flight_id"].to_numpy(), t["date"].to_numpy(), rng)
            ok = j >= 0
            an = alignment(used[vx].to_numpy()[ok], used[vy].to_numpy()[ok], t["climb_wx"].to_numpy()[j[ok]], t["climb_wy"].to_numpy()[j[ok]])
            reps.append(tally(used["pc"].to_numpy()[ok], used["b"].to_numpy()[ok], an, P, nb))
        Sn[pop] = np.mean(reps, axis=0)
        wts = boot_weights(pm[pop], rng)
        out["curves"][pop] = curve(S[pop], wts, BIN_LABELS)
        out["null"][pop] = curve(Sn[pop], wts, BIN_LABELS)
    out["difference"] = {}
    pairs = {f"{a}-{b}": ((a,), (b,)) for a in LOWLAND for b in MOUNTAIN}
    pairs["lowland-mountain"] = (LOWLAND, MOUNTAIN)
    for pname, (A, B) in pairs.items():
        mask = np.any([pm[p] for p in A + B], axis=0)
        out["difference"][pname] = difference(sum(S[p] for p in A), sum(S[p] for p in B), boot_weights(mask, rng), BIN_LABELS)
    return out


def flight_variant(ft, name, P, nb, rng):
    """Per flight: all glides of the flight against the flight's mean climb wind (ground or air frame): curves and the |W| >= BIG_MS
    histogram per population."""
    col = "a_" + name
    out = dict(curves={}, big=dict(threshold_ms=BIG_MS, hist_edges=list(np.linspace(-1, 1, 21)), pops={}))
    hist = {}
    for pop in POPS:
        t = ft[ft["pop"] == pop]
        used = t[np.isfinite(t[col])]
        Sf = tally(used["pc"].to_numpy(), used["b"].to_numpy(), used[col].to_numpy(), P, nb)
        out["curves"][pop] = dict(flights_with_wind=len(t), flights_used=len(used),
                                  curve=curve(Sf, boot_weights(np.bincount(used["pc"], minlength=P) > 0, rng), BIN_LABELS))
        big = used[used["W"] >= BIG_MS][col].to_numpy()
        hist[pop] = big
        out["big"]["pops"][pop] = dict(n=len(big), mean=float(big.mean()) if len(big) else None,
                                       share_gt_cos45=float((big > COS45).mean()) if len(big) else None,
                                       counts=np.histogram(big, bins=np.linspace(-1, 1, 21))[0].tolist())
    return out, hist


def analyse(c, w, f, meta, seed=SEED):
    """Everything: dict for alignment.json, plus the tables the figure needs."""
    rng = np.random.default_rng(seed)
    pilots = pd.Index(meta["pilot"].astype(str).unique())
    P = len(pilots)
    wt = window_table(c, w, meta)
    ft = flight_table(c, f, meta)
    pil = dict(zip(pilots, range(P)))
    wt["pc"] = wt["pilot"].astype(str).map(pil).astype(int)
    ft["pc"] = ft["pilot"].astype(str).map(pil).astype(int)
    wt["b"], ft["b"] = bin_index(wt["W"]), bin_index(ft["W"])
    nb = len(BIN_LABELS)
    res = dict(definitions=dict(window_s=wind.WINDOW_S, min_climbs=MIN_CLIMBS, min_displacement_m=MIN_DISP_M, bins=BIN_LABELS,
                                n_boot=N_BOOT, n_null=N_NULL, min_windows_in_diff=MIN_WINDOWS, seed=seed))
    S, pmask, Sn = {}, {}, {}
    res["counts"], res["curves"], res["null"] = {}, {}, {}
    for pop in POPS:
        t = wt[wt["pop"] == pop]
        used = t[np.isfinite(t["a"])]
        S[pop] = tally(used["pc"].to_numpy(), used["b"].to_numpy(), used["a"].to_numpy(), P, nb)
        pmask[pop] = np.bincount(used["pc"], minlength=P) > 0
        res["counts"][pop] = dict(windows_with_wind=len(t), flights_with_wind=int(t["flight_id"].nunique()),
                                  windows_used=len(used), flights_used=int(used["flight_id"].nunique()), pilots_used=int(pmask[pop].sum()),
                                  wind_speed_windows=quart(t["W"]), wind_speed_used=quart(used["W"]),
                                  mean_a=float(used["a"].mean()) if len(used) else None,
                                  share_a_gt_cos45=float((used["a"] > COS45).mean()) if len(used) else None)
        # null: the wind of another flight on another day, same |W| bin
        pool = t
        reps = []
        for _ in range(N_NULL):
            j = null_draw(used["b"].to_numpy(), used["flight_id"].to_numpy(), used["date"].to_numpy(),
                          pool["b"].to_numpy(), pool["flight_id"].to_numpy(), pool["date"].to_numpy(), rng)
            ok = j >= 0
            an = alignment(used["disp_dx"].to_numpy()[ok], used["disp_dy"].to_numpy()[ok],
                           pool["climb_wx"].to_numpy()[j[ok]], pool["climb_wy"].to_numpy()[j[ok]])
            reps.append(tally(used["pc"].to_numpy()[ok], used["b"].to_numpy()[ok], an, P, nb))
        Sn[pop] = np.mean(reps, axis=0) if reps else np.zeros_like(S[pop])
        wts = boot_weights(pmask[pop], rng)
        res["curves"][pop] = curve(S[pop], wts, BIN_LABELS)
        res["null"][pop] = curve(Sn[pop], wts, BIN_LABELS)
    # equal wind: lowland minus mountain, pilots drawn jointly
    pairs = {f"{a}-{b}": ((a,), (b,)) for a in LOWLAND for b in MOUNTAIN}
    pairs["lowland-mountain"] = (LOWLAND, MOUNTAIN)
    res["difference"] = {}
    for name, (A, B) in pairs.items():
        SA, SB = sum(S[p] for p in A), sum(S[p] for p in B)
        mask = np.any([pmask[p] for p in A + B], axis=0)
        res["difference"][name] = difference(SA, SB, boot_weights(mask, rng), BIN_LABELS)
    # per lowland region, two |W| bins
    res["region"] = {}
    edges2 = np.array([0, SPLIT_MS, np.inf])
    lw = wt[wt["pop"].isin(LOWLAND) & np.isfinite(wt["a"])].copy()
    lw["b2"] = bin_index(lw["W"], edges2)
    for lab, t in sorted(lw.groupby("label")):
        S2 = tally(t["pc"].to_numpy(), t["b2"].to_numpy(), t["a"].to_numpy(), P, 2)
        cur = curve(S2, boot_weights(np.bincount(t["pc"], minlength=P) > 0, rng), [f"<{SPLIT_MS:g}", f">={SPLIT_MS:g}"])
        res["region"][lab] = dict(lt3=cur[0], ge3=cur[1])
    # per flight: takeoff to the farthest point against the flight's mean climb wind
    res["flight"] = dict(curves={}, big=dict(threshold_ms=BIG_MS, hist_edges=list(np.linspace(-1, 1, 21)), pops={}))
    hist = {}
    for pop in POPS:
        t = ft[(ft["pop"] == pop)]
        used = t[np.isfinite(t["a"])]
        Sf = tally(used["pc"].to_numpy(), used["b"].to_numpy(), used["a"].to_numpy(), P, nb)
        res["flight"]["curves"][pop] = dict(flights_with_wind=len(t), flights_used=len(used),
                                            curve=curve(Sf, boot_weights(np.bincount(used["pc"], minlength=P) > 0, rng), BIN_LABELS))
        big = used[used["W"] >= BIG_MS]["a"].to_numpy()
        h = np.histogram(big, bins=np.linspace(-1, 1, 21))[0]
        hist[pop] = big
        res["flight"]["big"]["pops"][pop] = dict(n=len(big), mean=float(big.mean()) if len(big) else None,
                                                 share_gt_cos45=float((big > COS45).mean()) if len(big) else None, counts=h.tolist())
    extra = dict(wt=wt, hist=hist, hist_glide_air=None)
    for name in GLIDE_VARIANTS:  # b and c: routes made of the glides only
        v = window_variant(wt, name, S, pmask, P, nb, rng)
        res[f"counts_{name}"], res[f"curves_{name}"], res[f"null_{name}"], res[f"difference_{name}"] = \
            v["counts"], v["curves"], v["null"], v["difference"]
        res[f"flight_{name}"], h = flight_variant(ft, name, P, nb, rng)
        extra[f"hist_{name}"] = h
    return res, extra


# ---- figure ----

def draw(res, extra, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analyses.motion import figstyle
    colour = {"plain": "#8fd18f", "hill": "#1b6b3a", "Alps": "#9a9a9a", "Pyrenees": "#4d4d4d"}  # no blue, no orange
    figstyle.apply(8)
    fig, ax = plt.subplots(2, 3, figsize=(figstyle.TEXT_WIDTH_IN * 1.5, 5.3))
    x = np.arange(len(BIN_LABELS))
    # top row: mean alignment against |W| for the three route directions
    for a, (suffix, title) in zip(ax[0], (("", "whole window (a)"), ("_glide_ground", "glides only, ground frame (b)"),
                                          ("_glide_air", "glides only, air frame (c)"))):
        for k, pop in enumerate(POPS):
            dx = (k - 1.5) * 0.09
            cur, nul = pd.DataFrame(res["curves" + suffix][pop]), pd.DataFrame(res["null" + suffix][pop])
            a.fill_between(x + dx, cur["lo"].astype(float), cur["hi"].astype(float), color=colour[pop], alpha=0.25, lw=0)
            a.plot(x + dx, cur["mean"].astype(float), color=colour[pop], lw=figstyle.LW, marker="o", ms=2.5, label=pop)
            a.plot(x + dx, nul["mean"].astype(float), color=colour[pop], lw=0.8, ls=(0, (1.5, 1.5)))
        a.axhline(0, color=figstyle.GUIDE, lw=0.6, zorder=0)
        a.set_ylim(-0.25, 1.02)
        a.set_xticks(x, BIN_LABELS)
        a.set_xlabel("wind speed $|W|$ (m/s)")
        a.set_title(title, fontsize=8)
    ax[0, 0].set_ylabel("mean alignment $a$ (dotted: null)")
    ax[0, 0].legend(frameon=False, fontsize=7, loc="lower right", handletextpad=0.3)
    wt = extra["wt"]
    b = ax[1, 0]
    bins = np.arange(0, 12.5, 0.5)
    for pop in POPS:
        v = wt.loc[(wt["pop"] == pop) & np.isfinite(wt["a"]), "W"]
        if len(v):
            b.hist(np.clip(v, 0, 11.99), bins=bins, histtype="step", color=colour[pop], lw=figstyle.LW, density=True)
    for e in EDGES[1:-1]:
        b.axvline(e, color=figstyle.GUIDE, lw=0.4, zorder=0)
    b.set_xlabel("wind speed $|W|$ (m/s)")
    b.set_ylabel("density of windows")
    hb = np.linspace(-1, 1, 21)
    for c, key, lab in ((ax[1, 1], "hist", "whole flight (a)"), (ax[1, 2], "hist_glide_air", "glides only, air frame (c)")):
        for pop in POPS:
            v = extra[key][pop]
            if len(v):
                c.hist(v, bins=hb, histtype="step", color=colour[pop], lw=figstyle.LW, density=True)
        c.axvline(COS45, color=figstyle.GUIDE, lw=0.6, ls=(0, (3, 2)))
        c.set_xlabel(f"per-flight alignment, {lab}, $|W| \\geq {BIG_MS:g}$ m/s", fontsize=7)
        c.set_ylabel("density of flights")
    for q, s_ in zip(ax.ravel(), "abcdef"):
        figstyle.letter(q, s_)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trial", type=float, default=1.0, help="the scale used in run_wind.py --full --sample")
    args = p.parse_args()
    folder = OUT if args.trial == 1.0 else OUT / f"trial{args.trial:g}"
    c, w, f = (pd.read_parquet(folder / n) for n in ("wind_climbs.parquet", "wind.parquet", "flights.parquet"))
    meta = pd.read_parquet(folder / "meta.parquet")
    res, extra = analyse(c, w, f, meta)
    (folder / "alignment.json").write_text(json.dumps(clean(res), indent=1))
    draw(res, extra, folder / "alignment.pdf")
    print(json.dumps(clean({p_: res["counts"][p_] for p_ in POPS}), indent=0)[:1500])


if __name__ == "__main__":
    main()
