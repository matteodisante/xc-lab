"""Round-2 referee tests of the group effect on alpha* (groups outline v3 headline: equal windows, paired flights, A reweighted to the position of G). Writes out/relief80_groups_v4.json,
one key per test:

  test1_itt        intent-to-treat: windows [t, t + L] from start points every 5 min along each paired flight (itt_windows.py), labelled by the state of the pilot at t (G or A, whatever the state afterwards),
                   G - A of alpha* per terrain, L = 1000, 2000 s, raw and with A reweighted to G on (position decile x hour-of-day tercile); the grouping runs q = 0.1 (headline), 0.05 and 0.2
                   (the contact checks: the runs with a looser contact rule without the heading condition do not exist, only the q variants of the same rule)
  test2_current    the current design (equal windows cut from inside the stretches, v3_windows kind 0): G - A with A reweighted on position only (the v3 headline) and on position x parent-stretch-length
                   tercile x hour tercile
  test3_carryover  alone windows just before a G stretch against just after (kinds 1, 2 of v3_windows) and G against A windows at least 1 h from any G stretch (kind 3), raw and reweighted
  test4_terrain    from the draws of tests 1 and 2: room-left ratio (alpha*_G - alpha*_A) / (1 - alpha*_A) per terrain, the high mountains - lowland difference (same draws), and the lowland upper band
  test5_clock      glides and climbs per hour, mean glide duration, G / A ratio per terrain, ITT windows and the equal windows (reweighted as test 1 and 2)
  test6_memory     heading memory C(u) of the route at u = 1, 3, 10 km in the ITT windows, G against A reweighted; turn-backs per 100 km of detectable route (chords of 3 km inside the window)

Bands. One pigeonhole bootstrap for everything (relief80_common.TwoWay: pilots and calendar days drawn independently, a flight is a cell weighing a_pilot * b_day), N_BOOT = 200 draws, 90% percentile
band (5-95), on the table of all flights of the ITT cache, so every comparison and every contrast between terrains uses the same draws. Reweighting: the bins of the weights (deciles of position,
terciles of hour and of parent length, edges at the G windows of the comparison) are fixed at the point estimate; the weight of a bin is recomputed INSIDE each draw from the draw's weights of the
flights: w = (weight of the G windows of the bin) / (weight of the A windows of the bin), 0 where either is empty, and then the G windows of an empty bin are left out too (common support, in
that draw). A weight scales the sums of a window, which weights it in every ratio of the chain of alpha* (as equal_windows.alphas). ESS = Kish (sum u)^2 / sum u^2 of the window weights u of the
reweighted set, at the point estimate and over the draws.

    common/memguard.sh 4 uv run python -m analyses.motion.group.v4 [--tests 1 2 3 4 5 6]
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix

from analyses.motion import freeze as fz
from analyses.motion.decomposition import aggregate, selection, sums
from analyses.motion.group import equal_windows as ew
from analyses.motion.group import itt_windows as itt
from analyses.motion.group import load, matched, summary_sag
from analyses.motion.group import v3_windows as vw
from analyses.motion.group.phase_states import PATH as PHASES
from analyses.motion.model import corr
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
OUT = HERE / "out" / ("freeze" if fz.FREEZE else "") / "relief80_groups_v4.json"  # the number freeze (XC_FREEZE=1) writes to out/freeze/
N_BOOT = fz.nboot(200)  # lab 200 draws, freeze 1000
PCT = fz.PCT  # lab 90% percentile band (5-95), freeze 95% (2.5-97.5)
LS = (1000, 2000)  # s, window lengths of the v3 (equal windows) cache and of the ITT cache itt.cache_for((1000, 2000))
EXTRA_LS = (4000,) if os.environ.get("XC_ITT4000") == "1" else ()  # the number freeze adds an ITT cache of L = 4000 s only (itt_windows.py, ITT_LS=4000); the v3 cache has no such L
LS_ITT = LS + EXTRA_LS  # the lengths of the ITT tests (1, 5 itt, 6)
ITT_OF = {L: itt.cache_for(LS if L in LS else (L,)) for L in LS + (4000,)}
LAG_KEY = {1000: 710, 2000: 1500, 4000: 2760}  # s, the lag of the gap the outline quotes (the last lag of the window, 0.8 L)
TERRAINS = ew.TERRAINS  # lowland, low, high
OBJ_NAMES = ew.OBJ_NAMES  # route_clock, flight, route
O = len(OBJ_NAMES)
DECILES, HOUR_BINS, LEN_BINS = 10, 3, 3
W_M = 3000.0  # m, chord of the turn-back detector (unified/turnbacks.py)
M_PER_100KM = 1e5
CHUNK_WIN = 20000  # windows per block of the weighted sums
AT_M = tuple(itt.U_TARGET_M)


# --- the bootstrap and the weights ---------------------------------------------------------------------------------------------------

def quote(draws):
    """{"value", "band"} of rows `draws` (row 0 the estimate, the others the bootstrap draws), NaN left out of the band."""
    draws = np.asarray(draws, float)
    lo, hi = np.nanpercentile(draws[1:], PCT, axis=0)
    return {"value": draws[0].tolist(), "band": [np.asarray(lo).tolist(), np.asarray(hi).tolist()]}


def q1(draws):
    """quote of a vector of rows (one number): {"value", "band": [lo, hi]}."""
    q = quote(np.asarray(draws, float)[:, None])
    return {"value": q["value"][0], "band": [q["band"][0][0], q["band"][1][0]]}


def draw_matrix(pilot, date, n_boot=N_BOOT, flight_id=None):
    """(1 + n_boot, flights): row 0 ones (the point estimate), then the weights a_pilot * b_day of the draws of relief80_common.TwoWay."""
    table = pd.DataFrame({"pilot": pilot, "date": date})
    if flight_id is not None:  # the take-off site of the flights (the third factor of the freeze)
        table["flight_id"] = np.asarray(flight_id)
    tw = rc.TwoWay(table, n_boot=n_boot)
    return np.vstack([np.ones(len(pilot))] + [tw.w(b) for b in range(n_boot)])


def edges_of(x, k):
    """The k - 1 inner quantile edges of x (k equal-share classes); k = a sequence of edges (a categorical variable, e.g. the opening class code 0, 1, 2 with edges 0.5, 1.5) is returned as it is."""
    if np.ndim(k):
        return np.asarray(k, float)
    return np.quantile(x, np.linspace(0, 1, k + 1)[1:-1])


def classify(x, edges):
    return np.searchsorted(edges, x, side="right")


def make_bins(var_ref, var_oth, spec):
    """Bins of the reweighting: `spec` = [(name, classes)], `var_*` = {name: values}; edges at the reference windows. Returns (bin_ref, bin_oth, nbins, {name: edges})."""
    ref = np.zeros(len(next(iter(var_ref.values()))), np.int64)
    oth = np.zeros(len(next(iter(var_oth.values()))), np.int64)
    nbins, edges = 1, {}
    for name, k in spec:
        e = edges_of(var_ref[name], k)
        edges[name] = e.tolist()
        n = len(e) + 1
        ref, oth = ref * n + classify(var_ref[name], e), oth * n + classify(var_oth[name], e)
        nbins *= n
    return ref, oth, nbins, edges


def hist(cell, bin_, nbins, ncell):
    """Sparse (cells, bins) number of windows."""
    return csr_matrix((np.ones(len(cell)), (cell, bin_)), shape=(ncell, nbins))


def bin_weights(D, cell_ref, bin_ref, cell_oth, bin_oth, nbins):
    """Per draw row the weights of the bins and the Kish ESS of the other set: w_oth (rows, bins), w_ref (rows, bins) in {0, 1} (the reference windows of the bins with support), ess (rows, 2: of the
    window weights, and of the flight weights = the sum of the weights of the windows of each flight),
    and (rows, bins) the weighted counts of the two sets."""
    ncell = D.shape[1]
    Hr, Ho = hist(cell_ref, bin_ref, nbins, ncell), hist(cell_oth, bin_oth, nbins, ncell)
    gb, ab = (Hr.T @ D.T).T, (Ho.T @ D.T).T
    support = (gb > 0) & (ab > 0)
    w_oth = np.divide(gb, ab, out=np.zeros_like(gb), where=support)
    w_ref = support.astype(float)
    s1 = (w_oth * ab).sum(1)
    s2 = (w_oth ** 2 * (Ho.T @ (D ** 2).T).T).sum(1)
    u_cell = D * (Ho @ w_oth.T).T  # (rows, cells): weight of the windows of the other set in each flight
    with np.errstate(divide="ignore", invalid="ignore"):
        ess = np.column_stack([s1 ** 2 / s2, u_cell.sum(1) ** 2 / (u_cell ** 2).sum(1)])
    return w_oth, w_ref, ess, gb, ab


def weighted_sums(X_of, idx, cell, bin_, D, weights):
    """Rows (estimate, draws) of sum_i w[r, bin_i] D[r, cell_i] X_i over the windows `idx` for each weight matrix in `weights` (None = no bin weight). X_of(idx block) -> (block, columns).
    Returns a list of (rows, columns)."""
    out = None
    for a in range(0, len(idx), CHUNK_WIN):
        sel = slice(a, a + CHUNK_WIN)
        X = X_of(idx[sel])
        base = D[:, cell[sel]]
        if out is None:
            out = [np.zeros((D.shape[0], X.shape[1])) for _ in weights]
        for k, w in enumerate(weights):
            out[k] += (base if w is None else base * w[:, bin_[sel]]) @ X
    return out


def ess_numbers(ess):
    """{"windows", "flights"}: the Kish ESS of the reweighted set, at the point estimate (row 0), the median and the 90% band over the draws."""
    return {k: {"point": float(ess[0, i]), "median": float(np.nanmedian(ess[1:, i])), "band": [float(np.nanpercentile(ess[1:, i], PCT[0])), float(np.nanpercentile(ess[1:, i], PCT[1]))]}
            for i, k in enumerate(("windows", "flights"))}


# --- the data of the windows ---------------------------------------------------------------------------------------------------------------

class Universe:
    """The windows of one L of one source as arrays, and the helpers common to the tests: `flight`, `cell` (row of the flight in the draws), `terrain`, `pos`, `hour`, plus the source's own fields."""

    def __init__(self, **arrays):
        self.__dict__.update(arrays)

    @property
    def n(self):
        return len(self.flight)

    def take(self, mask):
        """The windows where `mask` (boolean over the windows) holds."""
        return Universe(**{k: (v[mask] if isinstance(v, np.ndarray) and v.shape[:1] == (len(mask),) else v) for k, v in self.__dict__.items()})


def flight_table():
    """DataFrame by flight_id (the flights of the ITT cache): pilot, date, utc0 (unix, start of the flight), shift (file clock minus viewer clock), cell (row)."""
    ids, shift = [], []
    for f in sorted(itt.ITT.glob("chunk_*.npz")):
        z = np.load(f)
        ids.append(z["fl_id"])
        shift.append(z["fl_shift"])
    ids, shift = np.concatenate(ids), np.concatenate(shift)
    keep = load.in_population(ids)  # motion's flights only: the ITT cache holds the few that have the raw-fix departure but no coarse-route one
    ids, shift = ids[keep], shift[keep]
    table, _ = selection.selected()
    table = table.set_index("flight_id").loc[ids]
    flights = pd.read_parquet(selection.RUN / "flights.parquet", columns=["discipline", "flight_id", "utc0"])
    flights = flights[flights["discipline"] == "para"].astype({"flight_id": np.int64}).drop_duplicates("flight_id").set_index("flight_id")["utc0"]
    return pd.DataFrame({"pilot": table["pilot"].to_numpy(), "date": table["date"].to_numpy(), "utc0": flights.reindex(ids).to_numpy(), "shift": shift,
                         "cell": np.arange(len(ids))}, index=pd.Index(ids, name="flight_id"))


def hour_of_day(ft, flight, start, L):
    """Hour of the day (UTC, 0-24) of the middle of the windows (file-clock `start`) of `flight`."""
    f = ft.reindex(flight)
    unix = f["utc0"].to_numpy() + (start - f["shift"].to_numpy()) + L / 2
    return (unix % 86400) / 3600


def piece_terrain():
    """Series by flight_id * PIECE_KEY + piece: lowland, low, high (the range label of the piece in step 1)."""
    ranges = selection.piece_ranges(load.STEP1 / load.STEP1_NAME)
    key = ranges["flight_id"].to_numpy(np.int64) * load.PIECE_KEY + ranges["piece"].to_numpy(np.int64)
    return pd.Series(ranges["range"].to_numpy(), index=key).str.split("/").str[0]


def read_itt(ft, terr, L):
    """The ITT windows of length L (the cache chunks): Universe with flight, cell, terrain, pos, hour, label (windows x runs), start, and the sums sum2 (windows, objects, lags), dir, n_tb, coarse_len.
    Windows of flights outside the flight table are dropped (`dropped` of the Universe)."""
    keep = ("flight_id", "piece", "start", "label", "dir_num", "dir_cnt", "route_L", "n_tb", "coarse_len")
    K = int((sums.LAGS <= 0.8 * L).sum())
    folder = ITT_OF[L]
    parts = {k: [] for k in keep + ("sum2",)}
    span_id, span_a, span_b = [], [], []
    for f in sorted(folder.glob("chunk_*.npz")):
        z = np.load(f)
        s = z["L"] == L
        for k in keep:
            parts[k].append(z[k][s])
        parts["sum2"].append(np.stack([z[c][s][:, :K] for _, c in ew.OBJECTS], 1))
        span_id.append(z["fl_id"]), span_a.append(z["fl_a"]), span_b.append(z["fl_b"])
    d = {k: np.concatenate(v) for k, v in parts.items()}
    del parts
    first = pd.Series(np.concatenate(span_a), index=np.concatenate(span_id))
    last = pd.Series(np.concatenate(span_b), index=first.index)
    flight = d["flight_id"]
    a, b = first.reindex(flight).to_numpy(), last.reindex(flight).to_numpy()
    cell = ft["cell"].reindex(flight).to_numpy()
    good = ~np.isnan(cell)
    cell = np.where(good, cell, 0).astype(np.int64)
    key = flight.astype(np.int64) * load.PIECE_KEY + d["piece"].astype(np.int64)
    U = Universe(L=L, flight=flight, cell=cell, terrain=terr.reindex(key).to_numpy(), pos=(d["start"] + L / 2 - a) / (b - a), hour=hour_of_day(ft, flight, d["start"], L), start=d["start"],
                 label=d["label"], sum2=d["sum2"], npairs=np.broadcast_to(np.maximum(L + 1 - sums.LAGS[:K], 0), (len(flight), K)), K=K, dir_num=d["dir_num"], dir_cnt=d["dir_cnt"],
                 route_L=d["route_L"], n_tb=d["n_tb"], coarse_len=d["coarse_len"].astype(float), dropped=int((~good).sum()))
    return U.take(good) if not good.all() else U


def read_v3(ft, m, plan, L, kinds):
    """The windows of the v3 cache of length L and of the kinds in `kinds` (v3_windows.KINDS): Universe with flight, cell, terrain, pos, hour, population of the parent stretch (1 A, 2 G), kind,
    parent_T, start, and the sums."""
    sel = np.flatnonzero((plan["L"] == L) & np.isin(plan["kind"], kinds))
    row = plan["row"][sel]
    K = int((sums.LAGS <= 0.8 * L).sum())
    parts = {k: [] for k in ("win_id", "n", "sum2", "sum2_flight", "sum2_route")}
    for f in sorted(vw.V3.glob("chunk_*.npz")):
        z = np.load(f)
        s = np.isin(z["win_id"], sel)
        for k in parts:
            parts[k].append(z[k][s])
    d = {k: np.concatenate(v) for k, v in parts.items()}
    pos_in_plan = np.searchsorted(sel, d["win_id"])  # sel is sorted, win_id of the v3 plan are 0..n-1 in order
    r = row[pos_in_plan]
    start = plan["start"][sel][pos_in_plan]
    flight = m["flight_id"][r]
    sum2 = np.stack([d[a][:, :K] for _, a in ew.OBJECTS], 1)
    cell = ft["cell"].reindex(flight).to_numpy()
    good = ~np.isnan(cell)
    cell = np.where(good, cell, 0).astype(np.int64)
    U = Universe(L=L, flight=flight, cell=cell, terrain=m["terrain"][r], population=m["population"][r], kind=plan["kind"][sel][pos_in_plan],
                 parent_T=m["T"][r], start=start, pos=(start + L / 2 - m["a"][r]) / (m["b"][r] - m["a"][r]), hour=hour_of_day(ft, flight, start, L), sum2=sum2, npairs=d["n"][:, :K], K=K)
    return U.take(good) if not good.all() else U


# --- the features of a window ---------------------------------------------------------------------------------------------------------

def alpha_features(U):
    """X_of(idx) -> the columns of aggregate.stream for the windows idx of U (objects of the cache, lags up to 0.8 L)."""
    K = U.K
    lags = sums.LAGS[:K]

    def X_of(idx):
        n = np.asarray(U.npairs[idx], float)
        ok = (n > 0) & (U.L >= lags / aggregate.SUPPORT)
        value = U.sum2[idx] / np.maximum(n, 1)[:, None, :]
        steps = ok[:, 1:, None]
        return np.hstack([value[:, :, 0] * ok[:, :1], ok[:, :1], (np.transpose(value[:, :, :-1], (0, 2, 1)) * steps).reshape(len(idx), -1),
                          (np.transpose(value[:, :, 1:], (0, 2, 1)) * steps).reshape(len(idx), -1)])
    return X_of


def alpha_of_sums(R, n_flights, K):
    """alpha* (rows, lags, objects) from the weighted sums R, or None if fewer than 3 lags keep MIN_FLIGHTS flights."""
    logs = aggregate.chain(R, np.full(K, n_flights), aggregate.MIN_FLIGHTS, O)
    alpha = aggregate.alpha_of(logs)
    return alpha if alpha.shape[1] >= 3 else None


def distinct(flight, idx):
    return int(np.unique(flight[idx]).size)


# --- one paired comparison of alpha* --------------------------------------------------------------------------------------------------

def paired_idx(U, ref, oth):
    """(ref, oth) restricted to the flights that have at least one window in each (ref, oth: boolean masks over U)."""
    both = np.intersect1d(U.flight[ref], U.flight[oth])
    ok = np.isin(U.flight, both)
    return np.flatnonzero(ref & ok), np.flatnonzero(oth & ok)


def gap_series(a, b, L):
    """({obj: series of the quote of a - b over the common lags}, draws {obj: (rows, K)}), with the lags; (None, None) if one is missing."""
    if a is None or b is None:
        return None, None
    K = min(a.shape[1], b.shape[1])
    draws = {obj: a[:, :K, o] - b[:, :K, o] for o, obj in enumerate(OBJ_NAMES)}
    out = {}
    for obj, x in draws.items():
        q = quote(x)
        out[obj] = {"lags": sums.LAGS[:K].tolist(), "value": q["value"], "lo": q["band"][0], "hi": q["band"][1]}
    return out, draws


def key_numbers(L, K, gaps, alphas):
    """The numbers at the key lag of L (LAG_KEY): gap, alpha of each side and the room-left ratio (alpha_G - alpha_A) / (1 - alpha_A), value and band, per object; also the draws.
    `gaps` {name: {obj: (rows, K)}}, `alphas` {name: (rows, K, O)}."""
    lags = sums.LAGS[:K]
    j = int(np.flatnonzero(lags == LAG_KEY[L])[0]) if LAG_KEY[L] in lags else None
    if j is None:
        return None, None
    out, draws = {"lag": int(LAG_KEY[L])}, {}
    for o, obj in enumerate(OBJ_NAMES):
        out[obj], draws[obj] = {}, {}
        for name, g in gaps.items():
            if g is None:
                continue
            ref = alphas[name + "_ref"][:, j, o]
            oth = alphas[name + "_oth"][:, j, o]
            with np.errstate(divide="ignore", invalid="ignore"):
                room = g[obj][:, j] / (1 - oth)
            out[obj][name] = {"gap": q1(g[obj][:, j]), "alpha_G": q1(ref), "alpha_A": q1(oth), "room_left": q1(room), "share_draws_gap_positive": float((g[obj][1:, j] > 0).mean())}
            draws[obj][name] = {"gap": g[obj][:, j], "room_left": room}
    return out, draws


def compare_alpha(U, ref_idx, oth_idx, D, spec, L, label=""):
    """G - A of alpha* of the windows ref_idx (G) and oth_idx (A) of U, raw and with the other reweighted to the reference on the bins `spec` (see make_bins; `spec` variables are U fields).
    Returns (JSON dict, draws at the key lag {obj: {"raw"/"w": {"gap", "room_left"}}}), or (None, None) if there is no pair."""
    if not len(ref_idx) or not len(oth_idx):
        return None, None
    cell_r, cell_o = U.cell[ref_idx], U.cell[oth_idx]
    br, bo, nbins, edges = make_bins({k: getattr(U, k)[ref_idx] for k, _ in spec}, {k: getattr(U, k)[oth_idx] for k, _ in spec}, spec)
    w_oth, w_ref, ess, gb, ab = bin_weights(D, cell_r, br, cell_o, bo, nbins)
    X = alpha_features(U)
    Rg_raw, Rg_w = weighted_sums(X, ref_idx, cell_r, br, D, (None, w_ref))
    Ra_raw, Ra_w = weighted_sums(X, oth_idx, cell_o, bo, D, (None, w_oth))
    nfl_r, nfl_o = distinct(U.flight, ref_idx), distinct(U.flight, oth_idx)
    sup = w_ref[0] > 0
    in_support_r, in_support_o = int(sup[br].sum()), int(sup[bo].sum())
    A = {"raw_ref": alpha_of_sums(Rg_raw, nfl_r, U.K), "raw_oth": alpha_of_sums(Ra_raw, nfl_o, U.K),
         "w_ref": alpha_of_sums(Rg_w, distinct(U.flight, ref_idx[sup[br]]), U.K), "w_oth": alpha_of_sums(Ra_w, distinct(U.flight, oth_idx[sup[bo]]), U.K)}
    res = {"counts": {"flights": len(np.intersect1d(U.flight[ref_idx], U.flight[oth_idx])), "G_windows": len(ref_idx), "A_windows": len(oth_idx),
                      "G_windows_in_common_support": in_support_r, "A_windows_in_common_support": in_support_o, "bins": nbins, "bins_with_support": int(sup.sum())},
           "ess_A_reweighted": ess_numbers(ess), "edges": edges, "gap_raw": None, "gap_w": None}
    gaps, draws = {}, {}
    for name in ("raw", "w"):
        res["gap_" + name], gaps[name] = gap_series(A[name + "_ref"], A[name + "_oth"], L)
    if all(a is not None for a in A.values()):
        K = min(a.shape[1] for a in A.values())
        res["key"], draws = key_numbers(L, K, gaps, {k: a[:, :K] for k, a in A.items()})
    return res, draws


# --- the key-lag draws and contrasts between terrains ----------------------------------------------------------------------------------------

def contrasts(draws_by_terrain):
    """Contrast high - lowland (and high - low, low - lowland) of the gap and the room-left ratio at the key lag, per object and design, from the draws {terrain: {obj: {design: {gap, room_left}}}};
    and the statement on the lowland (upper band of its gap and room-left ratio)."""
    out = {}
    objs = [o for o in OBJ_NAMES]
    for obj in objs:
        out[obj] = {}
        designs = set()
        for t in TERRAINS:
            if draws_by_terrain.get(t) and obj in draws_by_terrain[t]:
                designs |= set(draws_by_terrain[t][obj])
        for design in sorted(designs):
            d = {t: draws_by_terrain[t][obj][design] for t in TERRAINS if draws_by_terrain.get(t) and design in draws_by_terrain[t].get(obj, {})}
            r = {}
            for q in ("gap", "room_left"):
                for a, b in (("high", "lowland"), ("high", "low"), ("low", "lowland")):
                    if a in d and b in d:
                        r[f"{a}-{b}_{q}"] = q1(d[a][q] - d[b][q])
            if "lowland" in d and "high" in d:
                g = d["lowland"]["gap"]
                rl = d["lowland"]["room_left"]
                r["lowland_gap_upper95"] = float(np.nanpercentile(g[1:], PCT[1]))
                r["lowland_room_left_upper95"] = float(np.nanpercentile(rl[1:], PCT[1]))
                hg, hr = d["high"]["gap"][0], d["high"]["room_left"][0]
                r["high_gap"], r["high_room_left"] = float(hg), float(hr)
                if hg > 0 and hr > 0:
                    r["lowland_upper95_over_high_gap"] = r["lowland_gap_upper95"] / hg
                    r["lowland_room_left_upper95_over_high"] = r["lowland_room_left_upper95"] / hr
                    tail = f"the lowland gap is at most {100 * r['lowland_upper95_over_high_gap']:.0f}% of the high-mountain gap, with {PCT[1]:g}% confidence"
                else:
                    r["lowland_upper95_over_high_gap"] = r["lowland_room_left_upper95_over_high"] = None
                    tail = "the high-mountain gap is not positive, so there is no ratio to bound"
                r["statement"] = (f"lowland gap {d['lowland']['gap'][0]:.4f} (upper {PCT[1]:g}% {r['lowland_gap_upper95']:.4f}) against high mountains {hg:.4f}; room-left ratio "
                                  f"{d['lowland']['room_left'][0]:.3f} (upper {PCT[1]:g}% {r['lowland_room_left_upper95']:.3f}) against {hr:.3f}: {tail}")
            out[obj][design] = r
    return out


# --- test 1: intent-to-treat ----------------------------------------------------------------------------------------------------------------

def itt_masks(U, run):
    lab = U.label[:, itt.RUN_ORDER.index(run)]
    return lab == 2, lab == 1


def stretch_end(m, flight, start):
    """End (file clock) of the q = 0.1 stretch of the cache that holds each window start (NaN if none)."""
    key = m["flight_id"].astype(np.float64) * 1e7 + m["t0"]
    order = np.argsort(key)
    key, end, fl, t0 = key[order], (m["t0"] + m["T"])[order], m["flight_id"][order], m["t0"][order]
    i = np.searchsorted(key, flight.astype(np.float64) * 1e7 + start, side="right") - 1
    i = np.maximum(i, 0)
    inside = (fl[i] == flight) & (t0[i] <= start) & (start < end[i])
    return np.where(inside, end[i], np.nan)


def test1(ft, D, terr, m, runs=itt.RUN_ORDER):
    """ITT G - A per run, L and terrain; for q = 0.1 also the same windows restricted to the ones that stay inside their stretch for L seconds (`q0.1_contained`: the ITT windows that the current
    design could have drawn, the bridge between the two designs)."""
    res, draws = {}, {}
    spec = [("pos", DECILES), ("hour", HOUR_BINS)]
    for L in LS_ITT:
        U = read_itt(ft, terr, L)
        print("ITT", L, U.n, "windows", flush=True)
        ok = ~np.isnan(U.hour)
        contained = U.start + L <= stretch_end(m, U.flight, U.start)
        for run in runs:
            g, a = itt_masks(U, run)
            for design in ([run] + ([run + "_contained"] if run == "q0.1" else [])):
                for t in TERRAINS:
                    t0 = time.time()
                    inside = ok & (U.terrain == t) & (contained if design.endswith("contained") else True)
                    ri, oi = paired_idx(U, g & inside, a & inside)
                    r, dr = compare_alpha(U, ri, oi, D, spec, L)
                    res.setdefault(design, {}).setdefault(str(L), {})[t] = r
                    if design == "q0.1":
                        draws.setdefault(str(L), {})[t] = dr
                    print("itt", design, L, t, None if r is None else (r["counts"], r["ess_A_reweighted"]["windows"]["point"]), f"{time.time() - t0:.0f} s", flush=True)
        res.setdefault("share_contained", {})[str(L)] = {t: {"G": float(contained[(U.label[:, 0] == 2) & ok & (U.terrain == t)].mean()), "A": float(contained[(U.label[:, 0] == 1) & ok & (U.terrain == t)].mean())}
                                                           for t in TERRAINS}
        del U
    return res, draws


# --- test 2: the current design -------------------------------------------------------------------------------------------------------

def test2(ft, D, m, plan):
    res, draws = {}, {}
    for L in LS:
        U = read_v3(ft, m, plan, L, kinds=(0,))
        ok = ~np.isnan(U.hour)
        g, a = U.population == 2, U.population == 1
        for t in TERRAINS:
            t0 = time.time()
            inside = ok & (U.terrain == t)
            ri, oi = paired_idx(U, g & inside, a & inside)
            rp, dp = compare_alpha(U, ri, oi, D, [("pos", DECILES)], L)
            rr, dr = compare_alpha(U, ri, oi, D, [("pos", DECILES), ("parent_T", LEN_BINS), ("hour", HOUR_BINS)], L)
            res.setdefault(str(L), {})[t] = {"position_only": rp, "position_length_hour": rr}
            draws.setdefault(str(L), {})[t] = {"position_only": dp, "position_length_hour": dr}
            print("current", L, t, None if rp is None else rp["counts"], rp["ess_A_reweighted"]["windows"]["point"], rr["ess_A_reweighted"]["windows"]["point"], f"{time.time() - t0:.0f} s", flush=True)
        del U
    return res, draws


# --- test 3: carry-over ---------------------------------------------------------------------------------------------------------------

def test3(ft, D, m, plan):
    res = {}
    spec = [("pos", DECILES), ("hour", HOUR_BINS)]
    for L in vw.CARRY_LS:
        U = read_v3(ft, m, plan, L, kinds=(0, 1, 2, 3))
        ok = ~np.isnan(U.hour)
        for t in TERRAINS:
            t0 = time.time()
            inside = ok & (U.terrain == t)
            kind = U.kind
            # before - after: ref = before (kind 1), other = after (kind 2) reweighted to before
            ri, oi = paired_idx(U, inside & (kind == 1), inside & (kind == 2))
            r1, _ = compare_alpha(U, ri, oi, D, spec, L)
            # G - A_far: ref = the G equal windows (kind 0 of a G stretch), other = far A windows
            ri, oi = paired_idx(U, inside & (kind == 0) & (U.population == 2), inside & (kind == 3))
            r2, _ = compare_alpha(U, ri, oi, D, spec, L)
            res.setdefault(str(L), {})[t] = {"before_minus_after": r1, "G_minus_A_far": r2}
            print("carry", L, t, None if r1 is None else r1["counts"], None if r2 is None else r2["counts"], f"{time.time() - t0:.0f} s", flush=True)
        del U
    return res


# --- test 5: the clock --------------------------------------------------------------------------------------------------------------------

class PhaseIndex:
    """The phases of the flights of the flight table, sorted by (flight cell, start): cumulative counts and durations of glides and climbs, to count the phases that start in a window."""

    def __init__(self, ft):
        pf = pq.ParquetFile(PHASES)
        cells = ft["cell"]
        parts = []
        for i in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(i, columns=["flight_id", "kind", "duration", "t_start"]).to_pandas()
            t = t[t["flight_id"].isin(cells.index) & t["kind"].isin(["glide", "climb"])]
            parts.append(pd.DataFrame({"cell": cells.reindex(t["flight_id"]).to_numpy(), "t": t["t_start"].to_numpy(float), "glide": (t["kind"] == "glide").to_numpy(),
                                       "d": t["duration"].to_numpy(float)}))
        t = pd.concat(parts).sort_values(["cell", "t"], kind="stable")
        self.key = t["cell"].to_numpy() * 1e6 + t["t"].to_numpy()
        g = t["glide"].to_numpy()
        self.cum = {"n_glide": np.r_[0, np.cumsum(g)], "d_glide": np.r_[0, np.cumsum(t["d"].to_numpy() * g)], "n_climb": np.r_[0, np.cumsum(~g)]}

    def counts(self, cell, viewer_start, L):
        """(n_glide, d_glide, n_climb) of the phases that start in [viewer_start, viewer_start + L) of the flight `cell`, arrays over the windows."""
        lo = np.searchsorted(self.key, cell * 1e6 + viewer_start, side="left")
        hi = np.searchsorted(self.key, cell * 1e6 + viewer_start + L, side="left")
        return {k: c[hi] - c[lo] for k, c in self.cum.items()}


CLOCK = ("rate_glide", "rate_climb", "mean_glide")


def clock_features(U, ft, phases):
    """X_of(idx) -> columns (n_glide, d_glide, n_climb, hours) of the windows idx of U."""
    shift = ft["shift"].reindex(U.flight).to_numpy()
    cnt = phases.counts(U.cell.astype(float), U.start - shift, U.L)
    A = np.column_stack([cnt["n_glide"], cnt["d_glide"], cnt["n_climb"], np.full(U.n, U.L / 3600)])
    return lambda idx: A[idx]


def clock_quantities(R):
    """{quantity: rows} from the weighted sums R (rows, 4) of clock_features."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"rate_glide": R[:, 0] / R[:, 3], "rate_climb": R[:, 2] / R[:, 3], "mean_glide": R[:, 1] / R[:, 0]}


def compare_clock(U, X_of, ref_idx, oth_idx, D, spec):
    """G / A ratio (and values) of the clock quantities, raw and with the other set reweighted (as compare_alpha)."""
    if not len(ref_idx) or not len(oth_idx):
        return None
    cell_r, cell_o = U.cell[ref_idx], U.cell[oth_idx]
    br, bo, nbins, edges = make_bins({k: getattr(U, k)[ref_idx] for k, _ in spec}, {k: getattr(U, k)[oth_idx] for k, _ in spec}, spec)
    w_oth, w_ref, ess, _, _ = bin_weights(D, cell_r, br, cell_o, bo, nbins)
    Rr_raw, Rr_w = weighted_sums(X_of, ref_idx, cell_r, br, D, (None, w_ref))
    Ra_raw, Ra_w = weighted_sums(X_of, oth_idx, cell_o, bo, D, (None, w_oth))
    out = {"counts": {"flights": len(np.intersect1d(U.flight[ref_idx], U.flight[oth_idx])), "G_windows": len(ref_idx), "A_windows": len(oth_idx)}, "ess_A_reweighted": ess_numbers(ess)}
    for name, (Rg, Ra) in (("raw", (Rr_raw, Ra_raw)), ("w", (Rr_w, Ra_w))):
        qg, qa = clock_quantities(Rg), clock_quantities(Ra)
        out[name] = {k: {"G": q1(qg[k]), "A": q1(qa[k]), "ratio_G_over_A": q1(qg[k] / qa[k])} for k in CLOCK}
    return out


def test5(ft, D, terr, m, plan, phases):
    res = {"itt": {}, "equal": {}}
    spec_h = [("pos", DECILES), ("hour", HOUR_BINS)]
    for L in LS_ITT:
        U = read_itt(ft, terr, L)
        X = clock_features(U, ft, phases)
        ok = ~np.isnan(U.hour)
        g, a = itt_masks(U, "q0.1")
        for t in TERRAINS:
            inside = ok & (U.terrain == t)
            ri, oi = paired_idx(U, g & inside, a & inside)
            res["itt"].setdefault(str(L), {})[t] = compare_clock(U, X, ri, oi, D, spec_h)
            print("clock itt", L, t, res["itt"][str(L)][t]["counts"], flush=True)
        del U
        if L not in LS:
            continue
        V = read_v3(ft, m, plan, L, kinds=(0,))
        X = clock_features(V, ft, phases)
        ok = ~np.isnan(V.hour)
        for t in TERRAINS:
            inside = ok & (V.terrain == t)
            ri, oi = paired_idx(V, (V.population == 2) & inside, (V.population == 1) & inside)
            res["equal"].setdefault(str(L), {})[t] = {"position_only": compare_clock(V, X, ri, oi, D, [("pos", DECILES)]), "position_hour": compare_clock(V, X, ri, oi, D, spec_h)}
            print("clock equal", L, t, res["equal"][str(L)][t]["position_only"]["counts"], flush=True)
        del V
    return res


# --- test 6: route memory and turn-backs ------------------------------------------------------------------------------------------------

def memory_features(U):
    """X_of(idx) -> (heading memory sums over the lags AT_M: [dir_num / dir_cnt * ok, ok]) for the windows idx; ok where the route is long enough for the lag and holds pairs there."""
    ucol = itt.u_columns()
    Um = (corr.KS * corr.H_M)[ucol]
    ok = (U.dir_cnt > 0) & (U.route_L[:, None] >= Um[None, :] / load.SUPPORT)
    X = np.hstack([U.dir_num / np.maximum(U.dir_cnt, 1) * ok, ok.astype(float)])
    return (lambda idx: X[idx]), Um, ok


def detectable_m(U):
    """Length of route (m) on which a turn-back of 3 km chords can be found in each window: the coarse route minus the two chords."""
    return np.maximum(U.coarse_len - 2 * W_M, 0.0)


def turnback_features(U):
    A = np.column_stack([U.n_tb.astype(float), detectable_m(U), U.coarse_len, (detectable_m(U) > 0).astype(float)])
    return lambda idx: A[idx]


def compare_memory(U, ref_idx, oth_idx, D, spec):
    if not len(ref_idx) or not len(oth_idx):
        return None
    X, Um, ok = memory_features(U)
    cell_r, cell_o = U.cell[ref_idx], U.cell[oth_idx]
    br, bo, nbins, edges = make_bins({k: getattr(U, k)[ref_idx] for k, _ in spec}, {k: getattr(U, k)[oth_idx] for k, _ in spec}, spec)
    w_oth, w_ref, ess, _, _ = bin_weights(D, cell_r, br, cell_o, bo, nbins)
    Rg_raw, Rg_w = weighted_sums(X, ref_idx, cell_r, br, D, (None, w_ref))
    Ra_raw, Ra_w = weighted_sums(X, oth_idx, cell_o, bo, D, (None, w_oth))
    n = len(Um)
    sup = w_ref[0] > 0
    fl = lambda idx: np.array([distinct(U.flight, idx[ok[idx, j]]) for j in range(n)])
    flights = {"G": fl(ref_idx), "A": fl(oth_idx)}
    out = {"counts": {"flights": len(np.intersect1d(U.flight[ref_idx], U.flight[oth_idx])), "G_windows": len(ref_idx), "A_windows": len(oth_idx),
                      "windows_reaching_u": {str(int(u)): {"G": int(ok[ref_idx, j].sum()), "A": int(ok[oth_idx, j].sum())} for j, u in enumerate(Um)}, "flights_reaching_u": {
                          str(int(u)): {"G": int(flights["G"][j]), "A": int(flights["A"][j])} for j, u in enumerate(Um)}}, "ess_A_reweighted": ess_numbers(ess), "u_m": Um.tolist(), "edges": edges}
    with np.errstate(divide="ignore", invalid="ignore"):
        C = {k: R[:, :n] / R[:, n:] for k, R in (("G_raw", Rg_raw), ("A_raw", Ra_raw), ("G_w", Rg_w), ("A_w", Ra_w))}
    for j, u in enumerate(Um):
        enough = flights["G"][j] >= load.MIN_FLIGHTS and flights["A"][j] >= load.MIN_FLIGHTS
        out[str(int(u))] = None if not enough else {"C_G": q1(C["G_raw"][:, j]), "C_A_raw": q1(C["A_raw"][:, j]), "C_A_w": q1(C["A_w"][:, j]), "gap_raw": q1(C["G_raw"][:, j] - C["A_raw"][:, j]),
                                                    "gap_w": q1(C["G_w"][:, j] - C["A_w"][:, j])}
    return out


def compare_turnbacks(U, ref_idx, oth_idx, D, spec):
    if not len(ref_idx) or not len(oth_idx):
        return None
    X = turnback_features(U)
    cell_r, cell_o = U.cell[ref_idx], U.cell[oth_idx]
    br, bo, nbins, edges = make_bins({k: getattr(U, k)[ref_idx] for k, _ in spec}, {k: getattr(U, k)[oth_idx] for k, _ in spec}, spec)
    w_oth, w_ref, ess, _, _ = bin_weights(D, cell_r, br, cell_o, bo, nbins)
    Rg_raw, Rg_w = weighted_sums(X, ref_idx, cell_r, br, D, (None, w_ref))
    Ra_raw, Ra_w = weighted_sums(X, oth_idx, cell_o, bo, D, (None, w_oth))
    nt, det, whole = U.n_tb, detectable_m(U), U.coarse_len
    out = {"counts": {"flights": len(np.intersect1d(U.flight[ref_idx], U.flight[oth_idx])), "G_windows": len(ref_idx), "A_windows": len(oth_idx), "turnbacks_G": int(nt[ref_idx].sum()), "turnbacks_A": int(nt[oth_idx].sum()),
                      "detectable_km_G": float(det[ref_idx].sum() / 1e3), "detectable_km_A": float(det[oth_idx].sum() / 1e3), "route_km_G": float(whole[ref_idx].sum() / 1e3),
                      "route_km_A": float(whole[oth_idx].sum() / 1e3), "share_windows_detectable": {"G": float((det[ref_idx] > 0).mean()), "A": float((det[oth_idx] > 0).mean())}},
           "ess_A_reweighted": ess_numbers(ess)}
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = lambda R, col: R[:, 0] / R[:, col] * M_PER_100KM
        for name, (Rg, Ra) in (("raw", (Rg_raw, Ra_raw)), ("w", (Rg_w, Ra_w))):
            rg, ra = rate(Rg, 1), rate(Ra, 1)
            out[name] = {"rate_per_100km_detectable": {"G": q1(rg), "A": q1(ra)}, "difference": q1(rg - ra), "ratio_G_over_A": q1(rg / ra),
                         "rate_per_100km_whole_route": {"G": q1(rate(Rg, 2)), "A": q1(rate(Ra, 2))}}
    return out


def test6(ft, D, terr):
    res = {"memory": {}, "turnbacks": {}}
    spec = [("pos", DECILES), ("hour", HOUR_BINS)]
    for L in LS_ITT:
        U = read_itt(ft, terr, L)
        ok = ~np.isnan(U.hour)
        g, a = itt_masks(U, "q0.1")
        for t in TERRAINS:
            t0 = time.time()
            inside = ok & (U.terrain == t)
            ri, oi = paired_idx(U, g & inside, a & inside)
            res["memory"].setdefault(str(L), {})[t] = compare_memory(U, ri, oi, D, spec)
            res["turnbacks"].setdefault(str(L), {})[t] = compare_turnbacks(U, ri, oi, D, spec)
            print("memory", L, t, f"{time.time() - t0:.0f} s", flush=True)
        del U
    return res


# --- main -----------------------------------------------------------------------------------------------------------------------------

def merge(res):
    """Write `res` into the JSON, keeping the keys of earlier runs that it does not hold."""
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    old.update(res)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(old))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tests", type=int, nargs="+", default=[1, 2, 3, 5, 6])
    args = p.parse_args()
    tests = set(args.tests)
    ft = flight_table()
    D = draw_matrix(ft["pilot"].to_numpy(), ft["date"].to_numpy(), flight_id=ft.index.to_numpy())
    terr = piece_terrain()
    params = {"n_boot": N_BOOT, "band": f"{fz.LEVEL}% percentile band {PCT} of the pigeonhole bootstrap of relief80_common.TwoWay on the flights of the ITT cache", "freeze": fz.FREEZE, "seed": rc.SEED,
              "flights_in_table": len(ft), "Ls": list(LS_ITT), "Ls_equal_windows": list(LS), "lag_key": LAG_KEY, "deciles": DECILES, "hour_bins": HOUR_BINS, "length_bins": LEN_BINS, "itt_step_s": itt.T_START_S,
              "runs": list(itt.RUN_ORDER), "hour": "UTC hour of the middle of the window", "itt_cache": {str(L): str(ITT_OF[L]) for L in LS_ITT}, "v3_cache": str(vw.V3),
              "reweighting": "bins at the point estimate (edges at the G windows), weights recomputed inside each draw, common support per draw, A set reweighted to G"}
    merge({"params": fz.stamp({"params": params}, "relief80, group windows of the ITT cache (v4)", departure=None)["params"]})
    need_v3 = tests & {2, 3, 4, 5}
    if need_v3:
        m = ew.read_stretches()
        plan = dict(np.load(vw.PLAN))
    d1 = d2 = None
    if 1 in tests or 4 in tests:
        r1, d1 = test1(ft, D, terr, ew.read_stretches())
        merge({"test1_itt": r1})
    if 2 in tests or 4 in tests:
        r2, d2 = test2(ft, D, m, plan)
        merge({"test2_current": r2})
    if 4 in tests:
        out = {"itt_q0.1": {}, "current": {}}
        for L in LS_ITT:
            out["itt_q0.1"][str(L)] = contrasts({t: d1[str(L)][t] for t in TERRAINS})
        for L in LS:
            cur = {}
            for t in TERRAINS:
                dp, dr = d2[str(L)][t]["position_only"], d2[str(L)][t]["position_length_hour"]
                cur[t] = None if dp is None or dr is None else {o: {"raw": dp[o]["raw"], "position_only": dp[o]["w"], "position_length_hour": dr[o]["w"]} for o in OBJ_NAMES}
            out["current"][str(L)] = contrasts(cur)
        merge({"test4_terrain": out})
    if 3 in tests:
        merge({"test3_carryover": test3(ft, D, m, plan)})
    if 5 in tests:
        merge({"test5_clock": test5(ft, D, terr, m, plan, PhaseIndex(ft))})
    if 6 in tests:
        merge({"test6_memory": test6(ft, D, terr)})


if __name__ == "__main__":
    main()
