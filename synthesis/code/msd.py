"""Step 2 of 4: from the per-piece sums to the chained MSD*(tau) and alpha*(tau) of the open flights, with bootstrap bands.

Reads  the cache of pieces.py.
Writes RESULTS/msd.json   (per relief: lags, flights per lag, MSD* and alpha* with 95% bands, and the check against the frozen paper run;
                           "pooled": the three reliefs in one population, with MSD* and alpha* and the naive MSD and alpha, all with 95% bands)
       RESULTS/msd_draws.npz (MSD* and alpha* of the point estimate [row 0] and of every bootstrap draw, per relief and pooled, for the next steps)
Run    common/memguard.sh 2 uv run python -m synthesis.code.msd

What it does, for each relief (lowland, low mountains, high mountains) and for the three pooled, on the open flights logged at 1 Hz (sampling_s == SAMPLING_S):
 1. The MSD of a piece at lag tau is S / n. A piece takes part at tau when its duration T >= tau / 0.8.
 2. Chained MSD*: at the first lag, the mean MSD of the pieces that take part. Each next lag multiplies the previous MSD* by
    (mean MSD at this lag) / (mean MSD at the previous lag), both over the pieces that take part at this lag.
    So pieces that are too short for the long lags never bend the curve. The curve stops at the last lag with >= 100 flights.
 3. alpha*(tau) = half the slope of log MSD* against log tau, in a window of +-0.25 decade around tau (or the 3 nearest lags).
 4. Bands: resample the flights with replacement (200 draws, fixed seed), redo 2 and 3 on each draw, take the 2.5 and 97.5 percentiles.
 5. The naive MSD(tau) beside it, for the pooled population only: at each lag on its own, the mean of S / n over the pieces that take part at that lag, no chain.
    Same flights, same draws, same alpha window. It differs from MSD* only through which pieces enter each lag (the long lags see only the long pieces).
 6. Check against the frozen paper curve (analyses/motion/paper/out/freeze/relief80dep_opening.json).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from synthesis.code.pieces import LAGS, RESULTS, RHO_OPEN, cache_folder, select

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "analyses/motion/paper/out/freeze/relief80dep_opening.json"
FROZEN_CLASSES = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80_extra/opening_rho02_08.parquet")
RELIEFS = {"lowland": "LL", "low": "LM", "high": "HM"}
NAMES = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
SAMPLING_S = 1  # only the flights logged every second are kept
SUPPORT = 0.8  # a piece takes part at lag tau when T >= tau / SUPPORT
MIN_FLIGHTS = 100  # the curve ends at the last lag with this many flights
HALF_DECADE = 0.25  # window of the local slope
N_DRAWS, SEED = 200, 20261209
PERCENTILES = (2.5, 97.5)
CHECK_LAGS = (1000, 9350)


def load_cache(folder):
    """(flights table, per-piece arrays p_id, p_T, p_n, p_S) of all chunks, for the flights logged every SAMPLING_S seconds."""
    flights, ids, T, n, S = [], [], [], [], []
    for f in sorted(folder.glob("chunk_*.npz")):
        z = np.load(f)
        flights.append(pd.DataFrame({"flight_id": z["f_id"], "terrain": z["f_terrain"], "rho": z["f_rho"], "status": z["f_status"]}))
        ids.append(z["p_id"]), T.append(z["p_T"]), n.append(z["p_n"]), S.append(z["p_S"])
    flights = pd.concat(flights, ignore_index=True).merge(select()[0][["flight_id", "sampling_s"]], on="flight_id", how="left")
    flights = flights[flights["sampling_s"] == SAMPLING_S].reset_index(drop=True)
    ids, T, n, S = np.concatenate(ids), np.concatenate(T), np.vstack(n), np.vstack(S)
    keep = np.isin(ids, flights["flight_id"])  # pieces of the 1 Hz flights
    return flights, ids[keep], T[keep], n[keep], S[keep]


def flight_sums(p_id, p_T, p_n, p_S):
    """Sum over the pieces of each flight of what the chain needs, as three arrays (flights, lags):
    now[f, k]    = sum of the piece MSD at lag k, over the pieces that take part at lag k;
    before[f, k] = sum of the piece MSD at lag k-1, over the same pieces;
    count[f, k]  = number of those pieces."""
    msd = p_S / np.maximum(p_n, 1)  # MSD of each piece at each lag
    takes_part = (p_n > 0) & (p_T[:, None] >= LAGS / SUPPORT)
    msd_before = np.zeros_like(msd)
    msd_before[:, 1:] = msd[:, :-1]
    ids, row = np.unique(p_id, return_inverse=True)  # row: the flight of each piece
    now, before, count = (np.zeros((len(ids), len(LAGS))) for _ in range(3))
    np.add.at(now, row, msd * takes_part)
    np.add.at(before, row, msd_before * takes_part)
    np.add.at(count, row, takes_part)
    return ids, now, before, count


def chain(weight, now, before, count, n_lags):
    """MSD* at the first n_lags lags, flights weighted by `weight` (1 each, or the number of times drawn)."""
    msd_star = np.zeros(n_lags)
    msd_star[0] = (weight @ now[:, 0]) / (weight @ count[:, 0])
    for k in range(1, n_lags):
        msd_star[k] = msd_star[k - 1] * (weight @ now[:, k]) / (weight @ before[:, k])
    return msd_star


def local_alpha(msd_star):
    """alpha*(tau) at each lag: half the slope of log MSD* against log tau within HALF_DECADE (at least the 3 nearest lags)."""
    x = np.log10(LAGS[:len(msd_star)])
    y = np.log10(msd_star)
    alpha = np.zeros(len(x))
    for j in range(len(x)):
        near = np.abs(x - x[j]) <= HALF_DECADE + 1e-9
        if near.sum() < 3:
            near = np.isin(np.arange(len(x)), np.argsort(np.abs(x - x[j]), kind="stable")[:3])
        alpha[j] = np.polyfit(x[near], y[near], 1)[0] / 2
    return alpha


def naive_msd(weight, now, count, n_lags):
    """Naive MSD at the first n_lags lags: each lag on its own, the mean MSD of the pieces that take part at that lag."""
    return np.array([(weight @ now[:, k]) / (weight @ count[:, k]) for k in range(n_lags)])


def relief_curves(p_id, p_T, p_n, p_S):
    """MSD* and alpha*, and the naive MSD and its alpha, of the pieces given: row 0 the point estimate, rows 1.. the bootstrap draws;
    also flights per lag and the number of flights."""
    ids, now, before, count = flight_sums(p_id, p_T, p_n, p_S)
    flights_at_lag = (count > 0).sum(axis=0)
    n_lags = 1
    while n_lags < len(LAGS) and flights_at_lag[n_lags] >= MIN_FLIGHTS:
        n_lags += 1
    rng = np.random.default_rng(SEED)
    msd, alpha, naive, naive_alpha = [], [], [], []
    for draw in range(N_DRAWS + 1):
        if draw == 0:
            weight = np.ones(len(ids))  # the point estimate: every flight once
        else:
            weight = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)).astype(float)  # flights drawn with replacement
        with np.errstate(all="ignore"):
            msd.append(chain(weight, now, before, count, n_lags))
            alpha.append(local_alpha(msd[-1]))
            naive.append(naive_msd(weight, now, count, n_lags))
            naive_alpha.append(local_alpha(naive[-1]))
    return np.array(msd), np.array(alpha), np.array(naive), np.array(naive_alpha), flights_at_lag[:n_lags], len(ids)


def band(draws):
    """2.5 and 97.5 percentiles over the draws (rows 1..)."""
    return [x.tolist() for x in np.nanpercentile(draws[1:], PERCENTILES, axis=0)]


def check_frozen(key, alpha, flights_new, flights):
    """Compare alpha*(tau) of this run with the frozen paper curve of the same relief: flights, largest difference, whether we stay inside
    the frozen band, values and band half-widths at CHECK_LAGS and the last lag, and the agreement of the open class."""
    frozen = json.loads(FROZEN.read_text())["alpha"][f"{NAMES[key]}/open"]
    keep = np.array(frozen["flights_at_lag"]) >= MIN_FLIGHTS
    f_lags = np.array(frozen["lags"])[keep]
    f_value, f_lo, f_hi = (np.array(x, float)[keep] for x in (frozen["alpha_series"]["flight"]["value"], *frozen["alpha_series"]["flight"]["band"]))
    n_lags = alpha.shape[1]
    out = {"flights_new": flights_new, "flights_frozen": frozen["counts"]["flights"], "last_lag_new": int(LAGS[n_lags - 1]), "last_lag_frozen": int(f_lags[-1])}
    common = [int(l) for l in LAGS[:n_lags] if l in f_lags]
    diff = np.array([alpha[0, list(LAGS).index(l)] - f_value[list(f_lags).index(l)] for l in common])
    inside = [bool(f_lo[list(f_lags).index(l)] <= alpha[0, list(LAGS).index(l)] <= f_hi[list(f_lags).index(l)]) for l in common]
    out.update(max_abs_diff=float(np.abs(diff).max()), lag_of_max=common[int(np.abs(diff).argmax())], inside_frozen_band=all(inside),
               lags_outside_frozen_band=[l for l, i in zip(common, inside) if not i], at={})
    lo, hi = np.nanpercentile(alpha[1:], PERCENTILES, axis=0)
    for name, lag in (*[(str(l), l) for l in CHECK_LAGS], ("last", common[-1])):
        i, j = list(LAGS).index(lag), list(f_lags).index(lag)
        out["at"][name] = {"lag": lag, "new": float(alpha[0, i]), "frozen": float(f_value[j]),
                           "half_width_new": float((hi[i] - lo[i]) / 2), "half_width_frozen": float((f_hi[j] - f_lo[j]) / 2)}
    table = pd.read_parquet(FROZEN_CLASSES, columns=["flight_id", "profile_80", "opening_class"])
    is_open_there = (table[table["profile_80"] == NAMES[key]].set_index("flight_id")["opening_class"] == "open")
    mine = flights[flights["terrain"] == NAMES[key]].set_index("flight_id")["rho"] > RHO_OPEN
    both = mine.index.intersection(is_open_there.index)  # flights in both selections
    out["classes"] = {"flights_in_both": len(both), "open_here_and_there": int((mine[both] & is_open_there[both]).sum()),
                      "open_only_here": int((mine[both] & ~is_open_there[both]).sum()), "open_only_there": int((~mine[both] & is_open_there[both]).sum()),
                      "open_there_not_selected_here": int(is_open_there.drop(both).sum()), "open_here_not_in_frozen_table": int(mine.drop(both).sum())}
    return out


def main():
    flights, p_id, p_T, p_n, p_S = load_cache(cache_folder())
    result = {"params": {"draws": N_DRAWS, "seed": SEED, "bootstrap": "flights resampled with replacement", "percentiles": list(PERCENTILES),
                         "support": SUPPORT, "sampling_s": SAMPLING_S, "min_flights": MIN_FLIGHTS, "half_decade": HALF_DECADE, "rho_open": RHO_OPEN, "flights_in_cache": len(flights),
                         "dropped_by_preprocessing": int((flights["status"] == 0).sum()), "errors": int((flights["status"] == 2).sum())}, "reliefs": {}}
    draws = {}
    for key, short in RELIEFS.items():
        mine = (flights.set_index("flight_id")["terrain"].reindex(p_id) == NAMES[key]).to_numpy()  # pieces of this relief
        msd, alpha, _, _, flights_at_lag, n_flights = relief_curves(p_id[mine], p_T[mine], p_n[mine], p_S[mine])  # naive curves: pooled population only
        draws[f"{key}_msd"], draws[f"{key}_alpha"] = msd, alpha
        result["reliefs"][key] = {"name": NAMES[key], "short": short, "flights": n_flights, "lags": LAGS[:len(msd[0])].tolist(), "flights_at_lag": flights_at_lag.tolist(),
                                  "msd": {"value": msd[0].tolist(), "band": band(msd)}, "alpha": {"value": alpha[0].tolist(), "band": band(alpha)},
                                  "check": check_frozen(key, alpha, n_flights, flights)}
        c = result["reliefs"][key]["check"]
        print(f"{short}: {n_flights} flights (frozen {c['flights_frozen']}), max |d alpha*| {c['max_abs_diff']:.3f} at {c['lag_of_max']} s, "
              f"inside frozen band {c['inside_frozen_band']}, classes {c['classes']}", flush=True)
    # the three reliefs in one population: chained and naive curves, for the study of why the chain is needed
    pooled = (flights.set_index("flight_id")["terrain"].reindex(p_id).isin(list(NAMES.values()))).to_numpy()
    msd, alpha, naive, naive_alpha, flights_at_lag, n_flights = relief_curves(p_id[pooled], p_T[pooled], p_n[pooled], p_S[pooled])
    draws["pooled_msd"], draws["pooled_alpha"] = msd, alpha
    draws["pooled_naive_msd"], draws["pooled_naive_alpha"] = naive, naive_alpha
    result["pooled"] = {"name": "LL + LM + HM", "flights": n_flights, "lags": LAGS[:len(msd[0])].tolist(), "flights_at_lag": flights_at_lag.tolist(),
                        "msd": {"value": msd[0].tolist(), "band": band(msd)}, "alpha": {"value": alpha[0].tolist(), "band": band(alpha)},
                        "naive": {"msd": naive[0].tolist(), "msd_band": band(naive), "alpha": naive_alpha[0].tolist(), "alpha_band": band(naive_alpha)}}
    print(f"pooled: {n_flights} flights, last lag {LAGS[len(msd[0]) - 1]} s", flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "msd.json").write_text(json.dumps(result, indent=1))
    np.savez(RESULTS / "msd_draws.npz", **draws)


if __name__ == "__main__":
    main()
