"""Which part of its flight each kept piece covers: out/piece_fractions.parquet, one row per kept piece of the four populations.

Columns: source, flight_id, piece (index in the flight, as the model caches), population (alps, pyrenees, plain, hill; coast dropped), K (turn points
of the declared type, 0..3), L (route length of the piece, m, model cache), L_F (route length of its flight, m: the coarse length L_c of the flight
times Q of its population), f0, f1 (fraction of the coarse route of the flight at the start and at the end of the piece), t0, T (s, model cache).

How: the coarse routes of the turn-back detector (`turnbacks_clean_d0-500_W3000_thr120_grid10s/chunk_*.npz`: per flight the arc length cs (m) at the
coarse points and their time ct since the first fix, L_c = cs[-1]) are interpolated at the piece start t0 and end t0 + T (the model caches: t0 is the
time since the first fix of the flight, T the duration of the piece): f0 = s(t0) / L_c, f1 = s(t0 + T) / L_c.
The coarse polyline (points >= 500 m apart) is shorter than the route of the pieces (10 m steps along the climbs): Q = sum of L / sum of
(s(t0 + T) - s(t0)) over the pieces of the population (ratio of sums), so L_F = Q L_c estimates the route length of the whole flight, gaps included.
Check of the time bases (printed, stored in out/piece_fractions_check.json): on pieces with at least 1 km, the median of (s(t0 + T) - s(t0)) / L
is 1/Q (about 1/1.1) and its spread (std of the log ratio) is small when the clocks align and grows when t0 is shifted by +-300 s.

Flights without a coarse route (the detector streams the cleaned fixes of the old repository, which exclude 8.2k of the 52.5k model flights; they are the
gappy ones, 57% of the pieces, median 5 pieces per flight): `source` = "time", f0, f1 and L_F from the times of the pieces only: the route of the flight is
the pieces in time order, each gap between two pieces (and the time before the first piece) counted at G = g v_F gap time, with v_F = sum L / sum T of the
flight and g per population = median over the coarse flights of (true gap length from the coarse route) / (v_F gap time); the flight ends with its last
piece. Validated on the coarse flights (`time_proxy_vs_coarse` in the check JSON: mean absolute error of f0, f1 and median relative error of L_F).

    common/memguard.sh 2 uv run python -m analyses.motion.unified.piece_fractions
"""

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.lowland import cohort_memory as cm

HERE = Path(__file__).parent
OUT = HERE / "out"
COARSE = Path("/Volumes/SSD_DATA/xc-lab/motion/unified/turnbacks_clean_d0-500_W3000_thr120_grid10s")
POPS = ("plain", "hill", "alps", "pyrenees")


def pieces_table():
    rows = []
    for mode in ("lowland", "mountain"):
        parts = []
        for f in sorted(glob.glob(str(cm.CACHES[mode] / "chunk_*.npz"))):
            z = np.load(f)
            parts.append(pd.DataFrame({"flight_id": z["flight_id"], "piece": z["piece"], "range": z["range"].astype(str), "L": z["L"], "t0": z["t0"], "T": z["T"]}))
        df = pd.concat(parts, ignore_index=True)
        df["population"] = df["range"].str.split("/").str[0]
        rows.append(df[df["population"].isin(POPS)])
    return pd.concat(rows, ignore_index=True)


def time_proxy(df, g):
    """f0, f1, L_F of every piece from the times alone. df: flight_id, piece, population, L, t0, T; g: factor of the gaps per population."""
    d = df.sort_values(["flight_id", "t0", "piece"]).copy()
    gv = d.groupby("flight_id")
    vF = gv["L"].transform("sum") / gv["T"].transform("sum")
    prev_end = gv["t0"].shift(1) + gv["T"].shift(1)
    gap = (d["t0"] - prev_end).where(prev_end.notna(), d["t0"].clip(lower=0)).clip(lower=0)  # time before the piece, from the previous piece (or the first fix)
    d["_g"] = gap * vF * d["population"].map(g)
    d["_len"] = d["L"] + d["_g"]
    d["_end"] = d.groupby("flight_id")["_len"].cumsum()
    d["L_F"] = d.groupby("flight_id")["_end"].transform("max")
    d["f0"] = (d["_end"] - d["L"]) / d["L_F"]
    d["f1"] = d["_end"] / d["L_F"]
    return d[["flight_id", "piece", "f0", "f1", "L_F"]]


def run(shifts=(-300.0, 300.0)):
    pieces = pieces_table()
    flights = pd.read_parquet(COARSE / "flights.parquet", columns=["flight_id", "population", "K", "L_pieces"])
    pieces = pieces.merge(flights[["flight_id", "K"]], on="flight_id", how="inner")
    by_flight = {f: g for f, g in pieces.groupby("flight_id")}
    out, spread = [], {s: [] for s in (0.0, *shifts)}
    ratios = []
    for path in sorted(glob.glob(str(COARSE / "chunk_*.npz"))):
        z = np.load(path)
        fid = flights["flight_id"].to_numpy()[z["i"]]
        off = np.r_[0, np.cumsum(z["n_coarse"])]
        cs, ct = z["cs"].astype(float), z["ct"].astype(float)
        for k, f in enumerate(fid):
            g = by_flight.get(f)
            if g is None:
                continue
            s, t = cs[off[k]:off[k + 1]], ct[off[k]:off[k + 1]]
            Lc = float(z["L_c"][k])
            if Lc <= 0 or len(s) < 2:
                continue
            s0, s1 = np.interp(g["t0"].to_numpy(), t, s), np.interp(g["t0"].to_numpy() + g["T"].to_numpy(), t, s)
            ok = g["L"].to_numpy() >= 1000.0
            r = (s1 - s0) / g["L"].to_numpy()
            ratios.append((g["population"].to_numpy()[ok], r[ok], (s1 - s0)[ok], g["L"].to_numpy()[ok]))
            for sh in spread:
                a = np.interp(g["t0"].to_numpy() + sh, t, s)
                b = np.interp(g["t0"].to_numpy() + sh + g["T"].to_numpy(), t, s)
                spread[sh].append(np.log(np.maximum((b - a)[ok], 1.0) / g["L"].to_numpy()[ok]))
            out.append(pd.DataFrame({"flight_id": f, "piece": g["piece"].to_numpy(), "population": g["population"].to_numpy(), "K": g["K"].to_numpy(),
                                     "L": g["L"].to_numpy(), "L_c": Lc, "s0": s0, "s1": s1, "t0": g["t0"].to_numpy(), "T": g["T"].to_numpy()}))
    df = pd.concat(out, ignore_index=True)
    # Q per population: route length of the pieces over the coarse length they cover
    Q = {p: float(d["L"].sum() / (d["s1"] - d["s0"]).sum()) for p, d in df.groupby("population")}
    df["L_F"] = df["L_c"] * df["population"].map(Q)
    df["f0"], df["f1"] = df["s0"] / df["L_c"], df["s1"] / df["L_c"]
    # gap factor g per population: true gap length from the coarse route / (v_F x gap time), consecutive pieces of the coarse flights
    d = df.sort_values(["flight_id", "t0", "piece"]).copy()
    gv = d.groupby("flight_id")
    d["vF"] = gv["L"].transform("sum") / gv["T"].transform("sum")
    d["gap_t"] = d["t0"] - (gv["t0"].shift(1) + gv["T"].shift(1))
    d["gap_len"] = (d["s0"] - gv["s1"].shift(1)) * d["population"].map(Q)
    use = d["gap_t"] > 30
    gfac = {p: float(np.median(x["gap_len"][use[x.index]] / (x["vF"][use[x.index]] * x["gap_t"][use[x.index]]))) for p, x in d.groupby("population")}
    prox = time_proxy(pieces.merge(flights[["flight_id"]], on="flight_id").assign(population=lambda x: x["population"]), gfac)
    df = df.merge(prox.rename(columns={"f0": "f0_t", "f1": "f1_t", "L_F": "LF_t"}), on=["flight_id", "piece"], how="left")
    proxy_check = {"gap_factor_g": gfac, "mean_abs_err_f0": float((df["f0_t"] - df["f0"]).abs().mean()), "mean_abs_err_f1": float((df["f1_t"] - df["f1"]).abs().mean()),
                   "median_rel_err_L_F": float(((df["LF_t"] - df["L_F"]) / df["L_F"]).median()), "mean_abs_rel_err_L_F": float(((df["LF_t"] - df["L_F"]) / df["L_F"]).abs().mean())}
    df["source"] = "coarse"
    only = pieces.merge(df[["flight_id", "piece"]].assign(_in=1), on=["flight_id", "piece"], how="left")
    miss = only[only["_in"].isna()].drop(columns="_in")
    t = prox.merge(miss, on=["flight_id", "piece"])
    t = t.merge(flights[["flight_id", "K"]], on="flight_id", how="left") if "K" not in t else t
    t["source"] = "time"
    df = pd.concat([df, t[["flight_id", "piece", "population", "K", "L", "L_F", "f0", "f1", "t0", "T", "source"]]], ignore_index=True)
    df = df.drop_duplicates(["flight_id", "piece"]).reset_index(drop=True)  # a few pieces appear twice in the caches (same flight and index)
    keep = ["source", "flight_id", "piece", "population", "K", "L", "L_F", "f0", "f1", "t0", "T"]
    OUT.mkdir(parents=True, exist_ok=True)
    df[keep].to_parquet(OUT / "piece_fractions.parquet")
    pop = np.concatenate([r[0] for r in ratios])
    rr = np.concatenate([r[1] for r in ratios])
    chk = {"pieces": int(len(df)), "pieces_total_in_caches": int(len(pieces.drop_duplicates(["flight_id", "piece"]))), "pieces_coarse": int((df["source"] == "coarse").sum()), "pieces_time_proxy": int((df["source"] == "time").sum()),
           "time_proxy_vs_coarse": proxy_check, "Q": Q,
           "median_ratio_coarse_over_route": {p: float(np.median(rr[pop == p])) for p in POPS},
           "one_over_Q": {p: 1 / q for p, q in Q.items()},
           "share_ratio_in_0.8_1.0": {f"shift_{int(sh)}s": float(np.mean((np.exp(np.concatenate(spread[sh])) > 0.8) & (np.exp(np.concatenate(spread[sh])) < 1.0))) for sh in spread},
           "iqr_ratio": {f"shift_{int(sh)}s": np.percentile(np.exp(np.concatenate(spread[sh])), [25, 75]).tolist() for sh in spread},
           "share_f1_above_1.01": float((df["f1"] > 1.01).mean()), "share_f0_below_0": float((df["f0"] < 0).mean()),
           "per_flight_covered_fraction_median": float(df.groupby("flight_id").apply(lambda d: (d["f1"] - d["f0"]).sum()).median())}
    chk["note"] = "ratio check on pieces >= 1 km of the coarse flights; aligned clocks give the tightest ratio (IQR, share in 0.8-1.0)"
    (OUT / "piece_fractions_check.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps(chk, indent=1))
    print(df.groupby(["population", "source"]).agg(n=("L", "size"), L_mean=("L", "mean"), LF_mean=("L_F", "mean")))


if __name__ == "__main__":
    run()
