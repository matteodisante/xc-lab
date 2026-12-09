"""Heights of the turn-backs of the lowland (and a sample of the other terrains), to tell the launch phase from the rest (analysis 5 of the extra motion runs).

For every turn-back of the flights read from the cleaned fixes (`analyses.motion.decomposition.cleaned.stream`): the height above the launch (z - z of the first fix) at the
turn-back, the highest point reached before it, and the height gained in the first 300 s of the flight (a tow or winch launch climbs hundreds of metres in minutes).
Flights: every lowland flight with a turn-back, and a fixed-seed sample of N_OTHER open flights with a turn-back of low and of high mountains.
Output: SSD_DATA/xc-lab/motion/relief80_extra/turnback_heights.parquet (flight_id, k, h_tb_m, hmax_before_m, gain300_m).

    common/memguard.sh 2 uv run python -m analyses.motion.paper.launch --build [--workers 2]
"""

import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.decomposition import cleaned as cl

EVENTS = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80/turnbacks_events.parquet")
OUT = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80_extra/turnback_heights.parquet")
N_OTHER = 3000
SEED = 20261209
CHUNK = 4  # row groups per task, as run_relief80
_STATE = {}


def heights(t, z, tb_t, t_gain=300.0):
    """(height above launch at the turn-back times tb_t, highest height up to them, height at t_gain s) of a flight (t (s), z (m))."""
    h = z - z[0]
    peak = np.maximum.accumulate(h)
    gain = float(np.interp(t_gain, t, h)) if t[-1] >= t_gain else np.nan
    return np.interp(tb_t, t, h), np.interp(tb_t, t, peak), gain


def chosen_events():
    ev = pd.read_parquet(EVENTS, columns=["flight_id", "k", "t_since_start_s", "terrain", "closed"])
    fl = ev.drop_duplicates("flight_id")
    rng = np.random.default_rng(SEED)
    keep = set(fl.loc[fl["terrain"] == "lowland", "flight_id"])
    for terr in ("low mountains", "high mountains"):
        ids = fl.loc[(fl["terrain"] == terr) & ~fl["closed"], "flight_id"].to_numpy()
        keep |= set(rng.choice(ids, min(N_OTHER, len(ids)), replace=False))
    return ev[ev["flight_id"].isin(keep)]


def process(a):
    ev = _STATE["ev"]
    rows = []
    for item in cl.stream("paragliders", _STATE["ids"], a, a + CHUNK):
        g = ev.get_group(int(item["flight"]))
        h, pk, gain = heights(item["t"], item["z"], g["t_since_start_s"].to_numpy(float))
        rows.append(pd.DataFrame({"flight_id": int(item["flight"]), "k": g["k"].to_numpy(), "h_tb_m": h, "hmax_before_m": pk, "gain300_m": gain}))
    return pd.concat(rows, ignore_index=True) if rows else None


def build(workers=2, limit=None):
    ev = chosen_events()
    _STATE["ev"] = ev.groupby("flight_id")
    _STATE["ids"] = set(ev["flight_id"].astype(str))
    starts = list(range(0, cl.n_row_groups("paragliders"), CHUNK))[:limit]
    with mp.get_context("fork").Pool(workers) as pool:
        parts = [p for p in pool.imap_unordered(process, starts) if p is not None]
    d = pd.concat(parts, ignore_index=True).drop_duplicates(["flight_id", "k"])
    if not limit:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        d.to_parquet(OUT)
    return d, len(ev)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    d, n = build(a.workers, a.limit)
    print(len(d), "of", n, "turn-backs;", d.describe().T.to_string())
