"""Survival of the durations of glides, searches and climbs with and without the runs cut at their end, per relief.

Reads  the same flights and phase labels as phase_tails.py.
Writes KM_FILE (on SSD_DATA: SSD_DISANTE is full since 2026-12-18) and ../survival_km.pdf / .png.
Run    common/memguard.sh 4 uv run python -m synthesis.code.survival_km

Complete runs only (as in phase_tails.py): S(x) = share of the complete runs longer than x.
Kaplan-Meier (1958): S(x) = product over t <= x of (1 - finished at t / in progress at t). A run cut at its end by a gap or the landing
is in progress until the cut and never counts as finished. Runs whose start is not seen are out of both curves.
It supposes that the cut does not depend on how long the run would have lasted (doubtful for the glide that ends with the landing).
Bands: 2.5 and 97.5 percentiles over N_DRAWS bootstrap draws of the flights. Curves stop where fewer than MIN_LEFT runs are in progress.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import palette
from synthesis.code.msd import RELIEFS
from synthesis.code.phase_tails import N_DRAWS, PHASES, SEED, STEP_S, selected_flights
from synthesis.code.pieces import OUT
from synthesis.code.summary import LABEL_FOLDER

KM_FILE = Path("/Volumes/SSD_DATA/xc-lab/synthesis/results/survival_km.json")
MIN_LEFT = 10
AT_S = (300, 600, 1000)  # durations at which the two curves are compared in the JSON


def read_runs(selected):
    """Runs of the selected flights whose start is seen: flight_id, relief, phase, duration (whole s), finished (False if cut at the end)."""
    relief_of = {int(f): key for key, ids in selected.items() for f in ids}
    file = pq.ParquetFile(LABEL_FOLDER + "phase_segments.parquet")
    parts = []
    for g in range(file.num_row_groups):
        rows = file.read_row_group(g, columns=["flight_id", "phase", "t_start", "t_end", "left_censored", "right_censored"]).to_pandas()
        rows["flight_id"] = rows["flight_id"].astype(np.int64)
        rows = rows[rows["flight_id"].isin(relief_of.keys()) & ~rows["left_censored"]]
        parts.append(pd.DataFrame({"flight_id": rows["flight_id"].to_numpy(),
                                   "relief": rows["flight_id"].map(relief_of).to_numpy(),
                                   "phase": rows["phase"].map(PHASES).to_numpy(),
                                   "duration": np.rint((rows["t_end"] - rows["t_start"]).to_numpy() + STEP_S).astype(int),
                                   "finished": ~rows["right_censored"].to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def kaplan_meier(duration, finished, weight):
    """(S, in_progress) at every whole second 0, 1, ..., max(duration). weight = how many times each run counts."""
    n = duration.max() + 1
    ends = np.bincount(duration, weights=weight, minlength=n)  # runs that stop at t, finished or cut
    done = np.bincount(duration, weights=weight * finished, minlength=n)  # runs that finish at t
    in_progress = np.cumsum(ends[::-1])[::-1]  # runs of duration >= t
    step = np.ones(n)
    some = in_progress > 0
    step[some] = 1 - done[some] / in_progress[some]
    return np.cumprod(step), in_progress


def curve(duration, finished, flight, rng):
    """Kaplan-Meier curve up to the last second with MIN_LEFT runs in progress, with its band."""
    S, in_progress = kaplan_meier(duration, finished, np.ones(len(duration)))
    last = np.flatnonzero(in_progress >= MIN_LEFT)[-1]
    codes, f = np.unique(flight, return_inverse=True)
    draws = np.zeros((N_DRAWS, last + 1))
    for d in range(N_DRAWS):
        times = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))  # how often each flight is drawn
        draws[d] = kaplan_meier(duration, finished, times[f])[0][: last + 1]
    lo, hi = np.percentile(draws, (2.5, 97.5), axis=0)
    return {"S": S[: last + 1].tolist(), "lo": lo.tolist(), "hi": hi.tolist()}


def main():
    runs = read_runs(selected_flights())
    rng = np.random.default_rng(SEED)
    res = {}
    for phase in PHASES.values():
        for key, short in RELIEFS.items():
            r = runs[(runs["phase"] == phase) & (runs["relief"] == key)]
            c = r[r["finished"]]  # without cut runs Kaplan-Meier is the plain share of runs longer than x
            res[f"{phase}/{short}"] = e = {
                "runs": len(r), "cut": int((~r["finished"]).sum()),
                "km": curve(r["duration"].to_numpy(), r["finished"].to_numpy(), r["flight_id"].to_numpy(), rng),
                "complete": curve(c["duration"].to_numpy(), c["finished"].to_numpy(), c["flight_id"].to_numpy(), rng)}
            e["ratio"] = {str(x): e["km"]["S"][x] / e["complete"]["S"][x] for x in AT_S}
            print(f"{phase}/{short}: runs {e['runs']:,}, cut {e['cut']:,}; Kaplan-Meier / complete only: "
                  + ", ".join(f"{v:.2f} at {x} s" for x, v in e["ratio"].items()))
    KM_FILE.parent.mkdir(parents=True, exist_ok=True)
    KM_FILE.write_text(json.dumps(res))
    plot(res)


def plot(res):
    """One row per relief, one column per phase, semilog-y: Kaplan-Meier (solid) and complete runs only (dashed), with bands."""
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "mathtext.default": "regular"})
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 6.6), sharex="col", sharey=True, constrained_layout=True)
    for j, phase in enumerate(PHASES.values()):
        for i, (key, short) in enumerate(RELIEFS.items()):
            ax = axes[i, j]
            for name, color, ls, label in (("complete", "#7f7f7f", "--", "complete runs only"), ("km", palette.TERRAIN[key], "-", "Kaplan-Meier")):
                c = res[f"{phase}/{short}"][name]
                x = np.arange(len(c["S"]))
                ax.fill_between(x, np.maximum(c["lo"], 1e-9), c["hi"], color=color, alpha=0.3, lw=0)
                ax.plot(x, c["S"], color=color, ls=ls, lw=1.3, label=label)
            ax.set(yscale="log", ylim=(1e-5, 1.2))
            if i == 0:
                ax.set_title(phase)
            if i == 2:
                ax.set_xlabel("duration x (s)")
            if j == 0:
                ax.set_ylabel(f"{short}: S(x)")
                ax.legend(frameon=False, fontsize=7, loc="upper right")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"survival_km.{ext}", dpi=200)


if __name__ == "__main__":
    main()
