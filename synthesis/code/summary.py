"""Step 5: the numbers of the funnel (how many flights at each stage) and of the phase labels of the selected flights.

Reads  the cache of pieces.py, the catalogue (pieces.select), and the phase labels of the refit
       (/Volumes/SSD_DATA/xc-viewer-data/paragliders/derived/segmentation/refit/phase_segments.parquet).
Writes RESULTS/summary_1hz.json and ../report.txt (10 lines; run it after alpha_tau.py and compare.py, it quotes their results).
Run    common/memguard.sh 2 uv run python -m synthesis.code.summary

Selected flights = open flights of lowland / low mountains / high mountains logged at 1 Hz with at least one piece.
Phase time share of a relief = sum of the run durations of one phase / sum of all run durations, over the selected flights of that relief.
The labels cover the whole flight (before and after the departure cut of the pieces) and only the stretches of at least 30 s that could be labelled.
"""

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from synthesis.code.msd import NAMES, RELIEFS, SAMPLING_S, load_cache
from synthesis.code.pieces import OUT, RESULTS, RHO_OPEN, cache_folder, select
from synthesis.code.terrain import LABELS

LABEL_FOLDER = "/Volumes/SSD_DATA/xc-viewer-data/paragliders/derived/segmentation/refit/"
PHASES = ("climb", "search", "transition")


def write_report(out):
    """../report.txt: the funnel, the phase labels, alpha_fit and naive against chained, as plain lines."""
    f, ph = out["funnel"], out["phases"]
    fit = json.loads((RESULTS / "alpha_fit.json").read_text())
    nv = json.loads((RESULTS / "naive_vs_chained.json").read_text())
    keys = list(RELIEFS)
    lines = [f"synthesis: open flights logged at 1 Hz (sampling_s == {out['sampling_s']}), pieces after the 3 km departure",
             f"funnel: catalogue {f['catalogue']:,} > declared type {f['declared']:,} > pre-processed and <= 5 s {f['pre-processed, logger up to 5 s']:,}"
             f" > 1 s {f['logger every 1 s']:,} > read ok {f['read ok (pre-processing keeps it)']:,}",
             "terrain labels: " + ", ".join(f"{k} {v:,}" for k, v in f["terrain label"].items()),
             "open (rho > 0.8): " + ", ".join(f"{k} {v:,}" for k, v in f["open (rho > 0.8) per relief"].items())
             + "; with pieces: " + ", ".join(f"{k} {v:,}" for k, v in f["open with pieces per relief"].items()),
             f"phase labels: {ph['with_at_least_one_label']:,} of {ph['flights_selected']:,} selected flights have at least one label ({ph['share_with_label'] * 100:.1f}%)",
             "flight time, climb / search / transition (whole flight, labelled stretches): "
             + "; ".join(f"{k} " + " / ".join(f"{v * 100:.0f}%" for v in r["time_share"].values()) for k, r in ph["per_relief"].items()),
             f"alpha_fit, mean of alpha*(tau) from {fit['tau_fit']} s (95% band): "
             + "; ".join(f"{fit['reliefs'][k]['short']} {fit['reliefs'][k]['alpha_fit']:.3f} [{fit['reliefs'][k]['band'][0]:.3f}, {fit['reliefs'][k]['band'][1]:.3f}]" for k in keys),
             f"chained vs naive, all {nv['flights']:,} flights pooled (LL + LM + HM): alpha at 1000 s {nv['alpha_chained_1000']:.2f} / {nv['alpha_naive_1000']:.2f}"
             f" (chained / naive); at the last lag, {nv['last_lag']} s, {nv['alpha_chained_last']:.2f} / {nv['alpha_naive_last']:.2f}",
             f"largest naive alpha {nv['largest_naive_alpha']:.2f} at {nv['lag_of_largest_naive_alpha']} s; the bands of the two alphas never overlap again from {nv['lag_from_which_apart']} s"]
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")


def main():
    table, counts = select()
    funnel = dict(counts)
    funnel["logger every 1 s"] = int((table["sampling_s"] == SAMPLING_S).sum())
    flights, p_id, *_ = load_cache(cache_folder())  # flights logged at 1 s, with their pieces
    read = flights[flights["status"] == 1]
    funnel["read ok (pre-processing keeps it)"] = len(read)
    funnel["terrain label"] = {label: int((read["terrain"] == label).sum()) for label in LABELS}
    funnel["open (rho > 0.8) per relief"] = {}
    funnel["open with pieces per relief"] = {}
    selected = {}
    for key, short in RELIEFS.items():
        of_relief = read[read["terrain"] == NAMES[key]]
        funnel["open (rho > 0.8) per relief"][short] = int((of_relief["rho"] > RHO_OPEN).sum())
        selected[key] = set(np.unique(p_id[np.isin(p_id, of_relief["flight_id"])]))
        funnel["open with pieces per relief"][short] = len(selected[key])

    # phase labels: add up the run durations of each selected flight, one row group at a time
    ids_all = np.array(sorted(set().union(*selected.values())))
    time_by_flight = pd.DataFrame(0.0, index=ids_all, columns=PHASES)
    file = pq.ParquetFile(LABEL_FOLDER + "phase_segments.parquet")
    for g in range(file.num_row_groups):
        rows = file.read_row_group(g, columns=["flight_id", "phase", "duration_s"]).to_pandas()
        rows["flight_id"] = rows["flight_id"].astype(np.int64)
        rows = rows[rows["flight_id"].isin(ids_all)]
        per = rows.groupby(["flight_id", "phase"])["duration_s"].sum().unstack(fill_value=0.0).reindex(columns=PHASES, fill_value=0.0)
        time_by_flight.loc[per.index] += per
    labelled = time_by_flight.sum(axis=1) > 0
    phases = {"flights_selected": len(ids_all), "with_at_least_one_label": int(labelled.sum()), "share_with_label": float(labelled.mean()), "per_relief": {}}
    for key, short in RELIEFS.items():
        t = time_by_flight.loc[sorted(selected[key])]
        total = t.to_numpy().sum()
        phases["per_relief"][short] = {"flights": len(t), "with_label": int((t.sum(axis=1) > 0).sum()), "hours_labelled": float(total / 3600),
                                       "time_share": {p: float(t[p].sum() / total) for p in PHASES}}
    out = {"sampling_s": SAMPLING_S, "funnel": funnel, "phases": phases, "phase_time": "whole flight, labelled stretches only (runs of at least 30 s)"}
    (RESULTS / "summary_1hz.json").write_text(json.dumps(out, indent=1))
    write_report(out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
