"""The phase table of the durations step with the population of each phase: S, A or G.

The phases are those of durations/phases.py (glides, searches, climbs and breaks of the pieces of step 1, rebuilt here with their
start time), and the population of a phase is the state of the run at its first second (populations.py): a phase whose state changes goes
whole to the state where it starts. A phase that starts before the departure, or of a flight outside the run, has population -1.

Writes CACHE / NAME / phase_states.parquet: the columns of phases.parquet, t_start and population (0, 1, 2 for S, A, G; -1 for none).

    common/memguard.sh 3 uv run python -m analyses.motion.group.phase_states
"""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analyses.motion.durations import phases
from analyses.motion.group import populations as pop
from analyses.motion.group.run_group import CACHE, NAME

PATH = CACHE / NAME / "phase_states.parquet"


def build():
    """The phase table of the pieces of step 1, with `t_start`."""
    pieces = phases.kept_pieces()
    pieces.index = pieces["flight_id"] * phases.PIECE_KEY + pieces["piece"]
    ends = phases.flight_ends(set(pieces["flight_id"]))
    pf = pq.ParquetFile(phases.RUNS)
    return pd.concat([phases.phases_of(pf.read_row_group(i, columns=phases.COLUMNS).to_pandas(), pieces, ends)[0]
                      for i in range(pf.metadata.num_row_groups)], ignore_index=True)


def populations_of(table, states, grouped):
    """The population of each phase of `table` (flight_id, t_start): the state of the run at t_start, -1 where there is none."""
    flight, start = table["flight_id"].to_numpy(), table["t_start"].to_numpy(float)
    order = np.argsort(flight, kind="stable")
    out = np.full(len(table), -1, np.int8)
    for rows in np.split(order, np.flatnonzero(np.diff(flight[order])) + 1):
        f = int(flight[rows[0]])
        if f not in states:
            continue
        s = pop.state_at(start[rows], *states[f])
        out[rows] = np.select([s == pop.GROUP, s == pop.SOLO], [2, 1 if f in grouped else 0], -1)
    return out


def departures():
    """Series viewer-clock departure by flight_id, from the chunks of run_group.py (NaN: no departure)."""
    parts = []
    for f in sorted((CACHE / NAME).glob("chunk_*.npz")):
        z = np.load(f)
        parts.append(pd.Series(z["fl_t_dep"], index=z["fl_flight_id"]))
    return pd.concat(parts)


def main():
    table = build()
    states, grouped = pop.load()
    table["population"] = populations_of(table, states, grouped)
    dep = table["flight_id"].map(departures()).to_numpy(float)
    table["population"] = np.where(table["t_start"].to_numpy(float) >= dep, table["population"], -1).astype(np.int8)  # NaN dep: comparison False, dropped
    tmp = PATH.with_name(PATH.name + ".tmp")
    table.astype({"kind": "category", "cls": "category", "duration": "int32", "pilot": "int32", "block": "int32"}).to_parquet(tmp)
    tmp.replace(PATH)
    note = PATH.with_name("PARAMETERS.md")
    if "phase_states.parquet" not in note.read_text():
        with open(note, "a") as f:
            f.write("- **Phases.** `phase_states.parquet` (`phase_states.py`): the phase table of `durations/phases.py` with `t_start` (viewer clock) and `population` "
                    "(0, 1, 2 for S, A, G; -1 for none: also a phase before the departure, first exit beyond 3 km), the state of the run at the start of the phase.\n")
    print(len(table), "phases;", {k: int((table["population"] == i).sum()) for i, k in [(-1, "none"), *enumerate(pop.NAMES)]})
    old = pd.read_parquet(phases.CACHE / phases.NAME / "phases.parquet", columns=["kind", "duration"])
    print("same phases as the durations step:", len(old) == len(table) and bool((np.sort(old["duration"].to_numpy()) == np.sort(table["duration"].to_numpy())).all()))


if __name__ == "__main__":
    main()
