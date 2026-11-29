"""The populations of the group step: S (flights never in a group), A (the solo time of the flights that have a group) and G
(their group time), cut from the pieces of step 1 at the state of the grouping run.

The state of a flight (membership.parquet of the run, in seconds from its start: the clock of the refit labels) is S, G or L
(before the departure). A piece of step 1 is cut at the legs of objects.legs (glides and breaks, the objects of the model); a leg
takes the state of its first second, whole (a phase whose state changes goes to the state where it starts), and consecutive
legs of one state make a stretch. A stretch in the state L, or outside the run, is left out. The population of a stretch is
S or A for the state S, according to whether its flight has a group (n_entries of flight_summary.parquet), and G for the state G.
"""

import numpy as np
import pandas as pd

from analyses.motion.decomposition import selection
from analyses.motion.decomposition.objects import legs

NAMES = ("S", "A", "G")
NONE, SOLO, GROUP = 0, 1, 2  # codes of a state; 0 is the departure phase (L) and everything outside the run
_CODE = {"S": SOLO, "G": GROUP}


def load():
    """({flight_id: (a, b, code) arrays, a and b the start and end of each stretch of state S or G, in seconds from the
    start of the flight, sorted}, set of the flight_ids that have a group)."""
    flights = pd.read_parquet(selection.RUN / "flights.parquet", columns=["discipline", "flight_id", "utc0", "flight"])
    flights = flights[flights["discipline"] == "para"].astype({"flight_id": np.int64}).set_index("flight")
    member = pd.read_parquet(selection.RUN / "membership.parquet", columns=["flight", "t_start", "t_end", "state"])
    member = member[member["state"] != "L"]
    utc0 = flights["utc0"].reindex(member["flight"]).to_numpy()
    member = member.assign(a=member["t_start"].to_numpy() - utc0, b=member["t_end"].to_numpy() - utc0,
                           code=member["state"].map(_CODE).to_numpy(np.int8)).sort_values(["flight", "a"], kind="stable")
    member = member[member["flight"].isin(flights.index)]
    ends = np.flatnonzero(np.r_[member["flight"].to_numpy()[1:] != member["flight"].to_numpy()[:-1], True])
    a, b, code, index = member["a"].to_numpy(), member["b"].to_numpy(), member["code"].to_numpy(), member["flight"].to_numpy()
    by_id = flights["flight_id"]
    states = {int(by_id[index[e]]): (a[s:e + 1], b[s:e + 1], code[s:e + 1])
              for s, e in zip(np.r_[0, ends[:-1] + 1], ends)}
    summary = pd.read_parquet(selection.RUN / "flight_summary.parquet", columns=["flight", "n_entries"]).set_index("flight")["n_entries"]
    grouped = set(by_id[summary.reindex(flights.index).to_numpy() > 0].tolist())
    return states, grouped


def state_at(u, a, b, code):
    """The state code of the flight at the seconds u (array or scalar): 0 where no stretch of S or G holds the second."""
    i = np.searchsorted(a, u, side="right") - 1
    j = np.maximum(i, 0)
    return np.where((i >= 0) & (np.asarray(u) < b[j]), code[j], NONE)


def population(state, has_group):
    """The index in NAMES of a stretch of state S or G of a flight that has a group or not."""
    return 2 if state == GROUP else (1 if has_group else 0)


def stretches(glide, u0, a, b, code):
    """[(state, i, j, mask)]: the fixes i to j (inclusive) of a piece whose first fix is at u0 s, in runs of consecutive legs of
    one state, with the glide mask of the stretch. A leg goes whole to the state of its first fix; legs with no state are left
    out. A stretch that opens or closes with a break starts or ends outside a glide (the first and the last fix of a break
    belong to the glides around it)."""
    out = []
    for i, j, is_glide in legs(glide):
        s = int(state_at(u0 + i, a, b, code))
        if s == NONE:
            continue
        if out and out[-1][0] == s and out[-1][2] == i:
            out[-1][2], out[-1][4] = j, is_glide
        else:
            out.append([s, i, j, is_glide, is_glide])
    result = []
    for s, i, j, first, last in out:
        mask = np.array(glide[i:j + 1], bool)
        mask[0] &= first
        mask[-1] &= last
        result.append((s, i, j, mask))
    return result
