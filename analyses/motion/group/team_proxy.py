"""Team-flight proxy: a flight is a proxy team flight when at least two different pilots of the catalogue flew on the same date, from the same take-off, for
the same club (catalog.csv columns date, takeoff, club, pilot; text lower-cased and stripped; a flight with an empty date, take-off or club has no key and
is not a team flight). Declared team flights (club outings on a common course) are a confound of the group effect: the G stretches of a team fly the
same course by design.

`team_flights()` gives the flight ids of the proxy; load.py reads `--team without|only` to drop or keep them in the alpha, memory and clock runs. Running the module writes
out/relief80/team_proxy.json: the share of flights, of S, A, G time (hours of the cache stretches) that lies in proxy flights, per terrain.

    common/memguard.sh 2 uv run python -m analyses.motion.group.team_proxy
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

CATALOG = Path("/Volumes/SSD_DATA/paragliders/ffvl_cfd_igc/catalog/catalog.csv")
KEY = ("date", "takeoff", "club")


def team_table(cat):
    """DataFrame flight_id, team (bool), n_pilots (distinct pilots with the same key; 0 without a key) from a catalogue table."""
    cat = cat.drop_duplicates("flight_id").copy()
    for k in (*KEY, "pilot"):
        cat[k] = cat[k].fillna("").astype(str).str.strip().str.lower()
    has_key = (cat[list(KEY)] != "").all(axis=1) & ~cat["date"].str.contains("-00")
    cat["n_pilots"] = 0
    g = cat[has_key].groupby(list(KEY))["pilot"].transform("nunique")
    cat.loc[has_key, "n_pilots"] = g
    cat["team"] = cat["n_pilots"] >= 2
    return cat[["flight_id", "team", "n_pilots"]].astype({"flight_id": np.int64}).reset_index(drop=True)


def team_flights():
    """Array of the flight ids of the proxy team flights."""
    cat = pd.read_csv(CATALOG, usecols=["flight_id", *KEY, "pilot"], dtype=str)
    t = team_table(cat)
    return t.loc[t["team"], "flight_id"].to_numpy(np.int64)


def main():
    from analyses.motion.group import load
    from analyses.motion.group import populations as pop
    from analyses.motion.decomposition import selection
    ids = team_flights()
    fl = load.files()
    meta = load.read_meta(fl)
    ranges = selection.piece_ranges(load.STEP1 / load.STEP1_NAME)
    label = pd.Series(ranges["range"].to_numpy(), index=ranges["flight_id"].to_numpy(np.int64) * load.PIECE_KEY + ranges["piece"].to_numpy(np.int64))
    terrain = pd.Series(label.reindex(meta["flight_id"].astype(np.int64) * load.PIECE_KEY + meta["piece"].astype(np.int64)).to_numpy()).str.split("/").str[0].to_numpy()
    team = np.isin(meta["flight_id"], ids)
    res = {"n_team_flights_catalogue": int(len(ids)), "terrain": {}}
    for t in ("lowland", "low", "high", "all"):
        m = np.ones(len(team), bool) if t == "all" else terrain == t
        res["terrain"][t] = {"flights": int(np.unique(meta["flight_id"][m]).size),
                             "team_flight_share": float(np.unique(meta["flight_id"][m & team]).size / max(np.unique(meta["flight_id"][m]).size, 1)),
                             "hours_share_in_team": {k: float(meta["T"][m & team & (meta["population"] == i)].sum() / max(meta["T"][m & (meta["population"] == i)].sum(), 1))
                                                     for i, k in enumerate(pop.NAMES)}}
    from analyses.motion import freeze as fz
    out = Path(__file__).parent / "out" / ("freeze" if fz.FREEZE else "") / "relief80"
    out.mkdir(parents=True, exist_ok=True)
    (out / "team_proxy.json").write_text(json.dumps(res))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
