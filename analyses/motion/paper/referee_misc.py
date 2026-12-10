"""Small data counts of the motion paper that had no macro (referee round, item 7, 2026-12-10): plains and hills inside the lowland class, and the seasons of the flights.

  plains_hills   Hammond class counts of populations.parquet (n1 plains, n2 hills, n3 low mountains, n4 high mountains; n0 and n5 are not relief): flights with at least 80% of their
                 classified fixes (n1 .. n4) over plains, over hills; median hill share of the flights of the lowland class (profile_80 = lowland)
  seasons        the flights of the relief80 cache (flights.parquet: the population of the paper): first and last season, flights before 2004, share of flights from 2012 on
  units          pilots and calendar days of the cache per terrain and in all (the N_P and N_D of the bootstrap; a flight without a date is its own day, as relief80_common.Boot)
  flow           the flight counts at each filter: selection_counts.json of the population build (catalogue .. labelled) and the terrain profiles of
                 unified/out/relief80/flown.json (lowland, low, high, mixed, unknown) (referee round 2, item 18)

Output: out/freeze/relief80dep_referee_misc.json (counts, no bootstrap).

    XC_FREEZE=1 MEMGUARD_OFF=1 uv run python -m analyses.motion.paper.referee_misc
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import selection
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import run_relief80 as rb

OUT = fz.out("relief80dep_referee_misc.json")
PURITY = 0.8


def plains_hills(p):
    """Counts of flights >= 80% over plains and over hills (shares of n1..n4), and the median hill share of the lowland class."""
    N = p[["n1", "n2", "n3", "n4"]].to_numpy(float)
    share = N / np.maximum(N.sum(1, keepdims=True), 1)
    low = (p["profile_80"] == "lowland").to_numpy()
    return {"flights_plains": int((share[:, 0] >= PURITY).sum()), "flights_hills": int((share[:, 1] >= PURITY).sum()), "lowland_flights": int(low.sum()),
            "median_hill_share_lowland": float(np.median(share[low, 1])), "median_plain_share_lowland": float(np.median(share[low, 0])), "purity": PURITY}


def seasons(f):
    y = pd.to_numeric(f["date"].astype(str).str[:4], errors="coerce")
    y = y[y > 1990]
    return {"flights": int(len(y)), "first_year": int(y.min()), "last_year": int(y.max()), "flights_before_2004": int((y < 2004).sum()), "first_full_season": int(y[y >= 2004].min()),
            "share_from_2012": float((y >= 2012).mean())}


def units(f):
    """Distinct pilots and calendar days per terrain (profile_80) and over all flights; an undated flight is its own day."""
    d = f["date"].fillna("").astype(str)
    d = d.where(~d.isin(["", "nan"]), "flight " + f["flight_id"].astype(str))
    out = {"all": {"flights": int(len(f)), "pilots": int(f["pilot"].nunique()), "days": int(d.nunique())}}
    for t, g in f.groupby("profile_80"):
        out[t] = {"flights": int(len(g)), "pilots": int(g["pilot"].nunique()), "days": int(d[g.index].nunique())}
    return out


SELECTION_COUNTS = Path("/Volumes/SSD_DATA/xc-lab/populations/hammond200_purity/selection_counts.json")
FLOWN = Path(__file__).parents[1] / "unified" / "out" / "relief80" / "flown.json"


def flow():
    """selection_counts and profile_counts as written; few_coarse_points = flights of the relief80 selection (decomposition/selection.selected) that the coarse-route cache lacks
    (fewer than two points on the coarse route: the 56 of the text)."""
    return {"selection_counts": json.loads(SELECTION_COUNTS.read_text()), "profile_counts": json.loads(FLOWN.read_text())["profile_counts"],
            "few_coarse_points": int(len(selection.selected()[0]) - len(rc.load_flights(with_profile90=False))),
            "sources": [str(SELECTION_COUNTS), "analyses/motion/unified/out/relief80/flown.json:profile_counts"]}


def main():
    f = rc.load_flights(with_profile90=False)
    res = {"plains_hills": plains_hills(pd.read_parquet(rb.POPULATIONS)), "seasons": seasons(f), "units": units(f), "flow": flow()}
    fz.stamp(res, "relief80, catalogue and selection counts", bootstrap="none (counts)")
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
