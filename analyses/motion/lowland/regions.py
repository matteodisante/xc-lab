"""Populations and regions of the terrain table (flights.parquet of run_terrain.py).

Populations, disjoint, in this order:
  coast: more than half of the route within 3 km of no data or sea, less than half over no data, under 10% in the Alps and
         Pyrenees masks, takeoff in a coastal department (the department filter keeps out inland border flights, e.g. the Ardennes);
  plain: class plain and not coast;
  hill:  class hill and at most 10% of the route in the Alps and Pyrenees masks.
Regions are groups of departments of the takeoff; a flight of a population outside its regions is "other".
`assign` gives the label "<population>/<region>", or NONE for a flight in no population.
"""

import re

import numpy as np
import pandas as pd

COASTAL = {  # mainland departments on the Channel and North Sea, the Atlantic and the Mediterranean
    "59", "62", "80", "76", "14", "50", "35", "22", "29", "56", "44", "85", "17", "33", "40", "64",
    "66", "11", "34", "30", "13", "83", "06",
}
REGIONS = {
    "plain": {
        "Normandy": ["14", "27", "50", "61", "76"],
        "Paris basin": ["28", "45", "60", "77", "78", "91", "95"],
        "Champagne-Yonne": ["02", "08", "10", "51", "52", "55", "89"],
        "Centre-West": ["16", "17", "36", "37", "44", "49", "72", "79", "85", "86"],
        "South-West": ["11", "24", "31", "32", "33", "40", "46", "47", "81", "82"],
    },
    "hill": {
        "East": ["01", "21", "25", "39", "54", "57", "67", "68", "70", "71", "88", "90"],
        "Massif Central": ["03", "12", "15", "19", "23", "42", "43", "63", "69", "87"],
    },
    "coast": {"coast": sorted(COASTAL)},
}
NONE = "none"
MAX_MOUNTAIN = 0.1
_DIGITS = re.compile(r"^\s*(\d{1,3})\s*([AB]?)", re.I)


def clean_dept(s):
    """'88 ( Vosges)' -> '88', '067' -> '67', '5' -> '05', '974' -> '974', '2A' -> '2A'; NaN for a text without leading digits."""
    m = _DIGITS.match(s) if isinstance(s, str) else None
    if not m:
        return np.nan
    n = int(m[1])
    return f"{n}{m[2].upper()}" if m[2] else f"{n:02d}"


def populations(f):
    """Population of each flight (Series: coast, plain, hill, none) from the columns cls, near_nodata, nodata, alps, pyrenees, dept."""
    dept = f["dept"].map(clean_dept)
    mountain = f["alps"] + f["pyrenees"]
    coast = (f["near_nodata"] > 0.5) & (f["nodata"] < 0.5) & (mountain < MAX_MOUNTAIN) & dept.isin(COASTAL)
    plain = (f["cls"] == "plain") & ~coast
    hill = (f["cls"] == "hill") & (mountain <= MAX_MOUNTAIN)
    return pd.Series(np.select([coast, plain, hill], ["coast", "plain", "hill"], NONE), index=f.index), dept


def assign(f):
    """Label '<population>/<region>' of each flight ('<population>/other' outside the regions, NONE outside the populations)."""
    pop, dept = populations(f)
    region = pd.Series("other", index=f.index)
    for p, regs in REGIONS.items():
        for name, depts in regs.items():
            region[(pop == p) & dept.isin(depts)] = name
    return (pop + "/" + region).where(pop != NONE, NONE)
