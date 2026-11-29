"""The pilot x block cells of the pieces of a cache, as the decomposition (aggregate.py): the block of a piece outside the grouping run
is its take-off site and day (from the catalogue), and a cell is a (pilot, block) pair."""

import numpy as np
import pandas as pd

from analyses.motion.decomposition import aggregate, selection


def takeoffs():
    """The take-off site of the catalogue, a Series by flight id."""
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    return cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]


def piece_cells(meta):
    """(cell of each piece, pilot of each cell, block of each cell) of the pieces `meta` (arrays flight_id, pilot, date, block)."""
    return aggregate.cells(meta, aggregate.fill_blocks(meta, takeoffs())[0])
