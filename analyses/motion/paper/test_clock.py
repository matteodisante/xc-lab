"""Tests of the clock per terrain on a toy table of two flights."""

import numpy as np
import pandas as pd

from analyses.motion.paper import clock


def toy():
    pieces = pd.DataFrame({"flight_id": [1, 1, 2], "piece": [0, 1, 0], "T": [1800.0, 1800.0, 3600.0], "L": [18_000.0, 18_000.0, 36_000.0], "n_glides": [2, 1, 4],
                           "date": ["2020-01-01", "2020-01-01", "2020-01-02"]})  # the date: the freeze draws calendar days
    rows = []  # flight 1: 3 glides of 600 s, 1 climb of 300 s, 1 search of 100 s; flight 2: 4 glides of 450 s, 2 climbs of 600 s, 0 searches
    for f, p, kind, d in [(1, 0, "glide", 600), (1, 0, "glide", 600), (1, 1, "glide", 600), (1, 0, "climb", 300), (1, 1, "search", 100),
                          (2, 0, "glide", 450), (2, 0, "glide", 450), (2, 0, "glide", 450), (2, 0, "glide", 450), (2, 0, "climb", 600), (2, 0, "climb", 600),
                          (1, 0, "break", 400)]:  # the break is not one of the three kinds
        rows.append({"flight_id": f, "piece": p, "kind": kind, "duration": d, "pilot": f, "block": f})
    return pieces, pd.DataFrame(rows)


def test_flight_table_and_per_flight_quantities():
    pieces, ph = toy()
    f = clock.flight_table(pieces, ph)
    assert f["flight_id"].tolist() == [1, 2] and f["T_s"].tolist() == [3600.0, 3600.0]
    assert f["n_glide"].tolist() == [3, 4] and f["n_climb"].tolist() == [1, 2] and f["n_search"].tolist() == [1, 0]
    d = clock.per_flight(f)
    assert d["rate_glide"].tolist() == [3.0, 4.0] and d["rate_climb"].tolist() == [1.0, 2.0] and d["rate_search"].tolist() == [1.0, 0.0]
    assert np.allclose(d["share_glide"], [1800 / 2200, 1800 / 3000]) and np.allclose(d[[f"share_{k}" for k in clock.KINDS]].sum(axis=1), 1)
    assert np.allclose(d["speed"], 10.0)


def test_stats_is_the_mean_over_flights_and_the_band_brackets_it():
    pieces, ph = toy()
    s, counts = clock.stats(clock.flight_table(pieces, ph), size=50)
    assert counts["flights"] == 2
    assert np.isclose(s["rate_glide"]["value"], 3.5) and np.isclose(s["speed"]["value"], 10.0)
    lo, hi = s["rate_glide"]["band"]
    assert lo <= 3.5 <= hi


def test_pieces_without_a_glide_are_left_out():
    pieces, ph = toy()
    pieces.loc[2, "n_glides"] = 0
    f = clock.flight_table(pieces, ph)
    assert f["flight_id"].tolist() == [1]
