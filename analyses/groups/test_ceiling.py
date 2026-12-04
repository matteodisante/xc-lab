import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import ceiling  # noqa: E402


def test_leave_one_out_median_matches_brute_force():
    rng = np.random.default_rng(0)
    cell = rng.integers(0, 6, 60)
    value = rng.normal(size=60)
    got = ceiling.leave_one_out_median(cell, value)
    for i in range(60):
        others = value[(cell == cell[i]) & (np.arange(60) != i)]
        assert got[i] == pytest.approx(np.median(others)) if len(others) else np.isnan(got[i])


def test_alone_is_nan():
    assert np.isnan(ceiling.leave_one_out_median(np.array([1, 2, 2]), np.array([5.0, 1.0, 3.0]))[0])


def test_cell_keys_local_day_and_slot():
    # 2026-07-01 22:30 UTC is 00:30 of 2 July in Paris (UTC+2): day 20260702, slot 0
    utc = pd.Timestamp("2026-07-01 22:30", tz="UTC").timestamp()
    k = ceiling.cell_keys([24_999.0, 25_000.0], [-1.0, 50_000.0], [utc, utc + 13 * 3600])
    assert k["ix"].tolist() == [0, 1] and k["iy"].tolist() == [-1, 2]
    assert k["day"].tolist() == [20260702, 20260702] and k["slot"].tolist() == [0, 6]


def test_tops_need_two_climbs_and_use_the_cell_ground():
    c = pd.DataFrame({"cell": [0, 0, 0, 0, 1], "flight": [7, 7, 8, 9, 7], "h_top": [100.0, 300.0, 200.0, 250.0, 50.0],
                      "z_top": [1100.0, 1300.0, 1200.0, 1250.0, 900.0], "ground": [1000.0] * 4 + [500.0]})
    c = pd.concat([c, c.iloc[[2]]])  # flight 8 has two climbs in cell 0, flight 9 one
    t = ceiling.tops(c).sort_values(["cell", "flight"])
    assert t["flight"].tolist() == [7, 8] and t["top_c"].tolist() == [300.0, 200.0] and t["n_flights"].tolist() == [2, 2]


def test_cell_ground_mean_of_the_square():
    k = int(ceiling.CELL_M / 200)
    z = np.full((2 * k, 2 * k), np.nan)
    z[:k, :k] = 100.0  # north-west square: ix 0, iy 1
    z[k:, :k] = 400.0  # south-west: ix 0, iy 0
    z[k:, k:k + k // 3] = 900.0  # south-east, a third on the DEM: NaN
    dem = {"z": z, "x0": 0.0, "y0": 2 * ceiling.CELL_M, "cell": 200.0}
    got = ceiling.cell_ground([0, 0, 1, 5], [1, 0, 0, 0], dem)
    assert got[:2].tolist() == [100.0, 400.0] and np.isnan(got[2]) and np.isnan(got[3])
    assert ceiling.cell_class(np.array([100.0, 400.0, 1000.0, 2000.0, np.nan])).tolist() == [
        "plains", "hills", "low mountains", "high mountains", "unknown"]


def test_other_day_pairs_within_a_zone_only():
    nxt = ceiling.other_day(None, np.array(["a", "b", "a", "a", "c"]))
    assert nxt.tolist() == [2, -1, 3, 0, -1]
