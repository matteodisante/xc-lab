import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[2]))
import heights  # noqa: E402
from common.lambert import lambert93  # noqa: E402

FRAME = (45.0, 6.0, 1000.0)


def flight():
    t = np.arange(0.0, 100.0, 2.0)
    z = 1000.0 + 10 * np.sin(t / 20.0)
    z[20] = 1500.0  # a spike at t = 40 s
    return pd.DataFrame({"t": t, "z": z, "E": np.zeros_like(t), "N": 100.0 * t})


def test_top_is_first_maximum_and_ends_within_one_interval():
    f = flight()  # fixes every 2 s from 0 to 98 s
    ok, a, b, top = heights.run_heights(f["t"].to_numpy(), f["z"].to_numpy(), np.array([30.0, 50.0, 31.0, 31.0]),
                                        np.array([60.0, 90.0, 60.0, 101.0]), 2.0)
    assert ok.tolist() == [True, True, True, False]  # 101 s is 3 s past the last fix
    assert (a[0], b[0], top[0]) == (15, 30, 20) and a[2] == 15
    assert f["t"].iat[top[1]] == pytest.approx(f["t"].iloc[25:46][f["z"].iloc[25:46].idxmax()])


def test_positions_and_ground():
    f = flight()
    x0, y0 = lambert93(FRAME[0], FRAME[1])
    dem = {"z": np.arange(100.0).reshape(10, 10), "x0": x0 - 500.0, "y0": y0 + 500.0, "cell": 200.0}
    out = heights.flight_terms(f, [0.0, 30.0, 31.0], [10.0, 60.0, 110.0], 2.0, FRAME, dem)
    assert out["x_a"][0] == pytest.approx(x0, abs=1.0) and out["y_a"][0] == pytest.approx(y0, abs=1.0)
    assert out["g_a"][0] == 22.0  # 500 m east and south of the corner: row 2, column 2
    assert out["y_b"][0] - out["y_a"][0] == pytest.approx(1000.0, rel=2e-3)  # 1 km north on the map
    assert out["z_top"][1] == 1500.0 and out["t_top"][1] == 40.0
    assert np.isnan(out["g_a"][1])  # 3 km north: off this small grid
    assert not out["ok"][2] and np.isnan(out["z_a"][2])
