"""Tests of legs_air_ground_figure.py: the numbers the figure shows against the frozen air_legs.json and its bootstrap draws.

    common/memguard.sh 2 uv run pytest analyses/motion/paper/test_legs_air_ground_figure.py
"""

import json

import numpy as np
import pytest

from analyses.motion.paper import legs_air_ground_figure as lg

pytestmark = pytest.mark.skipif(not lg.SRC.exists(), reason="frozen air_legs.json not built")


def cells():
    return json.loads(lg.SRC.read_text())["cells"]


def test_exponential_line_reproduces_the_stored_length_scale():
    for _, key, _ in lg.PANELS:
        leg = cells()[f"{key}/open/all"]["a"]["legs"]
        _, _, fit = lg.exp_line(leg)
        assert fit["exp"]["ell"] == pytest.approx(leg["exp"]["ell_km"]["value"], rel=1e-6)


def test_band_is_the_95_percent_of_the_draws():
    z = np.load(lg.SRC.parent / "air_legs_draws.npz")
    for _, key, _ in lg.PANELS:
        for f in "ga":
            leg = cells()[f"{key}/open/all"][f]["legs"]
            lo, hi = np.nanpercentile(z[f"S_draws/{key}/open/all/{f}"], (2.5, 97.5), axis=0)
            assert np.allclose(leg["S"]["band"][0], lo) and np.allclose(leg["S"]["band"][1], hi)


def test_curves_stop_where_100_legs_are_at_risk():
    for _, key, _ in lg.PANELS:
        for f in "ga":
            leg = cells()[f"{key}/open/all"][f]["legs"]
            x, S, lo, hi = lg.curve(leg)
            assert x[-1] == pytest.approx(leg["x_end_km"]) and leg["at_risk"][len(x) - 1] >= 100
            assert np.all(lo <= S + 1e-12) and np.all(S <= hi + 1e-12)


def test_what_the_figure_shows():
    c = cells()
    # lowland: the ground legs stay up (S > 0.8 at 300 km), the air legs do not (S < 0.4 at 150 km)
    assert lg.curve(c["LL/open/all"]["g"]["legs"])[1][-1] > 0.8
    assert lg.curve(c["LL/open/all"]["a"]["legs"])[1][-1] < 0.4
    # the air turn-back rate and the power-law share quoted in the panels
    assert [round(c[f"{k}/open/all"]["a"]["rate_per_100km"]["value"], 2) for k in ("LL", "LM", "HM")] == [1.62, 2.24, 2.95]
    assert [round(100 * c[f"{k}/open/all"]["a"]["legs"]["power_share_draws"]) for k in ("LL", "LM", "HM")] == [18, 20, 6]  # three-factor freeze (the pilot x day one gave 9, 10, 0)
    # the exponential is the window fit kept on the air curve of every terrain
    assert all(c[f"{k}/open/all"]["a"]["legs"]["kept"] == "exp" for k in ("LL", "LM", "HM"))
