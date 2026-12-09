import numpy as np

from analyses.motion.paper import launch


def test_heights_of_a_tow_then_flight():
    t = np.arange(0.0, 3600.0, 1.0)
    z = 500.0 + np.minimum(t, 300.0) * 1.0 + np.maximum(t - 1800.0, 0.0) * -0.1  # +300 m in 5 min, then level, then sinking
    h, peak, gain = launch.heights(t, z, np.array([100.0, 1000.0, 3000.0]))
    assert gain == 300.0
    assert np.allclose(h, [100.0, 300.0, 300.0 - 120.0])
    assert np.allclose(peak, [100.0, 300.0, 300.0])


def test_short_flight_has_no_gain():
    t = np.arange(0.0, 200.0)
    assert np.isnan(launch.heights(t, np.zeros(200), np.array([10.0]))[2])
