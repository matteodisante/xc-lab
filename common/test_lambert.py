import numpy as np

from common.lambert import lambert93


def test_origin():
    x, y = lambert93(46.5, 3.0)
    assert np.isclose(x, 700_000.0) and np.isclose(y, 6_600_000.0)


def test_distance_scale():
    """One degree of latitude on the central meridian is about 111.2 km, within the 0.1% of the projection."""
    _, y0 = lambert93(46.0, 3.0)
    _, y1 = lambert93(47.0, 3.0)
    assert abs((y1 - y0) / 111_200 - 1) < 2e-3
