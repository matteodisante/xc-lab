import numpy as np

from analyses.motion.decomposition import sums
from analyses.motion.model import synthetic_zeta as sz


def test_straight_path_at_constant_speed_has_zeta_q_equal_q_h_with_h_one():
    rng = np.random.default_rng(0)
    t = np.arange(30000.0)
    s = 5.0 * t
    x = np.array([s, np.zeros_like(s)])
    totals, counts = zip(*[sz.path_sums(x, s, np.array([3600, 4000, 5000]), rng) for _ in range(3)])
    zeta, h, dev = sz.zeta_rows(np.array(totals), np.array(counts), rng.integers(0, 3, (5, 3)))
    assert np.allclose(zeta, np.array(sums.Q), atol=1e-9) and np.allclose(h, 1) and np.allclose(dev, 0, atol=1e-9)
