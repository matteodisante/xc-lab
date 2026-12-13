import numpy as np

from analyses.motion.model import c0_null as c0
from analyses.motion.unified import relief80_legs as rl


def _sum(routes):
    tot = np.zeros(rl.NFEAT)
    for x, y in routes:
        tot += c0.route_vector(x, y)[0]
    return tot


def test_straight_route_has_c0_one_at_all_lags():
    x = np.arange(1501) * c0.STEP_M
    tot = _sum([(x, np.zeros_like(x))])
    rl._STATE["minf"] = 1
    d = rl.decomp_summary(np.vstack([tot] * 3), True)
    assert np.allclose(d["curves"]["C_0"]["value"], 1.0, atol=1e-9)
    assert np.allclose(d["curves"]["p_0"]["value"], 1.0)


def test_walk_l5_matches_exponential_at_5km():
    rng = np.random.default_rng(1)
    tot, n = np.zeros(rl.NFEAT), 400
    for _ in range(n):
        tot += c0.route_vector(*c0.walk(rng, 100e3, 5e3))[0]
    rl._STATE["minf"] = 100
    d = rl.decomp_summary(np.vstack([tot] * 3), True)
    u = np.array(d["u_m"])
    c = np.interp(5000.0, u, d["curves"]["C_all"]["value"])
    assert abs(c - np.exp(-1)) < 0.05
