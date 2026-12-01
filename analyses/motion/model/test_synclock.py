import numpy as np

from analyses.motion.decomposition.objects import piece_objects
from analyses.motion.model import synclock as sc
from common.laws import Law


def model(speed=1.0, first_glide=0.5, p_below=0.0):
    def kind(law, below):
        d = np.arange(5, 400)
        return sc.make_kind(law, p_below, below, d, np.full(len(d), speed), bins=4)
    return sc.Model(first_glide, {"glide": kind(Law("lomax", (12.0, 3000.0), 15.5), [3, 7]),
                                  "break": kind(Law("gamma", (1.2, 180.0), 15.5), [2, 9])})


def test_constant_speed_gives_v_t():
    s = sc.synthetic_clock(1000, 3.7, model(), np.random.default_rng(0))
    assert len(s) == 1001 and np.allclose(s, 3.7 * np.arange(1001))


def test_phases_alternate_and_cover_T():
    rng = np.random.default_rng(1)
    for first in (0.0, 1.0):
        g, d, u = sc.synthetic_phases(5000, model(first_glide=first), rng)
        assert g[0] == bool(first) and (g[1:] != g[:-1]).all()
        assert d[:-1].sum() < 5000 <= d.sum() and (d >= 1).all()


def test_durations_follow_the_law_above_x0_and_the_empirical_below():
    rng = np.random.default_rng(2)
    k = model(p_below=0.3).kinds["glide"]
    d = k.durations(200000, rng)
    assert abs((d <= sc.X0).mean() - 0.3) < 0.01 and set(d[d <= sc.X0]) == {3, 7}
    above = d[d > sc.X0]
    assert abs(np.mean(above > 100) - k.law.surv(100.5)) < 0.01


def test_speed_is_drawn_from_the_bin_of_the_duration():
    d = np.r_[np.arange(1, 101), np.arange(1, 101)]
    speed = np.where(d < 50, 1.0, 2.0)
    k = sc.make_kind(Law("lomax", (12.0, 3000.0), 15.5), 0.0, [1], d, speed, bins=2)
    rng = np.random.default_rng(3)
    assert (k.speeds(np.full(500, 10), rng) == 1.0).all() and (k.speeds(np.full(500, 90), rng) == 2.0).all()
    assert (k.speeds(np.full(500, 10 ** 6), rng) == 2.0).all()  # the last bin is open


def test_phase_legs_speeds_give_the_clock():
    rng = np.random.default_rng(4)
    glide = np.zeros(400, bool)
    glide[40:150] = glide[210:330] = True
    o, info = piece_objects(np.cumsum(rng.normal(size=(400, 2)) * 8, axis=0), glide)
    g, dur, speed = sc.phase_legs(o["clock"], glide)
    assert list(g) == [False, True, False, True, False] and dur.sum() == info["T"]
    assert np.isclose((speed * dur).sum(), info["L"])


def test_moments_of_a_list_of_q_agree_with_the_fast_ones():
    from analyses.motion.decomposition import sums
    a = np.random.default_rng(5).random(50) * 3
    assert np.allclose(sums.moments(a, sums.Q), sums.moments(a), rtol=1e-12)


def laws(**over):
    d = {"first_glide": 0.7,
         "glide": {"law": {"name": "lomax", "params": [12.0, 3000.0], "x0": 15.5}, "u": {"name": "lognorm", "params": [0.25, 0.0, 1.5]}},
         "break": {"law": {"name": "gamma", "params": [1.2, 180.0], "x0": 15.5},
                   "u": {"center": 5.0, "scale": 1.0, "mean": [-1.0, -0.4], "sigma": [-0.3], "resid": {"name": "norm", "params": [0.0, 1.0]}}},
         "pieces": {"comps": [["lognormal", [4.0, 1.0]], ["weibull", [1.5, 10000.0]]], "weights": [0.9, 0.1], "x0": 28.0, "t_max": 40000,
                    "v": {"center": 5.0, "scale": 2.0, "mean": [1.8], "sigma": [-1.0], "resid": {"name": "norm", "params": [0.0, 1.0]}}}}
    return d | over


def test_parametric_model_draws_the_laws():
    m = sc.Model.from_laws(laws())
    rng = np.random.default_rng(6)
    g = m.kinds["glide"]
    d = g.durations(100000, rng)
    assert d.min() > sc.X0 and np.isclose(np.log(g.speeds(d, rng)).mean(), np.log(1.5), atol=0.01)
    b = m.kinds["break"]
    db = np.full(100000, 150)
    lu = np.log(b.speeds(db, rng))
    z = (np.log(150) - 5.0) / 1.0
    assert np.isclose(lu.mean(), -1.0 - 0.4 * z, atol=0.01) and np.isclose(lu.std(), np.exp(-0.3), atol=0.01)


def test_parametric_pieces_follow_the_discrete_law_and_the_regression():
    p = sc.Model.from_laws(laws()).pieces
    rng = np.random.default_rng(7)
    T, v = p.draw(200000, rng)
    assert T.min() >= 29 and T.max() <= 40000
    s = lambda t: np.exp(sc.mixture_logsf([tuple(c) for c in p.comps], p.weights, t))
    assert abs((T > 500).mean() - (s(500.5) - s(40000.5)) / (s(28.5) - s(40000.5))) < 0.005
    assert np.isclose((np.log(v) - 1.8).std(), np.exp(-1.0), atol=0.01) and abs((np.log(v) - 1.8).mean()) < 0.01


def test_parametric_clock_has_T_seconds_and_alternates():
    m = sc.Model.from_laws(laws())
    rng = np.random.default_rng(8)
    g, d, u = sc.synthetic_phases(3000, m, rng)
    assert (g[1:] != g[:-1]).all() and (d > sc.X0).all()
    s = sc.synthetic_clock(3000, 5.0, m, rng)
    assert len(s) == 3001 and (np.diff(s) > 0).all()
