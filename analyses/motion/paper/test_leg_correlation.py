"""Tests of leg_correlation.py: legs and pairs from known turn-backs, weighted statistics, toy legs with known correlation, the I_inf formula on a simulated walk, the JSON."""

import json

import numpy as np
import pytest

from analyses.motion.paper import leg_correlation as lc


def toy_flights(legs, s_dep=0.0):
    """Turn-back table of flights whose legs (m) are given: legs[i] = [way out, complete..., last]; arc from the departure s_dep. Returns build() arguments."""
    fl, ts, L, sd = [], [], [], []
    for i, ls in enumerate(legs):
        p = s_dep + np.cumsum(ls)
        fl += [i] * (len(ls) - 1)
        ts += list(p[:-1])
        L.append(p[-1])
        sd.append(s_dep)
    return np.array(fl), np.array(ts), np.full(len(fl), np.pi), np.array(sd), np.array(L)


def test_pairs_of_known_flights():
    # flight 0: 4 turn-backs -> legs out 10, complete 20, 30, 40, last 5; flight 1: one turn-back -> out 7, last 3; flight 2: two -> out 1, complete 2, last 9
    legs = [[10, 20, 30, 40, 5], [7, 3], [1, 2, 9]]
    f, s, a, sd, L = toy_flights(legs, s_dep=100.0)
    d = lc.build(f, s, a, sd, L)
    p = {k: list(zip(*v[:2])) for k, v in d["pairs"].items()}
    assert p["complete"] == [(20, 30), (30, 40)]
    assert p["out_back"] == [(10, 20), (1, 2)]
    assert p["out_back_cens"] == [(7, 3)]
    assert p["last_cens"] == [(40, 5), (2, 9)]
    assert p["lag2"] == [(20, 40)] and p["lag3"] == []
    assert sorted(d["legs"][0]) == [2, 20, 30, 40]  # the complete legs
    assert len(d["angles"][0]) == 4 + 1 + 2


def test_turnbacks_before_departure_are_dropped_and_no_departure_leaves_the_flight_out():
    f = np.array([0, 0, 0, 1])
    s = np.array([50.0, 150.0, 400.0, 300.0])
    d = lc.build(f, s, np.full(4, 3.0), s_dep=np.array([100.0, np.nan]), L=np.array([1000.0, 1000.0]))
    assert len(d["angles"][0]) == 2  # the turn-back at 50 m is before the departure; flight 1 has none
    assert [list(v[:2]) for k, v in d["pairs"].items() if k == "out_back"] == [[[50.0], [250.0]]]  # out 150 - 100, next 400 - 150
    assert d["pairs"]["last_cens"][0].tolist() == [250.0] and d["pairs"]["last_cens"][1].tolist() == [600.0]


def test_weighted_correlation_equals_duplication():
    rng = np.random.default_rng(1)
    x = rng.normal(size=60)
    y = x + rng.normal(size=60)
    w = rng.integers(0, 4, 60).astype(float)
    xd, yd = np.repeat(x, w.astype(int)), np.repeat(y, w.astype(int))
    assert lc.wcorr(x, y, w) == pytest.approx(np.corrcoef(xd, yd)[0, 1])
    ps = lc.PairSet(np.exp(x), np.exp(y), np.arange(60))
    dup = lc.PairSet(np.exp(xd), np.exp(yd), np.arange(len(xd)))
    a, b = ps.stats(w), dup.stats(np.ones(len(xd)))
    assert a[0] == pytest.approx(b[0]) and a[2] == pytest.approx(b[2])
    assert a[1] == pytest.approx(b[1], abs=0.02)  # mid-ranks of the duplicated rows differ from the weighted ones by ties only
    assert a[3:] == pytest.approx(b[3:], rel=0.05)


def ar1_legs(rho, n_flights, n_legs, rng):
    """Legs with log L an AR(1) of correlation rho (stationary, sd 0.8), as the lists build() takes (two extra legs for the way out and the last)."""
    legs = []
    for _ in range(n_flights):
        z = np.empty(n_legs + 2)
        z[0] = rng.normal()
        for i in range(1, len(z)):
            z[i] = rho * z[i - 1] + np.sqrt(1 - rho ** 2) * rng.normal()
        legs.append(list(1e4 * np.exp(0.8 * z)))
    return legs


def cell_of(legs):
    f, s, a, sd, L = toy_flights(legs)
    d = lc.build(f, s, a, sd, L)
    return lc.Cell(d, np.ones(len(legs), bool))


@pytest.mark.parametrize("rho", [0.0, 0.6])
def test_toy_correlation_is_recovered(rho):
    c = cell_of(ar1_legs(rho, 3000, 5, np.random.default_rng(2)))
    st = c.pairs["complete"].stats(np.ones(3000))
    assert st[2] == pytest.approx(rho, abs=0.03)  # Pearson of the logs
    assert st[1] == pytest.approx(6 / np.pi * np.arcsin(rho / 2), abs=0.03)  # Spearman of a Gaussian copula
    lag2 = c.pairs["lag2"].stats(np.ones(3000))[2]
    assert lag2 == pytest.approx(rho ** 2, abs=0.04)  # an AR(1) memory decays with the lag


def test_equal_legs_and_a_flight_scale():
    legs = [list(np.full(6, s)) for s in np.exp(np.random.default_rng(3).normal(size=400))]
    st = cell_of(legs).pairs["complete"].stats(np.ones(400))
    assert st[0] == pytest.approx(1.0) and st[1] == pytest.approx(1.0, abs=1e-3) and st[3:] == pytest.approx([1.0, 1.0, 1.0])  # equal legs: ratio 1, correlation 1


def test_ratio_quantiles():
    ps = lc.PairSet(np.ones(1000), np.arange(1, 1001, dtype=float), np.arange(1000))
    st = ps.stats(np.ones(1000))
    assert st[3:] == pytest.approx([500, 250, 750], abs=1.0)


def simulate_msd(length_sampler, theta_sampler, n_walkers, n_steps, rng):
    """Mean square displacement after each leg of walkers with i.i.d. legs and i.i.d. heading changes."""
    L = length_sampler(rng, (n_walkers, n_steps))
    th = theta_sampler(rng, (n_walkers, n_steps))
    phi = np.cumsum(th, axis=1) - th  # the first leg heads along 0
    z = np.cumsum(L * np.exp(1j * phi), axis=1)
    return (np.abs(z) ** 2).mean(axis=0), L


def reversal(rng, shape):
    """Angles |theta| uniform in 120-180 deg, random sign."""
    return np.deg2rad(rng.uniform(120, 180, shape)) * rng.choice([-1, 1], shape)


def test_exact_reversals_give_the_axis_value():
    m1, m2 = 2.0, 6.0  # E[L], E[L^2]
    assert lc.ipred(m1, m2, -1.0) == pytest.approx(((6 - 4) / 4, (6 - 4) / 4))  # I = Var / (2 E[L]) both ways


@pytest.mark.parametrize("name,theta", [("symmetric", reversal), ("one-sided", lambda rng, s: np.deg2rad(rng.uniform(120, 180, s)))])
def test_formula_on_a_simulated_walk(name, theta):
    rng = np.random.default_rng(4)
    msd, L = simulate_msd(lambda r, s: r.gamma(2.0, 5.0, s), theta, 20000, 300, rng)
    th = theta(rng, 400000)
    z = np.exp(1j * th).mean()
    m1, m2 = 10.0, 150.0  # gamma(2, 5): mean 10, var 50
    _, I2d = lc.ipred(m1, m2, z)
    slope = (msd[299] - msd[149]) / 150  # MSD per leg
    assert slope / (2 * m1) == pytest.approx(I2d, rel=0.04)  # MSD = 2 I s, s = n E[L]
    assert (abs(z.imag) < 0.01) == (name == "symmetric")


def test_leg_moments_feed_the_formula():
    rng = np.random.default_rng(5)
    legs = [list(rng.gamma(2.0, 5e3, 7)) for _ in range(800)]
    c = cell_of(legs)
    d = c.draw(np.ones(800))
    assert d["E_L_km"] == pytest.approx(10.0, rel=0.05) and d["cv_L"] == pytest.approx(2 ** -0.5, rel=0.08)
    assert d["mean_cos"] == pytest.approx(-1.0) and d["I_axis_km"] == pytest.approx(d["I_inf_2d_km"])  # pi turns: the two coincide
    assert d["I_axis_km"] == pytest.approx(2.5, rel=0.15)  # Gamma(2, 5 km): E = 10 km, Var = 50 km^2, Var / (2 E) = 2.5 km


def test_memory_factor_on_alternating_ar1_legs():
    """1-D reversing walk with AR(1) legs (correlation rho at lag 1): displacement variance per leg = Var(L) (1 - rho) / (1 + rho); the factor from the measured lags 1-3 agrees."""
    rho, rng = 0.35, np.random.default_rng(6)
    n_f, n_l = 4000, 40
    z = np.empty((n_f, n_l))
    z[:, 0] = rng.normal(size=n_f)
    for i in range(1, n_l):
        z[:, i] = rho * z[:, i - 1] + np.sqrt(1 - rho ** 2) * rng.normal(size=n_f)
    legs = 1e4 * (5 + z)  # positive, Gaussian AR(1) in L itself
    x = (legs[:, 10:] * (-1.0) ** np.arange(n_l - 10)).cumsum(axis=1)
    sim = x[:, -1].var() / (n_l - 10) / legs.var()
    c = cell_of([list(r) for r in legs[:, :9]])
    d = c.draw(np.ones(n_f))
    assert d["memory_factor"] == pytest.approx((1 - rho) / (1 + rho), abs=0.06)
    assert sim == pytest.approx((1 - rho) / (1 + rho), abs=0.08)
    assert lc.memory_factor([1, 1, 1]) == pytest.approx(-1.0) and lc.memory_factor([0, 0, 0]) == 1.0


def test_json_if_written():
    if not lc.OUT.exists():
        pytest.skip("run leg_correlation first")
    d = json.loads(lc.OUT.read_text())
    assert {"level", "n_boot", "population", "departure"} <= set(d["params"])
    for key, c in d["cells"].items():
        assert key.split("/")[1] in lc.CLASSES
        for p in c["pairs"].values():
            assert p["spearman"]["band"][0] <= p["spearman"]["band"][1]
        assert -1 <= c["reversal"]["mean_cos"]["value"] <= -0.5  # reversals of 120-180 deg
        assert c["prediction"]["I_inf_2d_km"]["value"] >= c["prediction"]["I_axis_km"]["value"]
