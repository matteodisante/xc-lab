import numpy as np

from analyses.motion.decomposition.objects import piece_objects
from analyses.motion.model import other_clock as oc


def piece(rng, n=400):
    xy = np.cumsum(rng.normal(size=(n, 2)) * 8, axis=0)
    glide = np.zeros(n, bool)
    glide[40:150] = glide[210:330] = True
    return piece_objects(xy, glide)[0]


def test_own_clock_gives_route_clock():
    o = piece(np.random.default_rng(0))
    x = oc.other_clock_route(o["route_clock"], o["clock"], np.diff(o["clock"]))
    assert np.allclose(x, o["route_clock"])


def test_other_clock_keeps_ends_and_goes_along_the_route():
    rng = np.random.default_rng(1)
    o, d = piece(rng, 400), piece(rng, 460)
    x = oc.other_clock_route(o["route_clock"], o["clock"], np.diff(d["clock"]))
    assert len(x) == len(o["clock"])
    assert np.allclose(x[0], o["route_clock"][0]) and np.allclose(x[-1], o["route_clock"][-1])
    step = np.hypot(*np.diff(x, axis=0).T)
    assert step.sum() <= o["clock"][-1] + 1e-6  # a path along the route never exceeds its length


def test_classes_hold_the_minimum_and_donors_stay_in_class():
    rng = np.random.default_rng(2)
    T = np.exp(rng.normal(5.5, 1.5, 5000)).round() + 29
    cls = oc.duration_classes(T, min_size=50)
    assert np.bincount(cls).min() >= 50
    donor = oc.draw_donors(cls, rng)
    assert (donor != np.arange(len(T))).all() and (cls[donor] == cls).all()
    assert np.bincount(donor, minlength=len(T)).mean() == 1


def test_classes_within_keep_populations_apart():
    rng = np.random.default_rng(3)
    T = np.exp(rng.normal(5.5, 1.5, 4000)).round() + 29
    group = np.where(rng.random(4000) < 0.3, "coast", "plain")
    cls = oc.classes_within(T, group, min_size=50)
    assert (np.bincount(cls) >= 50).all()
    assert not set(cls[group == "coast"]) & set(cls[group == "plain"])  # a class belongs to one population
    donor = oc.draw_donors(cls, rng)
    assert (group[donor] == group).all() and (donor != np.arange(len(T))).all()


def test_roll_keeps_the_speeds_and_the_length_and_is_deterministic():
    o = piece(np.random.default_rng(4), 500)
    clock, n = o["clock"], len(o["clock"]) - 1
    k = oc.roll_offset(7, 123, 4, n)
    assert 0 <= k < n and k == oc.roll_offset(7, 123, 4, n)
    assert any(oc.roll_offset(s, 123, 4, n) != k for s in range(8, 18))  # the seed matters
    assert len({oc.roll_offset(7, 1, j, n) for j in range(50)}) > 25  # one draw per piece, spread over [0, T)
    rolled = oc.rolled_clock(clock, 137)
    assert len(rolled) == len(clock) and rolled[0] == 0.0
    assert np.isclose(rolled[-1], clock[-1])  # the same length
    assert np.allclose(np.sort(np.diff(rolled)), np.sort(np.diff(clock)))  # the same multiset of speeds
    assert not np.allclose(rolled, clock)  # differs from the identity
    assert np.allclose(oc.rolled_clock(clock, 0), clock) and np.allclose(oc.rolled_clock(clock, n), clock)


def test_rolled_route_keeps_ends_and_length_bound():
    o = piece(np.random.default_rng(5), 500)
    rolled = oc.rolled_clock(o["clock"], 200)
    x = oc.other_clock_route(o["route_clock"], o["clock"], np.diff(rolled))
    assert np.allclose(x[0], o["route_clock"][0]) and np.allclose(x[-1], o["route_clock"][-1])
    assert np.hypot(*np.diff(x, axis=0).T).sum() <= o["clock"][-1] + 1e-6
