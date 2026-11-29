import numpy as np

from analyses.motion.group import model, populations as pop
from analyses.motion.model import autocorr, corr

A_, B_, CODE = np.array([0.0, 100.0, 300.0]), np.array([100.0, 300.0, 500.0]), np.array([pop.SOLO, pop.GROUP, pop.SOLO], np.int8)


def test_state_at_reads_the_stretch_that_holds_the_second():
    u = np.array([-1.0, 0.0, 99.0, 100.0, 299.0, 300.0, 499.0, 500.0])
    assert pop.state_at(u, A_, B_, CODE).tolist() == [0, 1, 1, 2, 2, 1, 1, 0]


def test_population_of_a_stretch():
    assert [pop.population(pop.SOLO, False), pop.population(pop.SOLO, True), pop.population(pop.GROUP, True)] == [0, 1, 2]


def test_a_leg_goes_whole_to_the_state_where_it_starts():
    glide = np.zeros(500, bool)
    glide[10:90] = glide[110:290] = glide[320:480] = True  # legs: break 0-10, glide 10-89, break 89-110, glide 110-289, break 289-320, ...
    out = pop.stretches(glide, 0.0, A_, B_, CODE)
    assert [(s, i, j) for s, i, j, _ in out] == [(pop.SOLO, 0, 110), (pop.GROUP, 110, 320), (pop.SOLO, 320, 499)]
    assert all(len(mask) == j - i + 1 for _, i, j, mask in out)


def test_a_stretch_that_opens_or_closes_with_a_break_does_not_start_or_end_in_a_glide():
    glide = np.zeros(400, bool)
    glide[50:150] = glide[250:350] = True
    (s, i, j, mask), = pop.stretches(glide, 0.0, np.array([0.0]), np.array([400.0]), np.array([pop.SOLO], np.int8))
    assert (i, j) == (0, 399) and not mask[0] and not mask[-1] and mask[50] and mask[149] and mask[250]
    cut = pop.stretches(glide, 0.0, np.array([0.0, 200.0]), np.array([200.0, 400.0]), np.array([pop.SOLO, pop.GROUP], np.int8))
    assert [(s, i, j) for s, i, j, _ in cut] == [(pop.SOLO, 0, 250), (pop.GROUP, 250, 399)]
    assert cut[0][3][-1] == False and cut[1][3][0]  # the first stretch ends in the break; the second starts with the glide 250-349


def test_a_leg_before_the_departure_is_left_out():
    glide = np.zeros(300, bool)
    glide[20:120] = glide[200:290] = True  # legs: break 0-20, glide 20-119, break 119-200, glide 200-289, break 289-299
    out = pop.stretches(glide, 0.0, np.array([150.0]), np.array([300.0]), np.array([pop.SOLO], np.int8))
    assert [(i, j) for _, i, j, _ in out] == [(200, 299)]


def test_model_of_a_straight_route_is_the_square_of_the_clock_increment():
    n = 4000
    c = np.ones(n + 1)  # C = 1: a straight line, M_R(s) = s^2
    table = autocorr.msd_from_c(c)
    speed = np.full(2000, 5.0)
    out = model.piece_model(speed, [table])
    j = list(model.LAGS).index(320)
    assert np.isclose(out[0, j], (5.0 * 320) ** 2, rtol=1e-3)
    assert out[0, list(model.LAGS).index(2760)] == 0  # 2760 > 0.8 x 2000
