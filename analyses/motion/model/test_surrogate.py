"""Tests of the surrogate of the way home (`surrogate.py`) on synthetic pieces with known answers."""

import numpy as np
import pytest

from analyses.motion.model import surrogate as su


def straight(n, v=10.0):
    return np.c_[v * np.arange(n, dtype=float), np.zeros(n)]


def test_heading_is_the_direction_of_the_first_kilometres():
    path = np.c_[np.arange(0, 10e3, 500.0), np.arange(0, 10e3, 500.0)]
    assert su.heading(path) == pytest.approx(np.pi / 4)


def test_donor_route_has_the_requested_length_and_leaves_in_the_requested_direction():
    donors = [straight(2000, 10.0) , straight(1500, 8.0)]
    rng = np.random.default_rng(1)
    for theta in (0.0, 1.0, -2.0):
        p = su.donor_route(rng, donors, 50e3, theta)
        arc = np.hypot(*np.diff(p, axis=0).T).sum()
        assert arc >= 50e3 and su.heading(p) == pytest.approx(theta, abs=1e-6)


def test_replace_after_keeps_the_part_before_and_the_arc_clock_after():
    n, i_far = 3000, 1000
    xy = straight(n, 10.0)  # real flight: 10 m/s along x, glide all the time
    glide = np.ones(n, bool)
    rng = np.random.default_rng(2)
    donors = [np.c_[np.zeros(3000), 10.0 * np.arange(3000)]]  # a donor going straight along y
    new = su.replace_after(xy, glide, i_far, donors, rng)
    assert new.shape == xy.shape
    assert new[:i_far] == pytest.approx(xy[:i_far])
    s_real = np.hypot(*np.diff(xy[i_far:], axis=0).T).sum()
    s_new = np.hypot(*np.diff(new[i_far:], axis=0).T).sum()
    assert s_new == pytest.approx(s_real, rel=0.01)  # same distance travelled in the same time
    # a straight real walk continued by a straight donor turned to the arrival direction stays on the x axis
    assert np.abs(new[i_far:, 1]).max() < 50.0


def test_replace_after_turns_a_reversal_into_the_donor_walk():
    out, back = straight(1000, 10.0), straight(1000, 10.0)[::-1] + [0.0, 0.0]
    xy = np.vstack([out, back + [out[-1, 0] - back[0, 0], 0.0]])  # 10 km out and the same way back
    glide = np.ones(len(xy), bool)
    donors = [straight(4000, 10.0)]
    new = su.replace_after(xy, glide, 1000, donors, np.random.default_rng(3))
    assert np.hypot(*(xy[-1] - xy[0])) < 100.0 and np.hypot(*(new[-1] - new[0])) > 15e3  # the real flight comes home, the surrogate keeps going


def test_far_piece_is_the_farthest_point_over_all_pieces():
    plist = [{"xy": straight(100)}, {"xy": straight(100) + [5000.0, 0.0]}]
    assert su.far_piece(plist) == (1, 99)


def test_alpha_rows_with_flight_cells_equals_piece_cells_and_does_not_depend_on_the_block():
    """Cells are flights (one weight per flight, shared by its pieces); the draws are multiplied in blocks."""
    from analyses.motion.model import estimate as es

    rng = np.random.default_rng(5)
    nf, K = 40, len(es.LAGS)
    fid = np.repeat(np.arange(nf), rng.integers(1, 4, nf))  # 1-3 pieces per flight
    P = len(fid)
    T = rng.uniform(2e4, 6e4, P)
    n = np.where(es.LAGS[None, :] <= 1e4, 10000 - es.LAGS[None, :], 0) * np.ones((P, 1), int)
    s2 = rng.uniform(1.0, 2.0, (P, es.NOBJ, K)) * es.LAGS[None, None, :] ** 1.5 * n[:, None, :]
    chunk = {"flight_id": fid, "n": n, "sum2": s2, "T": T}
    W = rng.integers(0, 3, (7, nf)).astype(np.float32)
    lags, a_flight, fl = su.alpha_rows(chunk, fid, W, nf, 5)
    lags2, a_piece, _ = su.alpha_rows(chunk, np.arange(P), W[:, fid], P, 5)
    assert np.isfinite(a_flight).sum() > 8 and np.allclose(a_flight, a_piece, equal_nan=True)
    old = su.BLOCK
    su.BLOCK = 3
    try:
        _, a_blocks, _ = su.alpha_rows(chunk, fid, W, nf, 5)
    finally:
        su.BLOCK = old
    assert np.allclose(a_flight, a_blocks, equal_nan=True) and a_flight.shape[0] == 8


# ------------------------------------------------------------------------------------------------------------ control variants
def test_variants_table_default_is_the_headline_operator():
    assert su.VARIANTS["default"] == (False, 20e3, "arrival")
    assert su.VARIANTS["alldonors_random"] == (True, 3e3, "random")
    assert su.VARIANTS["alldonors_post"] == (True, 3e3, "post")


def test_donor_floor_and_pool():
    # default: open flights with at least 20 km; control: any flight with at least 3 km
    assert su.accept_donor("open", 25e3, False, 20e3) and not su.accept_donor("open", 15e3, False, 20e3)
    assert not su.accept_donor("closed_fai", 50e3, False, 20e3)
    assert su.accept_donor("closed_fai", 4e3, True, 3e3) and su.accept_donor("open", 3e3, True, 3e3)
    assert not su.accept_donor("closed_fai", 2.9e3, True, 3e3) and not su.accept_donor("open", 2.9e3, True, 3e3)


def test_pick_donors_takes_the_requested_number_without_repeats_and_all_when_few():
    cands = [np.full((2, 2), float(i)) for i in range(50)]
    got = su.pick_donors(cands, 10, np.random.default_rng(0))
    ids = [int(g[0, 0]) for g in got]
    assert len(ids) == 10 and len(set(ids)) == 10
    assert len(su.pick_donors(cands[:4], 10, np.random.default_rng(0))) == 4


def corner_track():
    """6 km east, then 6 km north, 10 m steps: the farthest point is the corner (index 600)."""
    east = np.c_[np.arange(0, 6000, 10.0), np.zeros(600)]
    north = np.c_[np.full(600, 6000.0), np.arange(0, 6000, 10.0)]
    return np.vstack([east, north])


def test_start_heading_random_post_and_arrival_on_a_track_with_a_known_answer():
    xy, rng = corner_track(), np.random.default_rng(4)
    assert su.start_heading(xy, 600, rng, "arrival") == pytest.approx(0.0, abs=0.02)  # arrived heading east
    assert su.start_heading(xy, 600, rng, "post") == pytest.approx(np.pi / 2, abs=0.02)  # left heading north
    th = [su.start_heading(xy, 600, np.random.default_rng(k), "random") for k in range(200)]
    assert 0 <= min(th) and max(th) < 2 * np.pi and np.std(th) > 1.5  # uniform on the circle, whatever the track


def test_start_heading_post_is_random_when_the_real_piece_hardly_moves():
    xy = np.vstack([straight(300), np.tile(straight(300)[-1], (50, 1)) + np.random.default_rng(0).normal(0, 1, (50, 2))])  # ends in a hover
    th = {su.start_heading(xy, 299, np.random.default_rng(k), "post") for k in range(5)}
    assert len(th) == 5  # no heading: a new random one each time


def test_replace_after_post_leaves_in_the_real_departure_direction():
    xy = corner_track()
    glide = np.ones(len(xy), bool)
    donors = [straight(4000, 10.0)]
    new = su.replace_after(xy, glide, 600, donors, np.random.default_rng(1), "post")
    v = new[800] - new[600]
    assert np.arctan2(v[1], v[0]) == pytest.approx(np.pi / 2, abs=0.1)
    new_a = su.replace_after(xy, glide, 600, donors, np.random.default_rng(1), "arrival")
    v = new_a[800] - new_a[600]
    assert np.arctan2(v[1], v[0]) == pytest.approx(0.0, abs=0.1)
