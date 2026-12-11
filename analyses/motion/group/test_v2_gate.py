"""Tests of the feasibility gate of groups v2 (v2_gate.py): the delayed correlation and its lag on synthetic pairs, the clear-window rule, the follower position, the occupied / empty rule on a toy."""

import numpy as np

from analyses.motion.group import v2_gate as g

K = 800  # samples on the 2 s clock (about 27 min)


def heading_walk(seed, n=K, kappa=0.15):
    """A unit heading that wanders: angle = cumulative sum of noise, so the pair has structure to copy."""
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0, 2 * np.pi) + np.cumsum(rng.normal(0, kappa, n))
    return np.c_[np.cos(ang), np.sin(ang)]


def shifted(u, lag):
    """u_b(k) = u_a(k - lag): b copies a with a delay of `lag` samples (b follows a)."""
    out = np.full_like(u, np.nan)
    if lag > 0:
        out[lag:] = u[:-lag]
    elif lag < 0:
        out[:lag] = u[-lag:]
    else:
        out[:] = u
    return out


def windows(ua, ub, on=0, off=None):
    return g.interval_windows(ua, ub, 0, on, (len(ua) - 1) * g.CLOCK_S if off is None else off)


def test_a_copy_with_a_delay_gives_a_clear_window_and_the_delay():
    ua = heading_walk(1)
    ub = shifted(ua, 7)  # 14 s: b copies a, b follows
    ws = [w for w in windows(ua, ub) if np.isfinite(w["c"])]
    assert ws and all(w["clear"] for w in ws)
    assert all(w["delta"] == 14.0 and w["c"] > 0.99 for w in ws)  # delta > 0: b copies a later, a leads


def test_the_sign_of_the_lag_swaps_with_the_roles():
    ua = heading_walk(2)
    ws = [w for w in windows(ua, shifted(ua, -5)) if np.isfinite(w["c"])]  # a copies b with 10 s
    assert ws and all(w["delta"] == -10.0 and w["clear"] for w in ws)


def test_independent_pairs_give_no_clear_window():
    clear = n = 0
    for s in range(20):  # headings that wander (0.4 rad per 2 s step): two independent ones do not stay aligned for 10 min
        ws = [w for w in windows(heading_walk(100 + s, kappa=0.4), heading_walk(200 + s, kappa=0.4)) if np.isfinite(w["c"])]
        n += len(ws)
        clear += sum(w["clear"] for w in ws)
    assert n > 40 and clear == 0


def test_slowly_wandering_independent_headings_rarely_pass_the_threshold():
    clear = n = 0
    for s in range(20):  # smooth headings (0.15 rad per step): chance windows exist but are rare
        ws = [w for w in windows(heading_walk(100 + s), heading_walk(200 + s)) if np.isfinite(w["c"])]
        n += len(ws)
        clear += sum(w["clear"] for w in ws)
    assert n > 40 and clear / n < 0.05


def test_a_peak_at_zero_lag_is_not_clear():
    ua = heading_walk(3)
    ws = [w for w in windows(ua, ua.copy()) if np.isfinite(w["c"])]
    assert ws and all(w["delta"] == 0 and not w["clear"] for w in ws)  # two pilots flying the same heading with no delay


def test_a_lag_below_six_seconds_is_not_clear_and_six_seconds_is():
    ua = heading_walk(4)
    assert not any(w["clear"] for w in windows(ua, shifted(ua, 2)) if np.isfinite(w["c"]))  # 4 s
    assert all(w["clear"] for w in windows(ua, shifted(ua, 3)) if np.isfinite(w["c"]))  # 6 s


def test_a_weak_copy_stays_under_the_threshold():
    ua = heading_walk(5)
    rng = np.random.default_rng(6)
    noisy = np.arctan2(shifted(ua, 6)[:, 1], shifted(ua, 6)[:, 0]) + rng.normal(0, 1.2, len(ua))
    ub = np.c_[np.cos(noisy), np.sin(noisy)]
    ws = [w for w in windows(ua, ub) if np.isfinite(w["c"])]
    assert ws and not any(w["clear"] for w in ws) and max(w["c"] for w in ws) < g.C_MIN


def test_the_windows_follow_the_5_minute_grid_and_stay_inside_the_interval():
    ua = heading_walk(7)
    on, off = 130, 1500  # s
    ws = windows(ua, shifted(ua, 6), on=on, off=off)
    ts = [w["t"] for w in ws]
    assert ts == [t for t in range(0, off + 1) if t % g.STEP_S == 0 and t - g.D_S >= on]
    assert min(ts) >= on + g.D_S and max(ts) <= off


def test_only_glide_fixes_count_and_too_few_common_fixes_give_no_correlation():
    ua = heading_walk(8)
    ub = shifted(ua, 7)
    ua2, ub2 = ua.copy(), ub.copy()
    ua2[::2] = np.nan  # a glides only half of the time
    ws = [w for w in windows(ua2, ub2) if np.isfinite(w["c"])]
    assert ws and all(w["clear"] and w["delta"] == 14.0 for w in ws)  # half the fixes are enough: 150 common per window
    ua3, ub3 = ua.copy(), ub.copy()
    ua3[:] = np.nan
    ua3[100:130] = ua[100:130]  # 30 glide fixes = 1 min
    assert all(not np.isfinite(w["c"]) for w in windows(ua3, ub3))


def test_window_corr_matches_the_direct_mean():
    ua, ub = heading_walk(9), heading_walk(10)
    prod = g.lag_products(ua, ub, 30)
    mean, n = g.window_corr(prod[:, 200:500], 0, 300)
    i = 30 + 5  # lag +5 samples
    direct = np.mean([ua[k] @ ub[k + 5] for k in range(200, 500)])
    assert abs(mean[i] - direct) < 1e-12 and n[i] == 300
    i = 30 - 4
    direct = np.mean([ua[k] @ ub[k - 4] for k in range(200, 500)])
    assert abs(mean[i] - direct) < 1e-12


def test_the_follower_is_behind_the_leader_along_its_heading():
    k = 300
    ua = np.tile([1.0, 0.0], (k, 1))  # a flies east, b copies it 10 samples (20 s at 12 m/s) later on the same line
    pa = np.c_[np.arange(k) * 24.0, np.zeros(k)]
    pb = np.c_[(np.arange(k) - 10) * 24.0, np.zeros(k)]
    assert g.follower_behind(pa, pb, ua, ua.copy(), 20.0, 0, k) < 0  # delta > 0: a leads, b is behind
    assert g.follower_behind(pa, pb, ua, ua.copy(), -20.0, 0, k) > 0  # roles swapped: b would lead, but it lies behind a, so the check fails


def test_leader_clusters_group_points_within_300_m_and_keep_far_ones_apart():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(0, 40, 30), rng.normal(2000, 40, 20)]
    y = np.r_[rng.normal(0, 40, 30), rng.normal(0, 40, 20)]
    lab, cen = g.leader_clusters(x, y)
    assert len(cen) == 2 and (lab[:30] == lab[0]).all() and (lab[30:] == lab[30]).all() and lab[0] != lab[30]


# --- occupied or empty -------------------------------------------------------------------------------------------------------------------------

def toy():
    """One hotspot and day. Flights 1 and 2 (pilots 11, 12) are in the disc; arrivals of flights 3, 4, 5, 6 (pilots 13..16)."""
    t = np.array([100.0, 105, 110, 115, 120, 1000, 1005, 2000, 2005, 3000.0, 3001])
    flight = np.array([1, 1, 1, 1, 1, 2, 2, 5, 5, 6, 6])
    pilot = flight + 10
    climb = np.array([1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], bool)
    return t, flight, pilot, climb


def test_an_arrival_with_a_climber_in_the_disc_in_the_last_5_minutes_is_occupied():
    t, flight, pilot, climb = toy()
    out = g.occupancy(t, flight, pilot, climb, np.array([300.0]), np.array([3]), np.array([13]))
    assert out.tolist() == [g.OCC]  # flight 1 climbed at 100..120 s, within 300 s of 300 s


def test_an_arrival_with_nobody_in_the_disc_is_empty_and_a_passer_by_makes_it_mixed():
    t, flight, pilot, climb = toy()
    # 700 s: nobody in [400, 700)  -> empty; 2200 s: flight 5 flew through (not climbing) in [1900, 2200) -> mixed; 1200 s: flight 2 climbed at 1000..1005 -> occupied
    out = g.occupancy(t, flight, pilot, climb, np.array([700.0, 2200.0, 1200.0]), np.array([3, 3, 3]), np.array([13, 13, 13]))
    assert out.tolist() == [g.EMPTY, g.MIXED, g.OCC]


def test_the_arrivals_own_points_and_the_same_pilot_do_not_count():
    t, flight, pilot, climb = toy()
    # the arrival is flight 2 at 1010 s coming back after its own climb at 1000..1005: nobody else was there in [710, 1010) -> empty
    assert g.occupancy(t, flight, pilot, climb, np.array([1010.0]), np.array([2]), np.array([12])).tolist() == [g.EMPTY]
    # another flight of the same pilot 12 does not count either
    assert g.occupancy(t, flight, pilot, climb, np.array([1010.0]), np.array([9]), np.array([12])).tolist() == [g.EMPTY]


def test_arrivals_skip_entries_in_a_climb_and_revisits_within_two_minutes():
    t = np.array([100.0, 105, 160, 600, 605, 900, 905])
    flight = np.array([1, 1, 1, 1, 1, 2, 2])
    climb = np.array([0, 0, 0, 0, 0, 1, 1], bool)
    new = g.arrivals(t, flight, climb)
    # flight 1: entry at 100, same visit until 160, a new visit at 600 (440 s later); flight 2 enters in a climb: not an arrival
    assert new.tolist() == [True, False, False, True, False, False, False]
