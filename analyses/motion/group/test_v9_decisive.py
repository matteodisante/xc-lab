"""Tests of v9_decisive.py on toys: the three weightings of the sets, the search start inside the disc, the below-median and hour-set subsets, the tail windows and the landing flag, the labels of a tail
window, the landing role swap and raw gap, the generic comparison with the bin weights, the band checks and the tallies without the degenerate cells.

    common/memguard.sh 2 uv run pytest analyses/motion/group/test_v9_decisive.py
"""

import numpy as np
import pandas as pd
import pytest

from analyses.motion.group import populations as pop
from analyses.motion.group import v4
from analyses.motion.group import v8_lead as lead
from analyses.motion.group import v8_thermal as v8
from analyses.motion.group import v9_decisive as v9

BIGF = v8.BIGF


# --- T1d: weights of the sets --------------------------------------------------------------------------------------------------------------------

def toy_arrivals():
    """Set 0: 4 occupied (found 1, 1, 0, 0) and 1 cold (0); set 1: 1 occupied (1) and 1 cold (0). One flight (row) per arrival."""
    rows = [(0, v8.OCC, 1.0), (0, v8.OCC, 1.0), (0, v8.OCC, 0.0), (0, v8.OCC, 0.0), (0, v8.COLD, 0.0), (1, v8.OCC, 1.0), (1, v8.COLD, 0.0)]
    df = pd.DataFrame(rows, columns=["set", "cls", "found"])
    df["ab"] = -1
    return df


def test_three_weightings_on_a_toy_with_known_values():
    df = toy_arrivals()
    side = v8.side_of(df, "cls", v8.OCC, v8.COLD)
    U = v9.units_of(df, side, np.arange(len(df)), ["found"])
    est, m10, nset = v9.set_estimates(U, np.ones(len(U["set"])), 1)
    # set 0: diff 0.5 - 0 = 0.5, n1 = 4, n0 = 1; set 1: diff 1, n1 = n0 = 1
    assert est["mh"][0] == pytest.approx((0.8 * 0.5 + 0.5 * 1.0) / 1.3)
    assert est["arrival"][0] == pytest.approx((5 * 0.5 + 2 * 1.0) / 7)
    assert est["equal"][0] == pytest.approx(0.75)
    assert nset[0] == 2
    assert m10[0, 0] == pytest.approx((5 * 0.5 + 2 * 1.0) / 7)  # occupied mean over the sets, arrival weights
    assert m10[0, 1] == 0.0


def test_arrival_weighted_estimator_is_the_one_of_v8_thermal():
    df = toy_arrivals()
    for k in v8.OUTCOMES:
        if k not in df:
            df[k] = np.nan  # v8's units read every outcome column
    side = v8.side_of(df, "cls", v8.OCC, v8.COLD)
    U8 = v8.units_of(df, side, np.arange(len(df)))
    old = v8.set_estimates(U8, np.ones(len(U8["set"])))[0][v8.OUTCOMES.index("found")]
    U9 = v9.units_of(df, side, np.arange(len(df)), ["found"])
    assert v9.set_estimates(U9, np.ones(len(U9["set"])), 1)[0]["arrival"][0] == pytest.approx(old)
    assert old == pytest.approx((5 * 0.5 + 2 * 1.0) / 7)


def test_weights_follow_the_draw_weights_of_the_flights():
    df = toy_arrivals()
    side = v8.side_of(df, "cls", v8.OCC, v8.COLD)
    U = v9.units_of(df, side, np.arange(len(df)), ["found"])
    w = np.ones(len(U["set"]))
    w[(U["set"] == 1)] = 0.0  # set 1 drawn out: only set 0 is left, all three weightings agree
    est, _, nset = v9.set_estimates(U, w, 1)
    assert nset[0] == 1
    for s in v9.SCHEMES:
        assert est[s][0] == pytest.approx(0.5)


def test_contrast_table_band_contains_the_point_with_unit_draws():
    df = toy_arrivals()
    out = v9.contrast_table(df, lambda b: np.ones(len(df)), 20, np.arange(len(df)), ["found"], contrasts={"oc": v8.CONTRASTS["oc"]})
    q = out["oc"]["found"]["mh"]
    assert q["band_has_point"] is True and q["est"] == pytest.approx(0.9 / 1.3)
    assert out["oc"]["sets"] == 2 and out["oc"]["found"]["n_1"] == 5 and out["oc"]["found"]["n_0"] == 2


def test_band_has_point_and_quote_rows():
    assert v9.band_has_point(0.5, (0.0, 1.0)) is True
    assert v9.band_has_point(2.0, (0.0, 1.0)) is False
    assert v9.band_has_point(np.nan, (0.0, 1.0)) is None
    rows = np.r_[3.0, np.linspace(0, 1, 101)]
    q = v9.quote_rows(rows)
    fz_lo = v9.fz.PCT[0] / 100
    assert q["band_has_point"] is False and q["band"][0] == pytest.approx(fz_lo, abs=1e-6) and q["median"] == pytest.approx(0.5)


# --- T1b, T1c: subsets ----------------------------------------------------------------------------------------------------------------------------

def test_search_start_in_disc():
    # flight 5 arrives at tf = 100; search starts at 130; its 5 s track: x = 0, 100, 250, 400 at 100, 125, 130, 135 (y = 0); hotspot at the origin
    s_key = np.sort(np.array([5 * BIGF + 130.0, 7 * BIGF + 500.0]))
    p_key = 5 * BIGF + np.array([100.0, 125.0, 130.0, 135.0])
    px, py = np.array([0.0, 100.0, 250.0, 400.0]), np.zeros(4)
    a_f, a_tf = np.array([5, 5, 6, 7]), np.array([100.0, 100.0, 100.0, 100.0])
    got = v9.search_start_in_disc(a_f, a_tf, s_key, p_key, px, py, np.zeros(4), np.zeros(4), 300.0)
    assert got.tolist() == [True, True, False, False]  # flight 6: no search; flight 7: its search start is 400 s after the arrival (and has no track)
    assert not v9.search_start_in_disc(a_f[:1], a_tf[:1], s_key, p_key, px, py, np.zeros(1), np.zeros(1), 200.0)[0]  # the start is 250 m from the centre
    assert not v9.search_start_in_disc(a_f[:1], a_tf[:1] - 100, s_key, p_key, px, py, np.zeros(1), np.zeros(1), 300.0, within=20.0)[0]  # the start is 130 s after the arrival, beyond 20 s
    assert not v9.search_start_in_disc(a_f[:1], a_tf[:1] + 40, s_key, p_key, px, py, np.zeros(1), np.zeros(1), 300.0)[0]  # a search that started before the arrival is not a start of the visit


def test_below_median_and_hour_sets():
    df = pd.DataFrame({"set": [0, 0, 0, 1, 1], "z": [1.0, 2.0, 3.0, 5.0, 7.0], "hour": [10, 11, 10, 5, 5]})
    assert v9.below_median_z(df).tolist() == [True, False, False, True, False]
    h = v9.hour_sets(df)
    assert h["set"].tolist() == [10, 11, 10, 29, 29]
    assert df["set"].tolist() == [0, 0, 0, 1, 1]  # the input is not changed


# --- T2: landing ----------------------------------------------------------------------------------------------------------------------------------

def test_tail_starts_are_the_grid_points_past_b_minus_L():
    t = v9.tail_starts(0.0, 3000.0, 1000)
    assert t.tolist() == [2100.0, 2400.0, 2700.0, 3000.0]
    assert v9.tail_starts(0.0, 500.0, 1000).tolist() == [0.0, 300.0]  # a flight shorter than L: every point lands within L
    assert v9.tail_starts(0.0, 2000.0, 1000).tolist() == [1200.0, 1500.0, 1800.0]  # 900 (<= b - L = 1000) is a head window
    assert v9.tail_starts(0.0, 3000.0, 1000.0 + 0).min() > 3000 - 1000


def test_landed_flag_agrees_with_the_head_rule():
    a = np.array([0.0, 100.0, 900.0, 1100.0])
    landed, valid = v9.landed_in(a, 1000, last=1000.0, first=0.0)
    assert landed.tolist() == [0.0, 1.0, 1.0, 1.0]  # a window that ends exactly at the last second is a head window (not landed)
    assert valid.tolist() == [True, True, True, False]  # t = 1100 is after the flight


def test_labels_at_follow_the_membership():
    a, b = np.array([0.0, 500.0]), np.array([500.0, 1000.0])
    code = np.array([pop.SOLO, pop.GROUP], np.int8)
    lab = v9.labels_at(np.array([100.0, 600.0, 1500.0]), [(a, b, code), (a, b, code)], [True, False])
    assert lab[:, 0].tolist() == [1, 2, 0]  # run 0: the flight has a group
    assert lab[:, 1].tolist() == [0, 2, 0]  # run 1: no group in the flight, the solo time is S (0)


def test_landing_role_swap_and_raw_gap():
    # window 1: pilot 1 follows pilot 2, the follower lands; window 2: pilot 2 follows pilot 1, nobody lands (same day)
    pil_f, pil_l, day = np.array([1, 2]), np.array([2, 1]), np.array([0, 0])
    cell_f, cell_l = pil_f.copy(), pil_l.copy()
    X_f, X_l = v9.land_features(np.array([1.0, 0.0])), v9.land_features(np.array([0.0, 0.0]))
    ok = np.ones(2, bool)
    D = np.ones((3, 3))
    with v9.patched(lead, OUTCOMES=["land"], q_matrix=v9.q_land):
        delta, cell_e, n = lead.role_swap(pil_f, pil_l, day, cell_f, cell_l, X_f, X_l, ok, ok)
        swap = lead.weighted_mean(delta, cell_e, D)[:, 0]
    assert sorted(delta[:, 0].tolist()) == [0.0, 1.0] and swap.tolist() == [0.5, 0.5, 0.5]
    assert lead.OUTCOMES[0] == "share_glide"  # restored
    raw = v9.raw_gap(cell_f, cell_l, X_f, X_l, ok, ok, D)
    assert raw.tolist() == [0.5, 0.5, 0.5]  # follower share 0.5, leader share 0
    assert np.isnan(v9.raw_gap(cell_f, cell_l, X_f, X_l, ~ok, ok, D)).all()


def test_compare_cols_on_a_toy_with_known_gap():
    # four reference windows (hours 0, 0, 1, 1; two land) and four other windows (hours 0, 1, 0, 1; none lands); same flights; the bins of the hour carry equal weights
    hour = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    U = v4.Universe(cell=np.array([0, 0, 1, 1, 0, 0, 1, 1]), flight=np.array([10, 10, 11, 11, 10, 10, 11, 11]), hour=hour)
    A = v9.land_features(np.array([1.0, 1.0, 0.0, 0.0, 0, 0, 0, 0]))
    D = np.ones((4, 2))
    res = v9.compare_cols(U, A, np.arange(4), np.arange(4, 8), D, [("hour", 2)], v9.land_q)
    assert res["counts"] == {"flights": 2, "ref_windows": 4, "oth_windows": 4}
    assert res["w"]["landed"]["ref"]["value"] == 0.5 and res["w"]["landed"]["diff"]["value"] == 0.5
    assert v9.compare_cols(U, A, np.arange(0), np.arange(4, 8), D, [("hour", 2)], v9.land_q) is None


def test_slim_flags_small_cells():
    cell = {"counts": {"flights": 50}, "ess_other_reweighted": {}, "w": {"q": {"ref": {"value": 1.0}, "oth": {"value": 0.5}, "diff": {"value": 0.5, "band": [0.1, 0.9]}}},
            "raw": {"q": {"diff": {"value": 0.4, "band": [0.0, 0.8]}}}}
    s = v9.slim(cell, ["q"])
    assert s["flag_small"] is True and s["w"]["q"]["diff"]["band_has_point"] is True
    assert v9.slim(None) is None


# --- tallies --------------------------------------------------------------------------------------------------------------------------------------

def cell_of(flights, **q):
    both = {k: {"diff": {"value": v[0], "band": list(v[1])}} for k, v in q.items()}
    return {"counts": {"flights": flights}, "w": both, "raw": both}


def test_tally_leaves_out_degenerate_cells():
    j = {"params": {}, "1000": {"high": {"600": {"real": cell_of(500, share_search=(-1.0, (-2.0, -0.5)), share_climb=(0.1, (0.1, 0.1)), mean_glide=(1.0, (0.2, 1.4)))},
                                         "1200": {"real": cell_of(40, share_search=(-1.0, (-2.0, -0.5)))}},
                         "lowland": {"600": {"real": cell_of(300, share_glide=(0.5, (0.1, 0.9)))}}}}
    t = v9.tally_v7(j)["real/w"]
    assert t["all"]["cells"] == 5 and t["all"]["degenerate"] == 2  # a zero-width band, and a cell of 40 flights
    assert t["all"]["hits_all"] == 5 and t["all"]["hits_nondegenerate"] == 3
    assert t["high"]["cells"] == 4 and t["high_search"]["cells"] == 2 and t["high_search"]["hits_nondegenerate"] == 1
    assert "real/raw" in v9.tally_v7(j) and "near/w" in v9.tally_v7(j)
    assert v9.is_degenerate({"band": [0.0, 0.0]}, 1000) and v9.is_degenerate({"band": [0.0, 1.0]}, 99) and not v9.is_degenerate({"band": [0.0, 1.0]}, 100)
    assert v9.is_degenerate({"band": [np.nan, 1.0]}, 1000)


def test_lead_tally_leaves_out_the_climb_rate():
    """Both pilots of a pair share the thermal: the climb rate is not an outcome of the leader-follower contrast, so its cells are not counted."""
    def q(lo, hi):
        return {"value": 0.0, "band": [lo, hi]}
    cell = {"counts": {"pilot_pair_days": 500, "did_windows": 500},
            "role_swap": {"net_speed": q(-1.0, 1.0), "climb_rate": q(0.5, 2.0)}, "did": {"net_speed": q(-1.0, 1.0), "climb_rate": q(0.5, 2.0)}}
    j = {"all": {"high": {"1000": {"lead": cell, "side": cell}}}}
    t = v9.tally_lead(j)["all/lead/role_swap"]
    assert t["cells"] == 1 and t["hits_all"] == 0 and t["which_nondegenerate"] == []  # the climb rate would have been a hit
    assert v9.tally_lead(j)["all/side/did"]["cells"] == 1
