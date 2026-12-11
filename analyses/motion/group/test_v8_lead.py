"""Tests of v8_lead.py (leader and follower): the label rule on synthetic pairs (a delayed copy is a lead, a synchronous pair is side-by-side), the outcomes of a feature row, the track helpers, the role swap and
the DiD on toys with known values, the side-by-side random roles giving zero on a toy, then (skipped when the caches or the JSON are not built) the identities of the window table and of the JSON.

    common/memguard.sh 4 uv run pytest analyses/motion/group/test_v8_lead.py
"""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion.group import v2_gate as gate
from analyses.motion.group import v8_lead as v8

IDX = {k: i for i, k in enumerate(v8.OUTCOMES)}


# --- the label ---------------------------------------------------------------------------------------------------------------------------------

def pair_windows(theta_a, delay_s):
    """The gate's windows (v2_gate.interval_windows) of a pair of unit-velocity tracks on the 2 s clock: b flies the heading of a delayed by `delay_s` s. theta_a: heading of a (rad) at the 2 s samples."""
    k_delay = delay_s // gate.CLOCK_S
    theta_b = np.r_[np.full(k_delay, theta_a[0]), theta_a[: len(theta_a) - k_delay]]
    ua = np.column_stack([np.cos(theta_a), np.sin(theta_a)])
    ub = np.column_stack([np.cos(theta_b), np.sin(theta_b)])
    on, off = 3000, 3000 + 2 * (len(theta_a) - 1) - 2 * gate.LAG_S - 2
    k_first = (on - gate.LAG_S) // gate.CLOCK_S
    pad = gate.LAG_S // gate.CLOCK_S
    # the arrays start at k_first and cover [on - LAG_S, off + LAG_S]: theta_a is defined on exactly that span
    rows = gate.interval_windows(ua, ub, k_first, on, off)
    return pd.DataFrame(rows), pad


def wavy(n):
    s = 2.0 * np.arange(n)
    return 1.5 * np.sin(2 * np.pi * s / 30) + 1.0 * np.sin(2 * np.pi * s / 47 + 1.0)


def test_delayed_copy_is_a_lead_and_a_synchronous_pair_is_side_by_side():
    n = 1000
    w, _ = pair_windows(wavy(n), 10)
    assert len(w) >= 3
    assert lead_all(w) and (w["delta"] == 10).all()  # b copies a with a delay of 10 s: delta* > 0, a leads
    assert v8.leader_is_a(w["delta"]).all()
    w0, _ = pair_windows(wavy(n), 0)
    assert (w0["delta"] == 0).all() and (w0["c0"] > 0.99).all()
    assert not v8.lead_mask(w0).any() and v8.side_mask(w0).all()


def lead_all(w):
    return bool(v8.lead_mask(w).all() and not v8.side_mask(w).any())


def test_b_leads_when_the_delay_is_negative():
    n = 1000
    th = wavy(n)
    # a copies b: b is the leader (delta* < 0)
    k = 5
    ua = np.column_stack([np.cos(np.r_[th[:k], th[:-k]]), np.sin(np.r_[th[:k], th[:-k]])])
    ub = np.column_stack([np.cos(th), np.sin(th)])
    on, off = 3000, 3000 + 2 * (n - 1) - 2 * gate.LAG_S - 2
    w = pd.DataFrame(gate.interval_windows(ua, ub, (on - gate.LAG_S) // gate.CLOCK_S, on, off))
    assert (w["delta"] == -10).all() and lead_all(w) and not v8.leader_is_a(w["delta"]).any()


def test_a_small_gain_is_not_a_lead():
    # constant turn rate 0.05 rad/s, b copies a 6 s later: C(6 s) = 1, C(0) = cos(0.3) = 0.955, the gain 0.045 is below 0.05: side-by-side although the rule |delta| >= 6 s holds
    n = 1000
    th = 0.05 * 2.0 * np.arange(n)
    w, _ = pair_windows(th, 6)
    assert (w["delta"] == 6).all() and (w["c"] > 0.999).all() and (w["c0"] > 0.95).all()
    assert gate.is_clear(w["delta"].iloc[0], w["c"].iloc[0])
    assert not v8.lead_mask(w).any() and v8.side_mask(w).all()


def test_label_thresholds_on_rows():
    w = pd.DataFrame({"c": [0.85, 0.79, 0.85, 0.85, np.nan, 0.85, 0.9], "c0": [0.7, 0.5, 0.82, 0.7, 0.9, np.nan, 0.84], "delta": [6.0, 10.0, 8.0, 4.0, 10.0, 10.0, -12.0]})
    # row 0 lead (gain 0.15); 1 peak below 0.8; 2 gain 0.03; 3 |delta| < 6; 4 no peak; 5 no C(0); 6 lead (gain 0.06, b leads)
    assert v8.lead_mask(w).tolist() == [True, False, False, False, False, False, True]
    # side-by-side: C(0) >= 0.8 and not a lead: rows 2 (0.82), 4 (0.9, no peak), 6 is a lead
    assert v8.side_mask(w).tolist() == [False, False, True, False, True, False, False]


# --- the outcomes of a feature row -------------------------------------------------------------------------------------------------------------

def row(**kw):
    r = np.zeros(v8.NCOL)
    for k, v in kw.items():
        r[v8.v7.COL[k] if k in v8.v7.COL else {"disp": v8.C_DISP, "n_tb": v8.C_NTB, "len_s": v8.C_LEN}[k]] = v
    return r


def test_outcomes_of_a_row():
    r = row(o_glide=600, o_search=100, o_climb=300, n_glide=3, n_search=2, n_climb=4, d_search=150, n_found=1, n_failed=1, dz_climb=150, span_climb=150, dz_glide=-90, dist_glide=9000, span_glide=450,
            n_glide_geo=3, d_glide=600, disp=5000, n_tb=1, len_s=1000)
    q = v8.quantities(r[None])
    assert q["share_glide"][0] == pytest.approx(0.6) and q["share_search"][0] == pytest.approx(0.1) and q["share_climb"][0] == pytest.approx(0.3)
    assert q["rate_search"][0] == pytest.approx(2 / (1000 / 3600))
    assert q["search_found"][0] == pytest.approx(0.5) and q["mean_search"][0] == pytest.approx(75.0)
    assert q["climb_rate"][0] == pytest.approx(1.0) and q["glide_loss"][0] == pytest.approx(10.0) and q["glide_speed"][0] == pytest.approx(9000 / 450 * 3.6)
    assert q["glide_length"][0] == pytest.approx(3.0) and q["glide_duration"][0] == pytest.approx(200.0)  # 9 km and 600 s over 3 glides
    assert q["net_speed"][0] == pytest.approx(5000 / 1000 * 3.6) and q["tb_rate"][0] == pytest.approx(3.6)
    assert set(q) == set(v8.OUTCOMES)


# --- the track helpers -------------------------------------------------------------------------------------------------------------------------

def track(x_of_t, y_of_t, t):
    return t.astype(np.float32), x_of_t(t).astype(np.float32), y_of_t(t).astype(np.float32)


def test_pos_at_interpolates_and_refuses_gaps():
    t = np.r_[np.arange(0, 100, 5.0), np.arange(200, 300, 5.0)]  # a gap of 105 s between 95 and 200
    tr = track(lambda s: 10.0 * s, lambda s: 0 * s, t)
    x, y, ok = v8.pos_at(*tr, np.array([12.5, 97.0, 150.0, 250.0, 299.0, -1.0, 400.0]))
    assert ok.tolist() == [True, False, False, True, False, False, False]  # 299 is after the last sample
    assert x[0] == pytest.approx(125.0) and x[3] == pytest.approx(2500.0) and y[0] == pytest.approx(0.0)


def test_turnbacks_of_a_straight_and_an_out_and_back_track():
    t = np.arange(0, 3600, 5.0)  # 10 m/s: 36 km
    straight = track(lambda s: 10.0 * s, lambda s: 0 * s, t)
    back = track(lambda s: np.where(s < 1800, 10.0 * s, 36000.0 - 10.0 * s), lambda s: 0 * s, t)  # 18 km out, 18 km back
    assert v8.count_turnbacks(*straight, 0.0, 3600.0) == 0
    assert v8.count_turnbacks(*back, 0.0, 3600.0) == 1
    assert v8.count_turnbacks(*back, 0.0, 1000.0) == 0  # the first 1000 s are straight
    d, n, ok = v8.interval_stats(back, np.array([0.0, 900.0, 3500.0]), 1000)
    assert ok.tolist() == [True, True, False]  # the last one runs past the track
    assert d[0] == pytest.approx(10000.0) and n[0] == 0
    assert d[1] == pytest.approx(8000.0, abs=30) and n[1] == 0  # the reversal is inside but the 3 km chords do not fit in the window


# --- the contrasts on toys ---------------------------------------------------------------------------------------------------------------------

L = 1000


def feat(speed_kmh):
    """A feature row (NCOL,) of an interval with net speed `speed_kmh` and nothing else."""
    return row(disp=speed_kmh / 3.6 * L, len_s=L)


def toy_windows(follower, leader, speed, day=0):
    """Windows (pilot f follows pilot l); `speed[pilot] = (after_if_follower, before, after_if_leader)`. Returns arrays for role_swap and did."""
    n = len(follower)
    X = {k: np.zeros((n, v8.NCOL)) for k in ("fa", "fb", "la", "lb")}
    for i, (f, l) in enumerate(zip(follower, leader)):
        X["fa"][i], X["fb"][i] = feat(speed[f][0]), feat(speed[f][1])
        X["la"][i], X["lb"][i] = feat(speed[l][2]), feat(speed[l][1])
    return dict(pil_f=np.array(follower), pil_l=np.array(leader), day=np.full(n, day), cell_f=np.array(follower) - 1, cell_l=np.array(leader) - 1, X_fa=X["fa"], X_fb=X["fb"], X_la=X["la"], X_lb=X["lb"],
                ok_fa=np.ones(n, bool), ok_fb=np.ones(n, bool), ok_la=np.ones(n, bool), ok_lb=np.ones(n, bool))


def test_role_swap_on_a_toy_with_known_values():
    # pilot 1: 36 km/h as follower, 28.8 as leader; pilot 2: 32.4 as follower, 21.6 as leader. Windows: 1 follows 2 (twice), 2 follows 1 (once). Pilots 3 and 4: 3 only follows 4: no swap.
    speed = {1: (36.0, 30.0, 28.8), 2: (32.4, 25.0, 21.6), 3: (50.0, 40.0, 40.0), 4: (45.0, 40.0, 41.0)}
    s = toy_windows([1, 1, 2, 3], [2, 2, 1, 4], speed)
    delta, cell, n = v8.role_swap(s["pil_f"], s["pil_l"], s["day"], s["cell_f"], s["cell_l"], s["X_fa"], s["X_la"], s["ok_fa"], s["ok_la"])
    i = IDX["net_speed"]
    assert len(delta) == 2  # pilots 1 and 2 on day 0; the pair 3-4 has one role only
    got = dict(zip(cell.tolist(), delta[:, i].tolist()))
    assert got[0] == pytest.approx(36.0 - 28.8) and got[1] == pytest.approx(32.4 - 21.6)  # cell = pilot - 1
    assert sorted(map(tuple, n.tolist())) == [(1, 2), (2, 1)]  # windows as follower and as leader: pilot 1 follows twice, leads once; pilot 2 follows once, leads twice
    D = np.ones((3, 4))
    assert weighted_mean_of(delta, cell, D)[0, i] == pytest.approx((7.2 + 10.8) / 2)
    D2 = np.array([[1.0, 1, 1, 1], [2.0, 0, 0, 0], [0.0, 3, 0, 0]])  # the draws weight pilot 1, pilot 2 only
    assert weighted_mean_of(delta, cell, D2)[:, i] == pytest.approx([9.0, 7.2, 10.8])


def weighted_mean_of(delta, cell, D):
    return v8.weighted_mean(delta, cell, D)


def test_role_swap_does_not_mix_days_or_invalid_rows():
    speed = {1: (36.0, 30.0, 28.8), 2: (32.4, 25.0, 21.6)}
    a = toy_windows([1], [2], speed, day=0)
    b = toy_windows([2], [1], speed, day=1)  # the other role on another day: no swap
    cat = {k: np.concatenate([a[k], b[k]]) for k in a}
    delta, _, _ = v8.role_swap(cat["pil_f"], cat["pil_l"], cat["day"], cat["cell_f"], cat["cell_l"], cat["X_fa"], cat["X_la"], cat["ok_fa"], cat["ok_la"])
    assert len(delta) == 0
    cat["day"][:] = 0
    delta, _, _ = v8.role_swap(cat["pil_f"], cat["pil_l"], cat["day"], cat["cell_f"], cat["cell_l"], cat["X_fa"], cat["X_la"], cat["ok_fa"], cat["ok_la"])
    assert len(delta) == 2
    cat["ok_fa"][0] = False  # the follower of the first window did not fly to t + L: pilot 1 has no follower row, pilot 2 keeps both roles
    delta, cell, _ = v8.role_swap(cat["pil_f"], cat["pil_l"], cat["day"], cat["cell_f"], cat["cell_l"], cat["X_fa"], cat["X_la"], cat["ok_fa"], cat["ok_la"])
    assert len(delta) == 1 and cell[0] == 1


def test_did_on_a_toy_with_known_values():
    # follower: 30 before, 33.6 after (+3.6); leader: 40 before, 40 after (0). Stable skill differences cancel: DiD = +3.6
    n = 5
    ones = np.ones(n, bool)
    cell = np.array([0, 0, 1, 1, 2])
    X_fa, X_fb, X_la, X_lb = (np.tile(feat(v), (n, 1)) for v in (33.6, 30.0, 40.0, 40.0))
    D = np.ones((2, 3))
    d, fol, lead = v8.did(cell, X_fa, X_fb, X_la, X_lb, ones, D)
    i = IDX["net_speed"]
    assert d[0, i] == pytest.approx(3.6) and fol[0, i] == pytest.approx(3.6) and lead[0, i] == pytest.approx(0.0)
    bad = ones.copy()
    bad[2:] = False  # only the first two windows (cell 0)
    d, _, _ = v8.did(cell, X_fa, X_fb, X_la, X_lb, bad, D)
    assert d[0, i] == pytest.approx(3.6)
    d, _, _ = v8.did(cell, X_fa, X_fb, X_la, X_lb, np.zeros(n, bool), D)
    assert np.isnan(d).all()


def test_side_by_side_with_random_roles_is_zero_on_a_toy():
    # pilot 1 flies 40 km/h and pilot 2 30 km/h in every interval whatever the role: skill only. With random roles both contrasts are 0 for every assignment, and the draws of the bootstrap too
    rng = np.random.default_rng(0)
    n = 60
    wn = pd.DataFrame({"pil_a": np.ones(n, int), "pil_b": np.full(n, 2), "cell_a": np.zeros(n, int), "cell_b": np.ones(n, int), "day": np.arange(n) % 3})
    X = np.zeros((n, 4, v8.NCOL))
    X[:, 0], X[:, 1] = feat(40.0), feat(40.0)  # a after, before
    X[:, 2], X[:, 3] = feat(30.0), feat(30.0)  # b after, before
    ok = np.ones((n, 4), bool)
    D = np.vstack([np.ones(2), rng.integers(0, 3, size=(8, 2))]).astype(float)
    D[1:, 0] += 1  # no draw has weight zero on both cells
    rows, counts = v8.random_contrasts(wn, X, ok, D, rng, n_assign=4)
    i = IDX["net_speed"]
    for k in ("role_swap", "did", "follower_change", "leader_change"):
        assert np.nanmax(np.abs(rows[k][:, i])) < 1e-9, k
    assert counts["pilot_pair_days"] > 0 and counts["did_windows"] == n


def test_lead_toy_recovers_a_real_effect_and_the_random_roles_do_not():
    # followers gain 2 km/h after t when they follow (before the same): role swap = +2 for both pilots, DiD = +2
    n = 40
    pil_a, pil_b = np.ones(n, int), np.full(n, 2)
    a_leads = np.arange(n) % 2 == 0  # alternating roles, same day
    X = np.zeros((n, 4, v8.NCOL))
    ok = np.ones((n, 4), bool)
    for i in range(n):
        base_a, base_b = 40.0, 30.0
        X[i, 0], X[i, 1] = feat(base_a + (0.0 if a_leads[i] else 2.0)), feat(base_a)
        X[i, 2], X[i, 3] = feat(base_b + (2.0 if a_leads[i] else 0.0)), feat(base_b)
    wn = pd.DataFrame({"pil_a": pil_a, "pil_b": pil_b, "cell_a": np.zeros(n, int), "cell_b": np.ones(n, int), "day": np.zeros(n, int)})
    s = v8.side_arrays(wn, X, ok, ~a_leads)
    r, c, _ = v8.contrasts_of(s, np.ones((2, 2)))
    i = IDX["net_speed"]
    assert r["role_swap"][0, i] == pytest.approx(2.0) and r["did"][0, i] == pytest.approx(2.0) and r["follower_change"][0, i] == pytest.approx(2.0)
    assert c["pilot_pair_days"] == 2 and c["did_windows"] == n


# --- the real caches (skipped when not built) ----------------------------------------------------------------------------------------------------

def test_window_table_follows_the_rule():
    path = v8.CACHE / "windows.parquet"
    if not path.exists():
        pytest.skip("windows.parquet not built")
    w = pd.read_parquet(path)
    lead = w[w["lead"]]
    assert ((lead["c"] >= 0.8) & (lead["delta"].abs() >= 6) & (lead["c"] - lead["c0"] >= 0.05)).all()
    assert (lead["a_leads"] == (lead["delta"] > 0)).all()
    side = w[~w["lead"]]
    assert (side["c0"] >= 0.8).all() and not v8.lead_mask(side).any()
    assert not w["a_leads"][~w["lead"]].any()
    assert (w["pil_a"] != w["pil_b"]).all() and w[["cell_a", "cell_b"]].ge(0).all().all()
    cnt = json.loads((v8.CACHE / "windows_counts.json").read_text())
    assert cnt["lead"] == int(w["lead"].sum()) and cnt["side"] == int((~w["lead"]).sum()) and cnt["lead"] + cnt["side"] == len(w)
    assert sum(cnt[t]["lead"] for t in v8.TERR) == cnt["lead"]


def test_json_identities():
    path = v8.OUT if v8.OUT.exists() else v8.OUT.with_name("lead.json")
    if not path.exists():
        pytest.skip("lead.json not built")
    res = json.loads(path.read_text())
    cnt = res["counts_windows"]
    for L in v8.LS:
        for t in v8.TERR:
            cell = res["all"][t][str(L)]
            assert cell["lead"]["counts"]["windows"] == cnt[t]["lead"] and cell["side"]["counts"]["windows"] == cnt[t]["side"]
            assert cell["lead"]["counts"]["did_windows"] <= cell["lead"]["counts"]["windows"]
            for src in ("lead", "side"):
                for key in ("role_swap", "did", "follower_change", "leader_change"):
                    d = cell[src]
                    for o in (o for o in v8.OUTCOMES if o in d["did"]):  # DiD = follower change - leader change (a JSON older than the glide outcomes lacks them)
                        a, b, c = d["did"][o]["value"], d["follower_change"][o]["value"], d["leader_change"][o]["value"]
                        if np.isfinite([a, b, c]).all():
                            assert a == pytest.approx(b - c, abs=1e-9)
        sh = [res["all"][t][str(L)]["lead"]["did"]["share_glide"]["value"] + res["all"][t][str(L)]["lead"]["did"]["share_search"]["value"] + res["all"][t][str(L)]["lead"]["did"]["share_climb"]["value"] for t in v8.TERR]
        assert np.allclose(sh, 0.0, atol=1e-9)  # the three shares sum to one before and after: their contrasts sum to zero


def test_real_cell_by_plain_loops():
    """The lowland cell at L = 1000 of the JSON (role swap and DiD point estimates of net speed, turn-backs per hour and glide speed) recomputed with plain loops over the windows and the same features."""
    path = v8.OUT if v8.OUT.exists() else v8.OUT.with_name("lead.json")
    if not path.exists() or not (v8.CACHE / "win_stats_L1000.npz").exists():
        pytest.skip("lead.json or the track statistics not built")
    from analyses.motion.group import v4

    res = json.loads(path.read_text())["all"]["lowland"]["1000"]["lead"]
    w = pd.read_parquet(v8.CACHE / "windows.parquet")
    ft = v4.flight_table()
    pw, first, last = v8.phase_machinery(ft)
    X, ok = v8.window_features(w, 1000, pw, first, last)
    C = v8.v7.COL
    cols = {"net_speed": (v8.C_DISP, v8.C_LEN, 3.6), "tb_rate": (v8.C_NTB, v8.C_LEN, 3600.0), "glide_speed": (C["dist_glide"], C["span_glide"], 3.6)}
    sel = np.flatnonzero(w["lead"].to_numpy() & (w["terr"].to_numpy() == 0))
    role = {}  # (pilot, partner, day, 0 follower / 1 leader) -> sums of numerator and denominator of each outcome
    did = {k: np.zeros((4, 2)) for k in cols}  # follower after, follower before, leader after, leader before: [numerator, denominator]
    for i in sel:
        a_leads = bool(w["a_leads"].iat[i])
        fa, fb, la, lb = (2, 3, 0, 1) if a_leads else (0, 1, 2, 3)  # interval indices of the follower after / before and the leader after / before
        pf, pl = (w["pil_b"].iat[i], w["pil_a"].iat[i]) if a_leads else (w["pil_a"].iat[i], w["pil_b"].iat[i])
        day = w["day"].iat[i]
        for rk, idx in (((pf, pl, day, 0), fa), ((pl, pf, day, 1), la)):
            if ok[i, idx]:
                s = role.setdefault(rk, np.zeros(2 * len(cols)))
                for j, (num, den, _) in enumerate(cols.values()):
                    s[2 * j] += X[i, idx, num]
                    s[2 * j + 1] += X[i, idx, den]
        if ok[i, [0, 1, 2, 3]].all():
            for k, (num, den, _) in cols.items():
                for m, idx in enumerate((fa, fb, la, lb)):
                    did[k][m] += [X[i, idx, num], X[i, idx, den]]
    for j, (k, (num, den, f)) in enumerate(cols.items()):
        deltas = []
        for (p, q, d, r), s in role.items():
            if r == 0 and (p, q, d, 1) in role:
                o = role[(p, q, d, 1)]
                with np.errstate(divide="ignore", invalid="ignore"):
                    deltas.append(f * s[2 * j] / s[2 * j + 1] - f * o[2 * j] / o[2 * j + 1])
        deltas = np.array(deltas)
        assert res["role_swap"][k]["value"] == pytest.approx(np.mean(deltas[np.isfinite(deltas)]), rel=1e-9, abs=1e-12), k  # an element without the outcome in a role is left out
        r_ = f * did[k][:, 0] / did[k][:, 1]
        assert res["did"][k]["value"] == pytest.approx((r_[0] - r_[1]) - (r_[2] - r_[3]), rel=1e-9, abs=1e-12), k
    assert res["counts"]["pilot_pair_days"] == sum(1 for (p, q, d, r) in role if r == 0 and (p, q, d, 1) in role)
