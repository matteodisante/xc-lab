"""Tests of the pure functions of label_check.py on hand-made tracks (1 s grid)."""

import numpy as np
import pandas as pd

from analyses.motion.lowland import label_check as lc


def circles(n, radius=40.0, period=25.0, centre=(0.0, 0.0)):
    a = 2 * np.pi * np.arange(n) / period
    return np.column_stack([centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a)])


def line(n, speed=10.0, start=(0.0, 0.0), angle=0.0):
    t = np.arange(n)[:, None]
    return np.array(start) + speed * t * np.array([np.cos(angle), np.sin(angle)])


def zigzag(n, leg=120, speed=10.0):
    sign = np.where((np.arange(n) // leg) % 2 == 0, 1.0, -1.0)
    x = np.cumsum(speed * sign)
    return np.column_stack([x, np.zeros(n)])


def test_site_of():
    assert lc.site_of("Déco de St Marc d'Ouilly") == "St Marc d'Ouilly"
    assert lc.site_of("Létanne ") == "Létanne"
    assert lc.site_of("Otan (Octeville Le Havre)") == "Otan / Octeville"
    assert lc.site_of("largage treuil Jarzay") == "winch"
    assert lc.site_of("Le Grand Moiré 79") == "winch"
    assert lc.site_of("Annecy") == ""


def test_headings():
    h = lc.headings(line(60, angle=np.pi / 2))
    assert np.allclose(h, np.pi / 2)
    assert np.isnan(lc.headings(np.zeros((30, 2)))).all()


def test_turns_in_climb():
    n = 250  # ten circles
    pos = circles(n)
    r = lc.piece_stats(pos, np.full(n, 2), pos[0])
    assert 8 <= r["turns_climb"] <= 10 and r["turns_other"] == 0
    r = lc.piece_stats(pos, np.full(n, 0), pos[0])
    assert r["turns_climb"] == 0 and 8 <= r["turns_other"] <= 10


def test_no_reversal_on_a_straight_glide():
    pos = line(600)
    r = lc.piece_stats(pos, np.zeros(600, int), pos[0])
    assert r["rev"].sum() == 0


def test_reversals_of_a_ridge_zigzag():
    n = 1200  # legs of 120 s, ten legs, nine turn-backs
    pos = zigzag(n)
    r = lc.piece_stats(pos, np.zeros(n, int), pos[0])
    assert 8 <= r["rev"].sum() <= 9 * 3  # each turn-back is one event or a short run of them merged
    r = lc.piece_stats(pos, np.full(n, 2), pos[0])  # inside a climb nothing counts
    assert r["rev"].sum() == 0


def test_near_far_seconds_and_local_time():
    pos = line(1000, speed=10.0)  # 3 km after 300 s
    st = np.zeros(1000, int)
    st[:100] = 2
    r = lc.piece_stats(pos, st, pos[0])
    assert r["sec"][2, 0] == 100 and r["sec"][2, 1] == 0
    assert r["sec"][0, 0] == 200 and r["sec"][0, 1] == 700
    assert r["local_s"] == 300 and r["exited"]
    r2 = lc.piece_stats(pos, st, pos[0], exited=True)
    assert r2["local_s"] == 0


def test_never_leaving_is_all_local():
    pos = circles(400)
    r = lc.piece_stats(pos, np.ones(400, int), pos[0])
    assert r["local_s"] == 400 and not r["exited"] and r["sec"][:, 1].sum() == 0


def test_unlabelled_seconds_are_not_counted():
    pos = line(200)
    st = np.zeros(200, int)
    st[50:80] = -1
    r = lc.piece_stats(pos, st, pos[0])
    assert r["sec"].sum() == 170


def test_derived_and_summary():
    f = pd.DataFrame(dict(group=["coast"] * 2, flight_id=[1, 2], local_s=[600, 0], turns_climb=[10, 0], turns_other=[0, 0],
                          rev_near=[2, 0], rev_far=[0, 0], nc_near_s=[600, 100], nc_far_s=[0, 1000], unlabelled_s=[0, 0],
                          glide_near_s=[500, 10], search_near_s=[50, 10], climb_near_s=[50, 80],
                          glide_far_s=[0, 800], search_far_s=[0, 100], climb_far_s=[0, 100]))
    d = lc.derived(f)
    assert d.loc[0, "local_share"] == 1.0 and d.loc[1, "local_share"] == 0.0
    assert np.isclose(d.loc[0, "glide_near_share"], 500 / 600) and np.isnan(d.loc[0, "glide_far_share"])
    assert np.isclose(d.loc[0, "rev_per_h"], 2 / (600 / 3600))
    assert np.isnan(d.loc[1, "turns_per_min_climb"])  # 180 s of climb: below MIN_CLASS_S
    s = lc.summarise(d)
    assert s["coast"]["flights"] == 2 and np.isclose(sum(s["coast"]["pooled_share"]["near"].values()), 1, atol=1e-3)


def test_draw_sample_is_fixed_and_disjoint():
    n = 3000
    rng = np.random.default_rng(0)
    df = pd.DataFrame(dict(flight_id=np.arange(n), takeoff=rng.choice(["Annecy", "Douelle", "Otan", "Jarzay", "x"], n),
                           dept=rng.choice(["05", "46", "76", "86"], n), alps=rng.random(n)))
    df["label"] = rng.choice(["plain/a", "coast/coast", "hill/b", "none"], n)
    a, b = lc.draw_sample(df), lc.draw_sample(df)
    assert (a["flight_id"].to_numpy() == b["flight_id"].to_numpy()).all()
    assert a["flight_id"].is_unique
    assert (a.groupby("group").size() <= 300).all()
    assert (a.loc[a["group"] == "Douelle", "label"].str.startswith("plain")).all()
