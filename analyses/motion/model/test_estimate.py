"""Tests of the estimator adapter (estimate.py) on tracks whose answer is known."""

import numpy as np

from analyses.motion.model import estimate as es


def straight(n=8000, v=10.0, ang=0.3):
    t = np.arange(n + 1)
    return v * t * np.cos(ang), v * t * np.sin(ang), np.ones(n + 1, bool), n


def out_and_back(leg_s=3000, v=10.0):
    t = np.arange(2 * leg_s + 1)
    x = np.where(t <= leg_s, v * t, v * (2 * leg_s - t))
    return x.astype(float), np.zeros(len(t)), np.ones(len(t), bool), 2 * leg_s


def test_straight_flight_is_open_and_reaches():
    x, y, g, n = straight()
    st = es.flight_stats(x, y, g, n, 300.0)
    assert st["cls"] == 0 and st["rho"] > 0.99
    assert st["n_after"] == 0
    assert abs(st["L_after"] - (10.0 * n - 3000.0)) < 600  # route after the departure at t = 300 s (3 km)
    assert st["reach50"] is True
    assert st["V"] is not None and st["alpha"] is not None


def test_out_and_back_is_returned_with_one_turnback():
    x, y, g, n = out_and_back()
    st = es.flight_stats(x, y, g, n, 300.0, comeback=True, rng=np.random.default_rng(0))
    assert st["cls"] == 2 and st["rho"] < 0.05
    assert st["n_after"] == 1
    assert st["reach50"] is False  # 30 km out only
    rows = st["comeback"]
    data = [r for r in rows if r[0] == 0]
    assert len(data) == 1 and data[0][1] is True  # the turn-back ends at the take-off: outcome return
    assert data[0][2] > 0.9  # the way back retraces the way out (idx1)


def test_alpha_of_straight_flights_is_one():
    acc = es.Acc()
    for a in np.linspace(0, 6, 150):
        x, y, g, n = straight(n=14000, ang=a)
        acc.add_flight(0, es.flight_stats(x, y, g, n, 300.0), 0, True)
    acc.close()
    lags, al = es.alpha_series(acc.M, acc.F, [es.cell(0, 0)])
    j = int(np.searchsorted(lags, 9350))
    assert abs(al["flight"][j] - 1.0) < 0.02 and abs(al["route"][j] - 1.0) < 0.02


def test_acc_batches_add():
    tracks = [straight(ang=a) for a in np.linspace(0, 6, 40)] + [out_and_back(2000 + 100 * k) for k in range(10)]
    stats = [es.flight_stats(x, y, g, n, 300.0, comeback=True, rng=np.random.default_rng(i)) for i, (x, y, g, n) in enumerate(tracks)]
    one, a, b = es.Acc(), es.Acc(), es.Acc()
    for i, st in enumerate(stats):
        for acc in (one, a if i < 25 else b):
            acc.add_flight(1, st, 0, True)
    for acc in (one, a, b):
        acc.close()
    a.merge(b)
    for k in ("V", "M", "F", "cnt", "rate", "wind", "reach", "back"):
        assert np.allclose(getattr(one, k), getattr(a, k)), k


def test_rate_and_share_counts():
    acc = es.Acc()
    x, y, g, n = out_and_back()
    acc.add_flight(2, es.flight_stats(x, y, g, n, 300.0), 1, True)
    x, y, g, n = straight()
    acc.add_flight(2, es.flight_stats(x, y, g, n, 300.0), 1, False)
    assert acc.cnt[es.cell(2, 2)] == 1 and acc.cnt[es.cell(2, 0)] == 1
    assert acc.rate[es.cell(2, 2), 1] == 1  # one turn-back after the departure
    assert acc.reach[es.cell(2, 0)].tolist() == [1, 1]
    assert acc.wind[2, 0, 1, 0] == 0 and acc.wind[2, 2, 1, 0] == 1  # wind cell: 40-80 km after departure and an own wind (the out-and-back has 57 km, the straight flight 100 km and no own wind)
    assert acc.wind[2, 2, 1, 1] == 1
