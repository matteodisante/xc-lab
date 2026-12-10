"""Tests of the ladder bookkeeping: rung flags, subsample, the targets table and the metric names."""

import numpy as np

from analyses.motion.model import estimate as es
from analyses.motion.model import ladder as ld
from analyses.motion.model import numbers as nb
from analyses.motion.model import simulate as sm


def test_rung_flags():
    f = {k: v[1] for k, v in ld.RUNGS.items()}
    assert not f["M0"].any() and f["M1"].tolist() == [1, 0, 0, 0, 0, 0]
    assert f["M2"][sm.REV] and not f["M2"][sm.PAIRED] and f["M2p"][sm.PAIRED] and not f["M2p"][sm.WIND]
    assert f["M5"].all() and f["M4"][sm.HOME] and not f["M4"][sm.CLOCK] and f["M3"][sm.WIND] and not f["M3"][sm.HOME]
    for k, off in (("loo_bend", sm.BEND), ("loo_rev", sm.REV), ("loo_wind", sm.WIND), ("loo_home", sm.HOME)):
        assert not f[k][off] and f[k][sm.CLOCK]
    assert ld.RUNGS["M5P"][2] == "P" and len({v[0] for v in ld.RUNGS.values()}) == len(ld.RUNGS)


def test_subsample_is_stratified():
    ti = np.repeat([0, 1, 2], [3000, 900, 600])
    pop = {"ti": ti}
    idx = ld.subsample(pop, 1 / 3)
    assert np.bincount(ti[idx]).tolist() == [1000, 300, 200]
    assert (np.diff(idx) > 0).all() and (ld.subsample(pop, 1 / 3) == idx).all()


def test_table_pass_rule():
    M = nb.macros()
    v, lo, hi = nb.band("RateTbOpenLM")
    m = {"RateTbOpenLM": v, "RateTbOpenLL": hi * 10, "ShareRetLM": M["ShareRetLM"] + 4.0, "ShareBtwLM": M["ShareBtwLM"] + 6.0}
    t = ld.table(m)
    assert t["RateTbOpenLM"]["pass"] and not t["RateTbOpenLL"]["pass"]
    assert t["ShareRetLM"]["pass"] and not t["ShareBtwLM"]["pass"]  # no band: +-5 points
    assert t["RateTbOpenLM"]["lo"] == lo and t["RateTbOpenLM"]["hi"] == hi
    assert set(x["target"] for x in t.values()) <= {f"T{i}" for i in range(1, 15)}


def test_alpha_floor_band():
    M = nb.macros()
    v = M["AlphaOpenNineThreeFiveZeroLL"]  # band 0.977-0.984: narrower than the 0.01 floor
    t = ld.table({"AlphaOpenNineThreeFiveZeroLL": v + 0.009})
    assert t["AlphaOpenNineThreeFiveZeroLL"]["pass"]
    t = ld.table({"AlphaOpenNineThreeFiveZeroLL": v + 0.02})
    assert not t["AlphaOpenNineThreeFiveZeroLL"]["pass"]


def test_metrics_names_on_simulated_flights():
    P = np.zeros(16)
    P[sm.V_F], P[sm.V_S], P[sm.F_M], P[sm.T_F], P[sm.T_S], P[sm.VBAR] = 10.0, 1.8, 0.75, 600.0, 200.0, 7.7
    P[sm.KAPPA], P[sm.ELL_D], P[sm.ELL_PHI], P[sm.EPS] = 10.0, 3000.0, 5e4, 0.3
    P[sm.X_END], P[sm.S_END], P[sm.TAIL_P], P[sm.T_H] = 100e3, 0.3, 30e3, -1.0
    legx, legS = np.array([0, 2e3, 10e3, 30e3, 100e3]), np.array([1, 0.9, 0.7, 0.5, 0.3])
    I = {c: {"P": P, "legx": legx, "legS": legS, "q_T": 0.3, "eta_q": np.linspace(0.3, 0.9, 101)} for c in es.TERR}
    n = 60
    pop = {"fid": np.arange(n), "ti": np.arange(n) % 3, "T": np.full(n, 3 * 3600.0), "t_dep": np.full(n, 400.0), "wcls": np.full(n, 1), "own": np.ones(n, bool),
           "wind": [(np.zeros(4), np.zeros(4), 0, 0.0, 0.0, 0.0)] * n}
    ld.G.update(pop=pop, inputs={"E": I}, comeback=True)
    acc = ld.work(("M4", np.arange(n), "E"))
    assert acc.cnt.sum() == n
    m = ld.metrics(acc)
    for prefix, _ in ld.TARGETS:
        if prefix in ("WindRetGroundCalm", "WindRetGroundFour", "EndlessRStarKmRet", "CMinRet", "CMinOpen", "CAllOpenTenKm", "PZeroOpenTenKm"):  # the groups of 20 flights are too small for the curves
            continue
        assert any(k.startswith(prefix) for k in m), prefix
    assert abs(sum(m[f"ShareRet{c}"] + m[f"ShareBtw{c}"] for c in ("LL",)) - m["ShareRetLL"] - m["ShareBtwLL"]) < 1e-9
