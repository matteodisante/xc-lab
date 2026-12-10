"""Tests of deciding_wind_calibration: estimator on synthetic glides, speed-to-fly, and (when the run exists) the JSON."""
import json

import numpy as np
import pytest

from analyses.motion import freeze as fz
from analyses.motion.paper import deciding_wind_calibration as dw


def synthetic(scale, f=0.0, n=4000, seed=1):
    """Blocks of airspeed 10 m/s (minus f * headwind) in a true wind; the estimate W_hat is the true wind divided by `scale` (scale 1.2: the true wind is 1.2 times the estimate)."""
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0, 2 * np.pi, n)
    W = rng.uniform(3, 6, n)[:, None] * np.c_[np.cos(rng.uniform(0, 2 * np.pi, n)), np.sin(rng.uniform(0, 2 * np.pi, n))]
    wn = np.hypot(*W.T)
    e = np.c_[np.cos(ang), np.sin(ang)]
    cos_w = (e * W).sum(1) / wn  # along the wind (positive downwind)
    va = 10.0 + f * (-cos_w) * wn  # faster into the wind
    vg = va[:, None] * e + W
    return vg, W / scale


def test_estimator_recovers_scale():
    for scale in (0.8, 1.0, 1.2):
        S, _ = dw.block_stats(*synthetic(scale))
        k = dw.estimates(S)
        assert abs(k["k_star"] - scale) < 0.02 and abs(k["k_star_updown"] - scale) < 0.03, (scale, k)
    S, _ = dw.block_stats(*synthetic(1.0))
    assert abs(dw.estimates(S)["up_minus_down_at_1"]) < 0.1


def test_speed_to_fly_shifts_root_by_minus_f():
    S, _ = dw.block_stats(*synthetic(1.0, f=0.2))
    e = dw.estimates(S)
    assert e["slope_at_1"] < 0 and 0.75 < e["k_star"] < 0.85 and e["up_minus_down_at_1"] > 0.5


def test_root_extrapolates_and_flags():
    k, flag = dw.root(np.linspace(1, 3, len(dw.KS)))
    assert flag and k < dw.KS[0]
    k, flag = dw.root(1.0 - dw.KS)
    assert not flag and abs(k - 1.0) < 1e-9


def test_glide_blocks_on_a_straight_glide():
    t = np.arange(0, 100.0)
    v = np.array([6.0, 8.0])  # ground velocity
    pos = np.outer(t, v)
    vg, wh = dw.glide_blocks([(t, pos, np.zeros(len(t), int))], {0: (1.0, 2.0)})
    assert len(vg) == 4 and np.allclose(vg, v) and np.allclose(wh, (1.0, 2.0))
    vg, _ = dw.glide_blocks([(t, pos, np.ones(len(t), int))], {0: (1.0, 2.0)})
    assert len(vg) == 0  # not glide
    vg, _ = dw.glide_blocks([(t, pos, np.zeros(len(t), int))], {})
    assert len(vg) == 0  # no own wind estimate


def test_speed_to_fly_f_is_a_fraction():
    r = dw.speed_to_fly_f()
    assert 0.05 < r["f"] < 0.8 and 8 < r["v_opt0"] < 15
    assert all(0 < v < 1 for v in r["f_by_headwind"].values())


def test_json_if_present():
    p = fz.PAPER_OUT / "freeze" / "deciding_wind_calibration.json"
    if not p.exists():
        pytest.skip("run the analysis stage first")
    j = json.loads(p.read_text())
    c = j["cells"]["A_open_40-80km"]["pooled"]["all"]
    assert c["flights"] > 1000 and c["k_star"]["band"][0] <= c["k_star"]["value"] <= c["k_star"]["band"][1]
    assert 0.4 < c["k_star"]["value"] < 1.6


def test_rate_at_interpolates_and_extrapolates():
    r = {0.8: 1.0, 1.0: 2.0, 1.2: 4.0}
    assert abs(dw.rate_at(r, 1.0) - 2.0) < 1e-9 and abs(dw.rate_at(r, 0.9) - 2 ** 0.5) < 1e-9
    assert abs(dw.rate_at(r, 1.3) - 4 * 2 ** 0.5) < 1e-9  # log-linear extrapolation


def test_cache_bins_agree_with_sums():
    if not dw.CACHE.exists() or not list(dw.CACHE.glob("chunk_*.parquet")):
        pytest.skip("no cache")
    c = dw.read_cache().head(200)
    i = int(np.argmin(np.abs(dw.KS - 1.0)))
    n1 = c[f"s0_{i}" if False else f"s{0}_{i}"].to_numpy()
    assert np.allclose(c[[f"bn{j}" for j in range(6)]].sum(axis=1).to_numpy(), n1)
    # up / down counts never exceed the blocks
    assert (c[f"s5_{i}"] + c[f"s7_{i}"] <= c[f"s0_{i}"] + 1e-9).all()


def test_json_numbers_consistent():
    p = fz.PAPER_OUT / "freeze" / "deciding_wind_calibration.json"
    if not p.exists():
        pytest.skip("run the analysis stage first")
    j = json.loads(p.read_text())
    for sname, d in j["cells"].items():
        for tn, d2 in d.items():
            for cn, c in d2.items():
                lo, hi = c["k_star"]["band"]
                assert lo <= c["k_star"]["value"] <= hi, (sname, tn, cn)
                assert c["blocks"] > 1000 and 0.4 < c["k_star"]["value"] < 1.6
                assert np.sign(c["slope_at_1"]["value"]) == np.sign(c["k_star"]["value"] - 1) or abs(c["k_star"]["value"] - 1) < 0.02
    r = j["turnback_ratio_at_calibrated_scale"]
    w = json.loads((fz.PAPER_OUT / "freeze" / "deciding_wind_scale.json").read_text())["summary"]
    assert abs(r["HM/LL"]["scale_1_everywhere"] - w["x1"]["HM/LL_covered"]["value"]) < 1e-9
    assert j["params"]["n_boot"] == 1000
