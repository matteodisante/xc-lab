"""The F3 and F4 criteria of compare_ladder.py on synthetic inputs (no data needed)."""

import numpy as np

from analyses.motion.unified import compare_ladder as cl


def _classes(lobe):
    return {"40-80": {"C_data": [0.5, 0.3, 0.1]}, "80-160": {"C_data": [0.4, 0.1, lobe]}}


def _r(lobe):
    return {"C_cohort": {"40-80": {"C": [0.5, 0.3, 0.1]}, "80-160": {"C": [0.4, 0.1, lobe]}}}


def test_f4_lobe_value_not_sign():
    # same sign, value off by 0.11: fails (the old sign rule passed it)
    out = cl.f_cohort(_r(-0.009), _classes(-0.12))
    assert out["lobe_model"] and out["lobe_data"]
    assert not out["pass"]
    assert np.isclose(out["lobe_dev"], 0.111)
    # value within 0.05: passes
    assert cl.f_cohort(_r(-0.09), _classes(-0.12))["pass"]


def test_f3_below_half_flags(monkeypatch):
    lags = np.array([3600, 7200, 14400])
    monkeypatch.setattr(cl, "model_alpha", lambda r, data: (lags, np.array([0.97, 0.96, 0.96])))
    monkeypatch.setattr(cl, "data_alpha", lambda data, lg: (np.array([0.96, 0.96, 0.95]), np.full(len(lg), 0.02)))
    out = cl.f_alpha({}, {}, 3600, 1e9)
    assert not out["model_below_half"] and not out["data_below_half"] and out["agree_below_half"]
    monkeypatch.setattr(cl, "model_alpha", lambda r, data: (lags, np.array([0.70, 0.66, 0.64])))
    monkeypatch.setattr(cl, "data_alpha", lambda data, lg: (np.array([0.60, 0.50, 0.45]), np.full(len(lg), 0.1)))
    out = cl.f_alpha({}, {}, 3600, 1e9)
    assert out["data_below_half"] and not out["model_below_half"] and not out["agree_below_half"]
