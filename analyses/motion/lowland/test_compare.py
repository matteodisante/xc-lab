"""Tests of the pure functions of compare.py that the report numbers rest on."""

import numpy as np

from analyses.motion.lowland import compare


def decomposition(t, y):
    return {"chain": {"lags": list(t), "alpha": {"route_clock": {"value": list(y), "band": [list(y), list(y)]}}}}


def asymptotic(lags, power, exp):
    forms = {"power": {"alpha": {"value": list(power)}}, "exp": {"alpha": {"value": list(exp)}}}
    return {"semi": {"lags": list(lags), "variants": {"positive": {"forms": forms}}}}


def test_model_error_is_relative_to_the_data_on_the_data_lags():
    t = np.array([10.0, 100.0, 1000.0])
    data = np.array([1.0, 0.9, 0.8])
    lags = np.array([10.0, 100.0, 1000.0, 1e4])
    d, a = decomposition(t, data), asymptotic(lags, [1.0, 0.9, 0.84, 0.5], [1.0, 0.99, 0.8, 0.1])
    p, e = compare.model_error(d, a, "power"), compare.model_error(d, a, "exp")
    assert np.isclose(p["max_abs"], 0.05) and p["lag"] == 1000.0  # (0.84 - 0.8) / 0.8
    assert np.isclose(e["max_abs"], 0.1) and e["lag"] == 100.0  # (0.99 - 0.9) / 0.9


def test_at_lag_value_takes_the_closest_lag_and_refuses_a_far_one():
    lags, y = [100, 320, 1000], [0.9, 0.8, 0.7]
    assert compare.at_lag_value(lags, y, 300.0) == {"lag": 320.0, "value": 0.8}
    assert compare.at_lag_value(lags, y, 5000.0) is None


def test_clock_numbers_use_the_relative_gap_and_the_minimum():
    d = {"chain": {"lags": [10, 20, 30]}, "clock": {"h": {"value": [0.99, 0.95, 0.97]}, "product": {"value": [0.9, 0.8, 0.7]},
                                                     "route_clock": {"value": [0.9, 0.8, 0.5]}}}
    c = compare.clock_numbers(d)
    assert np.isclose(c["prod_err_max"], 0.4) and c["clock_min"] == {"lag": 20.0, "value": 0.95}


def test_split_numbers_quote_the_terms_at_the_nearest_lag():
    d = {"chain": {"lags": [100, 1000, 9350]},
         "terms": {k: {"value": [v, 2 * v, 3 * v], "band": [[0] * 3, [1] * 3]} for k, v in (("flight", 0.1), ("topology", 0.05), ("dynamics", 0.02))}}
    s = compare.split_numbers(d)
    assert s["1000"]["topology"] == {"lag": 1000.0, "value": 0.1} and s["10000"]["dynamics"] == {"lag": 9350.0, "value": 0.06}
