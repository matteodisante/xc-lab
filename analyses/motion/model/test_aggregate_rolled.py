import json
from pathlib import Path

import numpy as np
import pytest

from analyses.motion.model import aggregate_rolled, model_macros, model_results as res

JSON = res.OUT / "rolled_clock.json"
MACROS = model_macros.GENERATED / "model_macros.tex"
needs = pytest.mark.skipif(not (JSON.exists() and MACROS.exists() and res.DECOMPOSITION.exists()), reason="rolled_clock.json or the macros are missing")


def test_load_pair_stacks_five_objects(tmp_path):
    n_obj, n_lag = 5, 3
    main = dict(flight_id=np.array([1, 2, 3]), piece=np.array([0, 0, 0]), T=np.array([100.0, 200.0, 50.0]), n=np.array([[5, 4, 3]] * 3),
                n_glides=np.array([1, 1, 0]), sum2=np.arange(3 * n_obj * n_lag, dtype=float).reshape(3, n_obj, n_lag))
    rolled = dict(flight_id=np.array([1, 2]), piece=np.array([0, 0]), T=np.array([100.0, 200.0]), n=np.array([[5, 4, 3]] * 2), sum2=-np.ones((2, 2, n_lag)))
    np.savez(tmp_path / "a.npz", **main)
    np.savez(tmp_path / "b.npz", **rolled)
    z = aggregate_rolled.load_pair((tmp_path / "a.npz", tmp_path / "b.npz"))
    assert z["sum2"].shape == (2, 5, n_lag)
    idx = [aggregate_rolled.aggregate.INDEX[k] for k in aggregate_rolled.MAIN]
    assert (z["sum2"][:, :3] == main["sum2"][:2][:, idx]).all() and (z["sum2"][:, 3:] == -1).all()


@needs
def test_the_curves_agree_with_the_decomposition_and_the_clock_is_kept():
    q, d = json.loads(JSON.read_text()), json.loads(res.DECOMPOSITION.read_text())
    assert q["lags"] == d["chain"]["lags"]
    for k in aggregate_rolled.MAIN:
        assert np.allclose(q["alpha"][k]["value"], d["chain"]["alpha"][k]["value"], atol=1e-9, rtol=0)
    a = {k: np.array(q["alpha"][k]["value"]) for k in aggregate_rolled.OBJECTS}
    assert np.allclose(q["rolled_gap"]["value"], (a["rolled_route_clock"] - a["route_clock"]) / a["route_clock"])
    assert np.allclose(q["product_rolled"]["value"], (a["route"] * a["rolled_clock"] - a["rolled_route_clock"]) / a["rolled_route_clock"])
    assert np.allclose(q["product_own"]["value"], (a["route"] * a["clock"] - a["route_clock"]) / a["route_clock"])
    lags = np.array(q["lags"])
    assert np.abs(np.array(q["clock_gap"]["value"])[lags <= 5000]).max() < 0.01  # a roll keeps the clock; only near the length of the pieces does the cut show
    assert 0.45 < q["offsets"]["mean_share"] < 0.55  # the offsets are uniform in [0, T)


@needs
def test_macros_equal_the_json():
    q, d = json.loads(JSON.read_text()), json.loads(res.DECOMPOSITION.read_text())
    lags = np.array(q["lags"])
    text = MACROS.read_text()
    got = lambda name: text.split("\\newcommand{\\mo" + name + "}{")[1].split("}\n")[0].replace("$-$", "-").replace("\\%", "")
    cl = d["clock"]
    j = int(np.argmax(np.abs(np.array(cl["product_minus_route_clock"]["value"]) / np.array(cl["route_clock"]["value"]))))
    assert j == list(lags).index(1230)  # the lag the note calls the peak of the factorization gap
    assert float(got("RollGapPeak")) == pytest.approx(100 * q["rolled_gap"]["value"][j], abs=0.05)
    assert float(got("RollGapPeakLo")) == pytest.approx(100 * q["rolled_gap"]["band"][0][j], abs=0.05)
    assert float(got("RollGapPeakHi")) == pytest.approx(100 * q["rolled_gap"]["band"][1][j], abs=0.05)
    clock_gap = np.abs(q["clock_gap"]["value"])
    n = int(np.flatnonzero(clock_gap > 0.01)[0]) if (clock_gap > 0.01).any() else len(lags)  # lags where the roll is faithful
    assert int(got("RollValidLag").replace("\\,", "")) == lags[n - 1]
    prod = np.abs(q["product_rolled"]["value"])[:n]
    k = int(prod.argmax())
    assert float(got("RollProductMax")) == pytest.approx(100 * prod[k], abs=0.05)
    assert int(got("RollProductMaxLag").replace("\\,", "")) == lags[k]
    assert float(got("RollShortMax")) == pytest.approx(100 * np.abs(np.array(q["rolled_gap"]["value"])[lags <= 300]).max(), abs=0.05)
    assert float(got("RollClockDiffMax")) == pytest.approx(100 * clock_gap[:n].max(), abs=0.005)
