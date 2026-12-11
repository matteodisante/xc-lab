"""Tests of the step 1b estimators (inputs.py): kappa inversion, G(u) fit on a simulated walk, reset cosine on a synthetic stop, relaxation helpers, axis correlation, JSON keys."""

import json
from pathlib import Path

import numpy as np
import pytest

from analyses.motion.model.v2.heading import heading as hd
from analyses.motion.model.v2.heading import inputs as ip

OUT = Path(ip.__file__).parent / "out" / "step1b"


class ConstField:
    def __init__(self, phi=0.3, c=0.7):
        self.phi, self.c = phi, c

    def at(self, x, y):
        x = np.asarray(x, float)
        return np.full(x.shape, self.phi), np.full(x.shape, self.c)


def test_kappa_inversion_round_trip_and_limits():
    for k in (0.05, 0.5, 1.0, 5.0, 50.0):
        assert ip.kappa_from_order(ip.vm(k)) == pytest.approx(k, rel=1e-6)
    assert ip.kappa_from_order(0.0) == 0.0 and ip.kappa_from_order(-0.1) == 0.0
    assert np.isnan(ip.kappa_from_order(1.0)) and np.isnan(ip.kappa_from_order(np.nan))
    assert ip.vm(0.0) == 0.0


def walk_route(D, sigma_eta, n_steps=120, seed=0):
    """Coarse route of 500 m steps whose headings are a random walk (heading diffusion D per km) plus white wiggle sigma_eta."""
    rng = np.random.default_rng(seed)
    th = np.cumsum(np.sqrt(2 * D * 0.5) * rng.normal(size=n_steps)) + rng.uniform(0, 2 * np.pi)
    obs = th + sigma_eta * rng.normal(size=n_steps)
    x = np.r_[0, np.cumsum(500 * np.cos(obs))]
    y = np.r_[0, np.cumsum(500 * np.sin(obs))]
    s = np.arange(n_steps + 1) * 500.0
    return s, x, y, s / 10.0


def test_G_fit_recovers_D_and_wiggle_on_a_simulated_walk():
    D, sg = 0.03, 0.1
    V = np.zeros(ip.NFEAT)
    for i in range(400):
        s, x, y, t = walk_route(D, sg, seed=i)
        V += ip.part_inputs(s, x, y, t, np.zeros(0), (x[0], y[0]), (np.array([-1.0]), np.array([1e9])), None, ConstField(), np.random.default_rng(i), 1)
    G, S = ip.get(V, "G"), ip.get(V, "Gsep")
    Gm = G[:, 4, 0] / G[:, 4, 1]
    u = S[:, 0] / S[:, 1] / 1e3
    assert u[0] == pytest.approx(0.5, abs=0.01)
    Dh, s2, rms = ip.fit_G(u, Gm)
    assert Dh == pytest.approx(D, rel=0.15)
    assert s2 == pytest.approx(sg ** 2, rel=0.3)
    assert rms < 0.005


def test_pair_mask_needs_every_step_between():
    v = np.array([1, 1, 0, 1, 1, 1], bool)
    assert ip.pair_mask(v, 2).tolist() == [False, False, False, True]
    assert ip.pair_mask(v, 1).tolist() == [True, False, False, True, True]


def stop_flight(heading_after_deg):
    """Glide A east 3 km (0-300 s), a climb of 100 s with 112 m of drift, glide B in the direction heading_after 3 km (400-700 s)."""
    h = np.radians(heading_after_deg)
    px, py, pt = [0.0], [0.0], [0.0]
    for k in range(1, 7):
        px.append(500.0 * k), py.append(0.0), pt.append(50.0 * k)
    px.append(3100.0), py.append(50.0), pt.append(400.0)
    for k in range(1, 7):
        px.append(3100.0 + 500.0 * k * np.cos(h)), py.append(50.0 + 500.0 * k * np.sin(h)), pt.append(400.0 + 50.0 * k)
    x, y, t = np.array(px), np.array(py), np.array(pt)
    cs = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    ph = {"k": np.array([0, 1, 0], np.int8), "p": np.zeros(3, np.int32), "a": np.array([0.0, 300.0, 400.0]), "b": np.array([300.0, 400.0, 700.0])}
    return ph, t, cs, x, y


@pytest.mark.parametrize("after,cos", [(0.0, 1.0), (90.0, 0.0), (180.0, -1.0)])
def test_reset_cosine_across_a_climb(after, cos):
    ph, t, cs, x, y = stop_flight(after)
    v = ip.stops_vector(ph, t, cs, x, y)
    st = ip.get(v, "stops", ip.LAY_S)
    c, n, d = st[0, 0]  # climb, < 2 min
    assert n == 1 and c == pytest.approx(cos, abs=0.05) and d == pytest.approx(np.hypot(100, 50), abs=2)
    assert st[1].sum() == 0 and st[0, 1:].sum() == 0  # nothing for searches or the other duration bins
    ref = ip.get(v, "ref", ip.LAY_S)
    assert ref[1, 1] > 0 and ref[1, 0] / ref[1, 1] == pytest.approx(1.0)  # chords of one straight glide at 1 km: cosine 1


def test_search_is_counted_apart_and_a_short_glide_gives_no_stop():
    ph, t, cs, x, y = stop_flight(0.0)
    ph["k"][1] = 2
    st = ip.get(ip.stops_vector(ph, t, cs, x, y), "stops", ip.LAY_S)
    assert st[1, 0, 1] == 1 and st[0].sum() == 0
    ph["a"][0] = 150.0  # the glide before is 1.5 km: still >= 500 m
    assert ip.get(ip.stops_vector(ph, t, cs, x, y), "stops", ip.LAY_S)[1, 0, 1] == 1
    ph["a"][0] = 280.0  # 200 m: not a glide of 500 m
    assert ip.get(ip.stops_vector(ph, t, cs, x, y), "stops", ip.LAY_S).sum() == 0


def test_efold_and_crossing_on_an_exponential():
    u = np.array([0.5, 1, 1.5, 2, 3, 4, 6, 8, 10.0])
    R = np.exp(-(u - 0.5) / 4.0)
    assert ip.efold(u, R) == pytest.approx(4.0, rel=1e-6)
    assert ip.crossing(u, np.exp(-u / 4.0))[0] == pytest.approx(4.0, rel=0.1)
    assert np.isnan(ip.crossing(u, np.ones(9))[0])


def test_axis_correlation_is_one_for_a_constant_axis_and_null_alike():
    x = np.arange(0, 60e3, 250.0)
    y = np.zeros_like(x)
    a = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    out = ip.axis_sums(ConstField(), x, y, a, (0.0, 0.0), np.random.default_rng(0))
    assert (out[:, :, 0] == pytest.approx(out[:, :, 1])) and out[0, 0, 1] > 0


# ------------------------------------------------------------------------------------------------------------ the JSON of the run
def result():
    for name in ("inputs.json", "inputs_sample0.02.json"):
        if (OUT / name).exists():
            return json.loads((OUT / name).read_text())
    pytest.skip("no step1b JSON (run the summary stage)")


def test_json_keys_and_ranges():
    R = result()
    for k in ("params", "item1", "item2", "item3", "item4", "item4_prediction", "item5", "item6"):
        assert k in R
    for pop in ("open", "outward"):
        for code in hd.TERRAINS:
            d = R["item1"][pop][code]["all"]
            assert d["D"]["value"] > 0 and 0 <= d["sigma_eta2"]["value"] < 0.2 and len(d["G"]["value"]) == len(ip.LAGS1)
            for q in range(4):
                assert R["item2"][pop][code][f"bin{q}"]["kappa_dS"]["value"] >= 0
            c = R["item6"][pop][code]["C_data"]["value"]
            assert all(-1.0001 <= v <= 1.0001 for v in c if v is not None) and len(c) == len(ip.LAGS6)
    for code in hd.TERRAINS:
        for g, d in R["item3"][code].items():
            assert -1 <= d["cos_goal"]["value"] <= 1 and -1 <= d["mean_cos_gw"]["value"] <= 1
        for kind in ("climb", "search"):
            for lab, d in R["item5"][code][kind].items():
                if d["cos"]["value"] is not None:
                    assert -1.0001 <= d["cos"]["value"] <= 1.0001
