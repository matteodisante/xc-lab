"""Tests of fit_route_v2.py: the new pieces of route_model.py, recovery of known parameters with L-dependent kappa and wander, the
choice rule, and the numbers of out/fits_v2.json (skipped when the disk or the JSON is not there)."""

import json

import numpy as np
import pytest

from analyses.motion.lowland import cohort_memory as cm
from analyses.motion.unified import fit_route as fr
from analyses.motion.unified import fit_route_v2 as f2
from analyses.motion.unified import route_model as rm

FITS2 = f2.OUT / "fits_v2.json"
VARIANTS = f2.OUT / "variants_v2.json"


def test_c_phi_wander_forms():
    u, L = np.array([100.0, 1e4]), np.array([5e4])
    K = np.array([0])
    assert np.allclose(rm.c_phi(u, L, K, 3.0, 0.5, -0.9, 1.0), np.exp(-u / (3.0 * L[0])))  # A: c L
    assert np.allclose(rm.c_phi(u, L, K, 0.0, 0.5, -0.9, 1.0, ell0=2e4), np.exp(-u / 2e4))  # C: ell_0
    assert np.allclose(rm.c_phi(u, L, K, 3.0, 0.5, -0.9, 1.0, ell0=2e4), np.exp(-u / (2e4 + 3.0 * L[0])))  # B: ell_0 + c L
    assert np.allclose(rm.c_phi(u, L, K, np.inf, 0.5, -0.9, 1.0), 1.0)


def test_c_delta_fast_and_piece_interpolation():
    u = np.geomspace(10, 3e5, 30)
    for k in (0.3, 3, 30, 100):
        assert np.abs(rm.c_delta_fast(u, k, 300.0) - rm.c_delta(u, k, 300.0, nmax=80)).max() < 1e-6
    ks = np.geomspace(0.5, 100, 40)
    exact = np.stack([rm.c_delta(u, k, 300.0, nmax=80) for k in ks])
    assert np.abs(rm.c_delta_pieces(u, ks, 300.0) - exact).max() < 2e-3


def synthetic(par, m_psi, seed=0, n=400):
    """Pieces of L from 5 to 300 km, direction sums = pair counts x the piece-level model C (kappa = kappa_0 (L / 40 km)^b)."""
    rng = np.random.default_rng(seed)
    L = np.exp(rng.uniform(np.log(5.1e3), np.log(3.0e5), n))
    typ = rng.choice(list(rm.TYPE_K), n, p=[0.1, 0.1, 0.4, 0.4])
    K = np.array([rm.TYPE_K[t] for t in typ])
    cnt = np.maximum(((L[:, None] - cm.U_M[None, :]) / 10).astype(int), 0)
    kap = par["kappa"] * (L / f2.LREF) ** par["b"]
    C = rm.c_delta_pieces(cm.U_M, kap, par["ell_d"]) * rm.c_phi(cm.U_M, L, K, par["c"], par["p"], m_psi, par["a"], geo=rm.geometry(cm.U_M, L, K), ell0=par["ell0"])
    return np.arange(n), np.array(["plain/x"] * n), L, C * cnt, cnt, typ


def test_recovery_with_l_dependent_kappa_and_wander():
    par = {"kappa": 6.0, "ell_d": 350.0, "c": 0.0, "ell0": 3e4, "p": 0.6, "a": 2.0, "b": 0.4}
    pop = f2.Population("plain", *synthetic(par, -0.9), -0.9, min_flights=20)
    assert [c["key"] for c in pop.classes][:2] == ["5-10", "10-20"]
    v = ("C", "ii")
    got, sse, n = f2.fit(pop, pop.multiplicity(), f2.free_names(v), f2.fixed_of(v), [{**par, "kappa": 4.0, "b": 0.0, "ell_d": 200.0}, {**par, "ell0": 1e4}])
    assert sse / n < 1e-5
    assert abs(got["b"] - 0.4) < 0.1 and abs(np.log(got["kappa"] / 6.0)) < 0.1
    # variant (A, i) is nested in nothing here: it cannot do better than the generating form
    _, sse_a, _ = f2.fit(pop, pop.multiplicity(), f2.free_names(("A", "i")), f2.fixed_of(("A", "i")), [{**par, "c": 1.0}])
    assert sse_a >= sse - 1e-9


def test_binned_model_equals_piece_model():
    par = {"kappa": 6.0, "ell_d": 350.0, "c": 2.0, "ell0": 0.0, "p": 0.6, "a": 2.0, "b": 0.0}
    arrays = synthetic(par, -0.9)
    p2 = f2.Population("plain", *arrays, -0.9, min_flights=20)
    p1 = fr.Population("plain", *arrays, -0.9, min_flights=20)
    one = p2.multiplicity()
    m2 = {c["key"]: x for c, x in zip(p2.classes, p2.model(par, p2.weights(one)))}
    m1 = {c["key"]: x for c, x in zip(p1.classes, p1.model({k: par[k] for k in fr.NAMES}, p1.weights(one)))}
    for k in m1:
        assert np.abs(m1[k] - m2[k]).max() < 1e-4
    assert np.abs(np.array(p2.pooled(par)) - np.array(p1.pooled({k: par[k] for k in fr.NAMES}))).max() < 1e-4


def test_choice_rule():
    table = {"x": {"A-i": 1.2, "A-ii": 1.0, "B-i": 1.05, "B-ii": 0.99, "C-i": 1.3, "C-ii": 1.08},
             "y": {"A-i": 2.0, "A-ii": 1.0, "B-i": 1.0, "B-ii": 1.0, "C-i": 1.04, "C-ii": 1.0}}
    v, ratio = f2.choose(table)
    assert f2.vname(v) == "B-i" or f2.vname(v) == "C-ii"  # the 5- and 6-parameter ones within 10%
    assert len(f2.free_names(v)) == 6 and ratio["A-i"] > 1.1 and ratio["C-i"] > 1.1
    easy = {"x": {k: 1.0 for k in table["x"]}}
    assert f2.vname(f2.choose(easy)[0]) in ("C-i", "A-i")


def test_free_and_fixed_names():
    assert f2.free_names(("A", "i")) == ["kappa", "ell_d", "p", "a", "c"] and f2.fixed_of(("A", "i")) == {"ell0": 0.0, "b": 0.0}
    assert f2.free_names(("C", "ii")) == ["kappa", "ell_d", "p", "a", "ell0", "b"] and f2.fixed_of(("C", "ii")) == {"c": 0.0}
    assert set(f2.free_names(("B", "ii"))) == {"kappa", "ell_d", "p", "a", "c", "ell0", "b"}


def test_fits_v2_json_reproduces_from_the_cache_and_keys():
    if not FITS2.exists() or not cm.CACHES["lowland"].exists():
        pytest.skip("fits_v2.json or the cache is not there")
    route = json.loads(FITS2.read_text())["route"]
    var = json.loads(VARIANTS.read_text())["populations"]
    v = tuple(route["chosen_variant"].split("-"))
    table = {p: {k: x["sse"] for k, x in var[p]["variants"].items()} for p in var}
    assert f2.vname(f2.choose(table)[0]) == route["chosen_variant"]  # the chosen form follows from the cost table
    for name, r in route["populations"].items():
        assert set(r["params"]) == set(f2.free_names(v)) | {"A2"}
        assert r["classes"][list(r["classes"])[0]]["u_m"]
        assert abs(r["sse"] - var[name]["variants"][route["chosen_variant"]]["sse"]) / r["sse"] < 0.02  # the final point fit is the variant fit (or better)
    if "hill" not in route["populations"]:
        pytest.skip("hill not fitted")
    r = route["populations"]["hill"]
    par = {**route["populations"]["hill"]["fixed"], **{k: r["params"][k]["value"] for k in f2.free_names(v)}}
    fid, rng, L, numer, cnt = cm.load(cm.CACHES["lowland"])
    from analyses.motion.model.turnback_facts import flight_types
    pop = f2.Population("hill", fid, rng, L, numer, cnt, flight_types(fid), route["m_psi"])
    one = pop.multiplicity()
    data, model = pop.data(one), pop.model(par, pop.weights(one))
    assert list(r["classes"]) == [c["key"] for c in pop.classes]
    for c, d, m in zip(pop.classes, data, model):
        s = r["classes"][c["key"]]
        assert np.allclose(d, s["C_data"]) and np.allclose(m, s["C_model"], atol=1e-9)
    assert abs(sum(float(np.sum((m - d) ** 2)) for m, d in zip(model, data)) - r["sse"]) < 1e-9
    assert np.allclose(pop.pooled(par), r["pooled"]["model"])
    assert f2.OUT.joinpath("fits.json").exists()
