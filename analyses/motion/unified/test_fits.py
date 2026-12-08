"""Tests of fit_route.py and fit_clock.py: recovery of known parameters, the diffusion coefficient of the clock by simulation,
and the numbers of out/fits.json reproduced from the caches (skipped when the disk or the JSON is not there)."""

import json
from pathlib import Path

import numpy as np
import pytest

from analyses.motion.lowland import cohort_memory as cm
from analyses.motion.unified import fit_clock as fc
from analyses.motion.unified import fit_route as fr
from analyses.motion.unified import route_model as rm
from common.laws import Law

FITS = fr.OUT / "fits.json"


def synthetic(par, m_psi, seed=0, n=240):
    """Cache-like arrays for the population 'plain': pieces of L in the 4 classes and types 0..3, direction sums = pair counts x model C."""
    rng = np.random.default_rng(seed)
    L = np.exp(rng.uniform(np.log(2.1e4), np.log(3.0e5), n))
    typ = rng.choice(list(rm.TYPE_K), n, p=[0.1, 0.1, 0.4, 0.4])
    K = np.array([rm.TYPE_K[t] for t in typ])
    cnt = np.maximum(((L[:, None] - cm.U_M[None, :]) / 10).astype(int), 0)
    geo = rm.geometry(cm.U_M, L, K)
    C = rm.c_delta(cm.U_M, par["kappa"], par["ell_d"])[None, :] * rm.c_phi(cm.U_M, L, K, par["c"], par["p"], m_psi, par["a"], geo=geo)
    return np.arange(n), np.array(["plain/x"] * n), L, C * cnt, cnt, typ


def test_fit_recovers_noise_free_model():
    par = {"kappa": 12.0, "ell_d": 400.0, "c": 3.0, "p": 0.6, "a": 2.0}
    pop = fr.Population("plain", *synthetic(par, -0.9), -0.9, min_flights=20)
    assert len(pop.classes) >= 3
    mult = pop.multiplicity()
    got, sse, n = fr.fit(pop, mult, starts=(fr.STARTS[0], fr.STARTS[1], fr.STARTS[3]))
    assert sse / n < 1e-6  # the model reproduces its own curves
    assert abs(np.log(got["kappa"] / par["kappa"])) < 0.1 and abs(np.log(got["ell_d"] / par["ell_d"])) < 0.1
    # nested: with p = 0 fixed the cost cannot go down
    _, sse0, _ = fr.fit(pop, mult, ("kappa", "ell_d", "c", "a"), {"p": 0.0}, starts=(fr.STARTS[0],))
    assert sse0 >= sse - 1e-12


def test_bootstrap_multiplicity_sums_to_flights():
    par = {"kappa": 12.0, "ell_d": 400.0, "c": 3.0, "p": 0.6, "a": 2.0}
    pop = fr.Population("plain", *synthetic(par, -0.9), -0.9, min_flights=20)
    m = pop.multiplicity(np.random.default_rng(1))
    assert m.sum() == len(pop.flights) and m.min() >= 0


def test_m_psi_from_turnbacks_json():
    path = fr.TURNBACKS
    if not path.exists():
        pytest.skip("turnbacks.json not there")
    m, source = fr.load_m_psi()
    h = json.loads(path.read_text())["angle"]["pooled"]
    assert abs(m - rm.m_psi_histogram(h["edges_deg"], h["hist"])) < 1e-12 and "measured" in source
    assert -1 < m < -0.8
    assert fr.load_m_psi(path=Path("/nonexistent.json"))[1].startswith("fallback")


def test_numbers_of_fits_json_reproduce_from_the_cache():
    """Hill (the smallest population): data C, model C and SSE of the stored point fit from the cache and the stored parameters."""
    if not FITS.exists() or not cm.CACHES["lowland"].exists():
        pytest.skip("out/fits.json or the cache is not there")
    route = json.loads(FITS.read_text()).get("route", {})
    if "hill" not in route.get("populations", {}):
        pytest.skip("hill not fitted")
    r = route["populations"]["hill"]
    fid, rng, L, numer, cnt = cm.load(cm.CACHES["lowland"])
    from analyses.motion.model.turnback_facts import flight_types
    pop = fr.Population("hill", fid, rng, L, numer, cnt, flight_types(fid), route["m_psi"])
    par = {k: r["params"][k]["value"] for k in fr.NAMES}
    one = pop.multiplicity()
    data, model = pop.data(one), pop.model(par, pop.weights(one))
    assert list(r["classes"]) == [c["key"] for c in pop.classes]
    for c, d, m in zip(pop.classes, data, model):
        s = r["classes"][c["key"]]
        assert np.allclose(d, s["C_data"]) and np.allclose(m, s["C_model"], atol=1e-9)
        assert abs(np.abs(m - d).max() - s["max_abs_misfit"]) < 1e-9
    assert abs(sum(float(np.sum((m - d) ** 2)) for m, d in zip(model, data)) - r["sse"]) < 1e-9
    assert np.allclose(pop.pooled(par), r["pooled"]["model"])
    for k in fr.NAMES:  # the point estimate lies in the bootstrap band, up to the bounds
        lo, hi = r["params"][k]["band"]
        assert lo - 1e-6 <= par[k] <= hi + 1e-6 or par[k] in fr.BOUNDS[k]


# ---- clock ------------------------------------------------------------------------------------------------------------------------

def simulate_ds(ef, vf_, es, vs_, v_f, v_s, t1=5e4, t2=2.5e5, n=6000, seed=1):
    """Slope of Var S(t) / 2 between t1 and t2 for gamma durations (E, Var) of the fast and slow phase, speeds v_f, v_s; start in the fast phase."""
    rng = np.random.default_rng(seed)
    cols = 2 * int(1.3 * t2 / (ef + es)) + 2
    shape_f, shape_s = ef ** 2 / vf_, es ** 2 / vs_
    dur = np.empty((n, cols))
    dur[:, 0::2] = rng.gamma(shape_f, ef / shape_f, (n, cols // 2))
    dur[:, 1::2] = rng.gamma(shape_s, es / shape_s, (n, cols // 2))
    speed = np.where(np.arange(cols) % 2 == 0, v_f, v_s)
    cum, scum = np.cumsum(dur, 1), np.cumsum(dur * speed, 1)

    def S(t):
        i = (cum < t).sum(1)
        rows = np.arange(n)
        before_t = np.where(i > 0, cum[rows, np.maximum(i - 1, 0)], 0.0)
        before_s = np.where(i > 0, scum[rows, np.maximum(i - 1, 0)], 0.0)
        return before_s + speed[i] * (t - before_t)

    return (S(t2).var() - S(t1).var()) / (2 * (t2 - t1))


@pytest.mark.parametrize("ef, vf_, es, vs_", [(250.0, 250.0 ** 2, 200.0, 200.0 ** 2), (250.0, 250.0 ** 2 / 1.5, 200.0, 200.0 ** 2 * 1.8)])
def test_clock_diffusion_formula_by_simulation(ef, vf_, es, vs_):
    v_f, v_s = 9.0, 2.0
    sim = simulate_ds(ef, vf_, es, vs_, v_f, v_s)
    formula = fc.two_state(ef, vf_, es, vs_, v_f, v_s)["D_S"]
    assert abs(sim / formula - 1) < 0.08


def test_two_state_algebra():
    c = fc.two_state(300.0, 4e4, 200.0, 3e4, 9.0, 2.0)
    assert abs(c["f_m"] - 0.6) < 1e-12 and abs(c["v_bar"] - (0.6 * 9 + 0.4 * 2)) < 1e-12


def test_moments_of_the_conditional_law():
    law = Law("exponential", [200.0], 15.5)
    m, v = fc.moments(law)
    assert abs(m - 215.5) < 1e-4 and abs(v - 200.0 ** 2) < 1e-2
    g = Law("gamma", [1.2, 190.0], 15.5)
    assert abs(fc.moments(g)[0] - g.mean()) < 0.5  # against the table integral of common/laws.py


def test_clock_json_consistent_with_durations_and_speeds():
    if not FITS.exists() or "clock" not in json.loads(FITS.read_text()):
        pytest.skip("clock not in out/fits.json")
    clock = json.loads(FITS.read_text())["clock"]
    for pop, c in clock.items():
        d = json.loads((fc.DURATIONS / fc.FOLDERS[pop] / "durations.json").read_text())
        for role, phase in fc.PHASES.items():
            point = d["phases"][phase]["fits"]["15"]
            law, name = fc.law_of(point)
            assert c["laws"][role]["law"] == name == fc.chosen_law(point)
            m, v = fc.moments(law)
            assert abs(c["laws"][role]["mean_s"] - m) < 1e-6 * m and abs(c["laws"][role]["var_s2"] - v) < 1e-6 * v
        f, s, sp = c["laws"]["fast"], c["laws"]["slow"], c["speeds"]
        t = fc.two_state(f["mean_s"], f["var_s2"], s["mean_s"], s["var_s2"], sp["v_f"]["value"], sp["v_s"]["value"])
        assert all(abs(c[k] - t[k]) < 1e-9 * abs(t[k]) for k in t)
        assert 0 < c["f_m"] < 1 and sp["v_f"]["value"] > sp["v_s"]["value"] > 0


def test_speeds_reproduce_from_the_sample_file():
    for pop in fc.POPS:
        path = fc.OUT / f"speeds_{fc.MODE_OF[pop]}.parquet"
        if not path.exists() or not FITS.exists() or "clock" not in json.loads(FITS.read_text()):
            pytest.skip("speed sample or fits not there")
        import pandas as pd
        df = pd.read_parquet(path)
        df = df[df["pop"] == pop]
        sp = json.loads(FITS.read_text())["clock"][pop]["speeds"]
        assert abs(df["S_g"].sum() / df["T_g"].sum() - sp["v_f"]["value"]) < 1e-9
        assert abs(df["C_b"].sum() / df["T_b"].sum() - sp["v_s"]["value"]) < 1e-9
