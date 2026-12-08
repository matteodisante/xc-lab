"""Tests of fit_route_v3.py: the flight-level window statistic of route_model.py (closed form for a whole flight, brute-force draws for a piece, the empty-window
limit), out/piece_fractions.parquet, and the numbers of out/fits_v3.json (skipped when the disk or the files are not there)."""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion.lowland import cohort_memory as cm
from analyses.motion.unified import fit_route as fr
from analyses.motion.unified import fit_route_v3 as f3
from analyses.motion.unified import route_model as rm

FITS3 = f3.OUT / "fits_v3.json"
M = -0.9103


def test_whole_flight_matches_a1_closed_form():
    """A piece that is the whole flight (f0 = 0, f1 = 1), a = 1: C_phi = [1 - p (u / L)(1 - m)]^K."""
    u, L = np.array([300.0, 5e3, 2e4]), np.array([4e4, 6e4])
    for K, p in ((1, 0.6), (3, 1.0)):
        geo = rm.geometry3(u, L, np.full(2, K), np.zeros(2), np.ones(2))
        exact = (1 - p * (u[None, :] / L[:, None]) * (1 - M)) ** K
        assert np.abs(rm.c_phi3(geo, p, M, 1.0) - exact).max() < 4e-3


def test_partial_piece_matches_brute_force_draws():
    """A piece covering flight fractions 0.2..0.5 sees only the turn points inside, at their arc positions in the piece."""
    K, a, p, L, f0, f1 = 2, 1.0, 0.7, 2e4, 0.2, 0.5
    u = np.array([2e3, 8e3])
    geo = rm.geometry3(u, np.array([L]), np.array([K]), np.array([f0]), np.array([f1]))
    model = rm.c_phi3(geo, p, M, a)[0]
    rng = np.random.default_rng(1)
    pos = np.cumsum(rng.dirichlet(np.full(K + 1, a), 40000)[:, :K], axis=1)
    kind = rng.random(pos.shape) < p
    out = []
    for lag in u:
        d = lag / L * (f1 - f0)
        s = f0 + (f1 - f0 - d) * rng.random(pos.shape[0])  # window start, uniform in the piece
        inside = (pos > s[:, None]) & (pos <= (s + d)[:, None])
        out.append(np.where(inside & kind, M, 1.0).prod(1).mean() * 0 + np.where(inside, np.where(kind, M, 1.0), 1.0).prod(1).mean())
    assert np.abs(model - np.array(out)).max() < 6e-3


def test_empty_window_and_zero_width_pieces():
    """No turn-back (p -> 0) or a zero-width piece: C_phi = 1 everywhere; the p = 1e-9 limit equals p = 0."""
    u = np.array([100.0, 1e3, 5e3])
    L, K = np.array([2e4, 3e4, 6e4]), np.array([1, 2, 3])
    f0, f1 = np.array([0.0, 1.0, 0.3]), np.array([1.0, 1.0, 0.9])
    geo = rm.geometry3(u, L, K, f0, f1)
    assert np.abs(rm.c_phi3(geo, 1e-9, M, 0.5) - 1).max() < 1e-6
    assert np.allclose(rm.c_phi3(geo, 0.0, M, 0.5), 1.0)
    assert np.allclose(rm.c_phi3(geo, 0.9, M, 0.5)[1], 1.0)  # the piece of zero width


def test_equal_legs_close_to_v2_for_the_whole_flight():
    """a = 1e4 (equal legs) on a whole flight reproduces the v2 piece formula (up to the table resolution at the kinks)."""
    u, L, K = np.geomspace(100, 3e4, 8), np.array([5e4]), np.array([2])
    geo = rm.geometry3(u, L, K, np.zeros(1), np.ones(1))
    v2 = rm.c_phi(u, L, K, np.inf, 0.6, M, 1e4)
    assert np.abs(rm.c_phi3(geo, 0.6, M, 1e4) - v2).max() < 0.03


def test_piece_fractions_file():
    path = f3.FRACTIONS
    if not path.exists():
        pytest.skip("piece_fractions.parquet not built")
    df = pd.read_parquet(path)
    assert {"flight_id", "piece", "population", "K", "L", "L_F", "f0", "f1"} <= set(df.columns)
    assert set(df.population) == set(fr.POPS)
    assert ((df.f0 >= 0) & (df.f1 <= 1 + 1e-6) & (df.f0 <= df.f1)).all()
    assert (df.L_F >= df.L * 0.9).mean() > 0.97  # a piece is part of its flight
    ratio = ((df.f1 - df.f0) * df.L_F / df.L).median()
    assert 0.9 < ratio < 1.1  # the fraction interval times L_F is the piece length


def fits():
    if not FITS3.exists():
        pytest.skip("fits_v3.json not built")
    return json.loads(FITS3.read_text())


def test_fits_v3_ladder_keys_and_nesting():
    d = fits()
    for name in ("M2", "M3", "M4", "M4_b0"):
        for pop in fr.POPS:
            r = d["ladder"][name][pop]
            assert {"par", "sse", "pooled_model", "cohort_minima"} <= set(r)
            assert len(r["pooled_model"]) == 4
    for pop in fr.POPS:
        s = {k: d["ladder"][k][pop]["sse"] for k in ("M2", "M3", "M4", "M4_b0")}
        assert s["M4"] <= s["M3"] * 1.001 and s["M3"] <= s["M2"] * 1.001  # nested models: more freedom never costs more
        assert s["M4"] <= s["M4_b0"] * 1.001
        assert d["ladder"]["M2"][pop]["par"]["c"] is None and d["ladder"]["M3"][pop]["par"]["p"] == 0.0


def test_fits_v3_route_block_bands():
    d = fits()["route"]
    for pop, r in d["populations"].items():
        for n in ("kappa", "ell_d", "c", "ell0", "p", "a", "b"):
            v, (lo, hi) = r["params"][n]["value"], r["params"][n]["band"]
            assert lo <= hi and np.isfinite(v)
        assert r["sse_v2_B-ii"] > 0 and r["n_boot"] >= 1
        assert len(r["pooled"]["model_band"]) == 4


def test_fits_v3_reproduces_hill():
    if not cm.CACHES["lowland"].exists() or not f3.FRACTIONS.exists():
        pytest.skip("disk not mounted")
    d = fits()["ladder"]["M3"]["hill"]
    m, _ = fr.load_m_psi()
    fid, piece, rng, L, numer, cnt = f3.load3("lowland")
    pop = f3.Population3("hill", fid, piece, rng, L, numer, cnt, f3.load_fractions(), m)
    one = pop.multiplicity()
    par = {k: (np.inf if v is None else v) for k, v in d["par"].items()}
    r = np.concatenate(pop.model(par, pop.weights(one))) - np.concatenate(pop.data(one))
    assert abs((r**2).sum() - d["sse"]) < 1e-6
