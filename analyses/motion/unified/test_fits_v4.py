"""Tests of fit_route_v4.py: p(L_F) with a constant p gives the v3 model; the numbers of out/fits_v4.json (skipped when the disk or the files are not there)."""

import json

import numpy as np
import pytest

from analyses.motion.lowland import cohort_memory as cm
from analyses.motion.unified import fit_route as fr
from analyses.motion.unified import fit_route_v3 as f3
from analyses.motion.unified import fit_route_v4 as f4

FITS3 = f3.OUT / "fits_v3.json"


def need(path):
    if not path.exists():
        pytest.skip(f"{path.name} not built")
    return json.loads(path.read_text())


def pyrenees():
    if not cm.CACHES["mountain"].exists() or not f3.FRACTIONS.exists():
        pytest.skip("disk not mounted")
    m, _ = fr.load_m_psi()
    fid, piece, rng, L, numer, cnt = f3.load3("mountain")
    return f4.Population4("pyrenees", fid, piece, rng, L, numer, cnt, f3.load_fractions(), m)


def test_constant_p_is_the_v3_model():
    """Threshold at L* = 0 (p = p_hi for every flight), power with g = 0: the curves, SSE and pooled values of Population3 with the same p."""
    v3 = need(FITS3)["ladder"]["M4"]["pyrenees"]
    pop = pyrenees()
    par = {k: (np.inf if v is None else v) for k, v in v3["par"].items()}
    one = pop.multiplicity()
    w = pop.weights(one)
    ref = np.concatenate(f3.Population3.model(pop, par, w))
    for extra in ({"p_hi": par["p"], "L_star": 0.0}, {"p0": par["p"], "g": 0.0}):
        p4 = {k: v for k, v in par.items() if k != "p"} | extra
        assert np.abs(np.concatenate(pop.model(p4, w)) - ref).max() < 1e-9
        assert np.abs(np.array(pop.pooled(p4)) - np.array(f3.Population3.pooled(pop, par))).max() < 1e-9
    assert abs(((ref - np.concatenate(pop.data(one))) ** 2).sum() - v3["sse"]) < 1e-6


def test_fits_v4_file():
    d = need(f4.PATH)
    v3 = need(FITS3)
    assert set(d["populations"]) <= set(f4.POPS4)
    assert "plain" in d["note"] and "hill" in d["note"]
    for pop, r in d["populations"].items():
        sse3 = v3["ladder"]["M4"][pop]["sse"]
        assert abs(r["v3_M4"]["sse"] - sse3) < 1e-12
        for form in ("power", "threshold"):
            x = r[form]
            assert abs(x["dsse_vs_v3_M4"] - (x["sse"] - sse3)) < 1e-9
            assert "80-160" in x["cohort_minima"] and len(x["pooled_model"]) == 4  # pyrenees has no 160-320 class
        assert r["power"]["sse"] <= sse3 * 1.001  # g = 0 at the v3 point is in the family
        assert [q["L_star_km"] for q in r["threshold"]["profile"]] == list(f4.L_STAR_KM)
        assert min(q["sse"] for q in r["threshold"]["profile"]) == pytest.approx(r["threshold"]["sse"])
        assert r["best"] == min(("power", "threshold"), key=lambda f: r[f]["sse"])
        m5 = d["ladder"]["M5"][pop]
        assert m5["par"]["form"] == r["best"] and m5["sse"] == r[r["best"]]["sse"]


def test_fits_v4_best_reproduces_its_sse():
    d = need(f4.PATH)
    if "pyrenees" not in d["populations"]:
        pytest.skip("pyrenees not in fits_v4.json")
    pop = pyrenees()
    par = {k: v for k, v in d["ladder"]["M5"]["pyrenees"]["par"].items() if k != "form"}
    one = pop.multiplicity()
    r = np.concatenate(pop.model(par, pop.weights(one))) - np.concatenate(pop.data(one))
    assert abs((r**2).sum() - d["ladder"]["M5"]["pyrenees"]["sse"]) < 1e-6
