"""Tests of decisive.py (decisive tests of the groups paper, attack v5): the helpers on tiny synthetic data, then (skipped when the caches or the JSON are not built) the numbers of
out/[freeze/]relief80_groups_decisive.json against the frozen JSONs and plain recomputations.

    XC_FREEZE=1 XC_ITT4000=1 common/memguard.sh 4 uv run pytest analyses/motion/group/test_groups_decisive.py
"""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion.group import equal_windows as ew  # first: sets MOTION_POPULATION=relief80
from analyses.motion.decomposition import sums
from analyses.motion.group import decisive as dc
from analyses.motion.group import itt_windows as itt
from analyses.motion.group import v4, v6_past as v6

JSON_OK = dc.OUT.exists() and v6.OUT.exists() and v4.OUT.exists()
CACHES_OK = itt.ITT.exists() and len(list(itt.ITT.glob("chunk_*.npz"))) > 200
needs_json = pytest.mark.skipif(not (JSON_OK and CACHES_OK), reason="decisive JSON or caches not built")


def synthetic(seed=3, ncell=150, nwin=900, L=1000):
    rng = np.random.default_rng(seed)
    cell = rng.integers(0, ncell, nwin)
    K = int((sums.LAGS <= 0.8 * L).sum())
    base = np.cumsum(rng.random((nwin, 3, K)) + 0.5, 2) * sums.LAGS[:K] ** 1.2
    U = v4.Universe(L=L, flight=cell, cell=cell, sum2=base, npairs=np.broadcast_to(np.maximum(L + 1 - sums.LAGS[:K], 0), (nwin, K)), K=K, pos=rng.random(nwin), hour=rng.random(nwin) * 24)
    D = np.vstack([np.ones(ncell), rng.integers(0, 4, (30, ncell)).astype(float)])
    return U, D, rng


def test_lean_draws_are_the_draws_of_v4(monkeypatch):
    monkeypatch.setattr("analyses.motion.freeze.FACTORS", ("pilot", "day"))
    pilot, date = np.array([1, 1, 2, 3, 3, 3, 4, 5]), np.array(["a", "b", "a", "c", "c", "b", "a", "d"])
    full = v4.draw_matrix(pilot, date, n_boot=9)
    lean = dc.draw_matrix32(pilot, date, n_boot=9)
    assert lean.dtype == np.float32 and lean.shape == full.shape
    assert np.array_equal(lean.astype(np.float64), full)


def test_the_comparison_on_the_flights_it_needs_equals_the_full_one():
    U, D, rng = synthetic()
    ref = np.flatnonzero((rng.random(U.n) < 0.4) & (U.cell < 120))
    oth = np.flatnonzero((rng.random(U.n) < 0.5) & (U.cell < 120))
    spec = [("pos", 5), ("hour", 3)]
    r0, d0 = v4.compare_alpha(U, ref, oth, D, spec, 1000)
    r1, d1 = dc.compare_sub(U, ref, oth, D.astype(np.float32), spec, 1000)
    assert r0 is not None and r0["key"] is not None
    for k in ("w", "raw"):
        for q in ("gap", "alpha_G", "alpha_A"):
            assert r1["key"]["flight"][k][q] == r0["key"]["flight"][k][q]
    assert r1["counts"] == r0["counts"]
    assert r1["ess_A_reweighted"]["flights"]["point"] == pytest.approx(r0["ess_A_reweighted"]["flights"]["point"], rel=1e-12)
    np.testing.assert_array_equal(d1["flight"]["w"]["gap"], d0["flight"]["w"]["gap"])
    assert dc.compare_sub(U, ref[:0], oth, D, spec, 1000) == (None, None)


def test_overlap_of_an_interval_with_the_contacts_equals_a_plain_loop():
    rng = np.random.default_rng(5)
    cell = rng.integers(0, 6, 40)
    on = rng.integers(0, 10000, 40)
    off = on + rng.integers(10, 900, 40)
    c = v6.Contacts(cell, on, off)
    qc = rng.integers(0, 7, 300)
    a = rng.integers(0, 10500, 300)
    b = a + rng.integers(1, 1500, 300)
    got = dc.overlaps(c, qc, a, b)
    want = np.array([any((cell == q) & (on < bb) & (off > aa)) for q, aa, bb in zip(qc, a, b)])
    assert got.tolist() == want.tolist()
    assert not dc.overlaps(v6.Contacts([], [], []), np.array([0]), np.array([0.0]), np.array([5.0]))[0]


def test_lasting_contacts_keep_the_long_intervals_and_drop_those_that_touch_a_real_contact():
    ft = pd.DataFrame({"cell": [0, 1]}, index=pd.Index([10, 20], name="flight_id"))
    frame = pd.DataFrame({"flight_id": [10, 10, 20, 99], "on": [0, 5000, 100, 0], "off": [1000, 5500, 2000, 5000]})
    real = v6.Contacts([0], [900], [1100])  # touches [0, 1000) of the pilot 10
    c = dc.lasting_contacts(frame, ft, 600, drop_overlap_with=real)  # lasting: (10, 0-1000) touched -> out, (10, 5000-5500) too short, (20, 100-2000) kept, 99 unknown
    assert (c.on % v6.BIG).tolist() == [100] and (c.on // v6.BIG).tolist() == [1]
    c2 = dc.lasting_contacts(frame, ft, 600)
    assert sorted(c2.on.tolist()) == [0, v6.BIG + 100]


def test_the_first_contact_is_the_earliest_start_of_the_pilot():
    ft = pd.DataFrame({"cell": [0, 1, 2]}, index=pd.Index([10, 20, 30], name="flight_id"))
    frame = pd.DataFrame({"flight_id": [10, 10, 20], "on": [500, 200, 50], "off": [600, 300, 90]})
    f = dc.first_contact_utc(frame, ft)
    assert f[:2].tolist() == [200.0, 50.0] and np.isinf(f[2])


def test_the_earlier_rows_of_the_near_miss_are_the_second_of_each_pair_and_only_para():
    rows = pd.DataFrame({"disc": ["para", "para", "para", "hike", "para", "para"], "flight_id": [1, 2, 1, 3, 4, 5], "on": [10, 4010, 20, 4020, 30, 4030]})
    out = dc.earlier_rows(rows)
    assert out["flight_id"].tolist() == [2, 5] and out["on"].tolist() == [4010, 4030]
    with pytest.raises(AssertionError):
        dc.earlier_rows(rows.iloc[:5])


def test_difference_of_two_estimates_is_taken_draw_by_draw():
    a = np.r_[0.02, 0.02 + 0.01 * np.arange(-50, 50) / 50]
    b = np.r_[0.005, 0.005 + 0.01 * np.arange(-50, 50) / 50]  # the same noise
    q = dc.diff_quote(a, b)
    assert q["value"] == pytest.approx(0.015) and q["excludes_zero"] and q["band"][0] == pytest.approx(0.015) and q["band"][1] == pytest.approx(0.015)
    assert q["share_draws_positive"] == 1.0
    assert not dc.diff_quote(a, a + 0.001 * np.r_[0, np.sin(np.arange(100))])["excludes_zero"]


def test_the_contrast_band_combines_the_two_terrain_bands():
    a = {"value": [0.9, 0.95], "band": [[0.8, 0.9], [1.0, 1.0]]}
    b = {"value": [0.3, 0.4], "band": [[0.2, 0.3], [0.5, 0.5]]}
    q = dc.contrast_quote(a, b, 2, [1, 2])
    assert q["value"] == pytest.approx(0.55) and q["band"][0] == pytest.approx(0.55 - np.hypot(0.05, 0.1)) and q["band"][1] == pytest.approx(0.55 + np.hypot(0.05, 0.1))


# --- the numbers -------------------------------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def res():
    return json.loads(dc.OUT.read_text())


@needs_json
def test_the_recomputed_frozen_estimate_is_the_frozen_one(res):
    frozen = json.loads(v6.OUT.read_text())
    n = 0
    for L, per in res.get("t1", {}).items():
        for t, c in per.items():
            for D, cell in c.get("ref", {}).items():
                f = frozen[L][t][D]["real"]["alpha"]["full"]["key"]["flight"]["w"]["gap"]
                assert cell["gap"]["value"] == pytest.approx(f["value"], abs=1e-12) and cell["gap"]["band"] == pytest.approx(f["band"], abs=1e-12)
                assert cell["counts"]["flights"] == frozen[L][t][D]["real"]["counts"]["flights"]
                n += 1
    assert n > 0


@needs_json
def test_design_2_recomputed_is_the_frozen_one(res):
    frozen = json.loads(v4.OUT.read_text())["test1_itt"]["q0.1"]
    n = 0
    for L, per in res.get("t2", {}).items():
        for t, c in per.items():
            f = frozen[L][t]["key"]["flight"]["w"]["gap"]
            if "d2" in c and "old" in c["d2"]:
                assert c["d2"]["old"]["gap"]["value"] == pytest.approx(f["value"], abs=1e-12) and c["d2"]["old"]["gap"]["band"] == pytest.approx(f["band"], abs=1e-12)
                n += 1
    assert n > 0


@needs_json
def test_the_contained_bridge_recomputed_is_the_frozen_one(res):
    frozen = json.loads(v4.OUT.read_text())["test1_itt"]["q0.1_contained"]
    n = 0
    for L, per in res.get("t2", {}).items():
        for t, c in per.items():
            f = frozen[L][t]["key"]["flight"]["w"]["gap"]
            if "d1c" in c and "old" in c["d1c"]:
                assert c["d1c"]["old"]["gap"]["value"] == pytest.approx(f["value"], abs=1e-12)
                n += 1
    assert n > 0


@needs_json
def test_design_1_recomputed_has_the_frozen_point_estimate(res):
    frozen = json.loads((dc.OUT.parent / "relief80_groups_equal.json").read_text())["results"]
    n = 0
    for L, per in res.get("t3", {}).items():
        for t, c in per.items():
            if "d1" in c and c["d1"]["gap"]:
                f = frozen[L][t]["gap"]["paired_w G-A"]["flight"]["at_0.8_L"]["value"]
                assert c["d1"]["gap"]["value"] == pytest.approx(f, abs=1e-9)
                n += 1
    assert n > 0


@needs_json
def test_dropping_the_pairing_never_removes_windows_and_the_differences_are_the_draw_differences(res):
    d = dict(np.load(dc.DRAWS))
    for L, per in res.get("t1", {}).items():
        for t, c in per.items():
            for D, cell in c.get("nopair", {}).items():
                ref = c["ref"].get(D)
                if cell["counts"] and ref and ref["counts"]:
                    assert cell["counts"]["G_windows"] >= ref["counts"]["G_windows"] and cell["counts"]["A_windows"] >= ref["counts"]["A_windows"]
    n = 0
    for L, per in res.get("t3", {}).items():
        for t, c in per.items():
            for D, q in c.get("d2_minus_past", {}).items():
                x = d[f"t2/{L}/{t}/d2/old"] - d[f"t1/{L}/{t}/ref/{D}"]
                assert q["value"] == pytest.approx(x[0], abs=1e-12)
                assert q["band"] == pytest.approx(np.nanpercentile(x[1:], v4.PCT).tolist(), abs=1e-12)
                n += 1
    assert n > 0


@needs_json
def test_the_bands_bracket_the_values(res):
    n = 0

    def walk(o):
        nonlocal n
        if isinstance(o, dict):
            if {"value", "band"} <= set(o) and isinstance(o["band"], list) and len(o["band"]) == 2 and o["band"][0] is not None and not isinstance(o["value"], list):
                assert o["band"][0] - 1e-9 <= o["value"] <= o["band"][1] + 1e-9, o
                n += 1
            for v in o.values():
                walk(v)
    walk({k: v for k, v in res.items() if k not in ("params", "t5")})
    assert n > 50


@needs_json
def test_the_decisive_macros_equal_the_json(res):
    from analyses.motion.group import numbers_tex as nt
    if nt.SRC != dc.OUT.parent:
        pytest.skip("macros read the freeze folder")
    M = nt.build()
    n = 0
    for L, per in res.get("t1", {}).items():
        for t, tt in nt.TERR.items():
            for var, vv in nt.DEC_VARIANT.items():
                for Ds, c in per.get(t, {}).get(var, {}).items():
                    if c.get("gap"):
                        nm = nt.name("DecPast" + vv, "Gap", int(float(Ds) / 60), L, tt)
                        assert M[nm]["value"] == pytest.approx(c["gap"]["value"], abs=6e-4)
                        assert M[nm + "Hi"]["value"] == pytest.approx(c["gap"]["band"][1], abs=6e-4)
                        n += 1
    for L, per in res.get("t3", {}).items():
        for t, tt in nt.TERR.items():
            for Ds, q in per.get(t, {}).get("d2_minus_past", {}).items():
                nm = nt.name("DecDiff", "DesignTwoMinusPastRef", int(float(Ds) / 60), L, tt)
                assert M[nm]["value"] == pytest.approx(q["value"], abs=6e-4)
                assert M[nm + "ExcludesZero"]["text"] == ("yes" if q["excludes_zero"] else "no")
                n += 1
    c = res["t5"]["contrast"]["710"]["LLminusHM"]
    assert M["GrpReliefContrastAtReadLagOneZeroZeroZeroLLHM"]["value"] == pytest.approx(c["value"], abs=6e-4)
    assert n > 20
