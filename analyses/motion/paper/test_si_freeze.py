"""Tests of the Supplementary figures of the frozen motion paper (si_freeze.py, si_compute.py, pooled_vs_chained.py): the numbers of out/freeze/si_freeze.json against the frozen JSONs they
are read from, the internal consistency of the three computed outputs (range growth, null curves, turn-back outcomes), the pooled estimator on a synthetic chunk, and the presence of every figure.
Skipped until out/freeze/ holds the outputs."""

import json
from pathlib import Path

import numpy as np
import pytest

from analyses.motion.paper import pooled_vs_chained as pvc

FZ = Path(__file__).parent / "out" / "freeze"
FIG = FZ / "figures"
needs = lambda *files: pytest.mark.skipif(not all((FZ / f).exists() for f in files), reason="freeze outputs not built")


def J(name):
    return json.loads((FZ / name).read_text())


def inside(q, tol=1e-9):
    v, (lo, hi) = q
    return lo - tol <= v <= hi + tol


SI_FIGURES = ("memory_terrain", "memory_terrain_cohort", "selection", "departure_radius", "range_growth", "thermal_reuse", "clock_terrain", "zeta_terrain", "same_pilots", "detector_null",
              "legs_terrain", "memory_axial", "turnback_outcome", "pooled_vs_chained")


@needs("si_freeze.json")
def test_every_supplementary_figure_is_drawn_into_the_freeze_folder():
    for n in SI_FIGURES:
        assert (FIG / f"{n}.pdf").exists() and (FIG / f"{n}.png").exists(), n
    assert (FIG / "pooled_vs_chained.pdf").stat().st_mtime > 0


@needs("si_freeze.json", "relief80dep_summary.json")
def test_summary_figures_numbers_are_those_of_the_summary():
    N, S = J("si_freeze.json"), J("relief80dep_summary.json")["terrains"]
    for t in ("lowland", "low", "high"):
        m = S[t]["memory"]
        assert N["memory_terrain"][t]["C_10km"] == [m["at"]["10"]["value"], m["at"]["10"]["band"]]
        assert N["memory_terrain"][t]["ell_km"] == pytest.approx(m["regime"]["ell_m"] / 1e3)
        assert inside(N["memory_terrain"][t]["C_60km"]) and inside(N["memory_terrain_cohort"][t]["C_20km"])
        assert N["clock_terrain"][t]["speed"][0] == S[t]["clock"]["quantities"]["speed"]["value"]
    # the lowland route keeps its heading (C(10 km) high), the mountains lose it
    c = {t: N["memory_terrain"][t]["C_10km"][0] for t in ("lowland", "low", "high")}
    assert c["lowland"] > c["low"] > c["high"] > 0


@needs("si_freeze.json")
def test_zeta_flatness_is_sub_gaussian_and_the_shape_changes_with_the_lag():
    z = J("si_freeze.json")["zeta_terrain"]
    for t, d in z.items():
        assert d["flatness_320s"][0] < 3 and d["flatness_3380s"][0] < 3  # flatness S4/S2^2 of a Gaussian is 3
        assert d["dev_q4"][0] < 0  # zeta(q) is concave: the deviation from the linear law is negative at q = 4
        assert 0.01 < d["ks_300_3600"] <= 1  # the rescaled densities of the three lags are not one shape
        assert d["ks_three_lags"] >= d["ks_300_3600"] - 1e-12


@needs("si_freeze.json", "relief80dep_selection.json")
def test_selection_numbers_are_those_of_the_selection_json():
    A, N = J("relief80dep_selection.json")["alpha"], J("si_freeze.json")["selection"]
    for cell, d in N["alpha_2760"].items():
        for part in ("whole", "outward"):
            q = A[cell]["cut"][part]["3000"]
            assert d[part] == [q["value"], q["band"]]
    for t, d in N["cohort_C20"].items():
        assert all(inside(d[k]) for k in ("all", "open", "walk_open"))
        assert d["open"][0] > d["all"][0]  # the rho filter raises C at 20 km, in every terrain


@needs("si_freeze.json", "relief80_departure_radius.json")
def test_departure_radius_numbers_are_those_of_the_radius_json():
    R, N = J("relief80_departure_radius.json")["radii"], J("si_freeze.json")["departure_radius"]
    for r, cells in N.items():
        for cell, d in cells.items():
            if "alpha_9350" in d:
                q = R[r][cell]["alpha_9350"]
                assert d["alpha_9350"] == [q["value"], q["band"]]
            q = R[r][cell]["turnbacks_per_100km"]
            assert d["rate_per_100km"] == [q["per_100km"], q["band"]]


@needs("si_freeze.json", "relief80dep_thermals.json", "relief80dep_same_pilots_rho.json")
def test_thermal_and_same_pilots_numbers_are_those_of_their_jsons():
    T, P, N = J("relief80dep_thermals.json")["exclusion"]["2000"]["cells"], J("relief80dep_same_pilots_rho.json")["pairs"], J("si_freeze.json")  # the figure is drawn at the 2 km exclusion zone of the text
    for c, d in N["thermal_reuse"].items():
        assert list(N["thermal_reuse"]) == list(T)  # the four cells of the figure
        assert d["own500"] == [T[c]["matched"]["own500"][0], T[c]["matched"]["own500"][1]] and d["n_turnbacks"] == T[c]["matched"]["n_turnbacks"]
    for pr, d in N["same_pilots"].items():
        s = P[pr]["stats"]
        assert d["pilots"] == P[pr]["pilots_same"]
        assert d["ratio_same"][0] == s["rate_per_100km"]["ratio_same"]["value"] and d["ratio_all"][0] == s["rate_per_100km"]["ratio_all"]["value"]
        assert all(inside(d[k]) for k in ("ratio_same", "ratio_all"))
        assert d["ratio_same"][0] > 1  # the same pilots turn back more in the rougher terrain of each pair


@needs("si_freeze.json", "relief80dep_opening_legs.json")
def test_legs_and_axial_numbers_are_those_of_the_opening_legs_json():
    L, N = J("relief80dep_opening_legs.json")["groups"], J("si_freeze.json")
    for t, long in (("lowland", "lowland"), ("low", "low mountains"), ("high", "high mountains")):
        g = L[f"{long}/all"]
        assert N["legs_terrain"][t]["flights"] == g["n_flights"]
    # legs keep their heading longer than the route does (C_0 above C at 10 km), lowland above mountains
    c0 = {t: N["legs_terrain"][t]["C0_10km"][0] for t in ("lowland", "low", "high")}
    assert c0["lowland"] > c0["high"]
    ax = N["memory_axial"]
    assert ax["lowland/open"]["C2_route_10km"][0] > ax["high mountains/open"]["C2_route_10km"][0]  # the open lowland route keeps its axis, the open high-mountain route bends
    assert all(inside(d[k]) for d in ax.values() for k in d)


@needs("relief80dep_range_growth.json")
def test_range_growth_medians_grow_and_open_flights_go_farther_than_returned():
    R = J("relief80dep_range_growth.json")
    tau = R["tau_s"]
    for t in ("lowland", "low mountains", "high mountains"):
        o, r = R["cells"][f"{t}/open"], R["cells"][f"{t}/returned"]
        j = tau.index(10800)
        assert o["D_tau"]["median"]["value"][j] > 1.5 * r["D_tau"]["median"]["value"][j]
        med = np.array([np.nan if v is None else v for v in o["R_tau"]["median"]["value"]])
        ok = np.isfinite(med) & (np.array(o["R_tau"]["n"]) >= 30)
        assert (np.diff(med[ok]) > 0).all()  # the radius of gyration of the open flights grows with the time
        lo, hi = o["D_s"]["slope"]["band"]
        assert lo < o["D_s"]["slope"]["value"] < hi and 0.8 < o["D_s"]["slope"]["value"] < 1.1  # D grows as s over the window: the open route is nearly straight


@needs("relief80dep_null_curves.json", "relief80dep_null_compare.json")
def test_null_curves_agree_with_the_at_km_values_of_the_compare_file():
    C, A = J("relief80dep_null_curves.json")["groups"], J("relief80dep_null_compare.json")["cut"]
    for g in ("lowland", "low mountains", "high mountains"):
        u = np.array(C[g]["u_m"]) / 1e3
        for k in ("real", "null", "diff"):
            v = float(np.interp(10.0, u, C[g]["curves"]["C_1"][k]["value"]))
            assert v == pytest.approx(A[g]["at_km"]["C_1"]["10"][k]["value"], abs=0.01)
        assert C[g]["real"]["n_flights"] == A[g]["real"]["n_flights"]


@needs("relief80dep_outcome.json", "relief80dep_comeback.json")
def test_outcome_shares_sum_to_one_and_the_turnback_counts_are_those_of_the_comeback_file():
    O, B = J("relief80dep_outcome.json")["cells"], J("relief80dep_comeback.json")["cells"]
    for k, d in O.items():
        assert sum(d[f"share_{s}"]["value"] for s in ("detour", "return", "other")) == pytest.approx(1.0)
        assert all(d[f"share_{s}"]["band"][0] <= d[f"share_{s}"]["value"] <= d[f"share_{s}"]["band"][1] for s in ("detour", "return", "other"))
    for t in ("lowland", "low mountains"):  # the come-back file counts the returns of the same cut events table (its `all` count is that of the uncut flights table)
        for c in ("open", "returned"):
            assert O[f"{t}/{c}"]["n_return"] == B[f"{t}|{c}|return"]["n_turnbacks"]
    # returned flights come back: more returns than open flights in every terrain
    for t in ("lowland", "low mountains", "high mountains"):
        assert O[f"{t}/returned"]["share_return"]["value"] > O[f"{t}/open"]["share_return"]["value"]


def test_pooled_sums_count_the_pieces_that_enter_each_lag_and_sum_their_msd(tmp_path):
    K = len(pvc.ag.LAGS)
    nobj = len(pvc.OBJECTS)
    T = np.array([1e5, 50.0, 1e5])  # piece 1 reaches the lags up to 40 s only
    sum2 = np.zeros((3, nobj, K))
    sum2[:, pvc.FLIGHT, :] = np.array([[1.0], [2.0], [4.0]])  # n = 1 per lag: the MSD of the piece is its sum
    np.savez(tmp_path / "chunk_0.npz", flight_id=np.array([1, 2, 3]), n=np.ones((3, K)), T=T, sum2=sum2)
    cell = np.array([0, 0, 1])
    M = pvc.pooled_sums([tmp_path / "chunk_0.npz"], cell, 2)
    short = pvc.ag.LAGS <= 50.0 * 0.8
    assert (M[0, :K][short] == 3.0).all() and (M[0, :K][~short] == 1.0).all()  # cell 0: pieces 0 and 1 at the short lags, piece 0 alone beyond
    assert (M[0, K:][short] == 2.0).all() and (M[0, K:][~short] == 1.0).all()
    assert (M[1, :K] == 4.0).all() and (M[1, K:] == 1.0).all()


@needs("relief80dep_pooled_vs_chained.json")
def test_pooled_and_chained_alpha_agree_at_short_lags_and_split_at_long_ones():
    R = {t: r for t, r in J("relief80dep_pooled_vs_chained.json").items() if t != "params"}
    for t, r in R.items():
        assert r["msd_first_lag"]["pooled"] == pytest.approx(r["msd_first_lag"]["chained"], rel=1e-9)  # the chain starts from the pooled mean of the first lag
        lags, a, b = np.array(r["lags"]), np.array(r["chained"]["value"]), np.array(r["pooled"]["value"])
        short = lags <= 300
        assert np.abs(a[short] - b[short]).max() < 0.05  # the same pieces enter the short lags: nothing to chain
    h = R["high"]["at_lag"]["9350"]
    assert h["pooled"][0] - h["chained"][0] > 0.2  # high mountains: pooling the survivors of long lags raises alpha*
