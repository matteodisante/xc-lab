"""Tests of v5_class.py (ITT gap by opening class): the helpers on tiny synthetic data, then (skipped when the JSON or the caches are not built) the numbers of
out/[freeze/]relief80_groups_v5_class.json recomputed from the windows by code that does not use the engine of v5_class.py.

    XC_FREEZE=1 XC_ITT4000=1 common/memguard.sh 6 uv run pytest analyses/motion/group/test_groups_v5.py
"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from analyses.motion.group import equal_windows as ew  # first: sets MOTION_POPULATION=relief80
from analyses.motion.group import itt_windows as itt
from analyses.motion.group import v4, v5_class as v5
from analyses.motion.group.test_groups_v4 import direct_alpha

JSON_OK = v5.OUT.exists() and v4.OUT.exists()
CACHES_OK = itt.ITT.exists() and len(list(itt.ITT.glob("chunk_*.npz"))) > 200
needs_json = pytest.mark.skipif(not (JSON_OK and CACHES_OK), reason="v5 JSON or caches not built")


# --- helpers on synthetic data --------------------------------------------------------------------------------------------------------------

def test_make_bins_with_categorical_edges_keeps_the_class_codes_even_if_one_is_missing_in_the_reference():
    ref = {"cls": np.array([0, 0, 2, 2, 2])}
    oth = {"cls": np.array([1, 0, 2])}
    br, bo, nb, edges = v4.make_bins(ref, oth, [("cls", v5.CLASS_EDGES)])
    assert nb == 4 and br.tolist() == [0, 0, 2, 2, 2] and bo.tolist() == [1, 0, 2] and edges["cls"] == v5.CLASS_EDGES
    # a categorical variable multiplies the bins of the others
    br, bo, nb, _ = v4.make_bins({"pos": np.linspace(0, 1, 50), "cls": np.arange(50) % 3}, {"pos": np.array([0.5]), "cls": np.array([1])}, [("pos", 5), ("cls", v5.CLASS_EDGES)])
    assert nb == 5 * 4 and bo.tolist() == [2 * 4 + 1]


def test_make_bins_with_a_class_count_still_uses_quantile_edges():
    x = {"pos": np.linspace(0, 1, 101)}
    br, _, nb, edges = v4.make_bins(x, x, [("pos", 4)])
    assert nb == 4 and len(edges["pos"]) == 3 and np.bincount(br).tolist() == [25, 25, 25, 26]


def synthetic_route():
    """Two flights (rows 0 and 2 of a 3-flight cache): straight lines away from the take-off at 10 m/s and 5 m/s, the clock starting at 0."""
    t = np.arange(0, 1001, 100.0)
    key = np.r_[0 * v5.T_KEY + t, 2 * v5.T_KEY + t]
    d = np.r_[10.0 * t, 5.0 * t].astype(np.float32)
    return key, d


def test_distance_at_interpolates_between_the_coarse_points_flight_by_flight():
    route = synthetic_route()
    got = v5.distance_at(route, np.array([0, 2, 0]), np.array([150.0, 150.0, 1000.0]))
    assert got == pytest.approx([1500.0, 750.0, 10000.0])


def test_window_distance_converts_the_file_clock_by_the_departure_offset():
    route = synthetic_route()
    dep = pd.DataFrame({"flight_id": [11, 12, 13], "t_dep": [300.0, np.nan, 200.0], "cls": [0, 1, 2], "row": [0, 1, 2]})
    # flight 11: departs at 300 on the cleaned clock, at 5300 on the file clock (offset 5000); a window starting at 5500 is at cleaned time 500 -> 5000 m
    # flight 13: departs at 200 (file clock 1200, offset 1000); a window at 1700 is at 700 -> 3500 m (speed 5)
    got = v5.window_distance(route, dep, np.array([11, 13]), np.array([5300.0, 1200.0]), np.array([11, 13, 11]), np.array([5500.0, 1700.0, 5300.0]))
    assert got == pytest.approx([5000.0, 3500.0, 3000.0])


def test_weighted_median_matches_a_sorted_loop_over_the_draws():
    rng = np.random.default_rng(3)
    ncell, n = 30, 400
    cell = rng.integers(0, ncell, n)
    x = rng.random(n) * 100
    bins = rng.integers(0, 5, n)
    D = np.vstack([np.ones(ncell), rng.multinomial(ncell, np.full(ncell, 1 / ncell), size=12).astype(float)])
    wb = rng.random((D.shape[0], 5)) + 0.1

    def loop(w):
        o = np.argsort(x, kind="stable")
        c = np.cumsum(w[o])
        return x[o][np.argmax(c >= 0.5 * c[-1])]

    got, got_w = v5.wmedian_draws(x, cell, D), v5.wmedian_draws(x, cell, D, wb, bins)
    for r in range(D.shape[0]):
        assert got[r] == loop(D[r, cell])
        assert got_w[r] == loop(D[r, cell] * wb[r, bins])


def test_composition_shares_and_distance_match_explicit_loops():
    rng = np.random.default_rng(5)
    ncell, n = 40, 600
    D = np.vstack([np.ones(ncell), rng.multinomial(ncell, np.full(ncell, 1 / ncell), size=15).astype(float)])
    U = SimpleNamespace(cell=rng.integers(0, ncell, n), pos=rng.random(n), hour=rng.random(n) * 24, cls=rng.integers(0, 3, n).astype(np.int8), dist=rng.random(n) * 5e4)
    ref, oth = np.flatnonzero(np.arange(n) % 2 == 0), np.flatnonzero(np.arange(n) % 2 == 1)
    spec = [("pos", 4), ("hour", 2)]
    out = v5.composition(U, ref, oth, D, spec)
    br, bo, nb, _ = v4.make_bins({k: getattr(U, k)[ref] for k, _ in spec}, {k: getattr(U, k)[oth] for k, _ in spec}, spec)
    for r in (0, 4, 15):
        u_g, u_a = D[r, U.cell[ref]], D[r, U.cell[oth]]
        gb, ab = np.bincount(br, u_g, nb), np.bincount(bo, u_a, nb)
        w = np.where((gb > 0) & (ab > 0), gb / np.where(ab > 0, ab, 1), 0)[bo]
        for k, c in enumerate(v5.CLASSES):
            sg = u_g[U.cls[ref] == k].sum() / u_g.sum()
            sa = u_a[U.cls[oth] == k].sum() / u_a.sum()
            saw = (u_a * w)[U.cls[oth] == k].sum() / (u_a * w).sum()
            for name, want in (("G", sg), ("A", sa), ("A_w", saw)):
                got = out["shares"][name][c]
                if r == 0:
                    assert got["value"] == pytest.approx(want)
        assert sum(out["shares"]["G"][c]["value"] for c in v5.CLASSES) == pytest.approx(1.0)
    o = np.argsort(U.dist[oth], kind="stable")
    c = np.cumsum((D[0, U.cell[oth]])[o])
    assert out["dist_km"]["A"]["value"] == pytest.approx(U.dist[oth][o][np.argmax(c >= 0.5 * c[-1])] / 1e3)


# --- the numbers of the JSON, recomputed ----------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def world():
    ft = v4.flight_table()
    return {"ft": ft, "terr": v4.piece_terrain(), "res": json.loads(v5.OUT.read_text()), "v4": json.loads(v4.OUT.read_text()),
            "D": v4.draw_matrix(ft["pilot"].to_numpy(), ft["date"].to_numpy(), flight_id=ft.index.to_numpy()), "dep": v5.departure_table()}


def read_with_class(world, L):
    U = v4.read_itt(world["ft"], world["terr"], L)
    cls_of = world["dep"].set_index("flight_id")["cls"]
    U.cls = cls_of.reindex(U.flight).fillna(3).to_numpy(np.int8)
    return U


@needs_json
def test_the_pooled_gap_is_the_headline_gap_of_v4(world):
    for L, per_t in ((k, v) for k, v in world["res"].items() if k != "params"):
        for t, r in per_t.items():
            a = r["gap"]["pooled"]["key"][v5.KEY]["w"]["gap"]
            b = world["v4"]["test1_itt"]["q0.1"][L][t]["key"][v5.KEY]["w"]["gap"]
            assert a["value"] == pytest.approx(b["value"], abs=1e-12) and a["band"] == pytest.approx(b["band"], abs=1e-12)
            assert r["counts"]["G_windows"] == world["v4"]["test1_itt"]["q0.1"][L][t]["counts"]["G_windows"]


@needs_json
def test_each_flight_has_a_class_and_the_shares_sum_to_one(world):
    assert (world["dep"]["cls"] < 3).all()
    for L, per_t in ((k, v) for k, v in world["res"].items() if k != "params"):
        for t, r in per_t.items():
            for p in ("G", "A", "A_w"):
                assert sum(r["shares"][p][c]["value"] for c in v5.CLASSES) == pytest.approx(1.0, abs=1e-9)
            # a window of a class is in the pooled set of its terrain: the class counts of the paired sets do not exceed the pooled ones
            assert sum(r["gap"][c]["counts"]["G_windows"] for c in v5.CLASSES if r["gap"][c]) <= r["counts"]["G_windows"]


@needs_json
@pytest.mark.parametrize("L", [2000, 4000])
def test_shares_distance_and_class_gap_recomputed_from_the_windows(world, L):
    if str(L) not in world["res"]:
        pytest.skip(f"no L = {L} s in the JSON")
    U = read_with_class(world, L)
    route = v5.coarse_routes(world["dep"].loc[world["dep"]["flight_id"].isin(world["ft"].index), "row"].to_numpy(), len(world["dep"]))
    fl_id, fl_t = v5.itt_departures()
    U.dist = v5.window_distance(route, world["dep"], fl_id, fl_t, U.flight, U.start)
    ok = ~np.isnan(U.hour) & ~np.isnan(U.dist)
    g, a = v4.itt_masks(U, "q0.1")
    t = "high"
    r = world["res"][str(L)][t]
    inside = ok & (U.terrain == t)
    ri, oi = v4.paired_idx(U, g & inside, a & inside)
    assert r["counts"]["G_windows"] == len(ri) and r["counts"]["A_windows"] == len(oi)
    for k, c in enumerate(v5.CLASSES):
        assert r["shares"]["G"][c]["value"] == pytest.approx(_share(U, ri, k), abs=1e-12)
        assert r["shares"]["A"][c]["value"] == pytest.approx(_share(U, oi, k), abs=1e-12)
    # the gap within a class: windows of that class, bins by hand, alpha by the other path of the engine
    D = world["D"]
    for k, c in enumerate(v5.CLASSES):
        sel = inside & (U.cls == k)
        rj, oj = v4.paired_idx(U, g & sel, a & sel)
        res = r["gap"][c]
        assert res["counts"]["G_windows"] == len(rj) and res["counts"]["A_windows"] == len(oj)
        if "key" not in res:
            continue
        br, bo, nb, _ = v4.make_bins({"pos": U.pos[rj], "hour": U.hour[rj]}, {"pos": U.pos[oj], "hour": U.hour[oj]}, v5.BASE)
        gc, ac = np.bincount(br, minlength=nb).astype(float), np.bincount(bo, minlength=nb).astype(float)
        sup = (gc > 0) & (ac > 0)
        wa = np.where(sup, gc / np.maximum(ac, 1), 0)[bo]
        kg, ka = sup[br], wa > 0
        j = list(v4.sums.LAGS[:U.K]).index(v4.LAG_KEY[L])
        agw = direct_alpha(U, rj[kg], np.ones(kg.sum()), D, L)
        aaw = direct_alpha(U, oj[ka], wa[ka], D, L)
        o = list(v4.OBJ_NAMES).index(v5.KEY)
        assert res["key"][v5.KEY]["w"]["gap"]["value"] == pytest.approx(agw[j, o] - aaw[j, o], abs=1e-9)
    # the class sensitivity: bins by hand with the class code as an extra variable
    spec = v5.BASE + [("cls", v5.CLASS_EDGES)]
    br, bo, nb, _ = v4.make_bins({k: getattr(U, k)[ri] for k, _ in spec}, {k: getattr(U, k)[oi] for k, _ in spec}, spec)
    gc, ac = np.bincount(br, minlength=nb).astype(float), np.bincount(bo, minlength=nb).astype(float)
    sup = (gc > 0) & (ac > 0)
    wa = np.where(sup, gc / np.maximum(ac, 1), 0)[bo]
    kg, ka = sup[br], wa > 0
    j = list(v4.sums.LAGS[:U.K]).index(v4.LAG_KEY[L])
    agw = direct_alpha(U, ri[kg], np.ones(kg.sum()), D, L)
    aaw = direct_alpha(U, oi[ka], wa[ka], D, L)
    o = list(v4.OBJ_NAMES).index(v5.KEY)
    assert r["gap_class"]["key"][v5.KEY]["w"]["gap"]["value"] == pytest.approx(agw[j, o] - aaw[j, o], abs=1e-9)
    # the distance sensitivity (quintile of the distance at the start, edges at the G windows)
    spec = v5.BASE + [("dist", v5.DIST_QUINTILES)]
    br, bo, nb, _ = v4.make_bins({k: getattr(U, k)[ri] for k, _ in spec}, {k: getattr(U, k)[oi] for k, _ in spec}, spec)
    gc, ac = np.bincount(br, minlength=nb).astype(float), np.bincount(bo, minlength=nb).astype(float)
    sup = (gc > 0) & (ac > 0)
    wa = np.where(sup, gc / np.maximum(ac, 1), 0)[bo]
    kg, ka = sup[br], wa > 0
    agw = direct_alpha(U, ri[kg], np.ones(kg.sum()), D, L)
    aaw = direct_alpha(U, oi[ka], wa[ka], D, L)
    assert r["gap_dist"]["key"][v5.KEY]["w"]["gap"]["value"] == pytest.approx(agw[j, o] - aaw[j, o], abs=1e-9)
    assert r["dist_km"]["G"]["value"] == pytest.approx(_weighted_median(U.dist[ri]) / 1e3)
    assert r["dist_km"]["A"]["value"] == pytest.approx(_weighted_median(U.dist[oi]) / 1e3)


def _share(U, idx, k):
    """Share of the windows idx in class k (point estimate: every flight weighs 1)."""
    return (U.cls[idx] == k).sum() / len(idx)


def _weighted_median(x):
    """Median (the first sorted value with at least half of the windows at or below it) of the point estimate."""
    s = np.sort(x)
    return s[np.argmax(np.arange(1, len(s) + 1) >= 0.5 * len(s))]


@needs_json
def test_the_turnback_ratio_within_class_is_the_ratio_of_the_counts_of_the_json(world):
    for L, per_t in ((k, v) for k, v in world["res"].items() if k != "params"):
        for t in ("low", "high"):
            tb = per_t[t]["turnbacks"]["pooled"]
            assert tb["w"]["ratio_G_over_A"]["value"] == pytest.approx(tb["w"]["rate_per_100km_detectable"]["G"]["value"] / tb["w"]["rate_per_100km_detectable"]["A"]["value"])
            b = tb["w"]["ratio_G_over_A"]["band"]
            assert b[0] <= tb["w"]["ratio_G_over_A"]["value"] <= b[1]


@needs_json
def test_a_freeze_run_has_1000_draws_and_the_extra_length(world):
    if not v4.fz.FREEZE:
        pytest.skip("not a freeze run (XC_FREEZE=1)")
    p = world["res"]["params"]
    assert p["n_boot"] == 1000 and p["freeze"] is True and set(world["res"]) >= {"params", "1000", "2000", "4000"}


# --- the class- and distance-weighted pooled turn-back ratio, and the team proxy on the ITT windows ----------------------------------------------

def _tb_ratio_by_hand(U, ri, oi, spec):
    """Point estimate of G / A turn-backs per detectable km: G in the common support, A weighted by (G windows / A windows) of its bin; bins by hand."""
    br, bo, nb, _ = v4.make_bins({k: getattr(U, k)[ri] for k, _ in spec}, {k: getattr(U, k)[oi] for k, _ in spec}, spec)
    gc, ac = np.bincount(br, minlength=nb).astype(float), np.bincount(bo, minlength=nb).astype(float)
    sup = (gc > 0) & (ac > 0)
    wa = np.where(sup, gc / np.maximum(ac, 1), 0)[bo]
    kg = sup[br]
    det = v4.detectable_m(U)
    rg = U.n_tb[ri][kg].sum() / det[ri][kg].sum()
    ra = (wa * U.n_tb[oi]).sum() / (wa * det[oi]).sum()
    return rg / ra


@needs_json
@pytest.mark.parametrize("L", [2000, 4000])
def test_class_and_distance_weighted_turnback_ratio_recomputed_by_hand(world, L):
    if str(L) not in world["res"] or "turnbacks_class" not in world["res"][str(L)]["low"]:
        pytest.skip(f"no turnbacks_class for L = {L} s in the JSON (v5_class.py --only-tb)")
    U = read_with_class(world, L)
    route = v5.coarse_routes(world["dep"].loc[world["dep"]["flight_id"].isin(world["ft"].index), "row"].to_numpy(), len(world["dep"]))
    fl_id, fl_t = v5.itt_departures()
    U.dist = v5.window_distance(route, world["dep"], fl_id, fl_t, U.flight, U.start)
    ok = ~np.isnan(U.hour) & ~np.isnan(U.dist)
    g, a = v4.itt_masks(U, "q0.1")
    for t in ("low", "high"):
        inside = ok & (U.terrain == t)
        ri, oi = v4.paired_idx(U, g & inside, a & inside)
        r = world["res"][str(L)][t]
        for key, extra in (("turnbacks_class", ("cls", v5.CLASS_EDGES)), ("turnbacks_dist", ("dist", v5.DIST_QUINTILES))):
            q = r[key]["w"]["ratio_G_over_A"]
            assert q["value"] == pytest.approx(_tb_ratio_by_hand(U, ri, oi, v5.BASE + [extra]), rel=1e-9)
            assert q["band"][0] <= q["value"] <= q["band"][1]
        # the base ratio of the same windows is the headline of v4
        assert r["turnbacks"]["pooled"]["w"]["ratio_G_over_A"]["value"] == pytest.approx(_tb_ratio_by_hand(U, ri, oi, v5.BASE), rel=1e-9)


TEAM_JSON = v5.OUT.parent / "relief80" / "team_proxy_itt.json"


@pytest.mark.skipif(not (TEAM_JSON.exists() and CACHES_OK), reason="team_proxy_itt.json or caches not built")
def test_team_itt_sets_partition_the_flights_and_all_is_the_headline(world):
    T = json.loads(TEAM_JSON.read_text())
    for L in ("1000", "2000", "4000"):
        if L not in T:
            continue
        for t in v4.TERRAINS:
            e = T[L][t]
            assert e["all"]["counts"]["flights"] >= e["without"]["counts"]["flights"] and e["all"]["counts"]["flights"] >= e["only"]["counts"]["flights"]
            assert e["without"]["counts"]["flights"] + e["only"]["counts"]["flights"] <= e["all"]["counts"]["flights"] + 1  # a flight is in one set; the pairing is within each
            head = world["v4"]["test1_itt"]["q0.1"][L][t]["key"][v5.KEY]["w"]["gap"]
            assert e["all"]["gap"]["value"] == pytest.approx(head["value"], abs=1e-12)
            assert e["all"]["turnback_ratio"]["value"] == pytest.approx(world["v4"]["test6_memory"]["turnbacks"][L][t]["w"]["ratio_G_over_A"]["value"], abs=1e-12) \
                if "test6_memory" in world["v4"] else True
            for s in ("without", "only"):
                q = e[s]["turnback_ratio"]
                assert q["band"][0] <= q["value"] and (np.isnan(q["band"][1]) or q["value"] <= q["band"][1])  # NaN upper end: ratio unbounded in some draws


@pytest.mark.skipif(not (TEAM_JSON.exists() and CACHES_OK), reason="team_proxy_itt.json or caches not built")
def test_team_itt_without_matches_a_hand_made_ratio(world):
    from analyses.motion.group import team_proxy as tp
    T = json.loads(TEAM_JSON.read_text())
    L = 2000
    U = v4.read_itt(world["ft"], world["terr"], L)
    ok = ~np.isnan(U.hour)
    g, a = v4.itt_masks(U, "q0.1")
    keep = ~np.isin(U.flight, tp.team_flights())
    inside = ok & (U.terrain == "low") & keep
    ri, oi = v4.paired_idx(U, g & inside, a & inside)
    assert T[str(L)]["low"]["without"]["counts"]["G_windows"] == len(ri)
    assert T[str(L)]["low"]["without"]["turnback_ratio"]["value"] == pytest.approx(_tb_ratio_by_hand(U, ri, oi, v5.BASE), rel=1e-9)
    assert not np.isin(U.flight[ri], tp.team_flights()).any()
