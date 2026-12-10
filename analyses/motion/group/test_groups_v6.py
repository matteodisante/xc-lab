"""Tests of placebo_contacts.py and v6_past.py (past-only label of the ITT windows): the helpers on tiny synthetic data, then (skipped when the caches or the JSON are not built) the identification
null reproduced, the labels recomputed by plain loops, and the numbers of out/[freeze/]relief80_groups_v6_past.json recomputed from the windows.

    XC_FREEZE=1 XC_ITT4000=1 common/memguard.sh 6 uv run pytest analyses/motion/group/test_groups_v6.py
"""

import json
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from analyses.motion.group import equal_windows as ew  # first: sets MOTION_POPULATION=relief80
from analyses.motion.decomposition import sums
from analyses.motion.group import itt_windows as itt
from analyses.motion.group import near_miss_contacts as nm
from analyses.motion.group import placebo_contacts as pc
from analyses.motion.group import v4, v5_class as v5, v6_past as v6, v6_near as vn
from analyses.motion.group.test_groups_v4 import direct_alpha

JSON_OK = v6.OUT.exists() and v4.OUT.exists()
CACHES_OK = itt.ITT.exists() and len(list(itt.ITT.glob("chunk_*.npz"))) > 200
needs_json = pytest.mark.skipif(not (JSON_OK and CACHES_OK), reason="v6 JSON or caches not built")
PLACEBO_OK = pc.PLACEBO.exists() and len(list(pc.PLACEBO.glob("2*.pkl"))) > 2000
needs_placebo = pytest.mark.skipif(not PLACEBO_OK, reason="placebo contacts not built (placebo_contacts.py)")
NEAR_OK = nm.NEAR.exists() and len(list(nm.NEAR.glob("2*.pkl"))) > 2500
needs_near = pytest.mark.skipif(not NEAR_OK, reason="near-miss contacts not built (near_miss_contacts.py)")
NEAR_JSON_OK = vn.OUT.exists() and CACHES_OK and NEAR_OK
needs_near_json = pytest.mark.skipif(not NEAR_JSON_OK, reason="near-miss JSON not built (v6_near.py)")


# --- the contacts on synthetic data ----------------------------------------------------------------------------------------------------------

def test_contacts_are_merged_per_pilot_across_partners_when_the_gap_is_shorter_than_120_s():
    # pilot 0: [1000, 2000) with partner 1, [2100, 3000) with partner 2 (gap 100 s: joined), [3200, 3300) (gap 200 s: separate); pilot 1: [500, 600)
    c = v6.Contacts([0, 0, 0, 1], [1000, 2100, 3200, 500], [2000, 3000, 3300, 600], merge=True)
    assert c.on.tolist() == [1000, 3200, v6.BIG + 500] and c.off.tolist() == [3000, 3300, v6.BIG + 600]
    # gap of exactly 120 s is not joined, 119 s is
    assert len(v6.Contacts([0, 0], [0, 1120], [1000, 2000], merge=True).on) == 2 and len(v6.Contacts([0, 0], [0, 1119], [1000, 2000], merge=True).on) == 1


def test_covered_needs_one_interval_over_the_whole_past_and_touched_any_overlap():
    c = v6.Contacts([0, 0, 1], [1000, 3200, 0], [3000, 3300, 5000])
    cell = np.array([0, 0, 0, 0, 0, 1, 2])
    t = np.array([2000, 3000, 3100, 3300, 900, 1000, 1000])
    # D = 600: past [1400,2000] inside [1000,3000) yes; [2400,3000] yes (off = 3000 >= t); [2500,3100] no; [2700,3300]: interval [3200,3300) starts too late; before the interval: no; other pilot: yes; no contacts: no
    assert c.covered(cell, t, 600).tolist() == [True, True, False, False, False, True, False]
    # touched: any overlap of [t - D, t]
    assert c.touched(cell, t, 600).tolist() == [True, True, True, True, False, True, False]
    assert c.touched(np.array([0]), np.array([3500]), 150).tolist() == [False]  # after the last interval (ended at 3300, past starts at 3350)
    assert c.touched(np.array([0]), np.array([3500]), 300).tolist() == [True]  # past starts at 3200
    assert not v6.Contacts([], [], []).covered(np.array([0]), np.array([10.0]), 5)[0]


def test_covered_implies_touched_and_a_longer_past_is_harder_to_cover_and_easier_to_touch():
    rng = np.random.default_rng(1)
    cell = np.repeat(np.arange(30), 4)
    on = rng.integers(0, 20000, 120)
    c = v6.Contacts(cell, on, on + rng.integers(50, 4000, 120))
    q_cell, q_t = rng.integers(0, 30, 3000), rng.uniform(0, 24000, 3000)
    for D in (300, 900, 2000):
        assert not (c.covered(q_cell, q_t, D) & ~c.touched(q_cell, q_t, D)).any()
    assert not (c.covered(q_cell, q_t, 2000) & ~c.covered(q_cell, q_t, 300)).any()
    assert not (c.touched(q_cell, q_t, 300) & ~c.touched(q_cell, q_t, 2000)).any()


def brute_merged(on, off, gap=120):
    out = []
    for a, b in sorted(zip(on, off)):
        if out and a - out[-1][1] < gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


@pytest.mark.parametrize("merge", [False, True])
def test_contacts_agree_with_a_plain_loop(merge):
    rng = np.random.default_rng(3)
    n = 400
    cell = rng.integers(0, 12, n)
    on = rng.integers(0, 50000, n)
    off = on + rng.integers(20, 3000, n)
    c = v6.Contacts(cell, on, off, merge=merge)
    q_cell, q_t = rng.integers(0, 12, 600), rng.uniform(0, 53000, 600)
    for D in (600, 1500):
        cov, tou = c.covered(q_cell, q_t, D), c.touched(q_cell, q_t, D)
        for k in range(600):
            mine = cell == q_cell[k]
            iv = brute_merged(on[mine], off[mine]) if merge else list(zip(on[mine], off[mine]))  # pair level: the intervals as they are; pilot level: merged
            assert cov[k] == any(a <= q_t[k] - D and b >= q_t[k] for a, b in iv)
            iv_t = list(zip(on[mine], off[mine]))  # touched: any interval, merged or not (merging only adds the closed gaps, which a past touching the gap but no interval can see)
            if not merge:
                assert tou[k] == any(a <= q_t[k] and b > q_t[k] - D for a, b in iv_t)


def test_past_straightness_is_one_on_a_straight_route_and_zero_on_a_there_and_back():
    t = np.arange(0, 2001, 100.0)
    # flight 0 (row 0): east at 10 m/s; flight 1 (row 1): east for 1000 s, then back
    x0, y0 = 10 * t, 0 * t
    x1 = np.where(t <= 1000, 10 * t, 10 * (2000 - t))
    key = np.r_[0 * v6.T_KEY + t, 1 * v6.T_KEY + t]
    x, y = np.r_[x0, x1], np.zeros(2 * len(t))
    step = np.r_[0.0, np.hypot(np.diff(x), np.diff(y))]
    step[len(t)] = 0
    tr = (key, x, y, np.cumsum(step), np.array([0.0, 0.0]), np.array([2000.0, 2000.0]))
    s = v6.past_straightness(tr, np.array([0, 1, 1, 1]), np.array([1500.0, 2000.0, 1500.0, 1000.0]), 1000)
    assert s[0] == pytest.approx(1.0) and s[1] == pytest.approx(1.0)  # straight back along the line over [1000, 2000]
    assert s[2] == pytest.approx(0.0, abs=1e-9)  # [500, 1500]: 5000 m out, 5000 m back to the start
    assert s[3] == pytest.approx(1.0)  # [0, 1000]: straight out
    # a past route shorter than MIN_PATH_M has no straightness
    assert np.isnan(v6.past_straightness(tr, np.array([0]), np.array([5.0]), 5)[0])


# --- the placebo reproduces the null of the identification -----------------------------------------------------------------------------------

@needs_placebo
def test_the_placebo_intervals_are_the_surrogate_intervals_of_the_identification_where_the_cap_does_not_bind():
    checked = 0
    for f in sorted(pc.PLACEBO.glob("2*.pkl"))[::40]:
        got = pickle.loads(f.read_bytes())
        old = pickle.loads((pc.IDENT / "days" / f.name).read_bytes())
        if len(old["null_pairs"]) >= 200:
            continue
        assert got["n_pairs"] == len(old["null_pairs"])
        dur = (got["rows"]["off"] - got["rows"]["on"]).to_numpy()[::2]  # the two pilots of an interval are consecutive rows
        assert np.array_equal(np.sort(dur), np.sort(old["null_intervals"]["duration"].to_numpy()))
        checked += 1
    assert checked >= 20


@needs_placebo
def test_the_two_pilots_of_a_placebo_interval_are_the_same_moment_shifted_by_r():
    f = sorted(pc.PLACEBO.glob("2*.pkl"))[500]
    r = pickle.loads(f.read_bytes())["rows"]
    a, b = r.iloc[::2].reset_index(drop=True), r.iloc[1::2].reset_index(drop=True)
    assert len(a) == len(b)
    assert ((a["on"] + a["r"]) == b["on"]).all() and ((a["off"] + a["r"]) == b["off"]).all()
    assert (a["partner_flight_id"] == b["flight_id"]).all() and (b["partner_flight_id"] == a["flight_id"]).all()
    assert (a["r"].abs() >= 245).all()


# --- the labels and the numbers of the JSON ---------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def world():
    ft = v4.flight_table()
    terr = v4.piece_terrain()
    dep = v5.departure_table()
    fl_id, fl_t = v5.itt_departures()
    rows = dep.loc[dep["flight_id"].isin(ft.index), "row"].to_numpy()
    real_frame = v6.real_frame()
    return {"ft": ft, "terr": terr, "res": json.loads(v6.OUT.read_text()), "D": v4.draw_matrix(ft["pilot"].to_numpy(), ft["date"].to_numpy(), flight_id=ft.index.to_numpy()), "dep": dep, "fl": (fl_id, fl_t),
            "route": v5.coarse_routes(rows, len(dep)), "tracks": v6.coarse_tracks(rows, len(dep)), "frame": real_frame, "real": v6.contacts_of(real_frame, ft)}


def first_L(world):
    return int(sorted(k for k in world["res"] if k != "params")[0])


@needs_json
def test_labels_of_the_windows_equal_a_plain_loop_over_the_raw_intervals_of_the_pilot(world):
    L = first_L(world)
    ft = world["ft"]
    U = v6.prepare(v4.read_itt(ft, world["terr"], L), ft, world["dep"], world["route"], world["tracks"], *world["fl"])
    rng = np.random.default_rng(0)
    pick = rng.choice(U.n, 400, replace=False)
    frame = world["frame"]
    byf = {f: g for f, g in frame.groupby("flight_id")}
    for D in v6.D_S:
        cov, tou = world["real"].covered(U.cell[pick], U.utc[pick], D), world["real"].touched(U.cell[pick], U.utc[pick], D)
        for k, i in enumerate(pick):
            g = byf.get(int(U.flight[i]))
            iv = [] if g is None else list(zip(g["on"].to_numpy(), g["off"].to_numpy()))  # pair level: the raw intervals as they are
            assert cov[k] == any(a <= U.utc[i] - D and b >= U.utc[i] for a, b in iv)
            assert tou[k] == any(a <= U.utc[i] and b > U.utc[i] - D for a, b in iv)


@needs_json
def test_a_past_of_tau_star_is_mostly_the_old_group_label_and_a_clean_A_is_never_old_G(world):
    L = first_L(world)
    ft = world["ft"]
    U = v6.prepare(v4.read_itt(ft, world["terr"], L), ft, world["dep"], world["route"], world["tracks"], *world["fl"])
    old = U.label[:, 0]
    D = v6.TAU_STAR_S
    ok = (U.elapsed >= D) & ~np.isnan(U.hour)
    g = world["real"].covered(U.cell, U.utc, D) & ok
    assert (old[g] == 2).mean() > 0.9  # a contact that lasts tau* by t belongs to a kept interval, so to a G stretch (up to the union over partners and the stretch rules)
    a = ~world["real"].touched(U.cell, U.utc, D) & (old != 2) & ok
    assert not (a & (old == 2)).any() and not (a & g).any()


@needs_json
def test_the_weights_are_pre_treatment_and_the_straightness_is_a_ratio(world):
    L = first_L(world)
    ft = world["ft"]
    U = v6.prepare(v4.read_itt(ft, world["terr"], L), ft, world["dep"], world["route"], world["tracks"], *world["fl"])
    assert (U.elapsed > -1).all() and np.nanmax(U.dist) > 1e4 and not np.isnan(U.elapsed).any()
    assert np.isnan(U.dist).mean() < 1e-4  # the two flights of the table without a departure time on the cleaned clock have no distance and leave every variant
    for D in v6.D_S:
        s = v6.past_straightness(world["tracks"], U.row, U.clock, D)
        ok = (U.elapsed >= D) & ~np.isnan(s)
        assert ((s[ok] >= 0) & (s[ok] <= 1 + 1e-9)).all()
        assert ok.sum() > 0.8 * (U.elapsed >= D).sum()  # the straightness exists for most windows


def cells(res):
    for L, per_t in res.items():
        if L == "params":
            continue
        for t, per_d in per_t.items():
            for D, c in per_d.items():
                yield L, t, D, c


@needs_json
def test_counts_and_raw_gap_of_a_cell_recomputed_without_the_engine_of_v6(world):
    L = first_L(world)
    ft, D = world["ft"], world["D"]
    U = v6.prepare(v4.read_itt(ft, world["terr"], int(L)), ft, world["dep"], world["route"], world["tracks"], *world["fl"])
    old = U.label[:, 0]
    base_ok = ~np.isnan(U.hour) & ~np.isnan(U.dist) & ~np.isnan(U.elapsed)
    for Ds in sorted(world["res"][str(L)]["high"], key=int)[:1] + sorted(world["res"][str(L)]["high"], key=int)[-1:]:
        Dd = int(Ds)
        sstr = v6.past_straightness(world["tracks"], U.row, U.clock, Dd)
        ok = base_ok & (U.elapsed >= Dd) & ~np.isnan(sstr)
        t_real = world["real"].touched(U.cell, U.utc, Dd)
        g = world["real"].covered(U.cell, U.utc, Dd)
        a = ~t_real & (old != 2)
        for t in ("lowland", "high"):
            inside = ok & (U.terrain == t)
            ri, oi = v4.paired_idx(U, g & inside, a & inside)
            r = world["res"][str(L)][t][Ds]["real"]
            assert r["counts"]["G_windows"] == len(ri) and r["counts"]["A_windows"] == len(oi)
            assert r["counts"]["flights"] == len(np.intersect1d(U.flight[ri], U.flight[oi]))
            assert r["counts"]["G_windows_before_pairing"] == int((g & inside).sum())
            ag = direct_alpha(U, ri, np.ones(len(ri)), D, int(L))
            aa = direct_alpha(U, oi, np.ones(len(oi)), D, int(L))
            j = list(sums.LAGS[:len(ag)]).index(v4.LAG_KEY[int(L)])
            key = r["alpha"]["full"]["key"]
            for o, obj in enumerate(v4.OBJ_NAMES):
                assert key[obj]["raw"]["gap"]["value"] == pytest.approx(ag[j, o] - aa[j, o], abs=1e-9)


def bracketed(q):
    """The band holds the value (a band with a NaN end, from too few windows, is not checked)."""
    lo, hi = q["band"]
    return not (np.isfinite(lo) and np.isfinite(hi)) or lo - 1e-9 <= q["value"] <= hi + 1e-9


@needs_json
def test_bands_bracket_the_values_and_the_pairing_never_adds_windows(world):
    n = 0
    for L, t, D, c in cells(world["res"]):
        for kind in ("real", "placebo"):
            for v, a in c[kind]["alpha"].items():
                if a and a["key"]:
                    for obj, d in a["key"].items():
                        if obj == "lag":
                            continue
                        q = d["w"]["gap"]
                        assert bracketed(q)
                        n += 1
            tb = c[kind]["turnbacks"].get("full")
            if tb:
                q = tb["w"]["ratio_G_over_A"]
                assert bracketed(q)
        assert c["real"]["counts"]["G_windows"] <= c["real"]["counts"]["G_windows_before_pairing"]
        assert c["placebo"]["counts"]["G_windows"] <= c["placebo"]["counts"]["G_windows_before_pairing"]
    assert n > 0


@needs_json
def test_the_variants_without_straightness_have_more_or_equal_support_and_the_same_pairs(world):
    for L, t, D, c in cells(world["res"]):
        full, nostr = c["real"]["alpha"]["full"], c["real"]["alpha"]["nostr"]
        if full and nostr:
            assert full["counts"]["flights"] == nostr["counts"]["flights"] and full["counts"]["G_windows"] == nostr["counts"]["G_windows"]
            assert full["counts"]["bins"] >= nostr["counts"]["bins"]


@needs_json
def test_the_GrpPast_macros_equal_the_json():
    from analyses.motion.group import numbers_tex as nt
    if not (nt.SRC / nt.V6_FILE).exists():
        pytest.skip("macros read the freeze folder")
    built = dict(nt.build())
    P = json.loads((nt.SRC / nt.V6_FILE).read_text())
    n = 0
    for L in (k for k in P if k != "params"):
        for t, tt in nt.TERR.items():
            for Ds, per in P[L][t].items():
                dd = int(float(Ds) / 60)
                for kind, fam in (("real", "Past"), ("placebo", "PastPl")):
                    q = per[kind]["alpha"]["full"]["key"]["flight"]["w"]["gap"] if per[kind]["alpha"]["full"] and per[kind]["alpha"]["full"].get("key") else None
                    if q:
                        nm = nt.name(fam, "Gap", "Full", dd, L, tt)
                        assert (built[nm]["value"], built[nm + "Lo"]["value"], built[nm + "Hi"]["value"]) == (q["value"], q["band"][0], q["band"][1])
                        n += 1
                    assert built[nt.name(fam, "NFlights", dd, L, tt)]["value"] == per[kind]["counts"]["flights"]
    assert n > 20


# --- the near-miss placebo (near_miss_contacts.py, v6_near.py) ----------------------------------------------------------------------------------

def q(value, lo, hi):
    return {"value": value, "band": [lo, hi]}


def test_a_metric_shows_a_gain_only_when_its_band_excludes_no_effect_on_the_company_side():
    assert vn.shows_gain("alpha_gap", q(0.01, 0.002, 0.02)) is True
    assert vn.shows_gain("alpha_gap", q(0.01, -0.002, 0.02)) is False
    assert vn.shows_gain("alpha_gap", q(-0.01, -0.02, -0.002)) is False  # significant but on the wrong side
    assert vn.shows_gain("C_gap_3km", q(0.02, 0.01, 0.03)) is True
    assert vn.shows_gain("tb_ratio", q(0.93, 0.88, 0.99)) is True and vn.shows_gain("tb_ratio", q(0.93, 0.88, 1.01)) is False
    assert vn.shows_gain("tb_ratio", q(1.05, 1.01, 1.1)) is False
    assert vn.shows_gain("alpha_gap", q(0.0, float("nan"), 0.1)) is None and vn.shows_gain("alpha_gap", None) is None


def fake_comparison(alpha, c3=None, tb=None, flights=500):
    memory = {"2930": {"gap_w": c3}} if c3 else {}
    return {"counts": {"flights": flights}, "alpha": {"key": {"flight": {"w": {"gap": alpha}}}}, "memory": memory, "turnbacks": {"w": {"ratio_G_over_A": tb}} if tb else None}


def test_the_cell_verdict_is_company_when_G_minus_P_keeps_a_gain_and_place_when_only_P_minus_A_reproduces_it():
    none, gain = q(0.0, -0.01, 0.01), q(0.01, 0.003, 0.02)
    company = vn.decide_cell({"GA": fake_comparison(gain), "PA": fake_comparison(none), "GP": fake_comparison(gain)})
    assert company["verdict"] == "company" and company["GP_shows_gain"] and company["enough_support"]
    place = vn.decide_cell({"GA": fake_comparison(gain), "PA": fake_comparison(gain), "GP": fake_comparison(none)})
    assert place["verdict"] == "place" and not place["GP_shows_gain"] and place["PA_gain_metrics"] == ["alpha_gap"]
    nothing = vn.decide_cell({"GA": fake_comparison(none), "PA": fake_comparison(none), "GP": fake_comparison(none, flights=50)})
    assert nothing["verdict"] == "none" and not nothing["enough_support"]
    via_c = vn.decide_cell({"GA": fake_comparison(none), "PA": fake_comparison(none), "GP": fake_comparison(none, c3=gain)})  # any one of the three metrics is enough
    assert via_c["verdict"] == "company"
    via_tb = vn.decide_cell({"GA": fake_comparison(none), "PA": fake_comparison(none), "GP": fake_comparison(none, tb=q(0.9, 0.85, 0.97))})
    assert via_tb["verdict"] == "company"


def test_the_terrain_verdict_counts_the_cells_with_support():
    cell = lambda gp, ga, pa, enough=True: {"decision": {"GP_shows_gain": gp, "GA_gain_metrics": ga, "PA_gain_metrics": pa, "enough_support": enough}}
    res = {"1000": {"high": {"600": cell(True, ["alpha_gap"], []), "1200": cell(False, ["alpha_gap"], ["alpha_gap"]), "2285": cell(True, [], [], enough=False)}}}
    v = vn.terrain_verdict(res, "high")
    assert v["n_cells"] == 2 and v["n_GP_gain"] == 1 and v["n_PA_reproduces_GA_and_GP_none"] == 1 and v["verdict"] == "company"
    res["1000"]["high"]["600"] = cell(False, ["alpha_gap"], ["alpha_gap"])
    assert vn.terrain_verdict(res, "high")["verdict"] == "place"
    res["1000"]["high"]["600"] = cell(False, [], [])
    res["1000"]["high"]["2285"] = cell(False, [], [])  # three cells with support, one of them place: less than half, so unresolved
    assert vn.terrain_verdict(res, "high")["verdict"] == "unresolved"
    assert vn.terrain_verdict(res, "lowland")["verdict"] == "no cell with enough support"


@needs_near
def test_the_near_miss_intervals_are_pairs_of_the_same_moment_shifted_by_r_with_an_offset_of_20_to_60_min():
    offsets = {60 * m for m in nm.OFFSETS_MIN}
    for f in sorted(nm.NEAR.glob("2*.pkl"))[::150]:
        d = pickle.loads(f.read_bytes())
        r = d["rows"]
        if not len(r):
            continue
        a, b = r.iloc[::2].reset_index(drop=True), r.iloc[1::2].reset_index(drop=True)
        assert ((a["on"] + a["r"]) == b["on"]).all() and ((a["off"] + a["r"]) == b["off"]).all()
        assert (a["partner_flight_id"] == b["flight_id"]).all() and (b["partner_flight_id"] == a["flight_id"]).all()
        assert set(a["r"].unique()) <= offsets and (a["on"] < a["off"]).all()
        assert d["n_surrogates"] == 10 * d["n_pairs"]  # 5 offsets, both orders of the pair
        assert d["n_pairs"] <= nm.NEAR_CAP


@needs_near
def test_a_small_date_recomputed_from_the_tracks_equals_the_cache():
    sizes = {}
    for f in sorted(nm.NEAR.glob("2*.pkl"))[::25]:
        d = pickle.loads(f.read_bytes())
        if 8 <= d["n_pairs"] <= 25 and len(d["rows"]):
            sizes[f.stem] = d
    date = sorted(sizes)[0]
    by_date, runs, empty = nm.date_inputs([date])
    p = pc.params()
    got = nm.near_with_times(date, by_date[date], {k: runs[k].get(date, empty) for k in runs}, p)
    assert got["rows"].equals(sizes[date]["rows"]) and got["n_pairs"] == sizes[date]["n_pairs"]
    # the cap and the generator: the pairs are those of contacts.near_pairs, and the rows only name flights of the date
    assert set(got["rows"]["flight_id"]) <= set(by_date[date]["flight_id"].astype(np.int64))  # the archive holds the ids as strings, the cache as int64


@pytest.fixture(scope="module")
def near_world(world):
    return dict(world, near_frame=nm.read_all(), near=v6.contacts_of(nm.read_all(), world["ft"]))


@needs_near_json
def test_P_past_is_a_plain_loop_over_near_miss_intervals_and_G_P_A_are_disjoint(near_world):
    w = near_world
    L = first_L(w)
    ft = w["ft"]
    U = v6.prepare(v4.read_itt(ft, w["terr"], int(L)), ft, w["dep"], w["route"], w["tracks"], *w["fl"])
    old = U.label[:, 0]
    byf = {f: g for f, g in w["near_frame"].groupby("flight_id")}
    byr = {f: g for f, g in w["frame"].groupby("flight_id")}
    pick = np.random.default_rng(1).choice(U.n, 500, replace=False)
    n_p = 0
    for D in vn.v6.D_S:
        t_real = w["real"].touched(U.cell, U.utc, D)
        g = w["real"].covered(U.cell, U.utc, D)
        cov, tou = w["near"].covered(U.cell, U.utc, D), w["near"].touched(U.cell, U.utc, D)
        p = cov & ~t_real & (old != 2)
        a = ~t_real & (old != 2) & ~tou
        assert not (g & p).any() and not (g & a).any() and not (p & a).any()  # three states, never two at once
        assert not (p & (old == 2)).any() and not (a & (old == 2)).any()
        for i in pick:
            f = int(U.flight[i])
            nv = byf.get(f)
            iv = [] if nv is None else list(zip(nv["on"].to_numpy(), nv["off"].to_numpy(), nv["r"].to_numpy()))
            assert cov[i] == any(x <= U.utc[i] - D and y >= U.utc[i] for x, y, _ in iv)  # one interval over the whole past
            assert tou[i] == any(x <= U.utc[i] and y > U.utc[i] - D for x, y, _ in iv)
            if p[i]:
                rv = byr.get(f)
                real_iv = [] if rv is None else list(zip(rv["on"].to_numpy(), rv["off"].to_numpy()))
                assert not any(x <= U.utc[i] and y > U.utc[i] - D for x, y in real_iv)  # P_past is never in real contact over its past
                assert any(x <= U.utc[i] - D and y >= U.utc[i] and 1200 <= r <= 3600 for x, y, r in iv)  # and its covering interval has an offset of 20-60 min
                n_p += 1
    assert n_p > 0


@needs_near_json
def test_counts_and_raw_gaps_of_the_near_miss_cells_recomputed_without_the_engine(near_world):
    w = near_world
    res = json.loads(vn.OUT.read_text())
    L = first_L(w)
    ft, Dm = w["ft"], w["D"]
    U = v6.prepare(v4.read_itt(ft, w["terr"], int(L)), ft, w["dep"], w["route"], w["tracks"], *w["fl"])
    old = U.label[:, 0]
    base_ok = ~np.isnan(U.hour) & ~np.isnan(U.dist) & ~np.isnan(U.elapsed)
    checked = 0
    for Ds in sorted(res[str(L)]["high"], key=int)[:2]:
        Dd = int(Ds)
        sstr = v6.past_straightness(w["tracks"], U.row, U.clock, Dd)
        ok = base_ok & (U.elapsed >= Dd) & ~np.isnan(sstr)
        t_real = w["real"].touched(U.cell, U.utc, Dd)
        g = w["real"].covered(U.cell, U.utc, Dd)
        p = w["near"].covered(U.cell, U.utc, Dd) & ~t_real & (old != 2)
        a = ~t_real & (old != 2) & ~w["near"].touched(U.cell, U.utc, Dd)
        inside = ok & (U.terrain == "high")
        for k, (ref, oth) in {"GA": (g, a), "PA": (p, a), "GP": (g, p)}.items():
            ri, oi = v4.paired_idx(U, ref & inside, oth & inside)
            c = res[str(L)]["high"][Ds][k]
            assert c["counts"]["G_windows"] == len(ri) and c["counts"]["A_windows"] == len(oi)
            assert c["counts"]["flights"] == len(np.intersect1d(U.flight[ri], U.flight[oi]))
            assert c["counts"]["ref_windows_before_pairing"] == int((ref & inside).sum())
            if "alpha" not in c or not len(ri) or not len(oi):
                continue
            ag, aa = direct_alpha(U, ri, np.ones(len(ri)), Dm, int(L)), direct_alpha(U, oi, np.ones(len(oi)), Dm, int(L))
            j = list(sums.LAGS[:len(ag)]).index(v4.LAG_KEY[int(L)])
            for o, obj in enumerate(v4.OBJ_NAMES):
                assert c["alpha"]["key"][obj]["raw"]["gap"]["value"] == pytest.approx(ag[j, o] - aa[j, o], abs=1e-9)
            checked += 1
    assert checked >= 3


@needs_near_json
def test_near_json_bands_bracket_values_decisions_follow_the_stored_bands_and_the_verdict_follows_the_cells():
    res = json.loads(vn.OUT.read_text())
    assert "company" in res["params"]["decision_rule"] and res["params"]["offsets_min"] == list(nm.OFFSETS_MIN)
    for L, t, D, c in cells({k: v for k, v in res.items() if k != "verdict"}):  # `verdict` is the terrain summary, not a cell
        for k in vn.COMPARISONS:
            for name_, quote in vn.metrics(c[k]).items():
                if quote:
                    assert bracketed(quote)
            assert c[k]["counts"]["G_windows"] <= c[k]["counts"]["ref_windows_before_pairing"]
        d = c["decision"]
        redo = vn.decide_cell(c)
        assert redo == d
        gp = [n for n, v in d["flags"]["GP"].items() if v and n in ("alpha_gap", "C_gap_3km", "tb_ratio")]
        assert d["GP_shows_gain"] == bool(gp)
    for t in vn.v4.TERRAINS:
        assert res["verdict"][t] == vn.terrain_verdict({k: v for k, v in res.items() if k not in ("verdict",)}, t)


@needs_near_json
def test_the_GrpNear_macros_equal_the_json():
    from analyses.motion.group import numbers_tex as nt
    if not (nt.SRC / nt.NEAR_FILE).exists():
        pytest.skip("macros read the freeze folder")
    built = dict(nt.build())
    P = json.loads((nt.SRC / nt.NEAR_FILE).read_text())
    n = 0
    for L in (k for k in P if k not in ("params", "verdict")):
        for t, tt in nt.TERR.items():
            for Ds, per in P[L][t].items():
                dd = int(float(Ds) / 60)
                for k in ("GA", "PA", "GP"):
                    assert built[nt.name("Near", k, "NFlights", dd, L, tt)]["value"] == per[k]["counts"]["flights"]
                    a = per[k].get("alpha")
                    if a and a.get("key"):
                        qq = a["key"]["flight"]["w"]["gap"]
                        nme = nt.name("Near", k, "Gap", dd, L, tt)
                        assert (built[nme]["value"], built[nme + "Lo"]["value"], built[nme + "Hi"]["value"]) == (qq["value"], qq["band"][0], qq["band"][1])
                        n += 1
    assert n > 20
    for t, tt in nt.TERR.items():
        assert built[nt.name("Near", "NCellsGPGain", tt)]["value"] == P["verdict"][t]["n_GP_gain"]


@needs_json
def test_the_alone_windows_removed_by_the_stretch_condition_are_the_untouched_windows_with_old_label_G(world):
    """PASTSTRETCH: per terrain and past D, the windows that no contact touches but the stretch label calls G, i.e. the windows the condition `old label at t is not G` takes out of A_past;
    recounted from the windows (a window no contact of the pilot overlaps over [t - D, t], with a defined past straightness, old label G at t) and compared with the JSON and the macros."""
    from analyses.motion.group import numbers_tex as nt
    L = first_L(world)
    ft = world["ft"]
    U = v6.prepare(v4.read_itt(ft, world["terr"], int(L)), ft, world["dep"], world["route"], world["tracks"], *world["fl"])
    old = U.label[:, 0]
    base_ok = ~np.isnan(U.hour) & ~np.isnan(U.dist) & ~np.isnan(U.elapsed)
    built = dict(nt.build()) if (nt.SRC / nt.V6_FILE).exists() else None
    n = 0
    for Ds in world["res"][str(L)]["high"]:
        Dd = int(Ds)
        ok = base_ok & (U.elapsed >= Dd) & ~np.isnan(v6.past_straightness(world["tracks"], U.row, U.clock, Dd))
        t_real = world["real"].touched(U.cell, U.utc, Dd)
        for t, tt in nt.TERR.items():
            inside = ok & (U.terrain == t)
            removed = int((inside & ~t_real & (old == 2)).sum())
            r = world["res"][str(L)][t][Ds]["real"]
            assert r["agreement"]["untouched_but_old_label_G"] == removed
            kept = int((inside & ~t_real & (old != 2)).sum())
            assert kept == r["counts"]["A_windows_before_pairing"]  # the removed windows are on top of the A_past windows
            if built is not None:
                dd = int(float(Ds) / 60)
                assert built[nt.name("PastUntouchedOldG", dd, str(L), tt)]["value"] == removed
                assert built[nt.name("PastUntouchedOldGShare", dd, str(L), tt)]["value"] == pytest.approx(100 * removed / (removed + kept), abs=0.05)
            n += 1
    assert n == 9
