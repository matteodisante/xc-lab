"""Tests of itt_windows.py, v4.py and figures_v4.py: the helpers on tiny synthetic data, then (skipped when the ITT cache, the v3 cache or the JSON are not built) the numbers of
out/relief80_groups_v4.json recomputed directly from the windows by code that does not use the engine of v4.py (explicit loops over the draws, aggregate.stream with scaled sums)."""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion.group import equal_windows as ew  # first: sets MOTION_POPULATION=relief80 before the selection module is read
from analyses.motion.decomposition import aggregate, sums
from analyses.motion.group import itt_windows as itt
from analyses.motion.group import populations as pop
from analyses.motion.group import v3_windows as vw
from analyses.motion.group import v4
from analyses.motion.unified import relief80_common as rc

JSON_OK = v4.OUT.exists()
CACHES_OK = itt.ITT.exists() and len(list(itt.ITT.glob("chunk_*.npz"))) > 200 and vw.V3.exists()
needs_json = pytest.mark.skipif(not (JSON_OK and CACHES_OK), reason="v4 JSON or caches not built")


# --- itt_windows on synthetic data ---------------------------------------------------------------------------------------------------------

def test_start_points_every_step_from_a_up_to_b():
    assert itt.start_points(100.0, 1000.0, 300).tolist() == [100.0, 400.0, 700.0, 1000.0]
    assert itt.start_points(100.0, 999.0, 300).tolist() == [100.0, 400.0, 700.0]


def test_label_at_takes_the_state_of_the_stretch_that_holds_the_fix():
    cuts = [(pop.SOLO, 0, 100, None), (pop.GROUP, 100, 250, None), (pop.SOLO, 250, 300, None)]  # legs share their end fix: the later stretch owns it
    lab = itt.label_at(cuts, np.array([0, 99, 100, 249, 250, 300, 301]), True)
    assert lab.tolist() == [1, 1, 2, 2, 1, 1, 0]
    assert itt.label_at(cuts, np.array([5]), False).tolist() == [0]  # S of a flight without a group is not A
    assert itt.label_at([], np.array([5]), True).tolist() == [0]


def synthetic_flight(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    xy = np.cumsum(rng.normal(0, 8, (n, 2)), 0)
    glide = (np.arange(n) // 60) % 2 == 0
    return [dict(t0=1000.0, xy=xy, glide=glide)]


def test_flight_windows_label_the_start_point_and_ignore_the_state_afterwards():
    found = synthetic_flight()
    shift, t_dep = 0.0, 1000.0
    # viewer clock = file clock - shift: S (solo) 1000-2500, G 2500-5000
    states = {r: (np.array([1000.0, 2500.0]), np.array([2500.0, 5000.0]), np.array([pop.SOLO, pop.GROUP], np.int8), True) for r in itt.RUN_ORDER}
    out, span = itt.flight_windows(found, {0}, shift, t_dep, states, Ls=(1000,), step=300)
    assert span == (1000.0, 4999.0)
    starts = {round(w[1]): w[3][0] for w in out}
    assert starts[1000] == 1 and starts[2200] == 1  # solo until 2500
    assert starts[2800] == 2 and starts[3700] == 2  # group from 2500; 4000 + 1000 > last fix 4999, so 3700 is the last start point
    assert 4000 not in starts
    # a window that starts in A and ends in G (start 2200: 2200-3200) is kept as A: the state afterwards does not matter
    w = [x for x in out if round(x[1]) == 2200][0]
    assert w[3][0] == 1 and len(w[4]) == 1001
    # no window starts later than b - L
    assert max(round(x[1]) for x in out) <= 4999 - 1000
    # a piece that is not in the cache gives no window
    assert itt.flight_windows(found, set(), shift, t_dep, states, Ls=(1000,))[0] is None


def test_windows_need_the_flight_to_last_to_t_plus_L():
    found = synthetic_flight(n=1500)
    states = {r: (np.array([1000.0]), np.array([9000.0]), np.array([pop.SOLO], np.int8), True) for r in itt.RUN_ORDER}
    out, _ = itt.flight_windows(found, {0}, 0.0, 1000.0, states, Ls=(1000,), step=100)
    assert max(round(w[1]) for w in out) + 1000 <= 1000 + 1499
    out2, _ = itt.flight_windows(found, {0}, 0.0, 1000.0, states, Ls=(2000,), step=100)
    assert out2 == []


# --- the engine on synthetic data: against explicit loops -------------------------------------------------------------------------------------

def tiny(seed=1, ncell=40, nwin=300):
    rng = np.random.default_rng(seed)
    cell = rng.integers(0, ncell, nwin)
    D = np.vstack([np.ones(ncell), rng.multinomial(ncell, np.full(ncell, 1 / ncell), size=25).astype(float)])
    ref = rng.random(nwin) < 0.5
    return rng, cell, D, ref


def test_bin_weights_recomputed_in_each_draw_match_a_loop():
    rng, cell, D, ref = tiny()
    nbins = 6
    b = rng.integers(0, nbins, len(cell))
    r, o = np.flatnonzero(ref), np.flatnonzero(~ref)
    w_oth, w_ref, ess, gb, ab = v4.bin_weights(D, cell[r], b[r], cell[o], b[o], nbins)
    for row in range(D.shape[0]):
        u = D[row, cell]
        for k in range(nbins):
            g = u[r][b[r] == k].sum()
            a = u[o][b[o] == k].sum()
            assert gb[row, k] == pytest.approx(g) and ab[row, k] == pytest.approx(a)
            sup = g > 0 and a > 0
            assert w_ref[row, k] == float(sup)
            assert w_oth[row, k] == pytest.approx(g / a if sup else 0.0)
        wi = w_oth[row, b[o]] * u[o]
        assert ess[row, 0] == pytest.approx(wi.sum() ** 2 / (wi ** 2).sum())
        per_flight = np.bincount(cell[o], weights=wi, minlength=D.shape[1])
        assert ess[row, 1] == pytest.approx(per_flight.sum() ** 2 / (per_flight ** 2).sum())


def test_weighted_sums_match_a_loop():
    rng, cell, D, ref = tiny(2)
    X = rng.random((len(cell), 5))
    b = rng.integers(0, 4, len(cell))
    w = rng.random((D.shape[0], 4))
    idx = np.arange(len(cell))
    raw, wt = v4.weighted_sums(lambda i: X[i], idx, cell, b, D, (None, w))
    for row in (0, 7, 25):
        assert raw[row] == pytest.approx(sum(D[row, cell[i]] * X[i] for i in idx))
        assert wt[row] == pytest.approx(sum(w[row, b[i]] * D[row, cell[i]] * X[i] for i in idx))


def test_make_bins_edges_at_the_reference_and_common_classes():
    ref = {"pos": np.linspace(0, 1, 101)}
    oth = {"pos": np.array([0.05, 0.55, 0.95])}
    br, bo, nb, edges = v4.make_bins(ref, oth, [("pos", 10)])
    assert nb == 10 and np.bincount(br).min() >= 9 and np.bincount(br).max() <= 11
    assert bo.tolist() == [0, 5, 9]
    br, bo, nb, _ = v4.make_bins({"pos": ref["pos"], "hour": ref["pos"][::-1]}, {"pos": oth["pos"], "hour": oth["pos"]}, [("pos", 10), ("hour", 3)])
    assert nb == 30 and bo.max() < 30


def test_draws_are_the_pigeonhole_weights_of_relief80_common():
    pilot, date = np.array([1, 1, 2, 3, 3, 3]), np.array(["a", "b", "a", "c", "c", "b"])
    fid = np.array([11, 12, 13, 14, 15, 16])
    D = v4.draw_matrix(pilot, date, n_boot=7, flight_id=fid)
    tw = rc.TwoWay(pd.DataFrame({"pilot": pilot, "date": date, "flight_id": fid}), n_boot=7)
    assert D.shape == (8, 6) and (D[0] == 1).all()
    assert all(np.array_equal(D[b + 1], tw.w(b)) for b in range(7))


def test_alpha_engine_equals_the_chain_of_the_other_path_and_weights_scale_the_sums():
    from analyses.motion.group import matched
    rng, cell, D, ref = tiny(3, ncell=150, nwin=900)
    L = 1000
    K = int((sums.LAGS <= 0.8 * L).sum())
    base = np.cumsum(rng.random((len(cell), 3, K)) + 0.5, 2) * sums.LAGS[:K] ** 1.2
    U = v4.Universe(L=L, flight=cell, cell=cell, sum2=base, npairs=np.broadcast_to(np.maximum(L + 1 - sums.LAGS[:K], 0), (len(cell), K)), K=K)
    idx = np.arange(len(cell))
    b = rng.integers(0, 3, len(cell))
    w = rng.random((D.shape[0], 3)) + 0.5
    Rraw, Rw = v4.weighted_sums(v4.alpha_features(U), idx, cell, b, D, (None, w))
    # the other path: aggregate.stream on the windows (as matched.chain), sums scaled by the weight of the window in row 0 and unscaled
    full = np.zeros((len(cell), 3, len(sums.LAGS)))
    full[:, :, :K] = base
    n_full = np.zeros((len(cell), len(sums.LAGS)), np.int32)
    n_full[:, :K] = U.npairs
    data = {"flight_id": cell, "n": n_full, "T": np.full(len(cell), float(L)), "sum2": full}
    a_other, _, _ = matched.chain(data, cell, D[1:], D.shape[1])
    a_mine = v4.alpha_of_sums(Rraw, len(np.unique(cell)), K)
    assert a_mine is not None and a_other.shape[1] == a_mine.shape[1] >= 3
    np.testing.assert_allclose(a_mine, a_other, rtol=1e-9, atol=1e-12)
    data_w = dict(data, sum2=full * w[0][b][:, None, None])
    a_w, _, _ = matched.chain(data_w, cell, D[:1], D.shape[1])  # row 0 of D is ones: the point estimate
    a_mine_w = v4.alpha_of_sums(Rw, len(np.unique(cell)), K)
    np.testing.assert_allclose(a_mine_w[0], a_w[0], rtol=1e-9, atol=1e-12)


def test_quote_is_the_percentile_band_of_the_draws():
    x = np.r_[5.0, np.arange(100, dtype=float)]
    q = v4.q1(x)
    assert q["value"] == 5.0 and q["band"] == pytest.approx(np.percentile(x[1:], v4.PCT).tolist())


def test_clock_counts_phases_that_start_in_the_window():
    ft = pd.DataFrame({"cell": [0, 1]}, index=pd.Index([10, 20]))
    P = v4.PhaseIndex.__new__(v4.PhaseIndex)
    t = pd.DataFrame({"cell": [0, 0, 0, 0, 1], "t": [0.0, 100.0, 150.0, 400.0, 120.0], "glide": [True, False, True, True, True], "d": [100.0, 50.0, 200.0, 70.0, 30.0]})
    P.key = t["cell"].to_numpy() * 1e6 + t["t"].to_numpy()
    g = t["glide"].to_numpy()
    P.cum = {"n_glide": np.r_[0, np.cumsum(g)], "d_glide": np.r_[0, np.cumsum(t["d"].to_numpy() * g)], "n_climb": np.r_[0, np.cumsum(~g)]}
    c = P.counts(np.array([0.0, 0.0, 1.0]), np.array([50.0, 100.0, 100.0]), 300)
    assert c["n_glide"].tolist() == [1, 1, 1] and c["n_climb"].tolist() == [1, 1, 0] and c["d_glide"].tolist() == [200.0, 200.0, 30.0]
    c = P.counts(np.array([0.0]), np.array([0.0]), 1000)
    assert c["n_glide"].tolist() == [3] and c["d_glide"].tolist() == [370.0]


def test_detectable_length_removes_the_two_chords():
    U = v4.Universe(coarse_len=np.array([2000.0, 6000.0, 9000.0]))
    assert v4.detectable_m(U).tolist() == [0.0, 0.0, 3000.0]


def test_contrast_is_the_difference_of_the_draws_and_the_statement_uses_the_lowland_upper_band():
    rng = np.random.default_rng(0)
    mk = lambda m: {"gap": np.r_[m, rng.normal(m, 0.01, 50)], "room_left": np.r_[m * 10, rng.normal(m * 10, 0.1, 50)]}
    d = {t: {"flight": {"w": mk(m)}} for t, m in (("lowland", 0.002), ("low", 0.01), ("high", 0.02))}
    c = v4.contrasts(d)["flight"]["w"]
    assert c["high-lowland_gap"]["value"] == pytest.approx(0.018)
    assert c["lowland_gap_upper95"] == pytest.approx(np.percentile(d["lowland"]["flight"]["w"]["gap"][1:], v4.PCT[1]))
    assert f"upper {v4.PCT[1]:g}%" in c["statement"]


# --- the numbers of the JSON, recomputed ---------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def world():
    ft = v4.flight_table()
    return {"ft": ft, "terr": v4.piece_terrain(), "res": json.loads(v4.OUT.read_text()), "D": v4.draw_matrix(ft["pilot"].to_numpy(), ft["date"].to_numpy(), flight_id=ft.index.to_numpy())}


def direct_alpha(U, idx, w_window, D, L):
    """alpha* point estimate (lags, objects) of the windows idx with window weights, through aggregate.stream (the other path of the engine)."""
    K = U.K
    full = np.zeros((len(idx), 3, len(sums.LAGS)))
    full[:, :, :K] = U.sum2[idx] * w_window[:, None, None]
    n_full = np.zeros((len(idx), len(sums.LAGS)), np.int32)
    n_full[:, :K] = U.npairs[idx]
    cell = U.cell[idx].astype(int)
    data = {"flight_id": U.flight[idx], "n": n_full, "T": np.full(len(idx), float(L)), "sum2": full}
    M, Mc, _, _, flights = aggregate.stream(["m"], cell, np.empty(0, int), np.inf, aggregate.SUPPORT, D.shape[1], 3, lambda f: data)
    logs = aggregate.chain(M.sum(0, keepdims=True), flights, aggregate.MIN_FLIGHTS, 3)
    return aggregate.alpha_of(logs)[0]


@needs_json
@pytest.mark.parametrize("L", [2000, 4000])
def test_itt_headline_numbers_recomputed(world, L):
    ft, D, res = world["ft"], world["D"], world["res"]
    if str(L) not in res["test1_itt"]["q0.1"]:
        pytest.skip(f"no L = {L} s in the JSON (the extra length is part of the freeze: XC_ITT4000=1)")
    U = v4.read_itt(ft, world["terr"], L)
    ok = ~np.isnan(U.hour)
    g, a = v4.itt_masks(U, "q0.1")
    for t in v4.TERRAINS:
        r = res["test1_itt"]["q0.1"][str(L)][t]
        inside = ok & (U.terrain == t)
        ri, oi = v4.paired_idx(U, g & inside, a & inside)
        assert r["counts"]["G_windows"] == len(ri) and r["counts"]["A_windows"] == len(oi)
        assert r["counts"]["flights"] == len(np.intersect1d(U.flight[ri], U.flight[oi]))
        # raw gap at the key lag
        ag = direct_alpha(U, ri, np.ones(len(ri)), D, L)
        aa = direct_alpha(U, oi, np.ones(len(oi)), D, L)
        j = list(sums.LAGS[:len(ag)]).index(v4.LAG_KEY[L])
        for o, obj in enumerate(v4.OBJ_NAMES):
            assert r["key"][obj]["raw"]["gap"]["value"] == pytest.approx(ag[j, o] - aa[j, o], abs=1e-9)
        # reweighted: bins by hand
        br, bo, nb, _ = v4.make_bins({"pos": U.pos[ri], "hour": U.hour[ri]}, {"pos": U.pos[oi], "hour": U.hour[oi]}, [("pos", 10), ("hour", 3)])
        gcount, acount = np.bincount(br, minlength=nb).astype(float), np.bincount(bo, minlength=nb).astype(float)
        sup = (gcount > 0) & (acount > 0)
        wa = np.where(sup, gcount / np.maximum(acount, 1), 0)[bo]
        wg = sup[br].astype(float)
        keep_g, keep_a = wg > 0, wa > 0
        agw = direct_alpha(U, ri[keep_g], np.ones(keep_g.sum()), D, L)
        aaw = direct_alpha(U, oi[keep_a], wa[keep_a], D, L)
        for o, obj in enumerate(v4.OBJ_NAMES):
            assert r["key"][obj]["w"]["gap"]["value"] == pytest.approx(agw[j, o] - aaw[j, o], abs=1e-9)
            assert r["key"][obj]["w"]["alpha_A"]["value"] == pytest.approx(aaw[j, o], abs=1e-9)
            room = (agw[j, o] - aaw[j, o]) / (1 - aaw[j, o])
            assert r["key"][obj]["w"]["room_left"]["value"] == pytest.approx(room, abs=1e-9)
        # Kish of the window weights u = w * (draw weight 1) at the point estimate
        assert r["ess_A_reweighted"]["windows"]["point"] == pytest.approx(wa.sum() ** 2 / (wa ** 2).sum())
        per_flight = np.bincount(U.cell[oi], weights=wa, minlength=D.shape[1])
        assert r["ess_A_reweighted"]["flights"]["point"] == pytest.approx(per_flight.sum() ** 2 / (per_flight ** 2).sum())
        e = r["ess_A_reweighted"]["windows"]
        assert e["band"][0] <= e["median"] <= e["band"][1]


@needs_json
def test_band_of_a_gap_is_the_percentile_band_of_an_explicit_loop_over_the_draws(world):
    ft, D, res = world["ft"], world["D"], world["res"]
    L, t = 2000, "lowland"
    U = v4.read_itt(ft, world["terr"], L)
    g, a = v4.itt_masks(U, "q0.1")
    inside = ~np.isnan(U.hour) & (U.terrain == t)
    ri, oi = v4.paired_idx(U, g & inside, a & inside)
    rows = []
    for row in range(D.shape[0]):
        ag = direct_alpha(U, ri, D[row, U.cell[ri]], D, L)  # raw: window weight = the weight of its flight
        aa = direct_alpha(U, oi, D[row, U.cell[oi]], D, L)
        rows.append((ag - aa)[list(sums.LAGS[:len(ag)]).index(v4.LAG_KEY[L]), 1])
    rows = np.array(rows)
    k = res["test1_itt"]["q0.1"][str(L)][t]["key"]["flight"]["raw"]["gap"]
    assert k["value"] == pytest.approx(rows[0], abs=1e-9)
    assert k["band"] == pytest.approx(np.percentile(rows[1:], v4.PCT).tolist(), abs=1e-9)


@needs_json
def test_current_design_position_only_reproduces_the_v3_headline_point_estimates(world):
    old = json.loads((v4.HERE / "out" / "relief80_groups_v3.json").read_text())["item2_terrain"]
    for L in v4.LS:
        for t in v4.TERRAINS:
            new = world["res"]["test2_current"][str(L)][t]["position_only"]
            for obj in ("flight", "route"):
                assert new["gap_w"][obj]["value"][list(new["gap_w"][obj]["lags"]).index(v4.LAG_KEY[L])] == pytest.approx(
                    old[str(L)][t]["gap_w"][obj]["at_0.8_L"]["value"], abs=1e-9)
            assert new["counts"]["G_windows"] == old[str(L)][t]["counts"]["G_windows"]


@needs_json
def test_itt_labels_agree_with_the_stretches_of_the_cache(world):
    """A start point of the ITT windows is labelled by the state of its stretch: against the q = 0.1 stretches of the cache (G, A) the labels agree except at stretch ends."""
    m = ew.read_stretches()
    ft = world["ft"]
    U = v4.read_itt(ft, world["terr"], 1000)
    lab = U.label[:, 0]
    # shift: file clock of the stretch t0 is the file clock of the windows
    order = np.lexsort((m["t0"], m["flight_id"]))
    fl, t0, T, P = m["flight_id"][order], m["t0"][order], m["T"][order], m["population"][order]
    rng = np.random.default_rng(0)
    pick = rng.choice(U.n, 4000, replace=False)
    agree = n = 0
    for i in pick:
        lo, hi = np.searchsorted(fl, U.flight[i], "left"), np.searchsorted(fl, U.flight[i], "right")
        inside = (t0[lo:hi] <= U.start[i]) & (U.start[i] < t0[lo:hi] + T[lo:hi])
        if inside.any():
            n += 1
            agree += int(P[lo:hi][inside][0] == lab[i])
    assert n > 1000 and agree / n > 0.97


@needs_json
def test_clock_phase_index_counts_match_a_direct_filter(world):
    ft = world["ft"]
    ph = v4.PhaseIndex(ft)
    U = v4.read_itt(ft, world["terr"], 1000)
    rng = np.random.default_rng(1)
    pick = rng.choice(U.n, 30, replace=False)
    shift = ft["shift"].reindex(U.flight[pick]).to_numpy()
    cnt = ph.counts(U.cell[pick].astype(float), U.start[pick] - shift, 1000)
    raw = pd.read_parquet(v4.PHASES, columns=["flight_id", "kind", "duration", "t_start"], filters=[("flight_id", "in", [int(f) for f in np.unique(U.flight[pick])])])
    for k, i in enumerate(pick):
        d = raw[(raw["flight_id"] == U.flight[i]) & (raw["t_start"] >= U.start[i] - shift[k]) & (raw["t_start"] < U.start[i] - shift[k] + 1000)]
        assert cnt["n_glide"][k] == (d["kind"] == "glide").sum()
        assert cnt["n_climb"][k] == (d["kind"] == "climb").sum()
        assert cnt["d_glide"][k] == d.loc[d["kind"] == "glide", "duration"].sum()


@needs_json
def test_clock_ratio_point_estimate_recomputed(world):
    ft, res = world["ft"], world["res"]
    ph = v4.PhaseIndex(ft)
    L, t = 2000, "high"
    U = v4.read_itt(ft, world["terr"], L)
    g, a = v4.itt_masks(U, "q0.1")
    inside = ~np.isnan(U.hour) & (U.terrain == t)
    ri, oi = v4.paired_idx(U, g & inside, a & inside)
    shift = ft["shift"].reindex(U.flight).to_numpy()
    c = ph.counts(U.cell.astype(float), U.start - shift, L)
    r = res["test5_clock"]["itt"][str(L)][t]["raw"]
    for key, f in (("rate_glide", lambda i: c["n_glide"][i].sum() / (len(i) * L / 3600)), ("rate_climb", lambda i: c["n_climb"][i].sum() / (len(i) * L / 3600)),
                   ("mean_glide", lambda i: c["d_glide"][i].sum() / c["n_glide"][i].sum())):
        assert r[key]["G"]["value"] == pytest.approx(f(ri)) and r[key]["A"]["value"] == pytest.approx(f(oi))
        assert r[key]["ratio_G_over_A"]["value"] == pytest.approx(f(ri) / f(oi))


@needs_json
def test_memory_and_turnback_point_estimates_recomputed(world):
    ft, res = world["ft"], world["res"]
    L, t = 2000, "high"
    U = v4.read_itt(ft, world["terr"], L)
    g, a = v4.itt_masks(U, "q0.1")
    inside = ~np.isnan(U.hour) & (U.terrain == t)
    ri, oi = v4.paired_idx(U, g & inside, a & inside)
    from analyses.motion.model import corr
    Um = (corr.KS * corr.H_M)[itt.u_columns()]
    mem = res["test6_memory"]["memory"][str(L)][t]
    for j, u in enumerate(Um):
        for idx, name in ((ri, "C_G"), (oi, "C_A_raw")):
            ok = (U.dir_cnt[idx, j] > 0) & (U.route_L[idx] >= u / 0.8)
            c = (U.dir_num[idx, j][ok] / U.dir_cnt[idx, j][ok]).sum() / ok.sum()
            if mem[str(int(u))]:
                assert mem[str(int(u))][name]["value"] == pytest.approx(c)
    tb = res["test6_memory"]["turnbacks"][str(L)][t]
    det = np.maximum(U.coarse_len - 6000, 0)
    assert tb["raw"]["rate_per_100km_detectable"]["G"]["value"] == pytest.approx(U.n_tb[ri].sum() / det[ri].sum() * 1e5)
    assert tb["raw"]["rate_per_100km_detectable"]["A"]["value"] == pytest.approx(U.n_tb[oi].sum() / det[oi].sum() * 1e5)
    assert tb["counts"]["turnbacks_G"] == int(U.n_tb[ri].sum()) and tb["counts"]["detectable_km_A"] == pytest.approx(det[oi].sum() / 1e3)
    assert tb["raw"]["difference"]["value"] == pytest.approx(tb["raw"]["rate_per_100km_detectable"]["G"]["value"] - tb["raw"]["rate_per_100km_detectable"]["A"]["value"])


@needs_json
def test_carryover_counts_recomputed(world):
    ft, res = world["ft"], world["res"]
    m = ew.read_stretches()
    plan = dict(np.load(vw.PLAN))
    L, t = 1000, "high"
    U = v4.read_v3(ft, m, plan, L, kinds=(0, 1, 2, 3))
    inside = ~np.isnan(U.hour) & (U.terrain == t)
    ri, oi = v4.paired_idx(U, inside & (U.kind == 1), inside & (U.kind == 2))
    r = res["test3_carryover"][str(L)][t]["before_minus_after"]
    assert r["counts"]["G_windows"] == len(ri) and r["counts"]["A_windows"] == len(oi)
    ag = direct_alpha(U, ri, np.ones(len(ri)), world["D"], L)
    aa = direct_alpha(U, oi, np.ones(len(oi)), world["D"], L)
    j = list(sums.LAGS[:len(ag)]).index(v4.LAG_KEY[L])
    assert r["key"]["flight"]["raw"]["gap"]["value"] == pytest.approx(ag[j, 1] - aa[j, 1], abs=1e-9)
    ri, oi = v4.paired_idx(U, inside & (U.kind == 0) & (U.population == 2), inside & (U.kind == 3))
    r2 = res["test3_carryover"][str(L)][t]["G_minus_A_far"]
    assert r2["counts"]["G_windows"] == len(ri) and r2["counts"]["A_windows"] == len(oi)


@needs_json
def test_terrain_contrasts_are_differences_of_the_terrain_values(world):
    t4 = world["res"]["test4_terrain"]
    for L in v4.LS:
        t1 = world["res"]["test1_itt"]["q0.1"][str(L)]
        c = t4["itt_q0.1"][str(L)]["flight"]["w"]
        assert c["high-lowland_gap"]["value"] == pytest.approx(t1["high"]["key"]["flight"]["w"]["gap"]["value"] - t1["lowland"]["key"]["flight"]["w"]["gap"]["value"])
        assert c["high-lowland_room_left"]["value"] == pytest.approx(t1["high"]["key"]["flight"]["w"]["room_left"]["value"] - t1["lowland"]["key"]["flight"]["w"]["room_left"]["value"])
        cur = world["res"]["test2_current"][str(L)]
        c2 = t4["current"][str(L)]["flight"]["position_length_hour"]
        assert c2["high-lowland_gap"]["value"] == pytest.approx(cur["high"]["position_length_hour"]["key"]["flight"]["w"]["gap"]["value"]
                                                                - cur["lowland"]["position_length_hour"]["key"]["flight"]["w"]["gap"]["value"])


@needs_json
def test_every_reweighted_set_reports_its_ess(world):
    res = world["res"]

    def walk(o, path=""):
        if isinstance(o, dict):
            if "ess_A_reweighted" in o:
                for k, n in (("windows", o["counts"]["A_windows"]), ("flights", o["counts"]["flights"])):
                    e = o["ess_A_reweighted"][k]
                    assert 0 < e["point"] <= n + 1e-6, path
                    assert e["band"][0] <= e["median"] <= e["band"][1], path
            for k, v in o.items():
                walk(v, path + "/" + k)
    for key in ("test1_itt", "test2_current", "test3_carryover", "test5_clock", "test6_memory"):
        walk(res[key], key)


@needs_json
def test_figures_exist():
    from analyses.motion.group import figures_v4 as f4
    for n in ("itt_windows", "memory_itt"):
        for ext in ("pdf", "png"):
            assert (f4.fg.FIGURES / f"{n}.{ext}").exists()


def test_stretch_end_finds_the_stretch_that_holds_the_start():
    m = {"flight_id": np.array([1, 1, 2]), "t0": np.array([0.0, 500.0, 0.0]), "T": np.array([500.0, 300.0, 1000.0])}
    e = v4.stretch_end(m, np.array([1, 1, 1, 1, 2, 3]), np.array([0.0, 499.0, 500.0, 800.0, 999.0, 0.0]))
    assert np.isnan(e[3]) and np.isnan(e[5])
    assert e[:3].tolist() == [500.0, 500.0, 800.0] and e[4] == 1000.0


def test_statement_for_a_non_positive_high_mountain_gap_has_no_ratio():
    rng = np.random.default_rng(0)
    mk = lambda m: {"gap": np.r_[m, rng.normal(m, 0.01, 50)], "room_left": np.r_[m * 10, rng.normal(m * 10, 0.1, 50)]}
    d = {"lowland": {"flight": {"w": mk(0.001)}}, "high": {"flight": {"w": mk(-0.001)}}}
    c = v4.contrasts(d)["flight"]["w"]
    assert c["lowland_upper95_over_high_gap"] is None and "no ratio" in c["statement"]


@needs_json
def test_contained_itt_windows_recomputed(world):
    ft = world["ft"]
    m = ew.read_stretches()
    L, t = 2000, "high"
    U = v4.read_itt(ft, world["terr"], L)
    contained = U.start + L <= v4.stretch_end(m, U.flight, U.start)
    g, a = v4.itt_masks(U, "q0.1")
    inside = ~np.isnan(U.hour) & (U.terrain == t) & contained
    ri, oi = v4.paired_idx(U, g & inside, a & inside)
    r = world["res"]["test1_itt"]["q0.1_contained"][str(L)][t]
    assert r["counts"]["G_windows"] == len(ri) and r["counts"]["A_windows"] == len(oi)
    sh = world["res"]["test1_itt"]["share_contained"][str(L)][t]
    sel = ~np.isnan(U.hour) & (U.terrain == t)
    assert sh["G"] == pytest.approx(contained[g & sel].mean()) and sh["A"] == pytest.approx(contained[a & sel].mean())
    # an independent check of the containment: the window of a contained G start ends inside a G stretch of the cache
    order = np.lexsort((m["t0"], m["flight_id"]))
    fl, t0, T, P = m["flight_id"][order], m["t0"][order], m["T"][order], m["population"][order]
    for i in np.random.default_rng(0).choice(ri, 200, replace=False):
        lo, hi = np.searchsorted(fl, U.flight[i], "left"), np.searchsorted(fl, U.flight[i], "right")
        k = np.flatnonzero((t0[lo:hi] <= U.start[i]) & (U.start[i] + L <= t0[lo:hi] + T[lo:hi]))
        assert len(k) == 1 and P[lo:hi][k[0]] == 2


@needs_json
def test_a_freeze_json_has_1000_draws_95_percent_bands_and_the_extra_length(world):
    """Only for the freeze outputs (XC_FREEZE=1): params and the shape of the bands; the lab JSON is skipped."""
    if not v4.fz.FREEZE:
        pytest.skip("not a freeze run (XC_FREEZE=1)")
    p = world["res"]["params"]
    assert p["n_boot"] == 1000 and p["freeze"] is True and tuple(v4.PCT) == (2.5, 97.5) and "95%" in p["band"]
    assert world["D"].shape[0] == 1001 and set(world["res"]["test1_itt"]["q0.1"]) >= {"1000", "2000"}
    assert world["res"]["test6_memory"]["turnbacks"]["2000"]["high"]["w"]["ratio_G_over_A"]["band"][0] <= world["res"]["test6_memory"]["turnbacks"]["2000"]["high"]["w"]["ratio_G_over_A"]["value"]


def test_itt_windows_is_small_multiples_with_at_most_three_curves_and_readable_text(tmp_path, monkeypatch):
    """Fig. S2 (itt_windows): one row per L, one column per terrain; each panel has at most 3 lines (the zero guide and the weighted curves of design 2 and design 1), every text at least 7 pt."""
    from analyses.motion.group import figures_v4 as f4
    lags = [60.0, 120.0, 240.0, 480.0]
    gap = {"flight": {"lags": lags, "value": [0.0, 0.01, 0.02, 0.03], "lo": [-0.01] * 4, "hi": [0.05] * 4}}
    cell = {"gap_w": gap, "gap_raw": gap}
    res = {"test1_itt": {"q0.1": {str(L): {t: cell for t in ew.TERRAINS} for L in v4.LS_ITT}},
           "test2_current": {str(L): {t: {"position_length_hour": cell, "position_only": cell} for t in ew.TERRAINS} for L in v4.LS_ITT if L != 4000}}
    path = tmp_path / "v4.json"
    path.write_text(json.dumps(res))
    monkeypatch.setattr(v4, "OUT", path)
    fig = f4.itt_windows(save=False)
    axes = fig.axes
    assert len(axes) == 3 * len(v4.LS_ITT)
    for ax in axes:
        assert len(ax.lines) <= 3
        texts = [ax.title, ax.xaxis.label, ax.yaxis.label] + ax.get_xticklabels() + ax.get_yticklabels() + (ax.get_legend().get_texts() if ax.get_legend() else [])
        assert all(t.get_fontsize() >= 7 for t in texts if t.get_text())
    for i, L in enumerate(v4.LS_ITT):  # L = 4000 s has no design 1: the guide and one curve
        assert [len(ax.lines) for ax in axes[3 * i:3 * i + 3]] == [2 if L == 4000 else 3] * 3
    assert len(fig.legends) == 1 and all(t.get_fontsize() >= 7 for t in fig.legends[0].get_texts())
    assert fig.get_size_inches()[0] <= 7.08
    import matplotlib.pyplot as plt
    plt.close(fig)
