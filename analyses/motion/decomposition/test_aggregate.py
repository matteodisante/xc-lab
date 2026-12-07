import numpy as np
import pandas as pd
from scipy.stats import norm

from analyses.motion.decomposition import aggregate as ag
from analyses.motion.decomposition import sums, twoway
from analyses.motion.decomposition.objects import OBJECTS

LAGS = sums.LAGS
K, O, Q = len(LAGS), len(OBJECTS), len(sums.Q)


def write_chunks(folder, lengths, flight_of, pilot_of, block_of, msd, mq, hist=None, per_chunk=4, glides=None, label=None):
    """Chunk files of synthetic pieces: lengths N (s), the flight, pilot and block of each, the per-piece MSD msd
    (P, O, K) and mean moments mq (P, O, Q, K) at every lag (used where the piece reaches the lag), the histograms,
    the number of glides of each piece (one by default), the `range` label of each piece (none by default)."""
    lengths = np.asarray(lengths)
    glides = np.ones(len(lengths), int) if glides is None else np.asarray(glides)
    n = np.where(LAGS[None, :] <= lengths[:, None] - 1, lengths[:, None] - LAGS[None, :], 0)
    sum2 = n[:, None, :] * msd
    sumq = n[:, None, None, :] * mq
    files = []
    for c, a in enumerate(range(0, len(lengths), per_chunk)):
        s = slice(a, a + per_chunk)
        z = dict(flight_id=np.asarray(flight_of)[s], piece=np.arange(len(lengths))[s], pilot=np.asarray(pilot_of)[s],
                 date=np.full(len(lengths), "2024-07-01")[s], block=np.asarray(block_of)[s], n_glides=glides[s],
                 T=(lengths[s] - 1).astype(float), n=n[s].astype(np.int32), sum2=sum2[s], sumq=sumq[s],
                 hist=(hist[s] if hist is not None else np.ones((len(lengths[s]), O, len(sums.HIST_TAUS), sums.N_BINS), np.int32)))
        if label is not None:
            z["range"] = np.asarray(label)[s]
        files.append(folder / f"chunk_{c:05d}.npz")
        np.savez(files[-1], **z)
    return files


def random_pieces(rng, P=24):
    lengths = np.r_[rng.integers(300, 3000, P - 6), rng.integers(4000, 9000, 6)]
    rng.shuffle(lengths)
    flight = np.arange(P) // 2  # two pieces per flight, flights do not cross chunks of 4
    pilot = np.array(list("abcdef"))[rng.integers(0, 6, P // 2)][flight]
    block = rng.integers(0, 5, P // 2)[flight]
    return lengths, flight, pilot, block, rng.lognormal(3, 1, (P, O, K)), rng.lognormal(0, 1, (P, O, Q, K))


def reference_chain(m, ok, i):
    """The chain of groups/cohorts.chained for object i: m (P, O, K) the MSD of each piece, ok (P, K) the pieces that
    enter each lag."""
    first = m[ok[:, 0], i, 0].mean()
    out = [first]
    for k in range(K - 1):
        keep = ok[:, k + 1]
        if keep.sum() == 0:
            break
        out.append(out[-1] * m[keep, i, k + 1].mean() / m[keep, i, k].mean())
    return np.array(out)


def test_chain_is_the_chain_index_of_groups(tmp_path):
    rng = np.random.default_rng(1)
    lengths, flight, pilot, block, msd, mq = random_pieces(rng)
    files = write_chunks(tmp_path, lengths, flight, pilot, block, msd, mq)
    for support in (1.0, 0.8):  # a piece enters the lag tau when T >= tau / support
        ok = (lengths[:, None] - 1) >= LAGS[None, :] / support
        res = ag.aggregate(files, pd.Series(dtype=str), size=50, min_flights=3, support=support)
        for i, name in enumerate(OBJECTS):
            want = reference_chain(msd, ok, i)
            got = np.array(res["chain"]["msd"][name]["value"])
            flights = np.array(res["chain"]["flights"])
            assert (flights >= 3).all() and len(got) < K  # stops where fewer than 3 flights reach the lag
            assert np.allclose(got, want[:len(got)], rtol=1e-9)


def test_a_cell_with_weight_zero_leaves_its_pieces_out(tmp_path):
    rng = np.random.default_rng(2)
    lengths, flight, pilot, block, msd, mq = random_pieces(rng)
    files = write_chunks(tmp_path, lengths, flight, pilot, block, msd, mq)
    meta = ag.read_meta(files)
    b, _ = ag.fill_blocks(meta, pd.Series(dtype=str))
    cell, _, _ = ag.cells(meta, b)
    cohort = np.unique(cell[meta["T"] >= ag.COHORT_S])
    M, Mc, _, _, flights = ag.stream(files, cell, cohort, support=1.0)
    w = np.ones((1, M.shape[0]))
    w[0, cell[0]] = 0
    R = np.vstack([np.ones(M.shape[0]) @ M, w @ M])
    logs = ag.chain(R, flights, min_flights=1)
    keep = cell != cell[0]
    ok = (lengths[:, None] - 1) >= LAGS[None, :]
    for i in range(O):
        want = reference_chain(msd[keep], ok[keep], i)
        assert np.allclose(10 ** logs[1, :len(want), i], want[:logs.shape[1]], rtol=1e-9)


def test_pieces_without_a_glide_are_left_out_and_counted(tmp_path):
    rng = np.random.default_rng(6)
    lengths, flight, pilot, block, msd, mq = random_pieces(rng)
    glides = np.where(rng.random(len(lengths)) < 0.3, 0, 2)
    glides[:2] = 1  # at least some pieces on both sides
    files = write_chunks(tmp_path, lengths, flight, pilot, block, msd, mq, glides=glides)
    res = ag.aggregate(files, pd.Series(dtype=str), size=50, min_flights=3)
    keep = glides >= ag.MIN_GLIDES
    ok = ((lengths[:, None] - 1) >= LAGS[None, :] / ag.SUPPORT) & keep[:, None]
    assert res["dropped"]["pieces"] == (~keep).sum() and res["counts"]["pieces"] == keep.sum()
    assert np.isclose(res["dropped"]["time_share"], (lengths[~keep] - 1).sum() / (lengths - 1).sum())
    for i, name in enumerate(OBJECTS):
        got = np.array(res["chain"]["msd"][name]["value"])
        assert np.allclose(got, reference_chain(msd, ok, i)[:len(got)], rtol=1e-9)


def test_the_opening_splits_the_pieces_in_two_chains(tmp_path):
    rng = np.random.default_rng(7)
    P = 60
    lengths = rng.integers(2000, 9000, P)
    flight, pilot, block = np.arange(P) // 2, np.array(list("abcdef"))[rng.integers(0, 6, P // 2)][np.arange(P) // 2], rng.integers(0, 5, P // 2)[np.arange(P) // 2]
    msd, mq = rng.lognormal(3, 1, (P, O, K)), rng.lognormal(0, 1, (P, O, Q, K))
    files = write_chunks(tmp_path, lengths, flight, pilot, block, msd, mq, per_chunk=6)
    opening = rng.random(P)
    pd.DataFrame({"flight_id": flight, "piece": np.arange(P), "opening": opening}).sample(frac=1, random_state=0).to_parquet(tmp_path / "o.parquet")
    res = ag.aggregate(files, pd.Series(dtype=str), size=50, min_flights=3, openings_path=tmp_path / "o.parquet")
    ok = (lengths[:, None] - 1) >= LAGS[None, :] / ag.SUPPORT
    for name, sel in (("open", opening > ag.OPEN_MIN), ("closed", opening <= ag.OPEN_MIN)):
        part = res["opening"][name]
        for i, obj in enumerate(OBJECTS):
            if obj not in part["alpha"]:
                continue
            want = reference_chain(msd, ok & sel[:, None], i)
            got = np.log10(want[:len(part["lags"])])
            x = ag.local_weights(np.array(part["lags"]))
            assert np.allclose(part["alpha"][obj]["value"], 0.5 * x @ got)
    assert np.isclose(res["opening"]["cohort_closed_share"], (opening[lengths - 1 >= ag.COHORT_S] <= ag.OPEN_MIN).mean())


def test_local_weights_are_the_local_slope_of_groups():
    lags = LAGS[:30]
    rng = np.random.default_rng(3)
    y = np.cumsum(rng.normal(0.2, 0.05, len(lags)))
    got = 0.5 * ag.local_weights(lags) @ y
    x = np.log10(lags)
    want = []
    for c in x:  # groups/tamsd.local_h on log10 MSD = y
        near = np.abs(x - c) <= 0.25 + 1e-9
        if near.sum() < 3:
            near = np.isin(np.arange(len(x)), np.argsort(np.abs(x - c), kind="stable")[:3])
        want.append(np.polyfit(x[near], y[near], 1)[0] / 2)
    assert np.allclose(got, want)


def test_power_law_gives_alpha_h_and_zeta_exactly(tmp_path):
    """Every piece has MSD = a_p tau^(2 H_o) and mean moments b_p tau^(q H_o): alpha* = H = H_o, zeta(q) = q H_o."""
    rng = np.random.default_rng(4)
    P, H_o = 12, np.array([0.9, 0.8, 0.7, 0.6, 0.95])
    lengths = rng.integers(4000, 9000, P)
    scale = rng.lognormal(0, 0.5, (P, 1, 1))
    msd = scale * LAGS[None, None, :] ** (2 * H_o[None, :, None])
    mq = scale[:, :, None] * LAGS[None, None, None, :] ** (np.array(sums.Q)[None, None, :, None] * H_o[None, :, None, None])
    flight = np.arange(P)
    files = write_chunks(tmp_path, lengths, flight, np.array(list("abcd"))[flight % 4], flight % 3, msd, mq)
    res = ag.aggregate(files, pd.Series(dtype=str), size=50, min_flights=3)
    for i, name in enumerate(OBJECTS):
        assert np.allclose(res["chain"]["alpha"][name]["value"], H_o[i])
        assert np.isclose(res["window"]["H"][name]["value"], H_o[i])
        assert np.allclose(res["zeta"]["zeta"][name]["value"], np.array(sums.Q) * H_o[i])
        assert np.isclose(res["zeta"]["H"][name]["value"], H_o[i])
        assert np.allclose(res["zeta"]["dev"][name]["value"], 0, atol=1e-9)
    assert np.allclose(res["clock"]["product"]["value"], H_o[2] * H_o[3])  # alpha*_route x h, with h = alpha*_clock
    assert np.allclose(res["clock"]["h"]["value"], H_o[3])


def test_window_starts_at_60_and_ends_where_the_chain_ends(tmp_path):
    rng = np.random.default_rng(5)
    lengths, flight, pilot, block, msd, mq = random_pieces(rng)
    files = write_chunks(tmp_path, lengths, flight, pilot, block, msd, mq)
    res = ag.aggregate(files, pd.Series(dtype=str), size=50, min_flights=3)
    w = res["window"]
    assert w["lags"][0] == 60 and w["lags"][-1] == w["end"] == res["chain"]["lags"][-1]
    assert (np.array(res["chain"]["flights"]) >= 3).all()


def test_blocks_outside_the_run_by_site_day_then_day_then_alone():
    meta = {"flight_id": np.array([1, 2, 3, 4, 5, 6]), "block": np.array([7, -1, -1, -1, -1, -1]),
            "date": np.array(["d1", "d1", "d1", "d1", "d2", ""])}
    takeoff = pd.Series({1: "Annecy", 2: "Annecy ", 3: " annecy", 4: "", 5: "", 6: ""})
    block, kind = ag.fill_blocks(meta, takeoff)
    assert block[0] == 7 and kind.tolist() == [0, 1, 1, 2, 2, 3]
    assert block[1] == block[2] > 7  # one site, one day: one block, ignoring case and spaces
    assert len({block[1], block[3], block[4], block[5]}) == 4  # site-day, day d1, day d2, alone


def test_cells_are_the_pilot_block_pairs():
    meta = {"pilot": np.array(["a", "a", "b", "b", "a"])}
    cell, pilot, block = ag.cells(meta, np.array([5, 9, 5, 5, 5]))
    assert cell[0] == cell[4] and cell[2] == cell[3] and len(set(cell)) == 3 == len(pilot) == len(block)
    assert pilot.max() == 1 and block.max() == 1  # dense codes


def test_collapse_sees_a_scaling_and_a_wrong_exponent():
    H = 0.8
    edges = sums.HIST_LO + sums.HIST_W * np.arange(sums.N_BINS + 1)
    taus = np.array(sums.HIST_TAUS, float)
    hist = np.array([np.diff(norm.cdf(edges - H * np.log10(t), 0.3, 0.25)) for t in taus])  # x = H log10 tau + N(0.3, 0.25)
    hist = hist / hist.sum(1, keepdims=True)
    good, bad = ag.collapse(hist, H), ag.collapse(hist, 0.4)
    assert good["ks"] < 0.03 and good["sup_density"] < 0.1
    assert bad["ks"] > 0.3
    assert len(good["density"]) == len(taus) and np.isclose(np.trapezoid(good["density"][0], good["x"]), 1, atol=0.02)


def test_zeta_is_fitted_up_to_one_hour_on_a_longer_cohort():
    zl = LAGS[LAGS <= 12500]
    x = np.log10(zl)
    q = np.array(sums.Q)
    log_s = np.where(x <= np.log10(ag.H_END_S), 0.8 * x, 0.8 * np.log10(ag.H_END_S) + 0.3 * (x - np.log10(ag.H_END_S)))
    Rc = np.ones((1, 1 + 2 * Q * len(zl)))
    Rc[0, 1:] = (10 ** (q[None, :, None] * log_s[None, None, :] * np.ones((2, 1, 1)))).ravel()
    zeta, got = ag.structure(Rc, cohort_s=12500, n_objects=2)
    assert got.shape[-1] == len(zl)
    assert np.allclose(zeta[0], q[None, :] * 0.8)


def test_collapse_lags_stop_at_the_cohort_lag():
    assert ag.hist_taus(3600) == (60, 300, 1200, 3600)
    assert ag.hist_taus(12500) == sums.HIST_TAUS


def test_subset_is_the_aggregation_of_its_pieces_alone(tmp_path):
    rng = np.random.default_rng(11)
    P = 48
    lengths = rng.integers(2000, 9000, P)
    flight = np.arange(P) // 2
    pilot = np.array(list("abcdefgh"))[rng.integers(0, 8, P // 2)][flight]
    block = rng.integers(0, 6, P // 2)[flight]
    msd, mq = rng.lognormal(3, 1, (P, O, K)), rng.lognormal(0, 1, (P, O, Q, K))
    label = np.array(["plain/Normandy", "plain/other", "hill/East"])[rng.integers(0, 3, P // 2)][flight]
    (tmp_path / "all").mkdir()
    (tmp_path / "plain").mkdir()
    files = write_chunks(tmp_path / "all", lengths, flight, pilot, block, msd, mq, per_chunk=6, label=label)
    sel = np.flatnonzero(np.char.startswith(label, "plain/"))
    alone = write_chunks(tmp_path / "plain", lengths[sel], flight[sel], pilot[sel], block[sel], msd[sel], mq[sel], per_chunk=6)
    res = ag.aggregate(files, pd.Series(dtype=str), size=50, min_flights=3, subset="plain")
    ref = ag.aggregate(alone, pd.Series(dtype=str), size=50, min_flights=3)
    assert res["counts"]["pieces"] == len(sel) == ref["counts"]["pieces"] and res["dropped"]["cache_pieces"] == len(sel)
    for name in OBJECTS:
        for k in ("value", "band"):
            assert np.allclose(res["chain"]["alpha"][name][k], ref["chain"]["alpha"][name][k])
    assert res["selection"]["subset"] == "plain"
    assert "selection" not in ag.aggregate(files, pd.Series(dtype=str), size=50, min_flights=3)  # the mountain output has no new key
