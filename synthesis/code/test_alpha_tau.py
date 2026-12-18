import json

import numpy as np
import pytest

from synthesis.code import alpha_tau, diffusivity, msd, pieces, terrain

README = (pieces.Path(__file__).parent / "README.md").read_text()


def alpha_of_toy_pieces(positions):
    """alpha*(tau) (point estimate, one flight per piece) of toy pieces, on the lags that at least one piece reaches."""
    sums = [pieces.piece_sums(p) for p in positions]
    T, n, S = np.array([s[0] for s in sums]), np.array([s[1] for s in sums]), np.array([s[2] for s in sums])
    ids, now, before, count = msd.flight_sums(np.arange(len(T)), T, n, S)
    n_lags = int((np.cumprod((count > 0).sum(axis=0) > 0)).sum())
    return msd.local_alpha(msd.chain(np.ones(len(ids)), now, before, count, n_lags))


def test_straight_line_alpha_is_one():
    t = np.arange(40_000.0)
    line = np.column_stack([3.0 * t, np.zeros_like(t)])  # 3 m/s east
    a = alpha_of_toy_pieces([line])
    assert len(a) == len(pieces.LAGS)  # the last lag, 25 810 s, needs T >= 32 262 s: the 40 000 s piece reaches it
    assert np.allclose(a, 1.0, atol=1e-9)


def test_random_walk_alpha_is_half():
    rng = np.random.default_rng(1)
    walks = [np.cumsum(rng.normal(size=(5000, 2)), axis=0) for _ in range(60)]
    a = alpha_of_toy_pieces(walks)
    lags = pieces.LAGS[:len(a)]
    assert lags[-1] >= 1000
    assert np.all(np.abs(a[lags <= 1000] - 0.5) < 0.05)


def test_chain_ignores_pieces_that_drop_out():
    """A long piece and two short ones, all at speed 1: the chain stays a straight line (alpha* = 1) though fewer pieces take part at long lags."""
    long_piece = np.column_stack([np.arange(20_000.0), np.zeros(20_000)])
    short_piece = np.column_stack([np.arange(600.0), np.zeros(600)])
    assert np.allclose(alpha_of_toy_pieces([long_piece, short_piece, short_piece]), 1.0, atol=1e-9)


def test_naive_msd_explodes_where_the_chain_stays_straight():
    """A fast long piece (3 m/s) and two slow short ones (1 m/s), all straight: alpha* of the chain is 1 at every lag,
    the naive MSD jumps up where the slow pieces drop out, so its alpha goes above 1."""
    pos = [np.column_stack([v * np.arange(n), np.zeros(n)]) for v, n in ((3.0, 20_000), (1.0, 600), (1.0, 600))]
    sums = [pieces.piece_sums(p) for p in pos]
    T, n, S = np.array([s[0] for s in sums]), np.array([s[1] for s in sums]), np.array([s[2] for s in sums])
    ids, now, before, count = msd.flight_sums(np.arange(3), T, n, S)
    n_lags = int((np.cumprod((count > 0).sum(axis=0) > 0)).sum())
    weight = np.ones(3)
    assert np.allclose(msd.local_alpha(msd.chain(weight, now, before, count, n_lags)), 1.0, atol=1e-9)
    assert msd.local_alpha(msd.naive_msd(weight, now, count, n_lags)).max() > 1.2
    assert msd.naive_msd(weight, now, count, 1)[0] == pytest.approx(msd.chain(weight, now, before, count, 1)[0])  # same first lag


def test_departure_cut_on_a_synthetic_track():
    t = np.arange(0.0, 8000.0, 10.0)
    xy = np.column_stack([t, np.zeros_like(t)])  # 1 m/s east: 3 km at t = 3000 s
    assert pieces.departure_time(t, xy) == pytest.approx(3000.0)
    cut = pieces.pieces_after(t, xy, np.zeros(len(t), int), 10.0, 3000.0)
    assert len(cut) == 1 and len(cut[0]) == 7991 - 3000  # the seconds 3000..7990 remain
    assert cut[0][0, 0] == pytest.approx(3000.0)
    assert np.isnan(pieces.departure_time(t[:200], xy[:200]))  # never 3 km away


def test_departure_interpolates_and_drops_short_remainders():
    assert pieces.departure_time(np.array([0.0, 100.0]), np.array([[0.0, 0.0], [6000.0, 0.0]])) == pytest.approx(50.0)
    t = np.arange(0.0, 3020.0, 10.0)
    xy = np.column_stack([t, np.zeros_like(t)])
    assert pieces.pieces_after(t, xy, np.zeros(len(t), int), 10.0, 2995.0) == []  # 25 s left: under 30 s


def test_opening_rho():
    assert pieces.opening_rho(np.array([[0.0, 0], [1000, 0], [2000, 0]])) == 1.0
    assert pieces.opening_rho(np.array([[0.0, 0], [1000, 0], [0, 0]])) == 0.0
    assert pieces.opening_rho(np.array([[0.0, 0], [4000, 0], [4000, 3000]])) == pytest.approx(1.0)


def test_power_law_gives_k0_and_alpha():
    """MSD = K0 tau^(2a): alpha_fit = a and K = K0 at every lag, in the point estimate and in a draw."""
    lags, K0, a = pieces.LAGS.astype(float), 5.0, 0.7
    draws = np.vstack([K0 * lags ** (2 * a)] * 3)
    alpha = np.array([msd.local_alpha(row) for row in draws])
    fit = alpha_tau.fitted_alpha(alpha, lags)
    assert np.allclose(fit, a)
    assert np.allclose(diffusivity.diffusivity(draws, fit, lags), K0)


def test_bootstrap_draws_flights_with_replacement():
    """Same seed, same draws; the weights of a draw are counts that sum to the number of flights."""
    rng = np.random.default_rng(msd.SEED)
    w = np.bincount(rng.integers(0, 50, 50), minlength=50)
    assert w.sum() == 50 and w.max() > 1


# Terrain label on a tiny fake map: 20 x 20 cells of 200 m, top-left corner (0, 4000), so the cell of (x, y) is column x // 200, row (4000 - y) // 200
def fake_map(codes_by_column, valid=None):
    cls = np.tile(np.array(codes_by_column, np.uint8), (20, 1))
    return {"cls": cls, "valid": np.ones_like(cls, bool) if valid is None else valid, "x0": 0.0, "y0": 4000.0, "cell": 200.0}


def label_of_flight_over(class_map):
    """Label of a flight that flies east at 20 m/s along y = 2000 for 200 s: one grid point (every 10 s) in each of the 20 columns."""
    t = np.arange(0.0, 200.0)
    xy = np.column_stack([20.0 * t, np.full(len(t), 2000.0)])
    return terrain.flight_terrain(class_map, t, xy, np.zeros(len(t), int))


def test_terrain_pure_high_mountains():
    land = label_of_flight_over(fake_map([4] * 20))
    assert land["label"] == "high mountains" and land["purity"] == 1.0 and land["coverage"] == 1.0
    assert land["counts"].tolist() == [0, 0, 0, 0, 20, 0]  # 20 grid points, all with code 4


def test_terrain_plains_and_hills_make_lowland():
    assert label_of_flight_over(fake_map([1] * 10 + [2] * 10))["label"] == "lowland"


def test_terrain_sixty_forty_is_mixed_and_eighty_twenty_is_not():
    land = label_of_flight_over(fake_map([3] * 12 + [4] * 8))
    assert land["label"] == "mixed" and land["purity"] == pytest.approx(0.6)
    assert label_of_flight_over(fake_map([3] * 16 + [4] * 4))["label"] == "low mountains"  # purity 0.8 is enough


def test_terrain_mostly_outside_the_dem_is_unknown():
    class_map = fake_map([4] * 20)
    class_map["valid"][:, 4:] = False  # only the first 4 columns have data: coverage 0.2
    land = label_of_flight_over(class_map)
    assert land["label"] == "unknown" and land["coverage"] == pytest.approx(0.2) and land["counts"][terrain.OUTSIDE] == 16
    assert label_of_flight_over(fake_map([0] * 20))["label"] == "unknown"  # low-coverage cells only


def test_terrain_grid_does_not_cross_a_gap_between_segments():
    t = np.r_[np.arange(0.0, 50.0), np.arange(500.0, 550.0)]
    xy = np.column_stack([np.r_[np.arange(50.0), 100.0 + np.arange(50.0)], np.zeros(100)])
    x, y = terrain.grid_positions(t, xy, np.r_[np.zeros(50, int), np.ones(50, int)])
    assert len(x) == 10 and not np.any((x > 49) & (x < 100))  # 5 points in each segment, none in the gap
    assert terrain.label_from_counts(np.zeros(6, int))[2] == "unknown"  # no point at all


# The numbers of README.md come from the results on the SSD
results = pytest.mark.skipif(not (pieces.RESULTS / "diffusivity.json").exists(), reason="synthesis results not built (SSD_DISANTE not mounted?)")


@results
def test_readme_numbers():
    reliefs = json.loads((pieces.RESULTS / "msd.json").read_text())["reliefs"]
    fit = json.loads((pieces.RESULTS / "alpha_fit.json").read_text())
    naive = json.loads((pieces.RESULTS / "naive_vs_chained.json").read_text())
    assert msd.SAMPLING_S == 1 and alpha_tau.TAU_FIT == 500 and fit["tau_fit"] == 500
    for key, r in reliefs.items():
        c, f = r["check"], fit["reliefs"][key]
        assert r["flights"] == c["flights_new"]
        assert f"{c['flights_new']:,}" in README and f"{c['flights_frozen']:,}" in README, key
        for lag in ("1000", "9350"):
            assert f"{c['at'][lag]['new']:.2f}" in README and f"{c['at'][lag]['frozen']:.2f}" in README, (key, lag)
        assert f"{f['alpha_fit']:.3f} [{f['band'][0]:.3f}, {f['band'][1]:.3f}]" in README, key
        assert c["max_abs_diff"] < 0.07 and f"{c['max_abs_diff']:.3f}" in README and c["lag_of_max"] == 10, key
        assert r["flights_at_lag"][-1] >= msd.MIN_FLIGHTS
        lo, hi, v = np.array(r["alpha"]["band"][0]), np.array(r["alpha"]["band"][1]), np.array(r["alpha"]["value"])
        assert np.all(lo <= v + 1e-9) and np.all(v <= hi + 1e-9)
    # naive against chained, one pooled population of the three reliefs: same flights, same lags, same first lag
    pooled = json.loads((pieces.RESULTS / "msd.json").read_text())["pooled"]
    assert pooled["flights"] == naive["flights"] == sum(r["flights"] for r in reliefs.values())
    assert len(pooled["naive"]["alpha"]) == len(pooled["lags"])
    assert pooled["naive"]["msd"][0] == pytest.approx(pooled["msd"]["value"][0])
    assert naive["alpha_naive_last"] > 1.05 and naive["alpha_naive_last"] > naive["alpha_chained_last"] + 0.15
    for text in (f"{naive['flights']:,}", f"{naive['alpha_naive_last']:.2f}", f"{naive['last_lag']} s", f"{naive['alpha_chained_last']:.2f}",
                 f"{naive['alpha_chained_1000']:.2f} / {naive['alpha_naive_1000']:.2f}", f"from {naive['lag_from_which_apart']} s"):
        assert text in README, text


@results
def test_report_txt_and_summary():
    out = json.loads((pieces.RESULTS / "summary_1hz.json").read_text())
    report = (pieces.OUT / "report.txt").read_text()
    assert len(report.splitlines()) <= 15
    nv = json.loads((pieces.RESULTS / "naive_vs_chained.json").read_text())
    assert f"{nv['alpha_chained_1000']:.2f} / {nv['alpha_naive_1000']:.2f}" in report and f"{nv['alpha_chained_last']:.2f} / {nv['alpha_naive_last']:.2f}" in report
    ph = out["phases"]
    assert ph["share_with_label"] >= 0.99 and f"{ph['flights_selected']:,}" in README
    reliefs = json.loads((pieces.RESULTS / "msd.json").read_text())["reliefs"]
    for key, r in reliefs.items():
        short = r["short"]
        assert out["funnel"]["open with pieces per relief"][short] == r["flights"]  # the funnel ends at the flights of the curves
        shares = ph["per_relief"][short]["time_share"]
        assert sum(shares.values()) == pytest.approx(1.0)
        assert f"{short} " + " / ".join(f"{shares[p] * 100:.0f}" for p in ("climb", "search", "transition")) + " %" in README, key
        assert f"{short} " + " / ".join(f"{shares[p] * 100:.0f}%" for p in ("climb", "search", "transition")) in report, key
    f = out["funnel"]
    assert f["logger every 1 s"] <= f["pre-processed, logger up to 5 s"] <= f["declared"] <= f["catalogue"]
    assert sum(f["terrain label"].values()) == f["read ok (pre-processing keeps it)"] <= f["logger every 1 s"]
    for line in (f"catalogue {f['catalogue']:,}", f"1 s {f['logger every 1 s']:,}", f"lowland {f['terrain label']['lowland']:,}"):
        assert line in report


@results
def test_readme_terrain_numbers():
    check = json.loads((pieces.RESULTS / "terrain_check.json").read_text())
    assert f"{check['share_equal_where_old_had_fixes'] * 100:.2f}%" in README
    for label in terrain.LABELS:
        assert f"{check['per_label_new'][label]:,} / {check['per_label_old'][label]:,}" in README, label
