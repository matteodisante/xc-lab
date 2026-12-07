import json
import re

import numpy as np
import pytest

from analyses.motion.decomposition import run_objects, selection
from analyses.motion.durations import msd, phase_msd

G, S, C = 0, 1, 2


def coded(*parts):
    """A code array from (label, length) parts."""
    return np.concatenate([np.full(n, c) for c, n in parts])


def test_straight_run_is_ballistic():
    v, n = 7.0, 400
    pos = np.c_[v * np.arange(n), np.zeros(n)]
    deltas = np.array([1, 10, 100, 399])
    m = msd.msd(pos, deltas)
    assert m == pytest.approx(v**2 * deltas**2, rel=1e-9)
    r = {"delta": deltas.tolist(), "msd": m.tolist(), "runs": [500] * 4}
    assert phase_msd.speed(r) == pytest.approx(v)
    assert phase_msd.alpha(r, 10) == pytest.approx(1.0)


def test_net_speed_of_a_straight_run_and_of_a_circle():
    v = 6.0
    # a run passes when it does not touch the piece ends (NaN of the smoothing): pad with 10 s of search on both sides
    code = coded((S, 10), (G, 400), (S, 10))
    straight = np.c_[v * np.arange(420), np.zeros(420)]
    assert phase_msd.piece_msds(straight, code)[1][4] == pytest.approx(v)
    # whole turns of 25 s over 400 s: the last fix of the run is the first, so the chord is zero
    t = np.arange(420)
    circle = 40.0 * np.c_[np.cos(2 * np.pi * t / 25), np.sin(2 * np.pi * t / 25)]
    assert phase_msd.piece_msds(circle, coded((S, 9), (C, 401), (S, 10)))[1][4] == pytest.approx(0.0, abs=1e-9)


def test_circle_is_bounded():
    radius, period = 40.0, 25
    t = np.arange(600)
    pos = radius * np.c_[np.cos(2 * np.pi * t / period), np.sin(2 * np.pi * t / period)]
    m = msd.msd(pos, np.arange(1, 300))
    assert m.max() <= 4 * radius**2 * (1 + 1e-9)
    # whole turns: MSD(D) = 2 R^2 (1 - cos(2 pi D / period))
    assert m == pytest.approx(2 * radius**2 * (1 - np.cos(2 * np.pi * np.arange(1, 300) / period)), rel=1e-6, abs=1e-6)


def test_runs_are_maximal_stretches():
    runs = phase_msd.runs_of(coded((G, 3), (S, 2), (C, 4), (G, 1)))
    assert runs == [(G, 0, 3), (S, 3, 5), (C, 5, 9), (G, 9, 10)]


def test_break_joins_search_climb_search_between_two_glides():
    runs = phase_msd.runs_of(coded((G, 5), (S, 3), (C, 4), (S, 2), (G, 6)))
    assert phase_msd.breaks_of(runs) == [(5, 14)]


def test_breaks_never_cross_a_glide_or_touch_a_piece_end():
    # the stretch before the first glide and after the last one are not breaks; two breaks are two
    code = coded((C, 4), (G, 5), (S, 3), (C, 3), (G, 5), (C, 2), (G, 4), (S, 5))
    runs = phase_msd.runs_of(code)
    found = phase_msd.breaks_of(runs)
    assert found == [(9, 15), (20, 22)]
    for a, b in found:
        assert (code[a:b] != G).all() and code[a - 1] == G and code[b] == G
    assert phase_msd.breaks_of(phase_msd.runs_of(coded((G, 5), (S, 4)))) == []
    assert phase_msd.breaks_of(phase_msd.runs_of(coded((G, 5), (G, 4)))) == []


def test_piece_msds_selection_rules():
    # one long glide, then a break of 200 s (search + climb), then a glide, straight at 10 m/s
    code = coded((G, 300), (S, 100), (C, 100), (G, 300))
    xy = np.c_[10.0 * np.arange(len(code)), np.zeros(len(code))]
    got = phase_msd.piece_msds(xy, code)
    kinds = [(k, n, v is not None) for k, n, f, v, w in got]
    # glide 1 touches the start of the piece (NaN of the smoothing), glide 2 the end; search and climb are 100 s (not longer
    # than msd.MIN_FIXES); the break of 200 s between the glides passes
    assert kinds == [("glide", 300, False), ("search", 100, False), ("climb", 100, False), ("glide", 300, False), ("break", 200, True)]
    brk = got[-1][3]
    assert got[-1][4] == pytest.approx(10.0)  # the chord of a straight break over its duration
    assert brk[0] == pytest.approx(100.0, rel=1e-6) and np.isnan(brk[-1])


FIGURE = phase_msd.STORY / "figures" / "phase_msd.pdf"
saved = pytest.mark.skipif(not (phase_msd.OUT / "phase_msd.json").exists(), reason="run phase_msd.py first")
MACROS = phase_msd.STORY / "generated" / "phase_msd_macros.tex"


@saved
def test_macros_equal_the_json():
    res = json.loads((phase_msd.OUT / "phase_msd.json").read_text())
    written = dict(re.findall(r"\\newcommand\{\\pm(\w+)\}\{(.*)\}", MACROS.read_text()))
    assert written == phase_msd.macros(res)
    k = res["kinds"]
    for kind in phase_msd.KINDS:
        K = kind.capitalize()
        r = k[kind]
        assert written[f"{K}Speed"] == f"{np.sqrt(r['msd'][list(r['delta']).index(1)]):.1f}"
        assert written[f"{K}Net"] == f"{res['net_speed'][kind]['median']:.1f}"
        assert written[f"{K}Runs"] == f"{res['counts'][kind]['n_pass']:,}".replace(",", "\\,")
        d, s = msd.slopes(r)
        for name, lag in phase_msd.LEVELS.items():
            assert written[f"{K}Alpha{name}"] == f"{np.interp(np.log(lag), np.log(d), s) / 2:.2f}"
    for name, lag in phase_msd.MACRO_LAGS.items():
        q = phase_msd.msd_at(k["glide"], lag) / phase_msd.msd_at(k["break"], lag)
        assert float(written[f"Ratio{name}"]) == pytest.approx(q, rel=0.06)


@saved
def test_counts_and_shares_are_consistent():
    res = json.loads((phase_msd.OUT / "phase_msd.json").read_text())
    c = res["counts"]
    assert sum(c[k]["time_all_share"] for k in ("glide", "search", "climb")) == pytest.approx(1.0)
    for k in phase_msd.KINDS:
        assert c[k]["n_pass"] <= c[k]["n_long"] <= c[k]["n_all"]
        assert res["kinds"][k]["n_runs"] == c[k]["n_pass"]
    assert c["break"]["time_all_share"] <= 1 - c["glide"]["time_all_share"] + 1e-9


on_disk = pytest.mark.skipif(not (run_objects.CACHE.exists() and selection.TRACKS.exists()), reason="SSD_DISANTE or SSD_DATA is not mounted")


@on_disk
def test_glide_mask_and_pieces_match_the_decomposition():
    """The pieces I label are those of the cache, and my glide codes are the glide flags of pieces.flight_pieces."""
    from analyses.motion.decomposition import pieces

    keep, _ = phase_msd.kept_pieces()
    table, _ = selection.candidates()
    rows = table[table["flight_id"].isin(keep)].head(6)
    runs = run_objects.read_runs(rows)
    for row in rows.itertuples():
        mine = phase_msd.flight_runs(row, runs[row.flight_id], keep[int(row.flight_id)])
        ref, _, _ = pieces.flight_pieces(selection.TRACKS / row.path, row.sampling_s, row.shift, runs[row.flight_id])
        ref = {(p["segment"], p["t0"]): p for p in ref if (p["segment"], p["t0"]) in keep[int(row.flight_id)]}
        assert {(s, t) for s, t, _, _ in mine} == set(ref)
        for s, t, xy, code in mine:
            assert (code == G).tolist() == ref[(s, t)]["glide"].tolist()
            assert np.array_equal(xy, ref[(s, t)]["xy"])
