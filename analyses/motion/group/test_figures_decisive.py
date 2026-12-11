"""Tests of figures_decisive.py / decisive_quotes.py and of the slide versions (meetings/2026-12/groups_paper/fig/slide_figures.py): the quotes against the frozen JSON and the macros of
story/groups/groups_numbers.tex, the claims the figures make (one band excluding zero, the strips), and the text sizes. Skipped when the frozen decisive JSON is not there.

    common/memguard.sh 1 uv run pytest analyses/motion/group/test_figures_decisive.py
"""

import importlib.util
import json
import re
from pathlib import Path

import pytest

from analyses.motion.group import decisive_quotes as dq
from analyses.motion.group import figures_decisive as fd

ROOT = Path(__file__).parents[3]
needs_json = pytest.mark.skipif(not (dq.SRC / dq.FILE).exists(), reason="frozen decisive JSON not found")
LS = (1000, 2000, 4000)


@pytest.fixture(scope="module")
def Q():
    return dq.Quotes()


@pytest.fixture(scope="module")
def raw():
    return json.loads((dq.SRC / dq.FILE).read_text())


def macro(name):
    return re.search(r"\\newcommand\{\\" + name + r"\}\{([^}]*)\}", (ROOT / "story/groups/groups_numbers.tex").read_text()).group(1)


@needs_json
def test_a_quote_is_the_json_gap_in_percent_of_the_same_lag_contrast(Q, raw):
    q = Q.t1(1000, "high", "600")
    g, c = raw["t1"]["1000"]["high"]["nopair"]["600"]["gap"], raw["t5"]["contrast"]["710"]["LLminusHM"]["value"]
    assert q["value"] == pytest.approx(100 * g["value"] / c) and q["lo"] == pytest.approx(100 * g["band"][0] / c) and q["hi"] == pytest.approx(100 * g["band"][1] / c)
    assert (round(q["value"], 1), round(q["lo"], 1), round(q["hi"], 1)) == (4.2, 1.0, 7.6)  # the one band that excludes zero, as quoted in the text
    # each L is read at its own lag: a cell stored at another lag is refused
    with pytest.raises(AssertionError):
        Q.cell(raw["t1"]["1000"]["high"]["nopair"]["600"], 2000)


@needs_json
def test_the_quotes_are_the_numbers_of_the_macros(Q, raw):
    g = raw["t1"]["1000"]["high"]["nopair"]["600"]["gap"]
    assert float(macro("GrpDecPastNoPairGapOneZeroOneZeroZeroZeroHM")) == round(g["value"], 3)
    assert float(macro("GrpDecPastNoPairGapOneZeroOneZeroZeroZeroHMHi")) == round(g["band"][1], 3)
    assert float(macro("GrpDecPastNoPairGapOneZeroOneZeroZeroZeroHMLo")) == round(g["band"][0], 3)


@needs_json
def test_exactly_one_of_the_27_headline_cells_excludes_zero(Q):
    cells = {(t, L, D): Q.t1(L, t, D) for t in fd.TERR for L in LS for D in fd.D_ORDER}
    assert len(cells) == 27 and all(cells.values())
    assert [k for k, q in cells.items() if dq.excludes_zero(q)] == [("high", 1000, "600")]


@needs_json
def test_the_strips_hold_the_bands_as_the_text_rounds_them(Q):
    top = {t: max(max(abs(q["lo"]), abs(q["hi"])) for L in LS for q in fd.forest_rows(Q)[(t, L)].values()) for t in fd.TERR}
    assert round(top["lowland"]) <= fd.TENTH and round(top["high"]) <= fd.TENTH  # "within a tenth of the relief contrast"
    assert top["low"] <= fd.SIXTH  # low mountains: 13-15% in the text
    assert 13 <= round(top["low"]) <= 15


@needs_json
def test_the_known_null_rows_are_the_decisive_cells(Q, raw):
    rows = fd.ladder_a_rows(Q)
    assert [(d, L) for d, L, _ in rows] == [("d1c", 1000), ("d1c", 2000), ("d2", 1000), ("d2", 2000)]
    near = rows[0][2]["near"]["t20"]
    c = raw["t5"]["contrast"]["710"]["LLminusHM"]["value"]
    assert near["value"] == pytest.approx(100 * raw["t2"]["1000"]["high"]["d1c"]["near_t20"]["gap"]["value"] / c)
    assert dq.excludes_zero(near) and dq.excludes_zero(rows[2][2]["near"]["t20"]) and dq.excludes_zero(rows[2][2]["near"]["tstar"])  # company impossible, gain with the band above zero
    assert rows[1][2]["plc"]["tstar"] is None  # a missing estimate is None, never drawn


@needs_json
def test_no_band_of_the_ladder_is_cut_and_every_d_is_visible_on_white(Q):
    lo, hi = fd.LADDER_A_XLIM
    qs = [q for _, _, cells in fd.ladder_a_rows(Q) for per_tau in cells.values() for q in per_tau.values() if q]
    assert len(qs) == 21 and min(q["lo"] for q in qs) > lo and max(q["hi"] for q in qs) < hi
    qb = [Q.t1(L, "high", D) for L in (1000, 2000, 4000) for D in fd.D_ORDER]
    assert min(q["lo"] for q in qb) > fd.LADDER_B_XLIM[0] and max(q["hi"] for q in qb) < fd.LADDER_B_XLIM[1]
    lum = [sum(fd.d_color(D)) / 3 for D in fd.D_ORDER]  # light to dark, and even the lightest well below white
    assert lum[0] > lum[1] > lum[2] and lum[0] < 0.65


@needs_json
def test_near_miss_contrasts_are_read_at_1500_s(Q, raw):
    for label in ("near_all", "near_past"):
        for D in ("600", "1200"):
            for c in ("GA", "PA", "GP"):
                assert raw["t4"]["2000"]["high"][label][D][c]["lag"] == 1500
                assert Q.t4(label, D, c)["value"] == pytest.approx(100 * raw["t4"]["2000"]["high"][label][D][c]["gap"]["value"] / raw["t5"]["contrast"]["1500"]["LLminusHM"]["value"])


@needs_json
def test_paper_figures_have_text_of_7_pt_at_the_two_column_width(Q, tmp_path, monkeypatch):
    sizes = {}
    real_save = fd.save

    def spy(fig, name, out=None, png=True):
        sizes[name] = (fd.min_font(fig), fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * fd.PAD_IN)
        real_save(fig, name, tmp_path)

    monkeypatch.setattr(fd, "save", spy)
    for draw in (fd.design_ladder, fd.bounds_forest, fd.near_miss):
        draw(Q)
    assert set(sizes) == {"design_ladder", "bounds_forest", "near_miss"}
    for name, (font, width_in) in sizes.items():
        assert width_in <= 3.7, name  # drawn at about the 3.4 in column, so the one-column versions (0.72-0.8 of 7.08 in) only enlarge it
        assert font * 3.4 / width_in >= 7.0, name
        assert (tmp_path / f"{name}.pdf").exists()


@needs_json
def test_slide_figures_keep_14_pt_after_the_deck_scales_them(Q, monkeypatch):
    spec = importlib.util.spec_from_file_location("slide_figures", ROOT / "meetings/2026-12/groups_paper/fig/slide_figures.py")
    sf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sf)
    saved = []
    monkeypatch.setattr(fd, "save", lambda fig, name, out=None, png=True: (saved.append(name), __import__("matplotlib.pyplot").pyplot.close(fig)))
    for draw in (sf.design_ladder, sf.bounds_forest, sf.near_miss):
        draw(Q)  # fits() asserts the smallest text is >= 14 pt once scaled to the frame
    assert saved == ["design_ladder_slide", "bounds_forest_slide", "near_miss_slide"]
