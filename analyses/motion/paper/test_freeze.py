"""Tests of the number-freeze switch (analyses/motion/freeze.py) and of the pigeonhole draws of decomposition/twoway.py under it."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analyses.motion import freeze as fz
from analyses.motion.decomposition import aggregate, twoway


def test_switch_off_by_default_keeps_the_lab_settings():
    if fz.FREEZE:
        pytest.skip("run with XC_FREEZE=1")
    assert fz.nboot(200) == 200 and fz.PCT == (5, 95) and fz.LEVEL == 90 and fz.out("x.json").parent == fz.PAPER_OUT


def test_switch_on_changes_draws_level_and_folder(monkeypatch):
    monkeypatch.setattr(fz, "FREEZE", True)
    monkeypatch.setattr(fz, "PCT", (2.5, 97.5))
    assert fz.nboot(200) == 1000
    assert fz.out("x.json") == fz.PAPER_OUT / "freeze" / "x.json"
    lo, hi = fz.band(np.arange(101.0))
    assert (lo, hi) == (2.5, 97.5)
    assert fz.lo_hi(np.arange(101.0)) == [2.5, 97.5]


def test_day_codes_and_cell_first():
    d = twoway.day_codes(np.array(["2020-01-01", "", "2020-01-01", "2020-01-02"]), np.array([1, 2, 3, 4]))
    assert d[0] == d[2] and len(set(d)) == 3  # the flight without a date is its own day
    assert twoway.cell_first(np.array([0, 0, 1, -1, 1]), np.array([5, 6, 7, 8, 9])).tolist() == [5, 7]


def test_lab_counts_are_three_stacked_draws_and_need_no_day(monkeypatch):
    monkeypatch.setattr(fz, "FREEZE", False)
    pilot, blk = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    c = twoway.counts(pilot, blk, np.random.default_rng(1), size=7)
    assert c.shape == (21, 4)


def test_freeze_counts_are_pilot_times_day_weights(monkeypatch):
    monkeypatch.setattr(fz, "FREEZE", True)
    pilot, blk, day = np.array([0, 0, 1, 1, 2]), np.array([0, 1, 0, 1, 2]), np.array([0, 1, 0, 1, 1])
    with pytest.raises(AssertionError):
        twoway.counts(pilot, blk, np.random.default_rng(1), size=5)
    c = twoway.counts(pilot, blk, np.random.default_rng(1), size=2000, day=day)
    assert c.shape == (2000, 5)
    assert np.allclose(c.mean(0), 1.0, atol=0.12)  # a pilot and a day are each drawn once on average
    assert (c[:, 0] > 0).any() and (c[:, 4] != c[:, 0]).any()
    same_day = twoway.counts(pilot, blk, np.random.default_rng(1), size=50, day=np.zeros(5, int))  # one day: cells of one pilot weigh the same
    assert (same_day[:, 0] == same_day[:, 1]).all() and (same_day[:, 2] == same_day[:, 3]).all()
    one_pilot = twoway.counts(np.zeros(5, int), blk, np.random.default_rng(1), size=50, day=day)  # one pilot: cells of one day weigh the same
    assert (one_pilot[:, 0] == one_pilot[:, 2]).all() and (one_pilot[:, 1] == one_pilot[:, 4]).all()
    assert c.dtype == np.uint16


def test_freeze_band_is_the_percentile_band_and_the_same_draws_serve_a_difference(monkeypatch):
    monkeypatch.setattr(fz, "FREEZE", True)
    monkeypatch.setattr(fz, "PCT", (2.5, 97.5))
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1000, 2))
    lo, hi = twoway.band(0.0, x)
    assert np.allclose(lo, np.percentile(x, 2.5, axis=0)) and np.allclose(hi, np.percentile(x, 97.5, axis=0))
    q = twoway.quote(np.r_[0.0, x[:, 0]])
    assert q["band"][0] == pytest.approx(np.percentile(x[:, 0], 2.5))
    assert twoway.parts(x) == {}


def test_cell_days_of_the_aggregator_takes_the_day_of_the_first_piece():
    meta = {"date": np.array(["a", "a", "b", "b"]), "flight_id": np.array([1, 2, 3, 4])}
    assert aggregate.cell_days(meta, np.array([0, 0, 1, 1])).tolist() == [0, 1]


def test_label_follows_the_band_level(monkeypatch):
    monkeypatch.setattr(fz, "LEVEL", 95)
    assert fz.label("two-way, pilots x days, 90% band") == "two-way, pilots x days, 95% band"
    monkeypatch.setattr(fz, "LEVEL", 90)
    assert fz.label("two-way, pilots x days, 90% band") == "two-way, pilots x days, 90% band"


# files whose "90%" is meant literally: the uncut lab numbers, the band of the uncut run, a terrain rule, the switch itself
_LITERAL_90 = {"paper/numbers_tex.py", "paper/relief80dep_compare.py", "paper/relief80dep_rest.py", "decomposition/selection.py", "freeze.py"}


def test_no_hard_coded_90_percent_band_label_in_outputs():
    """Every non-docstring string that says '90%' in the paper, relief80_* and decomposition scripts goes through fz.label (or is allowed above),
    so the JSON written under XC_FREEZE=1 says 95%."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    files = [*root.glob("paper/*.py"), *root.glob("unified/relief80_*.py"), *root.glob("decomposition/*.py"), root / "freeze.py"]
    bad = []
    for f in files:
        rel = f.relative_to(root).as_posix()
        if rel in _LITERAL_90 or rel.startswith("paper/test_"):
            continue
        tree = ast.parse(f.read_text())
        parent = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
        for n in ast.walk(tree):
            if not (isinstance(n, ast.Constant) and isinstance(n.value, str) and ("90%" in n.value or "90\\%" in n.value)):
                continue
            p = parent[n]
            if isinstance(p, ast.Expr):  # a docstring or a bare comment string
                continue
            a, labelled = p, False
            while a in parent:
                if isinstance(a, ast.Call) and isinstance(a.func, ast.Attribute) and a.func.attr == "label":
                    labelled = True
                a = parent[a]
            if not labelled:
                bad.append(f"{rel}:{n.lineno}")
    assert not bad, f"hard-coded 90% label (use fz.label): {bad}"


def test_stamp_carries_the_git_sha_and_dirty_flag(monkeypatch):
    monkeypatch.setattr(fz, "FREEZE", False)
    monkeypatch.setattr(fz, "git_state", lambda: ("abc1234", []))
    p = fz.stamp({}, "p")["params"]
    assert p["git_sha"] == "abc1234" and p["git_dirty"] is False
    monkeypatch.setattr(fz, "git_state", lambda: ("abc1234", ["analyses/x.py"]))
    assert fz.stamp({}, "p")["params"]["git_dirty"] is True  # the lab run records the flag, it does not refuse


def test_the_real_repo_has_a_sha():
    sha, _ = fz.git_state()
    assert len(sha) >= 7 and all(c in "0123456789abcdef" for c in sha)


def test_dirty_looks_at_code_paths_only():
    porcelain = "\n".join([
        " M story/motion/paper_motion_full.tex", "?? logbook/2026-12.md", " M meetings/2026-12/talk/talk_slides.tex",
        "?? analyses/motion/paper/out/freeze/x.json", " M analyses/motion/notes.tex", "?? analyses/motion/__pycache__/a.py",
    ])
    assert fz.code_changes(porcelain) == []
    assert fz.code_changes(porcelain + "\n M analyses/motion/freeze.py\n?? common/new.sh\nR  old.py -> analyses/groups/new.py") == [
        "analyses/motion/freeze.py", "common/new.sh", "analyses/groups/new.py"]


def test_freeze_refuses_a_dirty_code_tree_unless_allowed(monkeypatch):
    monkeypatch.setattr(fz, "FREEZE", True)
    monkeypatch.setattr(fz, "git_state", lambda: ("abc1234", ["analyses/motion/freeze.py"]))
    monkeypatch.delenv("XC_ALLOW_DIRTY", raising=False)
    with pytest.raises(RuntimeError, match="freeze refused.*freeze.py"):
        fz.stamp({}, "p")
    monkeypatch.setenv("XC_ALLOW_DIRTY", "1")
    assert fz.stamp({}, "p")["params"]["git_dirty"] is True
    monkeypatch.setattr(fz, "git_state", lambda: ("abc1234", []))
    monkeypatch.delenv("XC_ALLOW_DIRTY")
    assert fz.stamp({}, "p")["params"]["git_dirty"] is False  # clean tree: no refusal


# ------------------------------------------------------------------------------------------------------------ the third factor: take-off sites
def test_factors_default_to_pilot_day_site_under_the_freeze_and_pilot_day_outside():
    assert fz.parse_factors(None, True) == ("pilot", "day", "site")
    assert fz.parse_factors("pilot,day", True) == ("pilot", "day")
    assert fz.parse_factors("pilot,day,site", True) == ("pilot", "day", "site")
    assert fz.parse_factors("pilot,day,site", False) == ("pilot", "day")  # the lab bootstraps do not draw sites
    with pytest.raises(ValueError):
        fz.parse_factors("pilot,site", True)


def fake_sites(monkeypatch, site_of_flight):
    """Three-factor freeze with the take-off site of flight id f = site_of_flight[f] (no disk)."""
    monkeypatch.setattr(fz, "FREEZE", True)
    monkeypatch.setattr(fz, "FACTORS", ("pilot", "day", "site"))
    monkeypatch.setattr(fz, "site_codes", lambda fid: np.array([site_of_flight[int(f)] for f in np.asarray(fid)]))


def units():
    """6 cells (cell = flight): pilot, date, flight id and the site of each flight id."""
    pilot = np.array([0, 0, 1, 1, 2, 2])
    date = np.array(["a", "b", "a", "b", "c", "c"])
    fid = np.array([10, 11, 12, 13, 14, 15])
    return pilot, date, fid, {10: 0, 11: 0, 12: 1, 13: 1, 14: 2, 15: 2}


def test_three_factor_weights_have_mean_one_per_draw_and_a_site_effect(monkeypatch):
    pilot, date, fid, site_of = units()
    fake_sites(monkeypatch, site_of)
    day = twoway.day_codes(date, fid)
    assert (day & fz.SITE_FLAG).all()  # the code carries the site
    c = twoway.counts(pilot, np.zeros(6, int), np.random.default_rng(1), size=4000, day=day)
    assert c.shape == (4000, 6) and c.dtype == np.uint16
    assert np.allclose(c.mean(0), 1.0, atol=0.1)  # pilots, days and sites are each drawn once on average: E[a b c] = 1
    assert (c[:, 0] != c[:, 1]).any() and (c[:, 4] == c[:, 5]).all()  # cells 4, 5: one pilot, one day, one site; cells 0, 1: same pilot and site, other day
    fake_sites(monkeypatch, {f: 0 for f in site_of})
    c1 = twoway.counts(pilot, np.zeros(6, int), np.random.default_rng(1), size=50, day=twoway.day_codes(date, fid))
    monkeypatch.setattr(fz, "FACTORS", ("pilot", "day"))
    c2 = twoway.counts(pilot, np.zeros(6, int), np.random.default_rng(1), size=50, day=twoway.day_codes(date, fid))
    assert np.array_equal(c1, c2)  # one site: the third factor is 1 and the first two factors draw as in the two-factor freeze


def test_three_factor_twoway_of_relief80_common(monkeypatch):
    from analyses.motion.unified import relief80_common as rc

    pilot, date, fid, site_of = units()
    t = pd.DataFrame({"pilot": pilot, "date": date, "flight_id": fid})
    fake_sites(monkeypatch, site_of)
    tw3 = rc.TwoWay(t, n_boot=3000)
    W = np.stack([tw3.w(b) for b in range(3000)])
    assert np.allclose(W.mean(0), 1.0, atol=0.1)
    with pytest.raises(KeyError):
        rc.TwoWay(t.drop(columns="flight_id"), n_boot=5)
    monkeypatch.setattr(fz, "FACTORS", ("pilot", "day"))
    tw2 = rc.TwoWay(t, n_boot=3000)
    assert tw2.C is None and np.array_equal(tw3.A, tw2.A) and np.array_equal(tw3.B, tw2.B)  # same draws of pilots and days


def test_pigeon3_equals_the_weights_of_twoway(monkeypatch):
    from analyses.motion.unified import relief80_common as rc

    pilot, date, fid, site_of = units()
    t = pd.DataFrame({"pilot": pilot, "date": date, "flight_id": fid})
    fake_sites(monkeypatch, site_of)
    tw = rc.TwoWay(t, n_boot=20)
    p3 = fz.Pigeon3(pilot, date, [site_of[f] for f in fid], 20, rc.SEED)
    assert all(np.array_equal(tw.w(b), p3.w(b)) for b in range(20))


def test_day_codes_without_the_site_raise_under_the_site_factor(monkeypatch):
    pilot, date, fid, site_of = units()
    fake_sites(monkeypatch, site_of)
    with pytest.raises(ValueError, match="day_codes"):
        twoway.counts(pilot, np.zeros(6, int), np.random.default_rng(1), size=5, day=np.array([0, 1, 0, 1, 2, 2]))


def test_cell_first_keeps_the_site_of_the_first_unit(monkeypatch):
    pilot, date, fid, site_of = units()
    fake_sites(monkeypatch, site_of)
    d = twoway.cell_first(np.array([0, 0, 1, 1, 2, -1]), twoway.day_codes(date, fid))
    day, site = fz.split_day_site(d)
    assert site.tolist() == [0, 1, 2] and day[0] == day[1] != day[2]  # cells 0 and 1 start on day a, cell 2 on day c


def test_site_codes_give_a_flight_without_position_a_site_of_its_own(monkeypatch):
    monkeypatch.setattr(fz, "_SITE_SERIES", pd.Series([0, 0, 1], index=[1, 2, 3]))
    s = fz.site_codes([1, 2, 3, 99, 99, 98])
    assert s[:3].tolist() == [0, 0, 1] and s[3] == s[4] and s[3] != s[5] and min(s[3], s[5]) > 1


def test_cluster_points_links_within_two_km_by_single_linkage():
    lat = np.array([45.0, 45.0, 45.0, 45.0, 46.0])
    lon = np.array([6.0, 6.0 + 0.02, 6.0 + 0.04, 6.0 + 0.2, 6.0])  # 0.02 deg of longitude at 45N = 1.57 km: a chain of pairs; the others are far
    s = fz.cluster_points(lat, lon)
    assert s[0] == s[1] == s[2] and len({s[0], s[3], s[4]}) == 3


def test_stamp_carries_the_factors(monkeypatch):
    monkeypatch.setattr(fz, "git_state", lambda: ("abc1234", []))
    monkeypatch.setattr(fz, "manifest_sha256", lambda: "deadbeef")
    monkeypatch.setattr(fz, "FREEZE", True)
    monkeypatch.setattr(fz, "FACTORS", ("pilot", "day", "site"))
    p = fz.stamp({}, "p")["params"]
    assert p["factors"] == ["pilot", "day", "site"] and p["site_km"] == 2.0 and p["site_snap_m"] == 250.0
    monkeypatch.setattr(fz, "FACTORS", ("pilot", "day"))
    p = fz.stamp({}, "p")["params"]
    assert p["factors"] == ["pilot", "day"] and "site_km" not in p
    monkeypatch.setattr(fz, "FREEZE", False)
    assert "factors" not in fz.stamp({}, "p")["params"]  # the lab bootstraps are not pigeonholes


@pytest.mark.skipif(os.environ.get("XC_TEST_AGG") != "1", reason="runs the aggregator on the high-mountains cache (~2 min, 3 GB): XC_TEST_AGG=1")
def test_two_factor_alpha_reproduces_the_deciding_band_and_three_factor_runs(monkeypatch):
    """alpha* at 9350 s of all high-mountain flights (AlphaFlightNineThreeFiveZeroHM): with pilot,day the band of deciding_takeoff_cluster.json (within 1e-3);
    with pilot,day,site the same point estimate and a wider band (the site factor adds variance)."""
    import json

    from analyses.motion.decomposition import aggregate as agg
    from analyses.motion.paper import deciding_alpha as da

    ref = Path(os.environ.get("XC_DECIDING_JSON", fz.PAPER_OUT / "freeze" / "deciding_takeoff_cluster.json"))
    files, takeoff = da.files_takeoff()
    if not (ref.exists() and files):
        pytest.skip("deciding JSON or decomposition cache not there")
    want = json.loads(ref.read_text())["alpha"]["headline_HM"]["pilot_day"]

    def alpha9350(dec):
        q = dec["chain"]["alpha"]["flight"]
        i = dec["chain"]["lags"].index(9350)
        return q["value"][i], (q["band"][0][i], q["band"][1][i])

    monkeypatch.setattr(fz, "FACTORS", ("pilot", "day"))
    v2, b2 = alpha9350(agg.aggregate(files, takeoff, subset="high"))
    assert v2 == pytest.approx(want["value"], abs=1e-3)
    assert b2 == pytest.approx(want["band"], abs=1e-3)
    monkeypatch.setattr(fz, "FACTORS", ("pilot", "day", "site"))
    v3, b3 = alpha9350(agg.aggregate(files, takeoff, subset="high"))
    print("alpha HM 9350 s: pilot,day", v2, b2, "pilot,day,site", v3, b3)
    assert v3 == pytest.approx(v2, abs=1e-9)
    assert b3[1] - b3[0] > b2[1] - b2[0]
