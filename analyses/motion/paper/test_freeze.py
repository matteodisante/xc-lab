"""Tests of the number-freeze switch (analyses/motion/freeze.py) and of the pigeonhole draws of decomposition/twoway.py under it."""

import numpy as np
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
        " M story/paper_motion_full.tex", "?? logbook/2026-12.md", " M meetings/2026-12/talk/talk_slides.tex",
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
