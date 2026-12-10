"""Every JSON of out/freeze carries its full provenance and no two-factor description of the bootstrap.

A JSON is fully stamped if `params` has the factors [pilot, day, site], a git_sha, git_dirty false and the flights_manifest_sha256. The two take-off site comparisons
(deciding_takeoff_cluster, deciding_takeoff_rate) compare two-factor schemes by design and say so (`params.scheme_comparison`); their texts keep the two-factor names.
"""

import json
import re

import pytest

from analyses.motion import freeze as fz
from analyses.motion.paper.relabel_freeze import SCHEME_FILES, strings

FREEZE_DIR = fz.PAPER_OUT / "freeze"
FILES = sorted(FREEZE_DIR.glob("**/*.json")) if FREEZE_DIR.exists() else []
pytestmark = pytest.mark.skipif(not FILES, reason="no frozen JSONs (out/freeze)")


def rel(f):
    return str(f.relative_to(FREEZE_DIR))


@pytest.mark.parametrize("f", FILES, ids=rel)
def test_json_is_fully_stamped(f):
    d = json.loads(f.read_text())
    p = d.get("params") if isinstance(d, dict) else None
    assert isinstance(p, dict), f"{rel(f)}: no params"
    if f.name in SCHEME_FILES:
        assert p.get("scheme_comparison") is True, f"{rel(f)}: a two-factor scheme comparison must say so in params.scheme_comparison"
    else:
        assert p.get("factors") == ["pilot", "day", "site"], f"{rel(f)}: factors {p.get('factors')}"
    for key in ("git_sha", "flights_manifest_sha256"):
        assert p.get(key), f"{rel(f)}: no {key}"
    assert p.get("git_dirty") is False, f"{rel(f)}: git_dirty {p.get('git_dirty')}"
    assert p["flights_manifest_sha256"] == (FREEZE_DIR / "manifest_flights.txt.sha256").read_text().split()[0]


@pytest.mark.parametrize("f", [f for f in FILES if f.name not in SCHEME_FILES], ids=rel)
def test_no_two_factor_bootstrap_text(f):
    stale = [s for s in strings(json.loads(f.read_text())) if fz.STALE.search(s)]
    assert not stale, f"{rel(f)}: a two-factor description of the bootstrap: {stale[0][:160]}"


def test_relabel_rewrites_two_factor_texts_under_the_freeze(monkeypatch):
    monkeypatch.setattr(fz, "FREEZE", True)
    monkeypatch.setattr(fz, "FACTORS", ("pilot", "day", "site"))
    for old, new in (("two-way, pilots x days, 95% band", "pigeonhole bootstrap, pilots x days x take-off sites, 95% band"),
                     ("95%, two-way bootstrap pilots x days, 1000 draws", "95%, pigeonhole bootstrap, pilots x days x take-off sites, 1000 draws"),
                     ("null; two-way bootstrap, 1000 draws", "null; pigeonhole bootstrap over pilots x days x take-off sites, 1000 draws"),
                     ("pigeonhole, pilots x calendar days", "pigeonhole, pilots x calendar days x take-off sites"),
                     ("pigeonhole pilot x day, 1000 draws", "pigeonhole pilot x day x take-off sites, 1000 draws")):
        assert fz.relabel_text(old) == new
        assert fz.relabel_text(new) == new  # idempotent
        assert not re.search(fz.STALE, fz.relabel_text(old))
    assert fz.relabel({"a": ["two-way, pilots x days", 3, None]}) == {"a": ["pigeonhole bootstrap, pilots x days x take-off sites", 3, None]}


def test_relabel_is_a_no_op_outside_the_three_factor_freeze(monkeypatch):
    monkeypatch.setattr(fz, "FACTORS", ("pilot", "day"))
    assert fz.relabel_text("two-way, pilots x days") == "two-way, pilots x days"
