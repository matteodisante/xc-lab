"""Tests of flown_rho.py: out/relief80dep_extra_v2.json key flown_rho against relief80dep_extra.json (same cache) and by its own arithmetic."""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion.paper import flown_rho as fr
from analyses.motion.unified import relief80_common as rc

EXTRA = fr.rx.OUT
needs_data = pytest.mark.skipif(not (fr.OUT.exists() and EXTRA.exists() and fr.rx.FLOWN.exists()), reason="outputs not built")


def toy():
    """Two pilots; rho-open flights fly 10 km over class 1 (0 turn-backs) and 10 km over class 4 (1); rho-returned 10 km over class 1 (2 turn-backs); one flight without departure."""
    rows = []
    for i, (cls, dep) in enumerate([("open", True), ("open", True), ("returned", True), ("returned", True), ("open", False)]):
        r = dict(flight_id=i, pilot=f"p{i % 2}", date=f"d{i}", opening_class=cls, dep=dep, closed=False)
        for c in range(6):
            r[f"kmc{c}"], r[f"tbc{c}"] = 0.0, 0.0
        r["kmc1"] = 10.0
        if cls == "open":
            r["kmc4"], r["tbc4"] = 10.0, 1.0
        else:
            r["tbc1"] = 2.0
        rows.append(r)
    return pd.DataFrame(rows)


def test_ratio_block_on_a_toy_table():
    d = toy()
    out = fr.ratio_block(d, rc.TwoWay(d, n_boot=20))
    # plains: open flew 20 km with 0 turn-backs, returned 20 km with 4: the ratio is infinite (a zero denominator gives NaN in the draws, inf at the point)
    assert out["km_share"]["rho_open"]["plains"] == pytest.approx(0.5) and out["km_share"]["rho_returned"]["plains"] == pytest.approx(1.0)
    assert out["km_share"]["rho_open"]["high mountains"] == pytest.approx(0.5) and out["km_share"]["rho_returned"]["high mountains"] == 0.0
    assert not np.isfinite(out["ratio_returned_over_open"]["plains"]["value"])


@needs_data
def test_per_100km_equals_relief80dep_extra():
    new = json.loads(fr.OUT.read_text())["flown_rho"]
    old = json.loads(EXTRA.read_text())["flown"]["cut"]["by_class_flown"]
    for g in fr.GROUPS:
        for c, v in old[g].items():
            assert new["per_100km_by_class"][g][c]["per_100km"] == pytest.approx(v["per_100km"], rel=1e-9)
            assert new["per_100km_by_class"][g][c]["n_turnbacks"] == v["n_turnbacks"]
            lo, hi = new["per_100km_by_class"][g][c]["band90"]
            assert lo <= v["per_100km"] <= hi


@needs_data
def test_ratio_and_shares():
    new = json.loads(fr.OUT.read_text())["flown_rho"]
    for c, r in new["ratio_returned_over_open"].items():
        a, b = new["per_100km_by_class"]["rho_returned"][c]["per_100km"], new["per_100km_by_class"]["rho_open"][c]["per_100km"]
        assert r["value"] == pytest.approx(a / b) and r["band"][0] <= r["value"] <= r["band"][1]
    for g in ("rho_open", "rho_returned"):
        assert sum(new["km_share"][g].values()) == pytest.approx(1.0)
