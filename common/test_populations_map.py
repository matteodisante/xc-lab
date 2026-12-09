"""Counts printed by populations_map.py against the parquet; the class grid and the Lambert-93 conversion."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import populations_map as pm  # noqa: E402

pytestmark = pytest.mark.skipif(not (pm.TABLE.exists() and pm.MAP.exists()), reason="disk not mounted")


def test_counts_match_parquet():
    d = pm.takeoffs()
    raw = pd.read_parquet(pm.TABLE, columns=["profile_80"]).profile_80.value_counts()
    cn = pm.counts(d)
    for prof, (n, drawn) in cn.items():
        assert n == raw[prof]
        assert 0.99 * n <= drawn <= n  # almost all take-offs are in the mainland window
    assert sum(n for n, _ in cn.values()) + raw["unknown"] == raw.sum()


def test_printed_counts_equal_table(tmp_path):
    out = subprocess.run([sys.executable, str(Path(pm.__file__))], capture_output=True, text=True, check=True).stdout
    raw = pd.read_parquet(pm.TABLE, columns=["profile_80"]).profile_80.value_counts()
    for prof, *_ in pm.PANELS:
        assert f"{prof}: {raw[prof]} flights" in out


def test_takeoffs_land_on_their_class():
    """Lowland take-offs sit mostly on plains/hills cells of the map, high-mountain ones on class 4 (Lambert-93 conversion check)."""
    from common.populations import cell_class, load_map

    d = pm.takeoffs()
    d = d[d.in_window]
    t = load_map()
    for prof, codes, lo in [("lowland", (1, 2), 0.5), ("high mountains", (4,), 0.5)]:
        s = d[d.profile_80 == prof].sample(2000, random_state=0)
        share = np.isin(cell_class(t, s.x.to_numpy(), s.y.to_numpy()), codes).mean()
        assert share > lo, (prof, share)
