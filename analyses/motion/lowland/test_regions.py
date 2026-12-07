"""Tests of the dept cleaning and of the labels of regions.assign on a few hand-made rows."""

import numpy as np
import pandas as pd

from analyses.motion.lowland import regions


def row(cls, dept, near=0.0, nodata=0.0, alps=0.0, pyr=0.0):
    return dict(cls=cls, dept=dept, near_nodata=near, nodata=nodata, alps=alps, pyrenees=pyr)


def test_clean_dept():
    assert regions.clean_dept("88 ( Vosges)") == "88"
    assert regions.clean_dept("067") == "67"
    assert regions.clean_dept("5") == "05"
    assert regions.clean_dept("974") == "974"
    assert regions.clean_dept("2A") == "2A"
    assert np.isnan(regions.clean_dept("Spain")) and np.isnan(regions.clean_dept(np.nan))


def test_assign():
    f = pd.DataFrame([
        row("plain", "14"),                          # Normandy, inland of the 3 km strip
        row("plain", "14", near=0.9),                # coastal dept, near the sea: coast
        row("plain", "08", near=0.9),                # inland border (Ardennes): not coastal dept, stays plain, Champagne-Yonne
        row("plain", "14", near=0.9, nodata=0.6),    # mostly over no data: not coast, still plain
        row("plain", "14", near=0.9, alps=0.2),      # coast needs under 10% mountain: falls back to plain
        row("plain", "67 (Bas-Rhin)"),               # plain in no region: plain/other
        row("hill", "88 ( Vosges)"),                 # East
        row("hill", "63", alps=0.1),                 # Massif Central, exactly 10% mountain is kept
        row("hill", "63", alps=0.2),                 # too much mountain: no population
        row("hill", "04"),                           # hill/other
        row("none", "14"),
    ])
    got = regions.assign(f).tolist()
    assert got == ["plain/Normandy", "coast/coast", "plain/Champagne-Yonne", "plain/Normandy", "plain/Normandy",
                   "plain/other", "hill/East", "hill/Massif Central", "none", "hill/other", "none"]
