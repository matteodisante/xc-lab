"""Tests of the mountain / lowland switch of selection.py: the piece label, the subset filter, the output folders and the cache names."""

from pathlib import Path

import numpy as np
import pytest

from analyses.motion.decomposition import run_objects, selection
from analyses.motion.durations import phases
from analyses.motion.group import run_group
from analyses.motion.model import run_model, run_other

MOUNTAIN_ONLY = pytest.mark.skipif(selection.MODE != "mountain", reason="the literal names are those of the mountain mode")


def masks(alps=True, pyrenees=False):
    """Two 10 x 10 km masks in Lambert-93 (1 km cells, west edge 0, north edge 10 000): one full, one empty, or the other way."""
    return {"alps": (np.full((10, 10), alps), 0.0, 10_000.0, 1000.0), "pyrenees": (np.full((10, 10), pyrenees), 0.0, 10_000.0, 1000.0)}


ROUTE = np.array([[1000.0, 5000.0], [5000.0, 5000.0], [8000.0, 5000.0]])


def test_piece_label_mountain_takes_the_range_with_the_larger_share(monkeypatch):
    monkeypatch.setattr(selection, "MODE", "mountain")
    label, share = selection.piece_label(masks(True, False), ROUTE)
    assert label == "alps" and share == {"alps": 1.0, "pyrenees": 0.0}
    assert selection.piece_label(masks(False, True), ROUTE)[0] == "pyrenees"
    assert selection.piece_label(masks(False, False), ROUTE)[0] is None  # under MIN_MASK
    half = np.zeros((10, 10), bool)
    half[:, :5] = True  # the route is 4 km west of x = 5000 and 3 km east: 4/7 inside, under 90%
    assert selection.piece_label({"alps": (half, 0.0, 10_000.0, 1000.0)}, ROUTE)[0] is None
    assert selection.piece_label(masks(True, False), ROUTE, "plain/Normandy")[0] == "alps"  # a flight label is ignored


def test_piece_label_lowland_is_the_label_of_the_flight(monkeypatch):
    monkeypatch.setattr(selection, "MODE", "lowland")
    assert selection.piece_label(masks(False, False), ROUTE, "plain/Normandy")[0] == "plain/Normandy"  # no mask share needed
    assert selection.piece_label(masks(True, False), ROUTE, "plain/other")[0] == "plain/other"  # 'other' is kept
    assert selection.piece_label(masks(False, False), ROUTE, "none")[0] is None
    assert selection.piece_label(masks(False, False), ROUTE, None)[0] is None
    assert selection.piece_label(masks(True, False), ROUTE, "coast/coast")[1]["alps"] == 1.0  # the shares are still reported


def test_in_subset_is_the_label_or_under_it():
    labels = np.array(["plain/Normandy", "plain/Centre-West", "plain/other", "hill/East", "coast/coast", "alps", "pyrenees", "plainer/x"])
    assert selection.in_subset(labels, "plain").tolist() == [True, True, True, False, False, False, False, False]
    assert selection.in_subset(labels, "plain/Normandy").tolist() == [True] + [False] * 7
    assert selection.in_subset(labels, "alps").tolist() == [False] * 5 + [True, False, False]
    assert selection.in_subset(labels, "coast/coast").sum() == 1
    assert selection.in_subset(labels, None).all() and selection.in_subset(labels, "").all()


def test_subset_arg():
    assert selection.subset_arg(["x.py", "--subset", "plain/Normandy", "--sample"]) == "plain/Normandy"
    assert selection.subset_arg(["x.py", "--subset=alps"]) == "alps"
    assert selection.subset_arg(["x.py", "--sample"]) is None


def test_out_dir(monkeypatch):
    base = Path("/x/out")
    monkeypatch.setattr(selection, "MODE", "mountain")
    assert selection.out_dir(base) == base / "full"  # today's folder
    assert selection.out_dir(base, None, sample=True) == base / "sample"
    assert selection.out_dir(base, "alps") == base / "mountain" / "alps"
    monkeypatch.setattr(selection, "MODE", "lowland")
    assert selection.out_dir(base) == base / "lowland" / "all"
    assert selection.out_dir(base, "plain") == base / "lowland" / "plain"
    assert selection.out_dir(base, "plain/Normandy") == base / "lowland" / "plain_Normandy"
    assert selection.out_dir(base, "plain/Normandy", sample=True) == base / "lowland" / "plain_Normandy_sample"


def test_cache_names_and_roots(monkeypatch):
    monkeypatch.setattr(selection, "MODE", "lowland")
    assert selection.cache_name("refit_declared_dt5_mask90_q05-4") == "refit_declared_dt5_lowland90_q05-4"
    assert selection.cache_root("group") == Path("/Volumes/SSD_DATA/xc-lab/motion/lowland/group")
    assert "SSD_DISANTE" not in str(selection.cache_root("decomposition"))
    monkeypatch.setattr(selection, "MODE", "mountain")
    assert selection.cache_name("refit_declared_dt5_mask90_q05-4") == "refit_declared_dt5_mask90_q05-4"
    assert selection.cache_root("group") == Path("/Volumes/SSD_DISANTE/xc-lab/motion/group")


@MOUNTAIN_ONLY
def test_mountain_mode_keeps_the_old_cache_paths_and_names():
    disk = Path("/Volumes/SSD_DISANTE/xc-lab/motion")
    assert run_objects.CACHE == disk / "decomposition" and run_objects.NAME == "refit_declared_dt5_mask90_q05-4"
    assert phases.CACHE == disk / "durations" and phases.NAME == "refit_declared_dt5_mask90_glide1"
    assert run_model.CACHE == disk / "model" and run_model.NAME == "refit_declared_dt5_mask90_glide1_h10m_u15_v1-300s_clock3600"
    assert run_other.CACHE == disk / "model" and run_other.NAME == "refit_declared_dt5_mask90_glide1_otherclock_c4_min100"
    assert run_group.CACHE == disk / "group"
    assert run_group.NAME == "refit_declared_dt5_mask90_glide1_d120_eh500_ez300_th45_g120_q0.1_legstate"


def test_selected_in_lowland_keeps_the_labelled_flights(monkeypatch):
    if not (selection.TERRAIN.exists() and (selection.PARA / "catalog/catalog.csv").exists()):
        pytest.skip("the lowland terrain table or the catalogue is not mounted")
    monkeypatch.setattr(selection, "MODE", "lowland")
    table, counts = selection.selected()
    assert counts["lowland label"] == len(table) < counts["labelled by the refit"]
    assert table["label"].notna().all() and not (table["label"] == "none").any()
    assert table["flight_id"].is_monotonic_increasing and table["flight_id"].is_unique
    assert set(table["label"].str.split("/").str[0]) == {"plain", "hill", "coast"}
