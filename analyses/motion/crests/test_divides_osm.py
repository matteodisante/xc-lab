"""Scores of divides_osm.py on lines whose precision, recall and pieces are known by construction."""

import numpy as np

from analyses.motion.crests import divides_osm as do


def test_side_xy_is_between_the_two_cell_centres():
    xy = do.side_xy(np.array([[1, 5]]), 3, (1000.0, 2000.0))  # the side between cells (0, 0) and (0, 1) of a grid 3 cells wide
    assert np.allclose(xy, [[1000.0 + do.CELL / 2, 2000.0]])


def test_components_follow_shared_corners():
    lab = do.components(np.array([[0, 1], [1, 2], [10, 11]]))
    assert lab[0] == lab[1] != lab[2]


def test_precision_recall_and_pieces():
    ours = np.c_[np.arange(0, 10000, 25.0), np.zeros(400)]
    piece = (ours[:, 0] >= 5000).astype(int)  # two pieces of ours
    osm = np.r_[np.c_[np.arange(1000, 9000.1, 10.0), np.zeros(801)], np.c_[np.arange(0, 3000.1, 10.0), np.full(301, 5000.0)]]
    crest = np.r_[np.zeros(801, int), np.ones(301, int)]  # the second crest lies 5 km from ours
    s = do.score(ours, piece, 25.0, osm, crest)
    assert np.isclose(s["precision"], 329 / 400)  # ours within 100 m of the first crest: x from 900 to 9100
    assert np.isclose(s["recall"], 801 / 1102)
    assert s["crests"] == 2 and s["uncovered"] == 0.5 and s["pieces_median"] == 2.0
