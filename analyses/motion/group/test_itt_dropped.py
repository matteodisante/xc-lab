"""Tests of itt_dropped.py: the counting, the candidates against the windows of the ITT cache (needs the disks), and the macros of the dropped windows."""

import numpy as np
import pytest

from analyses.motion.group import itt_dropped as dr
from analyses.motion.group import itt_windows as itt


def test_count_drops_the_start_points_with_fewer_than_L_seconds_left():
    remain = np.array([5000, 999, 1000, 10, 2500])
    ok = np.array([True, True, True, True, False])
    assert dr.count(None, remain, ok, 1000) == (4, 2)
    assert dr.count(None, remain, ok, 4000) == (4, 3)
    assert dr.count(None, remain, ok, 5) == (4, 0)


def test_candidates_of_a_synthetic_flight():
    t0 = 1000.0
    n = 2000
    xy = np.zeros((n, 2))
    glide = (np.arange(n) // 250) % 2 == 0  # legs of 250 s: a leg goes whole to the state of its first second
    found = [dict(t0=t0, xy=xy, glide=glide)]
    code = np.array([itt.pop._CODE["G"], itt.pop._CODE["S"]], np.int8)
    states = {dr.RUN: (np.array([0.0, 1500.0]), np.array([1500.0, 3000.0]), code, True)}
    p, s, r, lab = dr.flight_candidates(found, {0}, 0.0, t0, states)
    assert list(s[:3]) == [1000.0, 1300.0, 1600.0] and (r == n - 1 - (s - t0)).all()
    assert set(lab) == {1, 2} and lab[0] == 2 and lab[-1] == 1  # G at the start, A at the end (the flight has a group)
    assert (r[s >= t0 + n - 300] < 300).all()
    assert len(p) == len(np.arange(t0, t0 + n, 300))


DISK = itt.ITT.exists() and any(itt.ITT.glob("chunk_*.npz"))


@pytest.mark.skipif(not DISK, reason="ITT cache not on the disk")
def test_the_candidates_with_room_are_the_windows_of_the_cache():
    try:
        flights, jobs = dr.make_jobs()
    except Exception as e:  # SSD_DISANTE (the grouping runs) not mounted
        pytest.skip(f"jobs not built: {e}")
    fid, piece, start, remain, label, errors, nfl = dr.process_job(jobs[0])
    assert errors == 0 and nfl == itt.CHUNK
    z = np.load(itt.ITT / "chunk_00000.npz")
    for L in (1000, 2000):
        w = (z["L"] == L) & (z["label"][:, 0] > 0)
        got = {(int(a), round(float(b), 3)) for a, b in zip(z["flight_id"][w], z["start"][w])}
        room = remain >= L
        cand = {(int(a), round(float(b), 3)) for a, b in zip(fid[room], start[room])}
        assert got <= cand, len(got - cand)  # every window of the cache is a candidate with room
        assert len(cand) - len(got) <= 0.02 * len(got)  # the cache lacks only the windows without a route or without a glide
        assert (remain[~room] < L).all() and (~room).sum() > 0
