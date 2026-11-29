import numpy as np
import pandas as pd

from analyses.motion.durations import phases as ph

COLUMNS = ["piece", "phase", "t_start", "t_end", "left_censored", "right_censored"]


def runs(rows, first=0, last=1000, dt=1):
    """The runs of one flight in the layout classify wants: rows are (piece, phase, t_start, t_end, left, right)."""
    r = pd.DataFrame(rows, columns=COLUMNS)
    return r.assign(flight_id=1, dt=dt, first=first, last=last)


# piece 0 is the take-off at 0 and a gap at 400; piece 1 starts at a gap and lands at 1000
FLIGHT = [
    (0, "search", 0, 9, True, False),       # at take-off: unknown
    (0, "climb", 10, 59, False, False),
    (0, "search", 60, 69, False, False),    # climb, glide: exit
    (0, "transition", 70, 129, False, False),
    (0, "search", 130, 139, False, False),  # glide, climb: found
    (0, "climb", 140, 199, False, False),
    (0, "search", 200, 209, False, False),  # climb, climb: refound
    (0, "climb", 210, 249, False, False),
    (0, "transition", 250, 300, False, False),
    (0, "search", 301, 310, False, False),  # glide, glide: failed
    (0, "transition", 311, 400, False, True),  # cut by the gap after it
    (1, "search", 500, 540, True, False),   # cut by the gap before it
    (1, "climb", 541, 600, False, False),
    (1, "transition", 601, 1000, False, True),  # lands: not cut
]


def test_a_run_cut_by_a_gap_is_censored_and_take_off_and_landing_are_not():
    out = ph.classify(runs(FLIGHT))
    glides = out[out["kind"] == "glide"]
    assert glides["duration"].tolist() == [60, 51, 90, 400]
    assert glides["censored"].tolist() == [False, False, True, False]
    assert out[(out["kind"] == "climb")]["censored"].tolist() == [False] * 4


def test_a_searches_class_comes_from_its_neighbours_in_the_piece():
    s = ph.classify(runs(FLIGHT))
    s = s[s["kind"] == "search"]
    assert s["cls"].tolist() == ["unknown", "exit", "found", "refound", "failed", "cut"]
    assert s["censored"].tolist() == [False, False, False, False, False, True]


def test_a_break_is_the_search_and_climb_runs_between_two_glides_or_a_glide_and_the_end_of_the_piece():
    b = ph.classify(runs(FLIGHT))
    b = b[b["kind"] == "break"]
    # take-off to the first glide; the search and the two climbs between the next two; the failed search; the one of piece 1, cut at its start
    assert b["duration"].tolist() == [70, 120, 10, 101]
    assert b["censored"].tolist() == [False, False, False, True]


def test_a_duration_adds_the_logger_interval():
    out = ph.classify(runs(FLIGHT, dt=5))
    assert out[out["kind"] == "climb"]["duration"].tolist()[0] == 59 - 10 + 5


def test_a_flight_whose_first_fix_is_before_its_first_run_is_cut_there():
    out = ph.classify(runs(FLIGHT, first=-30))
    assert out[out["kind"] == "search"]["cls"].tolist()[0] == "cut"


def test_the_pieces_of_a_flight_are_numbered_from_zero_at_each_flight():
    r = pd.DataFrame({"flight_id": [1, 1, 1, 2, 2], "left_censored": [True, False, True, True, False]})
    assert ph.number_pieces(r)["piece"].tolist() == [0, 0, 1, 0, 0]
