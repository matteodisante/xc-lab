"""The object route + other clock: R(S''(t)) with S''(t) = (L / L') S'(t T' / T), the clock S' of another piece of length L'
and duration T' put on the length L and the duration T of this one.

The donor of a piece is drawn uniformly among the other pieces of its duration class: log bins of T of ratio CLASS_RATIO, a
bin with fewer than MIN_CLASS pieces joining the next shorter one.
"""

import numpy as np

CLASS_RATIO = 2 ** 0.25  # why: four classes per octave, so a donor is stretched by less than 19% in time
MIN_CLASS = 100  # why: fewer pieces in a class would repeat the same few clocks for every recipient


def duration_classes(T, ratio=CLASS_RATIO, min_size=MIN_CLASS):
    """The class of each duration of T: log bins of `ratio` from min(T), merged from the longest down until each holds `min_size`
    (a short remainder joins the class above it)."""
    raw = np.floor(np.log(np.asarray(T, float) / np.min(T)) / np.log(ratio)).astype(int)
    count, label, size, c = np.bincount(raw), np.empty(raw.max() + 1, int), 0, 0
    for b in range(len(count) - 1, -1, -1):
        label[b] = c
        size += count[b]
        if size >= min_size:
            c, size = c + 1, 0
    if 0 < size < min_size and c > 0:
        label[label == c] = c - 1
    return label[raw]


def classes_within(T, group, ratio=CLASS_RATIO, min_size=MIN_CLASS):
    """duration_classes inside each value of `group` (one label per piece, e.g. its population); the class codes of the groups do not
    overlap, so a donor is drawn from the same group."""
    group, out, offset = np.asarray(group), np.empty(len(T), int), 0
    for g in np.unique(group):
        m = group == g
        out[m] = duration_classes(np.asarray(T)[m], ratio, min_size) + offset
        offset = out[m].max() + 1
    return out


def draw_donors(cls, rng):
    """For each piece, the index of a donor drawn uniformly among the other pieces of its class `cls` (one class needs two pieces)."""
    order = np.argsort(cls, kind="stable")
    first = np.searchsorted(cls[order], np.arange(cls.max() + 2))
    size = np.diff(first)
    assert size.min() >= 2, "a class with a single piece has no donor"
    rank = np.empty(len(cls), int)
    rank[order] = np.arange(len(cls)) - first[cls[order]]
    k = (rng.random(len(cls)) * (size[cls] - 1)).astype(int)
    return order[first[cls] + k + (k >= rank)]


def other_clock_route(route, clock, speeds):
    """X''(t), t = 0..T, (T + 1, 2): the route of a piece (`route` its positions R(S(t)) on the 1 s grid, `clock` its S(t)) flown with
    the clock whose 1 s speeds are `speeds`, stretched to T seconds and rescaled to the length of the piece."""
    donor = np.r_[0.0, np.cumsum(np.asarray(speeds, float))]
    u = np.arange(len(clock)) * (len(donor) - 1) / (len(clock) - 1)
    s = clock[-1] * np.interp(u, np.arange(len(donor)), donor) / donor[-1]
    return np.column_stack([np.interp(s, clock, route[:, k]) for k in (0, 1)])


def roll_offset(seed, flight_id, piece, n):
    """The shift of the clock of one piece, an integer drawn uniformly in [0, n) from (seed, flight, piece): the same whatever the order
    of the chunks, so a resumed run draws what a complete one would."""
    return int(np.random.default_rng([seed, int(flight_id), int(piece)]).integers(n))


def rolled_clock(clock, offset):
    """The clock whose 1 s speeds are those of `clock` rolled circularly by `offset` seconds: the same speeds and the same length,
    the alignment with the route lost. (N,) from 0."""
    return np.r_[0.0, np.cumsum(np.roll(np.diff(clock), offset))]
