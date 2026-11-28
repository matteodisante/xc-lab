"""The objects of the decomposition of one piece, from its positions and its glide labels on a 1 s grid.

A piece is a gap-free stretch of N fixes, one per second, positions xy (N, 2) in metres, with glide[i] True where
fix i is in the glide state. Glides are the runs of True; a break is everything between two glides (the stretch
before the first glide and after the last one included), from the last fix of the glide before to the first fix of
the glide after. The route follows the glides as flown and each break along its chord.

The objects, each sampled at 1 s over the piece:
  flight        the real positions
  route_clock   R(S(t)): glides as flown, each break along its chord at constant speed
  route         R(v t) with v = L / T: the same curve in constant-speed time
  clock         S(t): arc length reached at time t, one-dimensional
  stasis_jump   glides as flown; in a break, still at its start, then at its end on its last second
"""

import numpy as np

OBJECTS = ("flight", "route_clock", "route", "clock", "stasis_jump")


def runs(mask):
    """First and last index (inclusive) of the runs of True."""
    d = np.diff(np.r_[False, mask, False].astype(int))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1


def legs(glide):
    """The consecutive intervals (a, b, is_glide), b inclusive, that cover fixes 0 to N - 1 and share their ends."""
    n = len(glide)
    out, cursor = [], 0
    for g0, g1 in zip(*runs(np.asarray(glide, bool))):
        if g0 > cursor:
            out.append((cursor, g0, False))
        out.append((g0, g1, True))
        cursor = g1
    if cursor < n - 1:
        out.append((cursor, n - 1, False))
    return out


def piece_objects(xy, glide):
    """The five objects of a piece and its numbers, or None if the piece does not move (L = 0 or fewer than 2 fixes).
    The numbers: L route length, T duration (s), v = L / T, n_glides, n_breaks, break_share (share of T in breaks)."""
    xy = np.asarray(xy, float)
    n = len(xy)
    if n < 2:
        return None
    step = np.hypot(*np.diff(xy, axis=0).T)
    clock, route_clock, stasis = np.zeros(n), xy.copy(), xy.copy()
    vertex = np.zeros(n, bool)  # the fixes where the route polyline has a vertex
    n_glides = n_breaks = break_steps = 0
    for a, b, is_glide in legs(glide):
        if is_glide:
            clock[a + 1:b + 1] = clock[a] + np.cumsum(step[a:b])
            vertex[a:b + 1] = True
            n_glides += 1
        else:
            frac = np.arange(1, b - a + 1) / (b - a)
            chord = xy[b] - xy[a]
            clock[a + 1:b + 1] = clock[a] + np.hypot(*chord) * frac
            route_clock[a + 1:b] = xy[a] + frac[:-1, None] * chord
            stasis[a + 1:b] = xy[a]
            vertex[a] = vertex[b] = True
            n_breaks += 1
            break_steps += b - a
    length, duration = clock[-1], float(n - 1)
    if not length > 0:
        return None
    v = length / duration
    s = np.minimum(v * np.arange(n), length)
    route = np.column_stack([np.interp(s, clock[vertex], xy[vertex, k]) for k in (0, 1)])
    info = dict(L=length, T=duration, v=v, n_glides=n_glides, n_breaks=n_breaks, break_share=break_steps / duration)
    objects = dict(flight=xy, route_clock=route_clock, route=route, clock=clock, stasis_jump=stasis)
    return objects, info
