"""The motion estimators applied to simulated flights: the same code as the data, imported, never re-written.

Per flight, from the 1 s track (t = 0 .. n s, positions x, y, glide flags) and the departure time:
  route      coarse route (500 m Lagrangian, `turnbacks.coarse`), turn-backs (`turnbacks.turnbacks`: 3 km chords, >= 120 deg, merge 3 km), rho = chord / dmax from the take-off, class (`opening.classify`)
  after dep  `relief80_legs.cut_route` + `relief80_legs.flight_vector` (feature vector of C(u), C_0, p_0 ...: T5-T7, T4), turn-backs and route length after the departure (T8-T10)
  alpha      `departure.cut_piece` + `objects.piece_objects` -> sums of |increment|^2 of the objects flight and route at the lags of `sums.LAGS` (the `sum2` of `sums.piece_sums`; the moments and
             histograms of that function are not needed) -> `aggregate.stream` / `chain` / `alpha_of` (T1-T3)
  come-back  `comeback.retrace_one` on the turn-backs after the departure whose outcome (`relief80_outcome.outcomes`) is `return` (not resumed, ends closer to the take-off than it turned) and on the
             detector null (`relief80_legs.rejoin_random_sign`): idx1 and C(10 km, 10 km) (T12, T13)
  reach      `first_passage_rho.route_times` (first time at 50 km from the take-off: T14)
`Acc` sums these per (terrain, class) cell over the flights of a batch; sums of batches add.
"""

import numpy as np

from analyses.motion.decomposition import aggregate as agg
from analyses.motion.decomposition import objects as ob
from analyses.motion.decomposition import sums
from analyses.motion.paper import comeback as cb
from analyses.motion.paper import departure as dp
from analyses.motion.paper import first_passage_rho as fpr
from analyses.motion.paper import opening
from analyses.motion.unified import relief80_legs as rl
from analyses.motion.unified import relief80_outcome as oc
from analyses.motion.unified import turnbacks as tb

OBJ = ("flight", "route")
LAGS = sums.LAGS
K = len(LAGS)
NOBJ = len(ob.OBJECTS)
NCOL = NOBJ + 1 + 2 * (K - 1) * NOBJ
C1010 = cb.X_KM.index(10) * len(cb.X_KM) + cb.X_KM.index(10)
TERR = ("LL", "LM", "HM")
CLS = ("open", "between", "returned")
WCLS = 4  # wind classes of wind_terrain.WIND_CLASSES
COHORT_M = (40e3, 80e3)  # route after departure of the wind cells (T9, T10)


def cell(t, c):
    return t * 3 + c


def piece_sum2(xy, glide):
    """(n (K,), sum2 (NOBJ, K), T) of the objects flight and route of a 1 s piece (`sums.piece_sums` without the moments and histograms), or None if the piece does not move."""
    made = ob.piece_objects(xy, glide)
    if made is None:
        return None
    objects, info = made
    N = len(xy)
    n = np.where(LAGS <= N - 1, N - LAGS, 0)
    s2 = np.zeros((NOBJ, K))
    for name in OBJ:
        a = objects[name]
        for j in np.flatnonzero(n > 0):
            d = sums.increments(a, int(LAGS[j]))
            s2[ob.OBJECTS.index(name), j] = (d * d).sum()
    return n, s2, info["T"]


def flight_stats(x, y, glide, n, t_dep, comeback=False, rng=None):
    """dict of the per-flight numbers of one simulated flight (arrays x, y, glide of length >= n + 1; one value per second from t = 0)."""
    t = np.arange(n + 1, dtype=float)
    x, y, glide = x[:n + 1], y[:n + 1], glide[:n + 1]
    k = tb.coarse(t, x, y)
    px, py, pt = x[k], y[k], t[k]
    s = tb.arc(px, py)
    s_tb, ang, idx = tb.turnbacks(px, py)
    d = np.hypot(px - px[0], py - py[0])
    chord, dmax = float(d[-1]), float(d.max())
    rho = min(chord / dmax, 1.0) if dmax > 0 else np.nan
    out = {"rho": rho, "cls": int(CLS.index(str(opening.classify(rho)))) if np.isfinite(rho) else -1, "dmax": dmax, "n": n,
           "reach50": bool(np.isfinite(fpr.route_times(pt, px, py, (50,))[0])), "alpha": None, "V": None, "n_after": 0, "L_after": 0.0, "ang_after": np.zeros(0), "comeback": None}
    i = int(np.searchsorted(pt, t_dep, side="right"))
    s_dep = None
    if 0 < i < len(pt):
        f = (t_dep - pt[i - 1]) / (pt[i] - pt[i - 1]) if pt[i] > pt[i - 1] else 0.0
        s_dep = s[i - 1] + f * (s[i] - s[i - 1])
        out["n_after"] = int((pt[idx] >= t_dep).sum())
        out["ang_after"] = np.degrees(np.abs(np.asarray(ang)[pt[idx] >= t_dep]))  # |angle| (deg) of the detected turn-backs after the departure
        out["L_after"] = float(s[-1] - s_dep)
        cut = rl.cut_route(s, px, py, s_tb, ang, s_dep)
        if cut is not None:
            out["V"] = rl.flight_vector(*cut)
    cp = dp.cut_piece(0, np.column_stack([x, y]), glide, t_dep)
    if cp is not None:
        out["alpha"] = piece_sum2(cp[1], cp[2])
    if comeback and s_dep is not None and len(s_tb):
        out["comeback"] = comeback_rows(s, px, py, np.asarray(s_tb), s_dep, rng)
    return out


def route_vector(x, y, n, t_dep):
    """`relief80_legs.flight_vector` of the coarse route after the departure of a simulated track (the same steps as in flight_stats; used by the calibration), or None."""
    t = np.arange(n + 1, dtype=float)
    k = tb.coarse(t, x[:n + 1], y[:n + 1])
    px, py, pt = x[:n + 1][k], y[:n + 1][k], t[k]
    s = tb.arc(px, py)
    s_tb, ang, _ = tb.turnbacks(px, py)
    i = int(np.searchsorted(pt, t_dep, side="right"))
    if not 0 < i < len(pt):
        return None
    f = (t_dep - pt[i - 1]) / (pt[i] - pt[i - 1]) if pt[i] > pt[i - 1] else 0.0
    cut = rl.cut_route(s, px, py, s_tb, ang, s[i - 1] + f * (s[i] - s[i - 1]))
    return None if cut is None else rl.flight_vector(*cut)


def comeback_rows(cs, cx, cy, s_tb, s_dep, rng):
    """[(src, is_return, idx1, C_10_10)] of the turn-backs after the departure of the route (src 0) and of the detector null route (src 1)."""
    tbs = np.sort(s_tb)
    res = oc.outcomes(cs, cx, cy, tbs)
    ret = (res[:, 1] == 0) & (res[:, 3] < res[:, 2])
    rows = []
    for j, s in enumerate(tbs):
        if s < s_dep:
            continue
        r = cb.retrace_one(cs, cx, cy, s, rng)
        if r is not None:
            rows.append((0, bool(ret[j]), r[0], r[5][C1010]))
    nx, ny = rl.rejoin_random_sign(cx, cy, tbs, rng)
    ncs = tb.arc(nx, ny)
    nts, _, _ = tb.turnbacks(nx, ny)
    for s in np.sort(nts):
        if s < s_dep:
            continue
        r = cb.retrace_one(ncs, nx, ny, s, rng)
        if r is not None:
            rows.append((1, False, r[0], r[5][C1010]))
    return rows


class Acc:
    """Sums over flights per cell (terrain x class), additive across batches."""

    def __init__(self):
        self.V = np.zeros((9, rl.NFEAT))  # flight_vector sums
        self.M = np.zeros((9, NCOL))  # aggregate.stream sums
        self.F = np.zeros((9, K))  # flights entering each lag
        self.cnt = np.zeros(9)  # flights simulated
        self.rate = np.zeros((9, 3))  # flights with a departure, turn-backs after it, route after it (m)
        self.wind = np.zeros((3, 3, WCLS, 3))  # terrain, class, wind class: flights, turn-backs, route (m) of the flights with 40-80 km after departure
        self.reach = np.zeros((9, 2))  # flights, flights reaching 50 km
        self.back = np.zeros((9, 6))  # data rows with outcome return: n, sum idx1, sum C_10_10; null rows: n, sum idx1, sum C_10_10
        self.pieces = []

    def add_flight(self, ti, st, wcls, own_wind):
        c = st["cls"]
        if c < 0:
            return
        j = cell(ti, c)
        self.cnt[j] += 1
        if st["V"] is not None:
            self.V[j] += st["V"]
        if st["alpha"] is not None:
            self.pieces.append((j, st["alpha"]))
        self.rate[j] += (1, st["n_after"], st["L_after"])
        self.reach[j] += (1, st["reach50"])
        if own_wind and wcls >= 0 and COHORT_M[0] <= st["L_after"] < COHORT_M[1]:
            self.wind[ti, c, wcls] += (1, st["n_after"], st["L_after"])
        if st["comeback"]:
            for src, ret, i1, c10 in st["comeback"]:
                if src == 0 and ret:
                    self.back[j, :3] += (1, i1, c10)
                elif src == 1:
                    self.back[j, 3:] += (1, i1, c10)

    def close(self):
        """Fold the alpha pieces collected so far into M and F."""
        if not self.pieces:
            return
        cells = np.array([j for j, _ in self.pieces])
        n = np.array([p[0] for _, p in self.pieces])
        s2 = np.array([p[1] for _, p in self.pieces])
        T = np.array([p[2] for _, p in self.pieces])
        chunk = {"flight_id": np.arange(len(T)), "n": n, "T": T, "sum2": s2}
        M, _, _, _, _ = agg.stream([chunk], cells, np.empty(0, int), np.inf, agg.SUPPORT, 9, n_objects=NOBJ, load=lambda f: f)
        self.M += M
        ok = (n > 0) & (T[:, None] >= LAGS / agg.SUPPORT)
        for j in range(9):
            self.F[j] += ok[cells == j].sum(0)
        self.pieces = []

    def merge(self, o):
        for k in ("V", "M", "F", "cnt", "rate", "wind", "reach", "back"):
            getattr(self, k).__iadd__(getattr(o, k))


def alpha_series(M, F, rows):
    """alpha* of the objects flight and route of the cells `rows` pooled: (lags used, {object: values})."""
    R = M[rows].sum(0, keepdims=True)
    Fl = F[rows].sum(0)
    logs = agg.chain(R, Fl, agg.MIN_FLIGHTS, NOBJ)
    al = agg.alpha_of(logs)[0]
    return LAGS[:logs.shape[1]], {k: al[:, ob.OBJECTS.index(k)] for k in OBJ}
