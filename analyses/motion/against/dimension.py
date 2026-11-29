"""Local box dimension D(r) of the routes against that of the crest paths, and 1/alpha*(s = r) of the same curves.

Box counting as crests/crest_geometry.py (boxdim.py): N(r) - END_BOX per length of curve, averaged with one weight per curve, D = - d log N /
d log r on the sizes r <= class / boxdim.EPS_OVER_LEN. The routes of a class are the pieces of at least its length; 1/alpha* is that of the
same pieces (a fixed population), read at s = r.
"""

import numpy as np

from analyses.motion.crests import boxdim
from analyses.motion.crests import crest_geometry as cg
from analyses.motion.against import geometry

ROUTE_CLASSES_M = (32000.0, 64000.0)  # why: 32 km as the crest classes of crest_geometry; 64 km reaches the box size of 4 km
EPS_MAX_M = max(ROUTE_CLASSES_M) / boxdim.EPS_OVER_LEN


def eps_grid():
    """The box sizes counted on the routes: those of boxdim up to the largest of the classes."""
    e = boxdim.eps_grid()
    return e[e <= EPS_MAX_M * (1 + 1e-9)]


def route_class(lmin, nb, X, L, flight, draws, eps, s):
    """D(r) and 1/alpha*(s = r) of the pieces of at least lmin: `nb` (pieces, eps) the counts per length (NaN for the shorter pieces), `X` the
    `geometry.columns` of the pieces (their lags s), `draws` the Draws of the routes. {"n_pieces", "n_flights", "eps", "D", "inv_alpha"}."""
    sel = L >= lmin
    top = eps <= lmin / boxdim.EPS_OVER_LEN * (1 + 1e-9)
    R = draws.sums(np.hstack([np.nan_to_num(nb[:, top]), np.ones((len(L), 1))]), sel)
    mean = R[:, :-1] / R[:, -1:]
    D = np.array([-boxdim.local_slope(eps[top], y) for y in mean])
    alpha, _ = geometry.estimates(draws.sums(X, sel), s, geometry.n_keep(cg.enters(L[sel], s).sum(0)))
    return {"n_pieces": int(sel.sum()), "n_flights": int(np.unique(flight[sel]).size), "eps": eps[top].tolist(), "D": draws.quote(D),
            "inv_alpha": draws.quote(cg.inverse_alpha(alpha, s, eps[top]))}
