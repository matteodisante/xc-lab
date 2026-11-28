"""Lambert-93 (conic conformal, two parallels, GRS80): metres east and north of WGS84 degrees."""

import numpy as np

_A, _F = 6378137.0, 1 / 298.257222101
_E = np.sqrt(2 * _F - _F**2)


def _m(phi):
    return np.cos(phi) / np.sqrt(1 - (_E * np.sin(phi)) ** 2)


def _t(phi):
    s = _E * np.sin(phi)
    return np.tan(np.pi / 4 - phi / 2) / ((1 - s) / (1 + s)) ** (_E / 2)


_P1, _P2, _P0, _L0 = np.radians([44.0, 49.0, 46.5, 3.0])
_N = (np.log(_m(_P1)) - np.log(_m(_P2))) / (np.log(_t(_P1)) - np.log(_t(_P2)))
_FC = _m(_P1) / (_N * _t(_P1) ** _N)
_R0 = _A * _FC * _t(_P0) ** _N


def lambert93(lat, lon):
    """Easting and northing (m) of WGS84 degrees."""
    r = _A * _FC * _t(np.radians(lat)) ** _N
    th = _N * (np.radians(lon) - _L0)
    return 700_000.0 + r * np.sin(th), 6_600_000.0 + _R0 - r * np.cos(th)
