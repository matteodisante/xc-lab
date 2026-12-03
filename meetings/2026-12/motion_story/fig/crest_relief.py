"""fig/crest_relief.png: the shaded relief under the plan view of tikz/crest_divides.tex (same coordinates, x and y in cm).

The terrain is built from the two networks of the 2D drawing: lowest on the streams, highest on the divides, blended by
the distances to both, so every divide is a crest and every stream a valley floor. Each free end of a divide is where the
streams of its two sides join; the main crest rises to the east and runs off the drawing; the water leaves to the west.

    uv run python meetings/2026-12/motion_story/fig/crest_relief.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, LinearSegmentedColormap
from scipy.ndimage import gaussian_filter, zoom

HERE = Path(__file__).parent
LAND = LinearSegmentedColormap.from_list("land", ["#7FB356", "#D8CB98", "#A8723F"])
OUTLET = np.array([-1.2, 0.0])


def bezier(*p, n=400):
    p = np.array(p, float)
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3]


def line(a, b, n=300):
    return np.linspace(a, b, n)


# the divides, as in tikz/crest_divides.tex: name -> (points from the free end or junction inwards, crest height along them)
W, J1, J2, J3, E = (0, 0), (2, 0.2), (4, 0.3), (5.0, 0.38), (7.6, 0.6)
DIVIDES = {
    "l1": (bezier(W, (0.7, 0.3), (1.4, 0.0), J1), (0.6, 1.0)),
    "e": (bezier(J1, (2.7, 0.45), (3.4, 0.1), J2), (1.0, 1.25)),
    "j2j3": (bezier(J2, (4.4, 0.4), (4.7, 0.3), J3), (1.25, 1.35)),
    "east": (bezier(J3, (6.0, 0.6), (6.8, 0.4), E), (1.35, 1.6)),
    "south": (bezier((2.45, -1.4), (2.15, -0.9), (2.35, -0.4), J1), (0.45, 1.0)),
    "north": (bezier((4.3, 1.95), (4.1, 1.4), (4.4, 0.9), J2), (0.5, 1.25)),
    "drop": (bezier((5.35, -0.55), (5.1, -0.3), (5.2, 0.0), J3), (0.55, 1.35)),
}
# the outer watershed, off the drawing: shapes the terrain, not drawn
RIM = [(line((-1.2, 3.3), (7.9, 3.3)), (0.45, 0.6)), (line((-1.2, -3.0), (7.9, -3.0)), (0.45, 0.6)),
       (line((7.9, -3.0), (7.9, 3.3)), (0.7, 0.7))]
STREAMS = [bezier((5.6, 1.15), (5.4, 1.8), (4.9, 2.25), (4.35, 2.35)), bezier((3.3, 1.0), (3.55, 1.6), (3.95, 2.1), (4.35, 2.35)),
           bezier((4.35, 2.35), (2.6, 2.5), (0.5, 1.4), (-0.3, 0.05)),
           bezier((7.0, 0.3), (7.05, -0.5), (6.2, -1.0), (5.45, -1.05)), bezier((4.0, -0.35), (4.1, -0.8), (4.8, -1.0), (5.45, -1.05)),
           bezier((5.45, -1.05), (4.6, -1.6), (3.3, -1.9), (2.5, -1.88)), bezier((2.5, -1.88), (1.2, -1.9), (0.1, -1.0), (-0.3, -0.05)),
           bezier((1.3, -0.45), (1.5, -1.0), (1.9, -1.5), (2.5, -1.88)), line((-0.3, 0.0), OUTLET)]


def nearest(x, y, curves):
    """Distance to the nearest point of the curves and the value attached to it."""
    pts = np.concatenate([c for c, _ in curves])
    val = np.concatenate([np.linspace(*v, len(c)) for c, v in curves])
    d2 = (x[..., None] - pts[:, 0]) ** 2 + (y[..., None] - pts[:, 1]) ** 2
    i = d2.argmin(-1)
    return np.sqrt(d2.min(-1)), val[i]


def stream_height(p):
    return 0.035 * np.hypot(p[..., 0] - OUTLET[0], p[..., 1] - OUTLET[1])


def terrain(x, y):
    dr, zc = nearest(x, y, list(DIVIDES.values()) + RIM)
    ds, _ = nearest(x, y, [(s, (0, 0)) for s in STREAMS])
    zs = stream_height(np.stack([x, y], -1))
    f = ds / (ds + dr + 1e-9)
    return zs + (zc - zs) * f ** 0.8


X = np.linspace(-1.2, 7.6, 260)
Y = np.linspace(-2.7, 3.0, 170)
GX, GY = np.meshgrid(X, Y)


def harmonic(z0, fixed, steps=4000):
    """z equal to z0 on the fixed cells and harmonic (mean of its four neighbours) elsewhere, edges reflecting."""
    z = z0.copy()
    for _ in range(steps):
        p = np.pad(z, 1, mode="edge")
        z = np.where(fixed, z0, 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]))
    return z


def fixed_cells():
    """The cells on a divide (their crest height) or on a stream (its height): the constraints of the surface."""
    z, fix = np.zeros(GX.shape), np.zeros(GX.shape, bool)
    dx, dy = X[1] - X[0], Y[1] - Y[0]
    for c, v in list(DIVIDES.values()) + RIM:
        h = np.linspace(*v, len(c))
        for (px, py), hz in zip(c, h):
            i, j = int(round((py - Y[0]) / dy)), int(round((px - X[0]) / dx))
            if 0 <= i < len(Y) and 0 <= j < len(X):
                z[i, j], fix[i, j] = hz, True
    for c in STREAMS:
        for px, py in c:
            i, j = int(round((py - Y[0]) / dy)), int(round((px - X[0]) / dx))
            if 0 <= i < len(Y) and 0 <= j < len(X):
                z[i, j], fix[i, j] = stream_height(np.array([px, py])), True
    return z, fix


Z0, FIX = fixed_cells()
_DR, _ZC = nearest(GX, GY, list(DIVIDES.values()))
# a sharp rise along each divide on top of the smooth surface, so that the spurs stand out as crests
GZ = gaussian_filter(harmonic(np.where(FIX, Z0, terrain(GX, GY)), FIX) + 0.25 * _ZC * np.exp(-(_DR / 0.3) ** 2), 0.8)


def main():
    z = zoom(GZ, 4, order=3)  # a finer image of the same smooth surface
    rgb = LightSource(azdeg=235, altdeg=28).shade(z, cmap=LAND, vert_exag=160, blend_mode="soft", vmin=0, vmax=1.9)[..., :3]
    plt.imsave(HERE / "crest_relief.png", np.flipud(rgb), dpi=300)


if __name__ == "__main__":
    main()
