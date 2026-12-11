"""Terrain axis field n(x) of France from the 200 m DEM: the structure tensor of the elevation.

Gradient by Gaussian derivatives (sigma_d = 400 m), tensor components smoothed at the integration scale sigma_i (1.5, 3, 6 km). NaN (no ground) is handled by normalized convolution: the mask
is smoothed too and the estimate is the ratio, so the sea and the border do not pull the field to zero. Per cell:
  phi  axis of the terrain = direction ALONG the contours (valley / ridge direction), orientation in [0, pi), radians from east (Lambert-93 x), counter-clockwise;
  coh  coherence (l1 - l2) / (l1 + l2) in [0, 1]: 1 = parallel ridges, 0 = no preferred direction (a bump, a plain);
  energy  l1 + l2, mean squared slope (dimensionless).
Cells with no ground, or with less than half of their smoothing support on ground, are NaN.

    common/memguard.sh 3 .venv/bin/python -m analyses.motion.model.v2.heading.axis_field [--sigma-i-km 3]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

DEM = Path("/Volumes/SSD_DISANTE/xc-lab/universality/dem_bdalti25_mean200m_sea0nodata")
# SSD_DISANTE has 1.8 GB free: the maps (130 MB per array) go to SSD_DATA.
CACHE = Path("/Volumes/SSD_DATA/xc-lab/model_v2")
SIGMA_D_M = 400.0
SIGMAS_I_KM = (1.5, 3.0, 6.0)
MIN_SUPPORT = 0.5  # a cell is valid when this share of its smoothing support is ground


def folder(sigma_i_km, sigma_d_m=SIGMA_D_M, root=CACHE):
    return Path(root) / f"terrain_axis_dem200_sd{sigma_d_m:g}_si{sigma_i_km:g}"


def _smooth(a, sigma, **kw):
    return ndimage.gaussian_filter(a, sigma, mode="constant", cval=0.0, **kw)


def gradient(dem, cell=200.0, sigma_d_m=SIGMA_D_M):
    """(gx, gy, valid): gradient (east, north; m/m) of the normalized-convolution smooth of the DEM at sigma_d; valid = ground cell with enough support. Row 0 is the northern edge."""
    sd = sigma_d_m / cell
    m = np.isfinite(dem)
    mf = m.astype(np.float32)
    f0 = np.where(m, dem, 0).astype(np.float32)
    Gm, Gf = _smooth(mf, sd), _smooth(f0, sd)
    s = Gf / np.maximum(Gm, 1e-6)
    out = []
    for order, sign in (((0, 1), 1.0), ((1, 0), -1.0)):  # d/d column = east; d/d row = south
        d = (_smooth(f0, sd, order=order) - s * _smooth(mf, sd, order=order)) / np.maximum(Gm, 1e-6)
        out.append((sign / cell) * d)
    valid = m & (Gm >= MIN_SUPPORT)
    return out[0], out[1], valid


def structure_axis(dem, cell=200.0, sigma_d_m=SIGMA_D_M, sigma_i_km=3.0):
    """(phi, coh, energy) float32 arrays of the shape of dem."""
    gx, gy, valid = gradient(dem, cell, sigma_d_m)
    return axis_from_gradient(gx, gy, valid, cell, sigma_i_km)


def axis_from_gradient(gx, gy, valid, cell, sigma_i_km):
    si = sigma_i_km * 1e3 / cell
    v = valid.astype(np.float32)
    Gv = np.maximum(_smooth(v, si), 1e-6)
    J = []
    for a, b in ((gx, gx), (gx, gy), (gy, gy)):
        J.append(_smooth(np.where(valid, a * b, 0).astype(np.float32), si) / Gv)
    Jxx, Jxy, Jyy = J
    ok = valid & (Gv >= MIN_SUPPORT)
    tr = Jxx + Jyy
    th_g = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)  # direction of the steepest slope (larger eigenvector)
    phi = np.mod(th_g + np.pi / 2, np.pi)  # contours run across it
    coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / np.maximum(tr, 1e-12)
    phi, coh, tr = (np.where(ok, a, np.nan).astype(np.float32) for a in (phi, np.clip(coh, 0, 1), tr))
    return phi, coh, tr


class AxisField:
    """Memory-mapped (phi, coh) maps of one sigma_i; `at(x, y)` samples them at Lambert-93 positions (nearest cell), NaN off the grid or on no ground."""

    def __init__(self, sigma_i_km=3.0, root=CACHE):
        f = folder(sigma_i_km, root=root)
        g = json.loads((DEM / "grid.json").read_text())
        self.x0, self.y0, self.cell = g["x0"], g["y0"], g["cell"]
        self.phi = np.load(f / "phi.npy", mmap_mode="r")
        self.coh = np.load(f / "coh.npy", mmap_mode="r")
        self.shape = self.phi.shape

    def index(self, x, y):
        c = np.floor((np.asarray(x, float) - self.x0) / self.cell).astype(np.int64)
        r = np.floor((self.y0 - np.asarray(y, float)) / self.cell).astype(np.int64)
        ok = (r >= 0) & (r < self.shape[0]) & (c >= 0) & (c < self.shape[1])
        return np.where(ok, r, 0), np.where(ok, c, 0), ok

    def at(self, x, y):
        r, c, ok = self.index(x, y)
        phi = np.where(ok, self.phi[r, c], np.nan).astype(float)
        coh = np.where(ok, self.coh[r, c], np.nan).astype(float)
        return phi, coh


def build(sigma_i_km, root=CACHE):
    dem = np.load(DEM / "elevation_200m.npy", mmap_mode="r")
    g = json.loads((DEM / "grid.json").read_text())
    t0 = time.time()
    phi, coh, en = structure_axis(np.asarray(dem), g["cell"], SIGMA_D_M, sigma_i_km)
    f = folder(sigma_i_km, root=root)
    f.mkdir(parents=True, exist_ok=True)
    for name, a in (("phi", phi), ("coh", coh), ("energy", en)):
        np.save(f / f"{name}.npy", a)
    ok = np.isfinite(coh)
    (f / "PARAMETERS.md").write_text(
        f"# terrain_axis_dem200_sd{SIGMA_D_M:g}_si{sigma_i_km:g}\n\n"
        f"Structure tensor of `{DEM}/elevation_200m.npy` (200 m cells, Lambert-93, grid.json x0 y0 cell; row 0 = north edge). Written by "
        "`analyses/motion/model/v2/heading/axis_field.py` (do not edit by hand).\n\n"
        f"- Gradient: Gaussian derivatives at sigma_d = {SIGMA_D_M:g} m, normalized convolution for NaN (sea, border).\n"
        f"- Tensor components smoothed at sigma_i = {sigma_i_km:g} km (normalized convolution); a cell is NaN when it has no ground or less than {MIN_SUPPORT:g} of its smoothing support on ground.\n"
        "- `phi.npy` float32: axis along the contours (valley / ridge direction), in [0, pi), radians from east, counter-clockwise (x east, y north).\n"
        "- `coh.npy` float32: coherence (l1 - l2) / (l1 + l2) in [0, 1]. `energy.npy` float32: l1 + l2 (mean squared slope).\n"
        f"- {int(ok.sum()):,} valid cells; mean coherence {float(np.nanmean(coh)):.3f}. Build time {time.time() - t0:.0f} s.\n")
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sigma-i-km", type=float, nargs="*", default=list(SIGMAS_I_KM))
    a = ap.parse_args()
    for s in a.sigma_i_km:
        print(build(s), flush=True)


if __name__ == "__main__":
    main()
