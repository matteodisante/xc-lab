"""Model v2, step 2b: the second terrain term, attraction in x toward guide lines (crests or valleys), on top of the heading lock of step 2a.

Guide field: topographic position index psi_sigma = z - G_sigma * z (normalized convolution for NaN) of the 200 m DEM, sigma = 1, 2, 4 km, and its gradient (Gaussian derivative sigma_d = 400 m, as the axis
field). psi > 0 is a crest, psi < 0 a valley. The heading increment per km of arc (`heading_step`, public, shared with the time-domain simulator):

    d theta = - a_g sin(theta - theta_g) dl - A_n(c) sin 2 (theta - phi) dl - b min(|g_perp| / g_med, 3) sin(theta - arg g_perp) dl + sqrt(2 D dl) xi (+ turn-back jumps)

g = s grad psi (s = +1 crest, -1 valley), g_perp its component across the axis (on the normal to phi; g itself where phi is NaN). It pulls the heading toward the guide line across the axis and vanishes on it.

    common/memguard.sh 4 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.sim.guide --stage tpi
    common/memguard.sh 6 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.sim.guide --stage select
    common/memguard.sh 12 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.sim.guide --stage scan
    common/memguard.sh 3 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.sim.guide --stage figure
"""

import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy import ndimage

from analyses.motion.model.v2.heading import axis_field as af
from analyses.motion.model.v2.heading import heading as hd
from analyses.motion.model.v2.heading import inputs as ip
from analyses.motion.model.v2.sim import axis_test as at

HERE = Path(__file__).parent
OUT = HERE / "out" / "step2b"
TPI_ROOT = Path("/Volumes/SSD_DATA/xc-lab/model_v2")
SIGMAS_KM = (1.0, 2.0, 4.0)
SIGMA_D_M = af.SIGMA_D_M
B_SCAN = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2)  # the brief gave up to 0.8; the data mean psi was not reached there, so 1.6 and 3.2 are added
MULTS = (1.0, 2.0)
W_CAP = 3.0
DL_KM = at.DL_KM


def tpi_folder(sigma_km):
    return TPI_ROOT / f"tpi_dem200_s{sigma_km:g}"


# ------------------------------------------------------------------------------------------------------------ the guide field
def tpi(dem, cell, sigma_km):
    """psi = z - G_sigma * z by normalized convolution (NaN ignored); NaN where the cell has no ground or less than half of its smoothing support on ground."""
    s = sigma_km * 1e3 / cell
    m = np.isfinite(dem)
    mf = m.astype(np.float32)
    f0 = np.where(m, dem, 0).astype(np.float32)
    Gm = ndimage.gaussian_filter(mf, s, mode="constant", cval=0.0)
    Gf = ndimage.gaussian_filter(f0, s, mode="constant", cval=0.0)
    psi = f0 - Gf / np.maximum(Gm, 1e-6)
    return np.where(m & (Gm >= af.MIN_SUPPORT), psi, np.nan).astype(np.float32)


def build_tpi(sigma_km):
    t0 = time.time()
    dem = np.asarray(np.load(af.DEM / "elevation_200m.npy", mmap_mode="r"))
    g = json.loads((af.DEM / "grid.json").read_text())
    psi = tpi(dem, g["cell"], sigma_km)
    gx, gy, valid = af.gradient(psi, g["cell"], SIGMA_D_M)
    gx, gy = (np.where(valid, a, np.nan).astype(np.float32) for a in (gx, gy))
    f = tpi_folder(sigma_km)
    f.mkdir(parents=True, exist_ok=True)
    for name, a in (("psi", psi), ("gx", gx), ("gy", gy)):
        np.save(f / f"{name}.npy", a)
    (f / "PARAMETERS.md").write_text(
        f"# tpi_dem200_s{sigma_km:g}\n\nTopographic position index of `{af.DEM}/elevation_200m.npy` (200 m cells, Lambert-93, grid.json x0 y0 cell; row 0 = north edge). Written by "
        "`analyses/motion/model/v2/sim/guide.py --stage tpi` (do not edit by hand).\n\n"
        f"- `psi.npy` float32 (m): z - G_sigma * z, sigma = {sigma_km:g} km, normalized convolution for NaN (sea, border); NaN where the cell has no ground or less than {af.MIN_SUPPORT:g} of its support on ground. Psi > 0 crest, < 0 valley.\n"
        f"- `gx.npy`, `gy.npy` float32 (m/m): gradient of psi (east, north) by Gaussian derivatives at sigma_d = {SIGMA_D_M:g} m (`axis_field.gradient`).\n"
        f"- {int(np.isfinite(psi).sum()):,} valid cells; std of psi {float(np.nanstd(psi)):.1f} m. Build time {time.time() - t0:.0f} s.\n")
    return f


class Maps:
    """Memory-mapped psi, gx, gy of one sigma on the DEM grid; `at` and `grad` sample the nearest cell at Lambert-93 positions (NaN off the grid or on no ground)."""

    def __init__(self, sigma_km):
        f = tpi_folder(sigma_km)
        g = json.loads((af.DEM / "grid.json").read_text())
        self.x0, self.y0, self.cell = g["x0"], g["y0"], g["cell"]
        self.psi, self.gx, self.gy = (np.load(f / f"{k}.npy", mmap_mode="r") for k in ("psi", "gx", "gy"))
        self.shape = self.psi.shape

    def _ix(self, x, y):
        c = np.floor((np.asarray(x, float) - self.x0) / self.cell).astype(np.int64)
        r = np.floor((self.y0 - np.asarray(y, float)) / self.cell).astype(np.int64)
        ok = (r >= 0) & (r < self.shape[0]) & (c >= 0) & (c < self.shape[1])
        return np.where(ok, r, 0), np.where(ok, c, 0), ok

    def at(self, x, y):
        r, c, ok = self._ix(x, y)
        return np.where(ok, self.psi[r, c], np.nan).astype(float)

    def grad(self, x, y):
        r, c, ok = self._ix(x, y)
        return np.where(ok, self.gx[r, c], np.nan).astype(float), np.where(ok, self.gy[r, c], np.nan).astype(float)


def perp_gradient(gx, gy, phi):
    """Component of g across the axis (on the normal to phi), as a vector; g itself where phi is NaN."""
    okp = np.isfinite(phi)
    p0 = np.where(okp, phi, 0.0)
    nx, ny = -np.sin(p0), np.cos(p0)
    gn = gx * nx + gy * ny
    return np.where(okp, gn * nx, gx), np.where(okp, gn * ny, gy)


# ------------------------------------------------------------------------------------------------------------ the heading increment
def heading_step(theta, x, y, dl_km, P, rng):
    """New heading of walkers at (x, y) in m after dl_km of arc: goal pull, axis lock, guide, noise, turn-back jumps. P (dict): F (axis field with .at -> phi, c), tg and a_g (goal direction, pull; scalar or
    array like theta), A_n (4 values per km by coherence bin, lock multiplier m included), D (per km), lam (turn-backs per km), guide (Maps), sign (+1 crest, -1 valley), g_med, form.
    form "tilt" (default): the lock keeps its strength and aims at the axis branch t (phi or phi + pi, the one nearer to theta) tilted toward the guide line, theta* = arg(t + k min(|g_perp| / g_med, 3) u_perp),
    u_perp the unit vector of g_perp (P["k"] = tilt gain; 0 or no guide: theta* = t); the lock term is - A_n(c) sin(theta - theta*) dl; no lock term where phi is NaN.
    form "drift" (step 2b-ter): walker A (lock - A_n sin 2 (theta - phi), no heading guide term); the guide acts on the position, see `position_step`.
    form "traffic" (step 2d): walker A whose axial lock uses the axis of real traffic: P["T"] (field with .at -> phi_T, c_T) and P["A_T"] (4 values per km by c_T bin, multiplier included) instead of F and A_n; P["F"] is not used.
    form "corridor" (step 2d-bis): as "traffic" for the heading; the position drift toward the traffic density is `position_step`.
    form "pull" (step 2b, kept for reproducibility): lock - A_n sin 2 (theta - phi) dl and an extra heading pull - b min(|g_perp| / g_med, 3) sin(theta - arg g_perp) dl (P["b"])."""
    n = len(theta)
    traffic = P.get("form") in ("traffic", "corridor")
    phi, c = (P["T"] if traffic else P["F"]).at(x, y)
    okp = np.isfinite(phi)
    p0 = np.where(okp, phi, 0.0)
    if P.get("form") == "streamline":  # step 2b-quater: theta = phi or phi + pi, whichever is nearer; unchanged where phi is NaN (no noise, no goal, no jumps)
        return np.where(okp, np.where(np.cos(theta - p0) >= 0, p0, p0 + np.pi), theta)
    A = at.lock_of(c, P["A_T"] if traffic else P["A_n"])
    d = -P["a_g"] * np.sin(theta - P["tg"]) * dl_km
    sgn = P.get("sign", 1.0)
    if P.get("form", "tilt") in ("pull", "drift", "traffic"):
        d = d - A * np.sin(2 * (theta - p0)) * dl_km
        if P.get("b", 0.0) > 0 and P.get("guide") is not None:
            gx, gy = P["guide"].grad(x, y)
            px, py = perp_gradient(sgn * gx, sgn * gy, phi)
            mag = np.hypot(px, py)
            w = np.where(np.isfinite(mag), np.minimum(mag / P["g_med"], W_CAP), 0.0)
            ang = np.where(np.isfinite(mag), np.arctan2(py, px), 0.0)
            d = d - P["b"] * w * np.sin(theta - ang) * dl_km
    else:
        t = np.where(np.cos(theta - p0) >= 0, p0, p0 + np.pi)
        vx, vy = np.cos(t), np.sin(t)
        if P.get("k", 0.0) > 0 and P.get("guide") is not None:
            gx, gy = P["guide"].grad(x, y)
            gn = sgn * (gx * -np.sin(p0) + gy * np.cos(p0))  # component of g across the axis (on the normal to phi)
            w = np.where(np.isfinite(gn), np.minimum(np.abs(gn) / P["g_med"], W_CAP), 0.0)
            s_ = np.where(np.isfinite(gn), np.sign(gn), 0.0)
            vx, vy = vx + P["k"] * w * s_ * -np.sin(p0), vy + P["k"] * w * s_ * np.cos(p0)
        d = d - np.where(okp, A * np.sin(theta - np.arctan2(vy, vx)), 0.0) * dl_km
    xi = rng.normal(size=n)
    jump = rng.uniform(size=n) < P["lam"] * dl_km
    ja = np.pi + rng.uniform(-at.JUMP_SPREAD, at.JUMP_SPREAD, n)
    return theta + d + np.sqrt(2 * P["D"] * dl_km) * xi + np.where(jump, ja, 0.0)


def position_step(theta, x, y, dl_km, P, phi=None):
    """Position increment (dx, dy) in m of a step of dl_km along the heading theta plus the guide drift (form "drift"): dl [e(theta) + u0 min(|g_perp| / g_med, 3) u_perp], u_perp the unit vector of g_perp (g itself where
    phi is NaN), g = sign * grad psi; P["u0"] is the drift in units of the forward speed (0 or no guide: straight along theta)."""
    dx, dy = dl_km * 1e3 * np.cos(theta), dl_km * 1e3 * np.sin(theta)
    if P.get("form") == "corridor" and P.get("u0", 0.0) > 0:
        # step 2d-bis: g = grad log(rho_T + 1) of the traffic field P["T"] (TrafficField: .at, .lgrad), g_perp across phi_T (g itself where phi_T is NaN)
        phi = P["T"].at(x, y)[0]
        gx, gy = P["T"].lgrad(x, y)
        px, py = perp_gradient(gx, gy, phi)
        mag = np.hypot(px, py)
        ok = np.isfinite(mag) & (mag > 0)
        w = np.where(ok, np.minimum(mag / P["g_med"], W_CAP), 0.0)
        u = dl_km * 1e3 * P["u0"] * w / np.where(ok, mag, 1.0)
        return dx + u * np.where(ok, px, 0.0), dy + u * np.where(ok, py, 0.0)
    if P.get("u0", 0.0) > 0 and P.get("guide") is not None:
        if phi is None:
            phi = P["F"].at(x, y)[0]
        sg = P.get("sign", 1.0)
        gx, gy = P["guide"].grad(x, y)
        px, py = perp_gradient(sg * gx, sg * gy, phi)
        mag = np.hypot(px, py)
        ok = np.isfinite(mag) & (mag > 0)
        w = np.where(ok, np.minimum(mag / P["g_med"], W_CAP), 0.0)
        u = dl_km * 1e3 * P["u0"] * w / np.where(ok, mag, 1.0)
        dx, dy = dx + u * np.where(ok, px, 0.0), dy + u * np.where(ok, py, 0.0)
    return dx, dy


def walk_drift(x0, y0, th0, L, tg, a_g, P, seed=1):
    """Walker with `heading_step` (form "drift") and `position_step`. Arc length is the path length of the actual positions; a route ends at floor(L / 500 m) x 500 m of arc and is sampled every 500 m of arc
    (position interpolated on the step). Same return as `walk_guide`."""
    F = P.get("Frec", P["F"])  # the field the axis samples are recorded on (default: the steering field)
    N = len(L)
    nsm = np.floor(np.asarray(L) / at.STEP_M).astype(int)
    x, y, th, tgv, agv = (np.asarray(a, float).copy() for a in (x0, y0, th0, tg, a_g))
    ncol = int(nsm.max()) + 1
    phi_s = np.full((N, ncol), np.nan, np.float32)
    x_s, y_s = np.full((N, ncol), np.nan, np.float32), np.full((N, ncol), np.nan, np.float32)
    phi_s[:, 0], x_s[:, 0], y_s[:, 0] = F.at(x, y)[0], x, y
    S = np.zeros(N * 4 * 2)
    xp, yp = x.copy(), y.copy()
    arc, knext = np.zeros(N), np.ones(N, int)
    act = np.flatnonzero(nsm >= 1)
    cap = 12 * at.SAMPLE_STEPS * nsm
    rng = np.random.default_rng(seed)
    step = 0
    while len(act):
        thn = heading_step(th[act], x[act], y[act], DL_KM, {**P, "tg": tgv[act], "a_g": agv[act]}, rng)
        dx, dy = position_step(thn, x[act], y[act], DL_KM, P)
        da = np.hypot(dx, dy)
        arc_new = arc[act] + da
        hit = (arc_new >= knext[act] * at.STEP_M) & (da > 0)
        if hit.any():
            h = np.flatnonzero(hit)
            idx = act[h]
            f = (knext[idx] * at.STEP_M - arc[idx]) / da[h]
            xs_, ys_ = x[idx] + f * dx[h], y[idx] + f * dy[h]
            k = knext[idx]
            phi_s[idx, k] = F.at(xs_, ys_)[0]
            x_s[idx, k], y_s[idx, k] = xs_, ys_
            phm, cm = F.at((xs_ + xp[idx]) / 2, (ys_ + yp[idx]) / 2)
            ok = np.isfinite(phm)
            b = np.clip(np.searchsorted(hd.COH_EDGES, np.where(ok, cm, 0), side="right") - 1, 0, 3)
            cs_ = np.cos(2 * (np.arctan2(ys_ - yp[idx], xs_ - xp[idx]) - np.where(ok, phm, 0)))
            j = (idx * 4 + b)[ok]
            S[: N * 4] += np.bincount(j, cs_[ok], N * 4)
            S[N * 4:] += np.bincount(j, minlength=N * 4)
            xp[idx], yp[idx] = xs_, ys_
            knext[idx] += 1
        th[act], x[act], y[act], arc[act] = thn, x[act] + dx, y[act] + dy, arc_new
        step += 1
        act = act[(knext[act] <= nsm[act]) & (step < cap[act])]
    return {"phi_s": phi_s, "x_s": x_s, "y_s": y_s, "S": S.reshape(2, N, 4).transpose(1, 2, 0), "n": nsm + 1}


def walk_guide(x0, y0, th0, L, tg, a_g, P, seed=1):
    """As `axis_test.walk` (same sampling, same random numbers) with `heading_step`. Returns phi_s, x_s, y_s (N, ncol), S (N, 4, 2), n."""
    F = P.get("Frec", P["F"])  # the field the axis samples are recorded on (default: the steering field)
    N = len(L)
    nsm = np.floor(np.asarray(L) / at.STEP_M).astype(int)
    ns = nsm * at.SAMPLE_STEPS
    o = np.argsort(-ns, kind="stable")
    x, y, th, tg, ag = (np.asarray(a, float)[o].copy() for a in (x0, y0, th0, tg, a_g))
    nsd = -ns[o]
    ncol = int(nsm.max()) + 1
    phi_s = np.full((N, ncol), np.nan, np.float32)
    x_s, y_s = np.full((N, ncol), np.nan, np.float32), np.full((N, ncol), np.nan, np.float32)
    S = np.zeros(N * 4 * 2)
    xp, yp = x.copy(), y.copy()
    rng = np.random.default_rng(seed)
    for i in range(int(ns.max()) + 1):
        nr = int(np.searchsorted(nsd, -i, side="right"))
        na = int(np.searchsorted(nsd, -i, side="left"))
        if i % at.SAMPLE_STEPS == 0:
            k = i // at.SAMPLE_STEPS
            phi_s[o[:nr], k] = F.at(x[:nr], y[:nr])[0]
            x_s[o[:nr], k], y_s[o[:nr], k] = x[:nr], y[:nr]
            if k >= 1:
                phm, cm = F.at((x[:nr] + xp[:nr]) / 2, (y[:nr] + yp[:nr]) / 2)
                ok = np.isfinite(phm)
                b = np.clip(np.searchsorted(hd.COH_EDGES, np.where(ok, cm, 0), side="right") - 1, 0, 3)
                cs_ = np.cos(2 * (np.arctan2(y[:nr] - yp[:nr], x[:nr] - xp[:nr]) - np.where(ok, phm, 0)))
                idx = (o[:nr] * 4 + b)[ok]
                S[: N * 4] += np.bincount(idx, cs_[ok], N * 4)
                S[N * 4:] += np.bincount(idx, minlength=N * 4)
            xp[:nr], yp[:nr] = x[:nr], y[:nr]
        if na == 0:
            break
        th[:na] = heading_step(th[:na], x[:na], y[:na], DL_KM, {**P, "tg": tg[:na], "a_g": ag[:na]}, rng)
        x[:na] += DL_KM * 1e3 * np.cos(th[:na])
        y[:na] += DL_KM * 1e3 * np.sin(th[:na])
    return {"phi_s": phi_s, "x_s": x_s, "y_s": y_s, "S": S.reshape(2, N, 4).transpose(1, 2, 0), "n": nsm + 1}


# ------------------------------------------------------------------------------------------------------------ step 2: which lines, which sigma
def psi_sums(psi, n):
    """(N, 2): per route sum of psi over the samples 0 .. n - 1 (NaN dropped) and their number."""
    col = np.arange(psi.shape[1])[None]
    m = np.isfinite(psi) & (col < np.asarray(n)[:, None])
    return np.stack([np.where(m, psi, 0).sum(1), m.sum(1)], 1)


def null_positions(st, seed, ncol):
    """Straight lines of `axis_test.null_pair_sums` (same random directions): yields (px, py, n) per direction, (N, ncol) float64."""
    rng = np.random.default_rng(seed)
    N = len(st["L"])
    n = np.floor(st["L"] / at.STEP_M).astype(int) + 1
    al = rng.uniform(0, 2 * np.pi, (N, hd.N_NULL))
    s = np.arange(ncol) * at.STEP_M
    for d in range(hd.N_NULL):
        yield st["x0"][:, None] + s[None] * np.cos(al[:, d])[:, None], st["y0"][:, None] + s[None] * np.sin(al[:, d])[:, None], n


def run_select(sample=1.0):
    t0 = time.time()
    st = at.load_starts(sample)
    st = {k: v for k, v in st.items() if np.ndim(v) > 0}
    X, Y, n = at.load_routes(sample)
    N = len(n)
    W = at.boot_weights(N, at.SEED + 1)
    F = af.AxisField(hd.SIGMAS[hd.MAIN])
    col = np.arange(X.shape[1])[None]
    valid = col < n[:, None]
    res = {"sigmas_km": SIGMAS_KM, "n_flights": N, "note": "psi_sigma along the real routes (0.5 km samples) and 4 straight random lines per flight from the same starts; excess = (mean data - mean null) / std null (pooled)"}
    best = None
    for sg in SIGMAS_KM:
        M = Maps(sg)
        pd_ = M.at(np.nan_to_num(X), np.nan_to_num(Y))
        pd_[~valid] = np.nan
        nulls, ps_null = [], 0
        for px, py, nn in null_positions(st, at.SEED + 2, X.shape[1]):
            pn = M.at(px, py)
            pn[~valid] = np.nan
            nulls.append(pn[np.isfinite(pn)])
            ps_null = ps_null + psi_sums(pn, nn)
        vd, vn = pd_[np.isfinite(pd_)], np.concatenate(nulls)
        sd = psi_sums(pd_, n)
        md = W @ sd[:, 0] / (W @ sd[:, 1])
        mn = W @ ps_null[:, 0] / (W @ ps_null[:, 1])
        ex = (md - mn) / vn.std()
        ent = {"data": {"mean": at.bandof(md), "p10_50_90": np.percentile(vd, [10, 50, 90]), "samples": int(len(vd))},
               "null": {"mean": at.bandof(mn), "p10_50_90": np.percentile(vn, [10, 50, 90]), "std": float(vn.std()), "samples": int(len(vn))},
               "excess_std": at.bandof(ex), "sign": "crest (+)" if ex[0] > 0 else "valley (-)"}
        res[f"s{sg:g}"] = ent
        print(f"sigma {sg:g} km: data mean {md[0]:.1f} m null {mn[0]:.1f} m, std null {vn.std():.1f} m, excess {ex[0]:.3f}", flush=True)
        if best is None or abs(ex[0]) > abs(best[1]):
            best = (sg, ex[0], md[0])
    sg, ex0, md0 = best
    sign = 1.0 if ex0 > 0 else -1.0
    M = Maps(sg)
    gx, gy = M.grad(np.nan_to_num(X), np.nan_to_num(Y))
    phi = F.at(np.nan_to_num(X), np.nan_to_num(Y))[0]
    px, py = perp_gradient(sign * gx, sign * gy, phi)
    mag = np.hypot(px, py)
    g_med = float(np.nanmedian(mag[valid & np.isfinite(mag)]))
    res["chosen"] = {"sigma_km": sg, "sign": sign, "excess_std": ex0, "data_mean_psi_m": md0, "g_med": g_med}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "select.json").write_text(json.dumps(hd.tolist(res), indent=1))
    print("chosen", res["chosen"], f"{time.time() - t0:.0f} s", flush=True)
    return res


# ------------------------------------------------------------------------------------------------------------ step 3-4: scan
G = {}


def run_job(args):
    b, mult = args
    t0 = time.time()
    st, p, sel = G["st"], G["p"], G["sel"]
    F = af.AxisField(hd.SIGMAS[hd.MAIN])
    M = Maps(sel["sigma_km"])
    P = {"F": F, "A_n": np.array(p["A_n"]) * mult, "D": p["D"], "lam": p["lam"], "b": b, "guide": M, "sign": sel["sign"], "g_med": sel["g_med"], "form": "pull"}
    r = walk_guide(st["x0"], st["y0"], st["theta0"], st["L"], G["tg"], G["a_g"], P, seed=at.SEED + 3)
    sm = at.all_sums(r["phi_s"], r["x_s"], r["y_s"], r["n"])
    psi = M.at(np.nan_to_num(r["x_s"]), np.nan_to_num(r["y_s"]))
    psi[np.isnan(r["x_s"])] = np.nan
    return (b, mult), sm, r["S"], psi_sums(psi, r["n"]), time.time() - t0


def measures(sm, S, ps, W):
    g = at.ground_measures(sm, W)
    u = list(np.array(ip.LAGS6) * ip.STEP_KM)
    T = np.einsum("dn,nk->dk", W, ps)
    return {"ell_km": g["ell_km"], "r_n_km": g["r_n_km"], "psi_mean_m": at.bandof(T[:, 0] / T[:, 1]), "S_bins": at.bandof(at.s_bins(S, W)), "R20_over_20": g["R20_over_20"],
            "R_over_u": {str(k): g["R_over_u"]["value"][u.index(k)] for k in (4.0, 12.0, 24.0)}, "C_r": g["C_r"], "r_mean_km": g["r_mean_km"], "R_over_u_curve": g["R_over_u"]}


def run_batch(jobs, workers, W):
    out = {}
    with get_context("fork").Pool(min(workers, len(jobs))) as pool:
        for key, sm, S, ps, sec in pool.imap_unordered(run_job, jobs):
            out[key] = measures(sm, S, ps, W)
            out[key]["seconds"] = sec
            print(f"b {key[0]:g} lock x{key[1]:g}: r_n {out[key]['r_n_km']['value']:.1f} l_n {out[key]['ell_km']['value']:.1f} psi {out[key]['psi_mean_m']['value']:.1f} m ({sec:.0f} s)", flush=True)
    return out


def run_scan(workers=5):
    t0 = time.time()
    sel = json.loads((OUT / "select.json").read_text())
    G["sel"] = sel["chosen"]
    st = at.load_starts()
    lam = float(st["lam_per_km"])
    st = {k: v for k, v in st.items() if np.ndim(v) > 0}
    inp = json.loads(at.INPUTS.read_text())
    p, cls = at.read_params(inp, lam)
    tg, a_g, ci, windy = at.flight_goals(st, p, cls, at.SEED)
    G.update(st=st, p=p, tg=tg, a_g=a_g)
    N = len(st["L"])
    W = at.boot_weights(N, at.SEED + 1)
    target = sel["chosen"]["data_mean_psi_m"]
    scan = run_batch([(b, m) for m in MULTS for b in B_SCAN], workers, W)
    chosen = {}
    for m in MULTS:
        bs = np.array(B_SCAN)
        pm = np.array([scan[(b, m)]["psi_mean_m"]["value"] for b in B_SCAN])
        o = np.argsort(pm)
        reach = bool(pm.min() <= target <= pm.max())
        chosen[m] = float(np.interp(target, pm[o], bs[o]))
        print(f"lock x{m:g}: psi {np.round(pm, 1)} target {target:.1f} -> b {chosen[m]:.3f} (reachable {reach})", flush=True)
    final = run_batch([(chosen[m], m) for m in MULTS], workers, W)
    key = lambda k: f"b{k[0]:g}_x{k[1]:g}"
    res = {"selection": sel["chosen"], "target_data_psi_m": target, "b_scan": B_SCAN, "lock_mult": MULTS,
           "params": {"D": p["D"], "A_n": p["A_n"], "lam_per_km": lam, "g_cap": W_CAP, "seed": at.SEED + 3, "bootstrap": "flights, 100 draws", "note": "b chosen by mean psi along simulated routes = data; r_n and l_n are the test"},
           "scan": {key(k): {"b": k[0], "lock_mult": k[1], **v} for k, v in scan.items()},
           "chosen": {f"x{m:g}": {"b": chosen[m], "lock_mult": m, **final[(chosen[m], m)]} for m in MULTS}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "guide.json").write_text(json.dumps(hd.tolist(res), indent=1))
    print("wrote", OUT / "guide.json", f"{(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------------------------------------------------ step 2b-bis: tilted lock
M_GRID = (1.0, 1.5, 2.0, 3.0)
K_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
S_TOL, PSI_TOL_M = 0.02, 5.0


def run_job2(args):
    m, k = args
    t0 = time.time()
    st, p, sel = G["st"], G["p"], G["sel"]
    F = af.AxisField(hd.SIGMAS[hd.MAIN])
    M = Maps(sel["sigma_km"])
    P = {"F": F, "A_n": np.array(p["A_n"]) * m, "D": p["D"], "lam": p["lam"], "k": k, "guide": M, "sign": sel["sign"], "g_med": sel["g_med"], "form": "tilt"}
    r = walk_guide(st["x0"], st["y0"], st["theta0"], st["L"], G["tg"], G["a_g"], P, seed=at.SEED + 3)
    sm = at.all_sums(r["phi_s"], r["x_s"], r["y_s"], r["n"])
    psi = M.at(np.nan_to_num(r["x_s"]), np.nan_to_num(r["y_s"]))
    psi[np.isnan(r["x_s"])] = np.nan
    return (m, k), sm, r["S"], psi_sums(psi, r["n"]), time.time() - t0


def run_batch2(jobs, workers, W):
    out = {}
    with get_context("fork").Pool(min(workers, len(jobs))) as pool:
        for key, sm, S, ps, sec in pool.imap_unordered(run_job2, jobs):
            out[key] = measures(sm, S, ps, W)
            out[key]["seconds"] = sec
            e = out[key]
            print(f"m {key[0]:g} k {key[1]:g}: r_n {e['r_n_km']['value']:.1f} l_n {e['ell_km']['value']:.1f} psi {e['psi_mean_m']['value']:.1f} R24/24 {e['R_over_u']['24.0']:.2f} ({sec:.0f} s)", flush=True)
    return out


def misfit(S, psi, S_data, psi_data):
    """sum over the bins of (dS / 0.02)^2 + (dPsi / 5 m)^2; arrays broadcast on leading axes."""
    return (((np.asarray(S) - S_data) / S_TOL) ** 2).sum(-1) + ((np.asarray(psi) - psi_data) / PSI_TOL_M) ** 2


def run_guidance(workers=5):
    from scipy.interpolate import RegularGridInterpolator

    t0 = time.time()
    sel = json.loads((OUT / "select.json").read_text())
    G["sel"] = sel["chosen"]
    st = at.load_starts()
    lam = float(st["lam_per_km"])
    st = {k: v for k, v in st.items() if np.ndim(v) > 0}
    inp = json.loads(at.INPUTS.read_text())
    p, cls = at.read_params(inp, lam)
    tg, a_g, ci, windy = at.flight_goals(st, p, cls, at.SEED)
    G.update(st=st, p=p, tg=tg, a_g=a_g)
    W = at.boot_weights(len(st["L"]), at.SEED + 1)
    S_data = np.array([inp["item2"]["open"][at.TERRAIN][f"bin{q}"]["S"]["value"] for q in range(4)])
    psi_data = sel["chosen"]["data_mean_psi_m"]
    grid = run_batch2([(m, k) for m in M_GRID for k in K_GRID], workers, W)
    Sg = np.array([[grid[(m, k)]["S_bins"]["value"] for k in K_GRID] for m in M_GRID])
    Pg = np.array([[grid[(m, k)]["psi_mean_m"]["value"] for k in K_GRID] for m in M_GRID])
    mf = misfit(Sg, Pg, S_data, psi_data)
    i, j = np.unravel_index(np.argmin(mf), mf.shape)
    mm, kk = np.linspace(M_GRID[0], M_GRID[-1], 121), np.linspace(K_GRID[0], K_GRID[-1], 241)
    MM, KK = np.meshgrid(mm, kk, indexing="ij")
    pts = np.stack([MM.ravel(), KK.ravel()], 1)
    Si = np.stack([RegularGridInterpolator((M_GRID, K_GRID), Sg[..., q])(pts) for q in range(4)], 1)
    Pi = RegularGridInterpolator((M_GRID, K_GRID), Pg)(pts)
    mfi = misfit(Si, Pi, S_data, psi_data)
    a = int(np.argmin(mfi))
    m_star, k_star = float(pts[a, 0]), float(pts[a, 1])
    print(f"grid optimum m {M_GRID[i]:g} k {K_GRID[j]:g} misfit {mf[i, j]:.1f}; interpolated optimum m {m_star:.2f} k {k_star:.2f} misfit {mfi[a]:.1f}", flush=True)
    fin = run_batch2([(m_star, k_star)], 1, W)[(m_star, k_star)]
    mf_fin = float(misfit(fin["S_bins"]["value"], fin["psi_mean_m"]["value"], S_data, psi_data))
    print(f"rerun at the optimum: misfit {mf_fin:.1f}", flush=True)
    res = {"selection": sel["chosen"], "data": {"S_bins": S_data, "psi_mean_m": psi_data}, "m_grid": M_GRID, "k_grid": K_GRID,
           "params": {"D": p["D"], "A_n": p["A_n"], "lam_per_km": lam, "g_cap": W_CAP, "seed": at.SEED + 3, "bootstrap": "flights, 100 draws", "form": "tilt",
                      "calibration": f"minimize sum_bins (dS / {S_TOL})^2 + (dPsi / {PSI_TOL_M} m)^2 over m x k (linear interpolation of S and Psi between grid points); r_n, l_n, R(u)/u are the test"},
           "grid": {f"m{m:g}_k{k:g}": {"m": m, "k": k, "misfit": float(mf[a_, b_]), **grid[(m, k)]} for a_, m in enumerate(M_GRID) for b_, k in enumerate(K_GRID)},
           "grid_optimum": {"m": M_GRID[i], "k": K_GRID[j], "misfit": float(mf[i, j])},
           "chosen": {"m": m_star, "k": k_star, "misfit_interpolated": float(mfi[a]), "misfit_rerun": mf_fin, **fin}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "guide2.json").write_text(json.dumps(hd.tolist(res), indent=1))
    print("wrote", OUT / "guide2.json", f"{(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------------------------------------------------ step 2b-ter: drift of the position
SIGMAS_DRIFT = (1.0, 2.0)
M_DRIFT = (1.0, 1.5, 2.0)
U_DRIFT = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8)


def g_med_of(sigma, sign, X, Y, n, F):
    M = Maps(sigma)
    valid = np.arange(X.shape[1])[None] < n[:, None]
    gx, gy = M.grad(np.nan_to_num(X), np.nan_to_num(Y))
    phi = F.at(np.nan_to_num(X), np.nan_to_num(Y))[0]
    px, py = perp_gradient(sign * gx, sign * gy, phi)
    mag = np.hypot(px, py)
    return float(np.nanmedian(mag[valid & np.isfinite(mag)]))


def run_job3(args):
    sg, m, u0 = args
    t0 = time.time()
    st, p = G["st"], G["p"]
    M = Maps(sg)
    P = {"F": af.AxisField(hd.SIGMAS[hd.MAIN]), "A_n": np.array(p["A_n"]) * m, "D": p["D"], "lam": p["lam"], "u0": u0, "guide": M, "sign": 1.0, "g_med": G["gm"][sg], "form": "drift"}
    r = walk_drift(st["x0"], st["y0"], st["theta0"], st["L"], G["tg"], G["a_g"], P, seed=at.SEED + 3)
    sm = at.all_sums(r["phi_s"], r["x_s"], r["y_s"], r["n"])
    psi = M.at(np.nan_to_num(r["x_s"]), np.nan_to_num(r["y_s"]))
    psi[np.isnan(r["x_s"])] = np.nan
    return (sg, m, u0), sm, r["S"], psi_sums(psi, r["n"]), time.time() - t0


def run_batch3(jobs, workers, W):
    out = {}
    with get_context("fork").Pool(min(workers, len(jobs))) as pool:
        for key, sm, S, ps, sec in pool.imap_unordered(run_job3, jobs):
            out[key] = measures(sm, S, ps, W)
            out[key]["seconds"] = sec
            e = out[key]
            print(f"sigma {key[0]:g} m {key[1]:g} u0 {key[2]:g}: r_n {e['r_n_km']['value'] or float('nan'):.1f} l_n {e['ell_km']['value'] or float('nan'):.1f} psi {e['psi_mean_m']['value']:.1f} R24/24 {e['R_over_u']['24.0']:.2f} ({sec:.0f} s)", flush=True)
    return out


def run_drift(workers=5):
    from scipy.interpolate import RegularGridInterpolator

    t0 = time.time()
    sel = json.loads((OUT / "select.json").read_text())
    st = at.load_starts()
    lam = float(st["lam_per_km"])
    st = {k: v for k, v in st.items() if np.ndim(v) > 0}
    inp = json.loads(at.INPUTS.read_text())
    p, cls = at.read_params(inp, lam)
    tg, a_g, ci, windy = at.flight_goals(st, p, cls, at.SEED)
    X, Y, n = at.load_routes()
    F = af.AxisField(hd.SIGMAS[hd.MAIN])
    gm = {sg: g_med_of(sg, 1.0, X, Y, n, F) for sg in SIGMAS_DRIFT}
    del X, Y
    G.update(st=st, p=p, tg=tg, a_g=a_g, gm=gm)
    W = at.boot_weights(len(st["L"]), at.SEED + 1)
    S_data = np.array([inp["item2"]["open"][at.TERRAIN][f"bin{q}"]["S"]["value"] for q in range(4)])
    grid = run_batch3([(sg, m, u) for sg in SIGMAS_DRIFT for m in M_DRIFT for u in U_DRIFT], workers, W)
    res = {"data": {"S_bins": S_data, "psi_mean_m": {f"s{sg:g}": sel[f"s{sg:g}"]["data"]["mean"]["value"] for sg in SIGMAS_DRIFT}}, "g_med": {f"s{sg:g}": gm[sg] for sg in SIGMAS_DRIFT},
           "m_grid": M_DRIFT, "u0_grid": U_DRIFT, "sigmas_km": SIGMAS_DRIFT,
           "params": {"D": p["D"], "A_n": p["A_n"], "lam_per_km": lam, "g_cap": W_CAP, "seed": at.SEED + 3, "bootstrap": "flights, 100 draws", "form": "drift",
                      "calibration": f"per sigma: minimize sum_bins (dS / {S_TOL})^2 + (dPsi_sigma / {PSI_TOL_M} m)^2 over m x u0, linear interpolation between grid points; r_n, l_n, R(u)/u are the test"},
           "sigma": {}}
    for sg in SIGMAS_DRIFT:
        psi_data = sel[f"s{sg:g}"]["data"]["mean"]["value"]
        Sg = np.array([[grid[(sg, m, u)]["S_bins"]["value"] for u in U_DRIFT] for m in M_DRIFT])
        Pg = np.array([[grid[(sg, m, u)]["psi_mean_m"]["value"] for u in U_DRIFT] for m in M_DRIFT])
        mf = misfit(Sg, Pg, S_data, psi_data)
        i, j = np.unravel_index(np.argmin(mf), mf.shape)
        mm, uu = np.linspace(M_DRIFT[0], M_DRIFT[-1], 101), np.linspace(U_DRIFT[0], U_DRIFT[-1], 161)
        MM, UU = np.meshgrid(mm, uu, indexing="ij")
        pts = np.stack([MM.ravel(), UU.ravel()], 1)
        Si = np.stack([RegularGridInterpolator((M_DRIFT, U_DRIFT), Sg[..., q])(pts) for q in range(4)], 1)
        Pi = RegularGridInterpolator((M_DRIFT, U_DRIFT), Pg)(pts)
        mfi = misfit(Si, Pi, S_data, psi_data)
        a = int(np.argmin(mfi))
        m_star, u_star = float(pts[a, 0]), float(pts[a, 1])
        print(f"sigma {sg:g}: grid optimum m {M_DRIFT[i]:g} u0 {U_DRIFT[j]:g} misfit {mf[i, j]:.1f}; interpolated m {m_star:.2f} u0 {u_star:.3f} misfit {mfi[a]:.1f}", flush=True)
        fin = run_batch3([(sg, m_star, u_star)], 1, W)[(sg, m_star, u_star)]
        mf_fin = float(misfit(fin["S_bins"]["value"], fin["psi_mean_m"]["value"], S_data, psi_data))
        print(f"sigma {sg:g}: rerun misfit {mf_fin:.1f}", flush=True)
        res["sigma"][f"s{sg:g}"] = {"data_psi_m": psi_data, "grid": {f"m{m:g}_u{u:g}": {"m": m, "u0": u, "misfit": float(mf[a_, b_]), **grid[(sg, m, u)]} for a_, m in enumerate(M_DRIFT) for b_, u in enumerate(U_DRIFT)},
                                    "grid_optimum": {"m": M_DRIFT[i], "u0": U_DRIFT[j], "misfit": float(mf[i, j])},
                                    "chosen": {"m": m_star, "u0": u_star, "misfit_interpolated": float(mfi[a]), "misfit_rerun": mf_fin, **fin}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "guide3.json").write_text(json.dumps(hd.tolist(res), indent=1))
    print("wrote", OUT / "guide3.json", f"{(time.time() - t0) / 60:.1f} min", flush=True)


def figure3():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle
    from common import palette

    figstyle.apply(8)
    R = json.loads((OUT / "guide3.json").read_text())
    Ax = json.loads((at.OUT / "axis_test.json").read_text())["ground"]
    f_ = lambda a: np.array([np.nan if x is None else x for x in a], float)
    key = min(R["sigma"], key=lambda k: R["sigma"][k]["chosen"]["misfit_rerun"])
    ch = R["sigma"][key]["chosen"]
    col = {"data": palette.TERRAIN["high"], "null": "#777777", "A": palette.TERM["topology"], "F": "#b0303a"}
    rn = ch["r_n_km"]["value"]
    fig, ax = plt.subplots(1, 2, figsize=(figstyle.TEXT_WIDTH_IN, 2.6))
    curves = (("data", Ax["data"], "-", f"data, r_n = {Ax['data']['r_n_km']['value']:.0f} km"), ("null", Ax["null"], ":", f"straight lines, r_n = {Ax['null']['r_n_km']['value']:.0f} km"),
              ("A", Ax["A"], "-", f"A full, r_n = {Ax['A']['r_n_km']['value']:.0f} km"),
              ("F", ch, "-", f"drift (sigma {key[1:]} km, m {ch['m']:.2f}, u0 {ch['u0']:.2f}), r_n = " + (f"{rn:.0f} km" if rn is not None else "none")))
    for k, e, ls, lab in curves:
        r = f_(e["r_mean_km"])
        ax[0].plot(r, f_(e["C_r"]["value"]), color=col[k], ls=ls, lw=1.3, marker="o", ms=2, label=lab)
        ax[0].fill_between(r, f_(e["C_r"]["band"][0]), f_(e["C_r"]["band"][1]), color=col[k], alpha=0.2, lw=0)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].axhline(1 / np.e, color=figstyle.GUIDE, lw=0.6)
    ax[0].set_xlabel("ground distance r (km)")
    ax[0].set_ylabel("<cos 2 d phi_n> at ground distance r")
    ax[0].legend(frameon=False, fontsize=5, loc="lower left")
    u = f_(Ax["u_km"])
    for k, e, lab in (("data", Ax["data"]["R_over_u"], "data"), ("A", Ax["A"]["R_over_u"], "A full"), ("F", ch["R_over_u_curve"], "drift")):
        ax[1].plot(u, f_(e["value"]), color=col[k], lw=1.3, label=lab)
        ax[1].fill_between(u, f_(e["band"][0]), f_(e["band"][1]), color=col[k], alpha=0.2, lw=0)
    ax[1].set_xscale("log")
    ax[1].axhline(1.0, color=figstyle.GUIDE, lw=0.6)
    ax[1].set_xlabel("arc length u (km)")
    ax[1].set_ylabel("R(u) / u, mean chord per arc")
    ax[1].legend(frameon=False, fontsize=5, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"b3_drift.{ext}", dpi=150)
    print("figure in", OUT)


# ------------------------------------------------------------------------------------------------------------ step 2b-quater: large-scale axis
LARGE_SIGMAS = (6.0, 12.0)
LARGE_MULTS = (1.0, 2.0, 4.0)


def run_job4(args):
    label, sg, mult = args  # mult None: streamline walker
    t0 = time.time()
    st, p = G["st"], G["p"]
    M = Maps(1.0)
    P = {"F": af.AxisField(sg), "Frec": af.AxisField(hd.SIGMAS[hd.MAIN]), "A_n": np.array(p["A_n"]) * (mult or 1.0), "D": p["D"], "lam": p["lam"], "u0": 0.0, "form": "streamline" if mult is None else "drift", "sign": 1.0, "g_med": 1.0}
    if mult is None:
        P.update(D=0.0, lam=0.0)
    tg, ag = (G["tg"], G["a_g"]) if mult is not None else (np.zeros(len(st["L"])), np.zeros(len(st["L"])))
    r = walk_guide(st["x0"], st["y0"], st["theta0"], st["L"], tg, ag, P, seed=at.SEED + 3)
    sm = at.all_sums(r["phi_s"], r["x_s"], r["y_s"], r["n"])
    psi = M.at(np.nan_to_num(r["x_s"]), np.nan_to_num(r["y_s"]))
    psi[np.isnan(r["x_s"])] = np.nan
    return label, sm, r["S"], psi_sums(psi, r["n"]), time.time() - t0


def run_large(workers=4):
    t0 = time.time()
    st = at.load_starts()
    lam = float(st["lam_per_km"])
    st = {k: v for k, v in st.items() if np.ndim(v) > 0}
    inp = json.loads(at.INPUTS.read_text())
    p, cls = at.read_params(inp, lam)
    tg, a_g, ci, windy = at.flight_goals(st, p, cls, at.SEED)
    G.update(st=st, p=p, tg=tg, a_g=a_g)
    W = at.boot_weights(len(st["L"]), at.SEED + 1)
    jobs = [(f"E{sg:g}", sg, None) for sg in LARGE_SIGMAS] + [(f"L{sg:g}x{m:g}", sg, m) for sg in LARGE_SIGMAS for m in LARGE_MULTS]
    runs = {}
    with get_context("fork").Pool(min(workers, len(jobs))) as pool:
        for label, sm, S, ps, sec in pool.imap_unordered(run_job4, jobs):
            runs[label] = measures(sm, S, ps, W)
            runs[label]["seconds"] = sec
            e = runs[label]
            print(f"{label}: r_n {e['r_n_km']['value'] or float('nan'):.1f} l_n {e['ell_km']['value'] or float('nan'):.1f} psi {e['psi_mean_m']['value']:.1f} R24/24 {e['R_over_u']['24.0']:.2f} S3 {e['S_bins']['value'][3]:.2f} ({sec:.0f} s)", flush=True)
    res = {"note": "axis of the steering = sigma_i 6 or 12 km field (phi, c; A_n by coherence bin of that field times the multiplier); every measure on the sigma_i 3 km field and Psi_1km. E: streamline walkers (no noise, goal, jumps).",
           "params": {"D": p["D"], "A_n": p["A_n"], "lam_per_km": lam, "seed": at.SEED + 3, "bootstrap": "flights, 100 draws"}, "runs": runs}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "guide4.json").write_text(json.dumps(hd.tolist(res), indent=1))
    print("wrote", OUT / "guide4.json", f"{(time.time() - t0) / 60:.1f} min", flush=True)


def figure4():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle
    from common import palette

    figstyle.apply(8)
    R = json.loads((OUT / "guide4.json").read_text())["runs"]
    Ax = json.loads((at.OUT / "axis_test.json").read_text())["ground"]
    f_ = lambda a: np.array([np.nan if x is None else x for x in a], float)
    dr = Ax["data"]["r_n_km"]["value"]
    best = min(R, key=lambda k: abs((R[k]["r_n_km"]["value"] if R[k]["r_n_km"]["value"] is not None else 99) - dr))
    ch = R[best]
    col = {"data": palette.TERRAIN["high"], "null": "#777777", "A": palette.TERM["topology"], "F": "#b0303a"}
    rn = ch["r_n_km"]["value"]
    fig, ax = plt.subplots(1, 2, figsize=(figstyle.TEXT_WIDTH_IN, 2.6))
    curves = (("data", Ax["data"], "-", f"data, r_n = {dr:.0f} km"), ("null", Ax["null"], ":", f"straight lines, r_n = {Ax['null']['r_n_km']['value']:.0f} km"),
              ("A", Ax["A"], "-", f"A full, r_n = {Ax['A']['r_n_km']['value']:.0f} km"), ("F", ch, "-", f"{best}, r_n = " + (f"{rn:.0f} km" if rn is not None else "none")))
    for k, e, ls, lab in curves:
        r = f_(e["r_mean_km"])
        ax[0].plot(r, f_(e["C_r"]["value"]), color=col[k], ls=ls, lw=1.3, marker="o", ms=2, label=lab)
        ax[0].fill_between(r, f_(e["C_r"]["band"][0]), f_(e["C_r"]["band"][1]), color=col[k], alpha=0.2, lw=0)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].axhline(1 / np.e, color=figstyle.GUIDE, lw=0.6)
    ax[0].set_xlabel("ground distance r (km)")
    ax[0].set_ylabel("<cos 2 d phi_n> (3 km field) at r")
    ax[0].legend(frameon=False, fontsize=5, loc="lower left")
    u = f_(Ax["u_km"])
    for k, e, lab in (("data", Ax["data"]["R_over_u"], "data"), ("A", Ax["A"]["R_over_u"], "A full"), ("F", ch["R_over_u_curve"], best)):
        ax[1].plot(u, f_(e["value"]), color=col[k], lw=1.3, label=lab)
        ax[1].fill_between(u, f_(e["band"][0]), f_(e["band"][1]), color=col[k], alpha=0.2, lw=0)
    ax[1].set_xscale("log")
    ax[1].axhline(1.0, color=figstyle.GUIDE, lw=0.6)
    ax[1].set_xlabel("arc length u (km)")
    ax[1].set_ylabel("R(u) / u, mean chord per arc")
    ax[1].legend(frameon=False, fontsize=5, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"b4_large_axis.{ext}", dpi=150)
    print("figure in", OUT, "best", best)


def figure2():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle
    from common import palette

    figstyle.apply(8)
    R = json.loads((OUT / "guide2.json").read_text())
    Ax = json.loads((at.OUT / "axis_test.json").read_text())["ground"]
    f_ = lambda a: np.array([np.nan if x is None else x for x in a], float)
    ch = R["chosen"]
    col = {"data": palette.TERRAIN["high"], "null": "#777777", "A": palette.TERM["topology"], "F": "#b0303a"}
    fig, ax = plt.subplots(1, 2, figsize=(figstyle.TEXT_WIDTH_IN, 2.6))
    curves = (("data", Ax["data"], "-", f"data, r_n = {Ax['data']['r_n_km']['value']:.0f} km"), ("null", Ax["null"], ":", f"straight lines, r_n = {Ax['null']['r_n_km']['value']:.0f} km"),
              ("A", Ax["A"], "-", f"A full, r_n = {Ax['A']['r_n_km']['value']:.0f} km"), ("F", ch, "-", f"tilted lock (m {ch['m']:.2f}, k {ch['k']:.2f}), r_n = {ch['r_n_km']['value']:.0f} km"))
    for k, e, ls, lab in curves:
        r = f_(e["r_mean_km"])
        ax[0].plot(r, f_(e["C_r"]["value"]), color=col[k], ls=ls, lw=1.3, marker="o", ms=2, label=lab)
        ax[0].fill_between(r, f_(e["C_r"]["band"][0]), f_(e["C_r"]["band"][1]), color=col[k], alpha=0.2, lw=0)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].axhline(1 / np.e, color=figstyle.GUIDE, lw=0.6)
    ax[0].set_xlabel("ground distance r (km)")
    ax[0].set_ylabel("<cos 2 d phi_n> at ground distance r")
    ax[0].legend(frameon=False, fontsize=5, loc="lower left")
    u = f_(Ax["u_km"])
    for k, e, lab in (("data", Ax["data"]["R_over_u"], "data"), ("A", Ax["A"]["R_over_u"], "A full"), ("F", ch["R_over_u_curve"], "tilted lock")):
        ax[1].plot(u, f_(e["value"]), color=col[k], lw=1.3, label=lab)
        ax[1].fill_between(u, f_(e["band"][0]), f_(e["band"][1]), color=col[k], alpha=0.2, lw=0)
    ax[1].set_xscale("log")
    ax[1].axhline(1.0, color=figstyle.GUIDE, lw=0.6)
    ax[1].set_xlabel("arc length u (km)")
    ax[1].set_ylabel("R(u) / u, mean chord per arc")
    ax[1].legend(frameon=False, fontsize=5, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"b2_guidance.{ext}", dpi=150)
    print("figure in", OUT)


# ------------------------------------------------------------------------------------------------------------ figure
def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle
    from common import palette

    figstyle.apply(8)
    R = json.loads((OUT / "guide.json").read_text())
    Ax = json.loads((at.OUT / "axis_test.json").read_text())["ground"]
    f_ = lambda a: np.array([np.nan if x is None else x for x in a], float)
    fig, ax = plt.subplots(1, 2, figsize=(figstyle.TEXT_WIDTH_IN, 2.6))
    ch = R["chosen"]["x1"]
    curves = (("data", Ax["data"], palette.TERRAIN["high"], "-", f"data, r_n = {Ax['data']['r_n_km']['value']:.0f} km"),
              ("null", Ax["null"], "#777777", ":", f"straight lines, r_n = {Ax['null']['r_n_km']['value']:.0f} km"),
              ("A", Ax["A"], palette.TERM["topology"], "-", f"A full, r_n = {Ax['A']['r_n_km']['value']:.0f} km"),
              ("F", ch, "#b0303a", "-", f"F = A + guide (b = {ch['b']:.2f}), r_n = {ch['r_n_km']['value']:.0f} km"))
    for k, e, c, ls, lab in curves:
        r = f_(e["r_mean_km"])
        ax[0].plot(r, f_(e["C_r"]["value"]), color=c, ls=ls, lw=1.3, marker="o", ms=2, label=lab)
        ax[0].fill_between(r, f_(e["C_r"]["band"][0]), f_(e["C_r"]["band"][1]), color=c, alpha=0.2, lw=0)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].axhline(1 / np.e, color=figstyle.GUIDE, lw=0.6)
    ax[0].set_xlabel("ground distance r (km)")
    ax[0].set_ylabel("<cos 2 d phi_n> at ground distance r")
    ax[0].legend(frameon=False, fontsize=5, loc="lower left")
    d = Ax["data"]["r_n_km"]
    ax[1].axhspan(d["band"][0], d["band"][1], color=palette.TERRAIN["high"], alpha=0.25, lw=0)
    ax[1].axhline(d["value"], color=palette.TERRAIN["high"], lw=1.0, label="data")
    ax[1].axhline(Ax["null"]["r_n_km"]["value"], color="#777777", lw=1.0, ls=":", label="straight lines")
    for m, c in ((1.0, palette.TERM["topology"]), (2.0, "#1f8a99")):
        bs = np.array(R["b_scan"])
        v = f_([R["scan"][f"b{b:g}_x{m:g}"]["r_n_km"]["value"] for b in bs])
        lo = f_([R["scan"][f"b{b:g}_x{m:g}"]["r_n_km"]["band"][0] for b in bs])
        hi = f_([R["scan"][f"b{b:g}_x{m:g}"]["r_n_km"]["band"][1] for b in bs])
        ax[1].errorbar(np.maximum(bs, 0.02), v, yerr=[v - lo, hi - v], color=c, marker="o", ms=3, lw=1.2, label=f"lock x{m:g}")
        ax[1].plot([R["chosen"][f"x{m:g}"]["b"]], [R["chosen"][f"x{m:g}"]["r_n_km"]["value"]], "*", color=c, ms=8, mec="k", mew=0.4)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("guide pull b (per km; b = 0 at 0.02)")
    ax[1].set_ylabel("r_n (km)")
    ax[1].legend(frameon=False, fontsize=5, loc="best")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"b1_guide.{ext}", dpi=150)
    print("figure in", OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("tpi", "select", "scan", "figure", "guidance", "figure2", "drift", "figure3", "axis12", "large", "figure4"), required=True)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    if a.stage == "tpi":
        for s in SIGMAS_KM:
            print(build_tpi(s), flush=True)
    elif a.stage == "select":
        run_select()
    elif a.stage == "scan":
        run_scan(a.workers)
    elif a.stage == "guidance":
        run_guidance(a.workers)
    elif a.stage == "figure2":
        figure2()
    elif a.stage == "drift":
        run_drift(a.workers)
    elif a.stage == "figure3":
        figure3()
    elif a.stage == "axis12":
        print(af.build(12.0))
    elif a.stage == "large":
        run_large(a.workers)
    elif a.stage == "figure4":
        figure4()
    else:
        figure()


if __name__ == "__main__":
    main()
