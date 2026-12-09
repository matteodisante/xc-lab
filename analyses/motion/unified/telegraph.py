"""Two reduced analytic descriptions (telegraph, drift-diffusion) of the route + clock model, from the fitted parameters.

Model per population: heading theta(s) = phi(s) + delta(s) in arc length s, a clock S(t) with two speeds v_f, v_s and phase durations of
means T_f, T_s. The kinetic Monte Carlo (kinetic_mc.py) simulates it; here only closed forms.

TELEGRAPH level (turn-backs are NOT in it: no turn points, only detours delta and the slow wander of the course phi)
  Heading memory, one exponential per angular mode:  C(u) = (1 - A^2) exp(-u / ell_d) + A^2 exp(-u / ell_phi),  A^2 = (I_1(kappa) / I_0(kappa))^2,
  ell_phi = ell_0 + c L_F (the wander of the course), kappa = kappa_0 (L_F / 40 km)^b, L_F the median flight length of the population.
  Clock: two speeds with exponential durations (Goldstein-Kac telegraph in 1D): speed covariance sigma_V^2 exp(-t / tau_V),
  sigma_V^2 = f_m (1 - f_m) (v_f - v_s)^2, tau_V = (1 / T_f + 1 / T_s)^-1, mean speed vbar = f_m v_f + (1 - f_m) v_s, f_m = T_f / (T_f + T_s).
  Mean-field conversion: the heading memory is read at the mean arc length u = vbar t, so the velocity autocorrelation in time is
      C_v(t) = (vbar^2 + sigma_V^2 exp(-t / tau_V)) C(vbar t),    a sum of four exponentials w_k exp(-t / rho_k).
  MSD(tau) = 2 int_0^tau (tau - t) C_v(t) dt = sum_k 2 w_k rho_k^2 (tau / rho_k - 1 + exp(-tau / rho_k)),
  alpha*(tau) = (1/2) d log MSD / d log tau = (1/2) tau MSD' / MSD, MSD' = sum_k 2 w_k rho_k (1 - exp(-tau / rho_k)).
  Objects as in decomposition/objects.py: route (R(vbar t): constant speed, no clock: C_v = vbar^2 C(vbar t)), clock (S(t): the advance of a 1D
  coordinate, MSD = E[(S(t + tau) - S(t))^2] = sums.increments, so the mean advance is included: C_v = vbar^2 + sigma_V^2 exp(-t / tau_V)),
  flight (= route_clock in the model: both factors).

DRIFT-DIFFUSION level (tau >> ell_d / vbar and tau_V)
  With the course phi fixed over the lag (tau << ell_phi / vbar): MSD = (A vbar)^2 tau^2 + 2 (D_par + D_perp) tau, with
      D_par  = A^2 D_S + vbar int_0^inf Cov[cos delta_u, cos delta_0] du,   D_perp = vbar int_0^inf E[sin delta_u sin delta_0] du,
  D_S = (v_f - v_s)^2 (T_s^2 Var T_f + T_f^2 Var T_s) / (2 (T_f + T_s)^3) (exponential: Var T = T^2; then D_S = sigma_V^2 tau_V).
  The two angular integrals are exact (the generator of delta in the Fourier basis, as route_model.c_delta): with
  E[cos delta_u cos delta_0] = (C_delta + C_sum) / 2, E[sin delta_u sin delta_0] = (C_delta - C_sum) / 2, C_delta = E cos(delta_u - delta_0),
  C_sum = E cos(delta_u + delta_0); both have the same eigenmodes of the generator, with the weights E[e^{i(n-1)delta}] and E[e^{i(n+1)delta}],
  and int_0^inf of a mode e^{lambda u} is -1 / lambda (the zero mode is the plateau and is left out).
  Small fluctuations (kappa >> 1): delta is an Ornstein-Uhlenbeck process of variance 1 / kappa and relaxation length ell_d, so D_perp -> vbar ell_d / kappa.
  The course wanders with correlation exp(-u / ell_phi): the same formula with the ballistic term smoothed as an active Brownian particle,
      MSD = 2 (A vbar)^2 rho^2 (tau / rho - 1 + exp(-tau / rho)) + 2 (D_par + D_perp) tau,   rho = ell_phi / vbar,
  which is the fixed-course formula for tau << rho (the first term -> (A vbar)^2 tau^2) and the ISOTROPIC DIFFUSION for tau >> rho:
      MSD -> 4 D_eff tau,  D_eff = (A vbar)^2 rho / 2 + (D_par + D_perp) / 2    (the (A vbar)^2 rho / 2 = (A vbar)^2 ell_phi / (2 vbar) of the
  slow mode; from int_0^inf C_v dt of the telegraph level the same leading term v A^2 ell_phi / 2 appears, D_eff_C below is the whole
  (1/2) int_0^inf C_v dt of the closure). This is the limit used: tau >> ell_phi / vbar, with no turn-backs.

Validity: telegraph for tau >= ell_d / vbar, drift-diffusion for tau >= 5 max(ell_d / vbar, tau_V). The kinetic MC of kinetic_mc.py has the turn-backs.

POOLING OVER THE PIECES (what the levels are compared with the MC and the data on): every piece i of the population (out/piece_fractions.parquet: flight length L_F,i,
duration T_i) has its own kappa_i = kappa_0 (L_F,i / 40 km)^b and ell_phi_i = ell_0 + c L_F,i; the pooled MSD(tau) = sum_i w_i MSD_i(tau) / sum_i w_i with
w_i = max(0, T_i - tau) (time pairs at lag tau; `--weighting pairs`), or, by default, with the chained one-weight-per-piece estimator of the data and of the MC
(aggregate.chain: a piece enters the lag when T_i >= tau / 0.8); alpha* by the local slope of the data (aggregate.local_weights). Parameters of M3 (no turn-backs, the reference of the levels) and of M4 (what the fit with turn-backs gives; the closed
forms still have no turn-backs, the MC M4 shows what they add).

    common/memguard.sh 2 uv run python -m analyses.motion.unified.telegraph [--fits out/fits_v3.json] [--mc-dir out/mc_v3] [--suffix _v3] [--model M3] [--weighting chain]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ive

from analyses.motion.decomposition import aggregate as ag
from analyses.motion.unified import route_model as rm

HERE = Path(__file__).parent
OUT = HERE / "out"
DECOMP = HERE.parent / "decomposition" / "out"
POPS = ("alps", "pyrenees", "plain", "hill")
DATA_DIR = {"alps": "mountain/alps", "pyrenees": "mountain/pyrenees", "plain": "lowland/plain", "hill": "lowland/hill"}
TITLE = {"alps": "Alps", "pyrenees": "Pyrenees", "plain": "plain", "hill": "hill"}
LREF = 4e4  # m; kappa_0 is kappa at L = 40 km (fit_route_v2.LREF)
SUPPORT = ag.SUPPORT  # a piece enters the lag tau of the data chain when T >= tau / SUPPORT
TOL = 0.01
DD_FACTOR = 5.0  # drift-diffusion assumption: tau >= DD_FACTOR max(ell_d / vbar, tau_V)
LEVEL_OBJECT = {"flight": "route_clock", "route": "route"}  # object of the data and of the MC the level is compared with
TUPLE_OBJECTS = ("flight", "route", "clock")


# ---- parameters --------------------------------------------------------------------------------------------------------------------------

def _val(x):
    return float(x["value"] if isinstance(x, dict) else x)


def _pick(par, *names, default=None):
    for n in names:
        if n in par:
            return _val(par[n])
    if default is None:
        raise KeyError(f"none of {names} in the route parameters")
    return default


def default_fits():
    """fits_v3.json when it exists, else fits_v2.json."""
    v3 = OUT / "fits_v3.json"
    return v3 if v3.exists() else OUT / "fits_v2.json"


def default_mc_dir():
    """out/mc_v3 when present, else out/mc."""
    return OUT / "mc_v3" if (OUT / "mc_v3").is_dir() else OUT / "mc"


def flight_lengths(pop, source="L_F"):
    """Median flight length (m) of the population: `L_F` = route length of the whole flight (out/piece_fractions.parquet, one value per flight),
    `L_piece` = median route length of a kept piece."""
    import pandas as pd
    pf = OUT / "piece_fractions.parquet"
    if source == "L_F" and pf.exists():
        d = pd.read_parquet(pf, columns=["population", "flight_id", "L_F"])
        d = d[d["population"] == pop].drop_duplicates("flight_id")
        return float(d["L_F"].median())
    d = pd.read_parquet(OUT / "mc" / "pieces.parquet")
    return float(d.loc[d["population"] == pop, "L"].median())


def load_params(pop, fits_path, L, model="M4"):
    """The parameters of the analytic levels for one population at flight length L (m).
    fits_v3.json: ladder.<model>.<pop>.par (kappa = kappa_0 at 40 km, ell_d, b, ell0, c; p and a are the turn-backs, not used here), model M3 or M4;
    older layout: route.populations.<pop>.params.<name>.value (kappa or kappa_0, ell_d, c, ell0 or ell_0, b). clock.<pop>: laws.fast/slow mean_s and
    var_s2, speeds.v_f/v_s.value, f_m, v_bar."""
    f = json.loads(Path(fits_path).read_text())
    lad = f.get("ladder", {}).get(model)
    if lad is not None:
        node = lad.get("populations", lad)[pop]
        r = node.get("par") or node.get("params") or node
    else:
        r = f["route"]["populations"][pop]["params"]
    clk = f["clock"][pop]
    kappa0 = _pick(r, "kappa_0", "kappa")
    b = _pick(r, "b", default=0.0)
    ell0 = _pick(r, "ell_0", "ell0", default=0.0)
    c = _pick(r, "c")
    lref = float(f["route"].get("lref", LREF)) if isinstance(f.get("route"), dict) else LREF
    kappa = kappa0 * (L / lref) ** b if b != 0.0 else kappa0
    tf, ts = float(clk["laws"]["fast"]["mean_s"]), float(clk["laws"]["slow"]["mean_s"])
    vf, vs = _val(clk["speeds"]["v_f"]), _val(clk["speeds"]["v_s"])
    fm = tf / (tf + ts)
    return dict(pop=pop, L=float(L), model=model, kappa=kappa, kappa0=kappa0, b=b, lref=lref, ell_d=_pick(r, "ell_d"), c=c, ell0=ell0, ell_phi=ell0 + c * L, T_f=tf, T_s=ts,
                var_f=float(clk["laws"]["fast"]["var_s2"]), var_s=float(clk["laws"]["slow"]["var_s2"]), v_f=vf, v_s=vs, f_m=fm,
                f_m_fit=float(clk["f_m"]), v_bar_fit=float(clk["v_bar"]), D_S_fit=clk.get("D_S"))


def derived(par):
    """The derived quantities: A^2, A, vbar, sigma_V^2, tau_V, rho_d = ell_d / vbar, rho_phi = ell_phi / vbar, V = A vbar, D_S (exponential and with Var)."""
    fm, vf, vs = par["f_m"], par["v_f"], par["v_s"]
    d = dict(par)
    d["A2"] = rm.a_squared(par["kappa"])
    d["A"] = np.sqrt(d["A2"])
    d["v_bar"] = fm * vf + (1 - fm) * vs
    d["sigma_V2"] = fm * (1 - fm) * (vf - vs) ** 2
    d["tau_V"] = 1.0 / (1.0 / par["T_f"] + 1.0 / par["T_s"])
    d["rho_d"] = par["ell_d"] / d["v_bar"]
    d["rho_phi"] = par["ell_phi"] / d["v_bar"]
    d["V"] = d["A"] * d["v_bar"]
    d["D_S_exp"] = clock_diffusion(vf, vs, par["T_f"], par["T_s"], par["T_f"] ** 2, par["T_s"] ** 2)
    d["D_S"] = clock_diffusion(vf, vs, par["T_f"], par["T_s"], par["var_f"], par["var_s"])
    return d


def clock_diffusion(vf, vs, tf, ts, var_f, var_s):
    """D_S = (v_f - v_s)^2 (T_s^2 Var T_f + T_f^2 Var T_s) / (2 (T_f + T_s)^3): MSD of the advance S(t) is 2 D_S t for t >> the durations."""
    return (vf - vs) ** 2 * (ts ** 2 * var_f + tf ** 2 * var_s) / (2.0 * (tf + ts) ** 3)


# ---- telegraph level ---------------------------------------------------------------------------------------------------------------------

def modes(d, obj="flight"):
    """The exponential modes (w_k, rho_k) of C_v(t) of an object: C_v = sum_k w_k exp(-t / rho_k)."""
    vb, A2, s2, tv = d["v_bar"], d["A2"], d["sigma_V2"], d["tau_V"]
    rd, rp = d["rho_d"], d["rho_phi"]
    if obj == "clock":
        return [(vb ** 2, np.inf), (s2, tv)]
    m = [(vb ** 2 * (1 - A2), rd), (vb ** 2 * A2, rp)]
    if obj == "flight":
        m += [(s2 * (1 - A2), 1.0 / (1.0 / tv + 1.0 / rd)), (s2 * A2, 1.0 / (1.0 / tv + 1.0 / rp))]
    return m


def _g(tau, rho):
    """rho^2 (tau / rho - 1 + exp(-tau / rho)): -> tau^2 / 2 (rho -> inf), tau rho (tau >> rho). Broadcasts tau and rho."""
    tau, rho = np.asarray(tau, float), np.asarray(rho, float)
    inf = np.isinf(rho)
    r = np.where(inf, 1.0, rho)
    x = tau / r
    small = x < 1e-3
    xs = np.where(small, x, 1.0)
    series = xs ** 2 / 2 - xs ** 3 / 6 + xs ** 4 / 24
    val = r ** 2 * np.where(small, series, x + np.expm1(-np.where(small, 1.0, x)))
    return np.where(inf, tau ** 2 / 2.0, val)


def _dg(tau, rho):
    """d/dtau of _g = rho (1 - exp(-tau / rho)) (tau for rho = inf)."""
    tau, rho = np.asarray(tau, float), np.asarray(rho, float)
    inf = np.isinf(rho)
    r = np.where(inf, 1.0, rho)
    return np.where(inf, tau, -r * np.expm1(-tau / r))


def msd_modes(tau, m):
    """MSD(tau) = sum_k 2 w_k rho_k^2 (tau / rho_k - 1 + exp(-tau / rho_k))."""
    return sum(2.0 * w * _g(tau, r) for w, r in m)


def alpha_modes(tau, m):
    """alpha*(tau) = (1/2) d log MSD / d log tau."""
    tau = np.asarray(tau, float)
    return 0.5 * tau * sum(2.0 * w * _dg(tau, r) for w, r in m) / msd_modes(tau, m)


def msd_numeric(tau, m, n=200001):
    """2 int_0^tau (tau - t) C_v(t) dt by the trapezoid rule on a fine grid (test of the closed form)."""
    t = np.linspace(0.0, tau, n)
    cv = sum(w * np.exp(-t / r) for w, r in m)
    return 2.0 * np.trapezoid((tau - t) * cv, t)


# ---- angular integrals -------------------------------------------------------------------------------------------------------------------

def angular(kappa, ell_d, nmax=None):
    """The modes of the three detour correlations: dict(lam, c_delta, c_sum), arrays over the eigenvalues lam of the generator, so that
    C_delta(u) = Re sum c_delta e^{lam u}, C_sum(u) = Re sum c_sum e^{lam u}; and the plateau index (zero eigenvalue)."""
    nmax = nmax or max(rm.NMAX, int(np.ceil(8 + 5 * np.sqrt(kappa))))
    M, n = rm.generator(kappa, ell_d, nmax)
    lam, V = np.linalg.eig(M)
    e1 = (n == 1).astype(complex)
    a = np.linalg.solve(V, e1)
    i0 = ive(0, kappa)
    w_d = ive(np.abs(n - 1), kappa) / i0  # E[e^{i (n-1) delta}]
    w_s = ive(np.abs(n + 1), kappa) / i0  # E[e^{i (n+1) delta}]
    return dict(lam=lam, c_delta=a * (w_d @ V), c_sum=a * (w_s @ V), plateau=int(np.argmin(np.abs(lam))), kappa=kappa)


def correlations(u, ang):
    """(C_delta, E[cos cos], E[sin sin]) at the lags u (m)."""
    u = np.asarray(u, float)
    E = np.exp(np.multiply.outer(u, ang["lam"]))
    cd = np.real(E @ ang["c_delta"])
    cs = np.real(E @ ang["c_sum"])
    return cd, 0.5 * (cd + cs), 0.5 * (cd - cs)


def angular_integrals(kappa, ell_d, nmax=None):
    """(I_cos, I_sin) = (int_0^inf Cov[cos delta_u, cos delta_0] du, int_0^inf E[sin delta_u sin delta_0] du), in m. The plateau mode is left out."""
    ang = angular(kappa, ell_d, nmax)
    keep = np.arange(len(ang["lam"])) != ang["plateau"]
    lam = ang["lam"][keep]
    i_d = -np.real(np.sum(ang["c_delta"][keep] / lam))  # int (C_delta - A^2) du
    i_s = -np.real(np.sum(ang["c_sum"][keep] / lam))  # int (C_sum - plateau) du, plateau of C_sum = A^2
    return 0.5 * (i_d + i_s), 0.5 * (i_d - i_s)


def diffusion(d, with_clock=True):
    """D_S (m^2/s), D_par, D_perp (m^2/s) and the integrals I_cos, I_sin (m), plus the cross term of D_par that the closed form drops
    (sigma_V^2 int exp(-t / tau_V) Cov[cos](vbar t) dt, from the same modes)."""
    i_cos, i_sin = angular_integrals(d["kappa"], d["ell_d"])
    vb = d["v_bar"]
    ds = d["D_S"] if with_clock else 0.0
    d_par = d["A2"] * ds + vb * i_cos
    d_perp = vb * i_sin
    out = dict(D_S=ds, D_par=d_par, D_perp=d_perp, I_cos=i_cos, I_sin=i_sin)
    if with_clock:
        ang = angular(d["kappa"], d["ell_d"])
        keep = np.arange(len(ang["lam"])) != ang["plateau"]
        lam = ang["lam"][keep]
        c_cc = 0.5 * (ang["c_delta"][keep] + ang["c_sum"][keep])
        # int_0^inf exp(-t / tau_V) sum c e^{lam vbar t} dt = sum c / (1 / tau_V - lam vbar)
        cross = float(np.real(np.sum(c_cc / (1.0 / d["tau_V"] - lam * vb))))
        out["D_par_cross_term"] = d["sigma_V2"] * cross
    return out


# ---- drift-diffusion level ---------------------------------------------------------------------------------------------------------------

def dd_modes(d, dif):
    """(V^2, rho_phi, Dsum) of the drift-diffusion MSD = 2 V^2 g(tau, rho_phi) + 2 Dsum tau."""
    return d["V"] ** 2, d["rho_phi"], dif["D_par"] + dif["D_perp"]


def dd_msd(tau, d, dif, fixed_course=False):
    """Drift-diffusion MSD: with the course wander (default) or the fixed course (V^2 tau^2 + 2 Dsum tau)."""
    v2, rho, ds = dd_modes(d, dif)
    tau = np.asarray(tau, float)
    return (v2 * tau ** 2 if fixed_course else 2.0 * v2 * _g(tau, rho)) + 2.0 * ds * tau


def dd_alpha(tau, d, dif, fixed_course=False):
    v2, rho, ds = dd_modes(d, dif)
    tau = np.asarray(tau, float)
    dm = (2.0 * v2 * tau if fixed_course else 2.0 * v2 * _dg(tau, rho)) + 2.0 * ds
    return 0.5 * tau * dm / dd_msd(tau, d, dif, fixed_course)


def d_eff(d, dif):
    """Long-time isotropic diffusion coefficients (MSD -> 4 D_eff tau): from the drift-diffusion level, and (1/2) int C_v dt of the closure."""
    v2, rho, ds = dd_modes(d, dif)
    dd = 0.5 * v2 * rho + 0.5 * ds
    dc = 0.5 * sum(w * r for w, r in modes(d, "flight"))
    return dict(D_eff_dd=dd, D_eff_C=dc, D_eff_leading=0.5 * v2 * rho)


# ---- comparison --------------------------------------------------------------------------------------------------------------------------

def alpha_estimator(msd, lags):
    """alpha* by the estimator of the data (aggregate.alpha_of on log10 MSD at the chain lags): the local least-squares slope on a half decade."""
    lags = np.asarray(lags, float)
    return 0.5 * ag.local_weights(lags) @ np.log10(msd(lags))


def runs(lags, ok):
    """The maximal runs of consecutive lags where `ok`: [[first, last], ...]."""
    out, start = [], None
    for i, o in enumerate(ok):
        if o and start is None:
            start = i
        if start is not None and (not o or i == len(ok) - 1):
            out.append([float(lags[start]), float(lags[i if o else i - 1])])
            start = None
    return out


def agreement(lags, a_level, a_ref, tol, assumption):
    """Lags where |a_level - a_ref| <= tol (scalar or array), among the lags where the assumption of the level holds."""
    lags = np.asarray(lags, float)
    tol = np.broadcast_to(np.asarray(tol, float), lags.shape)
    ok = assumption & (np.abs(a_level - a_ref) <= tol)
    r = runs(lags, ok)
    longest = max(r, key=lambda x: x[1] - x[0]) if r else None
    return dict(runs=r, longest=longest, n_ok=int(ok.sum()), n_assumed=int(assumption.sum()), max_abs_diff=float(np.abs(a_level - a_ref)[assumption].max())
                if assumption.any() else None)


def load_data(pop):
    j = json.loads((DECOMP / DATA_DIR[pop] / "decomposition.json").read_text())["chain"]
    lags = np.array(j["lags"], float)
    out = {"lags": lags}
    for o in TUPLE_OBJECTS:
        v = np.array(j["alpha"][o]["value"], float)
        b = np.array(j["alpha"][o]["band"], float)
        out[o] = dict(value=v, lo=b[0], hi=b[1], tol=np.maximum(TOL, 0.5 * (b[1] - b[0])))
    return out


def load_mc(pop, mc_dir, model=None):
    """The chain alpha* of the kinetic MC (object route_clock = the flight of the model, and route), with the half-width of its band.
    out/mc_v3/<pop>_<model>.json (model M3, M4, ...) or the older out/mc/<pop>.json."""
    p = Path(mc_dir) / (f"{pop}_{model}.json" if model else f"{pop}.json")
    if not p.exists():
        return None
    j = json.loads(p.read_text())
    out = dict(lags=np.array(j["chain"]["lags"], float), model=j.get("model", model), file=str(p))
    for o in ("route_clock", "route"):
        a = j["chain"]["alpha"][o]
        out[o] = np.array(a["value"], float)
        b = np.array(a["band"], float) if a.get("band") is not None else None
        out[o + "_tol"] = np.maximum(TOL, 0.5 * (b[1] - b[0])) if b is not None and b.ndim == 2 else np.full(len(out["lags"]), TOL)
    return out


LEVELS = ("telegraph", "drift_diffusion_fixed_course", "drift_diffusion")  # drift_diffusion = with the wander of the course: isotropic at tau >> rho_phi
OBJECTS = ("flight", "route")


def assumptions(d, lags, rho_phi):
    """Lags where the assumption of each level holds (rho_phi: the median over the pieces of ell_phi / vbar)."""
    lags = np.asarray(lags, float)
    dd = lags >= DD_FACTOR * max(d["rho_d"], d["tau_V"])
    return {"telegraph": lags >= d["rho_d"], "drift_diffusion": dd, "drift_diffusion_fixed_course": dd & (lags <= rho_phi)}


# ---- levels averaged over the real pieces ------------------------------------------------------------------------------------------------

def piece_table(pop):
    """(L_F, T) of the pieces of a population: route length of the whole flight a piece belongs to (m) and piece duration (s), out/piece_fractions.parquet
    (the pieces of the MC and of the data: 165372 in the Alps)."""
    import pandas as pd
    pf = pd.read_parquet(OUT / "piece_fractions.parquet", columns=["population", "L_F", "T"])
    pf = pf[(pf["population"] == pop) & (pf["L_F"] > 0) & (pf["T"] > 0)]
    return pf["L_F"].to_numpy(float), pf["T"].to_numpy(float)


class PieceMix:
    """The analytic levels averaged over the real pieces of a population.
    Piece i (flight length L_F,i, duration T_i): kappa_i = kappa_0 (L_F,i / 40 km)^b, ell_phi_i = ell_0 + c L_F,i, as in the fit and the MC; its stationary MSD_i(tau)
    is the closed form of the level at those parameters (the clock and ell_d are common). Pooled over the pieces:
      weighting "pairs": MSD(tau) = sum_i w_i MSD_i(tau) / sum_i w_i, w_i = max(0, T_i - tau), the number of time pairs at lag tau (up to the
          sampling step); the lags beyond the longest piece are dropped;
      weighting "chain" (default, the estimator the data and the MC use; pairs gives alpha* above 1 at the long lags and differs from it by up to 0.24): the estimator of the data (aggregate.chain): one weight per piece, a piece enters lag tau when T_i >= tau / SUPPORT, and
          the chained log10 MSD* adds, at each step, the log ratio of the sums of the two lags on the pieces that reach the second.
    alpha* = the local slope of log10 MSD at the lags, as the data (aggregate.local_weights)."""

    CHUNK = 20000

    def __init__(self, d, L_F, T, weighting="chain"):
        self.d, self.L_F, self.T, self.weighting = d, np.asarray(L_F, float), np.asarray(T, float), weighting
        self.kappa = d["kappa0"] * (self.L_F / d["lref"]) ** d["b"] if d["b"] != 0.0 else np.full(len(self.L_F), d["kappa"])
        self.A2 = (ive(1, self.kappa) / ive(0, self.kappa)) ** 2
        self.ell_phi = d["ell0"] + d["c"] * self.L_F
        self.rho_phi = self.ell_phi / d["v_bar"]
        lk = np.log(self.kappa)
        if lk.max() - lk.min() > 1e-4:  # the angular integrals on a grid of log kappa, interpolated
            grid = np.linspace(lk.min(), lk.max(), 24)
            ic = np.array([angular_integrals(float(np.exp(x)), d["ell_d"]) for x in grid])
            self.i_cos, self.i_sin = np.interp(lk, grid, ic[:, 0]), np.interp(lk, grid, ic[:, 1])
        else:
            ic = angular_integrals(float(np.exp(lk[0])), d["ell_d"])
            self.i_cos, self.i_sin = np.full(len(lk), ic[0]), np.full(len(lk), ic[1])

    def rho_phi_median(self):
        return float(np.median(self.rho_phi))

    def d_eff_pieces(self):
        """D_eff_dd of every piece: (A vbar)^2 rho_phi / 2 + (D_par + D_perp) / 2 (drift-diffusion with the clock)."""
        d = self.d
        dsum = self.A2 * d["D_S"] + d["v_bar"] * (self.i_cos + self.i_sin)
        return 0.5 * self.A2 * d["v_bar"] ** 2 * self.rho_phi + 0.5 * dsum

    def msd_pieces(self, level, obj, lags, sl):
        """MSD_i(lags) of the pieces in the slice `sl`: (pieces, lags)."""
        d, lags = self.d, np.asarray(lags, float)[None, :]
        vb, s2, tv = d["v_bar"], d["sigma_V2"], d["tau_V"]
        A2, rp = self.A2[sl, None], self.rho_phi[sl, None]
        if level == "telegraph":
            m = [(vb ** 2 * (1 - A2), d["rho_d"]), (vb ** 2 * A2, rp)]
            if obj == "flight":
                m += [(s2 * (1 - A2), 1.0 / (1.0 / tv + 1.0 / d["rho_d"])), (s2 * A2, 1.0 / (1.0 / tv + 1.0 / rp))]
            return sum(2.0 * w * _g(lags, r) for w, r in m)
        ds = d["D_S"] if obj == "flight" else 0.0
        dsum = (self.A2[sl] * ds + vb * self.i_cos[sl]) + vb * self.i_sin[sl]
        ball = 2.0 * (A2 * vb ** 2) * (lags ** 2 / 2.0 if level.endswith("fixed_course") else _g(lags, rp))
        return ball + 2.0 * dsum[:, None] * lags

    def log_msd(self, level, obj, lags):
        """(lags used, log10 of the pooled MSD at them): the lags where at least one piece contributes (a prefix of `lags`)."""
        lags = np.asarray(lags, float)
        n = len(lags)
        num, den = np.zeros(n), np.zeros(n)  # pairs: sum w M, sum w. chain: sum of M at the lag j over the pieces reaching j + 1 (A), at j + 1 (B)
        A, B, first = np.zeros(n), np.zeros(n), [0.0, 0.0]
        for a in range(0, len(self.T), self.CHUNK):
            sl = slice(a, a + self.CHUNK)
            M, T = self.msd_pieces(level, obj, lags, sl), self.T[sl, None]
            if self.weighting == "pairs":
                w = np.maximum(0.0, T - lags[None, :])
                num += (w * M).sum(0)
                den += w.sum(0)
            else:
                reach = T >= lags[None, :] / SUPPORT
                first[0] += M[reach[:, 0], 0].sum()
                first[1] += reach[:, 0].sum()
                for j in range(n - 1):
                    r = reach[:, j + 1]
                    A[j] += M[r, j].sum()
                    B[j] += M[r, j + 1].sum()
        if self.weighting == "pairs":
            k = n if (den > 0).all() else int(np.argmin(den > 0))
            return lags[:k], np.log10(num[:k] / den[:k])
        steps = np.log10(np.where(A[:-1] > 0, B[:-1] / np.where(A[:-1] > 0, A[:-1], 1.0), np.nan))
        logs = np.log10(first[0] / first[1]) + np.concatenate([[0.0], np.cumsum(steps)])
        k = n if np.isfinite(logs).all() else int(np.argmin(np.isfinite(logs)))
        return lags[:k], logs[:k]

    def alpha(self, level, obj, lags):
        """(lags used, alpha* of the pooled MSD at them)."""
        lg, logs = self.log_msd(level, obj, lags)
        return lg, 0.5 * ag.local_weights(lg) @ logs


# ---- run ---------------------------------------------------------------------------------------------------------------------------------

def compare(mix, d, data, mcs, model_note=""):
    """Per level and object: alpha* of the piece mix at the chain lags of the data and of each MC, and the agreement windows against them."""
    rho_med = mix.rho_phi_median()
    out = {}
    for lvl in LEVELS:
        out[lvl] = {}
        for obj in OBJECTS:
            rec = {}
            lg, a = mix.alpha(lvl, obj, data["lags"])
            ad = assumptions(d, lg, rho_med)[lvl]
            rec["lags_data"], rec["alpha_data_lags"] = lg.tolist(), a.tolist()
            n = len(lg)
            rec["vs_data"] = agreement(lg, a, data[obj]["value"][:n], data[obj]["tol"][:n], ad)
            rec["vs_mc"], rec["alpha_mc_lags"] = {}, {}
            for m, mc in mcs.items():
                lg, a = mix.alpha(lvl, obj, mc["lags"])
                n = len(lg)
                mo = LEVEL_OBJECT[obj]
                rec["alpha_mc_lags"][m] = dict(lags=lg.tolist(), alpha=a.tolist())
                rec["vs_mc"][m] = agreement(lg, a, mc[mo][:n], mc[mo + "_tol"][:n], assumptions(d, lg, rho_med)[lvl])
            out[lvl][obj] = rec
    return out


def analyse(pop, fits_path, mc_dir, model="M4", weighting="chain", check_alt=True):
    """One population, analytic parameters of `model` (M3: no turn-backs; M4 as fitted with them, the closed forms still have none), compared with the data
    and with the MC of M3 and of M4."""
    L_F, T = piece_table(pop)
    d = derived(load_params(pop, fits_path, float(np.median(L_F)), model))
    mix = PieceMix(d, L_F, T, weighting)
    dif_f, dif_r = diffusion(d, True), diffusion(d, False)
    de_p = mix.d_eff_pieces()
    data = load_data(pop)
    mcs = {m: mc for m in ("M3", "M4") if (mc := load_mc(pop, mc_dir, m)) is not None}
    res = dict(model=model, weighting=weighting, n_pieces=int(len(T)), L_F_median_m=float(np.median(L_F)), T_median_s=float(np.median(T)), T_max_s=float(T.max()),
               params={k: v for k, v in d.items() if isinstance(v, (int, float, np.floating))}, diffusion_flight=dif_f, diffusion_route=dif_r,
               d_eff_single_L=d_eff(d, dif_f), d_eff_pieces_median=float(np.median(de_p)), d_eff_pieces_mean=float(de_p.mean()),
               rho_phi_median_s=mix.rho_phi_median(), rho_phi_quartiles_s=np.percentile(mix.rho_phi, [25, 75]).tolist(), rho_d_s=d["rho_d"], tau_V_s=d["tau_V"],
               kappa_median=float(np.median(mix.kappa)), A2_median=float(np.median(mix.A2)),
               assumption_lag_min_telegraph_s=d["rho_d"], assumption_lag_min_drift_diffusion_s=DD_FACTOR * max(d["rho_d"], d["tau_V"]),
               mc_files={m: mc["file"] for m, mc in mcs.items()})
    res["levels"] = compare(mix, d, data, mcs)
    if check_alt:  # sensitivity to the weighting: windows with the other one
        alt_w = "pairs" if weighting == "chain" else "chain"
        alt = compare(PieceMix(d, L_F, T, alt_w), d, data, mcs)
        res["alt_weighting"] = {"weighting": alt_w, "levels": {lvl: {obj: dict(vs_data=alt[lvl][obj]["vs_data"], vs_mc=alt[lvl][obj]["vs_mc"],
                                                  max_abs_alpha_diff_to_primary=float(np.abs(np.array(alt[lvl][obj]["alpha_data_lags"])
                                                                                          - np.array(res["levels"][lvl][obj]["alpha_data_lags"])[:len(alt[lvl][obj]["alpha_data_lags"])]).max()))
                                      for obj in OBJECTS} for lvl in LEVELS}}
    res["lags_data"] = data["lags"].tolist()
    res["lags_mc"] = {m: mc["lags"].tolist() for m, mc in mcs.items()}
    return res, d, data, mcs


# ---- figure ------------------------------------------------------------------------------------------------------------------------------

STYLE = {"telegraph": ("--", "tab:purple", 1.4, "telegraph"), "drift_diffusion_fixed_course": (":", "tab:blue", 1.8, "drift-diffusion, fixed course"),
         "drift_diffusion": ("-.", "tab:green", 1.4, "drift-diffusion, isotropic")}


def draw(res, fig_data, path, model, suffix_title=""):
    """alpha* of the three levels (piece mix, flight) against the data and the MC of M3 and M4, drawn where the assumption of each level holds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True, sharey=True)
    for ax, pop in zip(axes.flat, POPS):
        d, data, mcs = fig_data[pop]
        r = res[pop]
        ax.fill_between(data["lags"], data["flight"]["lo"], data["flight"]["hi"], color="0.8", lw=0)
        ax.plot(data["lags"], data["flight"]["value"], color="k", lw=1.2, label="data (flight)")
        for m, col in (("M3", "tab:red"), ("M4", "tab:orange")):
            if m in mcs:
                ax.plot(mcs[m]["lags"], mcs[m]["route_clock"], color=col, lw=1.1, label=f"kinetic MC {m}")
        for lvl in LEVELS:
            rec = r["levels"][lvl]["flight"]["alpha_mc_lags"].get("M3")
            if rec is None:
                continue
            lg, a = np.array(rec["lags"]), np.array(rec["alpha"])
            k = assumptions(d, lg, r["rho_phi_median_s"])[lvl]
            ls, col, lw, lab = STYLE[lvl]
            ax.plot(lg[k], a[k], ls, color=col, lw=lw, label=lab)
        ax.axvline(r["rho_phi_median_s"], color="0.5", lw=0.6, ls="-.")
        ax.axhline(0.5, color="0.7", lw=0.5)
        ax.set_xscale("log")
        ax.set_title(TITLE[pop], fontsize=8)
        ax.set_ylim(0.3, 1.05)
        ax.tick_params(labelsize=6)
    for ax in axes[1]:
        ax.set_xlabel(r"lag $\tau$ (s)", fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\alpha^*(\tau)$", fontsize=7)
    axes[0, 0].legend(fontsize=5, loc="lower left", frameon=False)
    fig.suptitle(f"Analytic levels ({model} parameters, averaged over the real pieces) against the MC and the data; grey dash-dot: median ell_phi / vbar" + suffix_title,
                 fontsize=6.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", default=str(default_fits()))
    ap.add_argument("--mc-dir", default=str(default_mc_dir()))
    ap.add_argument("--suffix", default="_v3")
    ap.add_argument("--model", default="M3", choices=("M3", "M4"), help="parameters of the figure (the json holds both)")
    ap.add_argument("--weighting", default="chain", choices=("pairs", "chain"))
    a = ap.parse_args()
    out = OUT / "telegraph"
    out.mkdir(parents=True, exist_ok=True)
    res, fig = {}, {}
    for model in ("M3", "M4"):
        res[model], fig[model] = {}, {}
        for pop in POPS:
            r, d, data, mcs = analyse(pop, a.fits, a.mc_dir, model, a.weighting)
            res[model][pop] = r
            fig[model][pop] = (d, data, mcs)
    meta = dict(fits=str(a.fits), mc_dir=str(a.mc_dir), weighting=a.weighting, tol=TOL, dd_factor=DD_FACTOR,
                note="levels averaged over the real pieces (L_F, T of out/piece_fractions.parquet); telegraph and drift-diffusion have no turn-backs, M3 is their reference; "
                     "windows: lags where the assumption of the level holds and |alpha_level - alpha_ref| <= max(0.01, half band of the reference)")
    Path(out / f"telegraph{a.suffix}.json").write_text(json.dumps(dict(meta=meta, models=res), indent=1))
    draw(res[a.model], fig[a.model], out / f"levels{a.suffix}.pdf", a.model, f"  [{Path(a.fits).name}, {Path(a.mc_dir).name}]")
    for pop in POPS:
        r = res["M3"][pop]
        print(pop, f"n={r['n_pieces']} L_F={r['L_F_median_m'] / 1e3:.1f}km kappa={r['kappa_median']:.2f} A2={r['A2_median']:.3f} rho_phi={r['rho_phi_median_s']:.0f}s "
                   f"rho_d={r['rho_d_s']:.0f}s D_eff={r['d_eff_pieces_median']:.0f}")
        for lvl in LEVELS:
            rec = r["levels"][lvl]["flight"]
            print("  ", lvl, "MC M3", rec["vs_mc"]["M3"]["longest"], "MC M4", rec["vs_mc"]["M4"]["longest"], "data", rec["vs_data"]["longest"])


if __name__ == "__main__":
    main()
