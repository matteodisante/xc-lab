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

    common/memguard.sh 1 uv run python -m analyses.motion.unified.telegraph [--fits out/fits_v2.json] [--mc-dir out/mc] [--suffix ""]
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


def load_params(pop, fits_path, L):
    """The parameters of the analytic levels for one population at flight length L (m).
    fits.json layout: route.populations.<pop>.params.<name>.value (kappa or kappa_0, ell_d, c, ell0 or ell_0, b), clock.<pop> (laws.fast/slow mean_s and
    var_s2, speeds.v_f/v_s.value, f_m, v_bar)."""
    f = json.loads(Path(fits_path).read_text())
    r = f["route"]["populations"][pop]["params"]
    clk = f["clock"][pop]
    kappa0 = _pick(r, "kappa_0", "kappa")
    b = _pick(r, "b", default=0.0)
    ell0 = _pick(r, "ell_0", "ell0", default=0.0)
    c = _pick(r, "c")
    kappa = kappa0 * (L / f["route"].get("lref", LREF)) ** b if b != 0.0 else kappa0
    tf, ts = float(clk["laws"]["fast"]["mean_s"]), float(clk["laws"]["slow"]["mean_s"])
    vf, vs = _val(clk["speeds"]["v_f"]), _val(clk["speeds"]["v_s"])
    fm = tf / (tf + ts)
    return dict(pop=pop, L=float(L), kappa=kappa, kappa0=kappa0, b=b, lref=float(f['route'].get('lref', LREF)), ell_d=_pick(r, "ell_d"), c=c, ell0=ell0, ell_phi=ell0 + c * L, T_f=tf, T_s=ts,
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


def load_mc(pop, mc_dir):
    p = Path(mc_dir) / f"{pop}.json"
    if not p.exists():
        return None
    j = json.loads(p.read_text())
    return dict(lags=np.array(j["chain"]["lags"], float), route_params=j["route_params"], clock=j["clock"],
                **{o: np.array(j["chain"]["alpha"][o]["value"], float) for o in ("route_clock", "route")})


def curves(d, dif_flight, dif_route):
    """MSD functions of every level and object (callables of the lag array)."""
    return {
        "telegraph": {o: (lambda t, m=modes(d, o): msd_modes(t, m)) for o in TUPLE_OBJECTS},
        "drift_diffusion": {"flight": lambda t: dd_msd(t, d, dif_flight), "route": lambda t: dd_msd(t, d, dif_route)},
        "drift_diffusion_fixed_course": {"flight": lambda t: dd_msd(t, d, dif_flight, True), "route": lambda t: dd_msd(t, d, dif_route, True)},
    }


def assumptions(d, lags):
    lags = np.asarray(lags, float)
    return {"telegraph": lags >= d["rho_d"], "drift_diffusion": lags >= DD_FACTOR * max(d["rho_d"], d["tau_V"]),
            "drift_diffusion_fixed_course": (lags >= DD_FACTOR * max(d["rho_d"], d["tau_V"])) & (lags <= d["rho_phi"])}


def analyse(pop, fits_path, mc_dir, L_source="L_F"):
    L = flight_lengths(pop, L_source)
    d = derived(load_params(pop, fits_path, L))
    dif_f, dif_r = diffusion(d, True), diffusion(d, False)
    dff = d_eff(d, dif_f)
    cur = curves(d, dif_f, dif_r)
    data, mc = load_data(pop), load_mc(pop, mc_dir)
    res = dict(L_m=L, L_source=L_source, params={k: v for k, v in d.items() if isinstance(v, (int, float, np.floating))},
               diffusion_flight=dif_f, diffusion_route=dif_r, d_eff=dff, V_bar=d["V"],
               closure_error_flight_C=None, levels={})
    # error of the single-exponential closure of the heading memory against the exact C_delta exp(-u / ell_phi)
    u = np.geomspace(10, 3e5, 200)
    ang = angular(d["kappa"], d["ell_d"])
    cex = correlations(u, ang)[0] * np.exp(-u / d["ell_phi"])
    ccl = (1 - d["A2"]) * np.exp(-u / d["ell_d"]) + d["A2"] * np.exp(-u / d["ell_phi"])
    res["closure_error_flight_C"] = float(np.abs(cex - ccl).max())
    res["mc_matches_params"] = None
    if mc is not None:
        mp = mc["route_params"]
        res["mc_matches_params"] = dict(mc_kappa=mp["kappa"], mc_ell_d=mp["ell_d"], mc_c=mp["c"], mc_v_f=mc["clock"]["v_f"], mc_v_s=mc["clock"]["v_s"],
                                        same_ell_d=bool(abs(mp["ell_d"] - d["ell_d"]) < 1e-6 * d["ell_d"]))
    for lvl, objs in cur.items():
        res["levels"][lvl] = {}
        for obj, msd in objs.items():
            if obj == "clock" and lvl != "telegraph":
                continue
            rec = dict(alpha_analytic_data_lags={}, alpha_estimator_data_lags=[], vs_data={}, vs_mc={})
            ad = assumptions(d, data["lags"])[lvl]
            if lvl == "telegraph":
                m = modes(d, obj)
                a_an_d = alpha_modes(data["lags"], m)
            else:
                dif = dif_f if obj == "flight" else dif_r
                a_an_d = dd_alpha(data["lags"], d, dif, fixed_course=lvl.endswith("fixed_course"))
            a_es_d = alpha_estimator(msd, data["lags"])
            rec["alpha_analytic_data_lags"] = a_an_d.tolist()
            rec["alpha_estimator_data_lags"] = a_es_d.tolist()
            rec["estimator_minus_analytic_max_abs"] = float(np.abs(a_es_d - a_an_d)[ad].max()) if ad.any() else None
            rec["vs_data"] = {k: agreement(data["lags"], a_es_d if k == "estimator" else a_an_d, data[obj]["value"], data[obj]["tol"], ad)
                              for k in ("analytic", "estimator")}
            if mc is not None and obj in LEVEL_OBJECT:
                mo = LEVEL_OBJECT[obj]
                am = assumptions(d, mc["lags"])[lvl]
                if lvl == "telegraph":
                    a_an_m = alpha_modes(mc["lags"], modes(d, obj))
                else:
                    a_an_m = dd_alpha(mc["lags"], d, dif_f if obj == "flight" else dif_r, fixed_course=lvl.endswith("fixed_course"))
                a_es_m = alpha_estimator(msd, mc["lags"])
                rec["alpha_analytic_mc_lags"] = a_an_m.tolist()
                rec["alpha_estimator_mc_lags"] = a_es_m.tolist()
                rec["vs_mc"] = {k: agreement(mc["lags"], a_es_m if k == "estimator" else a_an_m, mc[mo], TOL, am) for k in ("analytic", "estimator")}
            res["levels"][lvl][obj] = rec
    if (OUT / "piece_fractions.parquet").exists():
        pm = PieceMix(d)
        res["mixture"] = {}
        for lvl in ("telegraph", "drift_diffusion"):
            res["mixture"][lvl] = {}
            for obj in ("flight", "route"):
                rec = {}
                ad = assumptions(d, data["lags"])[lvl]
                a_d = pm.alpha(lvl, obj, data["lags"])
                rec["alpha_data_lags"] = a_d.tolist()
                rec["vs_data"] = agreement(data["lags"], a_d, data[obj]["value"], data[obj]["tol"], ad)
                if mc is not None:
                    a_m = pm.alpha(lvl, obj, mc["lags"])
                    rec["alpha_mc_lags"] = a_m.tolist()
                    rec["vs_mc"] = agreement(mc["lags"], a_m, mc[LEVEL_OBJECT[obj]], TOL, assumptions(d, mc["lags"])[lvl])
                res["mixture"][lvl][obj] = rec
        res["mixture_n_pieces"] = int(len(pm.L))
        res["mixture_median_L_m"] = float(np.median(pm.L))
    res["lags_data"] = data["lags"].tolist()
    res["lags_mc"] = mc["lags"].tolist() if mc else None
    res["assumption_lag_min_telegraph_s"] = d["rho_d"]
    res["assumption_lag_min_drift_diffusion_s"] = DD_FACTOR * max(d["rho_d"], d["tau_V"])
    res["rho_phi_s"] = d["rho_phi"]
    return res, d, dif_f, dif_r, data, mc


# ---- mixture over the real pieces --------------------------------------------------------------------------------------------------------

class PieceMix:
    """The levels averaged over the real pieces of a population, as the chain estimator averages them (a diagnostic of the median-L_F choice).
    Each piece i (route length L_i, duration T_i, from out/piece_fractions.parquet; a random sample of n) has its own kappa_i = kappa_0 (L_i / 40 km)^b and
    ell_phi_i = ell_0 + c L_i, exactly as the fit and the MC; its stationary MSD_i(tau) is the level's closed form at those parameters. The chain of the data:
    log10 MSD*(tau_1) from the pieces that reach tau_1 (T_i >= tau), then each step log10 sum MSD_i(tau_{j+1}) / sum MSD_i(tau_j) on the pieces that
    reach tau_{j+1}; alpha* = the local slope of the estimator (aggregate.alpha_of)."""

    def __init__(self, d, n=20000, seed=20261208):
        import pandas as pd
        pf = pd.read_parquet(OUT / "piece_fractions.parquet", columns=["population", "L", "T"])
        pf = pf[(pf["population"] == d["pop"]) & (pf["L"] > 0) & (pf["T"] >= 10)]
        pf = pf.sample(min(n, len(pf)), random_state=seed)
        self.d, self.L, self.T = d, pf["L"].to_numpy(float), pf["T"].to_numpy(float)
        self.kappa = d["kappa0"] * (self.L / d["lref"]) ** d["b"] if d["b"] != 0.0 else np.full(len(self.L), d["kappa"])
        self.A2 = (ive(1, self.kappa) / ive(0, self.kappa)) ** 2
        self.rho_phi = (d["ell0"] + d["c"] * self.L) / d["v_bar"]
        grid = np.linspace(np.log(self.kappa.min()), np.log(self.kappa.max()), 24) if self.kappa.max() > self.kappa.min() * 1.0001 else np.log([self.kappa[0]])
        ic = np.array([angular_integrals(float(np.exp(x)), d["ell_d"]) for x in grid])
        self.i_cos = np.interp(np.log(self.kappa), grid, ic[:, 0]) if len(grid) > 1 else np.full(len(self.L), ic[0, 0])
        self.i_sin = np.interp(np.log(self.kappa), grid, ic[:, 1]) if len(grid) > 1 else np.full(len(self.L), ic[0, 1])

    def msd(self, level, obj, lags):
        """MSD_i(lags): (pieces, lags)."""
        d, lags = self.d, np.asarray(lags, float)[None, :]
        vb, s2, tv = d["v_bar"], d["sigma_V2"], d["tau_V"]
        A2, rp = self.A2[:, None], self.rho_phi[:, None]
        if level == "telegraph":
            m = [(vb ** 2 * (1 - A2), d["rho_d"]), (vb ** 2 * A2, rp)]
            if obj == "flight":
                m += [(s2 * (1 - A2), 1.0 / (1.0 / tv + 1.0 / d["rho_d"])), (s2 * A2, 1.0 / (1.0 / tv + 1.0 / rp))]
            return sum(2.0 * w * _g(lags, r) for w, r in m)
        ds = d["D_S"] if obj == "flight" else 0.0
        dsum = (A2[:, 0] * ds + vb * self.i_cos) + vb * self.i_sin
        return 2.0 * (A2 * vb ** 2) * _g(lags, rp) + 2.0 * dsum[:, None] * lags

    def alpha(self, level, obj, lags):
        lags = np.asarray(lags, float)
        M = self.msd(level, obj, lags)
        reach = self.T[:, None] >= lags[None, :]
        logs = np.empty(len(lags))
        logs[0] = np.log10(M[reach[:, 0], 0].sum())
        for j in range(len(lags) - 1):
            r = reach[:, j + 1]
            logs[j + 1] = logs[j] + np.log10(M[r, j + 1].sum() / M[r, j].sum())
        return 0.5 * ag.local_weights(lags) @ logs


# ---- figure ------------------------------------------------------------------------------------------------------------------------------

def draw(results, path, suffix_title="", mix=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tau = np.geomspace(10, 25810, 400)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True, sharey=True)
    for ax, pop in zip(axes.flat, POPS):
        d, dif_f, data, mc = results[pop]
        ax.fill_between(data["lags"], data["flight"]["lo"], data["flight"]["hi"], color="0.8", lw=0)
        ax.plot(data["lags"], data["flight"]["value"], color="k", lw=1.2, label="data (flight)")
        if mc is not None:
            ax.plot(mc["lags"], mc["route_clock"], color="tab:red", lw=1.2, label="kinetic MC")
        m = tau >= d["rho_d"]
        if mix is None:
            ax.plot(tau[m], alpha_modes(tau[m], modes(d, "flight")), "--", color="tab:purple", lw=1.4, label="telegraph")
        else:  # real piece mix, at the chain lags of the data
            lg = data["lags"]
            k = lg >= d["rho_d"]
            ax.plot(lg[k], np.array(mix[pop]["telegraph"]["flight"]["alpha_data_lags"])[k],
                    "--", color="tab:purple", lw=1.4, label="telegraph, piece mix")
        m = tau >= DD_FACTOR * max(d["rho_d"], d["tau_V"])
        if mix is None:
            ax.plot(tau[m], dd_alpha(tau[m], d, dif_f), ":", color="tab:green", lw=1.8, label="drift-diffusion")
        else:
            lg = data["lags"]
            k = lg >= DD_FACTOR * max(d["rho_d"], d["tau_V"])
            ax.plot(lg[k], np.array(mix[pop]["drift_diffusion"]["flight"]["alpha_data_lags"])[k], ":", color="tab:green", lw=1.8, label="drift-diffusion, piece mix")
        ax.axvline(d["rho_phi"], color="0.5", lw=0.6, ls="-.")
        ax.axhline(0.5, color="0.7", lw=0.5)
        ax.set_xscale("log")
        ax.set_title(TITLE[pop], fontsize=8)
        ax.set_ylim(0.3, 1.05)
        ax.tick_params(labelsize=6)
    for ax in axes[1]:
        ax.set_xlabel(r"lag $\tau$ (s)", fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\alpha^*(\tau)$", fontsize=7)
    axes[0, 0].legend(fontsize=5.5, loc="lower left", frameon=False)
    fig.suptitle("Analytic levels against the kinetic MC (grey dash-dot: ell_phi / vbar)" + suffix_title, fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", default=str(default_fits()))
    ap.add_argument("--mc-dir", default=str(default_mc_dir()))
    ap.add_argument("--suffix", default="")
    ap.add_argument("--L-source", default="L_F", choices=("L_F", "L_piece"))
    a = ap.parse_args()
    out = OUT / "telegraph"
    out.mkdir(parents=True, exist_ok=True)
    res, fig = {}, {}
    for pop in POPS:
        r, d, dif_f, dif_r, data, mc = analyse(pop, a.fits, a.mc_dir, a.L_source)
        res[pop] = r
        fig[pop] = (d, dif_f, data, mc)
    meta = dict(fits=str(a.fits), mc_dir=str(a.mc_dir), L_source=a.L_source, tol=TOL, dd_factor=DD_FACTOR,
                note="telegraph level has no turn-backs; heading memory at u = vbar t (mean field); alpha_estimator = aggregate.alpha_of on the chain lags")
    Path(out / f"telegraph{a.suffix}.json").write_text(json.dumps(dict(meta=meta, populations=res), indent=1))
    draw(fig, out / f"levels{a.suffix}.pdf", f"  [{Path(a.fits).name}, {Path(a.mc_dir).name}]")
    if all("mixture" in res[p] for p in POPS):
        draw(fig, out / f"levels_mix{a.suffix}.pdf", f"  real piece mix [{Path(a.fits).name}]", mix={p: res[p]["mixture"] for p in POPS})
    for pop in POPS:
        r = res[pop]
        print(pop, f"L={r['L_m'] / 1e3:.1f}km kappa={r['params']['kappa']:.2f} A2={r['params']['A2']:.3f} ell_phi={r['params']['ell_phi'] / 1e3:.1f}km "
                   f"vbar={r['params']['v_bar']:.2f} V={r['V_bar']:.2f} D_S={r['diffusion_flight']['D_S']:.0f} D_par={r['diffusion_flight']['D_par']:.0f} "
                   f"D_perp={r['diffusion_flight']['D_perp']:.0f}")
        for lvl in ("telegraph", "drift_diffusion"):
            rec = r["levels"][lvl]["flight"]
            print("  ", lvl, "(estimator) vs MC", rec.get("vs_mc", {}).get("estimator", {}).get("runs"), "| vs data", rec["vs_data"]["estimator"]["runs"])
            if "mixture" in r:
                mm = r["mixture"][lvl]["flight"]
                print("   ", lvl, "piece mix vs MC", mm.get("vs_mc", {}).get("runs"), "| vs data", mm["vs_data"]["runs"])


if __name__ == "__main__":
    main()
