"""The endless flight: which regime would a flight reach if it kept its measured dynamics forever? Per terrain x opening class (open / between / returned) and all flights.

Flights are finite, so the asymptote of alpha* is an extrapolation. It is read from the heading memory C(u) of the route (u in km of path, the C_all curve of
decomp_flight in relief80dep_opening_legs.json: flights cut at the departure, one weight per flight, two-way bootstrap, band 2.5-97.5%).

Physics (used exactly). For a route with memory C(u) run at mean speed v, MSD(s) = 2 int_0^s (s - u) C(u) du = 2 (s I(s) - K(s)), with the running integral
I(u) = int_0^u C (km) and K(u) = int_0^u u' C(u') du'. Hence dMSD/ds = 2 I(s) and the local exponent is alpha*(s) = (1/2) s I / (s I - K) (alpha* = 1/2 diffusive, 1 ballistic).
  I(u) -> I_inf > 0 (C integrable, e.g. exponential)  diffusive, alpha* -> 1/2, D_route = I_inf (MSD ~ 2 I_inf s); in time D = v I_inf (v = mean speed)
  I(u) -> 0 (the negative lobe cancels the positive part)  confined, alpha* -> 0
  I(u) ~ u^(1 - beta), 0 < beta < 1 (power-law C)  superdiffusive, alpha* -> 1 - beta / 2
  C -> plateau C_inf > 0 (I ~ C_inf u)  ballistic, alpha* -> 1
Turn-backs as uncorrelated reversals do not confine (they give diffusion); confinement needs I -> 0.

Method per curve (the same for the estimate and for its two band edges, so the band of every output is the range over the three; the bootstrap draws are not stored,
so the band of I(u) is the pointwise one propagated through the integral, which is conservative: it treats the errors at different lags as perfectly correlated):
1. Fit window = the paper's rule (autocorr.tail_window for the start, autocorr.regime_break at BREAK_TOL for the end), at least MIN_WIN lags.
2. Three forms fitted on log C in that window: exponential (ell), power law (beta), exponential + plateau C = C_inf + A exp(-u / ell2) (C_inf, ell2). Chosen by the
   rms of log C corrected for the number of parameters, sqrt(SSR / (n - k)); "undecided" when the best two differ by less than TIE (10%).
3. Check beyond the window: the lags after the window up to the minimum of C (past it C rises by selection, as in autocorr.tail_window) are not fitted; each form is
   compared there with the data (rms of C - form, share of lags where the form lies inside the band). The verdict is the in-window choice unless its value lies inside
   the band at fewer than half of those lags; then it is the form with the lowest rms beyond the window ("chosen_beyond").
4. Each form is extrapolated from the end of the window (I and K continue from the data, C from the form up to U_MAX) and gives: regime, alpha*_inf, I_inf and D_route
   when finite, and the crossover scale (the extrapolated alpha* stays within TOL_ALPHA of its limit from there on).
5. Curves with a negative lobe (band upper edge below 0 at some lag) are not extrapolated: the positive forms do not describe them. Reported: I at the last supported lag
   (data), I at its maximum, whether the MSD still grows there, and the trend (C at the last lag = dI/du).

    XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 1.5 uv run python -m analyses.motion.paper.endless
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from analyses.motion import figstyle as fs
from analyses.motion import freeze as fz
from analyses.motion.model import autocorr
from common import palette

LEGS = fz.out("relief80dep_opening_legs.json")
SUMMARY = fz.out("relief80dep_summary.json")
REGIME = fz.out("regime_map.json")
OUT = fz.out("relief80dep_endless.json")
FIGURES = fz.FIGURES
TERRAINS = ("lowland", "low mountains", "high mountains")
SHORT = {"lowland": "lowland", "low mountains": "low", "high mountains": "high"}
CLASSES = ("open", "between", "returned", "all")
FORMS = ("exp", "power", "plateau")
MIN_WIN = 4  # lags of the fit window, at least (the plateau form has three parameters)
TIE = 0.10  # the best two forms are undecided when their corrected rms differ by less than this (relative)
TOL_ALPHA = 0.05
LOBE_SMALL = 0.05  # I at the last lag below this share of its maximum counts as 0
U_MAX = 1e7  # km, end of the extrapolation (the circumference of the Earth is 4e4 km)
PER_DECADE = 400


# ------------------------------------------------------------------------------------------------------------------ integrals
def with_origin(u, c):
    """The grid and the memory with the point u = 0, C = 1 added (the first supported lag is 1 km)."""
    return np.r_[0.0, np.asarray(u, float)], np.r_[1.0, np.asarray(c, float)]


def cumtrapz(x, y):
    return np.r_[0.0, np.cumsum(np.diff(x) * (y[1:] + y[:-1]) / 2)]


def moments(u, c):
    """(I, K) at every point of u (u[0] = 0): I = int C, K = int u C, trapezoid."""
    return cumtrapz(u, c), cumtrapz(u, u * c)


def msd_of(u, I, K):
    """MSD(s) = 2 (s I - K) at the points of u (km^2)."""
    return 2 * (u * I - K)


def alpha_of(u, I, K):
    """alpha*(s) = (1/2) s I / (s I - K); NaN at s = 0 and where the MSD is not positive."""
    d = u * I - K
    with np.errstate(divide="ignore", invalid="ignore"):
        a = 0.5 * u * I / d
    return np.where(d > 0, a, np.nan)


# ------------------------------------------------------------------------------------------------------------------ forms
def form_fn(name, p):
    """C(u) of a fitted form; p = dict of its parameters."""
    if name == "exp":
        return lambda u: np.exp(p["a"] - np.asarray(u, float) / p["ell"])
    if name == "power":
        return lambda u: np.exp(p["b"]) * np.asarray(u, float) ** (-p["beta"])
    return lambda u: p["C_inf"] + p["A"] * np.exp(-np.asarray(u, float) / p["ell"])


def fit_plateau(u, c):
    """C = C_inf + A exp(-u / ell) on the window, least squares on log C (the same residual as the other forms); None when it does not converge or the window is short."""
    if len(u) < MIN_WIN or np.any(c <= 0):
        return None
    y = np.log(c)
    span = u[-1] - u[0]
    best = None
    for f0 in (0.9, 0.5, 0.1):  # start: C_inf at a share of the lowest C
        for ell0 in (span / 4, span, 4 * span):
            C0 = f0 * c.min()
            x0 = [C0, np.log(max(c[0] - C0, 1e-3)), np.log(ell0)]
            r = least_squares(lambda q: np.log(q[0] + np.exp(q[1] - u / np.exp(q[2]))) - y, x0,
                              bounds=([0.0, -12.0, np.log(span / 50)], [c.min(), 4.0, np.log(span * 1e3)]))
            if best is None or r.cost < best.cost:
                best = r
    q = best.x
    resid = best.fun
    return {"C_inf": float(q[0]), "A": float(np.exp(q[1])), "ell": float(np.exp(q[2])), "rms": float(np.sqrt((resid ** 2).mean())), "n": len(u),
            "rms_adj": float(np.sqrt((resid ** 2).sum() / max(len(u) - 3, 1)))}


def fit_forms(u, c, i0, j):
    """The three forms on the lags i0..j of c (u in km). Exponential and power law as in the paper (autocorr.tail_fits)."""
    f = autocorr.tail_fits(u, c[None, :], i0, j)
    n = j - i0 + 1
    out = {}
    for name, key in (("exp", "ell"), ("power", "beta")):
        par, icp, rms = float(f[name][0][0]), float(f[name][1][0]), float(f[name][2][0])
        out[name] = {key: par, "a" if name == "exp" else "b": icp, "rms": rms, "n": n, "rms_adj": float(rms * np.sqrt(n / max(n - 2, 1)))}
    out["plateau"] = fit_plateau(u[i0:j + 1], c[i0:j + 1])
    return out


def window(u_km, c, lo):
    """The paper's fit window (indices i0, j) of a curve on the grid u_km: start by autocorr.tail_window, end by autocorr.regime_break, at least MIN_WIN lags
    (extended up to the last lag where C > 0 and not past the minimum of C; `extended` says whether it was)."""
    i0, _ = autocorr.tail_window(c, lo)
    j = autocorr.regime_break(u_km, c, i0)
    ext = False
    if j - i0 + 1 < MIN_WIN:
        kmin = int(np.argmin(c))
        pos = np.flatnonzero(c[i0:] <= 0)
        cap = min(len(c) - 1, kmin, i0 + int(pos[0]) - 1 if len(pos) else len(c) - 1)
        j2 = max(j, min(i0 + MIN_WIN - 1, cap))
        ext = j2 > j
        j = j2
    return i0, j, ext


def choose(forms):
    """(chosen form, undecided, tied forms): lowest corrected rms; undecided when the second lowest is within TIE of it (relative to the larger)."""
    r = {k: v["rms_adj"] for k, v in forms.items() if v is not None and np.isfinite(v["rms_adj"])}
    order = sorted(r, key=r.get)
    tied = [k for k in order if (r[k] - r[order[0]]) / r[k] < TIE] if len(order) > 1 else order
    return order[0], len(tied) > 1, tied


# ------------------------------------------------------------------------------------------------------------------ extrapolation
def regime_of(name, p):
    """(regime, alpha*_inf) of a fitted form."""
    if name == "exp":
        return "diffusive", 0.5
    if name == "power":
        return ("superdiffusive", 1 - p["beta"] / 2) if p["beta"] < 1 else ("diffusive", 0.5)
    return "ballistic", 1.0


def extrapolate(u0, c0, j, name, p):
    """Continue the data up to the lag index j of the grid (with the origin) with the form `name` up to U_MAX. Returns dict(u, C, I, K, alpha, i_start): the dense grid, i_start = index of
    the first extrapolated point."""
    uw = u0[j + 1]  # the grid with the origin is shifted by one
    ue = np.geomspace(uw, U_MAX, int(np.log10(U_MAX / uw) * PER_DECADE) + 1)[1:]
    u = np.r_[u0[:j + 2], ue]
    c = np.r_[c0[:j + 2], form_fn(name, p)(ue)]
    I, K = moments(u, c)
    return {"u": u, "C": c, "I": I, "K": K, "alpha": alpha_of(u, I, K), "i_start": j + 2}


def crossover(u, alpha, a_inf, i_start, tol=TOL_ALPHA):
    """Smallest u >= the start of the extrapolation from which |alpha* - a_inf| < tol at every later point of the grid; None if alpha* is not there at U_MAX."""
    ok = np.abs(alpha - a_inf) < tol
    ok[:i_start] = False
    bad = np.flatnonzero(~ok[i_start:])
    last_bad = i_start + int(bad[-1]) if len(bad) else i_start - 1
    if last_bad >= len(u) - 1:
        return None
    return float(u[last_bad + 1])


def i_inf(name, p, uw, I_w):
    """I_inf of the extrapolated form when finite (exponential; power law with beta > 1), else None."""
    cw = float(form_fn(name, p)(uw))
    if name == "exp":
        return I_w + p["ell"] * cw
    if name == "power" and p["beta"] > 1:
        return I_w + cw * uw / (p["beta"] - 1)
    return None


def predict(u, c, j, name, p):
    """Prediction of one fitted form: regime, alpha*_inf, I_inf, D_route, crossover, I and alpha* at the last supported lag, rest of the extrapolation (for the figure)."""
    u0, c0 = with_origin(u, c)
    ex = extrapolate(u0, c0, j, name, p)
    regime, a_inf = regime_of(name, p)
    uw = u0[j + 1]
    I0, K0 = moments(u0, c0)
    Iinf = i_inf(name, p, uw, I0[j + 1])
    at_last = np.interp(u0[-1], ex["u"][ex["i_start"] - 1:], ex["I"][ex["i_start"] - 1:])
    return {"regime": regime, "alpha_inf": a_inf, "I_inf_km": Iinf, "D_route_km": Iinf, "crossover_km": crossover(ex["u"], ex["alpha"], a_inf, ex["i_start"]),
            "I_extrapolated_at_last_lag_km": float(at_last), "_ex": ex}


# ------------------------------------------------------------------------------------------------------------------ one curve
def has_lobe(hi):
    """A negative lobe: the upper edge of the band is below 0 at some lag."""
    return bool(np.any(np.asarray(hi, float) < 0))


def lobe_block(u0, c0, I0, K0):
    """What is read of a curve with a lobe: I at the last lag and at its maximum, whether the MSD still grows (I > 0) there, C at the last lag, and where I would reach 0 if C stayed there."""
    imax = int(np.argmax(I0))
    msd = msd_of(u0, I0, K0)
    zero = float(u0[-1] + I0[-1] / abs(c0[-1])) if I0[-1] > 0 and c0[-1] < 0 else None
    s = np.flatnonzero((I0[:-1] > 0) & (I0[1:] <= 0))  # first crossing of I through 0: the MSD peaks there (dMSD/ds = 2 I)
    if len(s):
        k = int(s[0])
        uz = float(u0[k] + (u0[k + 1] - u0[k]) * I0[k] / (I0[k] - I0[k + 1]))
        mz = float(np.interp(uz, u0, msd_of(u0, I0, K0)))
    else:
        uz = mz = None
    return {"u_I_crosses_0_km": uz, "msd_at_I_zero_km2": mz, "rms_radius_at_I_zero_km": None if mz is None or mz < 0 else float(np.sqrt(mz)),"I_max_km": float(I0[imax]), "u_at_I_max_km": float(u0[imax]), "I_last_km": float(I0[-1]), "C_last": float(c0[-1]), "msd_last_km2": float(msd[-1]),
            "msd_grows_at_last_lag": bool(I0[-1] > 0), "u_zero_if_C_stays_km": zero}


def lobe_regime(block, band):
    """Reading of a curve with a lobe. I(u) crosses 0 at u* (the MSD peaks there, dMSD/ds = 2 I): the lobe cancels the positive part, so the flights are confined at the radius
    sqrt(MSD(u*)). Beyond u* the C of the longest flights is selection-dominated (the MSD built from it falls and turns negative), so only u*, the peak radius and the sign of I
    are read. Without a crossing, I -> 0 from above (I at the last lag below LOBE_SMALL of its maximum) is confined too; otherwise I is still above 0."""
    if block["u_I_crosses_0_km"] is None:
        if block["I_last_km"] <= LOBE_SMALL * block["I_max_km"]:
            return "confined: I -> 0 from above (the lobe cancels the positive part)"
        return "lobe, I still above 0 at the last supported lag"
    return "confined: I crosses 0 at u*" + (" and stays below 0 over the band" if band[1] < 0 else " (the band of I at the last lag contains 0)" if band[0] <= 0 <= band[1] else "")


def beyond_window(u, c, lo, hi, j, forms):
    """Each fitted form against the data on the lags after the window up to the minimum of C: {form: {rms_C, inside_band_share}} and the lags used; None with fewer than 2 lags."""
    k = np.arange(j + 1, int(np.argmin(c)) + 1)
    if len(k) < 2:
        return None
    out = {"n_lags": int(len(k)), "u_km": [float(u[k[0]]), float(u[k[-1]])]}
    for name, p in forms.items():
        if p is None:
            continue
        f = form_fn(name, p)(u[k])
        out[name] = {"rms_C": float(np.sqrt(((f - c[k]) ** 2).mean())), "inside_band_share": float(((f >= lo[k]) & (f <= hi[k])).mean())}
    return out


def verdict(chosen, beyond):
    """(verdict form, chosen_beyond): the in-window choice, unless it lies inside the band at fewer than half of the lags beyond the window; then the lowest rms_C there."""
    if beyond is None:
        return chosen, None
    forms = [k for k in FORMS if k in beyond]
    best = min(forms, key=lambda k: beyond[k]["rms_C"])
    return (chosen if beyond[chosen]["inside_band_share"] >= 0.5 else best), best


def analyse(u, c, lo, hi, win=None):
    """Everything of one curve on the grid u (km): (value, lower and upper edge) c, lo, hi. The window and the chosen form come from the estimate; the band edges are fitted on the same window."""
    u, c, lo, hi = (np.asarray(x, float) for x in (u, c, lo, hi))
    u0, c0 = with_origin(u, c)
    I0, K0 = moments(u0, c0)
    out = {"u_last_km": float(u[-1]), "I_last_km": float(I0[-1]), "C_last": float(c[-1]),
           "alpha_last": float(alpha_of(u0, I0, K0)[-1]) if np.isfinite(alpha_of(u0, I0, K0)[-1]) else None,
           "min_C": float(c.min()), "u_at_min_C_km": float(u[int(np.argmin(c))])}
    edges = {}
    for k, cc in (("lo", lo), ("hi", hi)):
        e0, ec = with_origin(u, cc)
        edges[k] = moments(e0, ec)[0]
    out["I_last_band_km"] = [float(min(edges["lo"][-1], edges["hi"][-1])), float(max(edges["lo"][-1], edges["hi"][-1]))]
    out["lobe"] = has_lobe(hi)
    if out["lobe"]:
        out["lobe_block"] = lobe_block(u0, c0, I0, K0)
        out["regime"] = lobe_regime(out["lobe_block"], out["I_last_band_km"])
        out["curves"] = {"u": u0, "C": c0, "I": I0, "I_lo": edges["lo"], "I_hi": edges["hi"]}
        return out
    i0, j, ext = win or window(u, c, lo)
    out["window_km"] = [float(u[i0]), float(u[j])]
    out["window_lags"] = int(j - i0 + 1)
    out["window_extended"] = bool(ext)
    forms = fit_forms(u, c, i0, j)
    name, undecided, tied = choose({k: v for k, v in forms.items()})
    out["forms"] = {k: (None if v is None else {kk: vv for kk, vv in v.items()}) for k, v in forms.items()}
    out["chosen"], out["undecided"], out["tied"] = name, undecided, tied
    out["beyond_window"] = beyond_window(u, c, lo, hi, j, forms)
    out["verdict"], out["chosen_beyond"] = verdict(name, out["beyond_window"])
    pl = forms["plateau"]
    out["plateau_at_bound"] = bool(pl is not None and pl["C_inf"] >= 0.999 * c[i0:j + 1].min())
    preds, band = {}, {}
    ec = {"lo": lo, "hi": hi}
    for fname in FORMS:
        if forms[fname] is None:
            continue
        pr = predict(u, c, j, fname, forms[fname])
        preds[fname] = pr
        rng = {"alpha_inf": [pr["alpha_inf"]], "I_inf_km": [pr["I_inf_km"]], "crossover_km": [pr["crossover_km"]], "param": [{"exp": forms["exp"]["ell"], "power": forms["power"]["beta"], "plateau": forms["plateau"]["C_inf"] if forms["plateau"] else None}[fname]]}
        for k in ("lo", "hi"):
            fe = fit_forms(u, ec[k], i0, j) if np.all(ec[k][i0:j + 1] > 0) else None
            if fe is None or fe[fname] is None:
                continue
            pe = predict(u, ec[k], j, fname, fe[fname])
            rng["alpha_inf"].append(pe["alpha_inf"])
            rng["I_inf_km"].append(pe["I_inf_km"])
            rng["crossover_km"].append(pe["crossover_km"])
            rng["param"].append({"exp": fe["exp"]["ell"], "power": fe["power"]["beta"], "plateau": fe["plateau"]["C_inf"] if fe["plateau"] else None}[fname])
        band[fname] = rng
    out["predictions"] = {}
    for fname, pr in preds.items():
        rng = band[fname]
        rngs = lambda v: None if any(x is None for x in v) else [float(min(v)), float(max(v))]
        par = {"exp": forms["exp"]["ell"], "power": forms["power"]["beta"], "plateau": forms["plateau"]["C_inf"] if forms["plateau"] else None}[fname]
        pr2 = {k: v for k, v in pr.items() if not k.startswith("_")}
        pr2.update({"param": par, "param_name": {"exp": "ell_km", "power": "beta", "plateau": "C_inf"}[fname], "param_band": rngs(rng["param"]), "alpha_inf_band": rngs(rng["alpha_inf"]),
                    "I_inf_band_km": rngs(rng["I_inf_km"]), "crossover_band_km": rngs(rng["crossover_km"]),
                    "I_inf_below_measured_I": None if pr["I_inf_km"] is None else bool(pr["I_inf_km"] < I0[-1])})
        out["predictions"][fname] = pr2
    out["_extrapolation"] = {k: v["_ex"] for k, v in preds.items()}
    out["curves"] = {"u": u0, "C": c0, "I": I0, "I_lo": edges["lo"], "I_hi": edges["hi"], "i_window": [i0 + 1, j + 1]}
    return out


# ------------------------------------------------------------------------------------------------------------------ the freeze
def terrain_context(summary, regime):
    """Per terrain: the paper's own fit of the summary memory (all flights), the mean speed and the turn-back spacing of open flights."""
    ctx = {}
    for t in TERRAINS:
        s = summary["terrains"][SHORT[t]]["memory"]["regime"]
        x = regime["crossovers"][t]
        ctx[t] = {"paper_summary_all": {"ell_km": s["ell_m"] / 1e3, "beta": s["beta"], "better": s["better"], "window_km": [s["first_lag_m"] / 1e3, s["break_lag_m"] / 1e3]},
                  "speed_ms": x["speed_ms"], "turnback_spacing_km": x["spacing_km"], "lambda_km": x["spacing_km"]}
    return ctx


def run():
    legs = json.loads(LEGS.read_text())
    summary = json.loads(SUMMARY.read_text())
    regime = json.loads(REGIME.read_text())
    ctx = terrain_context(summary, regime)
    res = {"rows": {}, "terrains": ctx}
    curves = {}
    for t in TERRAINS:
        for cl in CLASSES:
            g = legs["groups"][f"{t}/{cl}"]
            cur = g["decomp_flight"]["curves"]["C_all"]
            u = np.array(g["decomp_flight"]["u_m"], float) / 1e3
            a = analyse(u, cur["value"], cur["band"][0], cur["band"][1])
            a["n_flights"] = g["n_flights"]
            fl = np.array(g["decomp_flight"]["flights"], float)
            a["flights_at_first_lag"] = int(fl[0])
            below = np.flatnonzero(fl < SELECTION_SHARE * fl[0])
            a["selection_start_km"] = float(u[below[0]]) if len(below) else None  # first lag where fewer than half of the flights of the class (n at 1 km) still contribute
            v = ctx[t]["speed_ms"]
            for pr in a.get("predictions", {}).values():
                pr["D_time_m2_s"] = None if pr["D_route_km"] is None else float(pr["D_route_km"] * 1e3 * v)
            curves[(t, cl)] = a
            res["rows"][f"{t}/{cl}"] = {k: v2 for k, v2 in a.items() if k not in ("curves", "_extrapolation")}
    fz.stamp(res, summary["params"]["population"], departure="dep3km", bootstrap="none: the band of I is the pointwise band of C propagated through the integral (conservative); fits repeated on the band edges",
             grid="C_all of decomp_flight, relief80dep_opening_legs.json, u in km", U_MAX_km=U_MAX)
    OUT.write_text(json.dumps(clean(res), indent=1))
    return curves, res


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ------------------------------------------------------------------------------------------------------------------ figures
LS = {"open": "-", "between": "-.", "returned": "--", "all": "-"}
X_C = 250.0  # km, right edge of the C panels
X_I = (1.0, 300.0)  # km, I panels
SELECTION_SHARE = 0.5
LINTHRESH = 10.0  # km, linear part of the symlog axis of I


def colour(t, cl):
    return "0.35" if cl == "all" else palette.TERRAIN[SHORT[t]]


def lw(cl):
    return 0.8 if cl == "all" else fs.LW


def endless_figure(curves, res):
    fs.apply(7)
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.9), gridspec_kw={"hspace": 0.42, "wspace": 0.42})
    for k, t in enumerate(TERRAINS):
        axc, axi = axs[0, k], axs[1, k]
        axc.set_title(t, fontsize=8, pad=4)
        for cl in CLASSES:
            if cl == "between":  # not drawn (4 curves per panel at most, and it lies on the returned one); the JSON keeps it
                continue
            a = curves[(t, cl)]
            cv = a["curves"]
            u, C, I = cv["u"], cv["C"], cv["I"]
            col = colour(t, cl)
            m = u <= X_C
            axc.plot(u[m], C[m], color=col, ls=LS[cl], lw=lw(cl), label=cl)
            axi.plot(u, I, color=col, ls=LS[cl], lw=lw(cl))
            axi.fill_between(u, cv["I_lo"], cv["I_hi"], color=col, alpha=0.2, lw=0)
            ss = a["selection_start_km"]
            if ss is not None:
                axc.axvspan(ss, X_C, color="0.5", alpha=0.035, lw=0)
                axi.axvspan(ss, X_I[1], color="0.5", alpha=0.035, lw=0)
            if a["lobe"] and a["lobe_block"]["u_I_crosses_0_km"] is not None:
                axi.plot([a["lobe_block"]["u_I_crosses_0_km"]], [0], marker="|", ms=7, mew=1.2, color=col, ls="none", zorder=5)
        lam = res["terrains"][t]["lambda_km"]
        for ax, xmax in ((axc, X_C), (axi, X_I[1])):
            if lam <= xmax:
                ax.axvline(lam, color="0.2", lw=0.5)
        if lam <= X_C:
            axc.text(lam + 4, 0.93, f"$\\lambda$ = {lam:.0f} km", fontsize=6.5, va="top")
        else:
            axc.text(0.97, 0.06, f"$\\lambda$ = {lam:.0f} km (off axis)", fontsize=6.5, va="bottom", ha="right", transform=axc.transAxes)
        axc.axhline(0, color=fs.GUIDE, lw=0.5)
        axc.set_xlim(0, X_C)
        axc.set_ylim(-0.45, 1.0)
        axc.set_xlabel("u (km)")
        axi.axhline(0, color=fs.GUIDE, lw=0.5)
        axi.set_xscale("log")
        axi.set_yscale("symlog", linthresh=LINTHRESH, linscale=0.6)
        axi.set_xlim(*X_I)
        axi.set_ylim(-120, 300)
        axi.set_yticks([-100, -10, 0, 10, 100])
        axi.set_xlabel("u (km)")
        if k == 0:
            axc.set_ylabel("C(u)")
            axi.set_ylabel("I(u) (km)")
        for ax, s in ((axc, "abcdef"[k]), (axi, "abcdef"[3 + k])):
            fs.letter(ax, s)
    handles = [plt.Line2D([], [], color="0.35", ls=LS[c], lw=lw(c) if c != "all" else 0.8, label=c + (" (grey)" if c == "all" else "")) for c in ("open", "returned")]
    handles.append(plt.Line2D([], [], color="0.35", lw=0.8, label="all flights (grey)"))
    handles += [plt.Line2D([], [], color="0.2", lw=0.5, label="$\\lambda$ = turn-back spacing"), plt.Line2D([], [], color="0.35", marker="|", ms=7, mew=1.2, ls="none", label="u*: I crosses 0")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.07))
    fig.text(0.5, -0.115, "Grey shading: lags where fewer than half of a class's flights (n at 1 km) still contribute (selection zone).", ha="center", fontsize=6.5)
    for f in ("pdf", "png"):
        fig.savefig(FIGURES / f"endless_flight.{f}", dpi=200)
    plt.close(fig)


def loglog_figure(curves, res):
    """Row 1: C(u) of the open flights log-log with the power-law fit (slope -beta); row 2: the same on semilog-y with the exponential fit (straight line = exponential).
    The grey band is the fit window; the fits are drawn from its start to 250 km."""
    fs.apply(7)
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.4), gridspec_kw={"wspace": 0.35, "hspace": 0.5})
    for k, t in enumerate(TERRAINS):
        a = curves[(t, "open")]
        u, C = a["curves"]["u"][1:], a["curves"]["C"][1:]
        i0, j = a["curves"]["i_window"]
        uu = np.geomspace(a["curves"]["u"][i0], 250.0, 80)
        for r, name in enumerate(("power", "exp")):
            ax = axs[r, k]
            ax.plot(u, C, color=palette.TERRAIN[SHORT[t]], lw=fs.LW, label="open flights")
            f = a["forms"][name]
            lab = f"power law, $\\beta$ = {f['beta']:.2f}" if name == "power" else f"exponential, $\\ell$ = {f['ell']:.0f} km"
            ax.plot(uu, form_fn(name, f)(uu), color="0.2", ls="--", lw=0.9, label=lab)
            ax.axvspan(a["curves"]["u"][i0], a["curves"]["u"][j], color=fs.GUIDE, alpha=0.25, lw=0)
            ax.set_yscale("log")
            if name == "power":
                ax.set_xscale("log")
                ax.set_xlim(1, 250)
            else:
                ax.set_xlim(0, 250)
            ax.set_ylim(0.1, 1.0)
            ax.set_yticks([0.1, 0.2, 0.5, 1.0])
            ax.set_yticklabels(["0.1", "0.2", "0.5", "1"])
            ax.yaxis.set_minor_formatter(plt.NullFormatter())
            if r == 0:
                ax.set_title(t, fontsize=8)
            ax.set_xlabel("u (km)")
            if k == 0:
                ax.set_ylabel("C(u)")
            ax.legend(frameon=False, fontsize=6.5, loc="lower left")
            fs.letter(ax, "abcdef"[3 * r + k])
    for f in ("pdf", "png"):
        fig.savefig(FIGURES / f"memory_loglog.{f}", dpi=200)
    plt.close(fig)


def main():
    curves, res = run()
    endless_figure(curves, res)
    loglog_figure(curves, res)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
