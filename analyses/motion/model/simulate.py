"""Kinetic Monte Carlo of the model paper: one flight, 1 s steps (numba).

State (x, y) ground position, delta detour, phi course, a leg age, sigma clock state. Per second of the flight after the departure:
  speed        v_sigma (glide v_f, break v_s, exponential durations T_f, T_s) with the clock, else the mean speed vbar;
  detour       d delta = -sin(delta)/l_d ds + sqrt(2 ds / (kappa l_d)) N(0, 1)         (von Mises(kappa) at rest), ds = v dt;
  course       d phi = sqrt(2 ds / l_phi) N(0, 1)   (l_phi = inf: no wandering);
  reversal     when the leg age reaches the leg length: phi += psi, psi = +-(pi - eps), eps truncated exponential; legs i.i.d. from the Kaplan-Meier survival of
               the air legs below its last bin and an exponential (tail E) or power-law (tail P) tail beyond, or Gaussian-copula paired in rank (rho < 0);
  wind         ground velocity = v e(phi + delta) + w, w the window wind of the flight (windows of 3600 s, file clock = t + shift), fallback vector;
  homing       from t_h the course is the bearing to the take-off, no reversal; the flight lands within 1 km of the take-off (phase C: with P[KAPPA_H] > 0 the detour of the way home has that stiffness).
Before the departure the track is a straight stub of 3 km at a uniform bearing (the model starts at the departure; rho and first passage are measured from the take-off).
Rungs are flags (FLAGS): bend, reversals, wind, homing, clock, paired. No target enters.
"""

import numpy as np
from numba import njit

# parameter vector P
V_F, V_S, T_F, T_S, KAPPA, ELL_D, ELL_PHI, EPS, TAIL, X_END, S_END, TAIL_P, RHO_COP, T_H, VBAR, F_M, KAPPA_H = range(17)  # KAPPA_H: optional 17th entry (0 or absent: KAPPA)
# flags
BEND, REV, WIND, HOME, CLOCK, PAIRED = range(6)
STUB_M = 3000.0
LAND_M = 1000.0
EPS_MAX = np.pi / 3


@njit(cache=True)
def _ndtri(p):
    """Inverse of the standard normal cdf (Acklam's rational approximation, |relative error| < 1.2e-9)."""
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    p = min(max(p, 1e-12), 1 - 1e-12)
    if p < 0.02425:
        q = np.sqrt(-2 * np.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > 1 - 0.02425:
        q = np.sqrt(-2 * np.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


@njit(cache=True)
def _erf(x):
    """Abramowitz-Stegun 7.1.26: absolute error < 1.5e-7 (enough for a rank copula)."""
    s = 1.0 if x >= 0 else -1.0
    x = abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return s * y


@njit(cache=True)
def _ndtr(z):
    return 0.5 * (1.0 + _erf(z / np.sqrt(2.0)))


@njit(cache=True)
def draw_leg(u, legx, legS, P):
    """Leg length (m) with survival u: the table (legx m, legS) below its last knot, the tail beyond (P[TAIL]: 0 exponential with scale P[TAIL_P] m, 1 power law with exponent P[TAIL_P])."""
    if u <= P[S_END]:
        if P[TAIL] < 0.5:
            return P[X_END] - P[TAIL_P] * np.log(u / P[S_END])
        return P[X_END] * (u / P[S_END]) ** (-1.0 / P[TAIL_P])
    k = 0
    n = len(legx)
    while k < n - 2 and legS[k + 1] >= u:
        k += 1
    s0, s1 = legS[k], legS[k + 1]
    f = (s0 - u) / (s0 - s1) if s0 > s1 else 0.0
    return legx[k] + f * (legx[k + 1] - legx[k])


@njit(cache=True)
def simulate(seed, T, t_dep, P, flags, legx, legS, w_wx, w_wy, w_k0, shift, fb_x, fb_y):
    """The simulation with a uniform initial course (see `simulate_phi0`)."""
    return simulate_phi0(seed, T, t_dep, P, flags, legx, legS, w_wx, w_wy, w_k0, shift, fb_x, fb_y, np.nan)


@njit(cache=True)
def simulate_phi0(seed, T, t_dep, P, flags, legx, legS, w_wx, w_wy, w_k0, shift, fb_x, fb_y, phi0):
    """The simulation with an initial course and exponential glide and break durations (see `simulate_dur`)."""
    return simulate_dur(seed, T, t_dep, P, flags, legx, legS, w_wx, w_wy, w_k0, shift, fb_x, fb_y, phi0, np.full((1, 1), np.nan))


@njit(cache=True)
def draw_dur(qrow, u):
    """Duration with cdf value u from the tabulated quantile function qrow (values at u = k / (len - 1)), linear between the knots."""
    n = len(qrow) - 1
    x = min(max(u, 0.0), 1.0) * n
    k = min(int(x), n - 1)
    return qrow[k] + (x - k) * (qrow[k + 1] - qrow[k])


@njit(cache=True)
def simulate_dur(seed, T, t_dep, P, flags, legx, legS, w_wx, w_wy, w_k0, shift, fb_x, fb_y, phi0, qtab):
    """The simulation with tabulated glide and break durations and no downwind bias, hazard factor or break jumps (see `simulate_c`)."""
    return simulate_c(seed, T, t_dep, P, flags, legx, legS, w_wx, w_wy, w_k0, shift, fb_x, fb_y, phi0, qtab, np.full((1, 1), np.nan))


# optional entries of P (a P with 16 entries has none: the old behaviour)
L_W, HAZ, JUMP_RESET, JUMP_MIN_S = 17, 18, 19, 20


@njit(cache=True)
def simulate_c(seed, T, t_dep, P, flags, legx, legS, w_wx, w_wy, w_k0, shift, fb_x, fb_y, phi0, qtab, jtab):
    """Extra ingredients, all off by default (P with at most 17 entries, jtab (1, 1) NaN):
    P[L_W] > 0: the course relaxes toward the downwind direction of the current window, d phi = -sin(phi - phi_w) / l_w ds (the wind vector gives the direction even when flags[WIND] is off: no drift);
    P[HAZ] > 0: the leg lengths of the reversals are divided by it (the true reversal hazard is that factor times the hazard of the measured legs);
    jtab (1, nq + 1): quantile function of the signed jump (rad) of the course at the start of a break lasting at least P[JUMP_MIN_S]; P[JUMP_RESET] > 0.5: the next glide returns to the course before
    the jump, else it goes on from the break direction.
    qtab: (1, 1) (NaN: exponential glide and break durations with the means P[T_F], P[T_S], as before) or (4, nq + 1): quantile functions of the glide duration, the break duration, and of the
    residual life of the equilibrium renewal process of each (rows 2, 3; they draw the first interval of the flight, so that the start is stationary); the speeds and F_M stay as in P.
    phi0: initial course (rad, direction of the stub and of the first leg); NaN: uniform (the uniform draw is made in both cases, so the random stream does not depend on phi0).
    Ground positions x, y (m) and glide flag at every second 0..n of a flight, n <= T (earlier if it lands): returns (x, y, glide, n).
    t_dep: departure time (s); w_wx, w_wy: window winds from window index w_k0 (NaN: no estimate, the fallback vector fb is used); shift: file clock offset of the flight."""
    np.random.seed(seed)
    N = int(T)
    x = np.zeros(N + 1)
    y = np.zeros(N + 1)
    glide = np.ones(N + 1, np.bool_)
    phi = np.random.uniform(0.0, 2 * np.pi)
    if not np.isnan(phi0):
        phi = phi0
    nd = max(int(t_dep), 1)
    for i in range(1, N + 1):
        if i <= nd:
            x[i] = STUB_M * i / nd * np.cos(phi)
            y[i] = STUB_M * i / nd * np.sin(phi)
        else:
            break
    i0 = min(nd, N)
    delta = 0.0
    if flags[BEND]:
        delta = np.random.normal() / np.sqrt(max(P[KAPPA], 1.0))
    # clock
    in_glide = True
    t_switch = 1e18
    if flags[CLOCK]:
        in_glide = np.random.uniform() < P[F_M]
        if qtab.shape[1] > 1:
            t_switch = i0 + draw_dur(qtab[2] if in_glide else qtab[3], np.random.uniform())
        else:
            t_switch = i0 + np.random.exponential(P[T_F] if in_glide else P[T_S])
    # legs
    age, leg = 0.0, 1e18
    zprev = 0.0
    if flags[REV]:
        u = np.random.uniform()
        zprev = _ndtri(u)
        leg = draw_leg(u, legx, legS, P)
    haz = P[HAZ] if (len(P) > HAZ and P[HAZ] > 0) else 1.0
    lw = P[L_W] if len(P) > L_W else 0.0
    use_jump = jtab.shape[1] > 1
    jumped, phi_pre = False, 0.0
    if flags[REV] and haz != 1.0:
        leg = leg / haz
    homing = False
    n = i0
    for i in range(i0 + 1, N + 1):
        if flags[CLOCK] and i > t_switch:
            in_glide = not in_glide
            if qtab.shape[1] > 1:
                dur = draw_dur(qtab[0] if in_glide else qtab[1], np.random.uniform())
            else:
                dur = np.random.exponential(P[T_F] if in_glide else P[T_S])
            t_switch += dur
            if use_jump:
                if not in_glide:
                    jumped = dur >= P[JUMP_MIN_S]
                    if jumped:
                        phi_pre = phi
                        phi += draw_dur(jtab[0], np.random.uniform())
                else:
                    if jumped and P[JUMP_RESET] > 0.5:
                        phi = phi_pre
                    jumped = False
        v = (P[V_F] if in_glide else P[V_S]) if flags[CLOCK] else P[VBAR]
        glide[i] = in_glide if flags[CLOCK] else True
        ds = v
        if flags[HOME] and P[T_H] >= 0 and i >= P[T_H]:
            homing = True
        if flags[BEND]:
            kap = P[KAPPA_H] if (homing and len(P) > KAPPA_H and P[KAPPA_H] > 0) else P[KAPPA]  # phase C: stiffness of the detour on the way home
            delta += -np.sin(delta) / P[ELL_D] * ds + np.sqrt(2.0 * ds / (kap * P[ELL_D])) * np.random.normal()
            if P[ELL_PHI] < 1e17 and not homing:
                phi += np.sqrt(2.0 * ds / P[ELL_PHI]) * np.random.normal()
        wx, wy = 0.0, 0.0
        if flags[WIND] or lw > 0:
            k = int(np.floor((i + shift) / 3600.0)) - w_k0
            if 0 <= k < len(w_wx) and not np.isnan(w_wx[k]):
                wx, wy = w_wx[k], w_wy[k]
            else:
                wx, wy = fb_x, fb_y
        if lw > 0 and not homing:
            phi += -np.sin(phi - np.arctan2(wy, wx)) / lw * ds
        if homing:
            phi = np.arctan2(-y[i - 1], -x[i - 1])
        elif flags[REV]:
            age += ds
            if age >= leg:
                eps = -P[EPS] * np.log(1.0 - np.random.uniform() * (1.0 - np.exp(-EPS_MAX / P[EPS])))
                psi = np.pi - eps
                if np.random.uniform() < 0.5:
                    psi = -psi
                phi += psi
                age = 0.0
                if flags[PAIRED]:
                    z = P[RHO_COP] * zprev + np.sqrt(1.0 - P[RHO_COP] ** 2) * np.random.normal()
                    zprev = z
                    u = _ndtr(z)
                else:
                    u = np.random.uniform()
                    zprev = _ndtri(u)
                leg = draw_leg(u, legx, legS, P) / haz
        th = phi + delta
        if not flags[WIND]:
            wx, wy = 0.0, 0.0
        x[i] = x[i - 1] + v * np.cos(th) + wx
        y[i] = y[i - 1] + v * np.sin(th) + wy
        n = i
        if homing and x[i] * x[i] + y[i] * y[i] < LAND_M * LAND_M:
            break
    return x, y, glide, n
