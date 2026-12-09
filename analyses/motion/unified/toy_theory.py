"""Toy theory figure of the unified-model report: how the turn factor of the course sets the route exponent.

Everything is analytic (no data). Units: the leg length ell = 1, so u and s are in units of ell.

Turn factor of the course C_turn(u): the mean of f^N, with f = 1 - p + p m_psi the factor of one turn point and N the number of
turn points inside a window of length u.
  - Poisson turn points at rate 1/ell:            C = exp(-u (1 - f))
  - regular legs of length ell (infinite route):  u = (m + r) ell  ->  C = (1 - r) f^m + r f^(m+1)
  - one turn point in a finite flight of length L: C = 1 - (1 - f) u / L   (u < L)
Route exponent: M(s) = 2 int_0^s (s - u) C(u) du,  alpha*(s) = 1/2 dlogM/dlogs = s I(s) / M(s)  with I(s) = int_0^s C du.
For C = exp(-u/ell) this is the Ornstein-Furth value 1/2 x (1 - e^-x) / (x - 1 + e^-x), x = s/ell.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analyses.motion import figstyle as fs

HERE = Path(__file__).resolve().parent
FIG = HERE / "report" / "figures"

P_TURN, M_PSI = 1.0, -0.91
F_TURN = 1 - P_TURN + P_TURN * M_PSI  # = -0.91
L_FLIGHT = 2.0  # finite flight, in legs


def c_exp(u):
    return np.exp(-np.asarray(u, float))


def c_poisson(u, f=F_TURN):
    return np.exp(-np.asarray(u, float) * (1 - f))


def c_regular(u, f=F_TURN):
    u = np.asarray(u, float)
    m = np.floor(u)
    r = u - m
    return (1 - r) * f**m + r * f ** (m + 1)


def c_one(u, f=F_TURN, L=L_FLIGHT):
    return 1 - (1 - f) * np.asarray(u, float) / L


def _cumtrapz(y, dx):
    out = np.zeros_like(y)
    out[1:] = np.cumsum((y[1:] + y[:-1]) * 0.5 * dx)
    return out


def m_and_i(c, s_max=100.0, du=2e-4):
    """Grid s, M(s) = 2 int_0^s I(v) dv and I(s) = int_0^s C du, by cumulative trapezoids."""
    s = np.arange(0.0, s_max + du / 2, du)
    i = _cumtrapz(c(s), du)
    m = 2 * _cumtrapz(i, du)
    return s, m, i


def alpha_star(c, s_eval, s_max=100.0, du=2e-4):
    """alpha*(s) = s I(s) / M(s) at the points s_eval (s > 0)."""
    s, m, i = m_and_i(c, max(s_max, float(np.max(s_eval))), du)
    a = np.full_like(s, np.nan)
    a[1:] = s[1:] * i[1:] / m[1:]
    return np.interp(s_eval, s[1:], a[1:])


def alpha_ornstein_furth(x):
    x = np.asarray(x, float)
    return 0.5 * x * (1 - np.exp(-x)) / (x - 1 + np.exp(-x))


def fig_toy_theory():
    fs.apply()
    col = {"poisson": fs.KIND_COLOR["dyn"], "regular": fs.KIND_COLOR["model"], "one": fs.KIND_COLOR["straight"], "exp": "#000000"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 2.4), gridspec_kw={"wspace": 0.32})

    u = np.linspace(0, 3, 1201)
    a.axhline(0, color=fs.GUIDE, lw=0.8)
    a.plot(u, c_poisson(u), color=col["poisson"], lw=fs.LW, label="Poisson (random places)")
    a.plot(u, c_regular(u), color=col["regular"], lw=fs.LW, label="regular legs")
    uo = u[u <= L_FLIGHT]
    a.plot(uo, c_one(uo), color=col["one"], lw=fs.LW, label="one turn point, finite flight")
    a.set_xlabel(r"lag $u\,/\,\ell$")
    a.set_ylabel(r"turn factor $C_{\rm turn}(u)$")
    a.set_xlim(0, 3)
    a.set_ylim(-1.0, 1.05)
    a.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.6, borderaxespad=0.2)
    fs.letter(a, "(a)", y=1.3)

    s = np.logspace(-2, 2, 400)
    b.axhline(0.5, color=fs.GUIDE, lw=0.8)
    b.plot(s, alpha_ornstein_furth(s), color=col["exp"], lw=fs.LW, ls=fs.FIT_DASH, label=r"$C=e^{-u/\ell}$ (Ornstein–Fürth)")
    b.plot(s, alpha_star(c_poisson, s), color=col["poisson"], lw=fs.LW, label="Poisson reversals")
    sr = s[s <= 12]  # beyond this the swings of period 2 ell (clipped here) are too dense to read on a log axis
    b.plot(sr, alpha_star(c_regular, sr), color=col["regular"], lw=fs.LW, label="regular legs (period 2 $\\ell$, clipped)")
    b.set_xscale("log")
    b.set_xlim(0.01, 100)
    b.set_ylim(-0.3, 1.1)
    b.set_xlabel(r"route length $s\,/\,\ell$")
    b.set_ylabel(r"$\alpha^*_{\rm route}(s)$")
    b.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.6, borderaxespad=0.2)
    fs.letter(b, "(b)", y=1.3)

    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "toy_theory.pdf")
    plt.close(fig)
    print("wrote", FIG / "toy_theory.pdf", flush=True)


if __name__ == "__main__":
    fig_toy_theory()
