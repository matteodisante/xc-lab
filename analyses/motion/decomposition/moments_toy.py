"""A toy clock, route and flight that show what zeta(4) - 2 zeta(2) means: the flatness F = S_4 / S_2^2 of the
increments and its local slope, with the density of the clock increments at four lags. An illustration, not a fit.

Writes story/figures/moments_toy.pdf.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyses.motion import figstyle as fs

FIGURES = Path(__file__).resolve().parent.parent / "story" / "figures"
GLIDE_MEAN_S = 282  # s; why: restricted mean of the glides (durations, \duGlideMean)
BREAK_MEAN_S = 226  # s; why: restricted mean of the breaks (durations, \duBreakMean)
MEAN_SPEED = 7.0  # m/s; why: mean v = L/T of the pieces (group, \grMeanSpeedA)
SPEED_RATIO = 0.25  # break chord speed over glide speed; why: illustrative, a slow break against a fast glide
ELL_M = 13_600  # m; why: memory length of the routes (memory, \meEllFit)
DT = 5  # s; grid of the toy clock
STEP_M = 50  # m; arc-length step of the toy route
TOTAL_S = 4e7  # s; length of the toy clock
SEED = 1
LAGS = np.unique(np.logspace(1, 5, 33).astype(int) // DT * DT)
SHOW = (20, 200, 2000, 20000)  # s; lags of the densities
WINDOW = (60, 3600)  # s; the window of zeta(q) in the decomposition


def speeds():
    """Glide and break speeds whose time average is MEAN_SPEED."""
    vg = MEAN_SPEED * (GLIDE_MEAN_S + BREAK_MEAN_S) / (GLIDE_MEAN_S + SPEED_RATIO * BREAK_MEAN_S)
    return vg, SPEED_RATIO * vg


def clock(rng, total=TOTAL_S):
    """S(t) on a grid of DT: alternating glides and breaks with exponential durations."""
    n = int(total / (GLIDE_MEAN_S + BREAK_MEAN_S) * 1.2) + 10
    vg, vb = speeds()
    dur = np.empty(2 * n)
    dur[0::2], dur[1::2] = rng.exponential(GLIDE_MEAN_S, n), rng.exponential(BREAK_MEAN_S, n)
    v = np.tile([vg, vb], n)
    t = np.concatenate([[0], np.cumsum(dur)])
    s = np.concatenate([[0], np.cumsum(dur * v)])
    grid = np.arange(0, total, DT)
    return np.interp(grid, t, s)


def route(rng, length):
    """A 2-D path in arc length with C(u) = exp(-u / ELL_M): Gaussian turns of variance 2 a / ELL_M per step a."""
    n = int(length / STEP_M) + 2
    theta = np.cumsum(rng.normal(0, np.sqrt(2 * STEP_M / ELL_M), n))
    xy = np.concatenate([[[0, 0]], np.cumsum(STEP_M * np.c_[np.cos(theta), np.sin(theta)], axis=0)])
    return np.arange(n + 1) * STEP_M, xy


def flatness(x, lags):
    """F(tau) = <|dx|^4> / <|dx|^2>^2 over all origins, x of shape (n,) or (n, 2) on the grid DT."""
    out = []
    for lag in lags:
        d = x[lag // DT:] - x[:-(lag // DT)]
        a2 = d ** 2 if d.ndim == 1 else (d ** 2).sum(1)
        out.append(np.mean(a2 ** 2) / np.mean(a2) ** 2)
    return np.array(out)


def slope(lags, f):
    """Local slope d log F / d log tau, the local zeta(4) - 2 zeta(2)."""
    return np.gradient(np.log(f), np.log(lags))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=FIGURES)
    args = p.parse_args()
    rng = np.random.default_rng(SEED)
    S = clock(rng)
    s, xy = route(rng, S[-1])
    X = np.c_[np.interp(S, s, xy[:, 0]), np.interp(S, s, xy[:, 1])]
    R = np.c_[np.interp(MEAN_SPEED * np.arange(len(S)) * DT, s, xy[:, 0]),
              np.interp(MEAN_SPEED * np.arange(len(S)) * DT, s, xy[:, 1])]
    F = {"clock": flatness(S, LAGS), "route": flatness(R, LAGS), "flight": flatness(X, LAGS)}
    vg, vb = speeds()
    tg = GLIDE_MEAN_S / (GLIDE_MEAN_S + BREAK_MEAN_S)
    f0 = (tg * vg ** 4 + (1 - tg) * vb ** 4) / (tg * vg ** 2 + (1 - tg) * vb ** 2) ** 2
    print(f"glide {vg:.1f} m/s, break {vb:.1f} m/s, clock F(0) = {f0:.2f}")
    for k, f in F.items():
        print(k, " ".join(f"{t}:{x:.2f}" for t, x in zip(LAGS, f)))

    color = {"clock": "#009E73", "route": "#E69F00", "flight": "#000000"}
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.3), gridspec_kw={"wspace": 0.6})
    bins = np.linspace(0, 3, 121)
    for lag, shade in zip(SHOW, (0.35, 0.55, 0.75, 1.0)):
        d = S[lag // DT:] - S[:-(lag // DT)]
        a.hist(d / (MEAN_SPEED * lag), bins=bins, density=True, histtype="step", lw=1, color=plt.cm.Greens(shade),
               label=f"{lag} s")
    a.set(xlabel=r"$\Delta S/(v\tau)$", ylabel="density", ylim=(0, 4), xlim=(0, 3))
    a.legend(frameon=False, fontsize=7, loc="upper right", title=r"$\tau$", title_fontsize=7)
    for k, f in F.items():
        b.plot(LAGS, f, color=color[k], lw=fs.LW, label=k)
        c.plot(LAGS, slope(LAGS, f), color=color[k], lw=fs.LW)
    b.axhline(f0, color=color["clock"], lw=0.7, ls=":")
    for y in (1, 2):
        b.axhline(y, color="0.6", lw=0.6)
    c.axhline(0, color="0.6", lw=0.6)
    for ax in (b, c):
        ax.set_xscale("log")
        ax.axvspan(*WINDOW, color="0.92", lw=0, zorder=0)
        ax.set_xlabel(r"$\tau$ (s)")
    b.set(ylabel=r"$F=S_4/S_2^2$", ylim=(0.9, 2.6))
    c.set(ylabel=r"$d\log F/d\log\tau$")
    b.legend(frameon=False, fontsize=7)
    for ax, s_ in zip((a, b, c), "abc"):
        fs.letter(ax, s_)
    fig.savefig(args.out / "moments_toy.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
