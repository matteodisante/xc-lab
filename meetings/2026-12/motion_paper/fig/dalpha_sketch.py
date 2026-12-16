"""Writes fig/dalpha_sketch.tex (a stretch of arc s of a crest, its chord R and the box of side r ~ R that holds it) and
fig/dalpha_examples.tex (three curves: a straight line, a crest-like curve, a random walk, with alpha and D).

    python meetings/2026-12/motion_paper/fig/dalpha_sketch.py
"""

from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def path(xs, ys, style):
    return f"\\draw[{style}] " + " -- ".join(f"({a:.3f},{b:.3f})" for a, b in zip(xs, ys)) + ";"


# (1) chord and box
x = np.linspace(0.0, 5.0, 2000)
y = 0.9 + 0.35 * np.sin(2.0 * x) + 0.14 * np.sin(6.3 * x + 1.0)
i0, i1 = 640, 1300
a, b = np.array([x[i0], y[i0]]), np.array([x[i1], y[i1]])
R = np.hypot(*(b - a))
c = 0.5 * (a + b)
L = [r"\begin{tikzpicture}[x=1cm,y=1cm]",
     path(x[::20], y[::20], "black!35,line width=1.1pt"),
     path(x[i0:i1 + 1:10], y[i0:i1 + 1:10], "ink,line width=1.8pt"),
     f"\\draw[steel,line width=0.8pt] ({c[0] - R / 2:.3f},{c[1] - R / 2:.3f}) rectangle ({c[0] + R / 2:.3f},{c[1] + R / 2:.3f});",
     f"\\draw[outReturn,dashed,line width=1.2pt] ({a[0]:.3f},{a[1]:.3f}) -- ({b[0]:.3f},{b[1]:.3f});",
     f"\\fill[black] ({a[0]:.3f},{a[1]:.3f}) circle (1.5pt); \\fill[black] ({b[0]:.3f},{b[1]:.3f}) circle (1.5pt);",
     f"\\node[font=\\small,text=ink,anchor=north] at ({c[0]:.3f},{c[1] - R / 2 - 0.05:.3f}) {{arc $s$ (thick), chord $R$ (dashed)}};",
     f"\\node[font=\\small,text=steel,anchor=south] at ({c[0]:.3f},{c[1] + R / 2:.3f}) {{box of side $r\\approx R$}};",
     r"\end{tikzpicture}"]
(HERE / "dalpha_sketch.tex").write_text("\n".join(L) + "\n")

# (2) examples
for seed in range(200):  # a walk whose x and y extents are alike, so it reads as a 2-D blob
    rng = np.random.default_rng(seed)
    w = np.cumsum(rng.normal(size=(250, 2)), axis=0)
    ext = w.max(axis=0) - w.min(axis=0)
    if 0.85 < ext[0] / ext[1] < 1.15:
        break
rng = np.random.default_rng(seed)
t = np.linspace(0, 2.2, 400)
crest_x = t
crest_y = 0.55 + 0.22 * np.sin(4.0 * t) + 0.08 * np.sin(13 * t + 1)
steps = rng.normal(size=(250, 2))
rw = np.cumsum(steps, axis=0)
rw = (rw - rw.min(axis=0)) / (rw.max(axis=0) - rw.min(axis=0)).max() * 1.2
E = [r"\begin{tikzpicture}[x=1cm,y=1cm]",
     r"\draw[ink,line width=1.4pt] (0,0.55) -- (2.2,0.55);",
     r"\node[font=\small,align=center] at (1.1,-0.55) {line\\$\alpha=1,\ D=1$};",
     r"\begin{scope}[xshift=3.2cm]", path(crest_x[::4], crest_y[::4], "ink,line width=1.4pt"),
     r"\node[font=\small,align=center] at (1.1,-0.55) {crest\\$\alpha^*\approx0.9,\ D\approx1.1$};", r"\end{scope}",
     r"\begin{scope}[xshift=6.6cm]", path(rw[:, 0], rw[:, 1], "ink,line width=0.6pt"),
     r"\node[font=\small,align=center] at (0.8,-0.55) {random walk\\$\alpha=\tfrac12,\ D=2$};", r"\end{scope}",
     r"\end{tikzpicture}"]
(HERE / "dalpha_examples.tex").write_text("\n".join(E) + "\n")
print("R", round(R, 2))
