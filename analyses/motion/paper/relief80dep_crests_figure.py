"""out/freeze/crests_main.pdf (+ png): the crest figure of the motion paper, from out/freeze/relief80dep_crests.json (relief80dep_crests.py) and, for the map, the routes of a
few flights rebuilt with the same code.

  (a) a map of 56 x 48 km of the Alps where most HM routes pass, on the shaded relief of the 25 m DEM, with the main crest lines (the network of against/network.py) and six routes
      drawn at random among those of 40-120 km that stay at least 70% inside the window (seed SEED; not chosen for how well they follow the crests);
  (b) the share of route length within d of a crest line, d = 100-1000 m, real routes against the rotated and moved null, 95% bands;
  (c) C(u) of all routes, of the open routes (rho > 0.8, dashed) and of the crest paths, linear u, 95% bands; the dots mark the scales quoted in the text (1, 3, 10 km).

    XC_FREEZE=1 common/memguard.sh 2.5 uv run python -m analyses.motion.paper.relief80dep_crests_figure
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd  # noqa: F401
from matplotlib.collections import LineCollection
from matplotlib.colors import LightSource

from analyses.motion import figstyle as fs
from analyses.motion import freeze as fz
from analyses.motion.crests import geo
from analyses.motion.decomposition import selection, run_objects as ro
from analyses.motion.paper import relief80dep_crests as rcr
from common import palette

import pandas as pd

JSON = rcr.PAPER_JSON
OUT = fz.PAPER_OUT / "freeze" / "crests_main.pdf"
SEED = 20261210
WINDOW_KM = (56.0, 48.0)  # width, height of the map
N_ROUTES = 6
ROUTE_KM = (40.0, 120.0)
INSIDE = 0.7  # least share of a drawn route inside the window
C_ROUTE = palette.TERRAIN["high"]
C_NULL = "#8c8c8c"
C_OPEN = "#c08a4e"  # open flights (rho > 0.8): a lighter shade of the HM brown, dashed
C_CREST = fs.KIND_COLOR["geo"]
BOX = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75)
ROUTE_COLORS = ["#7a2e0e", "#b5521b", "#e08a1e", "#8a5a2b", "#a3431f", "#c97a3a"]


def pick_window(d):
    """The WINDOW_KM box (west, south, east, north in Lambert-93 m, corners on a 10 km grid) of the Alps with the most pieces of at least ROUTE_KM[0] by centroid."""
    m = (d["range"] == "alps") & (d["L"] >= ROUTE_KM[0] * 1e3)  # the places the long flights pass, not the take-off valleys
    x, y = d["cx"][m], d["cy"][m]
    step = 10e3
    best, arg = -1, None
    for x0 in np.arange(np.floor(x.min() / step) * step, x.max(), step):
        for y0 in np.arange(np.floor(y.min() / step) * step, y.max(), step):
            n = ((x >= x0) & (x < x0 + WINDOW_KM[0] * 1e3) & (y >= y0) & (y < y0 + WINDOW_KM[1] * 1e3)).sum()
            if n > best:
                best, arg = n, (x0, y0)
    x0, y0 = arg
    return x0, y0, x0 + WINDOW_KM[0] * 1e3, y0 + WINDOW_KM[1] * 1e3


def pick_routes(d, win):
    """Six pieces at random among those with centroid in the window, a length in ROUTE_KM and a null: their (flight_id, piece)."""
    x0, y0, x1, y1 = win
    m = ((d["cx"] >= x0) & (d["cx"] < x1) & (d["cy"] >= y0) & (d["cy"] < y1) & (d["L"] >= ROUTE_KM[0] * 1e3) & (d["L"] <= ROUTE_KM[1] * 1e3) & (d["range"] == "alps"))
    k = np.flatnonzero(m)
    return [(int(d["flight_id"][i]), int(d["piece"][i])) for i in np.random.default_rng(SEED).permutation(k)]


def rebuild_routes(wanted, win, n):
    """The 10 m routes of the first n of `wanted` (flight_id, piece) that have INSIDE of their length in the window: [(route, share within 250 m)]."""
    rcr.init()
    table, _ = selection.selected()
    x0, y0, x1, y1 = win
    out = []
    for fid, piece in wanted:
        row = next(table[table["flight_id"] == fid].itertuples())
        runs = ro.read_runs(table[table["flight_id"] == fid])
        recs, _ = rcr.measure_pieces(row, runs.get(fid), want_routes=True)
        rec = next(r for r in recs if r["piece"] == piece)
        r = rec["route"]
        inside = ((r[:, 0] >= x0) & (r[:, 0] <= x1) & (r[:, 1] >= y0) & (r[:, 1] <= y1)).mean()
        if inside >= INSIDE:
            out.append((r, rec["real"][1 + 2 * rcr.AT_250] / rec["real"][0], fid))
        if len(out) == n:
            break
    return out


def relief(win):
    """The shaded relief of the window (grey levels, 50 m cells) and its extent."""
    z, (cx, cy) = geo.window(*win)
    z = z[::2, ::2]
    ls = LightSource(azdeg=315, altdeg=40)
    sh = ls.hillshade(np.nan_to_num(z, nan=float(np.nanmin(z))), vert_exag=1.5, dx=50, dy=50)
    ext = (cx - 12.5, cx - 12.5 + z.shape[1] * 50, cy + 12.5 - z.shape[0] * 50, cy + 12.5)
    return sh, ext


def crest_segments(win):
    """The segments of the crest network inside the window, as an (n, 2, 2) array."""
    x0, y0, x1, y1 = win
    z = np.load(rcr.NET / "net_alps.npz")
    pos, e = z["pos"], z["edges"].astype(np.int64)
    p, q = pos[e[:, 0]], pos[e[:, 1]]
    ok = (p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)
    return np.stack([p[ok], q[ok]], axis=1)


def panel_map(ax, win, routes, share_all):
    sh, ext = relief(win)
    ax.imshow(sh, extent=ext, cmap="gray", vmin=-0.45, vmax=1.15, interpolation="bilinear", zorder=0, rasterized=True)
    ax.add_collection(LineCollection(crest_segments(win), colors=C_CREST, linewidths=0.5, zorder=1, rasterized=True))
    for k, (r, sh250, fid) in enumerate(routes):
        ax.plot(r[:, 0], r[:, 1], color=ROUTE_COLORS[k % len(ROUTE_COLORS)], lw=1.1, zorder=2, solid_capstyle="round",
                path_effects=[pe.Stroke(linewidth=2.2, foreground="white", alpha=0.85), pe.Normal()])
    ax.set(xlim=(win[0], win[2]), ylim=(win[1], win[3]), aspect="equal")
    ax.set_anchor("N")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.5)
    ax.plot([win[0] + 3e3, win[0] + 13e3], [win[1] + 2.5e3] * 2, color="black", lw=1.6, zorder=3, solid_capstyle="butt", path_effects=[pe.Stroke(linewidth=3, foreground="white"), pe.Normal()])
    ax.text(win[0] + 8e3, win[1] + 3.3e3, "10 km", ha="center", va="bottom", fontsize=7, path_effects=[pe.withStroke(linewidth=2, foreground="white")], zorder=3)
    ax.plot([], [], color=C_CREST, lw=0.8, label="main crest lines")
    ax.plot([], [], color=ROUTE_COLORS[0], lw=1.1, label=f"{len(routes)} random routes")
    ax.legend(loc="upper left", frameon=True, framealpha=0.85, edgecolor="none", fontsize=7, borderpad=0.3, handlelength=1.4)


def curve(ax, x, q, color, label, ls="-", lw=fs.LW):
    ax.fill_between(x, q["band"][0], q["band"][1], color=color, alpha=0.25, lw=0)
    ax.plot(x, q["value"], color=color, lw=lw, ls=ls, label=label)


def panel_share(ax, sh):
    x = sh["deltas_m"]
    curve(ax, x, sh["within_real"], C_ROUTE, "routes")
    curve(ax, x, sh["within_null"], C_NULL, "null", ls="--")
    a = sh["at_250"]
    ax.axvline(250, color=fs.GUIDE, lw=0.6, ls=":", zorder=0)
    ax.annotate(f"{100 * a['within_real']['value']:.0f}%", (250, a["within_real"]["value"]), xytext=(-3, 4), textcoords="offset points", ha="right", color=C_ROUTE, fontsize=7.5, fontweight="bold")
    ax.annotate(f"{100 * a['within_null']['value']:.0f}%", (250, a["within_null"]["value"]), xytext=(3, -10), textcoords="offset points", ha="left", color="#666666", fontsize=7.5, fontweight="bold")
    ax.set(xlabel="distance d to a main crest line (m)", ylabel="share of length within d", xlim=(100, 1000), ylim=(0, 1))
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
    ax.legend(frameon=False, loc="lower right", fontsize=7, handlelength=1.6)


def panel_memory(ax, mem, mem_open):
    u = np.array(mem["u_m"]) / 1e3
    curve(ax, u, mem["paths"], C_CREST, "crest paths")
    curve(ax, u, mem["route"], C_ROUTE, "all routes")
    curve(ax, u, mem_open["route"], C_OPEN, "open routes", ls="--")
    offsets = {  # (dx, dy) in points of the value labels at 3 and 10 km: paths, open, all
        3.0: {"paths": (3, 6), "open": (7, -1), "all": (4, -12)},
        10.0: {"paths": (5, -11), "open": (3, 6), "all": (4, -12)}}
    for key, a in mem["at"].items():
        x = float(key) / 1e3
        o = mem_open["at"][key]["route"]["value"]
        pts = {"paths": (a["paths"]["value"], C_CREST), "open": (o, C_OPEN), "all": (a["route"]["value"], C_ROUTE)}
        for name, (v, col) in pts.items():
            ax.plot([x], [v], "o", color=col, ms=3.2, zorder=3)
            if x in offsets:
                ax.annotate(f"{v:.2f}", (x, v), xytext=offsets[x][name], textcoords="offset points", fontsize=7, color=col, bbox=BOX)
    ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
    ax.set(xlabel="distance along the line u (km)", ylabel="C(u)", xlim=(0, u[-1]), ylim=(-0.05, 1.0))
    ax.legend(frameon=False, loc="upper right", fontsize=7, handlelength=1.8)


def main():
    fs.apply(8)
    J = json.loads(JSON.read_text())
    d, _, _ = rcr.load_cache()
    win = pick_window(d)
    routes = rebuild_routes(pick_routes(d, win), win, N_ROUTES)
    fig = plt.figure(figsize=(fs.TEXT_WIDTH_IN, 3.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1], hspace=0.6, wspace=0.34)
    a = fig.add_subplot(gs[:, 0])
    panel_map(a, win, routes, J["share"]["all"])
    b, c = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    panel_share(b, J["share"]["all"])
    panel_memory(c, J["memory"]["all"], J["memory"]["open"])
    for ax, s in ((a, "a"), (b, "b"), (c, "c")):
        fs.letter(ax, s, x=-0.02 if s == "a" else -0.2, y=1.02)
    for ext in ("pdf", "png"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=220)
    plt.close(fig)
    print(f"{OUT} (window {[round(v / 1e3) for v in win]} km, {len(routes)} routes: {[r[2] for r in routes]})", flush=True)


if __name__ == "__main__":
    main()
