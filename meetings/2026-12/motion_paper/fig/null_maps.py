"""Deck version of the route / null-route maps of the crest test (fig/null_maps_slide.pdf).

Same example as analyses/motion/against/null_figure.py (a typical Alps route and a typical null placement, chosen by seed), drawn for the slide:
a zoom on a typical ZOOM_KM stretch (thumbnail of the whole route in the corner), lighter relief. The share printed in each title is the value the cumulative curve reads at d = D_MARK. Colours match crests_share() in slide_figures.py (route orange, null blue).

    common/memguard.sh 3 uv run python meetings/2026-12/motion_paper/fig/null_maps.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[3]))

from analyses.motion.against import null_figure as nf, pairing  # noqa: E402
from analyses.motion.against.crest_set import STEP_M, Crests  # noqa: E402
from analyses.motion.crests import dem_resolution  # noqa: E402
from analyses.motion.decomposition import selection  # noqa: E402

ROUTE, NULL = "#E69F00", "#0072B2"  # why: the two curves of crests_share_slide
CREST, DIST = "0.15", "#C0392B"  # why: dark crests; red distance segments apart from both routes
D_MARK = 250.0  # m; why: the dotted line of crests_share_slide
SIZE = 12


ZOOM_KM = 8.0  # km of arc shown in the zoom; why: short enough that distances of a few hundred metres are visible
STOP_M = 400.0  # m; why: one distance segment every 400 m of route: d readable along the zoom without a fan of lines
SPREAD = 0.6  # why: the zoomed stretch spans at least 0.6 of its arc, so that it reads as a path and not a knot


def shares(crests, route):
    return np.abs(pairing.pair(crests, route)[0]) <= D_MARK


def stretch(route, w_route, w_null):
    """Indices (i0, i1) of the ZOOM_KM stretch whose share within D_MARK is closest to the whole-route share, for the route and its null together
    (the same stretch of the same shape in both panels, typical in both: not picked by eye)."""
    n = round(ZOOM_KM * 1e3 / STEP_M)
    best, arg = np.inf, 0
    for i0 in range(0, len(w_route) - n, 20):
        if np.ptp(route[i0:i0 + n], axis=0).max() < SPREAD * ZOOM_KM * 1e3:
            continue
        dev = max(abs(w_route[i0:i0 + n].mean() - w_route.mean()), abs(w_null[i0:i0 + n].mean() - w_null.mean()))  # both typical, the worse one counts
        if dev < best:
            best, arg = dev, i0
    return arg, arg + n


def square(pts, side):
    c = (pts.min(0) + pts.max(0)) / 2
    return tuple(np.r_[c - side / 2, c + side / 2])


def draw(ax, crests, route, close, box, color, i0, i1):
    x0, y0, x1, y1 = box
    z, org = dem_resolution.read_dem(nf.CELL_M, box)
    h = dem_resolution.hillshade(z, nf.CELL_M)
    c = nf.CELL_M
    ax.imshow(h, cmap="gray", vmin=-0.3, vmax=1.3, alpha=0.35, interpolation="bilinear",
              extent=((org[0] - c / 2) / 1e3, (org[0] + c * z.shape[1] - c / 2) / 1e3, (org[1] - c * z.shape[0] + c / 2) / 1e3, (org[1] + c / 2) / 1e3))
    near = dem_resolution.inside(crests.xy, box)
    for i in np.unique(crests.path[near]):
        p = crests.xy[crests.off[i]:crests.off[i + 1]].copy()
        ax.plot(*(p / 1e3).T, color=CREST, lw=1.3, solid_capstyle="round")
    ax.plot(*(route / 1e3).T, color=color, lw=2.4, solid_capstyle="round")
    stops = route[i0:i1:round(STOP_M / STEP_M)]
    nearest = crests.xy[crests.tree.query(stops)[1]]
    for a, b in zip(stops, nearest):
        ax.plot(*(np.array([a, b]) / 1e3).T, color=DIST, lw=1.5, zorder=5)
        ax.plot(*(b / 1e3), "o", color=DIST, ms=2.5, zorder=5)
    s = (x1 - x0) / 1e3
    ax.plot([x0 / 1e3 + 0.05 * s, x0 / 1e3 + 0.05 * s + 1], [y0 / 1e3 + 0.05 * s] * 2, color="black", lw=2.5, solid_capstyle="butt", zorder=6)
    ax.text(x0 / 1e3 + 0.05 * s + 0.5, y0 / 1e3 + 0.08 * s, "1 km", ha="center", va="bottom", fontsize=SIZE - 2, zorder=6, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    ax.set(xlim=(x0 / 1e3, x1 / 1e3), ylim=(y0 / 1e3, y1 / 1e3), aspect="equal", xticks=[], yticks=[])
    for sp in ax.spines.values():
        sp.set_color("0.6")
    # thumbnail: the whole route, north up, with the zoom box (the rotation of the null reads by comparing the two thumbnails)
    ins = ax.inset_axes([0.0, 0.72, 0.28, 0.28])
    ins.plot(*(route / 1e3).T, color=color, lw=1.0)
    ins.add_patch(plt.Rectangle((x0 / 1e3, y0 / 1e3), s, s, fill=False, ec="black", lw=0.8))
    ins.set(aspect="equal", xticks=[], yticks=[], facecolor="white")
    ins.margins(0.08)
    for sp in ins.spines.values():
        sp.set_color("0.4")


def main():
    plt.rcParams.update({"font.size": SIZE, "font.family": "sans-serif"})
    crests = Crests(nf.REGION)
    mask = pairing.Mask(*selection.load_masks()[nf.REGION])
    _, _, route = nf.find_route(crests, nf.macro("apDistMedianReal"))
    null, _ = nf.find_null(crests, mask, route, nf.macro("apDistMedianNull"))
    w_route, w_null = shares(crests, route), shares(crests, null)
    i0, i1 = stretch(route, w_route, w_null)
    side = max(np.ptp(r[i0:i1], axis=0).max() for r in (route, null)) + 1500.0
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.9), gridspec_kw=dict(wspace=0.06))
    draw(axes[0], crests, route, w_route, square(route[i0:i1], side), ROUTE, i0, i1)
    draw(axes[1], crests, null, w_null, square(null[i0:i1], side), NULL, i0, i1)
    axes[0].set_title(f"(a) a real route\n{w_route.mean():.0%} within 250 m", loc="left", color=ROUTE, fontweight="bold")
    axes[1].set_title(f"(b) its null: turned, moved\n{w_null.mean():.0%} within 250 m", loc="left", color=NULL, fontweight="bold")
    from matplotlib.legend_handler import HandlerTuple
    two = lambda lw: (plt.Line2D([], [], color=ROUTE, lw=lw), plt.Line2D([], [], color=NULL, lw=lw))
    h = [two(2.4), plt.Line2D([], [], color=CREST, lw=1.3), plt.Line2D([], [], color=DIST, lw=1.5, marker="o", ms=2.5)]
    fig.legend(h, ["route", "crest lines", "distance d to the nearest crest"],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, loc="lower center", ncol=3, frameon=False, fontsize=SIZE - 2,
               handlelength=2.4, columnspacing=1.2, bbox_to_anchor=(0.5, -0.05))
    fig.savefig(HERE / "null_maps_slide.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"share within {D_MARK:.0f} m: route {w_route.mean():.3f}, null {w_null.mean():.3f}; zoom stretch {i0}-{i1}: "
          f"route {w_route[i0:i1].mean():.3f}, null {w_null[i0:i1].mean():.3f}; side {side / 1e3:.1f} km")


if __name__ == "__main__":
    main()
