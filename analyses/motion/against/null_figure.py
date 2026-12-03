"""The slide figure of the test "do the flights follow the crests?": a route and its null route, each on the relief of its own window with the
crest paths of the range and, every KM_M of route, the distance d to the nearest crest point (story/figures/against_null_slide.pdf).

    common/memguard.sh 3 uv run python -m analyses.motion.against.null_figure

The example is typical, not picked by eye. Route: the first piece, going through the chunks of the route cache in a random order (EXAMPLE_SEED),
that is in the Alps, is LENGTH_KM long, has an extent of at least SPREAD_MIN of its length and a median |d| within TOL of the median of all the routes (`apDistMedianReal`, story/generated/
against_pairing_macros.tex). Null route: the first of the null placements of that route (pairing.null_route on the Alps mask, seeded with
EXAMPLE_SEED) whose median |d| is within TOL of the median of all the null routes (`apDistMedianNull`) and whose window is mostly on the DEM.
"""

import re
import resource
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyses.motion import figstyle as fs
from analyses.motion.against import pairing, route_cache
from analyses.motion.against.crest_set import STEP_M, Crests
from analyses.motion.against.pairing_figures import ROUTE, STORY
from analyses.motion.crests import dem_resolution
from analyses.motion.decomposition import selection

REGION = "alps"
LENGTH_KM = (30.0, 60.0)  # km; why: the lengths the slide shows, a route long enough to cross several crests and short enough to be read
TOL = 0.03  # why: a median |d| within 3% of the median of all the routes (the macros are rounded to 1 m, a band of 1%)
EXAMPLE_SEED = 20261203
MAX_NULLS = 2000  # why: a place whose median |d| is typical is found in a few tens of draws; a cap so that a failure stops
KM_M = 1000.0  # m; why: the distance d is drawn every km, the cells of the mask
SPREAD_MIN = 0.4  # why: the extent of the route is at least 0.4 of its length, so that it is not a tangle in one spot and its distances can be read
NULL = fs.KIND_COLOR["model"]  # why: the grey of the pairing figure is lost on the hillshade
DIST = fs.KIND_COLOR["random"]  # why: the distances stand out from the route, the crests and the relief
CREST = "0.1"  # why: dark, apart from the route and the distances
MARGIN_M = 1500.0  # m; why: the route does not touch the border of the window
MIN_DEM = 0.9  # why: a null window that is mostly outside the DEM shows no relief
CELL_M = 25.0  # m; why: the cell of crest_figures.zoom_figure
BAR_M = 5000.0  # m; why: the scale bar of crest_figures.zoom_figure
SIZE = (6.6, 3.0)  # inches; why: full width of a 16:9 frame, about 60 mm tall
MACROS = STORY / "generated" / "against_pairing_macros.tex"


def macro(name):
    """The value (m) of the macro \\<name> of the pairing macros."""
    return float(re.search(r"\\newcommand\{\\" + name + r"\}\{([\d.]+)\}", MACROS.read_text()).group(1))


def window(*routes):
    """The square box (x0, y0, x1, y1) around each of `routes`, all with the same side: the largest extent plus MARGIN_M on each side."""
    side = max(np.ptp(r, axis=0).max() for r in routes) + 2 * MARGIN_M
    return [tuple(np.r_[c - side / 2, c + side / 2]) for c in (np.mean([r.min(0), r.max(0)], axis=0) for r in routes)]


def median_d(crests, route):
    return float(np.median(np.abs(pairing.pair(crests, route)[0])))


def find_route(crests, target):
    """(flight_id, piece, route) of the first piece of the example, or None."""
    files = sorted(f for f in route_cache.CACHE.joinpath(route_cache.NAME).glob("chunk_*.npz") if not f.name.startswith("._"))
    for k in np.random.default_rng(EXAMPLE_SEED).permutation(len(files)):
        m, xy, off = route_cache.read(files[k])
        for p in np.flatnonzero((m["range"] == REGION) & (m["L"] >= LENGTH_KM[0] * 1e3) & (m["L"] <= LENGTH_KM[1] * 1e3)):
            route = xy[off[p]:off[p + 1]]
            if np.ptp(route, axis=0).max() < SPREAD_MIN * m["L"][p]:
                continue
            if abs(median_d(crests, route) / target - 1) <= TOL:
                return int(m["flight_id"][p]), int(m["piece"][p]), route
    return None


def find_null(crests, mask, route, target):
    """The first null placement of `route` with a median |d| near `target` and a window mostly on the DEM, with its median |d|."""
    rng = np.random.default_rng(EXAMPLE_SEED)
    for _ in range(MAX_NULLS):
        null = pairing.null_route(route, mask, rng)
        if null is None or abs(median_d(crests, null) / target - 1) > TOL:
            continue
        z, _ = dem_resolution.read_dem(CELL_M, window(null)[0])
        if np.isfinite(z).mean() >= MIN_DEM:
            return null, median_d(crests, null)
    raise RuntimeError("no null placement with a typical median |d|")


def draw(ax, crests, route, box, color):
    """The map of one panel: hillshade, crest paths, route and the distance d every KM_M to the nearest crest point."""
    x0, y0, x1, y1 = box
    z, org = dem_resolution.read_dem(CELL_M, box)
    h = dem_resolution.hillshade(z, CELL_M)
    ax.imshow(h, cmap="gray", vmin=0, vmax=1.2, alpha=0.55, interpolation="bilinear",
              extent=((org[0] - CELL_M / 2) / 1000, (org[0] + CELL_M * z.shape[1] - CELL_M / 2) / 1000,
                      (org[1] - CELL_M * z.shape[0] + CELL_M / 2) / 1000, (org[1] + CELL_M / 2) / 1000))
    near = dem_resolution.inside(crests.xy, box)
    for i in np.unique(crests.path[near]):
        p = crests.xy[crests.off[i]:crests.off[i + 1]].copy()
        p[~dem_resolution.inside(p, box)] = np.nan
        ax.plot(*(p / 1000).T, color=CREST, lw=0.5, solid_capstyle="round")
    stops = route[::round(KM_M / STEP_M)]
    nearest = crests.xy[crests.tree.query(stops)[1]]
    ax.plot(*(route / 1000).T, color=color, lw=1.6, solid_capstyle="round")
    for a, b in zip(stops, nearest):
        ax.plot(*(np.array([a, b]) / 1000).T, color=DIST, lw=1.1)
    s = (x1 - x0) / 1000
    ax.plot([x0 / 1000, x0 / 1000 + BAR_M / 1000], [y0 / 1000 - 0.03 * s] * 2, color="black", lw=1.5, solid_capstyle="butt", clip_on=False)
    ax.text(x0 / 1000 + BAR_M / 1000 + 0.012 * s, y0 / 1000 - 0.03 * s, "5 km", ha="left", va="center")
    ax.set(xlim=(x0 / 1000, x1 / 1000), ylim=(y0 / 1000, y1 / 1000), aspect="equal", xticks=[], yticks=[])
    ax.spines[:].set_visible(False)


def main():
    fs.apply()
    real_target, null_target = macro("apDistMedianReal"), macro("apDistMedianNull")
    crests = Crests(REGION)
    mask = pairing.Mask(*selection.load_masks()[REGION])
    found = find_route(crests, real_target)
    if found is None:
        raise RuntimeError("no route with a typical median |d|")
    flight_id, piece, route = found
    null, null_median = find_null(crests, mask, route, null_target)
    boxes = window(route, null)
    fig, axes = plt.subplots(1, 2, figsize=SIZE, gridspec_kw=dict(wspace=0.08))
    draw(axes[0], crests, route, boxes[0], ROUTE)
    draw(axes[1], crests, null, boxes[1], NULL)
    axes[0].set_title("route", loc="left", x=0.05)
    axes[1].set_title("null route: same shape, turned and moved", loc="left", x=0.05)
    fs.letter(axes[0], "a", x=-0.02)
    fs.letter(axes[1], "b", x=-0.02)
    path = STORY / "figures" / "against_null_slide.pdf"
    fig.savefig(path)
    fig.savefig(Path("/private/tmp/claude-501/-Users-matteodisante-local-master-thesis-xc-dynamics/ce5cfd8c-c58f-4386-9b10-b57d7fe059e3/scratchpad/against_null_slide.png"), dpi=150)
    plt.close(fig)
    print(f"flight {flight_id}, piece {piece}, length {len(route) * STEP_M / 1000:.1f} km, median |d| route {median_d(crests, route):.0f} m "
          f"(all routes {real_target:.0f}), null {null_median:.0f} m (all nulls {null_target:.0f}); window {(boxes[0][2] - boxes[0][0]) / 1000:.1f} km")
    print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
