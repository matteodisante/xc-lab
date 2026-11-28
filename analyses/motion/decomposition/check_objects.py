"""Check figure of the objects: three pieces of the sample (a short one, the longest, the one with most breaks) rebuilt
from their tracks. Top: the flight, and the route (route + clock and route are the same curve in space), glides
solid and break chords dashed. Bottom: the clock S(t) with the breaks shaded.

    uv run python -m analyses.motion.decomposition.check_objects      # after run_objects.py --sample
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from analyses.motion import figstyle
from analyses.motion.decomposition import pieces, run_objects, selection
from analyses.motion.decomposition.objects import legs, piece_objects

SAMPLE = run_objects.CACHE / run_objects.NAME / "sample"
OUT = run_objects.LAB / "analyses/motion/decomposition/out/sample/objects_check.png"
SHORT_S = 600  # why: a short piece is one near ten minutes; the shortest pieces are a few glides of seconds


def choose():
    """(flight id, piece index) of the short, the long and the many-breaks piece of the sample."""
    z = [np.load(f) for f in sorted(SAMPLE.glob("chunk_*.npz"))]
    flight, piece, T, breaks = (np.concatenate([a[k] for a in z]) for k in ("flight_id", "piece", "T", "n_breaks"))
    long = int(np.argmax(T))
    many = int(np.argmax(np.where(np.arange(len(T)) == long, -1, breaks)))
    short = int(np.argmin(np.abs(T - SHORT_S) + 1e9 * np.isin(np.arange(len(T)), [long, many])))
    return [(int(flight[i]), int(piece[i])) for i in (short, long, many)]


def rebuild(table, flight_id, piece):
    rows = table[table["flight_id"] == flight_id]
    row = next(rows.itertuples())
    runs = run_objects.read_runs(rows)[flight_id]
    found, *_ = pieces.flight_pieces(selection.TRACKS / row.path, row.sampling_s, row.shift, runs)
    return piece_objects(found[piece]["xy"], found[piece]["glide"]) + (found[piece],)


def main():
    table, _ = selection.candidates()
    figstyle.apply(8)
    fig, axes = plt.subplots(2, 3, figsize=(figstyle.TEXT_WIDTH_IN * 1.5, 5.6), gridspec_kw=dict(height_ratios=[2.2, 1]), layout="constrained")
    for col, (fid, j) in enumerate(choose()):
        objects, info, piece = rebuild(table, fid, j)
        xy, t = (objects["flight"] - objects["flight"][0]) / 1000, np.arange(len(objects["clock"])) / 60
        top, bottom = axes[0, col], axes[1, col]
        top.plot(*xy.T, color=figstyle.GUIDE, lw=0.8, label="flight")
        for a, b, glide in legs(piece["glide"]):
            if glide:
                top.plot(*xy[a:b + 1].T, color=figstyle.KIND_COLOR["dyn"], lw=1.2, label="glide")
            else:
                top.plot(*xy[[a, b]].T, color="#CC3311", lw=1.2, ls="--", label="break chord")
                bottom.axvspan(t[a], t[b], color="#CC3311", alpha=0.15, lw=0)
        bottom.plot(t, objects["clock"] / 1000, color="k", lw=1.0)
        top.xaxis.set_major_locator(MaxNLocator(3))
        top.set(aspect="equal", xlabel="east (km)", ylabel="north (km)" if col == 0 else "",
                title=f"{info['T'] / 60:.0f} min, L = {info['L'] / 1000:.1f} km, {info['n_breaks']} breaks")
        bottom.set(xlabel="t (min)", ylabel="S(t) (km)" if col == 0 else "")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), frameon=False, loc="outside upper center", ncol=3)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print(OUT)


if __name__ == "__main__":
    main()
