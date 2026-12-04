"""out/network.pdf from out/network.json (aggregate_network.py): (a) the survival of the follows, routes against null routes, both delta;
(b) C(u) of the routes, of the crest network, of the straightest-continuation walks and, for reference, of the crest paths; (c) the share of the
bend explained by the three crest curves.

    uv run python -m analyses.motion.against.network_figure [--json PATH] [--out PATH]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

from analyses.motion import figstyle as fs
from analyses.motion.decomposition.figures import at_guide, curve

OUT = Path(__file__).parent / "out"
ROUTE, NULL = "#E69F00", "#7A7A7A"
NET, WALK, PATHS = "#0072B2", "#009E73", "#000000"


def figure(r, path):
    fs.apply()
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.5), gridspec_kw=dict(wspace=0.45))
    a, b, c = axes
    F = r["follows"]["follow"]
    for delta, ls in zip(F, ("-", ":")):
        x = np.array(F[delta]["paired"]["edges"])
        curve(a, x, F[delta]["paired"]["survival"], ROUTE, rf"routes, $\delta$ = {delta} m", ls=ls)
        curve(a, x, F[delta]["null"]["survival"], NULL, rf"null routes, $\delta$ = {delta} m", ls=ls)
    a.set(xscale="log", yscale="log", xlabel=r"follow $\ell$ (m)", title=r"share of follows $>\ell$", xlim=(100, 1e5), ylim=(1e-3, 1))
    a.legend(frameon=False, loc="lower left", fontsize=6)
    G = r["geometry"]
    s, u = np.array(G["s_m"]), np.array(G["u_m"])
    at_guide(b, 0.0)
    curve(b, s, G["routes"]["cos"], ROUTE, "routes")
    curve(b, s, G["paths"]["cos"], PATHS, "crest paths", ls="--", shade=0.1)
    curve(b, u, G["net"]["cos"], NET, "crest network")
    curve(b, u, G["walk"]["cos"], WALK, "straightest walks")
    b.set(xscale="log", xlabel=r"$u$ (m)", title=r"$C(u)$", xlim=(100, 4e4), ylim=(-0.2, 1))
    b.legend(frameon=False, loc="lower left", fontsize=6)
    at_guide(c, 1.0)
    curve(c, s, G["paths"]["share"], PATHS, "crest paths", ls="--", shade=0.1)
    curve(c, s, G["net"]["share"], NET, "crest network")
    curve(c, s, G["walk"]["share"], WALK, "straightest walks")
    c.set(xscale="log", xlabel=r"$s$ (m)", title="share explained", xlim=(s[0], s[-1]), ylim=(0, 3.6))
    for ax, letter in zip(axes, "abc"):
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        fs.letter(ax, letter)
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", type=Path, default=OUT / "network.json")
    p.add_argument("--out", type=Path, default=OUT / "network.pdf")
    args = p.parse_args()
    figure(json.loads(args.json.read_text()), args.out)


if __name__ == "__main__":
    main()
