"""alpha_terrain_dep, split_terrain_dep and opening_dep (figures/, pdf + png): the figures of the motion paper (figures.py, opening_figure.py, same style) drawn from the
flights cut at departure (out/relief80dep_summary.json, out/relief80dep_opening.json).

    MEMGUARD_OFF=1 [XC_FREEZE=1] uv run python -m analyses.motion.paper.relief80dep_figures
"""

import json

from analyses.motion import figstyle as fs
from analyses.motion import freeze as fz
from analyses.motion.paper import figures, opening_figure

SUMMARY = fz.out("relief80dep_summary.json")
OPENING = fz.out("relief80dep_opening.json")
SUFFIX = "_dep"


def main():
    S = json.loads(SUMMARY.read_text())
    fs.apply()
    save = figures.save
    figures.save = lambda fig, name: save(fig, name + SUFFIX)  # the figure functions call figures.save(fig, "<name>")
    try:
        figures.alpha_terrain(S)
        figures.split_terrain(S)
    finally:
        figures.save = save
    opening_figure.main(OPENING, SUFFIX)
    print("drawn", [f"{n}{SUFFIX}" for n in ("alpha_terrain", "split_terrain", "opening")])


if __name__ == "__main__":
    main()
