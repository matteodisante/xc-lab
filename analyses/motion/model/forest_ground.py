"""Forest plot of the model against the data (phase C ground model and phase B air-frame model): per observable and terrain the difference model - data (points, alpha*, C) or the log-ratio
(rates, lags, lengths), with the model band (30 input draws, centred on the model value) and the data band as a grey strip around zero. Input, consistency and test groups on separate rows.

    common/memguard.sh 1 python -m analyses.motion.model.forest_ground
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyses.motion.model import report_ground as rg

OUT = rg.OUT


def load():
    p = OUT / "targets_ground.json"
    return json.loads(p.read_text() if p.exists() else (rg.SHARED / "targets_ground.json").read_text())


def panel(ax, rows_by_run, names, kind):
    ys, labels = [], []
    y = 0
    for n in names:
        for run, color, off in (("g4", "#1f5fa8", -0.15), ("M5", "#d9822b", 0.15)):
            r = rows_by_run.get(run, {}).get(n)
            if r is None or r["kind"] != kind or r["measure"] is None:
                continue
            ax.plot(r["measure"], y + off, "o" if run == "g4" else "D", color=color, ms=4, mfc=color if run == "g4" else "none", zorder=3)
            mb = r["measure_model_band"]
            if mb and None not in mb:
                ax.plot(mb, [y + off] * 2, "-", color=color, lw=2, alpha=0.7, zorder=2)
            if run == "g4" and r["data_band"]:
                v = r["data"]
                lo, hi = (rg.measure(n[:-2], b, v) for b in r["data_band"])
                if lo is not None and hi is not None:
                    ax.fill_betweenx([y - 0.4, y + 0.4], min(lo, hi), max(lo, hi), color="0.85", zorder=1)
        if any(r.get(n) and r[n]["kind"] == kind for r in rows_by_run.values()):
            ys.append(y)
            labels.append(n)
            y += 1
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel({"diff": "model - data (alpha*, C: plain; points: shares, p_0)", "points": "model - data (points)", "logratio": "ln(model / data)"}[kind], fontsize=8)


def main():
    res = load()
    rows_by_run = {k: v["rows"] for k, v in res["runs"].items() if k in ("g4", "M5")}
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), squeeze=False)
    for i, (g, prefixes) in enumerate(rg.GROUPS.items()):
        names = [p + c for p in prefixes for c in rg.TERR]
        for j, kind in enumerate(("diff", "points", "logratio")):
            panel(axes[i, j], rows_by_run, names, kind)
            axes[i, j].set_title(f"{g}: {kind}", fontsize=9)
            if not axes[i, j].get_yticks().size:
                axes[i, j].axis("off")
    fig.suptitle("Ground model (blue, dots) and air-frame model of phase B (orange, diamonds) against the data; bars: 95% of the input draws, centred on the model value; grey: data band", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "forest_ground.png", dpi=150)
    fig.savefig(rg.SHARED / "forest_ground.png", dpi=150)
    print(OUT / "forest_ground.png")


if __name__ == "__main__":
    main()
