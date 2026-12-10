"""turnback_gallery_v2 (pdf + png in paper/out/freeze/figures): real routes per terrain (LL, LM, HM) x opening class (open rho > 0.8, between, returned rho < 0.2).

rho and the class are those of departure_3km.parquet (landing distance / max distance from take-off, the flight classified from its departure: first exit beyond 3 km);
only flights with a departure enter. Pick: route length 40-120 km, at least one turn-back; in each terrain x class cell the flights whose turn-back count is nearest to the
median of the cell (the nearest counts are added until three flights are available), one flight drawn with a fixed seed. Markers: triangle take-off, diamond departure
(the track before it is grey dashed), circles turn-backs as detour (violet) or return (red), same drawing as relief80_figures.fig_gallery.

    MEMGUARD_OFF=1 uv run python -m analyses.motion.paper.gallery_rho
"""

import json

import matplotlib
import numpy as np
import pandas as pd

from analyses.motion import figstyle
from analyses.motion import freeze as fz
from analyses.motion.paper import departure as dp
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import relief80_figures as rf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import populations as pop  # noqa: E402

SEED = 20261209
OUT = rc.PAPER / "out" / "freeze" / "figures"
TERR = (("lowland", "LL"), ("low mountains", "LM"), ("high mountains", "HM"))
CLASSES = ("open", "between", "returned")
CLASS_TXT = {"open": r"open ($\rho>0.8$)", "between": r"between", "returned": r"returned ($\rho<0.2$)"}
LMIN, LMAX = 40e3, 120e3


def pick(fl, n=1, seed=SEED):
    """{(terrain, class): (median n_tb, row indices of fl)}: see the module docstring."""
    rng = np.random.default_rng(seed)
    out = {}
    for t, _ in TERR:
        for c in CLASSES:
            m = (fl["profile_80"] == t) & (fl["opening_class"] == c) & fl["s_dep"].notna() & (fl["L_c"] >= LMIN) & (fl["L_c"] <= LMAX) & (fl["n_tb"] > 0)
            d = fl[m]
            med = float(np.median(d["n_tb"]))
            order = sorted(d["n_tb"].unique(), key=lambda k: (abs(k - med), k))
            pool = []
            for k in order:
                pool += list(d.index[d["n_tb"] == k])
                if len(pool) >= max(n, 3):
                    break
            out[(t, c)] = (med, rng.choice(pool, n, replace=False))
    return out


def main():
    """turnback_gallery_v2 (3 terrains x 3 classes) and turnback_gallery_v2_slide (open routes of LL and HM, three each, for the meeting slide)."""
    fl = rc.load_flights(with_profile90=False)
    dep = pd.read_parquet(dp.TABLE, columns=["flight_id", "s_dep", "rho", "opening_class"])
    assert (dep["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    fl = pd.concat([fl, dep[["s_dep", "rho", "opening_class"]]], axis=1)
    picks = pick(fl)
    ev = pd.read_parquet(rc.CACHE / "outcomes.parquet")
    files = rc.chunk_files()
    base, o = {}, 0
    for f in files:
        base[f] = o
        o += len(np.load(f)["i"])
    starts = np.array(list(base.values()))
    terrain = pop.load_map()
    cmap_cols = {0: "#ffffff", 1: "#f4f1ea", 2: "#e6dfcf", 3: "#d2c6aa", 4: "#b5a583", 5: "#ffffff"}
    figstyle.apply()
    fig, ax = plt.subplots(3, 3, figsize=(7.4, 7.6))

    slide_mode, slide_title = False, ""

    def draw_cell(a, i, med):
        f = files[np.searchsorted(starts, i, side="right") - 1]
        z = np.load(f)
        row = i - base[f]
        oc = np.r_[0, np.cumsum(z["n_coarse"])]
        a_, b_ = oc[row], oc[row + 1]
        lx, ly, cs = z["lx"][a_:b_], z["ly"][a_:b_], z["cs"][a_:b_].astype(float)
        sdep = float(fl["s_dep"].iat[i])
        e = ev[ev["flight"] == i].sort_values("s")
        pad = 6000.0
        x0, x1, y0, y1 = lx.min() - pad, lx.max() + pad, ly.min() - pad, ly.max() + pad
        half = max(x1 - x0, y1 - y0) / 2
        xc, yc = (x0 + x1) / 2, (y0 + y1) / 2
        j0, j1 = int((xc - half - terrain["x0"]) / terrain["cell"]), int((xc + half - terrain["x0"]) / terrain["cell"])
        i0, i1 = int((terrain["y0"] - (yc + half)) / terrain["cell"]), int((terrain["y0"] - (yc - half)) / terrain["cell"])
        cls = np.where(terrain["valid"], terrain["cls"], 5)[max(i0, 0):i1, max(j0, 0):j1]
        rgb = np.zeros(cls.shape + (3,))
        for k, hexc in cmap_cols.items():
            rgb[cls == k] = matplotlib.colors.to_rgb(hexc)
        a.imshow(rgb, extent=[terrain["x0"] + max(j0, 0) * terrain["cell"], terrain["x0"] + j1 * terrain["cell"], terrain["y0"] - i1 * terrain["cell"],
                              terrain["y0"] - max(i0, 0) * terrain["cell"]], interpolation="nearest")
        px_d, py_d = np.interp(sdep, cs, lx), np.interp(sdep, cs, ly)
        pre = cs <= sdep
        a.plot(np.r_[lx[pre], px_d], np.r_[ly[pre], py_d], "--", color="0.55", lw=0.9)
        post = cs >= sdep
        a.plot(np.r_[px_d, lx[post]], np.r_[py_d, ly[post]], "-", color=rf.INK, lw=0.9)
        for _, tb in e.iterrows():
            px, py = np.interp(tb["s"], cs, lx), np.interp(tb["s"], cs, ly)
            oc_ = "resume" if tb["resume"] else "return" if tb["return"] else "other"
            a.plot(px, py, "o", ms=5, color=rf.OUTC[oc_], mec=rf.INK, mew=0.5, zorder=5)
        a.plot(px_d, py_d, "D", ms=4.5, color="#ffd23f", mec=rf.INK, mew=0.7, zorder=6)
        a.plot(lx[0], ly[0], "^", ms=6, color="white", mec=rf.INK, mew=0.8, zorder=7)
        far = int(np.argmax(np.hypot(lx - lx[0], ly - ly[0])))
        a.plot(lx[far], ly[far], "x", ms=6, color=rf.INK, mew=1.2, zorder=7)
        a.plot(lx[-1], ly[-1], "s", ms=5, color=rf.INK, mec=rf.INK, zorder=7)
        a.set_xlim(xc - half, xc + half)
        a.set_ylim(yc - half, yc + half)
        a.set_aspect("equal")
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(True)
            s.set_linewidth(0.4)
        sb = 10000.0 if half > 15000 else 5000.0
        a.plot([xc - half + 0.06 * 2 * half, xc - half + 0.06 * 2 * half + sb], [yc - half + 0.05 * 2 * half] * 2, color=rf.INK, lw=1.6)
        fid = int(fl["flight_id"].iat[i])
        rho = float(fl["rho"].iat[i])
        if slide_mode:  # the beamer slide: large text, no flight id
            a.text(xc - half + 0.06 * 2 * half, yc - half + 0.075 * 2 * half, f"{sb / 1e3:.0f} km", fontsize=11)
            a.set_title(f"{slide_title}\n{len(e)} turn-back{'s' if len(e) != 1 else ''}, {cs[-1] / 1e3:.0f} km", fontsize=11, pad=3)
        else:
            a.text(xc - half + 0.06 * 2 * half, yc - half + 0.065 * 2 * half, f"{sb / 1e3:.0f} km", fontsize=5.5)
            a.set_title(rf"{fid}: $\rho$={rho:.2f}, {len(e)} turn-back{'s' if len(e) != 1 else ''}, {cs[-1] / 1e3:.0f} km", fontsize=5.5)
        return {"flight_id": fid, "rho": rho, "n_turnbacks": int(len(e)), "length_km": float(cs[-1] / 1e3), "median_turnbacks_of_cell": med,
                                 "s_dep_km": sdep / 1e3, "type": str(fl["type"].iat[i])}

    info = {}
    for r, (t, short) in enumerate(TERR):
        for c, cl in enumerate(CLASSES):
            med, (i,) = picks[(t, cl)]
            info[f"{short}/{cl}"] = draw_cell(ax[r, c], i, med)
            if r == 0:
                ax[r, c].annotate(CLASS_TXT[cl], (0.5, 1.2), xycoords="axes fraction", ha="center", fontsize=7)
        ax[r, 0].set_ylabel(short, fontsize=7)
    handles = [plt.Line2D([], [], marker="o", ls="", color=rf.OUTC["resume"], mec=rf.INK, label="detour"), plt.Line2D([], [], marker="o", ls="", color=rf.OUTC["return"], mec=rf.INK, label="return"), plt.Line2D([], [], marker="o", ls="", color=rf.OUTC["other"], mec=rf.INK, label="other turn-back"),
               plt.Line2D([], [], marker="^", ls="", color="white", mec=rf.INK, label="take-off"), plt.Line2D([], [], marker="D", ls="", color="#ffd23f", mec=rf.INK, label="departure"),
               plt.Line2D([], [], marker="x", ls="", color=rf.INK, mew=1.2, label="farthest point"), plt.Line2D([], [], marker="s", ls="", color=rf.INK, label="landing"),
               plt.Line2D([], [], ls="--", color="0.55", label="before departure")]
    fig.legend(handles=handles, loc="lower center", ncol=8, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "turnback_gallery_v2.pdf")
    fig.savefig(OUT / "turnback_gallery_v2.png", dpi=170)
    plt.close(fig)
    # the slide: one open route per terrain (one row of three), drawn at the final size of a beamer 16:9 frame with 11 pt text and a large legend
    slide_mode = True
    fig, ax = plt.subplots(1, 3, figsize=(5.9, 3.1))
    for c, (t, short) in enumerate(TERR):
        med, (i,) = picks[(t, "open")]
        slide_title = {"lowland": "lowland", "low mountains": "low mountains", "high mountains": "high mountains"}[t]
        draw_cell(ax[c], i, med)
    big = [plt.Line2D([], [], marker="o", ls="", color=rf.OUTC["resume"], mec=rf.INK, ms=8, label="detour"), plt.Line2D([], [], marker="o", ls="", color=rf.OUTC["return"], mec=rf.INK, ms=8, label="return"),
           plt.Line2D([], [], marker="o", ls="", color=rf.OUTC["other"], mec=rf.INK, ms=8, label="other turn-back"), plt.Line2D([], [], marker="D", ls="", color="#ffd23f", mec=rf.INK, ms=7, label="departure"),
           plt.Line2D([], [], marker="^", ls="", color="white", mec=rf.INK, ms=8, label="take-off"), plt.Line2D([], [], marker="s", ls="", color=rf.INK, ms=7, label="landing"), plt.Line2D([], [], marker="x", ls="", color=rf.INK, mew=1.2, ms=8, label="farthest point")]
    fig.legend(handles=big, loc="lower center", ncol=4, frameon=False, fontsize=11, handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=0.5)
    fig.savefig(OUT / "turnback_gallery_v2_slide.pdf")
    plt.close(fig)
    fz.stamp(info, "relief80, routes after the departure cut (dep3km): the turn-back gallery", bootstrap="none (real routes drawn)")
    json.dump(info, open(OUT.parent / "gallery_v2.json", "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
