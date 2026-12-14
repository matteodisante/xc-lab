"""Slide-size versions of four motion-paper figures, drawn from the frozen JSON (analyses/motion/paper/out/freeze).

Same quantities as the paper; larger type (11 pt at final size) and fewer elements, so each reads at a glance on a
16:9 slide. Colours from common/palette.py.

    common/memguard.sh 1 uv run python meetings/2026-12/motion_paper/fig/slide_figures.py

alpha_terrain.pdf  alpha*(tau) of all flights per terrain, 95% bands
alpha_class.pdf    alpha*(tau) of open (solid) and returned (dashed) flights per terrain, 95% bands
same_pilots.pdf    open-flight turn-back rate ratio B/A for the same pilots and for all pilots, three terrain pairs
retrace.pdf        retrace index of returning turn-backs (1 km tolerance), data against detector null
thermals.pdf       share of return climbs within 500 m of a climb of a set (a: own outward climbs, corridor null, rotation null; b: same day, same day shifted, other days)
rho_hist.pdf       histogram of the opening rho per terrain
c_route.pdf        heading memory C(u) of the route, open (solid) and returned (dashed) flights per terrain
memory_fits.pdf    C(u) of open routes with the power-law (log-log) and exponential (semilog-y) fits of relief80dep_endless.json
wind_share.pdf     day's wind per terrain and share of flights that come home per wind class (relief80_wind_share.json)
memory_wind.pdf    C(30 km) of open flights of 40-80 km per wind class, ground and air (relief80_wind_air.json)
wind.pdf           open flights of 40-80 km: turn-backs per 100 km by the day's wind, over the ground and through the air
split.pdf          terms of -ln alpha* per terrain (route, clock, breaks; factorization error dashed), drawn at 14 pt
crests.pdf         crest lines: share of route length near a crest against the null; C(u) of routes and crest paths (two panels, 14 pt)
legs_air_ground.pdf  survival of the legs, air against ground, lowland and high mountains (two panels, 14 pt)
regime.pdf         regime map: alpha*(tau) by terrain and opening class with the crossover scales (as paper/regime_map.py)
(every file is written as <name>_slide.pdf)
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from common import palette  # noqa: E402

FREEZE = ROOT / "analyses/motion/paper/out/freeze"
T = palette.TERRAIN
TERR = [("lowland", T["lowland"], "lowland"), ("low mountains", T["low"], "low mountains"), ("high mountains", T["high"], "high mountains")]
NULL = "#8a8a8a"
SIZE = 11


def style():
    plt.rcParams.update({"font.size": SIZE, "axes.labelsize": SIZE, "xtick.labelsize": SIZE - 1, "ytick.labelsize": SIZE - 1,
                         "legend.fontsize": SIZE - 1, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.7, "savefig.bbox": "tight", "mathtext.default": "regular", "pdf.fonttype": 42})


def load(name):
    return json.loads((FREEZE / name).read_text())


def alpha_terrain():
    """alpha*(tau) of all flights per terrain (as paper/figures.alpha_terrain, from relief80dep_summary.json)."""
    S = load("relief80dep_summary.json")["terrains"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for (t, c, lab), short in zip(TERR, ("lowland", "low", "high")):
        a = S[short]["alpha"]
        s = a["series"]["flight"]
        lags = np.array(a["lags"], float)
        v = np.array([np.nan if x is None else x for x in s["value"]], float)
        lo = np.array([np.nan if x is None else x for x in s["band"][0]], float)
        hi = np.array([np.nan if x is None else x for x in s["band"][1]], float)
        ax.fill_between(lags, lo, hi, color=c, alpha=0.25, lw=0)
        ax.plot(lags, v, color=c, lw=2.4, label=f"{lab} ({S[short]['counts']['flights']:,})")
    ax.axhline(1, color="#52514e", lw=0.7, ls=":")
    ax.axhline(0.5, color="#52514e", lw=0.9, ls=":")
    ax.text(12, 0.53, "diffusion", color="#52514e", fontsize=SIZE - 1)
    ax.text(12, 1.02, "ballistic", color="#52514e", fontsize=SIZE - 1)
    ax.axvline(3600, color="#b8b8b8", lw=0.7, ls=":")
    ax.text(3600 * 1.08, -0.55, "1 h", color="#777777", fontsize=SIZE - 1)
    ax.set(xscale="log", xlabel=r"lag $\tau$ (s)", ylabel=r"$\alpha^*(\tau)$", ylim=(-0.6, 1.1), xlim=(10, 3e4))
    ax.legend(frameon=False, loc="lower left", title="flights", title_fontsize=SIZE - 1, alignment="left")
    fig.savefig(HERE / "alpha_terrain_slide.pdf")
    plt.close(fig)


def alpha_class():
    d = load("relief80dep_opening.json")["alpha"]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for t, c, lab in TERR:
        for cls, ls in (("open", "-"), ("returned", "--")):
            a = d[f"{t}/{cls}"]
            lags = np.array(a["lags"], float)
            n = np.array(a["flights_at_lag"])
            s = a["alpha_series"]["flight"]
            v = np.array([np.nan if x is None else x for x in s["value"]], float)
            lo = np.array([np.nan if x is None else x for x in s["band"][0]], float)
            hi = np.array([np.nan if x is None else x for x in s["band"][1]], float)
            ok = (n >= 100) & np.isfinite(v)
            ax.fill_between(lags[ok], lo[ok], hi[ok], color=c, alpha=0.25, lw=0)
            ax.plot(lags[ok], v[ok], color=c, ls=ls, lw=2.0)
    ax.axhline(1, color="#52514e", lw=0.7, ls=":")
    ax.axhline(0.5, color="#52514e", lw=0.9, ls=":")
    ax.text(12, 0.53, "diffusion", color="#52514e", fontsize=SIZE - 1)
    ax.axvline(3600, color="#b8b8b8", lw=0.7, ls=":")
    ax.text(3600 * 1.08, -0.95, "1 h", color="#777777", fontsize=SIZE - 1)
    ax.set(xscale="log", xlabel=r"lag $\tau$ (s)", ylabel=r"$\alpha^*(\tau)$", ylim=(-1.08, 1.06), xlim=(10, 3e4))
    hs = [plt.Line2D([], [], color=c, lw=2.5) for _, c, _ in TERR]
    hs += [plt.Line2D([], [], color="k", lw=1.6, ls="-"), plt.Line2D([], [], color="k", lw=1.6, ls="--")]
    ax.legend(hs, [l for *_, l in TERR] + [r"open ($\rho>0.8$)", r"returned ($\rho<0.2$)"], frameon=False,
              loc="lower left", ncol=1, handlelength=2.2)
    fig.savefig(HERE / "alpha_class_slide.pdf")
    plt.close(fig)


def same_pilots():
    d = load("relief80dep_same_pilots_rho.json")["pairs"]
    pairs = [("lowland|low mountains", "lowland → low mountains"), ("low mountains|high mountains", "low → high mountains"),
             ("lowland|high mountains", "lowland → high mountains")]
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    for i, (k, lab) in enumerate(pairs):
        s = d[k]["stats"]["rate_per_100km"]
        y = len(pairs) - 1 - i
        for key, dy, col, mk, ms in (("ratio_same", 0.13, "black", "s", 8), ("ratio_all", -0.13, NULL, "o", 7)):
            v, (lo, hi) = s[key]["value"], s[key]["band"]
            ax.errorbar(v, y + dy, xerr=[[v - lo], [hi - v]], fmt=mk, color=col, ms=ms, capsize=3, lw=1.6)
        ax.text(0.5, y, f"{d[k]['pilots_same']} pilots", ha="left", va="center", fontsize=SIZE - 1, color="#52514e")
    ax.set_yticks(range(len(pairs)), [lab for _, lab in pairs][::-1])
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    ax.set_xlim(0.45, 40)
    ax.axvline(1, color="#b8b8b8", lw=0.8)
    ax.set_xlabel("turn-back rate ratio, open flights (B / A)")
    hs = [plt.Line2D([], [], color="black", marker="s", ls="", ms=8), plt.Line2D([], [], color=NULL, marker="o", ls="", ms=7)]
    ax.legend(hs, ["same pilots", "all pilots"], frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.savefig(HERE / "same_pilots_slide.pdf")
    plt.close(fig)


def retrace():
    c = load("relief80dep_comeback.json")["cells"]
    places = [("lowland", T["lowland"], "lowland"), ("low mountains", T["low"], "low mount."),
              ("high mountains/alps", T["high"], "Alps"), ("high mountains/pyrenees", palette.REGION["pyrenees"], "Pyrenees")]
    fig, ax = plt.subplots(figsize=(4.0, 3.3))
    axes = [ax]
    for ax, key, title in ((axes[0], "idx1", "within 1 km"),):
        for i, (p, col, lab) in enumerate(places):
            cell = c[f"{p}|all|return"]
            dv, (dlo, dhi) = cell[key]["data"]
            nv, (nlo, nhi) = cell[key]["null"]
            ax.errorbar(i - 0.14, dv, yerr=[[dv - dlo], [dhi - dv]], fmt="o", color=col, mec="black", mew=0.6, ms=9, capsize=3, lw=1.4)
            ax.errorbar(i + 0.14, nv, yerr=[[nv - nlo], [nhi - nv]], fmt="s", color=NULL, ms=7, capsize=3, lw=1.4)
        ax.set_xticks(range(len(places)), [lab for *_, lab in places], rotation=0, fontsize=SIZE - 1.5)
        ax.set_title(title, fontsize=SIZE)
        ax.set_xlim(-0.5, len(places) - 0.5)
    axes[0].set_ylabel("share of the way back\nwithin 1 km of the way out")
    axes[0].set_ylim(0, 0.62)
    hs = [plt.Line2D([], [], color="#c08a3e", marker="o", mec="black", ls="", ms=9), plt.Line2D([], [], color=NULL, marker="s", ls="", ms=7)]
    axes[0].legend(hs, ["data", "detector null"], frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(HERE / "retrace_slide.pdf")
    plt.close(fig)


def thermals():
    """Return climbs within 500 m of a climb of a set (relief80dep_thermals.json, exclusion/2000, set matched: climbs within 2 km of the turn-back point ignored, as in the text), 95% bands. a: own outward climbs, the same shifted along the track (corridor null), return climbs
    rotated (rotation null). b: other pilots of the same day, the same shifted, other days."""
    d = load("relief80dep_thermals.json")["exclusion"]["2000"]["cells"]
    places = [("low mountains", T["low"], "low mtn."), ("high mountains/alps", T["high"], "Alps"), ("high mountains/pyrenees", T["high"], "Pyr.")]
    panels = [("own way out", [("own500", "o", "data", "data"), ("shift_own500", "s", "corridor null", "null"), ("null500", "^", "rotation null", "rot")]),
              ("other pilots", [("same_day500", "o", "same day", "data"), ("shift_same_day500", "s", "same day, shifted", "null"), ("other_day500", "D", "other days", "data")])]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True, gridspec_kw=dict(wspace=0.08))
    off = (-0.25, 0, 0.25)
    for ax, (title, kinds) in zip(axes, panels):
        for i, (p, col, lab) in enumerate(places):
            m = d[p]["matched"]
            for (k, mk, _, role), dx in zip(kinds, off):
                v, (lo, hi) = m[k]
                fc = {"data": col, "null": "white", "rot": "#c8c8c8"}[role]
                ax.errorbar(i + dx, 100 * v, yerr=[[100 * (v - lo)], [100 * (hi - v)]], fmt=mk, mfc=fc, mec="black", mew=0.8, ecolor="black", elinewidth=1.1, ms=9, capsize=3)
        ax.set_xticks(range(len(places)), [f"{lab}\nn={d[p]['matched']['n_turnbacks']}" for p, _, lab in places])
        ax.set_xlim(-0.55, len(places) - 0.45)
        ax.set_title(title, fontsize=SIZE)
        ax.legend([plt.Line2D([], [], marker=mk, mfc={"data": "#777777", "null": "white", "rot": "#c8c8c8"}[role], mec="black", ls="", ms=8) for _, mk, _, role in kinds],
                  [lb for _, _, lb, _ in kinds], frameon=False, loc="upper left", fontsize=SIZE - 1.5, handletextpad=0.2)
    axes[0].set_ylabel("return climbs near\na climb of the set (%)")
    axes[0].set_ylim(0, 32)
    fig.text(0.5, -0.07, "climbs within 2 km of the turn-back point (along the track) ignored", ha="center", va="top", fontsize=SIZE - 2.5, color="0.3")
    fig.savefig(HERE / "thermals_slide.pdf")
    plt.close(fig)



def rho_hist():
    h = load("relief80dep_opening.json")["rho_hist"]
    e = np.array(h["edges"])
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    for t, c, lab in TERR:
        n = np.array(h[t], float)
        ax.step(e, np.r_[n, n[-1]] / n.sum(), where="post", color=c, lw=2.2, label=lab)
    for v in (0.2, 0.8):
        ax.axvline(v, color="#8a8a8a", lw=0.9, ls=":")
    ax.text(0.1, 0.62, "returned", ha="center", fontsize=SIZE, color="#52514e")
    ax.text(0.5, 0.62, "between", ha="center", fontsize=SIZE, color="#52514e")
    ax.text(0.9, 0.62, "open", ha="center", fontsize=SIZE, color="#52514e")
    ax.set(xlabel=r"$\rho=d_{\rm land}/d_{\max}$", ylabel="share of flights", xlim=(0, 1), ylim=(0, 0.92))
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.5, 0.45))
    fig.savefig(HERE / "rho_hist_slide.pdf")
    plt.close(fig)


def c_route():
    g = load("relief80dep_opening.json")["legs"]["groups"]
    fig, ax = plt.subplots(figsize=(4.2, 3.3))
    for t, c, _ in TERR:
        for cls, ls in (("open", "-"), ("returned", "--")):
            d = g[f"{t}/{cls}"]["decomp_flight"]
            u = np.array(d["u_m"]) / 1e3
            cc = d["curves"]["C_all"]
            k = u <= 60
            ax.fill_between(u[k], np.array(cc["band"][0], float)[k], np.array(cc["band"][1], float)[k], color=c, alpha=0.25, lw=0)
            ax.plot(u[k], np.array(cc["value"], float)[k], color=c, ls=ls, lw=2.0)
    ax.axvline(10, color="#b8b8b8", lw=0.8, ls=":")
    ax.set(yscale="log", xlim=(0, 60), ylim=(0.03, 1.05), xlabel=r"arc length $u$ (km)", ylabel=r"heading memory $C(u)$")
    ax.legend([plt.Line2D([], [], color="k", lw=1.6), plt.Line2D([], [], color="k", lw=1.6, ls="--")], ["open", "returned"],
              frameon=False, loc="lower right")
    fig.savefig(HERE / "c_route_slide.pdf")
    plt.close(fig)


def c_returned():
    """C(u) of the route of returned flights per terrain (same data as c_route, returned only): (a) semilog-y, the decay while
    C > 0; (b) linear, the negative lobe on the way home (a log axis cannot show C < 0)."""
    g = load("relief80dep_opening.json")["legs"]["groups"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 3.2), gridspec_kw={"wspace": 0.32})
    for t, c, lab in TERR:
        d = g[f"{t}/returned"]["decomp_flight"]
        u = np.array(d["u_m"]) / 1e3
        cc = d["curves"]["C_all"]
        k = u <= 60
        lo, hi, v = (np.array(x, float)[k] for x in (cc["band"][0], cc["band"][1], cc["value"]))
        for ax in (a, b):
            ax.fill_between(u[k], lo, hi, color=c, alpha=0.25, lw=0)
            ax.plot(u[k], v, color=c, lw=2.0, label=lab)
    a.set_yscale("log", nonpositive="mask")
    a.set(xlim=(0, 20), ylim=(0.03, 1.05), xlabel=r"arc length $u$ (km)", ylabel=r"heading memory $C(u)$")
    a.set_title("(a) decay, log scale", fontsize=9, loc="left")
    b.axhline(0, color="#8a8a8a", lw=0.8)
    b.set(xlim=(0, 60), ylim=(-0.4, 1.0), xlabel=r"arc length $u$ (km)")
    b.set_title("(b) negative lobe, linear", fontsize=9, loc="left")
    b.legend(frameon=False, loc="upper right")
    fig.savefig(HERE / "c_returned_slide.pdf")
    plt.close(fig)


def memory_fits():
    """C(u) of open routes per terrain (relief80dep_opening.json, as c_route) with the fits of relief80dep_endless.json, drawn
    dashed over their fit window: (a) log-log with the power law u^-beta, (b) semilog-y with the exponential e^-u/ell."""
    g = load("relief80dep_opening.json")["legs"]["groups"]
    rows = load("relief80dep_endless.json")["rows"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.2), gridspec_kw={"wspace": 0.3})
    ha, hb = [], []
    for t, c, lab in TERR:
        d = g[f"{t}/open"]["decomp_flight"]
        u = np.array(d["u_m"]) / 1e3
        v = np.array(d["curves"]["C_all"]["value"], float)
        k = (u > 0) & (u <= 250)
        r = rows[f"{t}/open"]
        w = np.geomspace(*r["window_km"], 40)
        p, e = r["forms"]["power"], r["forms"]["exp"]
        a.plot(u[k], v[k], color=c, lw=1.4, alpha=0.8)
        b.plot(u[k], v[k], color=c, lw=1.4, alpha=0.8)
        # fits in their window: thick dashed in the terrain colour over a white halo, value in the legend
        for ax, y in ((a, np.exp(p["b"]) * w ** -p["beta"]), (b, np.exp(e["a"] - w / e["ell"]))):
            ax.plot(w, y, color="white", lw=4.2, solid_capstyle="round", zorder=3)
            ax.plot(w, y, color=c, ls=(0, (3, 1.5)), lw=2.6, zorder=4)
        ha.append(plt.Line2D([], [], color=c, lw=2.0, label=fr"{lab}: $\beta={p['beta']:.2f}$"))
        hb.append(plt.Line2D([], [], color=c, lw=2.0, label=fr"{lab}: $\ell={e['ell']:.0f}$ km"))
    for ax in (a, b):
        ax.set_yscale("log")
        ax.set_ylim(0.1, 1.05)
        ax.set_yticks([0.1, 0.2, 0.5, 1.0], ["0.1", "0.2", "0.5", "1"])
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel(r"arc length $u$ (km)")
    a.set_xscale("log")
    a.set(xlim=(1, 250), ylabel=r"heading memory $C(u)$")
    b.set_xlim(0, 100)
    a.set_title(r"(a) log-log, power law $u^{-\beta}$", fontsize=SIZE - 1, loc="left")
    b.set_title(r"(b) semilog-$y$, exponential $e^{-u/\ell}$", fontsize=SIZE - 1, loc="left")
    a.legend(handles=ha, frameon=False, loc="lower left")
    b.legend(handles=hb, frameon=False, loc="lower left")
    fig.savefig(HERE / "memory_fits_slide.pdf")
    plt.close(fig)


WINDS = ["0-2", "2-3", "3-4", ">4"]
WIND_TICKS = ["0–2", "2–3", "3–4", ">4"]
SHORTS = ("LL", "LM", "HM")


def wind_points(ax, cells, key=None, scale=1.0):
    """Points with 95% bands per wind class and terrain, offset by terrain; cells[short][class] -> {value, band} (or [key] of it)."""
    for (t, col, lab), short, off in zip(TERR, SHORTS, (-0.18, 0.0, 0.18)):
        x, v, lo, hi = [], [], [], []
        for i, w in enumerate(WINDS):
            r = cells[short].get(w)
            r = r.get(key) if (r and key) else r
            if not r or r.get("value") is None:
                continue
            x.append(i + off)
            v.append(scale * r["value"])
            lo.append(scale * r["band"][0])
            hi.append(scale * r["band"][1])
        v, lo, hi = map(np.array, (v, lo, hi))
        ax.errorbar(x, v, yerr=[v - lo, hi - v], color=col, fmt="o", ms=6, mec="0.2", mew=0.4, elinewidth=1.6, capsize=2.5, label=lab)
    ax.set_xticks(range(len(WINDS)), WIND_TICKS)
    ax.set_xlim(-0.5, len(WINDS) - 0.5)
    ax.set_xlabel("wind of the day (m/s)")


def wind_share():
    """(a) Day's wind per terrain, share of flights per 0.5 m/s, triangles at the medians; (b) share of flights that come home
    (rho <= 0.8) per wind class (relief80_wind_share.json, as paper/wind_share.py panels a, b)."""
    J = load("relief80_wind_share.json")["terrains"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 3.1), gridspec_kw={"wspace": 0.32})
    for (t, col, lab), short in zip(TERR, SHORTS):
        h = J[short]["histogram"]
        edges = np.append(h["lower_edges_ms"], h["lower_edges_ms"][-1] + 0.5)
        a.stairs(100 * np.array([c["value"] for c in h["share"]], float), edges, color=col, lw=2.0, label=lab)
        a.plot([J[short]["median_wind"]["value"]], [1.03], marker="v", ms=7, color=col, mec="0.2", mew=0.4,
               transform=a.get_xaxis_transform(), clip_on=False)
    a.set(xlim=(0, edges[-1]), ylim=(0, None), xlabel="wind of the day (m/s)", ylabel="flights per 0.5 m/s (%)")
    a.legend(frameon=False, loc="upper right", fontsize=SIZE - 2)
    wind_points(b, {s: J[s]["come_home"] for s in SHORTS}, scale=100)
    b.set(ylim=(0, 100), ylabel="flights that come home (%)")
    a.set_title("(a) wind of the day", fontsize=SIZE - 1, loc="left", pad=14)
    b.set_title("(b) flights that come home", fontsize=SIZE - 1, loc="left")
    fig.savefig(HERE / "wind_share_slide.pdf")
    plt.close(fig)


def memory_wind():
    """Heading memory C(30 km) of open flights of 40-80 km per wind class, over the ground and through the air at the nominal wind
    (relief80_wind_air.json, cells/<terrain>/open/40-80km, g_C_30km and a_C_30km)."""
    c = load("relief80_wind_air.json")["cells"]
    cells = {s: c[s]["open"]["40-80km"] for s in SHORTS}
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    for ax, key, title in ((axes[0], "g_C_30km", "over the ground"), (axes[1], "a_C_30km", "through the air")):
        wind_points(ax, cells, key)
        ax.axhline(0, color=NULL, lw=0.8)
        ax.set_title(title, fontsize=SIZE)
    axes[0].set(ylim=(-0.1, 1.0), ylabel=r"heading memory $C(30\,\mathrm{km})$")
    axes[0].legend(frameon=False, loc="upper left", fontsize=SIZE - 2)
    fig.tight_layout()
    fig.savefig(HERE / "memory_wind_slide.pdf")
    plt.close(fig)


def wind():
    c = load("relief80_wind_air.json")["cells"]
    winds = ["0-2", "2-3", "3-4", ">4"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    for ax, key, title in ((axes[0], "g_rate_per_100km", "over the ground"), (axes[1], "a_rate_per_100km", "through the air")):
        for (t, col, lab), short in zip(TERR, ("LL", "LM", "HM")):
            cells = c[short]["open"]["40-80km"]
            x, v, lo, hi = [], [], [], []
            for i, w in enumerate(winds):
                r = cells.get(w, {}).get(key)
                if not r or r["value"] is None:
                    continue
                x.append(i)
                v.append(r["value"])
                lo.append(r["band"][0])
                hi.append(r["band"][1])
            ax.fill_between(x, lo, hi, color=col, alpha=0.25, lw=0)
            ax.plot(x, v, color=col, marker="o", lw=2.2, ms=6, label=lab)
        ax.set_yscale("log")
        ax.set_xticks(range(len(winds)), ["0–2", "2–3", "3–4", ">4"])
        ax.set_xlabel("wind of the day (m/s)")
        ax.set_title(title, fontsize=SIZE)
    axes[0].set_yticks([0.05, 0.1, 0.3, 1, 3], ["0.05", "0.1", "0.3", "1", "3"])
    axes[0].set_ylim(0.03, 6)
    axes[0].set_ylabel("turn-backs per 100 km")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(HERE / "wind_slide.pdf")
    plt.close(fig)


def big(size=14):
    """rc settings for the figures drawn at the final size of a beamer 16:9 frame (about 5.9 in wide, 2.4 in high): every text at `size` pt, so the printed size is that."""
    return plt.rc_context({"font.size": size, "axes.labelsize": size, "axes.titlesize": size, "xtick.labelsize": size, "ytick.labelsize": size, "legend.fontsize": size,
                           "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "mathtext.default": "regular", "pdf.fonttype": 42})


def split():
    S = load("relief80dep_summary.json")["terrains"]
    colors = {"topology": palette.TERM["topology"], "dynamics": palette.TERM["intermittency"], "breaks": palette.TERM["inside breaks"]}
    labels = {"topology": "route", "dynamics": "clock", "breaks": "breaks"}
    with big():
        fig, axes = plt.subplots(1, 3, figsize=(5.9, 2.6), sharey=True)
        for ax, (short, (_, _, lab)) in zip(axes, zip(("lowland", "low", "high"), TERR)):
            tm, al = S[short]["terms"], S[short]["alpha"]
            ok = np.array([v is not None and v >= 0.05 for v in al["series"]["flight"]["value"]])  # -ln alpha* undefined as alpha* -> 0
            lags = np.array(al["lags"], float)[ok]
            for k in ("topology", "dynamics", "breaks"):
                s = tm["series"][k]
                p = np.array([np.nan if v is None else v for v in s["value"]], float)[ok]
                band = s.get("band")
                if band:  # stored as [lo_list, hi_list]
                    lo = np.array([np.nan if b is None else b for b in band[0]], float)[ok]
                    hi = np.array([np.nan if b is None else b for b in band[1]], float)[ok]
                    ax.fill_between(lags, lo, hi, color=colors[k], alpha=0.25, lw=0)
                ax.plot(lags, p, color=colors[k], lw=2.4, label=labels[k])
            err = np.abs(np.array([np.nan if v is None else v for v in tm["series"]["composition"]["value"]], float)[ok])
            ax.plot(lags, err, color="black", lw=1.2, ls="--", label="|factorization error|")
            ax.set(xscale="log", yscale="log", xlim=(10, 2.5e4), ylim=(1e-3, 5))
            ax.grid(True, which="major", axis="y", color="#e0e0e0", lw=0.6)
            ax.set_xticks([10, 1000], ["10", "10³"])
            ax.set_yticks([1e-3, 1e-2, 1e-1, 1], ["10⁻³", "10⁻²", "10⁻¹", "1"])
            ax.minorticks_off()
            ax.set_title(lab if short != "low" else "low mtn.", pad=3)
            ax.set_xlabel(r"$\tau$ (s)")
        axes[0].set_ylabel(r"$-\ln\alpha^*$")
        h, lb = axes[0].get_legend_handles_labels()
        fig.legend(h, lb, loc="upper center", ncol=4, frameon=False, handlelength=1.3, columnspacing=1.0, handletextpad=0.4, bbox_to_anchor=(0.52, 1.12))
        fig.tight_layout(w_pad=0.5)
        fig.savefig(HERE / "split_slide.pdf", bbox_inches="tight")
        plt.close(fig)


def crests():
    """Crest lines (relief80dep_crests.json): (a) share of route length within d of a main crest line, real routes against the rotated and moved null; (b) heading memory C(u) of the routes
    and of the crest paths. 95% bands; the dots mark the scales quoted in the text."""
    J = load("relief80dep_crests.json")
    sh, mem = J["share"]["all"], J["memory"]["all"]
    c_route, c_null, c_crest = palette.TERRAIN["high"], "#8a8a8a", palette.REGION["pyrenees"]
    with big():
        fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.7))
        ax = axes[0]
        d = np.array(sh["deltas_m"], float)
        for q, col, lab, ls in ((sh["within_real"], c_route, "routes", "-"), (sh["within_null"], c_null, "null: routes turned and moved", "--")):
            ax.fill_between(d, q["band"][0], q["band"][1], color=col, alpha=0.25, lw=0)
            ax.plot(d, q["value"], color=col, lw=2.4, ls=ls, label=lab)
        a = sh["at_250"]
        ax.axvline(250, color="#999999", lw=0.8, ls=":", zorder=0)
        ax.set(xlabel="distance d to a crest (m)", ylabel="share of length within d", xlim=(100, 1000), ylim=(0, 1))
        ax.set_xticks([250, 500, 1000])
        ax.set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
        ax.legend(frameon=False, loc="lower right", handlelength=1.0, bbox_to_anchor=(1.03, 0.0))
        ax = axes[1]
        u = np.array(mem["u_m"], float) / 1e3
        for q, col, lab in ((mem["paths"], c_crest, "crest paths"), (mem["route"], c_route, "routes")):
            ax.fill_between(u, q["band"][0], q["band"][1], color=col, alpha=0.25, lw=0)
            ax.plot(u, q["value"], color=col, lw=2.4, label=lab)
        ax.axhline(0, color="#999999", lw=0.8, zorder=0)
        ax.set(xlabel="distance along the line u (km)", ylabel="C(u)", xlim=(0, u[-1]), ylim=(-0.05, 1.0))
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.legend(frameon=False, loc="upper right", handlelength=1.4)
        fig.tight_layout(w_pad=0.8)
        fig.savefig(HERE / "crests_slide.pdf", bbox_inches="tight")
        plt.close(fig)


def crests_share():
    """Left panel of crests() alone (relief80dep_crests.json, share/all), legend without numbers."""
    sh = load("relief80dep_crests.json")["share"]["all"]
    c_route, c_null = palette.TERRAIN["high"], "#8a8a8a"
    with big():
        fig, ax = plt.subplots(figsize=(5.6, 3.0))
        d = np.array(sh["deltas_m"], float)
        for q, col, lab, ls in ((sh["within_real"], c_route, "routes", "-"), (sh["within_null"], c_null, "null: routes turned and moved", "--")):
            ax.fill_between(d, q["band"][0], q["band"][1], color=col, alpha=0.25, lw=0)
            ax.plot(d, q["value"], color=col, lw=2.4, ls=ls, label=lab)
        ax.axvline(250, color="#999999", lw=0.8, ls=":", zorder=0)
        ax.set(xlabel="distance d to a crest (m)", ylabel="share of length within d", xlim=(100, 1000), ylim=(0, 1))
        ax.set_xticks([250, 500, 1000])
        ax.set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
        ax.legend(frameon=False, loc="lower right", handlelength=1.4)
        fig.savefig(HERE / "crests_share_slide.pdf", bbox_inches="tight")
        plt.close(fig)


def legs_air_ground():
    """Survival of the legs between turn-backs of the open flights, through the air (solid) and over the ground (dashed), lowland and high mountains (model/out/freeze/air_legs.json, 95% bands)."""
    cells = json.loads((ROOT / "analyses/motion/model/out/freeze/air_legs.json").read_text())["cells"]
    with big():
        fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.7), sharey=True)
        for ax, (key, terr, name) in zip(axes, (("LL", "lowland", "lowland"), ("HM", "high", "high mountains"))):
            col = T[terr]
            c = cells[f"{key}/open/all"]
            for frame, ls, lw, al in (("g", "--", 1.8, 0.18), ("a", "-", 2.4, 0.30)):
                leg = c[frame]["legs"]
                x = np.array(leg["x_km"], float)
                k = int(np.searchsorted(x, leg["x_end_km"])) + 1
                S, lo, hi = (np.array(v, float)[:k] for v in (leg["S"]["value"], *leg["S"]["band"]))
                ax.fill_between(x[:k], np.maximum(lo, 1e-3), hi, color=col, alpha=al, lw=0)
                ax.plot(x[:k], S, color=col, ls=ls, lw=lw)
            ax.set_yscale("log")
            ax.set(xlim=(0, 330), ylim=(0.01, 1.05), title=name, xlabel="leg length (km)")
            ax.set_xticks([0, 100, 200, 300])
            ax.set_yticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
            ax.minorticks_off()
            ax.grid(True, which="major", color="#e0e0e0", lw=0.6)
        axes[0].set_ylabel("survival of the leg")
        axes[0].plot([], [], color="0.35", lw=2.4, label="air")
        axes[0].plot([], [], color="0.35", lw=1.8, ls="--", label="ground")
        axes[0].legend(frameon=False, loc="lower left", handlelength=1.8)
        fig.tight_layout(w_pad=0.8)
        fig.savefig(HERE / "legs_air_ground_slide.pdf", bbox_inches="tight")
        plt.close(fig)


def regime():
    from matplotlib.colors import Normalize
    R = load("regime_map.json")
    lag_min, lag_max, lo_hi = 10, 21600, (-0.2, 1.0)
    cmap, norm = plt.get_cmap("viridis"), Normalize(*lo_hi, clip=True)
    marks = {"cycle_s": ("o", "one clock cycle"), "spacing_s": ("^", "turn-back spacing / speed"), "flight_s": ("s", "mean flight")}
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    row_h, strip_h, gap = 1.0, 0.75, 0.3
    y, ytick, ylab, group = 0.0, [], [], {}
    for t, col, lab in TERR:
        top = y
        for cls in ("open", "returned"):
            row = R["rows"][f"{t}/{cls}"]
            l = np.asarray(row["lags"], float)
            e = np.r_[l[0], np.sqrt(l[:-1] * l[1:]), l[-1]]
            until = R["breaks_until_s"][t]
            for i, (lg, v) in enumerate(zip(row["lags"], row["value"])):
                x0, x1 = max(e[i], lag_min), min(e[i + 1], lag_max)
                if x1 <= x0 or v is None:
                    continue
                if until is not None and lg <= until:
                    ax.add_patch(plt.Rectangle((x0, -(y + row_h)), x1 - x0, row_h, facecolor="white", edgecolor=palette.TERM["inside breaks"], hatch="////", lw=0))
                else:
                    ax.add_patch(plt.Rectangle((x0, -(y + row_h)), x1 - x0, row_h, facecolor=cmap(norm(v)), edgecolor="none", lw=0))
            if row["half_edge_s"] is not None:
                ax.plot([row["half_edge_s"]] * 2, [-y, -(y + row_h)], color="k", lw=2.0, solid_capstyle="butt")
            ytick.append(-(y + row_h / 2))
            ylab.append(cls)
            y += row_h
        for key, (m, _) in marks.items():
            v = R["crossovers"][t][key]
            if lag_min <= v <= lag_max:
                ax.plot([v], [-(y + strip_h / 2)], marker=m, color="k", ms=7, ls="none", clip_on=False)
        ax.plot([lag_min, lag_max], [-(y + strip_h / 2)] * 2, color="#b8b8b8", lw=0.6, zorder=0)
        group[t] = (-top, -(y + strip_h), col, lab)
        y += strip_h + gap
    ax.set_xscale("log")
    ax.set_xlim(lag_min, lag_max)
    ax.set_ylim(-(y - gap), 0)
    ax.set_xticks([10, 60, 600, 3600, 21600], ["10 s", "1 min", "10 min", "1 h", "6 h"])
    ax.minorticks_off()
    ax.set_yticks(ytick, ylab)
    ax.tick_params(axis="y", length=0, pad=3)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    for t, (top, bot, col, lab) in group.items():
        ax.plot([-0.16] * 2, [top - 0.05, bot + strip_h + 0.05], transform=ax.get_yaxis_transform(), color=col, lw=5, solid_capstyle="butt", clip_on=False)
        ax.text(-0.18, (top + bot + strip_h) / 2, lab.replace(" mountains", "\nmountains"), transform=ax.get_yaxis_transform(), rotation=90,
                ha="right", va="center", fontsize=SIZE - 1)
    cax = ax.inset_axes([1.03, 0.25, 0.03, 0.7])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(*lo_hi), cmap=cmap), cax=cax, extend="min", ticks=[-0.2, 0, 0.5, 1])
    cb.ax.set_yticklabels(["−0.2", "0", "½", "1"])
    cb.ax.axhline(0.5, color="k", lw=2.0)
    cb.ax.set_title(r"$\alpha^*$", fontsize=SIZE)
    hs = [plt.Line2D([], [], marker=m, color="k", ls="none", ms=7) for m, _ in marks.values()]
    hs += [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=palette.TERM["inside breaks"], hatch="////", lw=0)]
    ax.legend(hs, [lab for _, lab in marks.values()] + ["inside breaks"], loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4,
              frameon=False, fontsize=SIZE - 1.5, handletextpad=0.3, columnspacing=1.0)
    fig.savefig(HERE / "regime_slide.pdf")
    plt.close(fig)


if __name__ == "__main__":
    style()
    alpha_terrain()
    alpha_class()
    same_pilots()
    retrace()
    thermals()
    rho_hist()
    c_route()
    c_returned()
    memory_fits()
    wind_share()
    memory_wind()
    wind()
    split()
    crests()
    crests_share()
    legs_air_ground()
    regime()
    print("drawn: all *_slide.pdf")
