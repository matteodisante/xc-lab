"""The day's wind per terrain, and how it relates to coming home (motion paper: is the mountains' higher come-home share just calmer or windier days?).

Population: every flight of the relief80 table with a day's wind (`wind_terrain`: median |W| of its 60 min climb-drift windows with >= 2 climbs; classes 0-2, 2-3, 3-4, > 4 m/s),
in lowland (LL), low mountains (LM), high mountains (HM). No cut on the route, no cut on the departure: the population of the paper's ShareRet / ShareComeHome
(`relief80dep_opening.json:counts/by_terrain`), restricted to the flights that have a wind. rho = landing distance from the take-off / largest distance reached (`opening.py`);
returned rho < 0.2, between 0.2 <= rho <= 0.8, open rho > 0.8; "come home" = returned + between (rho <= 0.8).

Numbers (all with the pigeonhole bootstrap of the other wind cells, `rc.TwoWay`: pilots x days (x take-off sites under the freeze), same seed, percentile band `fz.PCT`):
- `class_share`: share of the flights of the terrain in each wind class; `histogram`: share per 0.5 m/s bin (0 to 7.5, the last bin 7.5+ is open); `median_wind` (m/s).
- `come_home`, `returned`: share of the flights of a wind class that come home (rho <= 0.8) / returned (rho < 0.2); a cell under 30 flights is null; `pooled` = over the classes.
- `coverage`: share of the flights of each rho class that have a wind estimate. The wind cache holds the `between` flights only in its first chunks (see `wind_terrain.write_parameters`):
  ~10-15% of them have a wind, against ~99% of the returned and open ones. Every number above is therefore computed with each flight weighted by 1 / coverage of its (terrain, rho class)
  (inverse-probability weights: the flights with a wind stand for all the flights of their cell); the same numbers without the weights are under `unweighted` and are biased (between
  flights missing: too many returned, too few that come home).
- `pooled_vs_paper`: the shares over all the flights with a wind (weighted, and `unweighted`) against the paper's (returned + between) / all and returned / all of `relief80dep_opening.json`.

    XC_FREEZE=1 common/memguard.sh 4 uv run python -m analyses.motion.paper.wind_share [--stage analysis|figure|all]
Output: out/freeze/relief80_wind_share.json; figures/wind_share.{pdf,png} (and the same in out/freeze/figures/, where the papers read it).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from analyses.motion import freeze as fz
from analyses.motion.paper import wind_terrain as wt
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
OUT = fz.out("relief80_wind_share.json")
TERRAINS = ("LL", "LM", "HM")
PROFILE = {"LL": "lowland", "LM": "low mountains", "HM": "high mountains"}
CLASSES = wt.CLASS_NAMES
MIN_FLIGHTS = wt.MIN_FLIGHTS
BIN_MS = 0.5
N_BIN = 16  # bins 0-0.5, ..., 7-7.5, 7.5+
N_BOOT = fz.nboot(200)
AIR_JSON = fz.out("relief80_wind_air.json")
OPENING_JSON =fz.PAPER_OUT / "freeze" / "relief80dep_opening.json"


# ------------------------------------------------------------------------------------------------------------ 1. statistics of one terrain
def bin_index(W):
    """Index of the 0.5 m/s bin of each wind speed (the last bin is open)."""
    return np.minimum(np.floor(np.asarray(W, float) / BIN_MS), N_BIN - 1).astype(int)


def terrain_arrays(t, mask, v=None):
    """The flights of `mask` (rows of the table t) that have a wind and a rho class, sorted by wind: rows, wind W, class k (0..3), bin b, home (rho <= 0.8), returned (rho < 0.2) and the
    base weight v (1, or 1 / coverage)."""
    m = np.asarray(mask) & (t["wcls"].to_numpy() >= 0) & t["cls"].isin(["returned", "between", "open"]).to_numpy()
    rows = np.flatnonzero(m)
    W = t["W"].to_numpy(float)[rows]
    o = np.argsort(W, kind="stable")
    rows, W = rows[o], W[o]
    cls = t["cls"].to_numpy()[rows]
    return {"rows": rows, "W": W, "k": t["wcls"].to_numpy()[rows], "b": bin_index(W), "home": (cls != "open").astype(float), "ret": (cls == "returned").astype(float),
            "v": np.ones(len(rows)) if v is None else np.asarray(v, float)[rows]}


def weighted_median(W_sorted, w):
    """Median of the (already sorted) values W_sorted with weights w."""
    cw = np.cumsum(w)
    if len(cw) == 0 or cw[-1] <= 0:
        return np.nan
    return float(W_sorted[min(int(np.searchsorted(cw, 0.5 * cw[-1])), len(cw) - 1)])


def stats(a, w):
    """Weighted statistics of a terrain under the flight weights w (one weight per flight of `a`, times the base weight): dict of arrays class_share (4), hist (N_BIN), median,
    home / ret (share of each wind class that comes home / returned, 4) and home_all / ret_all (over the classes). An empty class gives NaN."""
    wv = np.asarray(w, float) * a["v"]
    n = wv.sum()
    k_n = np.bincount(a["k"], wv, minlength=len(CLASSES))
    with np.errstate(invalid="ignore", divide="ignore"):
        home_n, ret_n = np.bincount(a["k"], wv * a["home"], minlength=len(CLASSES)), np.bincount(a["k"], wv * a["ret"], minlength=len(CLASSES))
        return {"class_share": k_n / n, "hist": np.bincount(a["b"], wv, minlength=N_BIN) / n, "median": weighted_median(a["W"], wv),
                "home": home_n / k_n, "ret": ret_n / k_n, "home_all": home_n.sum() / n, "ret_all": ret_n.sum() / n}


def pband(draws, value):
    """{"value", "band"}: the percentile band fz.PCT of the finite draws around the point value."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return {"value": wt.num(value), "band": [float(np.percentile(d, fz.PCT[0])), float(np.percentile(d, fz.PCT[1]))] if len(d) else [None, None]}


def point_and_draws(a, tw_w, n_boot):
    """(point stats, dict of arrays with the draws stacked on axis 0) of a terrain; tw_w(b) = weights of the flights of `a` in draw b."""
    point = stats(a, np.ones(len(a["rows"])))
    draws = [stats(a, tw_w(b)) for b in range(n_boot)]
    return point, {k: np.array([d[k] for d in draws]) for k in point}


def share_cells(a, point, dr, key):
    """{class name | "pooled": {"flights", "value", "band"}} of the shares `key` (home / ret): a wind class under MIN_FLIGHTS flights is null; the pooled cell is over all the flights."""
    out = {}
    for j, c in enumerate(CLASSES):
        n = int((a["k"] == j).sum())
        out[c] = {"flights": n, **(pband(dr[key][:, j], point[key][j]) if n >= MIN_FLIGHTS else {"value": None, "band": [None, None]})}
    out["pooled"] = {"flights": int(len(a["rows"])), **pband(dr[key + "_all"], point[key + "_all"])}
    return out


def terrain_block(t, tw, tt, n_boot, v=None):
    """The statistics of one terrain, every flight with a wind weighted by v (1 when None)."""
    a = terrain_arrays(t, terrain_mask(t, tt), v)
    point, dr = point_and_draws(a, lambda b: tw.w(b)[a["rows"]], n_boot)
    return {"flights_with_wind": int(len(a["rows"])), "median_wind": pband(dr["median"], point["median"]),
            "class_share": {c: {"flights": int((a["k"] == j).sum()), **pband(dr["class_share"][:, j], point["class_share"][j])} for j, c in enumerate(CLASSES)},
            "histogram": {"lower_edges_ms": [BIN_MS * i for i in range(N_BIN)], "open_last_bin": True, "share": [pband(dr["hist"][:, i], point["hist"][i]) for i in range(N_BIN)]},
            "come_home": share_cells(a, point, dr, "home"), "returned": share_cells(a, point, dr, "ret")}


def terrain_json(t, tw, tt, n_boot, v):
    """The block of one terrain: every flight with a wind weighted by v = 1 / (share of the flights of its terrain and rho class that have a wind), so that the `between` flights, which
    the wind cache holds for ~10-15% only, count for all of them (the headline); `unweighted` = the flights with a wind as they are."""
    return {**terrain_block(t, tw, tt, n_boot, v), "unweighted": terrain_block(t, tw, tt, n_boot)}


def terrain_mask(t, tt):
    return (t["profile_80"] == PROFILE[tt]).to_numpy()


def coverage_json(t):
    """{terrain: {rho class: {"flights", "with_wind", "share"}}} over every flight of the table, and the 1 / share weight of every flight (array over the table; 1 where the share is 0)."""
    out, v = {}, np.ones(len(t))
    has = (t["wcls"].to_numpy() >= 0)
    for tt in TERRAINS:
        out[tt] = {}
        for c in ("returned", "between", "open"):
            m = terrain_mask(t, tt) & (t["cls"] == c).to_numpy()
            n, nw = int(m.sum()), int((m & has).sum())
            out[tt][c] = {"flights": n, "with_wind": nw, "share": nw / n if n else None}
            if nw:
                v[m] = n / nw
    return out, v


def paper_check(blocks, opening):
    """Shares over all the flights with a wind against the paper's counts (relief80dep_opening.json:counts/by_terrain); differences in percentage points (with wind - paper)."""
    out = {}
    for tt in TERRAINS:
        c = opening["counts"]["by_terrain"][PROFILE[tt]]
        paper = {"come_home": (c["returned"] + c["between"]) / c["all"], "returned": c["returned"] / c["all"]}
        out[tt] = {"paper_flights": c["all"], "flights_with_wind": blocks[tt]["flights_with_wind"]}
        for k in paper:
            v, u = blocks[tt][k]["pooled"]["value"], blocks[tt]["unweighted"][k]["pooled"]["value"]
            out[tt][k] = {"with_wind": v, "paper": paper[k], "difference_pp": 100 * (v - paper[k]), "unweighted": u, "unweighted_difference_pp": 100 * (u - paper[k])}
    return out


def analysis_json(t, n_boot=N_BOOT, opening=None):
    """The whole JSON from the flight table `t` (wind_terrain.load_table columns: flight_id, pilot, date, profile_80, cls, W, wcls)."""
    tw = rc.TwoWay(t, n_boot=n_boot)
    cov, v = coverage_json(t)
    blocks = {tt: terrain_json(t, tw, tt, n_boot, v) for tt in TERRAINS}
    out = {"definition": fz.label("population = every flight of the relief80 table with a day's wind (median |W| of its 60 min climb-drift windows with >= 2 climbs), per terrain; classes (m/s) "
                                  f"{list(CLASSES)}; come_home = rho <= 0.8 (returned + between), returned = rho < 0.2; shares per wind class, cells under {MIN_FLIGHTS} flights null; histogram: share of "
                                  f"the flights per {BIN_MS:g} m/s bin, last bin (7.5+) open; bands 90%, two-way bootstrap pilots x days, {n_boot} draws; every flight with a wind is weighted by "
                                  "1 / (share of the flights of its terrain and rho class that have a wind), `unweighted` = without the weights"),
           "classes_ms": list(CLASSES), "terrains": blocks, "coverage": cov}
    if opening is not None:
        out["pooled_vs_paper"] = paper_check(blocks, opening)
    out["params"] = {"boots": n_boot, "seed": rc.SEED, "min_flights": MIN_FLIGHTS, "bin_ms": BIN_MS, "n_bins": N_BIN, "flights": int(len(t))}
    return out


def analysis(n_boot=N_BOOT):
    w = wt.read_windows()
    t = wt.load_table(wt.flight_wind(w))
    opening = json.loads(OPENING_JSON.read_text()) if OPENING_JSON.exists() else None
    out = analysis_json(t, n_boot, opening)
    fz.stamp(out, "relief80, every flight with a day's wind (no route or departure cut)")
    OUT.write_text(json.dumps(out, indent=1))
    print(OUT)
    return out


# ------------------------------------------------------------------------------------------------------------ 2. figure
def air_over_ground(A):
    """{terrain: {class name | "covered": {"flights", "value", "band"}}} of the route length through the air over the route length over the ground (open flights, 40-80 km after departure)
    from the dict of relief80_wind_air.json."""
    return {tt: {c: {"flights": v["flights"], **v["route_length_air_over_ground"]} for c, v in A["cells"][tt]["open"]["40-80km"].items()} for tt in TERRAINS}


def figure(src=None, dirs=None, width=4.1, air=None):
    """figures/wind_share.{pdf,png} (+ the freeze figures folder): (a) share of the flights per 0.5 m/s bin of the day's wind, step lines per terrain, medians as triangles on top;
    (b) share of the flights of each wind class that come home (returned, rho < 0.2), point and band per terrain; (c) route length through the air over the route length over the ground, open
    flights of 40-80 km (`relief80_wind_air.json`, `air`), per wind class and terrain. Drawn at `width` inches (0.58 of the 7.1 in text of the two-column outline) so
    that 8 pt text stays 8 pt."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analyses.motion import figstyle as fs
    from common import palette
    J = json.loads((src or OUT).read_text())["terrains"]
    A = air_over_ground(json.loads((air or AIR_JSON).read_text()))
    fs.apply()
    key = {"LL": "lowland", "LM": "low", "HM": "high"}
    label = {"LL": "lowland", "LM": "low mountains", "HM": "high mountains"}
    fig, (ax, bx, cx) = plt.subplots(3, 1, figsize=(width, 6.1), gridspec_kw=dict(hspace=0.55))
    edges = BIN_MS * np.arange(N_BIN + 1)
    for tt in TERRAINS:
        col = palette.TERRAIN[key[tt]]
        h = 100 * np.array([c["value"] for c in J[tt]["histogram"]["share"]], float)
        ax.stairs(h, edges, color=col, lw=fs.LW + 0.4, label=label[tt])
        ax.plot([J[tt]["median_wind"]["value"]], [1.02], marker="v", ms=5, color=col, mec="0.2", mew=0.4, transform=ax.get_xaxis_transform(), clip_on=False)
    for x in (2, 3, 4):
        ax.axvline(x, color=fs.GUIDE, lw=0.6, ls=":", zorder=0)
    ax.set_xlim(0, edges[-1])
    ax.set_ylim(0, None)
    ax.set_xlabel("wind of the day (m/s), last bin 7.5+")
    ax.set_ylabel(f"flights per {BIN_MS:g} m/s (%)")
    ax.legend(frameon=False, loc="upper right", handlelength=1.6, fontsize=8)
    off = {"LL": -0.2, "LM": 0.0, "HM": 0.2}

    def points(a, tt, cells, scale):
        """Points with bands of the wind classes of `cells` ({class: {value, band, flights}}) that have a value and >= MIN_FLIGHTS flights, at the class index + the terrain's offset."""
        use = [j for j, c in enumerate(CLASSES) if c in cells and cells[c]["value"] is not None and cells[c]["flights"] >= MIN_FLIGHTS]
        v = scale * np.array([cells[CLASSES[j]]["value"] for j in use], float)
        lo = scale * np.array([cells[CLASSES[j]]["band"][0] for j in use], float)
        hi = scale * np.array([cells[CLASSES[j]]["band"][1] for j in use], float)
        col = palette.TERRAIN[key[tt]]
        a.errorbar(np.array(use) + off[tt], v, yerr=[v - lo, hi - v], color=col, ecolor=col, fmt="o", ms=4, mec="0.2", mew=0.4, elinewidth=1.2, capsize=2)

    for tt in TERRAINS:
        points(bx, tt, J[tt]["returned"], 100)
        points(cx, tt, {c: {**v, "flights": v.get("flights", MIN_FLIGHTS)} for c, v in A[tt].items() if c != "covered"}, 1)
    for a in (bx, cx):
        a.set_xticks(range(len(CLASSES)))
        a.set_xticklabels(CLASSES)
        a.set_xlim(-0.5, len(CLASSES) - 0.5)
        a.set_xlabel("wind of the day (m/s)")
    bx.set_ylim(0, 100)
    bx.set_ylabel("flights that come home, ρ < 0.2 (%)")
    cx.axhline(1, color=fs.GUIDE, lw=0.6, ls=":", zorder=0)
    cx.set_ylim(0.4, 1.05)
    cx.set_ylabel("air route / ground route")
    fs.letter(ax, "a", x=-0.2)
    fs.letter(bx, "b", x=-0.2)
    fs.letter(cx, "c", x=-0.2)
    for d in dirs or (wt.HERE / "figures", fz.PAPER_OUT / "freeze" / "figures"):
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(d / f"wind_share.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("analysis", "figure", "all"), default="all")
    p.add_argument("--boots", type=int, default=N_BOOT)
    a = p.parse_args()
    if a.stage in ("analysis", "all"):
        analysis(a.boots)
    if a.stage in ("figure", "all"):
        figure()


if __name__ == "__main__":
    main()
