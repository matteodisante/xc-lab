"""Test of the divide network against the OpenStreetMap crests (natural=ridge, natural=arete) on the four windows of
dem_resolution.py at 25 m, with the crest curves of the `ridges` pipeline as the reference to beat.

    uv run python -m analyses.motion.crests.divides_osm <window> [--figure]     # one process per window
    uv run python -m analyses.motion.crests.divides_osm --table                 # the four windows side by side
    uv run python -m analyses.motion.crests.divides_osm --fetch                 # the OSM crests of both ranges (run_paths.py)

Precision: share of our selected length within BUF_M of an OSM crest (a lower bound: the OSM crests are incomplete).
Recall: share of the OSM crest length within BUF_M of ours. Pieces per OSM crest: connected pieces of ours (or curves of
the old pipeline) that cover at least MIN_COVER_M of the crest. Results go to out/test/divides_<window>.json.
"""

import argparse
import json
import resource
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from analyses.motion.crests import curves
from analyses.motion.crests import dem_resolution as dr
from analyses.motion.crests import divides, geo

OSM_DIR = Path("/Volumes/SSD_DATA/xc-lab/motion/crests/osm")
OUT = Path(__file__).parent / "out" / "test"
OVERPASS = "https://overpass-api.de/api/interpreter"
TIMEOUT_S = {"window": 90, "range": 180}  # why: the server stops a query at its timeout; a tile of a range is larger than a window
TILE_DEG = 1.0  # why: the public server answers 502 to a query on a box of several degrees; a box of 2 x 2 degrees took 45 s
CELL = 25.0
BUF_M = 100.0  # why: 4 cells; a hand-drawn OSM crest lies tens of metres off the crest of the DEM
OSM_STEP_M = 10.0  # why: finer than a cell, so that every crest length is counted by points
MIN_CREST_M = 2000.0  # why: shorter OSM crests say nothing about the pieces of a path
MIN_COVER_M = 500.0  # why: a piece that only touches a crest at a junction is not a piece of it
START = dict(valley=divides.STREAM_KM2, dd=divides.DD_MIN_M, hr=divides.HR_MIN_M)
FACTORS = (0.5, 2.0)
SETTINGS = [("base", dict(START))] + [(f"{k} x{f:g}", {**START, k: START[k] * f}) for k in START for f in FACTORS]
SETTINGS.append(("all divides", dict(START, dd=0.0, hr=-np.inf)))  # the recall that no selection can exceed
SWEEP_DD = (0, 1000, 2000, 3000, 4000, 5000, 7500, 10000, 15000, 20000, 30000)  # m: recall against length, to compare at the length of the old curves


# --- OSM ------------------------------------------------------------------------------------------------------

def lonlat_box(box):
    t = Transformer.from_crs(2154, 4326, always_xy=True)
    lon, lat = zip(*[t.transform(x, y) for x in (box[0], box[2]) for y in (box[1], box[3])])
    return min(lat), min(lon), max(lat), max(lon)


def boxes():
    """{name: (kind, Lambert-93 box (x0, y0, x1, y1) in m)} of the four windows and the two ranges."""
    out = {w: ("window", box) for w, (_, box) in dr.WINDOWS.items()}
    for r in geo.REGIONS:
        x0, x1, y0, y1 = geo.region_box(r)
        out[r] = ("range", (x0 * 1000.0, y0 * 1000.0, x1 * 1000.0, y1 * 1000.0))
    return out


def query(bbox, timeout=TIMEOUT_S["window"]):
    b = ",".join(v if isinstance(v, str) else f"{v:.4f}" for v in bbox)
    return f'[out:json][timeout:{timeout}];\n(way["natural"="ridge"]({b});\n way["natural"="arete"]({b}););\nout geom;\n'


def request(bbox, timeout):
    """Raw Overpass response (bytes) of the crests in a WGS84 bounding box; None when the server does not answer."""
    req = urllib.request.Request(OVERPASS, urllib.parse.urlencode({"data": query(bbox, timeout)}).encode(), {"User-Agent": "xc-lab-crest-test/0.1"})
    for attempt in range(8):  # the public server answers 502, 429 or 504 when busy, or a remark when the query is cut
        try:
            raw = urllib.request.urlopen(req, timeout=timeout + 60).read()
            if "remark" not in json.loads(raw):
                return raw
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(20 * (attempt + 1))
    return None


def tiles(bbox, size=TILE_DEG):
    """The WGS84 box (S, W, N, E) cut into tiles of at most `size` degrees."""
    s, w, n, e = bbox
    la, lo = np.linspace(s, n, int(np.ceil((n - s) / size)) + 1), np.linspace(w, e, int(np.ceil((e - w) / size)) + 1)
    return [(la[i], lo[j], la[i + 1], lo[j + 1]) for i in range(len(la) - 1) for j in range(len(lo) - 1)]


def fetch_osm(name, box, kind):
    """Raw Overpass responses of the crests in the bounding box of `box` (Lambert-93): a window in one query saved to
    OSM_DIR/<name>.json; a range in tiles of TILE_DEG degrees, each raw response in OSM_DIR/<name>_tiles/, and the union of
    their ways (by id) in OSM_DIR/<name>.json. Tiles already saved are not asked again."""
    f = OSM_DIR / f"{name}.json"
    if not f.exists():
        OSM_DIR.mkdir(parents=True, exist_ok=True)
        timeout = TIMEOUT_S[kind]
        if kind == "window":
            raw = request(lonlat_box(box), timeout)
            f.write_bytes(raw)
        else:
            (OSM_DIR / f"{name}_tiles").mkdir(exist_ok=True)
            ways, stamps = {}, []
            for i, bb in enumerate(tiles(lonlat_box(box))):
                g = OSM_DIR / f"{name}_tiles" / f"{i:02d}.json"
                if not g.exists():
                    raw = request(bb, timeout)
                    assert raw is not None, f"tile {i} of {name}: the server did not answer"
                    g.write_bytes(raw)
                    time.sleep(5)
                d = json.loads(g.read_text())
                stamps.append(d["osm3s"]["timestamp_osm_base"])
                ways.update({el["id"]: el for el in d["elements"] if el["type"] == "way"})
            f.write_text(json.dumps({"osm3s": {"timestamp_osm_base": min(stamps), "timestamp_osm_base_last": max(stamps), "tiles": len(stamps)},
                                     "elements": list(ways.values())}))
        time.sleep(5)
    return json.loads(f.read_text())


def write_osm_readme():
    rows = []
    for name, (kind, box) in boxes().items():
        if (OSM_DIR / f"{name}.json").exists():
            d = json.loads((OSM_DIR / f"{name}.json").read_text())
            stamp = d["osm3s"]["timestamp_osm_base"] + (f" to {d['osm3s']['timestamp_osm_base_last']}" if "tiles" in d["osm3s"] else "")
            rows.append(f"| {name} | {kind} | {', '.join(f'{v:.4f}' for v in lonlat_box(box))} | {d['osm3s'].get('tiles', 1)} | {stamp} | "
                        f"{len([el for el in d['elements'] if el['type'] == 'way'])} |")
    (OSM_DIR / "README.md").write_text(
        "# OSM crests of the test windows and of the two ranges\n\nRaw Overpass API responses (`out geom`); read by `divides_osm.py` "
        f"and `run_paths.py`. Data: OpenStreetMap contributors (ODbL). Fetched {time.strftime('%Y-%m-%d')} from {OVERPASS}.\n\n"
        "The four windows are those of `analyses/motion/crests/dem_resolution.py`, one query each, one file `<window>.json`. `alps` "
        "and `pyrenees` are the boxes of the tiles of the departments of `geo.REGIONS` (the whole range at 25 m). The public "
        f"server refuses a query on a box of several degrees, so a range is asked in tiles of at most {TILE_DEG:g} degree: the "
        "raw response of every tile is in `<range>_tiles/`, and `<range>.json` is the union of their ways by id (a way "
        "crossing a tile edge is answered by both). The bounding box (south,west,north,east) is that of the Lambert-93 corners "
        "of the box in WGS84, a little larger than the box; the tests clip to the Lambert-93 box.\n\n"
        f"Query (timeout 90 s for a window, {TIMEOUT_S['range']} s for a tile of a range):\n\n"
        "```\n" + query(("S", "W", "N", "E")) + "```\n\n| name | kind | bbox S,W,N,E | queries | OSM data timestamp | ways |\n|---|---|---|---|---|---|\n"
        + "\n".join(rows) + "\n")


def osm_crests(name, box):
    """Points every OSM_STEP_M along the OSM crests inside the box (Lambert-93 m), and the crest (ways sharing a node)
    of each point."""
    t = Transformer.from_crs(4326, 2154, always_xy=True)
    ways = [el for el in fetch_osm(name, box, boxes()[name][0])["elements"] if el["type"] == "way"]
    owner, pairs = {}, []
    for i, el in enumerate(ways):
        for n in el["nodes"]:
            if n in owner:
                pairs.append((owner[n], i))
            owner[n] = i
    _, crest = connected_components(coo_matrix((np.ones(len(pairs), bool), tuple(np.array(pairs, int).reshape(-1, 2).T)),
                                               shape=(len(ways),) * 2), directed=False)
    pts, who = [], []
    for i, el in enumerate(ways):
        x, y = t.transform([p["lon"] for p in el["geometry"]], [p["lat"] for p in el["geometry"]])
        s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        u = np.arange(0, s[-1] + 1e-9, OSM_STEP_M)
        p = np.c_[np.interp(u, s, x), np.interp(u, s, y)]
        p = p[(p[:, 0] >= box[0]) & (p[:, 0] <= box[2]) & (p[:, 1] >= box[1]) & (p[:, 1] <= box[3])]
        pts.append(p)
        who += [crest[i]] * len(p)
    return np.concatenate(pts), np.array(who)


# --- scores ---------------------------------------------------------------------------------------------------

def side_xy(e, w, org):
    """Midpoints (Lambert-93 m) of the sides e of a grid of width w whose cell (0, 0) has its centre at org."""
    v = e.astype(np.int64)
    x = org[0] - CELL / 2 + CELL * (v % (w + 1))
    y = org[1] + CELL / 2 - CELL * (v // (w + 1))
    return np.c_[x.mean(axis=1), y.mean(axis=1)]


def components(e):
    """Connected piece (by shared corners) of each side of e."""
    nodes, inv = np.unique(e, return_inverse=True)
    inv = inv.reshape(-1, 2)
    g = coo_matrix((np.ones(len(inv), bool), (inv[:, 0], inv[:, 1])), shape=(len(nodes),) * 2)
    return connected_components(g, directed=False)[1][inv[:, 0]]


def inside(p, box):
    return (p[:, 0] >= box[0]) & (p[:, 0] <= box[2]) & (p[:, 1] >= box[1]) & (p[:, 1] <= box[3])


def score(ours, label, step, osm, crest):
    """Precision, recall, F1, and the pieces of `ours` (points every `step` m, `label`: their piece) on each OSM crest of
    at least MIN_CREST_M: median over the crests that have one, the share of crests that have none and the share in exactly one."""
    d_o, _ = cKDTree(osm).query(ours)
    d_s, near = cKDTree(ours).query(osm)
    prec, rec = float((d_o <= BUF_M).mean()), float((d_s <= BUF_M).mean())
    n_pieces = []
    for c in np.unique(crest):
        sel = crest == c
        if sel.sum() * OSM_STEP_M < MIN_CREST_M:
            continue
        lab, cnt = np.unique(label[near[sel & (d_s <= BUF_M)]], return_counts=True)
        n_pieces.append(int((cnt * OSM_STEP_M >= MIN_COVER_M).sum()))
    n_pieces = np.array(n_pieces)
    got = n_pieces[n_pieces > 0]
    return dict(precision=prec, recall=rec, f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                km=len(ours) * step / 1e3, crests=len(n_pieces), uncovered=float((n_pieces == 0).mean()), one=float((n_pieces == 1).mean()),
                pieces_median=float(np.median(got)) if len(got) else None, pieces_mean=float(got.mean()) if len(got) else None)


def run(window, figure):
    t0 = time.time()
    region, box = dr.WINDOWS[window]
    big = (box[0] - dr.MARGIN_M, box[1] - dr.MARGIN_M, box[2] + dr.MARGIN_M, box[3] + dr.MARGIN_M)
    z, org = dr.read_dem(CELL, big)
    w = z.shape[1]
    osm, crest = osm_crests(window, box)
    res = dict(window=window, osm_km=len(osm) * OSM_STEP_M / 1e3, osm_crests=len(np.unique(crest)), settings={})
    old, _ = dr.crest_curves(z, org, CELL, curves.SMOOTH_M, box)
    res["old"] = score(np.concatenate(old), np.concatenate([np.full(len(c), i) for i, c in enumerate(old)]), curves.STEP, osm, crest)
    nets = {}
    for name, p in SETTINGS:
        if p["valley"] not in nets:
            e, hr, diag = divides.extract(z, p["valley"], CELL)
            nets[p["valley"]] = (e, divides.network(e, w, CELL, hr, diag))
        e, net = nets[p["valley"]]
        keep, sides = divides.select(net, p["dd"], p["hr"])
        es, xy = e[sides], side_xy(e[sides], w, org)
        ok = inside(xy, box)
        r = dict(params={k: float(v) for k, v in p.items()}, segments=int(keep.sum()))
        r["pieces"] = score(xy[ok], components(es)[ok], CELL, osm, crest)
        r["segment_pieces"] = {k: v for k, v in score(xy[ok], net.seg[sides][ok], CELL, osm, crest).items() if k.startswith("pieces")}
        res["settings"][name] = r
    e, net = nets[START["valley"]]
    res["sweep"] = []
    for dd in SWEEP_DD:
        sides = divides.select(net, dd, START["hr"])[1]
        xy = side_xy(e[sides], w, org)[inside(side_xy(e[sides], w, org), box)]
        sc = score(xy, np.zeros(len(xy), int), CELL, osm, crest)
        res["sweep"].append(dict(dd=dd, km=sc["km"], precision=sc["precision"], recall=sc["recall"]))
    res["seconds"] = time.time() - t0
    res["peak_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"divides_{window}.json").write_text(json.dumps(res, indent=1))
    print(f"{window}: {res['seconds']:.0f} s, peak {res['peak_gb']:.2f} GB")
    if figure:
        draw(window, z, org, box, nets[START["valley"]], old)


def draw(window, z, org, box, net_e, old):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    e, net = net_e
    w = z.shape[1]
    keep, sides = divides.select(net)
    zz = z.astype(float)
    gy, gx = np.gradient(zz, CELL)
    shade = np.clip(np.cos(np.pi / 4) * (gx * np.sin(np.deg2rad(315)) + gy * np.cos(np.deg2rad(315))) + np.sin(np.pi / 4) * 0.5, 0, 1)
    ext = (org[0] - CELL / 2, org[0] + CELL * (w - 0.5), org[1] - CELL * (z.shape[0] - 0.5), org[1] + CELL / 2)
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(shade, extent=ext, cmap="gray", vmin=-0.4, vmax=1.1, origin="upper")
    for c in old:
        ax.plot(c[:, 0], c[:, 1], color="#E69F00", lw=0.6, alpha=0.8)
    v = e[sides].astype(np.int64)
    xy = np.stack([org[0] - CELL / 2 + CELL * (v % (w + 1)), org[1] + CELL / 2 - CELL * (v // (w + 1))], axis=2)  # (sides, corners, x y)
    lc = LineCollection(xy, array=net.dd[net.seg[sides]], cmap="viridis", linewidths=2.2)
    ax.add_collection(lc)
    osm, _ = osm_crests(window, box)
    ax.plot(osm[:, 0], osm[:, 1], ".", color="#D81B60", ms=2.5)
    ax.plot([], [], ".", color="#D81B60", label="OSM ridge / arete")
    ax.plot([], [], color="#E69F00", label="old ridges curves")
    ax.legend(loc="lower left", fontsize=8)
    fig.colorbar(lc, ax=ax, shrink=0.7, label="divide distance $d_d$ (m) of the selected divides")
    ax.set_xlim(box[0], box[2])
    ax.set_ylim(box[1], box[3])
    ax.set_aspect("equal")
    ax.set_title(f"{window}: divides with $d_d$ >= {divides.DD_MIN_M:.0f} m and HR >= {divides.HR_MIN_M:.0f} m", fontsize=10)
    ax.set_xlabel("Lambert-93 x (m)")
    ax.set_ylabel("y (m)")
    fig.savefig(OUT / "divides_window.png", dpi=150, bbox_inches="tight")


def table():
    res = {w: json.loads((OUT / f"divides_{w}.json").read_text()) for w in dr.WINDOWS}
    print("window | setting | precision | recall | F1 | km | pieces per crest median/mean | crests | uncovered | segments per crest median")
    for w, r in res.items():
        rows = [("old curves", r["old"], {})] + [(n, s["pieces"], s["segment_pieces"]) for n, s in r["settings"].items()]
        for n, s, sp in rows:
            f = lambda v: "-" if v is None else f"{v:.1f}"
            print(f"{w} | {n} | {s['precision']:.2f} | {s['recall']:.2f} | {s['f1']:.2f} | {s['km']:.0f} | "
                  f"{f(s['pieces_median'])}/{f(s['pieces_mean'])} | {s['crests']} | {s['uncovered']:.2f} | {f(sp.get('pieces_median'))}")
    for n in ["old curves"] + [n for n, _ in SETTINGS]:
        g = [(r["old"] if n == "old curves" else r["settings"][n]["pieces"]) for r in res.values()]
        print(f"mean | {n} | " + " | ".join(f"{np.mean([x[k] for x in g]):.2f}" for k in ("precision", "recall", "f1")))
    for w, r in res.items():
        km = [x["km"] for x in r["sweep"]][::-1]
        rc = [x["recall"] for x in r["sweep"]][::-1]
        pr = [x["precision"] for x in r["sweep"]][::-1]
        print(f"{w}: at the length of the old curves ({r['old']['km']:.0f} km) our recall {np.interp(r['old']['km'], km, rc):.2f} "
              f"precision {np.interp(r['old']['km'], km, pr):.2f}; old recall {r['old']['recall']:.2f} precision {r['old']['precision']:.2f}; OSM {r['osm_km']:.0f} km")
    print("peak GB / s:", {w: (round(r["peak_gb"], 2), round(r["seconds"])) for w, r in res.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("window", nargs="?", choices=list(dr.WINDOWS))
    ap.add_argument("--figure", action="store_true")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--fetch", action="store_true", help="only fetch the OSM responses of the two ranges (and the README)")
    ap.add_argument("--windows", action="store_true", help="with --fetch: the four windows too")
    a = ap.parse_args()
    if a.fetch:
        for name, (kind, box) in boxes().items():
            if kind == "range" or a.windows:
                fetch_osm(name, box, kind)
        write_osm_readme()
    elif a.table:
        table()
    else:
        run(a.window, a.figure)


if __name__ == "__main__":
    main()
