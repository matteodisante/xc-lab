"""Shared pieces of the relief80 turn-back analyses: the cache, the flight table, the turn-back table, the subsets, the lengths classes.

Cache: run_relief80.CACHE (coarse routes and turn-backs of the flights of populations.parquet in the three Hammond terrains, purity 0.8).
Outputs of the analyses go to unified/out/relief80/<step>.json; relief80_figures.py merges them into paper/out/relief80_turns.json.
"""

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.unified import run_relief80 as rb

CACHE = rb.CACHE
HERE = Path(__file__).parent
OUT = HERE / "out" / "relief80"
PAPER = HERE.parent / "paper"
TERRAINS = ("lowland", "low mountains", "high mountains")
SHORT = {"lowland": "LL", "low mountains": "LM", "high mountains": "HM"}
OPEN_TYPES = ("Dist libre", "Dist 1 pt", "Dist 2 pts", "Dist 3 pts")
CLOSED_TYPES = ("triangle", "triangle FAI", "Aller-Retour", "Quadrilatère")
LENGTH_CLASSES_KM = ((20, 40), (40, 80), (80, 160), (160, 320))
N_BOOT = 1000  # the number freeze (XC_FREEZE=1, analyses/motion/freeze.py): 1000 draws, 95% bands
SEED = 20261209


def chunk_files():
    return sorted(glob.glob(str(CACHE / "chunk_*.npz")))


def load_flights(with_profile90=True):
    """flights.parquet of the cache (one row per flight, in chunk order), with profile_90 joined from populations.parquet when that column exists."""
    fl = pd.read_parquet(CACHE / "flights.parquet")
    if with_profile90:
        cols = pd.read_parquet(rb.POPULATIONS).columns
        if "profile_90" in cols:
            p = pd.read_parquet(rb.POPULATIONS, columns=["flight_id", "profile_90"])
            fl = fl.merge(p, on="flight_id", how="left")
    fl["pcode"] = pd.factorize(fl["pilot"])[0]
    return fl


def load_turnbacks(n_flights=None):
    """Turn-back table (flight = row of load_flights, s in m, ang in rad), from the chunks in the order of flights.parquet."""
    out, off = [], 0
    for f in chunk_files():
        z = np.load(f)
        out.append(pd.DataFrame({"flight": z["tb_flight"] + off, "s": z["tb_s"].astype(float), "ang": z["tb_ang"].astype(float)}))
        off += len(z["i"])
    t = pd.concat(out, ignore_index=True)
    assert n_flights is None or off == n_flights
    return t


def subsets(fl):
    """{name: boolean mask over fl}: the terrains, terrain x open/closed, the high mountains split by region (and open/closed), `all`."""
    out = {"all": np.ones(len(fl), bool)}
    closed = fl["closed"].to_numpy(bool)
    for t in TERRAINS:
        m = (fl["profile_80"] == t).to_numpy()
        out[t] = m
        out[f"{t}/open"], out[f"{t}/closed"] = m & ~closed, m & closed
    hm = (fl["profile_80"] == "high mountains").to_numpy()
    for r in ("alps", "pyrenees"):
        m = hm & (fl["region"] == r).to_numpy()
        out[f"high mountains/{r}"] = m
        out[f"high mountains/{r}/open"], out[f"high mountains/{r}/closed"] = m & ~closed, m & closed
    return out


def length_class(L_m):
    """Index of the length class LENGTH_CLASSES_KM of each route length (m), -1 outside."""
    k = np.full(len(L_m), -1)
    for i, (lo, hi) in enumerate(LENGTH_CLASSES_KM):
        k[(L_m >= lo * 1e3) & (L_m < hi * 1e3)] = i
    return k


def rate100(count, length_m):
    """Turn-backs per 100 km."""
    return 1e5 * np.asarray(count, float) / np.asarray(length_m, float)


class TwoWay:
    """Pigeonhole bootstrap of a flight table: pilots, calendar days and, under the default three-factor freeze (fz.FACTORS has "site"), take-off sites drawn independently with replacement
    (multinomial counts, in this order), a flight weighs a_pilot * b_day * c_site. The site of a flight comes from fz.site_codes(table["flight_id"]), so under the freeze the table needs a
    flight_id column. w(b) = weights of the flights in draw b (n_boot draws)."""

    def __init__(self, table, n_boot=N_BOOT, seed=SEED):
        rng = np.random.default_rng(seed)
        dates = table["date"].fillna("").to_numpy().astype(object)
        dates = np.where(dates == "", ["flight %d" % i for i in range(len(dates))], dates)  # a flight without a date is its own day
        self.pc = np.unique(table["pilot"], return_inverse=True)[1]
        self.dc = np.unique(dates, return_inverse=True)[1]
        self.sc = None
        if "site" in fz.FACTORS:
            if "flight_id" not in table:
                raise KeyError("the freeze draws take-off sites: the flight table needs a flight_id column (or set XC_FREEZE_FACTORS=pilot,day)")
            self.sc = np.unique(fz.site_codes(table["flight_id"].to_numpy()), return_inverse=True)[1].ravel()
        self.n_boot = n_boot
        self.A = rng.multinomial(self.pc.max() + 1, np.full(self.pc.max() + 1, 1 / (self.pc.max() + 1)), size=n_boot).astype(np.float32)
        self.B = rng.multinomial(self.dc.max() + 1, np.full(self.dc.max() + 1, 1 / (self.dc.max() + 1)), size=n_boot).astype(np.float32)
        self.C = None if self.sc is None else rng.multinomial(self.sc.max() + 1, np.full(self.sc.max() + 1, 1 / (self.sc.max() + 1)), size=n_boot).astype(np.float32)

    def w(self, b):
        w = self.A[b][self.pc] * self.B[b][self.dc]
        if self.C is not None:
            w = w * self.C[b][self.sc]
        return w.astype(np.float64)


def boot_rate(count, length_m, mask, tw, n_boot=None):
    """(rate, lo, hi): total count / total length per 100 km of the flights `mask` and the band (90%; 95% under XC_FREEZE) of the two-way bootstrap `tw` (TwoWay)."""
    c, L = np.asarray(count, float)[mask], np.asarray(length_m, float)[mask]
    r = np.empty(n_boot or tw.n_boot)
    for b in range(len(r)):
        w = tw.w(b)[mask]
        r[b] = rate100(w @ c, w @ L)
    return float(rate100(c.sum(), L.sum())), float(np.percentile(r, fz.PCT[0])), float(np.percentile(r, fz.PCT[1]))


def boot_rate_flights(count, length_m, n_boot=N_BOOT, seed=SEED):
    """(rate, lo, hi) with flights drawn with replacement (one-way; the two-way band is the one to quote)."""
    c, L = np.asarray(count, float), np.asarray(length_m, float)
    rng = np.random.default_rng(seed)
    r = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, len(c), len(c))
        r[b] = rate100(c[i].sum(), L[i].sum())
    return float(rate100(c.sum(), L.sum())), float(np.percentile(r, fz.PCT[0])), float(np.percentile(r, fz.PCT[1]))


def write_json(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        if isinstance(o, (float, np.floating)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o

    (OUT / f"{name}.json").write_text(json.dumps(clean(obj), indent=1))
