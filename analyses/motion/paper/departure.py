"""Departure check: how much do the headline motion numbers move when a flight's cross-country starts at departure (first exit beyond 3 km
from the take-off) instead of at take-off? Pure functions and the full-population parts (per-flight departure table, turn-backs before / after,
phase durations after departure); the pieces and sums of the sample are in departure_sample.py, the JSON is assembled by departure_json.py.

    common/memguard.sh 3 uv run python -m analyses.motion.paper.departure --table       # relief80_extra/departure_3km.parquet
    common/memguard.sh 3 uv run python -m analyses.motion.paper.departure --turnbacks    # out/relief80_departure_turnbacks.json
    common/memguard.sh 4 uv run python -m analyses.motion.paper.departure --durations    # out/relief80_departure_durations.json

Departure time: the first time the coarse route (500 m) is at least R_DEP_M from its first point (the take-off), by linear interpolation between the coarse
points; clock = seconds since the first cleaned fix, which is the clock of `t_since_start_s` of the turn-backs and (to a few seconds) the viewer clock of
the phase table. A flight that never gets 3 km away has no departure (NaN): it has no cross-country, so the cut leaves it out.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
R_DEP_M = 3000.0
TABLE = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80_extra/departure_3km.parquet")
RHO = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80_extra/opening_rho02_08.parquet")
OUT_TB = fz.out("relief80_departure_turnbacks.json")
OUT_DUR = fz.out("relief80_departure_durations.json")
N_BOOT = fz.nboot(200)
TERRAIN_SHORT = {"lowland": "lowland", "low mountains": "low", "high mountains": "high"}
PHASES = ("glide", "search", "climb", "break")


def crossing(t, d, r=R_DEP_M):
    """(time, index of the first point beyond r) at which the sampled distance d(t) first reaches r, by linear interpolation between the
    two samples around it; (NaN, -1) if it never does. A route that starts beyond r departs at its first time."""
    hit = np.flatnonzero(np.asarray(d) >= r)
    if not len(hit):
        return np.nan, -1
    i = int(hit[0])
    if i == 0:
        return float(t[0]), 0
    f = (r - d[i - 1]) / (d[i] - d[i - 1])
    return float(t[i - 1] + f * (t[i] - t[i - 1])), i


def flight_departure(s, x, y, t, r=R_DEP_M):
    """dict(t_dep, s_dep, duration, L) of a coarse route (arc s, positions x, y, time t since the first fix): departure time and arc position
    (NaN if the route never gets r from its first point), duration and length of the route."""
    px, py = np.asarray(x, float) - x[0], np.asarray(y, float) - y[0]
    d = np.hypot(px, py)
    td, i = crossing(t, d, r)
    sd = np.nan
    if i == 0:
        sd = float(s[0])
    elif i > 0:
        sd = float(s[i]) if t[i] <= t[i - 1] else float(s[i - 1] + (td - t[i - 1]) / (t[i] - t[i - 1]) * (s[i] - s[i - 1]))
    return dict(t_dep=td, s_dep=sd, duration=float(t[-1] - t[0]), L=float(s[-1]), dmax=float(d.max()))


def chunk_departures(path):
    """One row per flight of a chunk of the turn-back cache, in the order of the chunk."""
    z = np.load(path)
    oc = np.r_[0, np.cumsum(z["n_coarse"])]
    cs, cx, cy, ct = (z[k].astype(float) for k in ("cs", "cx", "cy", "ct"))
    return pd.DataFrame([flight_departure(cs[a:b], cx[a:b], cy[a:b], ct[a:b]) for a, b in zip(oc[:-1], oc[1:])])


_POPULATION = {}


def population():
    """Set of the flight ids that have a departure in BOTH senses: the coarse-route one of departure_3km.parquet (this table: routes, turn-backs, rho, C(u)) and the raw-fix
    one (read_flight: pieces, alpha*, MSD, clock). A flight with the raw-fix departure but no coarse-route one (279 flights of the relief80 population, 298 with a piece before
    the minimum-glide cut) is left out of every cut run, so that the two cuts describe the same flights. Flights that are not in the table are out too."""
    if "ids" not in _POPULATION:
        t = pd.read_parquet(TABLE, columns=["flight_id", "t_dep"])
        _POPULATION["ids"] = set(t.loc[t["t_dep"].notna(), "flight_id"].astype(np.int64).tolist())
    return _POPULATION["ids"]


def cut_piece(t0, xy, glide, t_dep, min_len=30):
    """The part of a 1 s piece (first second t0, positions xy (N, 2), glide flags) that is at or after t_dep: (t0', xy', glide') or None if nothing, or fewer
    than min_len seconds (pieces.MIN_PIECE_S, the length below which the labels drop a piece), is left. A piece that starts after t_dep is unchanged."""
    n = len(xy)
    i0 = max(0, int(np.ceil(t_dep - t0 - 1e-9)))
    if n - i0 < min_len:
        return None
    return t0 + i0, xy[i0:], glide[i0:]


def share_before(t_dep, duration):
    """Share of the flight time before departure: 1 for a flight without departure."""
    t_dep, duration = np.asarray(t_dep, float), np.asarray(duration, float)
    return np.where(np.isnan(t_dep), 1.0, np.minimum(t_dep, duration) / duration)


def build_table():
    """departure_3km.parquet: one row per flight of the turn-back cache (order of its flights.parquet): flight_id, terrain, closed, t_dep, s_dep, duration, L,
    dmax, share_before; rho and opening_class (open, between, returned: the measured opening) when opening_rho02_08.parquet exists."""
    fl = rc.load_flights(with_profile90=False)
    parts = [chunk_departures(f) for f in rc.chunk_files()]
    d = pd.concat(parts, ignore_index=True)
    assert len(d) == len(fl), (len(d), len(fl))
    out = pd.concat([fl[["flight_id", "profile_80", "closed", "region"]].rename(columns={"profile_80": "terrain"}), d], axis=1)
    out["share_before"] = share_before(out["t_dep"], out["duration"])
    if RHO.exists():
        r = pd.read_parquet(RHO, columns=["flight_id", "rho", "opening_class"])
        out = out.merge(r, on="flight_id", how="left")
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(TABLE)
    return out


def groups(t):
    """{name: mask} of the departure table: the three terrains, each split open / closed (declared type), and every rho class when the column exists."""
    out = {}
    for terr in rc.TERRAINS:
        m = (t["terrain"] == terr).to_numpy()
        out[terr] = m
        for oc, c in (("open", ~t["closed"].to_numpy(bool)), ("closed", t["closed"].to_numpy(bool))):
            out[f"{terr}/{oc}"] = m & c
    return out


def summary_time(t):
    """The numbers of step 1 per group: flights, share without departure, median time to departure (flights with one), median and mean share of the
    time before departure (all flights, a flight without departure counts 1), and the time-weighted share (sum before / sum of durations)."""
    out = {}
    for name, m in groups(t).items():
        x = t[m]
        dep = x["t_dep"].notna()
        out[name] = {"flights": int(len(x)), "share_no_departure": float((~dep).mean()), "median_t_dep_s": float(x.loc[dep, "t_dep"].median()),
                     "median_share_before": float(x["share_before"].median()), "mean_share_before": float(x["share_before"].mean()),
                     "time_share_before": float((x["share_before"] * x["duration"]).sum() / x["duration"].sum()),
                     "time_share_before_departing": float((x.loc[dep, "share_before"] * x.loc[dep, "duration"]).sum() / x.loc[dep, "duration"].sum())}
    if "opening_class" in t.columns:
        for c in sorted(t["opening_class"].dropna().unique()):
            m = (t["opening_class"] == c).to_numpy()
            x = t[m]
            dep = x["t_dep"].notna()
            out[f"rho/{c}"] = {"flights": int(len(x)), "share_no_departure": float((~dep).mean()), "median_t_dep_s": float(x.loc[dep, "t_dep"].median()),
                               "median_share_before": float(x["share_before"].median()),
                               "time_share_before": float((x["share_before"] * x["duration"]).sum() / x["duration"].sum())}
    return out


# ------------------------------------------------------------------------------------------------------------- turn-backs
def tb_counts(t, events):
    """(before, after) turn-back counts per flight of the departure table `t`: turn-backs strictly before / at or after t_dep (all before for a flight without
    departure); `events`: DataFrame with flight_id and t_since_start_s."""
    pos = pd.Series(np.arange(len(t)), index=t["flight_id"].to_numpy())
    i = pos.reindex(events["flight_id"].to_numpy()).to_numpy()
    ok = ~np.isnan(i)
    i = i[ok].astype(int)
    te = events["t_since_start_s"].to_numpy(float)[ok]
    td = t["t_dep"].to_numpy(float)[i]
    before = np.isnan(td) | (te < td)
    nb = np.bincount(i[before], minlength=len(t))
    na = np.bincount(i[~before], minlength=len(t))
    return nb, na


def turnback_rates(t, events, n_boot=N_BOOT):
    """Per group: turn-backs per 100 km before departure (route before s_dep; the whole route for a flight without departure) and after departure
    (route after s_dep; flights with a departure), with the 90% two-way bootstrap bands (pilots x days, n_boot draws), and the counts."""
    nb, na = tb_counts(t, events)
    fl = rc.load_flights(with_profile90=False)
    assert (fl["flight_id"].to_numpy() == t["flight_id"].to_numpy()).all()
    tw = rc.TwoWay(fl, n_boot=n_boot)
    dep = t["t_dep"].notna().to_numpy()
    L = t["L"].to_numpy(float)
    L_before = np.where(dep, np.nan_to_num(t["s_dep"].to_numpy(float)), L)
    L_after = np.where(dep, L - np.nan_to_num(t["s_dep"].to_numpy(float)), 0.0)
    out = {}
    for name, m in groups(t).items():
        r_b = rc.boot_rate(nb, L_before, m, tw)
        r_a = rc.boot_rate(na, L_after, m & dep, tw)
        r_all = rc.boot_rate(nb + na, L, m, tw)
        out[name] = {"flights": int(m.sum()), "flights_with_departure": int((m & dep).sum()), "turnbacks_before": int(nb[m].sum()), "turnbacks_after": int(na[m].sum()),
                     "km_before": float(L_before[m].sum() / 1e3), "km_after": float(L_after[m].sum() / 1e3),
                     "rate_before": r_b[0], "rate_before_band": [r_b[1], r_b[2]], "rate_after": r_a[0], "rate_after_band": [r_a[1], r_a[2]],
                     "rate_all": r_all[0], "rate_all_band": [r_all[1], r_all[2]],
                     "share_turnbacks_before": float(nb[m].sum() / max(1, nb[m].sum() + na[m].sum())),
                     "share_km_before": float(L_before[m].sum() / L[m].sum())}
    return out


# ------------------------------------------------------------------------------------------------------------- durations
def km_median(durations, censored, cell, n_cells, draws):
    """Kaplan-Meier median of the durations (censored ones are lower bounds), and its draws for the weights `draws` (n_draws, n_cells) over the cells; as
    durations/fit.py: counts per integer second in every cell."""
    from analyses.motion.decomposition import twoway
    from analyses.motion.durations import fit

    vals = np.unique(durations)
    n_v = len(vals)
    j = np.searchsorted(vals, durations)
    from scipy.sparse import coo_matrix

    E = coo_matrix((np.ones((~censored).sum()), (cell[~censored], j[~censored])), shape=(n_cells, n_v)).tocsr()
    C = coo_matrix((np.ones(censored.sum()), (cell[censored], j[censored])), shape=(n_cells, n_v)).tocsr()
    v = vals.astype(float)
    point = float(fit.quantile(v, fit.km(np.asarray(E.sum(0)).ravel(), np.asarray(C.sum(0)).ravel()), 0.5))
    boots = []
    for a in range(0, len(draws), fit.CHUNK):
        w = draws[a:a + fit.CHUNK].astype(float)
        boots.append(fit.quantile(v, fit.km((E.T @ w.T).T, (C.T @ w.T).T), 0.5))
    lo, hi = twoway.band(point, np.concatenate(boots))  # the band of the summary: value -+ Z sd with the pilot x block variance of twoway.py (percentiles under XC_FREEZE)
    return point, [float(lo), float(hi)]


def phase_medians(t, n_boot=N_BOOT):
    """{phase: {median, band, events, censored}} of a phase table t (columns kind, cls, duration, censored, pilot, block), as durations/fit.py
    (searches: found and refound are events, failed and cut censored); bands with the two-way draws of twoway.py (pilots x blocks)."""
    from analyses.motion.decomposition import twoway
    from analyses.motion.durations import fit

    t = t.copy()
    for k in ("pilot", "block"):
        t[k] = np.unique(t[k].to_numpy(), return_inverse=True)[1].ravel().astype(np.int32)
    sets, cells = fit.phase_sets(t)
    nb = int(t["block"].max()) + 1
    day = None
    if fz.FREEZE:  # pigeonhole pilot x day: the day of a (pilot, block) cell is that of its phases (blocks nest in days)
        key = t["pilot"].to_numpy(np.int64) * nb + t["block"].to_numpy()
        d = twoway.day_codes(t["date"].to_numpy(), t["flight_id"].to_numpy())
        day = pd.Series(d, index=key).groupby(level=0).first().reindex(cells).to_numpy()
    draws = twoway.counts(cells // nb, cells % nb, np.random.default_rng(twoway.SEED), n_boot, day=day)
    out = {}
    for name in PHASES:
        (de, ce), (dc, cc) = sets[name]
        d = np.concatenate([de, dc])
        cell = np.concatenate([ce, cc])
        cens = np.r_[np.zeros(len(de), bool), np.ones(len(dc), bool)]
        med, band = km_median(d, cens, cell, len(cells), draws)
        out[name] = {"median": med, "band": band, "events": int(len(de)), "censored": int(len(dc))}
    return out


def durations(tab):
    """Median durations per terrain (and open / closed) of all phases and of those after departure, from the phase table of the relief80 cache."""
    from analyses.motion.durations import phases

    cols = ["flight_id", "kind", "cls", "duration", "censored", "t_start", "pilot", "block"]
    t = pd.read_parquet(phases.CACHE / phases.NAME / "phases.parquet", columns=cols)
    if fz.FREEZE:  # the pigeonhole draws calendar days: the date of every phase from the flight table
        dates = rc.load_flights(with_profile90=False).drop_duplicates("flight_id").set_index("flight_id")["date"]
        t["date"] = t["flight_id"].map(dates).fillna("").astype(str).to_numpy()
    order = np.argsort(tab["flight_id"].to_numpy())
    ids = tab["flight_id"].to_numpy()[order]
    row = np.searchsorted(ids, t["flight_id"].to_numpy())
    row = np.minimum(row, len(ids) - 1)
    found = ids[row] == t["flight_id"].to_numpy()
    tcode = np.where(found, pd.Categorical(tab["terrain"].to_numpy()[order], categories=list(rc.TERRAINS)).codes[row], -1).astype(np.int8)
    closed = np.where(found, tab["closed"].to_numpy(bool)[order][row], False)
    t["t_dep"] = np.where(found, tab["t_dep"].to_numpy(float)[order][row], np.nan)  # NaN: no departure, so no phase after it
    del row, found
    out = {}
    for name, m in {**{terr: tcode == i for i, terr in enumerate(rc.TERRAINS)},
                    **{f"{terr}/{oc}": (tcode == i) & (closed == (oc == "closed")) for i, terr in enumerate(rc.TERRAINS) for oc in ("open", "closed")}}.items():
        x = t[m]
        after = x[x["t_start"].to_numpy() >= x["t_dep"].to_numpy()]
        out[name] = {"all": phase_medians(x), "after_departure": phase_medians(after), "phases_all": int(len(x)), "phases_after": int(len(after))}
        print(name, {k: (out[name]['all'][k]['median'], out[name]['after_departure'][k]['median']) for k in PHASES}, flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", action="store_true")
    p.add_argument("--turnbacks", action="store_true")
    p.add_argument("--durations", action="store_true")
    a = p.parse_args()
    if a.table:
        t = build_table()
        print(len(t), json.dumps(summary_time(t)["lowland"]))
    t = pd.read_parquet(TABLE)
    assert len(t) > 0
    if a.turnbacks:
        ev = pd.read_parquet(rc.CACHE.parent / "turnbacks_events.parquet", columns=["flight_id", "t_since_start_s"])
        OUT_TB.write_text(json.dumps(fz.stamp(turnback_rates(t, ev), "relief80, routes before and after the departure cut (dep3km): turn-back rates")))
        print(OUT_TB)
    if a.durations:
        OUT_DUR.write_text(json.dumps(durations(t)))
        print(OUT_DUR)


if __name__ == "__main__":
    main()
