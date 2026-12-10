"""Does the slow memory of the lowland routes survive in cohorts of fixed route length, or is it the selection of long straight flights?

The pooled C(u) of model/autocorr.py lets a piece enter the lag u when its route length L >= u / SUPPORT, so at long u only long
pieces are left; in the plain the pooled C even rises again beyond 25 km. Here C(u) is measured in fixed cohorts: the pieces whose
route length lies in a class [a, b), at the lags u <= a only, where every piece of the class reaches the lag (model/turnback_facts.py
`cohort_C`). If the classes give the same C at the same u, the slow decay is a property of the motion; if the longer class lies above,
it is selection.

Per population (plain, hill from the lowland cache; alps, pyrenees from the mountain cache) and class:
- C at 3, 10, 20 km with the 90% band of N_BOOT flight bootstraps (flights drawn with replacement, all their pieces together);
- two fits of log C on the lags FIT_FROM_M <= u <= the lag of the minimum of C (the tail rule of autocorr.tail_window): exponential
  (log C against u, length ell) and power law (log C against log u, exponent beta), their rms residuals, beta with its band.
  beta < 1 for a power law at all u would give MSD ~ s^(2 - beta), no random-walk asymptote; beta and the plateau are both quoted.

    common/memguard.sh 3 uv run python -m analyses.motion.lowland.cohort_memory          # out/cohort_memory/cohort_memory.json + figure
    common/memguard.sh 2 uv run python -m analyses.motion.lowland.cohort_memory --plot   # redraw from the JSON
"""

import argparse
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyses.motion import figstyle as fs
from analyses.motion import freeze as fz
from analyses.motion.decomposition import selection, twoway
from analyses.motion.model import corr
from analyses.motion.model.turnback_facts import cohort_C

HERE = Path(__file__).parent
OUT = HERE / "out" / "cohort_memory"
NAME = "refit_declared_dt5_mask90_glide1_h10m_u15_v1-300s_clock3600"  # the cache of model/run_model.py
CACHES = {"lowland": Path("/Volumes/SSD_DATA/xc-lab/motion/lowland/model") / NAME.replace("mask90", "lowland90"),
          "mountain": Path("/Volumes/SSD_DISANTE/xc-lab/motion/model") / NAME}
POPULATIONS = {"plain": "lowland", "hill": "lowland", "alps": "mountain", "pyrenees": "mountain"}
CLASSES_KM = ((20, 40), (40, 80), (80, 160), (160, 320))  # why: octaves, so the classes are as wide in log L as the lags in log u
MIN_FLIGHTS = 100  # a class is kept with at least this many flights; why: as autocorr.MIN_FLIGHTS
QUOTE_KM = (3, 10, 20)  # why: the lags the plan quotes for the lowland memory (as the mountain report: 3/10/21.5 km)
FIT_FROM_M = 1000.0  # m; why: below ~1 km C carries the small turns of the glides (the elbow of the mountain report)
N_BOOT = 500  # why: the 5th and 95th percentiles of beta move by < 0.005 between 500 and 1000 draws on plain [40, 80)
U_M = corr.KS * corr.H_M
CLASS_COLOR = ("#BDBDBD", "#8C8C8C", "#525252", "#000000")  # light to dark grey: short to long classes; why: greens are the plain and hill
POP_TITLE = {"plain": "plain", "hill": "hill", "alps": "Alps", "pyrenees": "Pyrenees"}


def load(cache):
    """flight_id, range label, L (m), route direction sums and pair counts: arrays over the pieces of the cache."""
    cols = ("flight_id", "range", "L", "dir_num", "dir_cnt")
    parts = [[np.load(f)[c] for c in cols] for f in sorted(glob.glob(str(cache / "chunk_*.npz")))]
    fid, rng, L, dn, dc = (np.concatenate(p) for p in zip(*parts))
    return fid, rng.astype(str), L, dn[:, 0, :], dc[:, 0, :]


def fits(u, c):
    """Exponential and power-law fits of log C on the lags u (C > 0): (ell, rms), (beta, rms)."""
    y = np.log(c)
    pe, pp = np.polyfit(u, y, 1), np.polyfit(np.log(u), y, 1)
    rms = lambda p, x: float(np.sqrt(np.mean((np.polyval(p, x) - y) ** 2)))
    return (float(-1 / pe[0]) if pe[0] < 0 else float("inf"), rms(pe, u)), (float(-pp[0]), rms(pp, np.log(u)))


def window(C, lags):
    """Indices into `lags` of the fit window: from FIT_FROM_M to the minimum of C (C > 0 throughout)."""
    j = int(np.argmin(C))
    i = np.flatnonzero((U_M[lags] >= FIT_FROM_M) & (np.arange(len(lags)) <= j) & (C > 0))
    return i


def cohort(numer, cnt, L, fid, a, seed=0, pilot=None, date=None):
    """C(u) of the class with lower edge a (m) at the lags u <= a, its flight-bootstrap band, C at QUOTE_KM, the two fits. With `pilot` and `date` (per piece; the number freeze,
    XC_FREEZE=1) the bootstrap is the pigeonhole one of the freeze (pilots and calendar days of the cohort drawn independently, a flight weighs a_pilot * b_day, fz.N_FREEZE draws)
    and the band is the percentile band fz.PCT of its draws; without them, N_BOOT flight draws and the 90% band."""
    lags, C = cohort_C(numer, cnt, L, U_M, a)
    reach = (cnt[:, lags] > 0) & (U_M[lags][None, :] <= L[:, None])
    _, inv = np.unique(fid, return_inverse=True)
    n = inv.max() + 1
    sn = np.stack([np.bincount(inv, numer[:, j] * reach[:, k], minlength=n) for k, j in enumerate(lags)], 1)  # (flights, lags)
    sc = np.stack([np.bincount(inv, cnt[:, j] * reach[:, k], minlength=n) for k, j in enumerate(lags)], 1)
    rng = np.random.default_rng(seed)
    if pilot is not None:
        first = np.unique(fid, return_index=True)[1]  # one piece per flight, in the order of inv
        W = twoway.pigeonhole(np.unique(np.asarray(pilot)[first].astype(str), return_inverse=True)[1].ravel(), twoway.day_codes(np.asarray(date)[first], np.unique(fid)), rng, fz.nboot(N_BOOT)).astype(float)
        boot = np.stack([(w @ sn) / np.maximum(w @ sc, 1) for w in W])
    else:
        boot = np.empty((N_BOOT, len(lags)))
        for b in range(N_BOOT):
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
            boot[b] = (w @ sn) / np.maximum(w @ sc, 1)
    band = np.percentile(boot, fz.PCT, axis=0)
    u = U_M[lags]
    i = window(C, lags)
    (ell, rms_e), (beta, rms_p) = fits(u[i], C[i]) if len(i) >= 3 else ((np.nan, np.nan), (np.nan, np.nan))
    betas = []
    for c in boot:
        k = window(c, lags)
        betas.append(fits(u[k], c[k])[1][0] if len(k) >= 3 else np.nan)
    quote = {}
    for q in QUOTE_KM:
        if q * 1e3 <= u[-1]:
            k = int(np.argmin(np.abs(np.log(u / (q * 1e3)))))
            quote[str(q)] = {"u_m": float(u[k]), "value": float(C[k]), "band": band[:, k].tolist()}
    return {"pieces": int(len(L)), "flights": int(n), "l_mean_m": float(L.mean()), "u_m": u.tolist(), "C": C.tolist(),
            "band": band.tolist(), "at": quote, "fit_window_m": [float(u[i[0]]), float(u[i[-1]])] if len(i) else None,
            "exp": {"ell_m": ell, "rms": rms_e}, "power": {"beta": beta, "band": (np.nanpercentile(betas, fz.PCT).tolist() if np.isfinite(betas).any() else [np.nan, np.nan]), "rms": rms_p},
            "better": "power" if rms_p < rms_e else "exp", "c_min": float(C.min()), "u_min_m": float(u[int(np.argmin(C))])}


def run():
    out = {"params": {"classes_km": CLASSES_KM, "min_flights": MIN_FLIGHTS, "fit_from_m": FIT_FROM_M, "n_boot": N_BOOT,
                      "quote_km": QUOTE_KM, "h_m": corr.H_M, "caches": {k: str(v) for k, v in CACHES.items()}}, "populations": {}}
    for mode in ("lowland", "mountain"):
        fid, rng, L, numer, cnt = load(CACHES[mode])
        for pop in (p for p, m in POPULATIONS.items() if m == mode):
            s = selection.in_subset(rng, pop)
            res = {}
            for a, b in CLASSES_KM:
                c = s & (L >= a * 1e3) & (L < b * 1e3)
                nf = np.unique(fid[c]).size
                if nf < MIN_FLIGHTS:
                    continue
                res[f"{a}-{b}"] = cohort(numer[c], cnt[c], L[c], fid[c], a * 1e3, seed=a)
                r = res[f"{a}-{b}"]
                print(f"{pop} {a}-{b} km: {nf} flights, C@{list(r['at'])}={[round(v['value'], 2) for v in r['at'].values()]}, "
                      f"beta {r['power']['beta']:.3f} {np.round(r['power']['band'], 3)}, better {r['better']}", flush=True)
            out["populations"][pop] = res
    return out


def figure(r, out):
    fs.apply()
    pops = list(r["populations"])
    fig, axes = plt.subplots(1, len(pops), figsize=(fs.TEXT_WIDTH_IN, 2.2), sharey=True)
    for ax, pop in zip(axes, pops):
        for (key, c), col in zip(r["populations"][pop].items(), CLASS_COLOR):
            u = np.array(c["u_m"]) / 1e3
            ax.fill_between(u, *c["band"], color=col, alpha=0.35, lw=0)
            ax.plot(u, c["C"], color=col, lw=fs.LW, label=f"L {key} km ({c['flights']})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.1, 200)
        ax.set_ylim(0.05, 1)
        ax.set_title(POP_TITLE[pop])
        ax.set_xlabel("u (km)")
        ax.legend(fontsize=5.5, frameon=False, loc="lower left")
    axes[0].set_ylabel("C(u), fixed cohort")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"cohort_memory.{ext}", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plot", action="store_true")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    path = args.out / "cohort_memory.json"
    if not args.plot:
        r = run()
        args.out.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(r, indent=1))
    figure(json.loads(path.read_text()), args.out)
    print(path)


if __name__ == "__main__":
    main()
