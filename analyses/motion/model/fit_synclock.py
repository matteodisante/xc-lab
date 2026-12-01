"""The laws of the parametric synthetic clock, each fitted on its own data (synfit.py), from the cache of run_synclock.py (stage real):

  pieces   T of the 173,920 pieces (none censored) and v = L / T given T;
  phases   the laws of durations.json above x0 (no phase below x0) and the share of first glides;
  glide    the normalised speed, one law independent of the duration, on the complete glides above x0;
  break    the normalised speed, a log-regression on the duration, on the complete breaks above x0.

Writes out/full/synclock_laws.json: `laws` (the dict of synclock.Model.from_laws, with `variants`: the simple regressions of v and of the break speed, both or one) and `checks` (tables of candidates with AIC, the data of
every check). No fit uses alpha*(tau).

    common/memguard.sh 3 uv run python -m analyses.motion.model.fit_synclock
"""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from analyses.motion.durations import fit
from analyses.motion.model import synclock as sc, synfit
from analyses.motion.model.run_synclock import CACHE, NAME, joined_phases, read_legs, read_table

OUT = Path(__file__).parent / "out" / "full"


def piece_table(folder):
    """T and v of every piece of the legs files, in the order of the chunks."""
    T, v = [], []
    for f in sorted(folder.glob("legs_*.npz")):
        with np.load(f) as z:
            T.append(z["T"])
            v.append(z["v"])
    return np.concatenate(T), np.concatenate(v)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=CACHE / NAME)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(sc.SEED)
    durations = json.loads((Path(fit.__file__).parent / "out/full/durations.json").read_text())
    T, v = piece_table(args.cache)
    legs, first = read_legs(args.cache)
    _, ok = joined_phases(legs, read_table())
    del legs
    ok = ok[ok["duration"] > sc.X0]
    checks, laws = {}, {"first_glide": float(first.mean())}
    checks["pieces_T"] = synfit.fit_pieces_T(T.astype(int))
    best = checks["pieces_T"]["table"][checks["pieces_T"]["best"]]
    reg_v, checks["pieces_v"] = synfit.fit_regression(T, v, rng)
    laws["pieces"] = sc.PieceLaw(best["comps"], best["weights"], checks["pieces_T"]["x0"], checks["pieces_T"]["t_max"], reg_v).to_dict()
    for kind in sc.LAWS:
        laws[kind] = {"law": sc.law_of(kind, durations).to_dict()}
    g, b = ok[ok["kind"] == "glide"], ok[ok["kind"] == "break"]
    checks["glide_u"] = synfit.fit_glide_u(g["u"].to_numpy(), rng)
    laws["glide"]["u"] = sc.ScipyLaw(checks["glide_u"]["best"], tuple(checks["glide_u"]["table"][checks["glide_u"]["best"]]["params"])).to_dict()
    reg_b, checks["break_u"] = synfit.fit_regression(b["duration"].to_numpy(float), b["u"].to_numpy(), rng)
    laws["break"]["u"] = reg_b.to_dict()
    simple_v = synfit.fit_regression(T, v, rng, **sc.SIMPLE)[0].to_dict()  # the variants with a simple regression: both, only v, only u
    simple_u = synfit.fit_regression(b["duration"].to_numpy(float), b["u"].to_numpy(), rng, **sc.SIMPLE)[0].to_dict()
    indep_v = synfit.fit_regression(T, v, rng, **sc.INDEPENDENT)[0].to_dict()  # independent of T / of the duration, or constant
    indep_u = synfit.fit_regression(b["duration"].to_numpy(float), b["u"].to_numpy(), rng, **sc.INDEPENDENT)[0].to_dict()
    const_v, const_u = sc.constant_regression(v).to_dict(), sc.constant_regression(b["u"]).to_dict()
    laws["variants"] = {"par3": {"v": simple_v, "u": simple_u}, "par3v": {"v": simple_v, "u": None}, "par3u": {"v": None, "u": simple_u},
                        "par4": {"v": indep_v, "u": simple_u}, "par5": {"v": const_v, "u": simple_u},
                        "par6": {"v": simple_v, "u": indep_u}, "par7": {"v": simple_v, "u": const_u}}
    const_g = sc.constant_law(g["u"]).to_dict()  # constant speeds: (ix) glide; (x) all three; (xi) one law back
    laws["variants"] |= {"par9": {"v": simple_v, "u": simple_u, "g": const_g}, "par10": {"v": const_v, "u": const_u, "g": const_g},
                         "par10v": {"v": simple_v, "u": const_u, "g": const_g}, "par10u": {"v": const_v, "u": simple_u, "g": const_g},
                         "par10g": {"v": const_v, "u": const_u}, "par10vu": {"v": simple_v, "u": simple_u, "g": const_g},
                         "par10vg": {"v": simple_v, "u": const_u}, "par10ug": {"v": const_v, "u": simple_u}}
    for a, va in (("4", indep_v), ("5", const_v)):  # the pairs: v of (iv) or (v) with u of (vi) or (vii)
        for c, uc in (("6", indep_u), ("7", const_u)):
            laws["variants"][f"par{a}{c}"] = {"v": va, "u": uc}
    checks["glide_u"]["spearman_with_duration"] = sc.speed_correlation(g["duration"], g["u"])
    checks["params"] = {"x0": sc.X0, "seed": sc.SEED, "mean_degrees": sc.MEAN_DEGREES, "sigma_degrees": sc.SIGMA_DEGREES, "fit_sample": sc.FIT_SAMPLE,
                        "t_mixtures": sc.T_MIXTURES, "glide_u": sc.GLIDE_U, "residuals": sc.RESIDUALS, "tail_p": fit.TAIL_P}
    checks["seconds"], checks["peak_rss_mb"] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "synclock_laws.json").write_text(json.dumps({"laws": laws, "checks": checks}))
    print(f"{checks['seconds']:.0f} s, peak {checks['peak_rss_mb']:.0f} MB", flush=True)
    t = checks["pieces_T"]
    print("T:", t["best"], {k: (round(v["daic"], 1), v["ltail_rank"]) for k, v in t["table"].items()}, "ks", t["check"]["ks"], "tail gap", t["check"]["max_log_gap_tail"], flush=True)
    print("v|T best degrees", checks["pieces_v"]["best"], "resid", checks["pieces_v"]["resid_best"], checks["pieces_v"]["check"]["ks"], flush=True)
    print("glide u", checks["glide_u"]["best"], {k: round(v["daic"], 1) for k, v in checks["glide_u"]["table"].items()}, checks["glide_u"]["check"]["ks"], flush=True)
    print("break u|d best degrees", checks["break_u"]["best"], "resid", checks["break_u"]["resid_best"], checks["break_u"]["check"]["ks"], flush=True)


if __name__ == "__main__":
    main()
