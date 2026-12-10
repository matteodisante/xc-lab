"""The table of targets against the model (`out/freeze/targets.json`) and the numbers of the model paper (`story/model_numbers.tex`), from the frozen run JSONs of `ladder.py`.

Runs read (names of the files in out/freeze/): the rungs of LADDER `<rung>_full` (all flights with a departure, M5 = exponential leg tail), `M5P_full` (power-law tail),
the input draws `M5_draws`, `M5P_draws` (one 10% subsample). targets.json: per run and macro the model value, the data value and band, pass; per target T1-T14 the first rung that passes, the ingredients the full model needs
(leave-one-out of M5: the target passes in M5 and fails without the ingredient) and the M2 i.i.d. against paired difference. The tex file holds one macro per number quoted, with the source in a comment.

    XC_FREEZE=1 common/memguard.sh 1 python -m analyses.motion.model.report
"""

import json
import os
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np

from analyses.motion import freeze as fz
from analyses.motion.model import estimate as es
from analyses.motion.model import ladder as ld
from analyses.motion.model import numbers as nb

HERE = Path(__file__).parent
OUT = HERE / "out" / ("freeze" if fz.FREEZE else "runs")
SHARED = Path("/Volumes/SSD_DATA/xc-lab/motion/model/freeze")
TEX = Path(__file__).resolve().parents[3] / "story" / "model_numbers.tex"
SUB = "_full"
RUN_NAMES = {**{r: f"{r}{SUB}" for r in ld.LADDER}, "M5P": f"M5P{SUB}", "M5_w0.8": "M5_w0.8", "M5_w1.2": "M5_w1.2"}
WORD = {"M0": "MZero", "M1": "MOne", "M2": "MTwo", "M2p": "MTwoPaired", "M3": "MThree", "M4": "MFour", "M5": "MFive", "loo_bend": "LooBend", "loo_rev": "LooRev", "loo_wind": "LooWind",
        "loo_home": "LooHome", "M5P": "MFiveP", "M5_w0.8": "WindLow", "M5_w1.2": "WindHigh"}
INGREDIENT = {"loo_bend": "bending", "loo_rev": "reversals", "loo_wind": "wind", "loo_home": "homing"}
ORDER = ("M0", "M1", "M2", "M3", "M4", "M5")


def read(name):
    for d in (OUT, SHARED):
        if (d / f"{name}.json").exists():
            return json.loads((d / f"{name}.json").read_text())
    return None


def load_runs():
    return {k: r for k, n in RUN_NAMES.items() if (r := read(n)) is not None}


def draws_band(name):
    """{macro: [lo, hi]} 2.5-97.5% of the model value over the input draws (one subsample, common random numbers), or {}."""
    d = read(name)
    if d is None:
        return {}
    keys = next(iter(d["draws"].values())).keys()
    return {k: [float(np.nanpercentile([v[k] for v in d["draws"].values()], q)) for q in (2.5, 97.5)] for k in keys}


def by_target(runs):
    """{macro: {target, first_pass_rung, pass_by_rung, needs}}: needs = ingredients whose leave-out breaks a target the full M5 meets."""
    names = sorted({n for r in runs.values() for n in r["targets"]})
    out = {}
    for n in names:
        row = {"target": next(r["targets"][n]["target"] for r in runs.values() if n in r["targets"]), "pass_by_rung": {}}
        for k, r in runs.items():
            if n in r["targets"]:
                row["pass_by_rung"][k] = r["targets"][n]["pass"]
        first = [k for k in ORDER if row["pass_by_rung"].get(k)]
        row["first_pass_rung"] = first[0] if first else None
        row["needs"] = [INGREDIENT[k] for k in INGREDIENT if row["pass_by_rung"].get("M5") and k in row["pass_by_rung"] and not row["pass_by_rung"][k]]
        wv = {k: runs[k]["targets"][n]["model"] for k in ("M5_w0.8", "M5", "M5_w1.2") if k in runs and n in runs[k]["targets"]}
        row["wind_scale_values"] = wv
        row["robust_to_wind"] = len({row["pass_by_rung"].get(k) for k in ("M5_w0.8", "M5", "M5_w1.2")}) == 1 if len(wv) == 3 else None
        out[n] = row
    return out


def m2_pairing(runs):
    """M2 i.i.d. against paired: the macros whose value changes by more than the macro's band half width, and the largest relative change."""
    if "M2" not in runs or "M2p" not in runs:
        return None
    a, b = runs["M2"]["targets"], runs["M2p"]["targets"]
    rows = {n: {"iid": a[n]["model"], "paired": b[n]["model"], "pass_iid": a[n]["pass"], "pass_paired": b[n]["pass"]} for n in a if n in b and a[n]["model"] is not None and b[n]["model"] is not None}
    changed = [n for n, r in rows.items() if r["pass_iid"] != r["pass_paired"]]
    return {"rows": rows, "pass_changed": changed, "n_compared": len(rows)}


def build():
    runs = load_runs()
    res = {"runs": {k: {"name": RUN_NAMES[k], "flights": r.get("flights"), "wall_min": r["wall_s"] / 60, "pass": sum(v["pass"] for v in r["targets"].values()), "n_targets": len(r["targets"]),
                        "targets": r["targets"]} for k, r in runs.items()},
           "by_target": by_target(runs), "m2_pairing": m2_pairing(runs), "input_draw_band": {"E": draws_band("M5_draws"), "P": draws_band("M5P_draws")},
           "pass_rule": "model value inside the macro band [Lo, Hi] of story/motion_numbers.tex (the band of the motion freeze); macros without a band: +-25% (T3, T4) or +-5 points (shares); "
                        "T1 and T2 band floor +-0.01 (outline tolerance)"}
    res["params"] = {"n_boot": 0, "level": None, "runs": {k: r["params"].get("git_sha") for k, r in runs.items()}}
    fz.stamp(res, "relief80, flights with a departure, simulated once each", n_boot=0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "targets.json").write_text(json.dumps(res, indent=1, default=float))
    if fz.FREEZE:
        SHARED.mkdir(parents=True, exist_ok=True)
        (SHARED / "targets.json").write_bytes((OUT / "targets.json").read_bytes())
    return res


def fmt(v):
    if v is None or not np.isfinite(v):
        return None
    return f"{v:.3g}" if abs(v) < 100 else f"{v:.0f}"


def tex_lines(res):
    """[(macro name, value text, source comment)] of the model numbers."""
    rows = []
    for k, r in res["runs"].items():
        w = WORD[k]
        rows.append((f"Model{w}Pass", str(r["pass"]), f"targets.json:runs/{k}/pass"))
        rows.append((f"Model{w}Targets", str(r["n_targets"]), f"targets.json:runs/{k}/n_targets"))
        rows.append((f"Model{w}WallMin", fmt(r["wall_min"]), f"targets.json:runs/{k}/wall_min"))
        for n, t in r["targets"].items():
            if (s := fmt(t["model"])) is not None:
                rows.append((f"Model{w}{n}", s, f"targets.json:runs/{k}/targets/{n}/model"))
    for n, row in res["by_target"].items():
        rows.append((f"ModelNeeds{n}", str(len(row["needs"])), f"targets.json:by_target/{n}/needs (count)"))
    p = res["m2_pairing"]
    if p:
        rows.append(("ModelPairingChanged", str(len(p["pass_changed"])), "targets.json:m2_pairing/pass_changed (count)"))
        rows.append(("ModelPairingCompared", str(p["n_compared"]), "targets.json:m2_pairing/n_compared"))
    return rows


def write_tex(res):
    rows = tex_lines(res)
    lines = ["% Numbers of the model paper: generated by analyses/motion/model/report.py from analyses/motion/model/out/freeze/targets.json; do not edit.",
             f"% code version {res['params'].get('git_sha', '?')}; one macro per number quoted."]
    for name, val, src in rows:
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}} % {src}")
    TEX.write_text("\n".join(lines) + "\n")
    return rows


if __name__ == "__main__":
    r = build()
    rows = write_tex(r)
    print(len(r["runs"]), "runs,", len(rows), "macros")
    for k, v in r["runs"].items():
        print(k, f"{v['pass']}/{v['n_targets']}", f"{v['wall_min']:.0f} min")
    for n, row in r["by_target"].items():
        print(n, row["target"], row["first_pass_rung"], row["needs"])
