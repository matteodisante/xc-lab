"""Runs the aggregators of Part I of the motion pipeline on every subset of the relief80 population (MOTION_POPULATION=relief80), a few at a time.

Subsets (labels '<terrain>/<region>/<open|closed>/<p80|p90>' of decomposition/selection.relief_labels): the three terrains, high in the Alps and in
the Pyrenees, each terrain split open / closed, and the purity-0.9 check (`<terrain>/all/all/p90`). Each stage writes the JSON of the
aggregator into its out/relief80/<subset>/ (selection.out_dir) and skips the subsets that have it already.

    common/memguard.sh 1 uv run python -m analyses.motion.paper.run_relief80 --stage aggregate --jobs 3 --gb 2

Stages: aggregate (decomposition.json), durations (durations.json), autocorr (autocorr.json), asymptotic (semi then sim, terrains only).
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


LAB = Path(__file__).resolve().parents[3]
MOTION = LAB / "analyses" / "motion"
TERRAINS = ("lowland", "low", "high")
REGIONS = ("high/alps", "high/pyrenees")
SPLITS = tuple(f"{t}/all/{oc}" for t in TERRAINS for oc in ("open", "closed"))
ROBUST = tuple(f"{t}/all/all/p90" for t in TERRAINS)
MAIN = TERRAINS + REGIONS + SPLITS
STAGES = {  # stage: (module, json written, subsets, extra args)
    "aggregate": ("analyses.motion.decomposition.aggregate", MOTION / "decomposition" / "out", "decomposition.json", MAIN + ROBUST),
    "durations": ("analyses.motion.durations.fit", MOTION / "durations" / "out", "durations.json", TERRAINS + REGIONS + SPLITS),
    "autocorr": ("analyses.motion.model.autocorr", MOTION / "model" / "out", "autocorr.json", MAIN + ROBUST),
}


def out_json(stage, subset):
    module, base, name, _ = STAGES[stage]
    return Path(base) / ("relief80" + os.environ.get("MOTION_DEPARTURE", "") + ("_freeze" if os.environ.get("XC_FREEZE") == "1" else "")) / subset.replace("/", "_") / name  # as selection.out_dir in relief80 mode (the driver itself runs in the default mode)


def command(module, subset, gb, extra=()):
    return ["common/memguard.sh", str(gb), "uv", "run", "python", "-m", module, "--subset", subset, *extra]


def run(cmd):
    env = dict(os.environ, MOTION_POPULATION="relief80")
    t0 = time.time()
    p = subprocess.run(cmd, cwd=LAB, env=env, capture_output=True, text=True)
    tail = (p.stdout.strip().splitlines() or [""])[-1][:150]
    print(f"{'ok ' if p.returncode == 0 else 'ERR'} {' '.join(cmd[5:])}: {time.time() - t0:.0f} s {tail}", flush=True)
    if p.returncode:
        print(p.stderr[-800:], file=sys.stderr, flush=True)
    return p.returncode


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=(*STAGES, "asymptotic"))
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--gb", type=float, default=2.0, help="memguard limit of each job")
    p.add_argument("--only", help="comma-separated subsets (default: all of the stage)")
    p.add_argument("--workers", type=int, default=2, help="workers inside each job (durations)")
    args = p.parse_args()
    os.environ["MOTION_POPULATION"] = "relief80"
    if args.stage == "asymptotic":
        todo = []
        for s in (args.only.split(",") if args.only else TERRAINS):
            for part in ("semi", "sim"):
                f = MOTION / "model" / "out" / ("relief80" + os.environ.get("MOTION_DEPARTURE", "")) / s.replace("/", "_") / "asymptotic.json"
                done = f.exists() and part in json.loads(f.read_text())
                if not done:
                    todo.append(command("analyses.motion.model.asymptotic", s, args.gb, ("--part", part)))
        # semi and sim of one subset write the same file: run the parts of a subset in order, subsets side by side
        groups = {}
        for c in todo:
            groups.setdefault(c[8], []).append(c)
        with ThreadPoolExecutor(args.jobs) as ex:
            list(ex.map(lambda cs: [run(c) for c in cs], groups.values()))
        return
    module, _, _, subsets = STAGES[args.stage]
    if args.only:
        subsets = tuple(args.only.split(","))
    extra = ("--workers", str(args.workers)) if args.stage == "durations" else ()
    todo = [command(module, s, args.gb, extra) for s in subsets if not out_json(args.stage, s).exists()]
    print(f"{len(todo)} of {len(subsets)} subsets to do", flush=True)
    with ThreadPoolExecutor(args.jobs) as ex:
        codes = list(ex.map(run, todo))
    print("failed:", sum(c != 0 for c in codes))


if __name__ == "__main__":
    main()
