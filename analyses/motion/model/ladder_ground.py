"""The ground-frame ladder (phase C): the machinery of `ladder.py` (every flight with a departure simulated once, read by the motion estimators) with the inputs of `inputs_ground.py`.

Rungs (`ladder.RUNGS`): g0 ballistic | g1 + bending | g2 + reversals | g3 + homing (= the model without the clock) | g4 + clock (the model) | g_loo_bend, g_loo_rev, g_loo_home (g4 without one
ingredient) | g4_open (g4 with the inputs measured on the open flights only). No wind: the ground route contains it. Homing: probability 1 - ShareOpen at the return time of the flights that do not stay
open, alignment from the measured way home (kappa_h of calibration_ground.json).

    XC_FREEZE=1 common/memguard.sh 3 python -m analyses.motion.model.ladder_ground run g4 --workers 4
    XC_FREEZE=1 common/memguard.sh 3 python -m analyses.motion.model.ladder_ground draws g4 --frac 0.1 --workers 4
"""

import argparse
import json
import sys
import time

import numpy as np

from analyses.motion import freeze as fz
from analyses.motion.model import estimate as es
from analyses.motion.model import inputs_ground as ig
from analyses.motion.model import ladder as ld
from analyses.motion.model import numbers as nb

DRAW_IDX = list(range(1, 1000, 1000 // 30))[:30]


def load_inputs(draws=(), open_inputs=False):
    """ld.G['inputs']: 'E' / 'point' (all-outward inputs), 'open' (open-flight inputs), and 'E@b' the inputs with the survival of draw b (all-outward)."""
    ld.G["wscale"] = (1.0,) * 3
    I = ig.terrain_inputs_ground("all")
    ld.G["inputs"] = {"E": I, "point": I, "P": I}
    if open_inputs:
        ld.G["inputs"]["open"] = ig.terrain_inputs_ground("open", nb.frozen("calibration_ground_open.json")["terrains"])
    if draws:
        z = np.load(nb.LOCAL / "outward_draws.npz") if (nb.LOCAL / "outward_draws.npz").exists() else np.load(nb.SHARED / "outward_draws.npz")
        for b in draws:
            ld.G["inputs"][f"E@{b}"] = ig.terrain_inputs_ground("all", S_draw={c: z[f"S_draws/{c}/all"][b] for c in ig.CODES})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "draws"))
    ap.add_argument("rung", choices=ld.GROUND)
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name")
    a = ap.parse_args()
    t0 = time.time()
    ld.G["pop"] = ld.population()
    pop = ld.G["pop"]
    print(f"population: {len(pop['fid'])} flights {time.time() - t0:.0f} s", flush=True)
    name = a.name or (f"{a.rung}_full" if a.cmd == "run" else f"{a.rung}_draws")
    key = "open" if a.rung == "g4_open" else "E"
    out = ld.OUT
    if a.cmd == "run":
        if (out / f"{name}.json").exists():
            print(name, "already done, skipped", flush=True)
            return
        load_inputs(open_inputs=a.rung == "g4_open")
        idx = ld.subsample(pop, a.frac) if a.frac < 1 else np.arange(len(pop["fid"]))
        acc = ld.run(a.rung, idx, key, a.workers, log=sys.stdout, ckpt=name)
        res = ld.write_run(name, a.rung, acc, {"flights": int(len(idx)), "frac": a.frac})
        print(name, "done", f"{acc.wall_s / 60:.1f} min", flush=True)
        return
    if (out / f"{name}.json").exists():
        print(name, "already done, skipped", flush=True)
        return
    load_inputs(DRAW_IDX)
    sub = ld.subsample(pop, a.frac, seed=ld.SEED0 + 1)
    vals = {}
    for b in DRAW_IDX:
        f = out / "partial" / f"{name}_draw{b}.json"
        if f.exists():
            vals[b] = json.loads(f.read_text())
            continue
        acc = ld.run(a.rung, sub, f"E@{b}", a.workers, comeback=True, log=sys.stdout, ckpt=f"{name}_draw{b}")
        vals[b] = ld.metrics(acc)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(vals[b], default=float))
    res = {"rung": a.rung, "draws": {str(b): v for b, v in vals.items()}, "flights": int(len(sub)), "frac": a.frac, "params": {"n_boot": len(DRAW_IDX), "level": None}}
    fz.stamp(res, "relief80, flights with a departure, 30 input draws (outward survival) on one stratified subsample, common random numbers", n_boot=len(DRAW_IDX), seeds={"seed0": ld.SEED0, "rung_id": ld.RUNGS[a.rung][0]})
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    if fz.FREEZE:
        ld.SHARED.mkdir(parents=True, exist_ok=True)
        (ld.SHARED / f"{name}.json").write_bytes((out / f"{name}.json").read_bytes())


if __name__ == "__main__":
    main()
