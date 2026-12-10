#!/bin/bash
# Phase C (ground frame): the ladder on all flights with a departure, the 30 input draws of g4 on a 10% subsample, the open-flight inputs variant, then the report.
# Needs out/freeze/outward_legs.json, outward_draws.npz, calibration_ground.json (outward.py summary, calibrate_ground.py). Resumable; run from a clean code tree.
set -e
cd "$(dirname "$0")/../../.."
export XC_FREEZE=1 PYTHONPATH=.
PY=/Users/matteodisante/local_master_thesis/xc-lab/.venv/bin/python
MG=/Users/matteodisante/local_master_thesis/xc-lab/common/memguard.sh
W=${WORKERS:-3}
if [ ! -f analyses/motion/model/out/freeze/calibration_ground.json ]; then
  $MG 2 $PY -m analyses.motion.model.calibrate_ground --group all
fi
for r in g4 g3 g2 g1 g0 g_loo_bend g_loo_rev g_loo_home; do
  $MG 2.2 $PY -m analyses.motion.model.ladder_ground run $r --workers $W
done
$MG 2.2 $PY -m analyses.motion.model.ladder_ground draws g4 --frac 0.1 --workers $W
if [ ! -f analyses/motion/model/out/freeze/calibration_ground_open.json ]; then
  $MG 2 $PY -m analyses.motion.model.calibrate_ground --group open
fi
$MG 2.2 $PY -m analyses.motion.model.ladder_ground run g4_open --workers $W
$MG 1 $PY -m analyses.motion.model.report_ground
