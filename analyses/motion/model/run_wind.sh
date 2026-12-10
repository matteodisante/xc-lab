#!/bin/bash
# Robustness to the wind estimate: air legs rebuilt with every window wind x0.8 and x1.2 (cache air_legs_dep3km_w<s>, resumable per chunk), then M5 on all flights with those inputs
# and the simulator winds scaled the same way. Run from a clean code tree, after run_all.sh.
set -e
cd "$(dirname "$0")/../../.."
export XC_FREEZE=1 PYTHONPATH=.
PY=/Users/matteodisante/local_master_thesis/xc-lab/.venv/bin/python
MG=/Users/matteodisante/local_master_thesis/xc-lab/common/memguard.sh
for s in 0.8 1.2; do
  if [ ! -f analyses/motion/model/out/freeze/air_legs_w$s.json ]; then
    XC_WIND_SCALE=$s $MG 1.5 $PY -m analyses.motion.model.air_legs --stage build --workers 3
    XC_WIND_SCALE=$s $MG 3 $PY -m analyses.motion.model.air_legs --stage analysis --boots 1000
  fi
  $MG 3 $PY -m analyses.motion.model.ladder run M5 --frac 1 --name M5_w$s --workers 4 --wind-scale $s
done
