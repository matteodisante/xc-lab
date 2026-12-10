#!/bin/bash
# Robustness to the wind estimate: air legs rebuilt with every window wind (and fallback) times k* of the flight's terrain (the scale at which the glide airspeed does not depend on the heading:
# LL 1.099, LM 1.057, HM 0.899; air_legs.py XC_WIND_SCALE=cal, cache air_legs_dep3km_wcal, resumable per chunk), then M5 on all flights with those inputs and the simulator winds scaled the same way.
# Run from a clean code tree, after run_all.sh.
set -e
cd "$(dirname "$0")/../../.."
export XC_FREEZE=1 PYTHONPATH=.
PY=/Users/matteodisante/local_master_thesis/xc-lab/.venv/bin/python
MG=/Users/matteodisante/local_master_thesis/xc-lab/common/memguard.sh
if [ ! -f analyses/motion/model/out/freeze/air_legs_wcal.json ]; then
  XC_WIND_SCALE=cal $MG 1.5 $PY -m analyses.motion.model.air_legs --stage build --workers 3
  XC_WIND_SCALE=cal $MG 3 $PY -m analyses.motion.model.air_legs --stage analysis --boots 1000
fi
$MG 3 $PY -m analyses.motion.model.ladder run M5 --frac 1 --name M5_wcal --workers 4 --wind-scale cal
