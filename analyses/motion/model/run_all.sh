#!/bin/bash
# Frozen ladder: every rung on all flights with a departure, M5 with the power-law tail, 30 input draws of M5 and M5P on a 10% subsample, then the report.
# Resumable: finished runs are skipped, interrupted ones continue from their checkpoint. Run from the worktree root with a clean code tree.
set -e
cd "$(dirname "$0")/../../.."
export XC_FREEZE=1 PYTHONPATH=.
PY=/Users/matteodisante/local_master_thesis/xc-lab/.venv/bin/python
MG=/Users/matteodisante/local_master_thesis/xc-lab/common/memguard.sh
for r in M5 M0 M1 M2 M2p M3 M4 loo_bend loo_rev loo_wind loo_home M5P; do
  $MG 3 $PY -m analyses.motion.model.ladder run $r --frac 1 --name ${r}_full --workers 4
done
for r in M5 M5P; do
  $MG 3 $PY -m analyses.motion.model.ladder draws $r --frac 0.1 --name ${r}_draws --workers 4
done
$MG 1 $PY -m analyses.motion.model.report
