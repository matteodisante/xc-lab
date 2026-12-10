#!/bin/bash
# After run_dep3km.py has written the cut caches: phases, aggregators of the three terrains, clock, cohort, summary, rho classes, comparison, figures.
# Each step skips what exists (aggregators, run_relief80 stages) or is cheap; memory: one job at a time within 2.5 GB (aggregate of high peaked at 1.9 GB uncut).
#   analyses/motion/paper/run_dep3km_after.sh            (from the xc-lab root)
set -e
export MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km
LOG=/Volumes/SSD_DATA/xc-lab/motion/relief80/logs
M="uv run python -m"
until grep -q "^done" $LOG/run_dep3km.log; do sleep 60; done
[ -f /Volumes/SSD_DATA/xc-lab/motion/relief80/durations/refit_declared_dt5_relief80_dep3km_glide1/phases.parquet ] || common/memguard.sh 2.5 $M analyses.motion.durations.phases > $LOG/dep3km_phases.log 2>&1
for st in aggregate autocorr durations; do
  common/memguard.sh 2.8 $M analyses.motion.paper.run_relief80 --stage $st --only lowland,low,high --jobs 1 --gb 2.5 --workers 2 > $LOG/dep3km_$st.log 2>&1
done
common/memguard.sh 2.8 $M analyses.motion.paper.run_relief80 --stage asymptotic --only lowland,low,high --jobs 1 --gb 2.5 > $LOG/dep3km_asymptotic.log 2>&1
common/memguard.sh 2.5 $M analyses.motion.paper.clock --subset lowland --subset low --subset high > $LOG/dep3km_clock.log 2>&1
[ -f analyses/motion/paper/out/cohort_dep3km.json ] || common/memguard.sh 2.5 $M analyses.motion.paper.cohort > $LOG/dep3km_cohort.log 2>&1
common/memguard.sh 1.5 $M analyses.motion.paper.summary > $LOG/dep3km_summary.log 2>&1
common/memguard.sh 2.8 $M analyses.motion.paper.relief80dep_opening --stage alpha > $LOG/dep3km_opening_alpha.log 2>&1
[ -f analyses/motion/paper/out/relief80dep_opening_legs.json ] || common/memguard.sh 1.5 $M analyses.motion.paper.relief80dep_opening --stage legs --workers 2 > $LOG/dep3km_opening_legs.log 2>&1
common/memguard.sh 1.5 $M analyses.motion.paper.relief80dep_opening --stage merge > $LOG/dep3km_opening_merge.log 2>&1
echo "after-run finished" > $LOG/dep3km_after.done
