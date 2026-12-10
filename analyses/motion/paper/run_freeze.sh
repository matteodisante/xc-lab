#!/bin/bash
# The number freeze of the motion paper (2026-12-10): every output the outline quotes, regenerated with the one uncertainty method (pigeonhole bootstrap
# pilot x calendar day, 1000 draws, 95% percentile band: analyses/motion/freeze.py, XC_FREEZE=1) into analyses/motion/paper/out/freeze/ (same file names);
# the per-subset aggregators go to decomposition/out/relief80dep3km_freeze/ and model/out/relief80dep3km_freeze/. Caches that carry no bootstrap are reused
# (route chunks, climbs, come-back rows); caches of weighted sums get a `_freeze` name. Then numbers_tex.py writes story/motion_numbers.tex.
#
#   analyses/motion/paper/run_freeze.sh [step ...]       steps: agg autocorr clock summary opening extra selection rest wind misc regime radius figures referee si main    (default: all, in this order; regime needs summary and opening; referee needs summary, opening and the figures' sources; si needs the others: it draws the Supplementary figures; main draws the main-text figures from the frozen JSONs: main_figures.py)
#
# One job at a time, each within 2.8 GB (memguard).
set -e
cd "$(dirname "$0")/../../.."
export XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km
LOG=analyses/motion/paper/out/freeze/logs
mkdir -p $LOG
M="uv run python -m"
G=common/memguard.sh
SUBS=lowland,low,high,high/alps,high/pyrenees
steps=("$@"); [ ${#steps[@]} -eq 0 ] && steps=(agg autocorr clock summary opening extra selection rest wind misc regime radius figures referee si main)
for s in "${steps[@]}"; do
  echo "== $s $(date +%H:%M:%S)"
  case $s in
    agg)      $G 2.8 $M analyses.motion.paper.run_relief80 --stage aggregate --only $SUBS --jobs 1 --gb 2.8 > $LOG/agg.log 2>&1 ;;
    autocorr) $G 2.8 $M analyses.motion.paper.run_relief80 --stage autocorr --only $SUBS --jobs 1 --gb 2.8 > $LOG/autocorr.log 2>&1 ;;
    clock)    $G 2.5 $M analyses.motion.paper.clock --subset lowland --subset low --subset high > $LOG/clock.log 2>&1 ;;
    summary)  $G 1.5 $M analyses.motion.paper.summary > $LOG/summary.log 2>&1 ;;
    opening)  $G 2.8 $M analyses.motion.paper.relief80dep_opening --stage alpha > $LOG/opening_alpha.log 2>&1
              $G 2.8 $M analyses.motion.paper.relief80dep_opening --stage legs --workers 2 > $LOG/opening_legs.log 2>&1
              $G 1.5 $M analyses.motion.paper.relief80dep_opening --stage rates > $LOG/opening_rates.log 2>&1
              $G 1.5 $M analyses.motion.paper.relief80dep_opening --stage merge > $LOG/opening_merge.log 2>&1
              $G 2.8 $M analyses.motion.paper.alpha_cohort_rho > $LOG/cohort_rho.log 2>&1 ;;
    extra)    $G 2.8 $M analyses.motion.paper.relief80dep_extra > $LOG/extra.log 2>&1
              $G 2.8 $M analyses.motion.paper.flown_rho > $LOG/extra_v2.log 2>&1 ;;
    selection) $G 2.8 $M analyses.motion.paper.relief80dep_selection --stage alpha > $LOG/selection_alpha.log 2>&1
              $G 1.5 $M analyses.motion.paper.relief80dep_selection --stage json > $LOG/selection_json.log 2>&1 ;;
    rest)     for st in same null back thermal; do $G 2.8 $M analyses.motion.paper.relief80dep_rest --stage $st --workers 2 > $LOG/rest_$st.log 2>&1; done
              $G 2.8 $M analyses.motion.paper.relief80dep_rest --stage merge > $LOG/rest_merge.log 2>&1
              $G 2.8 $M analyses.motion.paper.comeback_v2 > $LOG/comeback_v2.log 2>&1 ;;
    wind)     $G 2.8 $M analyses.motion.paper.wind_terrain --stage analysis > $LOG/wind.log 2>&1
              $G 2.8 $M analyses.motion.paper.wind_air --stage analysis > $LOG/wind_air.log 2>&1 ;;
    misc)     $G 2.8 $M analyses.motion.paper.first_passage_rho > $LOG/fpt_rho.log 2>&1
              $G 2.8 $M analyses.motion.paper.same_pilots_rho > $LOG/same_pilots_rho.log 2>&1
              $G 2.8 $M analyses.motion.paper.departure --turnbacks > $LOG/departure_turnbacks.log 2>&1
              $G 1.5 $M analyses.motion.paper.departure_json > $LOG/departure_json.log 2>&1 ;;
    radius)   env -u MOTION_DEPARTURE $G 2.8 $M analyses.motion.paper.departure_radius --stage alpha > $LOG/radius_alpha.log 2>&1
              env -u MOTION_DEPARTURE $G 2.8 $M analyses.motion.paper.departure_radius --stage legs > $LOG/radius_legs.log 2>&1
              env -u MOTION_DEPARTURE $G 1.5 $M analyses.motion.paper.departure_radius --stage json > $LOG/radius_json.log 2>&1 ;;
    figures)  $G 1.5 $M analyses.motion.paper.relief80dep_figures > $LOG/figures.log 2>&1
              $G 1.5 $M analyses.motion.paper.wind_terrain --stage figure >> $LOG/figures.log 2>&1 ;;
    regime)   $G 1.5 $M analyses.motion.paper.regime_map > $LOG/regime_map.log 2>&1 ;;
    referee)  $G 2 $M analyses.motion.paper.referee_null > $LOG/referee_null.log 2>&1
              $G 2.5 $M analyses.motion.paper.referee_rolled --stage pieces --workers 3 > $LOG/referee_rolled_pieces.log 2>&1
              $G 3 $M analyses.motion.paper.referee_rolled --stage json > $LOG/referee_rolled.log 2>&1
              $G 2.5 $M analyses.motion.paper.referee_tails > $LOG/referee_tails.log 2>&1
              $G 1.5 $M analyses.motion.paper.referee_misc > $LOG/referee_misc.log 2>&1
              $G 1.5 $M analyses.motion.paper.referee_figures >> $LOG/figures.log 2>&1 ;;
    si)       $G 3 $M analyses.motion.paper.si_compute --stage range --workers 2 > $LOG/si_range.log 2>&1
              $G 3 $M analyses.motion.paper.si_compute --stage null > $LOG/si_null.log 2>&1
              $G 3 $M analyses.motion.paper.si_compute --stage outcome > $LOG/si_outcome.log 2>&1
              $G 3 $M analyses.motion.paper.pooled_vs_chained > $LOG/pooled_vs_chained.log 2>&1
              $G 3 $M analyses.motion.paper.si_freeze > $LOG/si_freeze.log 2>&1 ;;
    main)     $G 1.5 $M analyses.motion.paper.main_figures > $LOG/main_figures.log 2>&1 ;;
    *) echo "unknown step $s"; exit 1 ;;
  esac
done
echo "== done $(date +%H:%M:%S)"
