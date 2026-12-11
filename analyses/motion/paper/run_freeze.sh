#!/bin/bash
# The number freeze of the motion paper (2026-12-10): every output the outline quotes, regenerated with the one uncertainty method (pigeonhole bootstrap
# pilot x calendar day x take-off site by default, XC_FREEZE_FACTORS=pilot,day for the two-factor one; 1000 draws, 95% percentile band: analyses/motion/freeze.py, XC_FREEZE=1) into analyses/motion/paper/out/freeze/ (same file names);
# the per-subset aggregators go to decomposition/out/relief80dep3km_freeze/ and model/out/relief80dep3km_freeze/. Caches that carry no bootstrap are reused
# (route chunks, climbs, come-back rows); caches of weighted sums get a `_freeze` name. Then numbers_tex.py writes story/motion/motion_numbers.tex.
#
#   analyses/motion/paper/run_freeze.sh [step ... | resume]       steps: prune agg autocorr clock cohort durations asymptotic summary opening extra selection rest wind misc regime endless radius crests figures referee si main deciding    (default: all, in this order; `resume` runs the steps that are not marked done for the current HEAD (out/freeze/logs/steps_done.txt: "<sha> <step>", written after each finished step; a step that is run by name is unmarked first), so a run cut by a pause (SSDs detached) restarts at the interrupted step; the caches of the steps skip what they hold; wind needs deciding_wind_calibration.json (its k*) for the calibrated air frame, deciding runs the deciding_* tests the paper quotes (wind scale, detector, returned duration, crest match, wind calibration; the take-off site comparison keeps its two-factor schemes) with the default three-factor bands; prune drops from the cut caches the flights outside the departure population (prune_no_departure.py; idempotent, one pass over the caches); cohort is the pigeonhole C(u) of the route-length cohorts, durations and asymptotic the lab fits of the phase durations and of the asymptotic tails on the pruned caches (point estimates, quoted in the summary, no macro); regime needs summary and opening; referee needs summary, opening and the figures' sources; si needs the others: it draws the Supplementary figures (and runs between_variant.py: the classes with the landing rule abs); main draws the main-text figures from the frozen JSONs: main_figures.py)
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
ALL=(prune agg autocorr clock cohort durations asymptotic summary opening extra selection rest wind misc regime endless radius crests figures referee si main deciding)
DONE=$LOG/steps_done.txt
SHA=$(git rev-parse --short HEAD)
touch $DONE
steps=("$@"); [ ${#steps[@]} -eq 0 ] && steps=("${ALL[@]}")
if [ "${steps[0]}" = resume ]; then
  steps=(); for s in "${ALL[@]}"; do grep -qx "$SHA $s" $DONE || steps+=($s); done
  echo "resume at $SHA: ${steps[*]:-nothing to do}"
else
  for s in "${steps[@]}"; do grep -vx "$SHA $s" $DONE > $DONE.tmp || true; mv $DONE.tmp $DONE; done
fi
for s in "${steps[@]}"; do
  echo "== $s $(date +%H:%M:%S)"
  case $s in
    prune)    $G 2.5 $M analyses.motion.paper.prune_no_departure --workers 2 > $LOG/prune.log 2>&1 ;;
    agg)      $G 2.8 $M analyses.motion.paper.run_relief80 --stage aggregate --only $SUBS --jobs 1 --gb 2.8 > $LOG/agg.log 2>&1 ;;
    autocorr) $G 2.8 $M analyses.motion.paper.run_relief80 --stage autocorr --only $SUBS --jobs 1 --gb 2.8 > $LOG/autocorr.log 2>&1 ;;
    clock)    $G 2.5 $M analyses.motion.paper.clock --subset lowland --subset low --subset high > $LOG/clock.log 2>&1 ;;
    cohort)   $G 3 $M analyses.motion.paper.cohort > $LOG/cohort.log 2>&1 ;;
    durations) env -u XC_FREEZE $G 2.8 $M analyses.motion.paper.run_relief80 --stage durations --only lowland,low,high --jobs 1 --gb 2.8 > $LOG/durations.log 2>&1 ;;
    asymptotic) env -u XC_FREEZE $G 2.8 $M analyses.motion.paper.run_relief80 --stage asymptotic --only lowland,low,high --jobs 1 --gb 2.5 > $LOG/asymptotic.log 2>&1 ;;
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
              $G 1.5 $M analyses.motion.paper.wind_air --stage calibrated --workers 2 > $LOG/wind_air_calibrated.log 2>&1
              $G 1.5 $M analyses.motion.paper.wind_air --stage calibrated_f --workers 2 > $LOG/wind_air_calibrated_f.log 2>&1
              $G 2.8 $M analyses.motion.paper.wind_air --stage analysis > $LOG/wind_air.log 2>&1 ;;
    misc)     $G 2.8 $M analyses.motion.paper.first_passage_rho > $LOG/fpt_rho.log 2>&1
              $G 2.8 $M analyses.motion.paper.same_pilots_rho > $LOG/same_pilots_rho.log 2>&1
              $G 2.8 $M analyses.motion.paper.departure --turnbacks > $LOG/departure_turnbacks.log 2>&1
              $G 1.5 $M analyses.motion.paper.departure_json > $LOG/departure_json.log 2>&1
              $G 1.5 $M analyses.motion.paper.between_check > $LOG/between_check.log 2>&1
              $G 2 $M analyses.motion.paper.leg_correlation > $LOG/leg_correlation.log 2>&1 ;;
    radius)   $G 2.8 $M analyses.motion.paper.departure_radius --stage alpha > $LOG/radius_alpha.log 2>&1
              $G 2.8 $M analyses.motion.paper.departure_radius --stage legs > $LOG/radius_legs.log 2>&1
              $G 1.5 $M analyses.motion.paper.departure_radius --stage json > $LOG/radius_json.log 2>&1 ;;
    figures)  $G 1.5 $M analyses.motion.paper.relief80dep_figures > $LOG/figures.log 2>&1
              $G 1.5 $M analyses.motion.paper.wind_terrain --stage figure >> $LOG/figures.log 2>&1
              $G 1.5 $M analyses.motion.paper.gallery_rho >> $LOG/figures.log 2>&1
              $G 3 uv run --with pyproj python common/populations_map.py --departure >> $LOG/figures.log 2>&1 ;;
    crests)   $G 1.5 $M analyses.motion.paper.relief80dep_crests build --workers 3 > $LOG/crests_build.log 2>&1
              $G 3 $M analyses.motion.paper.relief80dep_crests json > $LOG/crests_json.log 2>&1
              $G 3 $M analyses.motion.paper.relief80dep_crests_figure > $LOG/crests_fig.log 2>&1 ;;
    regime)   $G 1.5 $M analyses.motion.paper.regime_map > $LOG/regime_map.log 2>&1 ;;
    endless)  $G 1.5 $M analyses.motion.paper.endless > $LOG/endless.log 2>&1 ;;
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
              $G 1.5 $M analyses.motion.paper.rho_by_label > $LOG/rho_by_label.log 2>&1
              $G 2.8 $M analyses.motion.paper.between_variant > $LOG/between_variant.log 2>&1
              $G 3 $M analyses.motion.paper.si_freeze > $LOG/si_freeze.log 2>&1 ;;
    main)     $G 1.5 $M analyses.motion.paper.main_figures > $LOG/main_figures.log 2>&1 ;;
    deciding) $G 3 $M analyses.motion.paper.deciding_variants --stage analysis > $LOG/deciding_variants.log 2>&1
              $G 3 $M analyses.motion.paper.deciding_alpha --part duration > $LOG/deciding_alpha_duration.log 2>&1
              $G 3 $M analyses.motion.paper.deciding_alpha --part treturn > $LOG/deciding_alpha_treturn.log 2>&1
              $G 3 $M analyses.motion.paper.deciding_alpha --part takeoff > $LOG/deciding_alpha_takeoff.log 2>&1
              $G 1 $M analyses.motion.paper.deciding_assemble > $LOG/deciding_assemble.log 2>&1
              $G 3 $M analyses.motion.paper.deciding_crests json > $LOG/deciding_crests.log 2>&1
              $G 3 $M analyses.motion.paper.deciding_wind_calibration --stage analysis > $LOG/deciding_wind_calibration.log 2>&1 ;;
    *) echo "unknown step $s"; exit 1 ;;
  esac
  echo "$SHA $s" >> $DONE
done
echo "== done $(date +%H:%M:%S)"
