#!/bin/bash
# The number freeze of the groups paper (2026-12-10): every output the groups paper quotes, regenerated with the one uncertainty method (pigeonhole bootstrap
# pilot x calendar day x take-off site by default, XC_FREEZE_FACTORS=pilot,day for the two-factor one; 1000 draws, 95% percentile band: analyses/motion/freeze.py, XC_FREEZE=1) into analyses/motion/group/out/freeze/ (figures in out/freeze/figures/).
# The estimand is intent-to-treat (itt_windows.py, v4.py); the equal-window ("contained") design is kept as the naive comparison. matched.py (biased control) is not rerun.
# Caches are reused: the group cache (dep3km is in its name, so MOTION_DEPARTURE is NOT set here), the ITT cache L = 1000, 2000 s, the v3 and equal-window caches.
# The extra ITT length L = 4000 s has its own cache (ITT_LS=4000, step `itt4000`); v4.py reads it when XC_ITT4000=1 (set here if the cache is complete).
#
#   analyses/motion/group/run_freeze.sh [step ...]       steps: itt4000 team clock summary equal v4 figures numbers    (default: all, in this order)
#   Run by name after the defaults (2026-12-10, rerun on motion's flight set): figures2 (the outline's figures), dropped (itt_dropped.py), teamitt (team_proxy --itt), v5 (v5_class.py), past (v6_past.py + figures_v6), near (v6_near.py). The old JSONs must be deleted first: v6_past, v6_near skip the cells already in them.
#   Past-only label (referee point 1; not in the default list, run by name, after itt4000): placebo (contacts of the time-shifted null pairs, with times, ~40 min, 4 workers) past (v6_past.py + figures_v6.py)
#
# One job at a time (itt4000 uses 3 workers), each within 4 GB (memguard) except v4 (see MEM_V4).
set -e
cd "$(dirname "$0")/../../.."
export XC_FREEZE=1 MOTION_POPULATION=relief80
LOG=analyses/motion/group/out/freeze/logs
mkdir -p $LOG
M="uv run python -m"
G=common/memguard.sh
MEM_V4=${MEM_V4:-6}
G_PKG=analyses.motion.group
steps=("$@"); [ ${#steps[@]} -eq 0 ] && steps=(itt4000 team clock summary equal v4 figures numbers)
# Resume (2026-12-10): `run_freeze.sh resume` runs only the steps whose frozen JSON is not complete (v4: key test6_memory; v5, past, near: all three L keys; past and near also skip the cells already in the JSON).
OUTF=analyses/motion/group/out/freeze
complete() { [ -f "$OUTF/$1" ] && grep -q "$2" "$OUTF/$1"; }
if [ "${steps[0]}" = resume ]; then
  steps=()
  complete relief80_groups_v4.json '"test6_memory"' || steps+=(v4)
  complete relief80_groups_v5_class.json '"4000": {"lowland"' || { rm -f "$OUTF/relief80_groups_v5_class.json"; steps+=(v5); }
  complete relief80_groups_v6_past.json '"4000": {"lowland"' || steps+=(past)
  complete relief80_groups_v6_near.json '"4000": {"lowland"' || steps+=(near)
  echo "resume: ${steps[*]:-nothing to do}"
fi
ITT4000=$(ls -d /Volumes/SSD_DATA/xc-lab/motion/relief80/group/itt_*_step300_L4000 2>/dev/null | head -1)
for s in "${steps[@]}"; do
  echo "== $s $(date +%H:%M:%S)"
  case $s in
    itt4000)  ITT_LS=4000 $G 4 $M $G_PKG.itt_windows --stage windows --workers 3 > $LOG/itt4000.log 2>&1 ;;
    team)     $G 2 $M $G_PKG.team_proxy > $LOG/team.log 2>&1 ;;
    teamitt)  if [ -f "$ITT4000/PARAMETERS.md" ]; then export XC_ITT4000=1; fi
              $G 4 $M $G_PKG.team_proxy --itt > $LOG/team_itt.log 2>&1 ;;
    clock)    for t in lowland low high; do $G 3 $M $G_PKG.clock_sag --subset $t > $LOG/clock_$t.log 2>&1; done ;;
    summary)  $G 3 $M $G_PKG.summary_sag > $LOG/summary.log 2>&1 ;;
    equal)    $G 4 $M $G_PKG.equal_windows --stage analyze > $LOG/equal.log 2>&1
              $G 1.5 $M $G_PKG.figures_equal > $LOG/figures_equal.log 2>&1 ;;
    v4)       if [ -f "$ITT4000/PARAMETERS.md" ]; then export XC_ITT4000=1; fi
              $G $MEM_V4 $M $G_PKG.v4 --tests 1 2 3 4 5 6 > $LOG/v4.log 2>&1 ;;
    figures)  if [ -f "$ITT4000/PARAMETERS.md" ]; then export XC_ITT4000=1; fi
              $G 1.5 $M $G_PKG.figures_v4 > $LOG/figures_v4.log 2>&1
              $G 1.5 $M $G_PKG.figures_equal >> $LOG/figures_v4.log 2>&1 ;;
    numbers)  $G 1.5 $M $G_PKG.numbers_tex > $LOG/numbers.log 2>&1 ;;
    dropped)  $G 4 $M $G_PKG.itt_dropped --stage candidates --workers 3 > $LOG/dropped.log 2>&1   # start points dropped by the survival rule: candidates (cache on SSD_DATA), then the counts
              if [ -f "$ITT4000/PARAMETERS.md" ]; then export XC_ITT4000=1; fi
              $G 6 $M $G_PKG.itt_dropped --stage count >> $LOG/dropped.log 2>&1 ;;
    figures2) for f in figures_decisive figures_v5; do $G 1.5 $M $G_PKG.$f >> $LOG/figures2.log 2>&1; done ;;  # design_ladder, bounds_forest, near_miss (decisive JSON), itt_by_class
    v5)       if [ -f "$ITT4000/PARAMETERS.md" ]; then export XC_ITT4000=1; fi
              $G 6 $M $G_PKG.v5_class > $LOG/v5_class.log 2>&1 ;;
    near)     if [ -f "$ITT4000/PARAMETERS.md" ]; then export XC_ITT4000=1; fi
              $G 6 $M $G_PKG.v6_near > $LOG/v6_near.log 2>&1 ;;
    placebo)  $G 6 $M $G_PKG.placebo_contacts --workers 4 > $LOG/placebo.log 2>&1 ;;
    past)     if [ -f "$ITT4000/PARAMETERS.md" ]; then export XC_ITT4000=1; fi
              $G 6 $M $G_PKG.v6_past > $LOG/v6_past.log 2>&1
              $G 1.5 $M $G_PKG.figures_v6 >> $LOG/v6_past.log 2>&1 ;;
    *) echo "unknown step $s"; exit 1 ;;
  esac
done
echo "== done $(date +%H:%M:%S)"
