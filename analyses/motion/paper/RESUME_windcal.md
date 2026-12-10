# Wind calibration deciding test: resume file

Worktree branch `worktree-agent-a4d081631ef69d608` (root `/Users/matteodisante/local_master_thesis/xc-lab/.claude/worktrees/agent-a4d081631ef69d608`). `PY=/Users/matteodisante/local_master_thesis/xc-lab/.venv/bin/python`.
Symlinks (not to be added to git): `analyses/**/out` -> main checkout, `../xc-dynamics`, `../soaring-legacy` (in `.claude/worktrees/`).
Prefix of every command: `PYTHONPATH=. XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 3 $PY -m analyses.motion.paper.deciding_wind_calibration`

| Stage | Command (append) | Status |
|---|---|---|
| cache of per-flight glide-block sums (SSD_DATA relief80_extra/deciding_windcal, resumable; cohort A chunks 0.., random sample B chunks 1000..) | `--stage build --workers 4` | see STATUS |
| JSON out/freeze/deciding_wind_calibration.json | `--stage analysis` (needs a clean code tree: commit first) | not run |
| tests | `common/memguard.sh 2 $PY -m pytest analyses/motion/paper/test_deciding_wind_calibration.py` | passing on synthetic data |

## STATUS
