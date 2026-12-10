# Groups refreeze on motion's flight set: finished 2026-12-10 17:30

Nothing is running; nothing to resume. Frozen JSONs in `analyses/motion/group/out/freeze/` (all stamped with `flights_manifest_sha256` d97117483e90060582628dc1ff4f7ed60feb784bffd824925f9aae7a3756f93e, 126233 flights), `story/groups_numbers.tex` regenerated, figures in `out/freeze/figures/`.
To redo a step: `XC_ITT4000=1 analyses/motion/group/run_freeze.sh resume` (runs only v4 / v5 / past / near whose JSON is incomplete), or a step by name (`summary equal v4 v5 past near teamitt numbers`). The freeze refuses a dirty code tree.
