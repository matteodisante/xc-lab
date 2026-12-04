---
name: new-analysis
description: Scaffold a new method (methods/<slug>) or analysis topic/subfolder (analyses/<topic>) in xc-lab with the right README, tests and index line. Use when starting a new method or analysis.
---

# New method or analysis

First decide where it goes (see `CLAUDE.md`):
- **Method**: a procedure we build (how to identify groups, label phases) → `methods/<slug>/`, one folder, no date in the name.
- **Analysis**: a question asked of the flight data with existing methods → `analyses/<topic>/`. A different question on an existing topic is a subfolder split by document (`groups/vs-solo/`), not a new code tree. Code two topics need goes to `common/`, never through `sys.path`. Copy code between folders freely; the third copy moves to `common/`.

## Method scaffold

- `README.md`: first line `Status: <status> · started YYYY-MM-DD · updated YYYY-MM-DD`; then the question, the answer in three lines, and the xc-dynamics commit (`git -C ../xc-dynamics rev-parse --short HEAD`).
- Code, with `test_*.py` beside it covering every number the answer rests on.
- `out/` (git-ignored). The note `.tex` and its PDF sit in the folder and are committed (write it with the `lab-report` skill).
- Add one line, with status, to `methods/README.md`.

## Analysis scaffold

- `README.md`: a map first (question → scripts → document); then the data and code version; then for each script what it computes and its result, beside the paper's when it reproduces one.
- `test_*.py` covering every number the README and the documents quote.
- `out/<run>/` for generated files (git-ignored); heavy caches on `/Volumes/SSD_DISANTE/xc-lab/<params>/` with a `PARAMETERS.md`.
- Add one line to `analyses/README.md`.

## Rules

- A README states the current state, not history; history goes to the logbook.
- Prefer familiar, standard tools; a rare mathematical or statistical instrument only when a simpler one cannot answer the question, explained in a few plain lines.
- Start with the plan of what the analysis will decide, and keep only the checks a result depends on; the rest waits under "Later, only if needed".
- Data: flights under `/Volumes/SSD_DATA` (paths in `../xc-dynamics/configs/download.yaml`). Runs on data go through `common/memguard.sh` (see `agent-brief`).
- Do not commit unless asked.
