# xc-lab

The lab where Matteo tests ideas for the weekly internship meetings. Speed comes first:
Matteo reads the conclusions, not the code, so the tests are what make a result
trustworthy. Nothing here is reviewed: a result headed for the thesis or a paper is rewritten
and checked in xc-dynamics (or the paper's repository). Lab code stays in the lab.

## Neighbours

- `../xc-dynamics`: reviewed thesis code. Import from it freely.
- `../soaring-legacy`: the old monorepo frozen at tag `legacy-final`. Reach it only
  through `common/legacy.py`, so that porting a piece to xc-dynamics is a one-file change.
- `../xc-viewer`: the viewer; `methods/group-identification/export_viewer.py` writes its group data.

All are read-only from here: edit them only in a session opened in their own repo. A
bug found in soaring gets a workaround in `common/legacy.py`, with a comment saying what
the port to xc-dynamics must fix.

## Layout

- `methods/<slug>/`: a procedure we build (how to identify groups, how to label phases), with its
  code, tests and note. `methods/README.md` lists them, one line each, with status.
- `analyses/<topic>/`: questions asked of the flight data with existing methods (ours or a
  paper's). `analyses/README.md` lists them.
- `common/`: helpers shared by methods and analyses, with their tests.
- `logbook/`: the lab diary.
- `meetings/YYYY-MM/<talk>/`: slides.

## Methods

One method, one folder, no date in the name.

- `README.md`: a first line with the status and the dates (started, last updated), the
  question, the answer in three lines, and the xc-dynamics commit it ran on
  (`git -C ../xc-dynamics rev-parse --short HEAD`).
- The code, with `test_*.py` beside it covering every number the answer rests on.
- `out/` for generated files (git-ignored). The note `.tex` and its PDF sit in the folder and
  are committed.

## Analyses

One folder per topic (`phases`, `groups`); the scripts of a topic are one pipeline and import
each other freely. Different questions on one topic are split by their documents, one subfolder
each (`groups/vs-solo/`, `groups/structure/`), not by splitting the code. A new topic gets its own
folder; code that two topics need goes to `common/`, never through `sys.path` into another
topic.

- `README.md`: first a map, question → scripts → document; then the data and code version; then
  for each script what it computes and its result, beside the paper's when it reproduces one.
- `test_*.py` covers every number the README and the documents quote.
- `out/<run>/` for generated files (git-ignored); heavy caches on SSD_DISANTE in folders named by
  their parameters, with a `PARAMETERS.md`.

Copy code between folders freely. The third copy of a function moves into `common/`.

## READMEs and logbook

A README states the current state: question, answer, files, how to rebuild. What was tried, when,
and what went wrong goes to the logbook, not to the README.

`logbook/AAAA-MM.md`, in Italian (everything else in English), newest day on top; the format and
rules are in `logbook/README.md`. It is a handover note for the next Claude session, not for Matteo.
At the start of a session read only the newest entry (Prossimo, Non va, Correzione). At the end,
add or extend the day's entry in 4-8 lines (skill `logbook-entry`): Fatto / Trovato / Non va /
Prossimo, the key number and where it lives, the day's commits. Past entries are never rewritten:
a changed result gets a dated **Correzione:** line on the day it is found.

## Matteo's annotations on a report

Matteo highlights and notes the report PDF in Preview (the VS Code viewer does not write into the
file). Every latexmk run, his or mine, goes through `~/.latexmkrc` and `common/pdflatex_keep_notes.sh`
(`common/pdf_notes.py`): before the compile it remembers the highlights in `out/highlights_<name>.json`
and writes the new ones to `out/annotations_<name>_<time>.md` beside the report (page, section,
highlighted text, note); after the compile it puts the highlights back, found again by their text. A
highlight on text that was edited drops out. Before editing a report, list that `out/` folder and apply
every unapplied list (move it to `out/applied/`); once applied, run
`common/memguard.sh 2 uv run --with pymupdf python common/pdf_notes.py <report>.pdf --clear`, so the
done highlights do not come back. Sticky notes and drawings are listed but not restored.

## Meetings

`meetings/YYYY-MM/<talk>/` holds the slides of one talk (`<talk>_slides.tex`, its PDF and
its `tikz/` figures), which point to the folders they report. Slides are in English.

## Data

Flights live under `/Volumes/SSD_DATA` (paths in `../xc-dynamics/configs/download.yaml`;
raw `.igc` files under `xc-viewer-data/<discipline>/raw/igc/`). Lab caches and runs live on
`/Volumes/SSD_DISANTE/xc-lab/`. A test that needs a disk skips when it is not mounted.

## Rules for every document

They hold for every paper, report, note, deck and thesis chapter, now and later (Matteo, 2026-12-10); the full list
with examples is in `story/plan.md`, "Rules for every paper".

- Every result is shown (figure, table, or number with its band) or dropped; figures carry the messages.
- At most 3-4 curves per panel; more go to small multiples or to the JSON. Supplementary held to the same standard.
- Every method gets a schematic unless it is a plain count or threshold.
- Words match the numbers: overlapping bands are "not distinguishable"; causal verbs only with a design that supports
  them. A claim-calibration pass before a document is called finished.
- Titles state the message and claim no cause the design cannot support.
- Human voice: no rhetorical question closing every section, no aphorism closing every paragraph, varied sentences.
- Layout: `common/check_layout.sh` after every compile, then look at the pages: nothing past margins, nothing
  overlapping, figures readable.
- Sketches are called sketches; a variable we compute in place of a metadata one is justified and shown.
- Measured and extrapolated are kept apart, with the assumptions stated.
- Every number from a frozen run; every agent's figure or number checked by me before it is quoted.
