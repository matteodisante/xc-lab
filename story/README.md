# story/

The three papers (motion, groups, model) in four products each (outline, prose, full, slides in `meetings/2026-12/<topic>_paper/`), and the rules that hold for all of them (`plan.md`, "Rules for every paper").

```
story/
  plan.md        rules for every paper, plans and decisions per paper
  common/        palette.tex, outline_style.tex, outline_macros.tex (used by every paper); tikz/ (drawings used by
                 papers of more than one topic: pigeonhole_bootstrap, rho_kinds, corridor); references_check.md,
                 research_pilot_practice.md
  motion/        paper_motion_{full,prose,outline}.tex/.pdf, motion_numbers.tex, tikz/, judges/, out/
  groups/        paper_groups_{full,prose,outline}.tex/.pdf, groups_macros.tex, groups_numbers.tex,
                 groups_v2_numbers.tex, groups_v2_glide_numbers.tex, groups_v2_plan.md, tikz/, fig/, judges/, archive/, out/
  model/         paper_model_{full,prose,outline}.tex/.pdf, model_numbers*.tex, tikz/, judges/, archive/, out/
  thesis/        thesis_outline.tex/.pdf (uses motion_numbers and the common drawings); archive/ (the first outline, story.tex)
```

## Where things come from

- `*_numbers*.tex` are generated, never edited by hand. They live with the paper that generates them
  (`analyses/motion/paper/numbers_tex.py` -> `motion/motion_numbers.tex`;
  `analyses/motion/group/{numbers_tex,numbers_v2_tex,glide_numbers_tex}.py` -> `groups/`;
  `analyses/motion/model/{report,report_ground,surrogate_controls_macros,surrogate_model}.py` -> `model/`).
  Other papers and the decks input them by relative path (`\input{../motion/motion_numbers}`).
- `groups/fig/` holds the v2 figures of the groups paper (copied there by `analyses/motion/group/figures_v2.py`).
  The other figures are read from the frozen folders of `analyses/` (`\FreezeFig`, `\graphicspath`).
- `judges/` keeps the reports of the review panels, as they were written (paths inside them are those of their day).
- `<topic>/out/` (git-ignored) is the highlight memory of `common/pdf_notes.py`, beside the PDFs it belongs to:
  `highlights_<name>.json`, `annotations_<name>_<time>.md`, `applied/`.

## Compile

```
cd story/motion && latexmk -pdf paper_motion_full.tex      # same for _prose, _outline; groups, model likewise
common/check_layout.sh story/motion/paper_motion_full.tex  # from the repo root, after every compile
```

Always compile from inside the topic folder: the `\input` paths are relative to it. The decks in
`meetings/2026-12/{motion,groups,model}_paper/` input `../../../story/common/...` and `../../../story/<topic>/...`.
