---
name: slides-from-report
description: Build or revise a meeting deck (LaTeX beamer) in xc-lab/meetings from a report or note. Use when asked for slides, a talk, or changes to a deck in meetings/.
---

# Slides from a report

Decks are LaTeX, never a Slides artifact. English. Folder `meetings/YYYY-MM/<talk>/` holds `<talk>_slides.tex`, its compiled PDF, `tikz/` and `fig/`. A deck points to the analysis folders it reports. `\author{Authors}`, never the real name.

## Structure

- The main line follows the report's questions in its order: **one frame per question**, no result left out of the story.
- Frame grammar, compressed from the report: **Q.** (the title) · **Tool** (one short line) · **Result** (large figure) · **Observation** (≤ 2 bullets) · **Take home** (box, with the report's qualifiers).
- Details go in a part named **Technical slides** (never "Backup"). Each one is linked from the main frame it supports, with a link back.
- A short "what the data are" frame stays in the main line. No bare jargon labels: define the control or the term where it appears (e.g. not just "mock").
- Start from the list of the report's \Q and a map story step → frame, to check coverage.
- Long decks split into parts (e.g. Part I, Part II) each with its own answers.

## Content of a frame

- Math-physics style: start from the formula or definition, then the figure, then one or two short lines. Numbers as compact expressions (`τ* = 38.1 min`). No paragraphs, no explanatory sentences the speaker can say aloud.
- **Plots and take home come first.** Figure full width and as tall as fits, ≥ ~0.6 of the frame height; cut text before shrinking a plot; nothing (legend, box) covers data.
- Use the report's own figures, lag-resolved over every lag analysed (up to the largest), not single-lag forests; redraw only for visibility, with the same quantities. New kinds of plot only when indispensable.
- Observations read only the figure on that slide. Numbers from other analyses or appendices do not belong there. A take home states only what this frame shows, never the next result.
- Bold the key word or short phrase of a take home or observation (the answer: "Yes", "not stronger"), never whole sentences.
- Airy frames: Tool ≤ 1 short line, 1-line take home, white space.

## Compiling

Compile when an edit can move the layout (figures, TikZ, longer text, new slides) and look at the changed pages; skip for a pure word swap of the same length. Report in one line, no logs. Regenerating figure files is always fine. Check each rendered frame for overflow and overlaps. Thesis is never compiled unprompted.

## Special cases

- `meetings/2026-12/motion_story`: two versions of the story (expanded + schematic) share preamble and macros; every change goes into both.
- After a first draft: offer a cold-reader review (do not spawn Opus agents without asking) and a fidelity check against the report (a Sonnet agent can do it).
