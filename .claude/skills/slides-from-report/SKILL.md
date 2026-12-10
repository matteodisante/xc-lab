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

## Spoken, not read

Nobody reads sentences of text while the speaker is talking, neither Matteo nor the audience. The text on a slide has two jobs only: help Matteo keep the thread, and help the audience grasp the figure. Everything else is said aloud.

- Keep it to the lightest wording that does both jobs: a label, a number, a formula, a few words. If a phrase can be spoken, it is not on the slide.
- Simple words, one idea per line. Nothing complex or hard to parse at a glance: if it needs re-reading, cut or split it.
- The layout must be readable from the back: big plots, large type, white space, nothing crowded or small. If a frame does not fit without shrinking the figure or the type, remove text or split the frame.
- Reference: the body of `meetings/2026-12/motion_story` (most liked), then `meetings/2026-11/group_story`. Match their density.

## Content of a frame

- Math-physics style: start from the formula or definition, then the figure, then one or two short lines. Numbers as compact expressions (`τ* = 38.1 min`). No paragraphs, no explanatory sentences the speaker can say aloud.
- **Plots and take home come first.** Figure full width and as tall as fits, ≥ ~0.6 of the frame height; cut text before shrinking a plot; nothing (legend, box) covers data.
- Use the report's own figures, lag-resolved over every lag analysed (up to the largest), not single-lag forests; redraw only for visibility, with the same quantities. New kinds of plot only when indispensable.
- Observations read only the figure on that slide. Numbers from other analyses or appendices do not belong there. A take home states only what this frame shows, never the next result.
- Bold the key word or short phrase of a take home or observation (the answer: "Yes", "not stronger"), never whole sentences.
- Airy frames: Tool ≤ 1 short line, 1-line take home, white space.
- **Intuition, in little space.** The audience must leave knowing why each tool and what each result means at bottom. On the slide it takes few words: the Tool line says what the tool is sensitive to, not its name alone (e.g. "MSD: how fast the spread grows"); the take home says what the result means for the flights, not only its value. When the intuition needs a picture, a small sketch or toy case beats a sentence. The full explanation is said aloud.

## Lint

Before delivering, run `common/memguard.sh 1 uv run python common/lint_slides.py <deck>.tex`. It measures the body (not the technical slides): items per frame ≤ 0.6, figures per frame ≥ 0.85, figure height ≥ 0.58 of the frame, take-home share ≥ 0.70, bold spans per frame ≥ 1.5, and lists frames with > 2 bullets, > 100 words, a small figure or no take home. The thresholds are provisional (tuned on motion_story and group_story as liked, two older decks as rejected). It informs, it does not decide: fix the flagged frames unless there is a reason, and say which you left.

## Compiling

Compile when an edit can move the layout (figures, TikZ, longer text, new slides) and look at the changed pages; skip for a pure word swap of the same length. Report in one line, no logs. Regenerating figure files is always fine. Check each rendered frame for overflow and overlaps. Thesis is never compiled unprompted.

## Special cases

- `meetings/2026-12/motion_story`: two versions of the story (expanded + schematic) share preamble and macros; every change goes into both.
- After a first draft: a cold reading and a fidelity check against the report, both by a Sonnet agent (rules in "Tokens, models and subagents" of `~/.claude/CLAUDE.md`).

## Rules for every document

Apply the section "Rules for every document" of xc-lab/CLAUDE.md (full list in story/plan.md, "Rules for every paper"): it overrides anything here that conflicts.
