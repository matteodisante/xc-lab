---
name: lab-report
description: Write or rewrite an xc-lab report or note (LaTeX) so that it is short, simple and fast to read, as one scientific story with plots, observations, deductions, and technical detail in appendices. Use for any new report/note in methods/ or analyses/, or when a report is too heavy.
---

# Lab report

Goal: a report Matteo can read fast and understand at once. Past reports were too heavy and split into sealed boxes. A report is effective only if it is **understood**: simple words, short sentences, one idea each.

## Intuition first

The intuition is the most important thing a report carries: it is what makes a reader understand, or not. After reading, the reader must know, for every tool and every result:
- **Why this tool**: the idea behind it, what it is sensitive to, why it answers this question (and why a simpler one would not). Not only its definition.
- **What it tells us at bottom**: what the result means physically for the flights, in one plain sentence, beyond its value and its significance.

Give the intuition before the formalism (a picture, a toy case, an everyday analogy when it is exact), and restate it in the take home. A section whose tool or result has no stated intuition is not finished. Definitions and derivations can go to an appendix; the intuition never does.

## Model: an APS paper

Matteo likes American Physical Society articles (Physical Review). Write in that spirit: a short abstract that states the result, an introduction that says why the question matters and what we do, results driven by figures and equations, a short discussion, derivations and details in appendices. Equations belong to the sentences and are numbered; each figure has a caption that can be read alone and says what to see; "we" and plain verbs; no sealed boxes. The two ideas below (one-page story, appendices) are how this applies to lab notes.

A report is an APS-style article in one column, with a good mix of equations, figures and explanation. Two differences from a paper:
- **It reports an analysis Matteo asked for.** It opens with that request as the question and answers it first. It may also hold findings a paper would drop because they are less useful or less interesting; keep them short and put them after the answer or in the appendices, so they do not weigh on the main story.
- **Plots are still the main elements, but only the really useful ones.** A figure earns its place by carrying a result or an argument the text relies on; one that only shows a check, a variant or a curiosity goes to an appendix or is dropped.

## Shape

Every report has a clickable table of contents (`\tableofcontents` with hyperref), right after the abstract and the one-page story, with the appendices listed. Section titles are questions or short plain phrases, so the index alone tells the story. For a long report, also a short "where to find" line per appendix in the body.

1. **The story in one page**, first: the question, why it is hard, what we did, what we found, in plain prose with the one key figure. Someone who reads only this page knows the answer.
2. **Body**: one continuous story with plots, observations, deductions. It is a thread, not a set of compartments:
   - Each section is titled by, or opens with, the question it answers, in a natural sentence.
   - Then, in running prose: what we did and **why** (the reason in the same sentence as the tool), what we see (the figure sits beside the text and the text points at what to look at), what we deduce from it.
   - Close with one short **Take home** (boxed, one or two sentences) and a sentence that leads to the next question. No fixed Question/Tool/Result/Obs grid, no scattered bullet lists in the report itself; bullets belong to its synthetic version (below).
3. **Appendices**: the technical part of the explanations: full definitions, derivations, audits and robustness, theory the reader lacks written from scratch (e.g. graph theory), choice tables (choice | value | why), reproduction. The body links to them by label when a reader may want more.

## Synthetic version (always)

Every report comes with a synthetic version, `<report>_synthetic.tex` beside it, compiled and committed with it. Standard procedure, not on request. Its reader is the professor, who gets the full report too but will read only this, so it must stand alone.
- **About one third of the report's text** (words outside figures and captions, body + appendices); synthetic means short text. Pages are free: never shrink a figure to save space. Measure the word ratio before delivering; if it is above a third, cut text.
- Same shape as the report: "The answer in bullets" first, a table of contents, the same sections. **Only the important figures**: the one each take home rests on, whole, never cropped, **large and readable** (at least the report's size); a section that needs no picture has none. The other figures stay in the report. Each section opens with its question (`\Q`) and closes with its take home box, as in the report. Shares the report's preamble, macros and figure files. (A compact 9-page version with cropped figures, status tags and no questions or take homes was tried on 2026-12-04 and judged uglier and less clear.)
- The prose is replaced by bullets that carry what we did and why (the intuition of the tool, in one line), what the figure shows, one or two key numbers, what we deduce. A reader of the bullets, figures and formulas alone gets every result and its reasoning. Short bullets, one idea each; never a row of many numbers in one bullet. Numbers from the same macros.
- **Keep the key formulas.** Shortening cuts words, never the equation a result rests on (a decomposition, a definition, a limit): "the loss splits into turns, stop-and-go, spirals and a coupling" without the sum is unreadable. Before delivering, check every displayed equation of the report: each one the synthetic's bullets use stays, as a display. (Error found on 2026-12-04 in mountain_motion_synthetic.)
- Self-contained: every symbol defined, no pointers to the report's appendices (one closing line may say that definitions and checks are in the full report), its own short bibliography. Preliminary parts are clearly marked as such.
- Ends with what worked, what partly, what is open.
- Cold reading with a professor's brief (Sonnet): also "what would a professor ask first in a meeting that the document does not answer". Fix what changes understanding.
- Every change to the report goes into the synthetic version in the same session. Check its pages too before delivering.

## Equations, plots and words

Formulas and plots are the kings of a report; words serve them and are still important. Words carry what a formula or a plot cannot: why we do this, what the symbol means physically, where to look in the figure, what we deduce.

- Pick per concept whichever makes it clearer, formula or words; often the formula, but words when they help more. A sentence that lists the pieces of a formula ("X splits into A, B, C") is the typical miss: write the formula, with the names under its terms.
- Say a concept with a formula when the formula is simpler than the sentence. Do not turn a one-line formula into a paragraph, and do not paraphrase an equation that is already clear; that makes the report longer, not clearer.
- Use words where the formula leaves the reader guessing: the idea behind it, what it measures, what the result means. One equation, one idea; a short sentence of motivation before it, a short sentence of meaning after it only when the formula alone does not say it.
- Use familiar tools. An unusual mathematical or statistical instrument appears only when a simpler one cannot answer the question; then explain it in a few plain lines (what it is, why the simple one fails), with the theory in an appendix written from scratch.
- Define every symbol at first use, in the sentence, not in a list.
- Prefer a picture or a toy example before heavy formalism. Explain what a result means, not only its value.
- Define each measure once, in the body where it first matters; full detail in the appendix.

## Language

- Simple English, plain verbs, short sentences. No jargon without a one-line explanation; no convoluted phrasing; no filler ("it is worth noting").
- **As short as possible, but complete.** A 40-page report is heavy to read, whatever its quality. Cut whatever the argument does not need: a check stays only where a result depends on it, and an appendix holds only what a reader needs to verify or reproduce a result (the appendix counts toward the weight too). If a section can be said in half, say it in half. Completeness means every question answered and every result supported, not every check ever run.
- If body plus appendices pass about 25 pages (provisional; tune it after measuring), stop and propose to the user what to cut or which part to split into a separate document, instead of delivering it.

## Results as figures

- Every result stated in the text is visible in a figure; a result with no panel gets one. Text quotes one or two numbers that carry the argument and points to the figure.
- Tables only for the few key numbers; full tables in appendices.
- Multi-panel figures keep only non-redundant statistics (chosen by measurement, e.g. `analyses/groups/redundancy.py`); the rest stays in JSON/tables.
- Numbers in the text come from generated macros (JSON → `.tex`), never typed by hand. Comments follow the numbers actually obtained, never written in advance.

## Conclusions

One paragraph answering the question, then what is supported and what is not, then what is open.

## Before delivering

- Compile and look at the pages (figure size, overflow). Cold-read test: page 1 + figures + take homes alone must tell the story.
- **Metrics: mandatory, before the line edit.** `common/memguard.sh 1 python3 common/report_metrics.py <report>.tex` flags body paragraphs above 130 words and sentences quoting more than 3 results (generated macros). Fix every flag of the report: split a paragraph into its steps (what we measure, what we see, what it means); keep one or two numbers per sentence, the rest stay in the figure or the JSON; a procedure (how the crests are extracted) or a side check (a second test that no conclusion rests on) goes to an appendix, with one sentence and a pointer left in the body; nothing is described both in the body and in an appendix. A flag may stay only with a reason (a value with its lag, a range). In the synthetic version only the number flags apply. (Added 2026-12-04: mountain_motion passed the line edit and the cold reading with 38 such flags, and Matteo found it heavy at first sight.)
- **Line edit: mandatory, before the cold reading, on the report and on its synthetic version.** The cold reading only says where a reader gets lost; it misses undefined symbols, repetitions and long sentences that do not block understanding. Brief (`model: sonnet`, one agent per document, in parallel): "Read <file>.tex (the macros are numbers, ignore their values). List, with line numbers, at most 40 items, most important first: (1) every symbol or term used before it is defined, or never defined; (2) every concept, formula or result stated twice in the body; (3) every word used with two meanings, or two words for one thing; (4) every sentence that can be cut or shortened without losing content, with the shorter version; (5) every word harder than needed, with the plain one. Do not edit the file." Apply every item that makes the text shorter or clearer, in both documents; skip with a reason the rest.
- **Cold reading: mandatory, without being asked.** A report (new, or a section rewritten or added) is not delivered until a Sonnet agent has read the compiled PDF cold. Matteo must never have to ask for it. Brief (`model: sonnet`): "You do not know this work. Read <report>.pdf only (not the .tex, not the repo). Report, at most 15 lines: (1) the answer of the report in 3 lines as you understood it; (2) each place where you got lost or had to reread: page, section, the sentence, why; (3) each result you could not understand from the text and its figure: what was missing (a definition, a picture, a step); (4) figures you could not read (too small, unclear axes or legend); (5) for each tool and each main result, in one line: the intuition you took away (why this tool, what the result means at bottom), or 'none' where the text gave you only a definition or a number." Then fix every point that changes understanding, recompile, and check the pages that changed. List the rest in one line each when delivering, together with the agent's 3-line summary, so Matteo sees what a stranger took away. One round only; a second only if the fixes rewrote a whole section.
- For a result headed for the thesis or a paper, also the adversarial check of "Tokens, models and subagents" in `~/.claude/CLAUDE.md`. Delegate mechanical work (macros, numbers against JSON, compiling) to Sonnet or haiku agents; the narrative and deductions are written by the main model.
- Revising an existing note: mark changes with `\add{}`/`\del{}` as in `analyses/motion/story/preamble.tex`.
- Methods: README first line has status and dates, plus the xc-dynamics commit. `\author{Authors}`, never the real name. Report language is English.

## Rules for every document

Apply the section "Rules for every document" of xc-lab/CLAUDE.md (full list in story/plan.md, "Rules for every paper"): it overrides anything here that conflicts.
