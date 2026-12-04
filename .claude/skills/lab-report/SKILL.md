---
name: lab-report
description: Write or rewrite an xc-lab report or note (LaTeX) so that it is short, simple and fast to read, as one scientific story with plots, observations, deductions, and technical detail in appendices. Use for any new report/note in methods/ or analyses/, or when a report is too heavy.
---

# Lab report

Goal: a report Matteo can read fast and understand at once. Past reports were too heavy and split into sealed boxes. A report is effective only if it is **understood**: simple words, short sentences, one idea each.

## Shape

1. **The story in one page**, first: the question, why it is hard, what we did, what we found, in plain prose with the one key figure. Someone who reads only this page knows the answer.
2. **Body**: one continuous story with plots, observations, deductions. It is a thread, not a set of compartments:
   - Each section is titled by, or opens with, the question it answers, in a natural sentence.
   - Then, in running prose: what we did and **why** (the reason in the same sentence as the tool), what we see (the figure sits beside the text and the text points at what to look at), what we deduce from it.
   - Close with one short **Take home** (boxed, one or two sentences) and a sentence that leads to the next question. No fixed Question/Tool/Result/Obs grid, no scattered bullet lists; the grid belongs only to the schematic version when explicitly asked.
3. **Appendices**: the technical part of the explanations: full definitions, derivations, audits and robustness, theory the reader lacks written from scratch (e.g. graph theory), choice tables (choice | value | why), reproduction. The body links to them by label when a reader may want more.

## Equations and words together

- Introduce an equation in words first (what we want to measure and why), show it, then say **in words** what it says. One equation, one idea.
- Define every symbol at first use, in the sentence, not in a list.
- Prefer a picture or a toy example before the formalism. Explain what a result means, not only its value.
- Define each measure once, in the body where it first matters; full detail in the appendix.

## Language

- Simple English, plain verbs, short sentences. No jargon without a one-line explanation; no convoluted phrasing; no filler ("it is worth noting").
- Cut whatever the argument does not need: a check stays only where a result depends on it. Length follows clarity, not a page count; but if a section can be said in half, say it in half.

## Results as figures

- Every result stated in the text is visible in a figure; a result with no panel gets one. Text quotes one or two numbers that carry the argument and points to the figure.
- Tables only for the few key numbers; full tables in appendices.
- Multi-panel figures keep only non-redundant statistics (chosen by measurement, e.g. `analyses/groups/redundancy.py`); the rest stays in JSON/tables.
- Numbers in the text come from generated macros (JSON → `.tex`), never typed by hand. Comments follow the numbers actually obtained, never written in advance.

## Conclusions

One paragraph answering the question, then what is supported and what is not, then what is open.

## Before delivering

- Compile and look at the pages (figure size, overflow). Cold-read test: page 1 + figures + take homes alone must tell the story.
- Offer a cold-reader review; do not spawn Opus review agents without asking. Delegate mechanical work (regenerating macros, checking numbers against JSON, compiling) to Sonnet agents; the narrative and deductions are written by the main model.
- Revising an existing note: mark changes with `\add{}`/`\del{}` as in `analyses/motion/story/preamble.tex`.
- Methods: README first line has status and dates, plus the xc-dynamics commit. `\author{Authors}`, never the real name. Report language is English.
