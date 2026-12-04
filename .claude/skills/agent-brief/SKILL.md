---
name: agent-brief
description: Write the brief for a Sonnet agent that implements, runs jobs, regenerates tables/macros, or checks numbers in xc-lab. Use whenever delegating work, especially work that touches data (RAM and CPU rules included).
---

# Agent brief

Delegate to Sonnet what it can do: implementation, runs and their waiting, mechanical edits, regenerating tables and macros, checking numbers against JSON. The main model keeps design, review, interpretation, decisions. Models, when to delegate and adversarial checks: follow "Tokens, models and subagents" in `~/.claude/CLAUDE.md`.

## The brief

State, in this order:

1. **Goal** in one sentence, and why (so the agent can judge edge cases).
2. **Files** it may read and edit, with absolute paths; everything else is read-only (`../xc-dynamics`, `../soaring-legacy`, `../xc-viewer` are never edited from here).
3. **Steps**, numbered, concrete. Decisions already made are stated as facts, not reopened.
4. **Constraints**: keep the analysis simple (a check stays only where a result depends on it); results as figures, numbers from generated macros; lab code imports legacy only through `common/legacy.py`.
5. **Report back**: the key numbers (with file/JSON key), what changed (files), what did not work. Short; no logs.

## Data, CPU and RAM

If the work touches data, copy the "CPU and RAM" section of `~/.claude/CLAUDE.md` into the brief (the numbers live only there, so they never drift), and add:

- Every python/uv script runs through `/Users/matteodisante/local_master_thesis/xc-lab/common/memguard.sh <GB> <cmd>`; a project hook (`.claude/hooks/require_memguard.py`) blocks the call otherwise. `MEMGUARD_OFF=1` as a prefix only for runs known to be light.
- Long jobs run in the background, with the cache on `/Volumes/SSD_DISANTE/xc-lab/<params>/` plus a `PARAMETERS.md`; figures in `analyses/<topic>/out/<run>/`. Runs must be resumable.
- Tests that need a disk skip when it is not mounted.

## After it returns

Check the diff and the key numbers yourself against the JSON before relaying them. Do not re-run the agent's work to "make sure" unless a number looks off.
