---
name: logbook-entry
description: Read or write the xc-lab logbook, which is a handover note for the next Claude session. Use at the start of a session (read the latest entry) and at its end (write or extend the day's entry), or when asked to log work or add a Correzione.
---

# Logbook

`logbook/AAAA-MM.md`, in Italian, newest day on top. Matteo does not read it: it is the memory the next session reads to restart without re-deriving anything. Write for that reader.

## Start of a session

Read only the top entry of the newest month file (`sed -n '1,/^## /p'`-style: the first `## ` block, plus the next one if the first is short). Take from it **Prossimo**, **Non va** and any **Correzione:**. Do not read older entries unless a task needs the history of one thing; then grep for it.

## End of a session

1. Facts: `git log --since=midnight --format='%h %s'` in xc-lab, plus what this session did. If today's entry exists, extend it, never duplicate.
2. Write the entry, 4 to 8 lines in total:

```markdown
## 2026-12-04 ven · tema1, tema2

- **Fatto:** una riga, con il commit.
- **Trovato:** il numero che conta e dove sta (file, macro o chiave JSON).
- **Non va:** stranezze e problemi aperti, con il posto esatto (file:riga) e se l'effetto è misurato.
- **Prossimo:** il punto concreto da cui ripartire; decisioni che aspettano Matteo.
- **Rif.:** `hash`, `hash`
```

   - Only lines with content; weekday in Italian (lun mar mer gio ven sab dom); themes after `·`.
   - Facts that git or the code already record (what a commit changed, how the code works) stay out. What stays: results and their number, why a choice was made or dropped, what failed, what is open, what the user decided.
   - Short plain sentences; a pointer (file, key) beats a pasted table.
   - A report or note is cited with its commit (`group_vs_solo @ f57741c`), never alone.
   - Freeze a figure with `logbook/fig.sh <pdf|png> <name>` only when it is the sole record of a result; otherwise cite the file and the number.
3. Do not commit the logbook unless asked.

## Rules

- A past entry is never rewritten. A changed result gets, on the day it is found, `- **Correzione:** cosa valeva prima (giorno) e perché non vale più.`
- Numbers come from the run's JSON/macros, not from memory.
- A README states the current state; history (what was tried, what went wrong) goes here.
