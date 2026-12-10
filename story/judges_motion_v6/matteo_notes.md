# Matteo's notes on the motion outline (2026-12-10), with the fix to apply in every product

Source: story/out/annotations_paper_motion_outline_20261210-124952.md (move it to story/out/applied/ once applied,
then run `common/memguard.sh 2 uv run --with pymupdf python common/pdf_notes.py story/paper_motion_outline.pdf --clear`).

1. "Within open flights the relief still orders persistence" — "only open? not closed?". Fix: the order holds
   within every class (open alpha* 0.98/0.93/0.84; returned flights cross 1/2 at 46/62/92 min, i.e. later in the
   mountains... check the direction against the macros and say it per class). Say "within each class".
2. "The same pilots keep the contrast" — "what does it mean?". Fix: say it plainly: pilots who fly both terrains turn
   back far more often and keep less heading memory in the mountains, as much as all pilots do; so the contrast
   does not come from which pilots fly where.
3. "Null models: the persistent random walk" — "why a PRW and not an intermittent correlated random walk?". Fix:
   our motion is intermittent (glides and breaks), so the natural null is an intermittent persistent walk; say it,
   and say why the PRW is still the right long-scale null: with a clock of finite mean the clock drops out at long
   lags (Methods derivation), and the route alone is a persistent walk. Cite intermittent-walk literature
   (Benichou et al. 2011 for intermittent search; the route x clock subordination).
4. "and that time is not travel" — "so lag 0 is after leaving the 3 km around take-off?". Fix: state it explicitly:
   every lag is counted from the departure, the first exit beyond 3 km from take-off; the time spent near the hill
   before it is excluded.
5. "across the breaks, the climb circles" — breaks are everything between two glides, not only the climbs: a break
   is schematically a search phase plus a climb phase. Fix the wording everywhere (Box 1 caption, route definition,
   Methods m:hmm, m:route), consistent with the hmm_phases schematic.
6. "a natural experiment on intermittent, terrain-bound movement" (underlined, no note): keep, it is liked.
