# Storytelling judge, motion outline v9 (PRX Life framing), 2026-12-10

Read: `story/paper_motion_outline.tex` (v9), `story/motion_numbers.tex`, `story/plan.md` ("Rules for every paper",
"Journals and framing", "How every outline is checked"). Numbers below are the frozen macros.

## 1. The message in one sentence

Over 126,221 flights the relief leaves the glide-and-break clock almost unchanged (7.1 to 7.4 glides per hour,
clock term 0.03 to 0.04 at 1000 s) and shows up in the route: open mountain routes turn back about twice as often
through the air in every wind class. At 2.6 h the long-time gap (alpha* 0.975 lowland, 0.335 high mountains) comes
mostly from the share of flights that come home (11 % lowland, 83 % high mountains, fully or part way), and these
fall below diffusion only on the way back.

The outline carries two messages, route versus clock and homing. The abstract and the intro give them equal
weight. The numbers put homing first: it accounts for the headline alpha* gap, and route versus clock explains the
order within open flights. The order of the body should follow that ranking (see 2).

## 2. The path of sections

Current chain: pheno -> split -> turns -> pilots -> home -> back -> fpt -> asym -> endless.

Where the thread holds:
- pheno -> split ("which part of a flight carries the order") and split -> turns ("what a mountain route does")
  each answer the question the previous section opened.
- home -> back ("how a mountain route comes back") also holds.

Where it breaks:
- **The question opened by pheno is answered three sections later.** The Take of pheno ends on "high-mountain
  flights as a whole fall below diffusion", and pheno already says "most of the gap comes from coming home
  (s:home)". The reader then reads split, turns and pilots before s:home picks this up. The headline number waits
  too long for its explanation.
- **s:pilots is a detour.** It checks a confound for s:turns and opens no question. Its Next ("which flights take
  the mountains below 1/2") does not follow from pilots. It returns to pheno's question.
- **s:turns argues against its own title.** The title says routes "turn back more over relief". The memory split
  in the same section shows that at 10 km, lowland C0 (legs bending) closes 52 % of the high-mountain gap and
  lowland p0 (turn-backs) closes 32 %. The C1<0 detector bullet is a method point in the middle of the result.
- **s:back is mostly nulls.** At most 3 % of returns mirror the way out, and own-climb reuse equals same-day reuse
  (17.3 vs 17.5 %). Only one positive result survives (half of the Alpine way back lies within 1 km of the way out).
  As a section with a 5-panel figure it is a side road.
- **s:fpt is a detour with no Next.** "How far flights get" is a pilot's question. The transport reading (reach
  probability) is one line, and the returned-HM line ("they go far and come back") belongs in s:home.
- **s:asym and s:endless have no Next**, and s:asym is a synthesis (a regime map and a rank of factors) more than a
  question.

Proposed order: pheno -> home -> split -> turns -> asym -> endless, with pilots, back and fpt folded in.

| section | change |
|---|---|
| s:home | Move it right after s:pheno. New Q: "High-mountain flights fall below 1/2 at 2.6 h: which of them, and when?" Next: "Open flights stay high but are still ordered by relief: which part of the flight carries that order?" |
| s:split | Q unchanged. Lead the Steps with the open-class row of t:order, since after s:home the reader asks about open flights. Keep "the clock costs little". |
| s:turns | Title (see 5): "Through the air, open mountain routes turn back twice as often and their legs bend more". Move the C1<0 detector bullet to Methods m:null (one line in the body: "C1<0 comes from the detector; Methods"). Put the memory split (52 % vs 32 %) right after the rates: it says what the turn-backs leave unexplained. |
| s:pilots | Fold it into s:turns as its last bullet ("Same pilots": ratio 21.6 [band] against 18.8 for all pilots, not distinguishable); f:same stays in SI. Remove the section and its Next. |
| s:back | Fold it into s:home as two bullets (retrace 0.49 within 1 km in the Alps; climbs near own way out as often as near same-day climbs). f:back goes to SI. "What sets the corridor is open" goes to Discussion, Corridor. |
| s:fpt | Fold it into s:home (returned HM reach 50 km 12 % of the time vs 1 % lowland: they go far and come back) and into s:pheno (open lowland reaches 50 km 2.4 times as often). f:reach goes to SI. |
| s:asym | Keep it short, as the bridge to s:endless. Next: "Within flights no class settles at 1/2; what would an endless flight do?" |
| s:endless | Keep it as the last result (framing concept 4). Cut the Tools paragraph to the criterion and the f:endreg sketch. Move items (iii) and (iv) of "landing-free ingredients" to SI s:legcorr; keep (i) and (ii). |
| s:intro, Path | Rewrite to match the new order. |

## 3. Introduction and Discussion

**Introduction.** The first bullet does not yet make a PRX Life reader care. It lists movers (foragers, active
particles, birds) and says that alternation and landscape "are hard to separate". It states neither the specific
puzzle nor the result. Two strong hooks sit lower in the text and go unused:
- Vilpellet et al. find one superdiffusive exponent for all soaring flights, while here the relief separates flights
  from the first minute and high-mountain flights as a whole fall below diffusion at 2.6 h.
- A subdiffusive alpha* in a free mover is usually read as confinement. Here it comes from homing, in the flights
  selected by their landing.

The Null models bullet comes before the reader knows why they need it, and the Gap bullet comes after the Path.

| section | change |
|---|---|
| s:intro, Hook | Replace it with: "A landscape can change how often a mover stops and where it turns. Track statistics mix the two, and animal studies rarely have enough tracks per landscape to separate them." Then the soaring sentence. |
| s:intro, new 2nd bullet | "One exponent or many": Vilpellet et al. found a single superdiffusive exponent for paraglider, hang glider and sailplane flights. Over 126,221 flights we find alpha* ordered by relief from 60 s, and high-mountain flights as a whole below 1/2 at 2.6 h. |
| s:intro, order | Hook -> one exponent or many -> soaring as natural experiment -> Gap -> the flight is intermittent (route and clock, Box 1) -> null models (two lines) -> a "Here" bullet with the three findings (homing carries the long-time gap; the clock keeps one pace and the relief sits in the route; in the air frame open mountain routes turn back about twice as often) -> Path. |
| s:intro, Null models | Shorten it to the C(u) criterion in one line and point to s:endless. The PRW history (Fürth, Taylor, Goldstein, Kac) goes to s:endless Tools. |

**Discussion.** "What travels" is the right content, but it sits fourth, after three items that look back at the
paper. For each concept a reader should get the test to run on their own tracks. Currently it ends on "For the
model", a hand-off that serves the authors more than the reader. The plan wants the Discussion to end on the
transferable concepts and the model targets, so the targets can stay, as one short closing line.

| section | change |
|---|---|
| s:disc, order | What travels first, then Null models + Single exponents merged into one item, then Corridor, Limits, and the model targets as the last line. |
| s:disc, What travels | Open with the outcome-class item, because it is the most usable: "Before reading alpha* < 1/2 as confinement, split tracks by where they end and measure the way out: here the way out of returned flights keeps alpha* 0.87 at 2760 s." Then route and clock as a recipe ("compute alpha*_route on the chord path and alpha*_clock on arc length; the sum gives -ln alpha*"), then the medium frame ("subtract the medium's drift, estimated from the mover's own slow phases, before counting reversals"), then extrapolation. |
| s:disc, Method points | Move the >90 deg detector and the pooled-vs-chained warning to Methods. Keep "cut the time near the start" as one clause under route and clock. |

## 4. Body figures

There are 16 body figures plus t:order.

These carry the story, so keep them in the body:
- f:box1 (definitions)
- f:opening(a) (rho histogram)
- f:alpha (the phenomenon)
- f:half (homing carries the gap; way out stays high)
- f:split (route versus clock)
- f:wind (the air-frame result; panel c is the claim)
- f:regime (synthesis)
- f:endless with the f:endreg sketch (extrapolation)

These can leave the body:

| figure | change |
|---|---|
| f:routeclock | Redundant with Box 1, which already shows route, chords and clock. Merge it into Box 1 as one panel "(d) route run by the clock" and remove it from s:split. |
| f:detector | Merge it into Box 1, which already defines the turn-back. |
| f:map | Methods m:pops. PRX Life readers do not need the map of France to follow the argument. |
| f:opening (b),(c) | Split them off. These C(u) panels are cited only in s:turns and s:endless. Move them to SI s:pooled and keep panel (a) with the schematic. |
| f:rates | SI. Panel (a) repeats numbers already in the text, and panel c of f:wind carries the comparison that survives the air frame. Keep "rates by relief under the route" as a line. |
| f:memsplit | SI, with its result (52 % vs 32 %) as one sentence in s:turns. |
| f:back | SI s:comeback (see 2). |
| f:reach | SI s:range (see 2). |
| t:order | SI. It duplicates f:split(a). The text quotes the two cells it needs. |

That leaves 8 body figures, one per result section plus Box 1 and the data figure. This matches the rule "one
figure per result section".

## 5. Titles

Facts every title must survive (frozen macros):
- Returned flights reverse the terrain order of turn-backs: 6.22 / 3.68 / 2.69 per 100 km for lowland / low
  mountains / high mountains, against open 0.12 / 0.96 / 2.25.
- Returned flights also reverse the order of spread:
  - median D at 3 h is 7.0 / 12.7 / 18.2 km;
  - alpha* at 2760 s is 0.50 / 0.61 / 0.70;
  - 1 % / 2 % / 12 % reach 50 km.
- The returned route term at 1000 s is 0.299 / 0.179 / 0.131 (reversed), while the clock term stays at 0.04 to 0.05.
- Shares coming home are 8 / 27 / 43 % returned and 11 / 52 / 83 % fully or part way.
- At 2.6 h, all flights have alpha* 0.975 / 0.656 / 0.335 and open flights 0.981 / 0.930 / 0.843.

Judgement of the five in the file:
- **Current: "Soaring flights turn back more often and spread less over mountains than over lowland."** It fails on
  returned flights in both halves, not only in the turn-back half as the comment says. Returned mountain flights
  turn back less often and spread farther. It is also a flat list of two findings. Fix the comment line too.
- **C1: "Relief shows in the route of a soaring flight and barely in its clock."** It is true on every class: the
  clock terms are close everywhere and the route terms carry the contrast, reversed in returned flights. Its form,
  "in A and barely in B", is close to the banned contrast construction, and "shows in" is weak.
- **C2: "Soaring flights spread more slowly than diffusion only on their way home."** It is true on every class:
  open flights stay high, returned flights cross 1/2 at 46 to 92 min, and the way out keeps 0.87. A physicist will
  read it as nearly a tautology, and the relief is missing from it.
- **C3: "A landscape written in the route: soaring flights as intermittent walkers."** It is safe but vague: a
  metaphor with no finding in it.
- **C4: "Over mountains, soaring flights come home."** It is short and striking, but "come home" as a general verb
  overstates. Only 43 % of high-mountain flights return; another 39 % come back part way and land up to 0.8 of their
  farthest distance away.

My four:
- **P1. "The higher the relief, the more soaring flights come home"**: 8 -> 27 -> 43 % returned, 11 -> 52 -> 83 %
  fully or part way.
- **P2. "One clock, many routes: soaring flights over relief"**:
  - clock 7.1 to 7.4 glides/h and term 0.03 to 0.05 on every class;
  - route terms 0.02 to 0.30, with the order reversed for returned flights, so "many" holds on every class.
- **P3. "High-mountain soaring flights fall below diffusion on the way home"**:
  - all high-mountain flights 0.335 at 2.6 h;
  - returned crossing at 92 min;
  - way out 0.87;
  - open 0.84.
- **P4. "Over mountains, more soaring flights come home, and from farther away"**: returned 43 vs 8 %; median D at 3 h
  18.2 vs 7.0 km; 12 vs 1 % reach 50 km.

Ranking:
1. P1, "The higher the relief, the more soaring flights come home"
2. P2, "One clock, many routes: soaring flights over relief"
3. P3, "High-mountain soaring flights fall below diffusion on the way home"
4. P4, "Over mountains, more soaring flights come home, and from farther away"
5. C4, "Over mountains, soaring flights come home"
6. C1, "Relief shows in the route of a soaring flight and barely in its clock"
7. C2, "Soaring flights spread more slowly than diffusion only on their way home"
8. C3, "A landscape written in the route: soaring flights as intermittent walkers"
9. Current, "Soaring flights turn back more often and spread less over mountains than over lowland"

**Why P1 wins:**
- It names the finding that accounts for the headline number: the 2.6-h gap comes mostly from the share of flights
  that come home.
- That share rises monotonically and by large factors over the three reliefs.
- It holds on every class by construction, because it is a statement about class shares.
- It makes no claim about turn-back or spread order, which the returned flights reverse.
- It has no causal verb ("the higher ..., the more ..." states an association).
- It is ten words and turns a sports archive into a transport result, which is the PRX Life angle.

P2 is the more elegant title for concept (1), but it states a near-null (the clock) next to a vague plural. P3 is
the best one for physicists, but it narrows the paper to one terrain.

Section titles have the same calibration problem:

| section | change |
|---|---|
| \title | P1. Replace the comment block with the nine ranked candidates and their one-line facts. |
| s:pheno | "Relief orders persistence from the first minute" |
| s:home | "Flights that come home fall below diffusion on the way back" |
| s:split | "The clock keeps one pace; the relief sits in the route" |
| s:turns | "Through the air, open mountain routes turn back twice as often and their legs bend more" (the current title fails on returned flights, like the paper title) |
| s:asym | "Within a flight no class settles at diffusion" |
| s:endless | "Beyond the flight, the data leave the mountain regime open" |
| abstract, Relief and wind | Keep the sentence "Flights that come home show the reverse order of rates", and add "and they go farther before turning (median 18 vs 7 km at 3 h)", so the reversal is stated for spread as well. |

## Round 2 (after critic.md and skeptic.md)

This round changes my round-1 verdict in three places:
- **P1 is withdrawn.** The "come home" title can no longer lead.
- **Turn-back titles are back.** The reason I gave for excluding them is gone.
- **s:home stays where it is.** It no longer moves forward.

Point by point on the critic (concede, or keep with evidence):

| critic point | my answer |
|---|---|
| 1, homing is the pilots' task | **Concede for the title and the lead; keep a narrower claim.** (a) The share of returned flights (8 / 27 / 43 %) is measured, and it goes with relief. For a living mover, homing is behaviour, and behaviour is within PRX Life's scope. So it stays, as one descriptive line in the abstract, with the drivers named: closed-course scoring, retrieval, valleys. (b) The design cannot separate those drivers from relief. Skeptic 3 adds that the 2.6 h value is a long-flight cohort (63 % returned among the high-mountain flights that reach 9350 s, against 43 % overall). So homing cannot carry the title or the first result. **P1 is withdrawn.** |
| 2, the returned reverse order is mechanical | **Concede.** Skeptic 1 confirms it at matched length (40-80 km): 4.42 [3.56, 5.41] / 4.01 / 4.01, not distinguishable. Two follow-ups. (a) This removes my round-1 reason for excluding turn-back titles. (b) The critic's suggested sentence "terrain sets the scale of homing, not its shape" has a causal verb and the banned "A, not B" form. Write instead "at matched length the returned rates are not distinguishable". |
| 18, the current title can stand if point 2 holds | **Keep my objection, for the "spread less" half.** Returned high-mountain flights still go farther: median D at 3 h is 18.2 against 7.0 km, and 12 % against 1 % reach 50 km. That is exactly a length difference, so matching on length cannot rescue a claim about spread. The turn-back half survives point 2. The spread half does not. |
| 3, the contrast lives in the air frame | **Concede the frame, with one change of evidence.** Skeptic 4 shows the air rate of lowland flights may be inflated by a bias in wind speed, so air-frame alpha* and C(u) cannot yet carry the main contrast. A frame-free check exists, and the outline underuses it: over the ground on calm days, the high-mountain/lowland ratio of open turn-back rates is 2.7 [1.6, 5.2]. It overlaps the air ratio 1.96 [1.47, 2.79] and needs no wind estimate. Lead with both. Over the ground the high-mountain rate exceeds the lowland one in every wind class, so "more often in any wind" holds without the wind estimate. |
| 7, the concepts are not new | **Partly concede.** Cite subordination and CTRW (Fogedby 1994; Bochner) and movement in flows. Keep route and clock as one short body section, stated on open flights as point 10 asks. At 9350 s the route term is 0.014 / 0.063 / 0.154 and the clock term is 0.004 / 0.007 / 0.009: the route term spans elevenfold across terrains while the clock term stays below 0.01. That is a measured result, not only a method. |
| 8, crests should be the title | **Not yet.** (a) The evidence is two lags whose bands overlap (C at 3 and 10 km). Crest-path C depends on path rules that can be tuned (135° split, ≥2 km). Skeptic 7 shows the null moves routes to random places, so "follows crests" is not separated from "flown where crests are dense". (b) "Inherit" claims that one is derived from the other, which the design cannot support. I agree to promote crests to a body result if a location-preserving null and a full-u comparison with path-rule sensitivity hold. Then it can become the title (T3 below). |
| 15, s:endless goes to SI | **Concede.** I reverse my round-1 advice to keep it in the body. Skeptic 5 adds that the lowland hypothesis uses the ground lambda (837 km) where the air spacing is about 60 km. Concept (4) survives as one Discussion line. |
| 16, the 60 s order | **Concede.** Skeptic 8 adds the logger-mix question. Drop it from the abstract. |
| 17, "natural experiment" | **Partly concede.** It is a causal-inference term, but Matteo likes the phrase (v6 note 6). Write "a natural laboratory". It keeps the image and drops the as-if-random claim. |
| 18, candidates 1 and 4 | **Concede both.** Candidate 1: "clock" is undefined for a title reader, and climb shares (38 / 34 / 27 %) differ. The same objection removes my P2 ("One clock, many routes"). Candidate 4: "come home" includes between flights. |

**Message I would accept for PRX Life.** Over mountains, soaring routes that do not return turn back more often:
- about twice the lowland rate on calm days over the ground, which needs no wind estimate;
- about twice through the air, which does;
- more often in every wind class over the ground.

The glide pace stays the same, and the route term carries the open-flight contrast. More flights also end near
take-off (8 → 27 → 43 %), and that share, not the open routes, pulls the pooled long-time spread below diffusion.
Crest following is the candidate third result, pending its tests.

**Order of the body.** Use pheno → split (open flights) → turns (calm/air ratio, crests, same pilots as one
bullet) → home (descriptive, rates at matched length, way out) → regimes. The endless flight goes to SI.

**Titles (at most 3):**
1. **"Over mountains, soaring flights turn back more often, in any wind."**
   - Open flights: higher in every wind class, over the ground and in the air.
   - All flights: 0.44 / 2.71 / 3.10 per 100 km.
   - Returned flights at matched length: not distinguishable, so nothing reverses it.
   - It does not depend on the wind estimate, the homing share or the long-flight cohort, and it has no causal verb.
   - One check is still needed: the rates at a 150° threshold (critic 5, skeptic 6), so that corners of scored
     triangles are not counted as terrain.
2. **"Over mountains, more soaring flights turn back, and more of them come home."**
   - True on every class as a population statement.
   - Its second half reads as pilot choice, and the two halves overlap, since coming home requires a turn-back.
3. **"Over high mountains, soaring routes run along the crests"** (conditional): it goes first if the
   location-preserving null and the full-u test hold, because it is the only direct link from landscape to transport.
   Without them it is not a title.

**Why 1 wins now:** of the three, it is the only one that holds on every class, every wind class and both frames
with the evidence already frozen.
