# What to say on each slide

Speaker notes for the main line of `choice_sketch_slides.pdf` (slides 1-17; technical slides follow).
About 15 minutes. Every number is on the slide or in `story/choice/choice_numbers.tex` (frozen run `analyses/groups/choice/out/frozen_v2/`).

**1. Title**
The message: company helps only with lift the glider would never find alone, and only if alone it lands short of the goal.

**2. A glider sees another climb: does that always help?**
Three cartoons. Open sky with few thermals: company shows a thermal I would not have found, and I still have far to go (missed alone ✓, lands short ✓). Narrow valley: one way only, so I fly past every thermal anyway. What company shows I would find alone (missed alone ×). Thermals everywhere: I always find one myself and I arrive anyway (both ×). The rest of the talk tests this with a toy simulation.

**3. What is known, what is new**
Known, about where a group pays: in social foraging, copying others pays where searching alone is costly, i.e. with sparse, patchy resources. With resources everywhere there is little to gain. So the thermal-density axis is known ground. New here: how the gain from company grows or shrinks with constraints on motion (walls, a street the glider already knows). If the constraint forces my path past the same lift company would show, company adds little. We cross the two axes and see how they interact: that is the map of slide 9. Our search on constraints was quick, not systematic: say "we did not find it".

**4. The model: a glider glides, climbs, lands**
Side view. The glider flies at airspeed V and sinks at rate s, so it loses height at a fixed slope s/V. In a thermal it climbs back to a maximum height. At zero height it lands, and the flight ends there. A full glide from the top, ℓ = h_max V/s, covers 10 own-sight radii r. The aim is to get as far as possible along a strip toward a goal at distance L = 60 r.

**5. What it sees: alone or in company**
Top view. Alone, the glider sees thermals within a small radius r (blue). In company it also learns of a thermal when another glider is climbing in it, within a larger radius R = 6 r (orange). The rule is one line: fly to the thermal you can still reach that gives the most forward progress per height spent (mark 2, the bold arrow). In the drawing this target is the thermal where a companion is climbing (mark 1): the glider knows it only through company, and it lies more straight ahead than the thermal in its own sight (thin arrow); without wind progress per height is (V/s)·cos of the angle to the goal direction, so the most straight-ahead thermal wins, whatever its distance. Alone it would have gone to the near one. If you know of none, glide straight downwind (mark 3). Company changes only what the glider knows. The rule stays the same.

**6. Same thermals, flown twice**
Eight gliders start one after the other on the same field. We fly the field twice, with company switched off and on, keeping the same thermals and starts. Here: blue (solo) misses the thermals and lands at x ≈ 15. Orange (company) sees others climb, goes there, and reaches the goal, four times farther. This glider is a chosen, striking example. Over all gliders only 35% land somewhere else with company, and many of those move little. The gain Δ is the mean log of the final distance, company minus solo, over all gliders and hundreds of fields. Δ = 0.1 means the typical (geometric-mean) glider gets about 10% farther. It is much smaller than the example because it is an average over everyone.

**7. Five questions to test the idea**
The path of the talk. Each question removes one ingredient or adds one feature of real terrain: walls, thermal density, wind, thermal streets, and finally what sets the gain. The strip at the bottom of each slide shows where we are.

**8. Q1 · Narrow corridor: nothing is missed alone**
The x-axis is the corridor width W, in units of own sight r. When the corridor is no wider than what the glider sees itself, the walls lead the solo glider past the same thermals company would show. Company changes the route of half the gliders, but no landing: the gain is zero. This is the new point: the constraint makes the social information redundant. Above about 8 r the gain flattens at 0.10. Caveat: at W ≤ r the zero is partly built in, because the glider already sees across the corridor.

**9. Q2 · The gain peaks at medium thermal density**
Map over corridor width (vertical) and thermal spacing (horizontal). Bright means a large gain. Left, dense thermals: the solo glider already arrives, so there is no shortfall to close (company only makes it a few % faster). Right, rare thermals: companions are seldom climbing within sight, so company shows little. The gain is largest in between, around one thermal within own sight. The bottom rows are the narrow corridors of the previous slide, zero everywhere. Careful with the brightest cell (W = 16 r, λ = 4 r, 0.19): it is not a peak at a finite width. W = 8, 16 and 40 r differ by about one standard error (0.188, 0.191, 0.168 ± 0.015). The wide sweep at λ = 2.5 r stays flat up to W = 128 r. Why flat: a solo glider drifts sideways only about 0.6 r by x = 20 r, and companions are seen only within R = 6 r, so walls beyond a few r are never reached nor seen. A field with walls at ±8 r behaves like an open field.

**10. Q3 · Wind lowers the gain only by making the flight easier**
Question: does wind turn the flight into a one-dimensional corridor, and so kill the gain? The wind blows toward the goal. Open points, same thermals at every wind: the drift pushes solo gliders home (40% arrive without wind, 93% at u = 0.8 V), so there is little left to gain and Δ falls from 0.09 to 0.005. That fall is about difficulty, not about choice. To separate the two, the filled points thin the thermals at each wind until again 40% of solo gliders arrive. Then Δ stays at about 0.1 at every wind (0.107 at u = 0, 0.105 at 0.8 V). So wind does not remove the sideways choice: the glider can still pick a thermal to the side, and company helps as much as before.

**11. Q4 · Unknown thermal streets: company finds the street**
Thermals lined up in rows along the wind (thermal streets, a known atmospheric pattern). Alone, the glider glides downwind between two rows, sees nothing, and lands. In company it sees someone climbing on a street, joins it, and then flies along the street to the goal.

**12. Q4 · The sharper the unknown streets, the larger the gain**
The x-axis is the street blur σ/S: how far thermals scatter sideways from their row, divided by the row spacing. The small panels on top show what each blur looks like. At zero blur the streets are perfect lines; at large blur they become random thermals. The three curves are three spacings S between neighbouring streets: 3, 6 and 12 own-sight radii. The grey band is random thermals. Sharp streets 6 r apart give Δ = 0.60, about six times random thermals (0.10); as the blur grows every curve falls back to the random value. Why 6 r gives the most: at S = 3 r a glider between two rows is at most 1.5 r from one and often finds it alone (52% of solo gliders arrive, against 34% at 6 r), so less is missed alone. At S = 12 r solo gliders fall shorter (17% arrive), yet the gain is smaller (0.27): a street can be 6 r to the side, at the edge of social sight, so companions climbing on it are rarely in sight. This last reason is our reading of the numbers, not a separate test.

**13. Q4 · A known street leaves nothing to learn**
Same solo difficulty in all three cases. Orange: streets unknown (as before). Teal squares: the glider starts on a street. Open diamonds: it sees the streets as cloud rows and steers to the nearest. When the street is known the gain drops to almost zero (≤ 0.03): company has nothing new to show. Right panel: with streets close together (3 r) the glider must choose between rows again, and some gain returns.

**14. Q5 · Company needs the glider ahead in sight**
The x-axis is social sight R. Up to about 2 r there is no gain at all. It switches on when R reaches the glider just ahead, which starts about 3 r earlier. Company helps through the glider ahead: it has just found the thermal you would need.

**15. Q5 · What sets the gain**
Two questions. Does company show lift the glider would miss alone? Does the solo glider land short of the goal? Only when both answers are yes (random thermals, unknown streets) does company add distance: Δ from 0.10 to 0.60. Walls, a known street or rare thermals: nothing missed alone, Δ ≈ 0. Dense thermals: the solo glider arrives anyway, Δ ≈ 0; in a wide sky company still makes it a few % faster.

**16. What we take home**
The five answers in one view. Where there is no distance to gain (dense thermals), company still makes gliders a few % faster (technical slide).

**17. Limits and next**
A sketch: one decision rule, one metric, no competition for lift. General hypothesis: a searcher that copies others gains only what it would miss alone, and only if alone it falls short. Next: test both factors in the flight data, and compare with the condor study of Gatti et al. 2025.
