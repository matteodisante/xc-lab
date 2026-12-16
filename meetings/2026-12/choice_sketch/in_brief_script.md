# In brief: what to say on each slide

Speaker notes for slides 1-13 of `choice_sketch_slides.pdf` (the hook and the "In brief" block).
About 10 minutes. Every number is on the slide or in `story/choice/choice_numbers.tex` (frozen run `analyses/groups/choice/out/frozen_v2/`).

**1. Title**
The message: company helps only with lift the glider would never find alone, and only if alone it lands short of the goal.

**2. A glider sees another climb: does that always help?**
Three cartoons. Open sky with few thermals: company shows a thermal I would not have found, and I still have far to go (missed alone ✓, lands short ✓). Narrow valley: one way only, so I fly past every thermal anyway. What company shows I would find alone (missed alone ×). Thermals everywhere: I always find one myself and I arrive anyway (both ×). The rest of the talk tests this with a toy simulation.

**3. What is known, what is new**
Known, about where a group pays: in social foraging, copying others pays where searching alone is costly, i.e. with sparse, patchy resources. With resources everywhere there is little to gain. So the thermal-density axis is known ground. New here: how the gain from company grows or shrinks with constraints on motion (walls, a street the glider already knows). If the constraint forces my path past the same lift company would show, company adds little. We cross the two axes and see how they interact: that is the map of slide 8. Our search on constraints was quick, not systematic: say "we did not find it".

**4. The model: a glider glides, climbs, lands**
Side view. The glider flies at airspeed V and sinks at rate s, so it loses height at a fixed slope s/V. In a thermal it climbs back to a maximum height. At zero height it lands, and the flight ends there. A full glide from the top, ℓ = h_max V/s, covers 10 own-sight radii r. The aim is to get as far as possible along a strip toward a goal at distance L = 60 r.

**5. What it sees: alone or in company**
Top view. Alone, the glider sees thermals within a small radius r (blue). In company it also learns of a thermal when another glider is climbing in it, within a larger radius R = 6 r (orange). The rule is one line: fly to the thermal you can still reach that gives the most forward progress per height spent (mark 2, the bold arrow). In the drawing this target is the thermal where a companion is climbing (mark 1): the glider knows it only through company, and it lies more straight ahead than the thermal in its own sight (thin arrow); without wind progress per height is (V/s)·cos of the angle to the goal direction, so the most straight-ahead thermal wins, whatever its distance. Alone it would have gone to the near one. If you know of none, glide straight downwind (mark 3). Company changes only what the glider knows. The rule stays the same.

**6. Same thermals, flown twice**
Eight gliders start one after the other on the same field. We fly the field twice, with company switched off and on, keeping the same thermals and starts. Here: blue (solo) misses the thermals and lands at x ≈ 15. Orange (company) sees others climb, goes there, and reaches the goal, four times farther. This glider is a chosen, striking example. Over all gliders only 35% land somewhere else with company, and many of those move little. The gain Δ is the mean log of the final distance, company minus solo, over all gliders and hundreds of fields. Δ = 0.1 means the typical (geometric-mean) glider gets about 10% farther. It is much smaller than the example because it is an average over everyone.

**7. Narrow corridor: nothing is missed alone**
The x-axis is the corridor width W, in units of own sight r. When the corridor is no wider than what the glider sees itself, the walls lead the solo glider past the same thermals company would show. Company changes the route of half the gliders, but no landing: the gain is zero. This is the new point: the constraint makes the social information redundant. Above about 8 r the gain flattens at 0.10. Caveat: at W ≤ r the zero is partly built in, because the glider already sees across the corridor.

**8. The gain peaks at medium thermal density**
Map over corridor width (vertical) and thermal spacing (horizontal). Bright means a large gain. Left, dense thermals: the solo glider already arrives, so there is no shortfall to close (company only makes it a few % faster). Right, rare thermals: companions are seldom climbing within sight, so company shows little. The gain is largest in between, around one thermal within own sight. The bottom rows are the narrow corridors of the previous slide, zero everywhere. Careful with the brightest cell (W = 16 r, λ = 4 r, 0.19): it is not a peak at a finite width. W = 8, 16 and 40 r differ by about one standard error (0.188, 0.191, 0.168 ± 0.015). The wide sweep at λ = 2.5 r stays flat up to W = 128 r. Why flat: a solo glider drifts sideways only about 0.6 r by x = 20 r, and companions are seen only within R = 6 r, so walls beyond a few r are never reached nor seen. A field with walls at ±8 r behaves like an open field.

**9. At equal difficulty, wind keeps the gain**
One might think wind makes the flight one-dimensional, like a corridor. Open points use the same thermals: the gain falls, but only because the wind drift brings more solo gliders to the goal (the task gets easier). Filled points have thermals made sparser so that 40% of solo gliders still arrive. The gain then stays at about 0.1 at every wind. Wind moves the reachable area forward. Sideways choice is still there.

**10. Unknown thermal streets: company finds the street**
Thermals lined up in rows along the wind (thermal streets, a known atmospheric pattern). Alone, the glider glides downwind between two rows, sees nothing, and lands. In company it sees someone climbing on a street, joins it, and then flies along the street to the goal.

**11. A known street leaves nothing to learn**
Orange: unknown streets. The gain reaches 0.6, about six times that of random thermals, and falls as the streets get blurred. Blue and black: the same streets when the glider already knows them (it starts on one, or sees them as cloud rows). The gain is then almost zero. The information is no longer new. Right panel: with streets close together (3 r) the glider must choose again, and some gain returns.

**12. Company needs the glider ahead in sight**
The x-axis is social sight R. Up to about 2 r there is no gain at all. It switches on when R reaches the glider just ahead, which starts about 3 r earlier. Company helps through the glider ahead: it has just found the thermal you would need.

**13. What sets the gain**
Summary table. Columns: does company show lift the glider would miss over its whole solo flight? (No for walls, a known street, rare thermals where little is shown.) Rows: does the solo glider land short of the goal? (No with dense thermals: it arrives anyway; there company only makes it 3.8% faster.) Only the top-right box gains distance. General hypothesis: a searcher that copies others gains only what it would miss alone, and only if alone it falls short. Next: test both factors in the flight data.
