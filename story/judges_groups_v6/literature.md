# Literature check for groups v2 (2026-12-11)

Method: generic web searches; bibliographic fields (authors, title, journal, volume, pages/article number, year, DOI)
checked against the Crossref record of each DOI. "What it shows" lines come from abstracts and secondary pages (full
texts were not read), so details beyond the abstract are marked UNVERIFIED.

## 1. The four papers in the plan

1. Nagy M, Ákos Z, Biro D, Vicsek T (2010). Hierarchical group dynamics in pigeon flocks. *Nature* 464(7290): 890-893.
   doi:10.1038/nature08891. VERIFIED.
   - GPS-tracked homing pigeon flocks (up to 10 birds); the delayed directional correlation between pairs gives a
     leader-follower network, a bird's rank in it relates to its position in the flock, and the hierarchy changes
     with time and context.
2. Flack A, Nagy M, Fiedler W, Couzin ID, Wikelski M (2018). From local collective behavior to global migratory
   patterns in white storks. *Science* 360(6391): 911-914. doi:10.1126/science.aap7781. VERIFIED.
   - 27 juvenile storks tracked with GPS and accelerometers; leaders find thermals, flap less and fly farther, followers
     flap more between thermals; early-migration flight traits predict wintering area. (Flapping and prediction details
     from abstract and press only; UNVERIFIED in full text.)
3. Williams HJ, King AJ, Duriez O, Börger L, Shepard ELC (2018). Social eavesdropping allows for a more risky gliding
   strategy by thermal-soaring birds. *Journal of the Royal Society Interface* 15(148): 20180578.
   doi:10.1098/rsif.2018.0578. VERIFIED (note: first author Williams; the plan's "Williams et al. 2018" is right).
   - Staggered-release field experiment with five captive vultures (two groups, 5 min apart): birds with a view of
     others' thermals entered glides at higher airspeed (17.0 vs 15.8 m/s), as expected if they use social information.
4. Nagy M, Couzin ID, Fiedler W, Wikelski M, Flack A (2018). Synchronization, coordination and collective sensing during
   thermalling flight of freely migrating white storks. *Phil. Trans. R. Soc. B* 373(1746): 20170011.
   doi:10.1098/rstb.2017.0011. VERIFIED.
   - Storks in a thermal form subgroups that move in step and coordinate reversals of circling direction; the flock
     motion can be used to map airflow in the thermal.

## 2. Further key works (all bibliographic fields verified in Crossref unless marked)

(a) Social information or local enhancement in finding thermals
- Sassi Y, Nouzières B, Scacco M, Tremblay Y, Duriez O, Robira B (2024). The use of social information in vulture flight
  decisions. *Proc. R. Soc. B* 291(2018): 20231729. doi:10.1098/rspb.2023.1729. VERIFIED.
  Eight captive griffon-type vultures in free flight use the sight of other vultures in thermals to choose the next
  thermal, more so in poor conditions; lower-ranked birds use it less.
- Ákos Z, Nagy M, Vicsek T (2008). Comparing bird and human soaring strategies. *PNAS* 105(11): 4139-4143.
  doi:10.1073/pnas.0707711105. VERIFIED. Falcon, stork and paraglider/hang glider GPS tracks (competitions) compared with
  MacCready theory; notes that pilots watch birds to find thermals (an observation, not a test).
- Wirz M, Strohrmann T, Patscheider P, Hilti P, Gahr M, Hess F (2011). Real-time detection and recommendation of thermal
  spots by sensing collective behaviors in paragliding. In: *Proc. 1st Int. Symp. From Digital Footprints to Social and
  Community Intelligence*, pp. 7-12. doi:10.1145/2030066.2030070. Crossref record verified; content one line only from
  the title and a search snippet (pilots' circling marks thermals); UNVERIFIED beyond that. A system paper, no benefit
  estimate.

(b) Leader-follower inference from tracks and its pitfalls
- Strandburg-Peshkin A, Papageorgiou D, Crofoot MC, Farine DR (2018). Inferring influence and leadership in moving
  animal groups. *Phil. Trans. R. Soc. B* 373(1746): 20170006. doi:10.1098/rstb.2017.0006. VERIFIED.
  Separates influence (a behaviour change caused in others) from leadership (consistent influence); reviews the tools
  (delayed correlation, transfer entropy, others) and their limits, among them that a delayed correlation is not
  causal influence.
- Pilkiewicz KR, Lemasson BH, Rowland MA, Hein A, Sun J, Berdahl A, Mayo ML, Moehlis J, Porfiri M, Fernández-Juricic E,
  Garnier S, Bollt EM, Carlson JM, Tarampi MR, Macuga KL, Rossi L, Shen C-C (2020). Decoding collective communications
  using information theory tools. *J. R. Soc. Interface* 17(164): 20190563. doi:10.1098/rsif.2019.0563. VERIFIED
  (bibliography); the one-line summary (benefits and pitfalls of mutual information, transfer entropy, causation entropy
  on ecological examples) is from the abstract/search snippet. Specific pitfalls UNVERIFIED in full text.
- Biro D, Sumpter DJT, Meade J, Guilford T (2006). From compromise to leadership in pigeon homing. *Current Biology* 16:
  2123-2128. doi:10.1016/j.cub.2006.08.087. VERIFIED. Pairs of homing pigeons: similar preferences are blended,
  large disagreement gives leadership; a same-pair design.

(c) Causal effects of grouping from tracks; look-ahead (immortal-time) bias
- Delgado MM, Penteriani V, Morales JM, Gurarie E, Ovaskainen O (2014). A statistical framework for inferring the
  influence of conspecifics on movement behaviour. *Methods Ecol. Evol.* 5: 183-189. doi:10.1111/2041-210x.12154.
  VERIFIED (bibliography); content one line from title and snippet: a model-based test of conspecific influence on
  movement from simultaneous tracks. Details UNVERIFIED.
- Fronville P, Blaum N, Jeltsch F, Kramer-Schadt S, Radchuk V (2025). Considering landscape heterogeneity improves the
  inference of inter-individual interactions from movement data. *Movement Ecology* 13: 41.
  doi:10.1186/s40462-025-00567-0. VERIFIED (bibliography). Simulations: ignoring the shared environment makes interactions
  appear spuriously (place confounds company).
- Gahm K, Nguyen H, Acácio M, Anglister N, Vaadia G, Spiegel O (2024). A wrap-around movement path randomization method to
  distinguish social and spatial drivers of animal interactions. *Phil. Trans. R. Soc. B* 379: 20220531.
  doi:10.1098/rstb.2022.0531. VERIFIED (bibliography; first author is Gahm in the journal record, Nguyen first in the
  preprint). Null model that keeps spatial use and gives fewer false positives for social attraction.
- Kawam B, Ostner J, McElreath R, Schülke O, Redhead D (2025). A causal framework for the drivers of animal social network
  structure. *PLOS Comput. Biol.* 21(9): e1013370. doi:10.1371/journal.pcbi.1013370. VERIFIED. Treats noise, sampling bias and
  confounding in animal social data as causal inference with graphs and simulation. (Networks, not tracks.)
- Immortal-time bias, from epidemiology; no animal-movement or sports-tracking source found (see note):
  Suissa S (2008). Immortal time bias in pharmacoepidemiology. *Am. J. Epidemiol.* 167(4): 492-499. doi:10.1093/aje/kwm324.
  VERIFIED. Lévesque LE, Hanley JA, Kezouh A, Suissa S (2010). Problem of immortal time bias in cohort studies: example
  using statins for preventing progression of diabetes. *BMJ* 340: b5087. doi:10.1136/bmj.b5087. VERIFIED. A group or
  exposure defined by how long it lasts hands the exposed arm guaranteed event-free time; the analogue of the v1 label that
  used tau* and windows inside the group. Look-ahead bias (finance/ML) is the same idea; no animal-tracking paper found.
  UNVERIFIED that none exists: only a few searches.

Also useful, verified in Crossref: Pettit B, Ákos Z, Vicsek T, Biro D (2015). Speed determines leadership and leadership
determines learning during pigeon flocking. *Curr. Biol.* 25: 3132-3137. doi:10.1016/j.cub.2015.10.044 (leader and follower
differ in outcome within the same flock; content from snippet).

## 3. Novelty (searches, not an exhaustive review)

- (i) Follower-minus-leader within the same pair as a design that cancels place and weather: not found as a stated
  design in soaring. Closest: Flack et al. 2018 (leaders vs followers of the same stork flock differ in flapping, so the
  contrast is within place and time, but it is a descriptive comparison, not framed as the cancelling contrast and
  not on a past-only label) and Pettit et al. 2015 / Biro et al. 2006 (same-pair leader vs follower outcomes in
  controlled homing pigeons).
- (ii) Occupied vs empty arrivals at the same thermal on the same day: not found. Closest: Williams et al. 2018 and Sassi et
  al. 2024 (informed vs uninformed vultures; staggered release, captive, small n, experiment not natural contrast) and
  Wirz et al. 2011 (paragliders' circling marks thermal spots, no benefit estimate). No GPS study of human pilots
  measured a benefit of company that I could find.
- Verdict: both contrasts look new for soaring tracks, with a past-only label and a place-and-day control as the
  distinguishing element. Caveat: absence in a handful of searches; Google Scholar and a forward-citation check of
  Flack 2018 and Williams 2018 are still needed before claiming "first". A preprint (arXiv 2601.01293, large
  paraglider/hang glider/sailplane track set, 2026) was seen only as a snippet and not read; check it for overlap
  (UNVERIFIED).
