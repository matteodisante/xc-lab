# References check (2026-12-10)

Scope: all `\bibitem` in paper_motion_{full,outline,prose}, paper_groups_outline, paper_model_{outline,minimal}.tex. 60 distinct keys.
Method: bibliographic data checked against Crossref (and the arXiv and APS pages for 2025-26 items); citing sentences read against abstracts. No .tex edited.
Counts: OK 54 (3 with caveats), FIX 2 (+1 DOI addition inside a MISUSED key), MISUSED 3, NOT FOUND 0, N/A 1 (`motion`, in preparation).

## Cross-file notes

- Same work, different keys in paper_model_outline: `goldstein` = goldstein1951, `kac` = kac1974, `vilpellet` = vilpellet2026, `romanczuk` (also in model_minimal). Harmonise the keys if the bibliographies are ever merged.
- Text differs between files only for: `cfd` (groups_outline lacks the 2023-24 rules URL), `motion` (two different placeholders), `romanczuk` (model_minimal is incomplete, see FIX). All other differences are whitespace or `~` spacing.

## Per key

Format: key | status | DOI | note

- anderson1983 | OK | 10.1200/JCO.1983.1.11.710 | landmark analysis, used as early form of aligned time zero: supported
- bechinger2016 | OK | 10.1103/RevModPhys.88.045006 |
- benichou2011 | OK | 10.1103/RevModPhys.83.81 | pp. 81-129
- bochner1949 | OK | 10.1073/pnas.35.7.368 | pp. 368-370
- bohrer2012 | OK | 10.1111/j.1461-0248.2011.01713.x | online 2011, volume 15 is 2012: fine
- bovet1988 | OK | 10.1016/S0022-5193(88)80038-9 |
- cameron2011 | OK | 10.1198/jbes.2010.07136 | two-way clustered variance: supported
- castiglione1999 | OK | 10.1016/S0167-2789(99)00031-7 | weak vs strong anomalous diffusion (linear vs piecewise-linear zeta(q)): supported
- cfd | OK, URL not machine-checkable | none | parapente.ffvl.fr/cfd returned HTTP 403 to the fetch tool and search did not index it; the rules PDF URL (web.archive.org) was not opened. Check by hand.
- chapman2011 | OK | 10.1016/j.cub.2011.08.014 |
- codling2008 | OK | 10.1098/rsif.2008.0014 |
- cox1962 | OK, book not confirmed online | none | Methuen 1962 monograph; the search tool returned nothing on it, kept from knowledge. Low risk.
- dikau1991 | OK | 10.3133/ofr91634 | USGS OFR 91-634
- edwards2007 | OK | 10.1038/nature06199 | author list complete and correct
- fleming2014 | OK | 10.1086/675504 | pp. E154-E167
- fogedby1994 | OK | 10.1103/PhysRevE.50.1657 |
- furth1920 | OK | 10.1007/BF01328731 | full title adds "Mit Anwendungen auf die Bewegung lebender Infusorien"; short form acceptable
- godreche2001 | OK | 10.1023/A:1010364003250 |
- goldstein1951 | OK | 10.1093/qjmam/4.2.129 |
- gooley1999 | OK | 10.1002/(SICI)1097-0258(19990330)18:6<695::AID-SIM60>3.0.CO;2-O | competing risks: KM overestimates: supported
- hammond1964 | OK | 10.1111/j.1467-8306.1964.tb00470.x |
- harel2016 | OK | 10.1038/srep27865 |
- hedenstrom1993 | OK | 10.1098/rstb.1993.0164 |
- hernan2004 | OK | 10.1097/01.ede.0000135174.63482.43 | conditioning on a post-outcome class as selection bias: supported (slightly loose: "survivorship" is not the paper's word)
- hernan2016 | OK | 10.1016/j.jclinepi.2016.04.014 |
- hernandez2026 | OK | arXiv:2608.00241 (v1 31 Jul 2026, v2 7 Sep 2026; no journal yet) | authors C. Hernandez-Aguayo, M. Cristelli, M. Benzaquen correct; the four terrain classes (plains, hills, low and high mountains by elevation) match the sentence "elevation classes that carry the same names as ours"
- humphries2010 | OK | 10.1038/nature09116 | "et al." fine (17 authors)
- ignbdalti | OK, URL not verified | none | BD ALTI 2.0, 25 m exists (IGN docs). The cartes.gouv.fr dataset URL could not be opened by the tool; check by hand.
- kac1974 | OK | 10.1216/RMJ-1974-4-3-497 |
- kaplan1958 | OK | 10.1080/01621459.1958.10501452 | pp. 457-481
- kapos2000 | OK | 10.1079/9780851994468.0004 | chapter exists: Crossref gives the title, the five authors, the report "Forests in sustainable mountain development: a state of knowledge report for 2000", pp. 4-19, DOI as in the bibitem. Editors Price and Butt, IUFRO Research Series 5, CABI: confirmed by a secondary bibliography (which prints pp. 4-9; Crossref and the DOI say 4-19, keep 4-19). The use (height, slope, local-range classes of the UNEP-WCMC mountain definition) is the content of this chapter.
- kareiva1983 | OK | 10.1007/BF00379695 |
- metzler2000 | OK | 10.1016/S0370-1573(00)00070-3 |
- motion | N/A | none | in preparation; placeholder text differs between groups_outline and model_outline
- nathan2008 | MISUSED (weak) | 10.1073/pnas.0800375105 | sentence: "Track statistics mix the two effects (landscape effect on stops and turns), and animal studies rarely have enough tracks per landscape to separate them [nathan2008]" (motion_full l.92-93, motion_outline Hook). The paper is a conceptual framework (internal state, motion, navigation, external factors); it does not support that statistics mix these two effects or that tracks are too few per landscape. Keep the citation for "movement depends on external factors and internal state", or drop it from this sentence.
- owen2007 | MISUSED | 10.1214/07-AOAS122 | sentence: "A three-factor pigeonhole bootstrap [owen2007] over pilots, calendar days and take-off sites" (motion_full Method m:boot, outline, prose). Owen 2007 treats two crossed factors (rows, columns). Three or more factors: A. B. Owen and D. Eckles, Bootstrapping data arrays of arbitrary order, Ann. Appl. Stat. \textbf{6}, 895 (2012), doi:10.1214/12-AOAS547. Add it and cite both.
- rabiner1989 | OK | 10.1109/5.18626 | pp. 257-286
- reddy2016 | OK | 10.1073/pnas.1606075113 | E4877-E4884
- reddy2018 | OK | 10.1038/s41586-018-0533-0 |
- redner2001 | OK, book | none |
- romanczuk (model_outline) | OK | 10.1140/epjst/e2012-01529-y | pp. 1-162
- romanczuk (model_minimal) | FIX | 10.1140/epjst/e2012-01529-y | incomplete (no title, no "and"). Use: `P.~Romanczuk, M.~B\"ar, W.~Ebeling, B.~Lindner, and L.~Schimansky-Geier, Active Brownian particles, Eur.\ Phys.\ J.\ Spec.\ Top.\ \textbf{202}, 1 (2012).` The use (ABP: own speed, heading diffuses) is supported.
- safi2013 | OK | 10.1186/2051-3933-1-4 | 15 authors listed correctly
- scacco2019 | OK | 10.1098/rsos.181440 |
- scherler2020 | OK | 10.5194/esurf-8-245-2020 | pp. 245-259
- stull1988 | OK, book | none | Kluwer, Dordrecht 1988 (now Springer)
- suissa2008 | OK | 10.1093/aje/kwm324 | AJE 167:492-499, correct (not the 2007 PDS paper of similar title)
- taylor1922 | OK | 10.1112/plms/s2-20.1.196 |
- treep2016 | OK | 10.1175/BAMS-D-14-00234.1 |
- turchin1998 | OK, book | none | subtitle "Measuring and Modelling Population Redistribution in Animals and Plants" omitted, acceptable
- vilk2022 | OK | 10.1103/PhysRevResearch.4.033055 | "et al." (13 authors); decomposition into correlations, heavy tails, non-stationarity: supported
- vilk2025 | OK | 10.1103/yqpg-tn5y | PRX Life 3, 033020, published 9 Sep 2025; data are barn owls (the sentence says "free-ranging birds": fine)
- vilpellet / vilpellet2026 | FIX (DOI) and MISUSED (one use) | 10.1098/rsif.2026.0227 | exists. Published J. R. Soc. Interface \textbf{23}, 20260227 (7 Oct 2026); arXiv:2601.01293. Authors, title, journal, volume, article number in the bibitems are right; add `doi:10.1098/rsif.2026.0227`; keep the arXiv number in motion_full/groups_outline, add it to model_outline.
  - MISUSED use: motion_full l.540-541, "The clock has no Lévy tail, as Vilpellet et al. found for the transition times". In that paper (arXiv text) the transition-time survival function is "noticeably more heavy-tailed for sailplanes than for paragliders and hang gliders", the sailplane tail is read as mu < 3, and a Lévy walk with heavy transition times is the first mechanism they discuss for H = 0.88. They do not report an absence of a heavy tail. Rewrite as: for paragliders the transition times are thinner-tailed than for sailplanes in Vilpellet et al., and our clock test (1/tau fade) is what supports a light-tailed clock. Other uses (HMM segmentation, one exponent H = 0.88 for all aircraft, exponent read as effective from a mixture of phases, terrain left open) are supported.
- viswanathan1999 | OK | 10.1038/44831 |
- weinzierl2016 | OK | 10.1002/ece3.2585 |
- weiss2002 | OK | 10.1016/S0378-4371(02)00805-1 |
- whiteman2000 | OK, book | none | slope and valley winds as organising thermals: general textbook support, the sentence marks it as untested
- zaburdaev2015 | OK | 10.1103/RevModPhys.87.483 |

Uses read and found supported without comment: benichou2011, bechinger2016, hedenstrom1993, bohrer2012, scacco2019 (hook sentences); harel2016, weinzierl2016, treep2016, reddy2016, reddy2018 (soaring birds and learning agents); chapman2011, safi2013, treep2016 (air frame); bochner1949, fogedby1994, cox1962 (subordination, renewal clock); metzler2000, godreche2001 (infinite-mean clock, Mittag-Leffler); furth1920, goldstein1951, kac1974, weiss2002, kareiva1983, bovet1988, turchin1998, codling2008 (persistent and correlated random walks); viswanathan1999, edwards2007, humphries2010 (Lévy walk debate); fleming2014 (homing); gooley1999, kaplan1958, redner2001; hammond1964, dikau1991, kapos2000, scherler2020; suissa2008, hernan2016, anderson1983.

## Scope answers

(a) PRX Life, human-generated movement/behaviour data: in scope on the topic list ("Epidemiology and human behavior"; "Mechanics, movement, decision making, and the physics of behavior"; "Collective animal behavior, social interactions and emergent phenomena"; data-intensive studies welcome), but no human-mobility paper was found in search. Closest example: Vilk et al., Strong anomalous diffusion for free-ranging birds, PRX Life 3, 033020 (2025), a movement-data paper. https://journals.aps.org/prxlife/about , https://journals.aps.org/prxlife/abstract/10.1103/yqpg-tn5y
(b) Methods in Ecology and Evolution: a bias diagnosis plus bounds for group effects in tracking data fits "new methods, broadly defined (analytical, practical, conceptual)"; MEE publishes this kind of work (Farine and Carter 2021 on permutation tests for biased animal networks; He et al. 2023 on sampling coverage and group-behaviour measures from GPS data). Risk: the editor states that applying existing methods to a dataset is out of scope, so the paper must be framed as the diagnostic and the bound, not the paragliding result. https://britishecologicalsociety.org/publications/journals/methods-in-ecology-and-evolution , https://harvardforest.fas.harvard.edu/sites/default/files/ellison-pubs/2021/Ellison-2023-MEE%20editorial.pdf
(c) Physical Review Research: in scope; the page welcomes the full range of topics of interest to physicists, interdisciplinary areas and methodological advances, and PRR already published Vilk et al. 2022 on anomalous diffusion in storks (a data-fitted stochastic-motion paper). The stated criterion is a significant contribution, so the model must say what it explains beyond a fit. https://journals.aps.org/prresearch/about , https://journals.aps.org/prresearch/abstract/10.1103/PhysRevResearch.4.033055
