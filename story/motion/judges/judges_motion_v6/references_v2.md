# References check v2, motion paper (2026-12-10)

Files: story/paper_motion_full.tex (F, bibliography lines 1801-1884, 42 \bibitem) and story/paper_motion_outline.tex
(O, bibliography lines 667-750). Line numbers refer to HEAD (1297deb). Base of the diff: 1789b3b.

Sources used: Crossref REST API (metadata of kaplan1958, kapos2000 and its book ISBN 9780851994468 with all chapter
records, vilpellet2026 and its abstract, and the suggested items below); Semantic Scholar API (abstracts, PMC id of
Vilpellet); Europe PMC full text of the published Vilpellet paper (PMC13641945); arXiv abstract pages and PDFs
(2601.01293 v1, 2608.00241, 2411.04684, 2109.04309); Open Library (Cox 1962); FAO page y3549e05 and Platts et al.
2011 (Environ. Conserv., White Rose eprint) for the UNEP-WCMC mountain classes; IGN/cartes.gouv.fr (HTTP status
and redirect); web.archive.org (CFD rules PDF, HTTP 200). No personal data sent (generic User-Agent).

What changed in the bibliography since 1789b3b: vilpellet2026 (journal version added), cfd (rules and archive
link), ignbdalti (URL), and three new items: kaplan1958, cox1962, kapos2000. The outline replaced its three stub
items with the full bibliography, now identical to the full paper's. All fixes asked in references.md were applied,
except the optional full title of furth1920.

Counts: 1 wrong bibliographic item (kapos2000 pages), 1 item to update (ignbdalti URL redirects), 3 citation contexts
PARTLY or CANNOT CHECK, 2 missing credits to Vilpellet et al., 1 novelty sentence to weaken slightly, 1 method claim
that is known in movement ecology and needs a source.

## 1. New or changed \bibitem, and unapplied fixes

1. F:1876-1878, O:742-744 | kapos2000 | Written from memory, now checked. Authors, title, editors, publisher, year
   are right. Pages wrong: "p.~4" is the first page only; the chapter runs 4-19 (Crossref chapter record; the next
   chapter of the book starts at p. 19). Two secondary sources (FAO y3549e05, Platts et al. 2011) print "pp. 4-9",
   probably a copied typo. DOI and series missing. | `V. Kapos, J. Rhind, M. Edwards, M. F. Price, and C. Ravilious,
   Developing a map of the world's mountain forests, in \emph{Forests in Sustainable Mountain Development: A State of
   Knowledge Report for 2000}, IUFRO Research Series 5, edited by M. F. Price and N. Butt (CABI Publishing,
   Wallingford, 2000), pp.~4--19, doi:10.1079/9780851994468.0004.` | https://doi.org/10.1079/9780851994468.0004 ;
   https://api.crossref.org/works?filter=isbn:9780851994468
2. F:1866-1867, O:732-733 | ignbdalti | https://geoservices.ign.fr/bdalti now redirects (HTTP 200) to the generic
   cartes.gouv.fr dataset page; it still lands on BD ALTI, so not wrong. Optional: give the target URL. |
   `\url{https://cartes.gouv.fr/rechercher-une-donnee/dataset/IGNF_BD-ALTI}` | redirect checked with curl
3. F:1851-1852, O:717-718 | vilpellet2026 | Correct: J. R. Soc. Interface 23(243), article 20260227, published
   2026-10-07, authors Jeremie Vilpellet, Alexandre Darmon, Michael Benzaquen, title exact. | 10.1098/rsif.2026.0227
4. F:1870-1871, O:736-737 | kaplan1958 | Correct: E. L. Kaplan and P. Meier, JASA 53(282), 457-481 (June 1958). |
   10.1080/01621459.1958.10501452
5. F:1872, O:738 | cox1962 | Correct: D. R. Cox, Renewal Theory, Methuen, London, 1962 (also Wiley, New York). No
   DOI. | Open Library (ISBN 041220570X / 0416523803)
6. F:1855-1857, O:721-723 | cfd | Fix applied; the archived rules PDF answers HTTP 200. | web.archive.org link in the item
7. F:1823-1824 | furth1920 | Optional fix from references.md not applied (full title ends "Mit Anwendungen auf die
   Bewegung lebender Infusorien"). Acceptable as is. | 10.1007/BF01328731

All other items unchanged since references.md and verified there.

## 2. Bibliographic data

Only item 1.1 (kapos2000 pages, DOI) is wrong. Everything else matches Crossref / arXiv / Open Library field by field.

## 3. Citing sentences in the changed text

Verdicts other than SUPPORTED, most serious first.

1. F:769-771 (O:479) | vilpellet2026 (missing) | "Neither the durations of the clock nor the legs ... carry the heavy
   tail of a Lévy walk~\cite{zaburdaev2015}". Vilpellet et al. already excluded the Lévy-walk regime: "the
   superdiffusive Lévy-walk regime would require a tail exponent mu < 2, whereas the transition-time exponents
   estimated here are larger than 2"; they also fit climbing times by an exponential. The paper should give them
   credit. | add: "as Vilpellet et al. found for the transition times~\cite{vilpellet2026}" | Europe PMC PMC13641945,
   Sec. 6
2. F:779-781 (O:481) | vilpellet2026 | "A single exponent fitted to soaring flights as a whole averages these regimes
   over terrains and kinds of flight." Fair, but Vilpellet et al. themselves read H about 0.88 as an effective
   exponent: "a mixture of contributions from phases with different scaling properties naturally produces an effective
   power law with an exponent below 2". The sentence reads as a correction they did not need. | "Vilpellet et al. read
   their single exponent as an effective one, made by a mixture of phases~\cite{vilpellet2026}; here the mixture is
   also over terrains and kinds of flight, so a pooled exponent depends on where the flights were made." | same
3. F:1030-1031 (O:519-520) | metzler2000 | CANNOT CHECK. "S(t)/t^gamma tends to a Mittag-Leffler law, and the clock
   does not drop out". Metzler and Klafter treat CTRWs with infinite-mean waiting times and Mittag-Leffler relaxation,
   but the limit law of the renewal count (Mittag-Leffler distribution) is the Feller / Lamperti result; I could not
   confirm it is stated in the review (paywalled). | add Godrèche and Luck: `C. Godr\`eche and J. M. Luck, Statistics
   of the occupation time of renewal processes, J. Stat. Phys. \textbf{104}, 489 (2001).` | 10.1023/A:1010364003250
4. F:1237-1245 (O:540-542) | kapos2000 | PARTLY (primary chapter not open). The six classes as written (z >= 2500 m;
   1500-2500 m with slope >= 2 deg; 1000-1500 m with slope >= 5 deg or local range > 300 m; 300-1000 m with local
   range > 300 m; 1 km cells; local range within 7 km) match the class table in FAO y3549e05 and Platts et al. 2011
   (Fig. 1 table) and published summaries of the 7 km window. The filling of holes <= 25 km^2 is attributed by Platts
   et al. to Blyth et al. (2002), Mountain Watch (UNEP-WCMC), not to Kapos et al.; the "largest connected piece" and
   the department lists are the paper's own steps. Thresholds are ">" in FAO, ">=" in the paper (negligible). |
   "after the UNEP-WCMC definition~\cite{kapos2000}, with inner basins below 25 km^2 filled as in Mountain Watch"
   and add Blyth et al. 2002 (UNVERIFIED: full bibliographic data not retrieved; book by UNEP-WCMC, Cambridge) |
   https://www.fao.org/4/y3549e/y3549e05.htm ; https://eprints.whiterose.ac.uk/75211/
5. F:91-92 (O:85-86) | benichou2011 | PARTLY (minor). The review defines intermittent search (fast relocation, slow
   detection phases) and studies search times. "with phases of finite mean duration it spreads diffusively at long
   times" is standard renewal reasoning, not a statement of the review; the sentence after the semicolon carries no
   cite, so acceptable. | none needed | 10.1103/RevModPhys.83.81
6. F:782-783 | scacco2019, whiteman2000 | PARTLY. Scacco et al.: static landscape features *predict* uplift locations
   (a statistical model for storks), slightly weaker than "sit at places fixed by the ground". Whiteman (book, not
   opened) covers slope and valley winds; "organise them along a mountain corridor" is the paper's synthesis. |
   "Thermal sources are largely predicted by fixed features of the ground~\cite{scacco2019}" | 10.1098/rsos.181440
7. F:287, F:1008 (O:215, O:517) | cox1962 | SUPPORTED in substance (renewal LLN, and Var N(t) ~ sigma^2 t / mu^3,
   from which the paper derives its own 1/tau fade). Book not opened.
8. F:1635 (O:612-613) | kaplan1958 | SUPPORTED (product-limit estimate under right censoring; last leg censored at
   landing).
9. F:1682 (O:615-616) | castiglione1999 | SUPPORTED: weak anomalous diffusion = zeta(q) linear in q, strong =
   nonlinear. Suggest also citing Vilk et al. 2025, the animal-movement precedent for moment spectra (barn owls,
   piecewise-linear lambda_t(q), strong anomalous diffusion). | `O. Vilk, M. Charter, S. Toledo, E. Barkai, and R.
   Nathan, Strong anomalous diffusion for free-ranging birds, PRX Life \textbf{3}, 033020 (2025).` |
   10.1103/yqpg-tn5y
10. Other changed cite sites, all SUPPORTED: F:70-76 (stull, hedenstrom, bohrer, harel, scacco, weinzierl/treep as
    wind sensors, reddy x2, cfd, nathan); F:78-88 (furth, taylor, goldstein, kac, weiss, kareiva, bovet, turchin,
    codling, zaburdaev, viswanathan, edwards, humphries); F:97-99 (vilpellet: aircraft types and single exponent now
    right; hernandez2026); F:155-157 and O:123-124 (cfd closing rule with "since 2013-14"); F:632, O:405 (taylor);
    F:829, F:1327, O:580 (cfd archive with IGC tracks); F:857-859, O:502 (hammond, dikau, ignbdalti); F:900
    ("follow", vilpellet; HMM features unchanged in the published version, including the 90% sign-persistence rule);
    F:1187, O:535 ("in the spirit of", weinzierl/treep); F:1214-1215, O:537-538 (gooley, redner); F:1257, O:543
    (scherler); F:1300, F:1313-1315, F:1785, O:549 (owen "mildly conservative", cameron).

## 4. Novelty sentences

Only two novelty sentences in both files (grep for "not been", "first", "no study", "new", "novel", "to our
knowledge", "never"): F:99-100 and O:90-91, the same claim.

1. F:99-100, O:90-91 | "How the terrain changes the way a flight spreads, through which part of the flight and at
   which scale, has not been measured." | HOLDS for soaring aircraft, with two caveats. (a) The published Vilpellet
   paper names it as future work: "Combining flight trajectories with high-resolution topographic and land-cover data
   ... would make it possible to quantify how terrain slope ... shape thermal formation and influence search
   behaviour", and also proposes heading/velocity autocorrelations and air- vs ground-relative motion, both done
   here. Citing that is the strongest support for the gap. (b) Hernández-Aguayo et al. already stratify by four terrain
   classes named plains / hills / low mountains / high mountains, but by elevation (< 300, 300-800, 800-1500,
   >= 1500 m on ERA5 cells), and find a robust ranking of thermal strength; they measure climbs, not spread. Same names,
   different definition: say so once. For soaring birds, the "which part" decomposition has a precedent: Vilk et al.
   2022 split anomalous transport of migrating storks into Joseph, Noah and Moses effects; and terrain is known to
   shape soaring-bird routes and costs (Bohrer 2012, already cited; Shepard et al. 2013, energy landscapes). No study
   found that measures terrain-dependent MSD or heading memory of glider/paraglider flights. | Suggested wording: "To
   our knowledge, how the terrain changes the way a soaring flight spreads, through which part of the flight and at
   which scale, has not been measured, a question Vilpellet et al. left open~\cite{vilpellet2026}." Optional cites:
   `O. Vilk et al., Unravelling the origins of anomalous diffusion: from molecules to migrating storks, Phys. Rev. Res.
   \textbf{4}, 033055 (2022).` (13 authors, last M. Assaf); `E. L. C. Shepard et al., Energy landscapes shape animal
   movement ecology, Am. Nat. \textbf{182}, 298 (2013).` | PMC13641945 (Sec. 8); arXiv:2608.00241 Sec. II.C;
   10.1103/PhysRevResearch.4.033055; 10.1086/671257
2. F:787-792, O:483 | "Four points of method hold beyond soaring." Not a novelty claim, but read as new. Point 2
   ("alpha* below 1/2 can be homing, a bounded motion") is known in movement ecology: range-resident movement makes
   the MSD/semivariance saturate (Fleming et al. 2014). Point 1 (a > 90 deg reversal detector makes its own negative
   memory) relates to known discretisation artefacts of turning angles (Bovet and Benhamou 1988, cited; Codling and
   Hill 2005) but I found no source for this exact artefact. Points 3-4: no source found in a brief search. | cite
   Fleming for point 2: `C. H. Fleming, J. M. Calabrese, T. Mueller, K. A. Olson, P. Leimgruber, and W. F. Fagan, From
   fine-scale foraging to home ranges: a semivariance approach to identifying movement modes across spatiotemporal
   scales, Am. Nat. \textbf{183}, E154 (2014).` (abstract not retrieved, content from the title and known use);
   optional `E. A. Codling and N. A. Hill, Sampling rate effects on measurements of correlated and biased random
   walks, J. Theor. Biol. \textbf{233}, 573 (2005).` | 10.1086/675504; 10.1016/j.jtbi.2004.11.008
3. Optional, F:1207-1215 | First passage to a distance r is the movement-ecology "first-passage time" of Fauchald
   and Tveraa (2003), there measured around every point of the path; a one-line mention would link the method to the
   field. | `K. Fauchald and T. Tveraa, Using first-passage time in the analysis of area-restricted search and habitat
   selection, Ecology \textbf{84}, 282 (2003).` | 10.1890/0012-9658(2003)084[0282:UFPTIT]2.0.CO;2

Lévy debate: the paper cites both sides (Edwards 2007 against, Humphries 2010 context-dependent) and does not claim
to settle it; with the credit in 3.1 its "no Lévy tail" is consistent with Vilpellet.

## 5. Consistency between the two files

1. The two bibliographies are byte-identical (same 42 keys, same data). Every key cited in either file is defined.
2. O cites 21 of the 42 items; with a plain thebibliography the other 21 still print in the outline's reference
   list (bohrer2012, bovet1988, cameron2011, codling2008, edwards2007, harel2016, hedenstrom1993, hernandez2026,
   humphries2010, ignbdalti, kareiva1983, nathan2008, rabiner1989, reddy2016, reddy2018, scacco2019, stull1988,
   turchin1998, viswanathan1999, weiss2002, whiteman2000). Harmless for an outline; trim if it is circulated.
3. O:124 "5\% of the distance" against F:157 "5\% of the distance flown" (the CFD rule is the total distance
   flown). Use "distance flown" in O too.
4. Same data elsewhere: Hammond window 9.8 km, BD ALTI 25 m to 200 m, Vilpellet aircraft types, "following" the HMM,
   "in the spirit of" for the wind: consistent. O's persistent-walk cite omits weiss2002 (F has it); fine.
