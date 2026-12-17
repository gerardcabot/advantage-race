# Methods for the advantage race (read status marked)
READ = full text extracted and read (pdftotext); SNIPPET = search/abstract only; UNREAD = not opened.

## A. Survival / hazard in sports tracking
- READ. Rolland, Vuillemot, Bos, Riviere, "Characterization of Space and Time-Dependence of 3-Point Shots in Basketball" (SportVU, 632 games 2015-16, 26,332 shots, 72% C&S). https://www.centraliens-lyon.net/docs/rolland_characterization_of_space_and_time-dependece_of_3-point_shots_in_basketball.pdf
  - Def: "receives a pass and shoots less than two seconds after the pass without dribbling"; catch = "ball was within 1.6 feet of the player for the first time".
  - Not survival: descriptive occupation maps (static vs dynamic Voronoi-like delta*), release time vs free space at catch, 16 players.
  - "time-lag... of the order of 0.3s focusing on 3-point attempts and 1.26s for the global team behavior" (defensive inertia).
  - "when the closest defender is within 6 feet or 0.4s the percentage of success decreases drastically"; "players with a success rate higher than 40% are always able to shoot quicker than average"; "some players, like Matthews, adapt their release time to the free space they have when they catch the ball while others prefer to keep a constant release time."
  - Limitation: free space measured at catch / shot only; no hazard, no censoring of non-shots (conditions on shot happening) = selection.
- READ. Ibrahim (CMU CMSAC 2021), "A Spatial Framework for Analyzing NFL Offensive Line Play". https://www.stat.cmu.edu/cmsac/conference/2021/assets/pdf/PaulIbrahim.pdf
  - "In 2019... Riske initiated the application of survival analysis, defining a failure event as the instance in which a pressure was recorded." 6 games, 310 plays, 7,094 frames, 10 Hz, first 3.5 s. Author: "we're unable to draw authoritative conclusions".
  - Closest NFL analogue (pocket-time survival), but single event, no competing risks.
- SNIPPET. PFF survival-curve pieces (pressure/time-to-throw), Wharton PRSS paper (snap to terminal event). No competing-risks sack-vs-throw paper found. URLs: https://pff.com/news/nfl-pff-quantitative-insights-investigating-pass-protection-with-survival-analysis ; https://wsb.wharton.upenn.edu/wp-content/uploads/2025/12/HAFIZ_PRSS-A-new-metric.pdf
- SNIPPET. Tenan & Rezai, "Player Tracking Facilitates Valid Causal Inference: ATE of Defender Proximity on Scoring" (Sloan): "how much does defender proximity actually CAUSE a player to miss a shot?" Method details UNREAD. https://www.sloansportsconference.com/research-papers/player-tracking-facilitates-valid-causal-inference-the-average-treatment-effect-of-defender-proximity-on-scoring
- SNIPPET. Lucey et al. Disney "How to Get an Open Shot": open ~40% vs pressured ~32%. UNREAD.
- Searches for basketball time-to-shot hazard / closeout survival / soccer time-to-loss / hockey found nothing directly applicable at the time (2026-10-26). Superseded 2026-11-19: Cervone, D'Amour, Bornn & Goldsberry 2016 (JASA, arXiv 1408.0777, READ, quotes in `methods_competing_risks.md` §8 and §9.2) model the ball carrier's pass, shot and turnover hazards as competing risks with log(1 + nearest-defender distance) as a time-varying covariate and compare out of sample (random 10%) against constant hazards per player and event type. The race framing is therefore NOT novel in its statistical form. What remains new for this project: the closing speed as a race covariate, "defence recovered" as a competing first event, a leave-one-game-out comparison against a baseline that knows the whole state at the catch, and ACB data.

## B. Discrete-time competing risks, software
- READ. Putter, Fiocco, Geskus 2007, Stat Med 26:2389. https://www.est.ufmg.br/~enricoc/pdf/sobre/Putter2007.pdf
  - "We would like to stress that there is nothing fundamentally wrong with regression on cause-specific hazards." Problem is interpreting HR as cumulative effect.
  - On Fine-Gray: "it is not clear how left truncated data or time-dependent covariates can be included in their approach." => use cause-specific hazards for time-varying defender distance.
  - Time-dependent covariates fit via long/counting-process data (section on data layout).
- SNIPPET. Tutz & Schmid 2016 (book) - not opened. Multinomial logit on person-period data is the standard discrete-time CR model (arXiv review 2212.05157 https://arxiv.org/pdf/2212.05157, SNIPPET). Time-varying handling by person-period covariates: INFERRED, not verified in the book.
- READ (preprint, unreviewed). comprisk, arXiv 2607.09431 https://arxiv.org/pdf/2607.09431: "no Fine-Gray or other subdistribution-hazard regression outside an rpy2 wrapper around cmprsk"; lifelines "provides an Aalen-Johansen cumulative-incidence estimator"; scikit-survival "non-parametric competing-risks CIF estimator since version 0.24.0"; statsmodels "has a cause-specific cumulative incidence estimator". Does not state time-varying support for its Fine-Gray (grep found none).
- READ. lifelines docs (WebFetch): CoxTimeVaryingFitter needs "long format"; "prediction in a time-varying setting is not trivial". https://lifelines.readthedocs.io/en/latest/Time%20varying%20survival%20regression.html
  - Practical: cause-specific hazards = one CoxTimeVaryingFitter per cause (other cause treated as censored), or statsmodels MNLogit / sklearn on person-period rows; PyMC categorical-softmax for random effects.

## C. Hierarchical nonlinear decay with measurement error
- UNREAD primary docs. Search returned only generic PyMC skill pages. Standard pattern (INFERRED, not verified): pm.Normal(mu=f(t;A_i,k_i), sigma=sqrt(sigma_proc^2+predError^2) per observation, observed=gap); hierarchical lognormal on k_i with player/game levels. Check PyMC docs examples (hierarchical, measurement error) before citing.

## D. Basketball decision speed: see A (Rolland). Also SNIPPET 2025 PMC12553363 (tracking speed and decision accuracy) UNREAD.

## E. IV / sensitivity
- READ. Cinelli & Hazlett 2020, JRSSB, doi 10.1111/rssb.12348, https://carloscinelli.com/files/Cinelli%20and%20Hazlett%20%282020%29%20-%20Making%20Sense%20of%20Sensitivity.pdf : "The robustness value describes the minimum strength of association unobserved confounding would need to have, both with the treatment and with the outcome, to change the research conclusions." Applies to OLS/FE regression, not to IV directly.
- SNIPPET. Sports IV examples are weak/questionable: NBA salary-cap instrument "unable to adhere to all the assumptions" (Erasmus thesis https://thesis.eur.nl/pub/53264/Thesis-Joost-van-den-Maagdenberg-483296.pdf); TV timeouts as natural experiment for momentum (J Sports Analytics 2023, effect -11.2%).
- SNIPPET. Weak IV: Staiger-Stock F>10; Andrews-Stock-Sun 2019 recommend effective F (Montiel Olea-Pflueger) and warn against F-screening; Lee et al. 2020 argue F>104.7 for t-test. UNREAD primaries.
- INFERRED concern: pass speed/distance likely violates exclusion (affects defender recovery time and catch quality directly) -> IV weak/invalid.
