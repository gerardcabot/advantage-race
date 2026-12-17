# Step 5 — the race: pre-registered design, v2.1

v2.1 (2026-11-19) closes the verification's new issues N1–N5 and its two non-blocking notes (`plans/verify_step5_design_v2.md`; changelog §17), written before any step 5 code existed and before any outcome model was fitted to the real outcomes. v1 written 2026-11-19 before any outcome model was fitted on the real data; v2 written the same day after an independent review (`plans/review_step5_design.md`: 2 BLOCKERS, 7 MAJORS, 11 MINORS) and the user's decisions of 2026-11-19. Still no decision model has been fitted to the real outcomes, and nothing in `src/` or `tests/` was touched (the step 4 code digest is still `26b1783202052bdf`, checked after the edit of `docs/decisions.md`). Primary sources, read status and literal quotes: `docs/research/methods_competing_risks.md` (cited as [MCR §n]; §9 holds the sources added for v2). Descriptive numbers: `plans/probe_scripts/step5_*.py`, outputs in the `.out` files next to them ([probe: file]); they are computed on the step 3 episode cache (`EPISODES_VERSION` 7) from covariates and outcome counts only. The timing probe of §11 uses synthetic outcomes only. Changelog by review finding: §16.

What this design must not do (D40, D51, D52 and the user's rules): use step 4's attractor, half-life, `drift_sd` or per-catch latents; choose a specification after seeing an outcome-model result; compare against a straw-man baseline; leave a threshold without data or a source.

## 0. Decisions recorded

User decisions, 2026-11-19 (binding):

1. "Advantage lost" is added, following published method: a first-event competing-risks structure {5 decisions, "recovered"}, with "recovered" the first keyframe at which the gap is at most G*, and the decisions after recovery as the second transition of an illness–death model (Putter et al. 2007, [MCR §9.1]). G* is run on a grid of published definitions, stated as definitions (not estimated, not ACB), and on a G* estimated from ACB data in step 6 (shot value vs gap, leave-one-game-out) that is fed back to step 5. §4.
2. Step 4's measurement model (D42, independent keyframe errors) is contradicted by the data. Recorded as a Flag in `advantage-race/docs/decisions.md` (done; `closing_report.code_digest` hashes only `closing_data.py`, `closing_model.py` and `closing_report.py`, so the edit does not touch any step 4 cache: digest before and after `26b1783202052bdf`). Step 4 is not reopened; step 10 tests a persistent per-catch error (PLAN step 10 updated).
3. Engines: Bayesian NUTS with the D46 protocol is primary; a penalised MAP engine is a validated secondary engine, used for the per-game cluster bootstrap, the simulation studies and the measurement-error analysis, where NUTS is infeasible. §6.

Previously open decisions of v1 §13, closed here (the review's position in brackets): gate multiplier t_0.975,9 = 2.262 with the "> 4" rule, catch-level se and games won reported (agree, m1); time-zero component with covariates that exclude the receiver's own motion (agree, M7); log(1 + g) for the gap, the same transform at row 0 (agree, m3); one horizon reading, row 29 (M4); landmark model deferred to step 7 (agree); per-game bootstrap run on the MAP engine, which resolves the PLAN deviation that step 4 recorded (D49) for step 5 (agree, decision 8); drive kept as its own cause (agree); shot clock included, missing-indicator coefficient not interpreted (agree, m4); B\* reported with a linear-in-time interaction (m7); total closing speed primary, the anticipation rule of §8.3 does the work the defender-part argument cannot (review decision 12); SIMEX not run (§7.3).

## 1. Data facts that constrain the design (descriptive only)

From [probe: step5_describe.out, step5_rate_error.out, step5_other_censor.out, step5_closeouts.out, step5_at_catch.py output, step5_v2_descriptives.out].

| Quantity | Value |
|---|---|
| Frontcourt catch episodes | 3,411 |
| Decided at or before the catch (D28; no at-risk row) | 553 (dribble 280, drive 167, pass 50, other 31, shoot 25); under the commit definition (D29) 612 (shoot 84) |
| Catches with at least one at-risk keyframe after the live-ball rule (D40) | 2,858 |
| Person-period rows (10 Hz keyframe intervals, D31 + D40) | 26,970 |
| Terminal outcome of the 2,858 | dribble 1,036, pass 981, shoot 572, other 145, drive 106, censored 18 |
| Events in the first keyframe interval (row 0) | 145 (pass 68, dribble 56, drive 10, shoot 7, other 4) |
| Censoring | 14 dead ball (D40), 4 tracking ended; 18 / 2,858 = 0.63% |
| "other" by fine type | touch_end 48, post 41, isolation 32, foul drawn 13, turnover 11 |
| At-risk keyframes per catch | median 7, IQR 4–12, p90 20, p95 28, p99 44, max 118 |
| Catches still at risk at row r | r=0: 2,858; 5: 1,718; 10: 847; 20: 279; 29: 124; 30: 114; 40: 46; 50: 12 |
| Horizon (§2): last row at which every cause has an event at or beyond it in every training fold | 29 (binding fold: game 114243 held out, cause shoot) |
| Rows per game (LOGO fold sizes) | 2,113–3,781 |
| Drive events per game (at risk) | 3–17 |
| Zones (at-risk catches) | 14 labels; `backcourt` 4 catches, all dribbles |
| Closest-defender gap available | 100% of at-risk rows; approach speed 99.99% (missing 0.07% at row 0) |
| Assigned-at-catch gap available | 87.6% of at-risk rows; equals the closest gap on 85.4% of those rows |
| Closest defender identity unchanged from the previous keyframe | 98.0% of rows after the first |
| Rate of change of the closest gap | backward keyframe difference correlates 0.995 with minus `approach_speed` on same-defender rows (23,622): the same quantity |
| Documented gap sigma (D22) | median 0.547 ft, p95 1.08, p99 2.65 |
| Reliability of the gap level, `1 - E[sigma^2]/Var(gap)` | 0.930 pooled; 0.622 within catch — valid only if sigma is the true error sd and errors are independent between catches (finding 1) |
| Closing speed decomposition (defender part / receiver part) | variances 17.6 / 13.3 (ft/s)^2, correlation -0.48; the parts sum to the total to 5e-15 |
| Autocorrelation of the closing speed | lag 1: 0.90, lag 2: 0.77, lag 3: 0.62, lag 5: 0.31 |
| Shot clock missing at the catch | 4.9% |
| First events with "recovered" (§4), G* = 3.5 / 4 / 6 ft | contested at the first keyframe 300 / 425 / 1,040 (10.5 / 14.9 / 36.4%); of the open catches, recovered first 487 / 549 / 769, decided first 2,061 / 1,875 / 1,044, censored 10 / 9 / 5; decisions after recovery 482 / 544 / 766 (drive among them 6 / 13 / 34) |

Consistency: the at-risk catches, rows, decisions and censored catches are exactly D52's step 4 counts.

Three findings change the design:

1. **The documented tracking error is not white at the keyframe level; what it is instead is not identified.** On consecutive same-defender keyframes the variance of the change in closing speed is 1.085 (ft/s)^2, true acceleration included. Independent keyframe errors with sd sigma add `(1 + 4 + 1) sigma^2 / 0.1^2 = 600 sigma^2` to it, 180 (ft/s)^2 at the median 0.547 ft, so the independent part of the gap error is at most 0.0425 ft [probe: step5_rate_error.out]. This is a 10 Hz confirmation of D19 (spectrum below the white level), D21 (removed Kalman ML white sd 0.0018–0.0025 ft) and D23 ("Any likelihood or standard error built from per-row weights must use the keyframes or model the correlation"); it is not new. The data reject one statement only, "independent keyframe errors with the documented sigma". They do not separate three alternatives: (i) `predError` overstates the error; (ii) a per-catch offset; (iii) an error that varies smoothly within a catch. How rough a stationary error with the documented sigma can be is bounded by the same number: an Ornstein–Uhlenbeck error at 0.547 ft must have a correlation time of at least 11.0 s (6.3 s at the 25% sigma, 18.3 s at the 75%), i.e. it is practically a per-catch offset over a catch (p99 4.4 s); a squared-exponential (infinitely smooth) error is compatible down to a length scale of 0.30 s (0.25–0.34 s) [probe: step5_v2_descriptives.out]. Consequences: (a) the 0.93 reliability is a reliability only under (ii) with sigma as documented, and a lower bound under (i); (b) the closing speed's error depends on the roughness: at most 0.73 ft/s for an OU error at the bound, but up to 1.83 ft/s for a smooth error at its shortest compatible length scale, against an observed sd of 4.02 ft/s (reliability 0.80 in that case), so v1's "closing speed: no correction" rested on an unstated roughness assumption and is withdrawn (§7.3 covers the closing speed too); (c) D42's model is contradicted: Flag recorded in `docs/decisions.md`, with its effect on D52's measurement band (conservative under all three alternatives for a within-catch difference with non-negative autocorrelation, but not the quantity it claims to be).
2. **The receiver moves the gap as much as the defender does, and the defender reacts to the decision.** The closing speed is a defender part plus a receiver part (variances 17.6 and 13.3 (ft/s)^2, correlation -0.48). The gap is an internal covariate in Kalbfleisch–Prentice's sense [MCR §3]. The receiver's preparation of the decision (D29: shot gather 0.16–0.56 s before the release, 5–95%; pass wind-up about 12 frames) moves the receiver part before the stamp, and the defender part reacts to it: the provider's closeout ends within 0.2 s of the decision in 59.7% of closeouts (finding 3). Neither part is free of anticipation; §8.3 handles it with a pre-declared rule, not with the choice of covariate.
3. **The provider's closeout end marks the decision, it is not an independent loss event.** 514 of 2,858 at-risk catches have a closeout; its end is within 0.2 s of the first decision in 59.7% of them and more than 0.2 s before it in only 15.8%, and the docs give no rule for when a closeout ends [probe: step5_closeouts.out]. "Advantage lost" is therefore built from the observed gap (§4), not from closeout labels.

## 2. Unit, time grid, risk set

- Unit: catch episode of the primary definition (D30), closest-defender row of each at-risk keyframe interval (D31). Person-period rows are built with `closing_data.live_ball_rows` (D40), the function step 4 used; the implementation reuses it.
- Time: interval index j = 0, 1, … from the last keyframe at or before the catch (0.1 s, the data's keyframe grid, D19). Covariates of row j are those at its start (D31); every hazard covariate is causal.
- Event: the primary decision category on the row whose interval contains it (D30). One event per catch, or censoring.
- Censoring: dead ball (D40) and tracking ended (D30). Independent censoring given covariates is assumed (Putter et al. 2007, [MCR §1]); sensitivity S9 recodes censored as `other`.
- Leave-one-game-out (D37, review m2): for each held-out game the episode parameters (region classifier, guarding weights, fallback offsets) are refitted with `fit_episode_parameters` on the other nine games and the held-out game's episodes and person-period rows are rebuilt with them, as D47 did; standardisation, prior centres and scales, and the horizon are computed on the training games only.
- Zones (review m11): `backcourt` is outside the frontcourt that defines the episode population (D25), so it is not a level of that population; its 4 catches are mapped to the unseen-level slot (population mean zone effect) by this rule, declared before fitting. **Deviation (implementation review, before any outcome fit; §17.1):** they map to the missing-level slot, whose effect is 0 in both engines, because NUTS would estimate the unseen slot from these 4 catches instead of giving the population mean.
- Catches decided at or before the catch (553, 16%) have no at-risk row (D28). They enter a time-zero component (§5.6), so that probabilities from the catch include them (167 of 273 drives are there).
- Horizon for reported curves and scores by time (not for fitting): the last row r such that every cause has at least one event at or beyond r in every training fold (review M4, third reading). On the full data it is **row 29** (2.9 s; 124 catches at risk at that row); each LOGO fold recomputes it on its training games. Reason for this reading: beyond it at least one cause's baseline walk is extrapolated by its prior alone; before it every walk interpolates between events. The two other readings (rows 6 and 13) are not used.

## 3. Causes

Primary: the five decision causes of D30, `shoot`, `pass`, `drive`, `dribble`, `other`, against the reference "no decision in this interval" (Heyard et al. 2020, [MCR §7]). In the first-event analysis of §4 a sixth cause, `recovered`, is added. Sensitivity definitions (built by step 3, D29–D30): `commit_risk` (also part of the label rule, §8.3), `action_risk`, `risk_touch_end_censored`.

`other` mixes offensive choices (post 41, isolation 32), a good outcome (foul drawn 13) and losses (touch end 48, turnover 11): it is kept for prediction, and its coefficients are not interpreted (review m8). Drive stays its own cause (D30: the first dribble ends the catch-and-shoot option, a drive is a different threat); with 3–17 drive events per game, per-game drive score differences are noisy and drive coefficients are reported with the caveat of §9.

## 4. "Advantage lost": recovered as a competing first event

### 4.1 Why this structure

v1 said a "gap below G*" event is "not a competing risk; at most an intermediate state" and cited Putter et al. 2007 for it. That misread the source (review B2). Putter et al. [MCR §9.1]: "If one is only interested in the event of interest as a first event, the other event can still be seen as competing. Often, one is also interested in what happens after the first non-fatal event."; "The competing event hospital discharge is non-fatal, but prevents the event of interest to occur as a first event."; and in their illness–death example "in a competing risks context AIDS and SI appearance are disjoint first events", SI switch being non-terminal. Multi-state models "extend the analysis to what happens after the first event". So the race the PLAN describes — the receiver decides before the defence recovers, or the defence recovers first — is a competing first event, and what the receiver does after recovery is the second transition of an illness–death model. Neither needs a model of the gap path: both transitions are observed. This also restores PLAN output 2 ("probabilitat de tir / passada / penetració / avantatge perdut"), which v1's recommendation would have dropped without saying so. Step 4's attractor is not used (D51): "recovered" is a crossing of the observed gap.

### 4.2 Definition

- States: `open` (gap > G* at the keyframe), `contested` (the defence has recovered: gap ≤ G* observed at a keyframe before any decision), and the absorbing decision states, entered from `open` or from `contested`.
- Start state: a catch is `contested` from row 0 if its gap at the first at-risk keyframe is at most G*, otherwise `open`. Catches decided at or before the catch are in the time-zero component (§5.6).
- First transition, from `open`: on row j the catch can decide (one of the five causes, stamped inside the interval, D30) or recover. Recovery is observed at the end keyframe k[j] of row j, i.e. as the start gap of row j + 1: row j carries the event `recovered` if the catch is still at risk at row j + 1, its gap there is at most G*, and every earlier at-risk keyframe had gap > G*. A decision on row j wins over a recovery observed at k[j] (tie rule): the decision is stamped inside the interval, while the recovery is seen only at its end, and after a decision the gap is no longer a race quantity (D39). The rule is a resolution convention at the 0.1 s keyframe grid (Flag).
- Second transition, from `contested`: the five decision causes on the rows from the recovery keyframe on. Time scale "clock forward" (time since the catch; Putter et al.: "'Clock forward': Time t refers to the time since the patient entered the initial state. The clock keeps moving forward for the patient, also when intermediate events occur."), so the walk baselines share the grid of the first transition and the person-period rows of a contested catch start at its entry row (delayed entry is native to person-period data). Markov in the clock-forward sense; sensitivity S12 adds log(1 + time since recovery) as a covariate (a semi-Markov extension).
- Gap used: the closest-defender gap, as in the rest of step 5; S5 repeats the analysis with the assigned-at-catch gap.

### 4.3 Thresholds

The grid G* ∈ {3.5, 4, 6} ft is three published definitions, stated as such:

| G* | Source (READ, [MCR §8]) | What it is | What it is not |
|---|---|---|---|
| 3.5 ft | NBA.com glossary: "Contested Shot / Definition: Any shot where the closest defender is within 3.5 feet" | a definition, shots | estimated; ACB; at catches |
| 4 ft | Daly-Grafstein & Bornn: "Open and contested shots are defined as attempts with a NDD greater than 6 feet and less than 4 feet, respectively. Here NDD is taken as the distance of the closest defender to the shooter when the shot is released." | a definition, shots at release | estimated; ACB; at catches |
| 6 ft | the same definition's "open" bound; Rolland et al.: "when the closest defender is within 6 feet or 0.4s the percentage of success decreases drastically" (descriptive, SportVU 3-point shots) | a definition and a descriptive statement | a change point; ACB; at catches |

The ACB threshold G\*_ACB comes from step 6: step 6 estimates, on ACB shots and leave-one-game-out, how shot value depends on the closest-defender gap at release; it returns G\*_ACB with an interval, or reports that no gap separates contested from open shots. Step 5's code, unchanged (its digest is recorded), is then rerun at G\*_ACB and at the two interval ends. If step 6 finds no such gap, output 2 keeps the three sourced definitions, labelled as definitions. The sourced grid stays as a sensitivity either way.

**Step 6's G\*_ACB estimator, frozen in v2.1 before any step 5 first-event result on real data is computed** (verification note on B2). Step 6's own design may add sources and checks, but may not change the population, the outcome, the candidate models, the threshold search or the rule below after step 5's curves at the sourced grid have been seen; a change would be reported as a deviation with the grid curves named as seen.

- Population: every field-goal attempt of the ten games whose shooter and five defenders are tracked at the release keyframe (the last keyframe at or before the documented shot stamp, D27 and D31's causal convention).
- Gap d: distance from the shooter to the closest defender at that keyframe, with the step 3 geometry.
- Outcome: made (0/1); shot value is reported as points × P(made).
- Covariates: log distance from the shooter to the hoop at release (D8 hoop) and the three-point indicator. SkillCorner's `shotQuality` is not a covariate (it may already contain the defender's distance; step 6 checks its documentation).
- Candidate logistic models: M0 without a gap term; M1 linear in log(1 + d) (Cervone et al.'s transform, [MCR §8]); M2 a plateau, γ · min(d, G), whose threshold G is chosen by profile likelihood over every observed d between the 5% and 95% quantiles of d on the training games (D49's quantile convention extended to the tails, as §10).
- Rule: leave-one-game-out log score (folds = games; G profiled inside each training fold). G\*_ACB exists if M2 beats both M0 and M1 by the gate 2 rule of §8.1 (summed per-game difference > 4 and > t_0.975,9 = 2.262 × the se of the paired per-game difference); otherwise step 6 reports that no gap separates contested from open shots.
- Estimate and interval: G\*_ACB = the full-data profile maximiser; interval = percentile interval of the maximiser over B = 999 pairs-cluster bootstrap resamples of the ten games (Cameron, Gelbach & Miller, as §10.1, with the same few-cluster caveats).

### 4.4 Model and estimates

- First transition: a discrete-time cause-specific multinomial logit with six causes {shoot, pass, drive, dribble, other, recovered} on the `open` rows, same structure and priors as model B (§5.2): cause-specific random-walk baselines, the at-catch covariates, zone, preceding action and game effects. No time-varying covariate: recovery is a function of the gap path, so the current gap in its hazard would make it nearly deterministic, and an internal time-varying covariate would make the cumulative incidence from the catch unavailable (Heyard et al. 2020: "with time-dependent variables it is more complicated, since their values will be unknown after the subject experienced a competing event", [MCR §7]). With at-catch covariates only, the cumulative incidences from the catch are valid (Putter et al. eq. 17, [MCR §1]).
- Second transition: the same model class with the five decision causes on the `contested` rows, clock-forward baselines, the at-catch covariates and an indicator for "contested from the catch" (entered at row 0 vs later).
- Probabilities per tenth after the catch (PLAN output 2), for a context (zone × gap at the catch at its 25/50/75% quantiles, D49 convention, plus the time-zero component): `P_open(t) = prod_{s<=t} (1 - sum_c h^open_c(s))`; first-event cumulative incidence of `recovered` ("avantatge perdut") and of each decision from `open`, `sum_{s<=t} P_open(s-1) h^open_c(s)`; occupation of `contested` and the decisions made after recovery from the product of the two transitions' discrete hazards (the discrete Aalen–Johansen form; Putter et al.: "these prediction probabilities are special cases of the Aalen–Johansen estimator"). Up to the horizon of §2.
- Model-free check: the non-parametric discrete-time Aalen–Johansen estimates of the same quantities (no covariates, pooled and per game) against the model's population-average curves, in-sample and per held-out game.
- Out of sample: leave-one-game-out log score of the first-transition model against its baselines-only null (relative improvement, Heyard et al.), reported. It is not part of gate 2.
- Measurement error: a crossing of an error-prone gap is shifted by the error. The bias analysis of §7.3 recomputes the first events from perturbed positions and reports how the recovered incidence moves.
- Events (§1 table): 487 / 549 / 769 recovered first events, more than drive's 106, so `recovered` has the events for a cause equation. The second transition's drive equation has 6 / 13 / 34 events: it is kept for completeness of output 2, its coefficients are not reported, and drive after recovery is read from the curves only.

### 4.5 Primary or secondary

Decision: the first-event analysis is the **primary analysis for PLAN output 2** and a **secondary, non-gating analysis for gate 2**. Evidence:

1. It is the only analysis in step 5 that gives the four probabilities of output 2 per tenth from observed transitions without a gap-path model; model A gives hazards conditional on the path only (§10), and D51 excludes a path model. So for output 2 it cannot be secondary.
2. Its numbers depend strongly on a threshold that step 5 cannot estimate: the share of catches contested at the first keyframe goes from 10.5% to 36.4% between 3.5 and 6 ft, and recoveries among open catches from 19.0% (487 / 2,558) to 42.3% (769 / 1,818) (§1). The PLAN's gate question ("does the race model beat a baseline without time-varying covariates out of sample?") is threshold-free. A gate that passed or failed depending on a threshold chosen later in step 6 would let a later choice decide a pre-registered test. So gate 2 stays A vs B (§8), and the first-event analysis does not enter its rule.
3. Its headline threshold is G\*_ACB from step 6; until then the three definitions are reported side by side, none as the headline.

## 5. Models

Discrete-time cause-specific hazards, multinomial logit on person-period rows (Allison 1982; Heyard et al. 2020, [MCR §2]). For catch i, row j, cause k:

```
P(Y_ij = k | at risk, history) = exp(eta_ijk) / (1 + sum_l exp(eta_ijl))
```

### 5.1 Model A (race)

```
eta_ijk = lambda_k(j) + x_i' beta_k + u_k[zone_i] + w_k[preceding_i] + v_k[game_i] + phi_k log(1 + g_ij) + delta_k r_ij
```

- `lambda_k(j)`: cause-specific Gaussian random walk on the keyframe grid with a per-sqrt(s) scale (D43/D45), scale estimated (hierarchical). Rows beyond the last training event of a cause are informed by the walk prior only; reported curves stop at the horizon (§2).
- `x_i` (at the catch, D34; standardised with training statistics, D47): log pass flight time, pass distance, pass maximum ball height, approach speed at row 0, inbound pass, passer drove (the six of D49); log(1 + g_i0) (review m3: the same transform as the time-varying term, in A and in B, so that A and B differ only by the race terms); shot clock at the catch with missing set to the training mean and a missing indicator (4.9%; prediction only, the indicator's coefficient is not interpreted, review m4).
- Group effects per cause: zone (14 labels, `backcourt` → unseen slot, §2), preceding action (5), game (10), zero-sum plus an unseen-level slot (D44). A held-out game gets the population mean and, for interval statements, a draw of a new game effect (D49). No receiver or defender effects (D44 (1)–(3); step 8).
- Race terms: `g_ij` the observed closest gap at the row start; `r_ij` the closing speed (`approach_speed`, causal backward keyframe difference, D31). `log(1 + g)` follows Cervone et al. 2016 ("transformed as log(1 + d) to moderate the influence of extremely large or small observed distances", [MCR §8]); the spline form is S10. At row 0 the race terms equal at-catch terms (exactly collinear for the 5% of catches with one row); `phi_k` and `delta_k` are identified by within-catch change, and that is what they measure (review m3).
- The choice of `r` was suggested by step 4's posterior predictive check on the same 10 games (D52 Flag); it is disclosed as data-suggested, and the leave-one-game-out gate tests it out of sample (review m9).
- Missing time-varying values (0.01%): carried forward from the previous row of the same catch, never from later rows (tested, §13).

### 5.2 Model B (baseline of the gate)

Model A without `phi_k log(1 + g_ij)` and `delta_k r_ij`; everything else identical (baselines, at-catch covariates including log(1 + g_i0) and the approach speed at row 0, groups, priors, engine, protocol). B knows the race's starting state; it is not a straw man.

### 5.3 Comparators reported, not in the gate rule

- **B\*** (review m7): B plus cause-specific interactions of log(1 + g_i0) and the approach speed at row 0 with time since the catch (linear in seconds, standardised by the training sd of at-risk durations, the time unit of D45). It can represent average closing over time without observing it. A linear interaction is the first-order term of any smooth time-varying coefficient and adds 2 coefficients per cause; v1's two random walks per cause would not be estimable for drive (106 events).
- **B_rec** (review B1.3): B plus the receiver's own time-varying kinematics at the row start (receiver speed, receiver hoopward speed, receiver part of `r`; causal, D31–D32). It knows what the receiver is doing but not what the defence is doing: the strongest non-race baseline.
- **A_L6** (§8.3): A with the race terms lagged by 6 keyframes.

### 5.4 First-event models

§4.4: first transition (six causes, B structure on `open` rows) and second transition (five causes, B structure plus the entry indicator on `contested` rows), each per G*.

### 5.5 Priors

The D45 scales: Normal(0, 5.10) on the logit scale for coefficients (Gelman-based mapping, D45, Flag), data-dependent intercept centres (logit of each cause's pooled share on training rows), half-normal hyperpriors for group sds, random-walk scale HalfNormal(5.10 / sqrt(T)) per sqrt(s) with T the sd of at-risk durations in the training data. Prior sensitivity by power-scaling (D45), S11.

### 5.6 Time-zero component (review M7)

A multinomial logit over {decided at or before the catch as shoot, pass, drive, dribble, other; not decided} for all 3,411 catches, with covariates that exclude the receiver's own motion: pass geometry (log flight time, distance, maximum ball height), log(1 + g_0), the **defender part** of the approach speed at row 0, inbound pass, passer drove, shot clock (+ missing indicator), zone, preceding action, game. Reason (D28): drives at the catch "start accelerating with the catch" (hoopward speed 0.78 vs -0.65 ft/s), so the receiver part of the row-0 approach speed is partly the decision's own execution. Combined with B's (or the first-event models') hazards, it gives probabilities from the catch: `P(k by t) = p0_k + (1 - sum_l p0_l) CIF_k(t)`. Pre-declared sensitivities: (S13) the decisions in the first keyframe interval (145, §1) move to the time-zero class; (S3) the commit definition, under which 84 shots (not 25) are decided at or before the catch. "Decided at or before the catch" also depends on the catch-frame estimate (D26) and on breakpoint detection (D28 Flag); S13 is the check on that boundary. The gate's estimand stays "given the receiver still holds the ball at the first keyframe": the race has not started for these catches.

## 6. Engines

### 6.1 Primary: NUTS

NumPyro NUTS with the D46 protocol unchanged (4 chains, 1,000 + 1,000 draws, rank-normalised split R-hat < 1.01, bulk- and tail-ESS > 400, zero divergences, restart at a raised target on any divergence up to the 0.99 cap, extension on R-hat or ESS up to 20,000 draws per chain, never re-seeded). Initial values from a Gaussian variational fit (D44). Parameterisation, declared now from the synthetic timing probe (§11), not from any real-data fit: every group effect and the random-walk increments non-centred; a dense mass block for the global parameters (intercepts, walk scales, fixed coefficients, group sds) and a diagonal one for the rest (D44's layout); start target 0.95 (D46). Evidence (§11): with this layout the full specification on synthetic outcomes had 1 divergence at 0.95 and none after the protocol's restart at 0.975, with split R-hat ≤ 1.006 and ESS ≥ 850; the probe used plain random effects, while the implementation keeps D44's zero-sum effects with an unseen-level slot. This is not changed after seeing real-data diagnostics; a fit that fails the protocol is reported as failed (§8.2 says what that does to the gate).

### 6.2 Secondary: penalised MAP with Laplace marginal likelihood

- Same likelihood, the same design columns and the same random-walk, group and fixed-effect structure as the NUTS model. Fixed coefficients and intercepts carry the D45 Gaussian priors as quadratic penalties (fixed scales). Group effects and walk increments are Gaussian random effects whose variance parameters (for model A: 5 causes × {walk, zone, preceding, game} = 20) are estimated.
- Inner problem: Newton's method on all coefficients and random effects jointly, with the exact Hessian of the multinomial log-likelihood and step halving.
- Variance parameters: maximise the Laplace approximate marginal likelihood (TMB: "evaluates and maximizes the Laplace approximation of the marginal likelihood where the random effects are automatically integrated out"; Wood & Fasiolo: "lr = l(β̂λ) − β̂λT Sλ β̂λ /2 + log |Sλ|+ /2 − log |Hλ|/2 + c", [MCR §9.4]) with the generalized Fellner–Schall update of Wood & Fasiolo eq. (5), `λ*_j = [tr(S_λ^- S_j) − tr(V S_j)] / (β̂' S_j β̂) λ_j`, alternated with the Newton step ("In practice the update formula is iteratively alternated with evaluation of β̂, given the current λ estimates"). The update needs only the Hessian already computed for Newton ("it is only necessary to compute with the same first and second derivatives"). For a multinomial logit the Hessian depends on the variance parameters through β̂, so the source's guarantee that each step increases lr does not hold exactly; the engine evaluates lr at each iteration and stops when its change is below 1e-6 log-likelihood units (a numerical tolerance, engineering constant) or fails after 500 iterations (reported as failed, never used).
- Why the variance parameters are estimated and not fixed to the NUTS posterior: (1) the MAP engine is used exactly where no NUTS fit exists (bootstrap resamples, simulation seeds, perturbed data sets), so there is no posterior to fix them to; (2) in leave-one-game-out, values from the full-data NUTS fit contain the held-out game; (3) a bootstrap that holds them at full-data values would not repeat the estimation on the resample and would leave their uncertainty out (inference). TMB and Wood & Fasiolo are the sources for estimating them by Laplace marginal likelihood.
- Known difference from NUTS: no hyperprior, so a variance can be estimated at the boundary 0 (the synthetic probe gives 0 for two of twenty sds whose truths are 0.3 and 0.02), where the half-normal hyperprior keeps the NUTS posterior positive. Group sds are therefore reported for both engines but are not in the agreement criteria.
- Held-out score under MAP: plug-in probabilities at the mode, with the held-out game's effect integrated by Monte Carlo over N(0, σ̂²_game) per cause, with as many draws as the NUTS score has posterior draws (4,000 at the protocol's first pass), at the catch level as D47.
- **Agreement criteria (declared now; computed on the real data, model A and model B, full data and the 20 gate folds):**
  - V1: every fixed coefficient's MAP estimate lies inside its NUTS 95% central interval (the reporting convention of D49).
  - V2: every reported prediction of the full-data fit (time-zero + B probabilities by context up to the horizon, A's hazard surface points of §10, the first-event probabilities at each G*) lies inside its NUTS 95% interval.
  - V3: the summed LOGO difference A − B differs between engines by less than 4 log-score units (CV-FAQ: "If elpd difference ... is less than 4, the difference is small", D44), and both engines give the same gate outcome when NUTS converged.
  - V4 (simulation, needs no real outcome): on the synthetic recovery study of §13.1 the MAP estimates of the fixed coefficients are unbiased (two-sided t-test of zero mean standardised error over the seeds, Bonferroni over coefficients at family rate 0.05, as `tests/test_closing_model.py` does for coverage), and on 3 seeds each of the null and the first power process (§13.1) the MAP and NUTS gate statistics differ by less than 4. (§17.1: a recovery seed whose MAP fit fails counts against V4; it is not dropped.)
  - V3's tolerance reuses the CV-FAQ's model-comparison rule as an engine-discrepancy tolerance (v2.1, N4): a discrepancy smaller than what that rule calls a small difference cannot change a comparison judged by the same rule; it is a reuse, not a separate source.
  - If V4 fails, no MAP-based simulation result is used. Because §8.2 outcome 2, the §8.3 anticipation consequence and the power reported with a fail all rest on MAP simulations, a V4 failure has a declared consequence (v2.1, N1): **gate outcome 2, "inconclusive (rule not calibrated)", and the race-signal label is not awarded**, whatever the real-data result; the power figure is then reported as coming from an engine that did not validate. If V1–V3 fail, no MAP-based real-data result (bootstrap intervals, secondary gate, bias analysis) is used for a claim; each is reported as coming from an engine that did not validate.

### 6.3 What each engine does

| Task | Engine | Reason |
|---|---|---|
| Gate 2 fits (A, B; full data + 10 folds) and the label fits (commit A/B, A_L6) | NUTS (primary), MAP (secondary, reported for every outcome, review M3) | pre-registered primary; MAP for the inconclusive case |
| B\*, B_rec, first-event models, time-zero component | NUTS | reported estimates |
| Sensitivities S1–S13 (full data) | NUTS | reported estimates |
| Per-game cluster bootstrap (B = 999) | MAP | 999 × several fits; infeasible with NUTS |
| Error-rate, power and anticipation simulations (100 seeds) | MAP, plus NUTS on 3 seeds of the null and of the first power process | 100 × 20–50 fold fits per process |
| Recovery study (§13.1.1) | MAP on 100 seeds; NUTS on 3 seeds (coverage) | V4 |
| Measurement-error bias analysis (§7.3) | MAP | 300 refits |

## 7. Internal covariates, anticipation, measurement error

### 7.1 Interpretation

The hazards with `g` and `r` are predictive, conditional on the observed path; they are not the causal effect of the gap on the decision (Kalbfleisch & Prentice on internal covariates; Fisher & Lin 1999, [MCR §3]). Step 7 must not read `phi_k` and `delta_k` as causal.

### 7.2 Anticipation

Handled by the label rule and comparators of §8.3, and by the anticipation simulation of §13.1. Sensitivity S1 (defender and receiver parts as two covariates) is kept as a description, not as a test of anticipation (finding 2).

### 7.3 Measurement error

- **SIMEX is not run.** The user's rule requires its lambda grid, extrapolant and number of replicates from a primary source read with literal quotes. Cook & Stefanski 1994, Stefanski & Cook 1995, Carroll, Küchenhoff, Lombard & Stefanski 1996 and the Carroll et al. book could not be obtained (paywalls; the NCSU mimeo returns a bot wall to every route tried) [MCR §9]. Two expositions by SIMEX authors were read: Carroll & Ruppert's 2002 course notes and Lederer & Küchenhoff 2006. Neither is a primary methods paper, and both state requirements the gap does not meet: "Restricted to classical measurement error", "additive, unbiased, independent in some scale", "error variance, σu2, assumed known" (Carroll & Ruppert); "the measurement error variance ... has to be known or can be estimated by additional validation information" (Lederer & Küchenhoff). The closest gap is a minimum of five noisy distances (D38), so its error is not additive, and the error's variance and structure are what finding 1 leaves open. SIMEX stays blocked until a primary source is read and a validation source for the error exists; that is stated in the results.
- **Replacement: a measurement-error bias analysis by forward simulation, reported as bounding, not correcting.** It answers "if the tracking error had structure E, how much would it move the race coefficients, the LOGO difference and the recovered incidence?", which needs no extrapolation constants. Steps: (1) take the observed positions as the truth; (2) simulate decisions (and with them recoveries) from the MAP fit of the model being examined; (3) add an error of structure E to each player's x and y, recompute the closest defender, the gap, the closing speed and the first events from the perturbed positions; (4) refit with the MAP engine; (5) compare with the fit to the unperturbed simulated data. The method is the "key idea" of SIMEX as Carroll & Ruppert state it ("The effects of measurement error on a statistic can be studied with a simulation experiment in which additional measurement error is added to the measured data and the statistic recalculated"), stopped before the extrapolation step that needs the unobtainable sources.
- Structures, all at each player's per-axis D22 sigma, all compatible with the second-difference bound of finding 1: E1 a per-catch offset; E2 an Ornstein–Uhlenbeck error with the shortest correlation time the bound allows at that sigma; E3 a squared-exponential error with the shortest length scale the bound allows (the roughest smooth error; it is the case in which the closing speed carries the most error). The implementation computes E2's time and E3's length scale by requiring that the perturbation alone gives a variance of the change in recomputed closing speed equal to the observed 1.085 (ft/s)^2 (probe values at the median sigma: 11.0 s and 0.30 s). Alternative (i), sigma overstated, is the unperturbed fit. The four bracket what the data allow; which holds is not identified.
- Replicates: 100 per structure, an engineering bound on run time (§11) like D46's draw budget; each reported mean carries its Monte Carlo se, so whether 100 suffices is visible.
- Pairing (v2.1, N5): in replicate r the decisions are simulated once, from model A's MAP fit on the true (unperturbed) paths, and the recoveries follow from comparing each simulated decision time with the first crossing of the (perturbed or unperturbed) gap; the unperturbed fit of replicate r is shared by the three structures. Fits per data set: A (full data), the first transition at each G\* (full data), and A and B by LOGO (20 fold fits) for the LOGO difference; 24 fits per data set, 4 data sets per replicate (unperturbed, E1, E2, E3).
- Perturbation (v2.1): each player's error is `sigma_k z_k` per axis, with `sigma_k` the player's D22 per-axis sigma at keyframe k and `z` a unit-variance stationary Gaussian process (the v2.1 wording is reconstructed from the quotation "at keyframe k" kept in `docs/decisions.md` D62, because this file was edited in place during implementation and the original sentence was not kept; statistical review m1). **Deviation (implementation, 2026-11-19, before any outcome fit; §17):** `sigma` is the player's median D22 per-axis sigma over the catch's at-risk keyframes, because a stationary error has one variance per catch and a keyframe-varying sigma times a smooth `z` adds roughness that belongs to no structure; on the real positions the median keeps 97.5% of the pooled error variance and moves the calibrated scales by about 2% (D62). The rest of this bullet is unchanged: `z` (E1 constant within the catch, E2 exponential correlation, E3 squared-exponential correlation), simulated over the catch's keyframes plus the one before row 0 (velocities are backward keyframe differences, D31). Positions, backward-difference velocities, every defender's distance, the closest defender, the gap, the closing speed and its two parts are recomputed with the step 3 geometry (`geometry.pair_geometry`). E2's correlation time and E3's length scale are found by root finding so that the variance of the change of the perturbation's closing-speed error over consecutive same-defender at-risk keyframes equals the observed variance of the change in closing speed on those keyframes (1.085 (ft/s)² in the probe; recomputed by the code). **Deviation (implementation, 2026-11-19, before any bias replicate or outcome fit; §17):** "the shortest correlation time the bound allows at that sigma" is applied per player, not as one scale for all players: each player's correlation at one keyframe step makes `sigma² Var(z_{k+1} - 2 z_k + z_{k-1})` equal one common roughness c, and c is found by the root finding above. One pooled scale was calibrated first; the pooled variance is dominated by the heavy sigma tail, which gave 32 s and 0.45 s for every player, an E2 that was practically E1 for typical catches; per player the real positions give 7.1 / 12.8 / 20.7 s and 0.28 / 0.32 / 0.37 s at the 25 / 50 / 75% sigma, close to the probe's values above (D62).
- Misspecified structure (§13.1.5 c): the report puts the three structures side by side and flags their disagreement when the shifts of a reported quantity differ by more than 1.96 Monte Carlo se of the difference (z_0.975, the same reporting convention as the 95% intervals of D49).
- The joint model of gap and decisions (Tsiatis & Davidian; Rizopoulos) would need a gap-path model, i.e. step 4's curve, excluded by D51 (Flag).

## 8. Gate 2 (pre-declared)

### 8.1 Rule

Question (PLAN): does the race model beat a baseline without time-varying covariates out of sample (LOGO)? Model A against model B (§5.1–5.2), primary definition.

- Metric: leave-one-game-out log score of each held-out catch, `log p(T_i, cause_i | covariate path, data_-g)`, the sum over its rows of the log multinomial probabilities, averaged over posterior draws at the catch level (`log mean_s prod_j p_s(y_ij)`, D47), with the held-out game's effect drawn from the population. The log score is strictly proper (Gneiting & Raftery 2007); the one-step-ahead conditionals are what both models predict, and no covariate value after a competing event is needed (Heyard et al. 2020, [MCR §7]). Censored catches contribute their survival rows.
- Rule: A passes if the summed per-game difference Δ = Σ_g (A − B) exceeds 4 and exceeds t_0.975,9 = 2.262 times the se of the paired per-game difference (Vehtari et al. 2017 eq. 23, 10 games). Why 2.262 and not D44's 1.96: the se is estimated from 10 per-game differences, and the CV-FAQ's normal approximation is conditioned on "the number of observations is larger than 100" (review m1); the t quantile with 9 degrees of freedom is the standard small-sample counterpart (inference). Reported with it: per-game differences, the number of games A wins, the catch-level se (n = 2,858 per-catch differences; optimistic because catches of a game share conditions), and the caveats on this se (CV-FAQ, Bates et al., Sivula et al., [MCR §7]).
- Secondary metrics (reported, not in the rule): per-row multiclass Brier score; per-cause decomposition of Δ; relative improvement over the baselines-only null (Heyard et al.).

### 8.2 Outcomes (review M3)

Declared now, evaluated in this order:

1. **Inconclusive (convergence)** if any of the 22 NUTS fits (A and B; full data and 10 folds) fails the D46 protocol. One divergent fold therefore cannot turn into "the race does not predict".
2. **Inconclusive (rule not calibrated)** if the null simulation (§13.1, 100 seeds, MAP engine) passes A over B in 6 or more seeds, **or if V4 fails** (§6.2, v2.1 N1). The rule's nominal false-pass rate is at most 0.025 (one-sided t); P(X ≥ 6 | 100, 0.025) = 0.040, and a true rate of 0.10 would be caught with probability 0.94 (0.77 at 0.075, 0.38 at 0.05) [computed with `scipy.stats.binom`]. 6 is the smallest k with P(X ≥ k | 100, 0.025) ≤ 0.05 (k = 5 gives 0.106); 0.05 is the family rate used for every pre-declared simulation consequence in this design (as `tests/test_closing_model.py`); the implementation computes k from these two numbers instead of storing 6.
3. **Pass** if the rule holds; **fail** otherwise.

The MAP engine's LOGO difference is reported for every outcome. If the outcome is inconclusive, the MAP result is reported as the secondary engine's answer and does not turn the outcome into a pass or a fail. A fail is reported with the simulated power at the step 4 reference effect (§13.1), so that a fail with little power is visible as such. If the gate fails or is inconclusive, steps 6–7 use model B (whose probabilities from the catch are valid, §10) and the first-event analysis; A is not re-specified.

### 8.3 Interpretive label: "race signal" (review B1)

A pass of A over B is compatible with the receiver's own commitment predicting its own stamp. Declared now:

- **Lag L from D29's data, not chosen:** the shot gather precedes the release by up to 14 frames (5% quantile of gather minus release, D29), the pass wind-up by about 12; L = ceil(14 / 2.5) = **6 keyframes** (0.6 s). In A_L6 the race terms of row j are those of row j − 6 for j ≥ 6, and their row-0 values for j < 6, so A_L6 adds nothing to B in the first six rows (where the catch-and-shoot releases sit: shoot events 72 and 100 at rows 4–5).
- **Label rule:** "race signal" requires the gate to pass (§8.1–8.2) **and** A to beat B by the same rule under the commit definition (D29, shots timed at the gather) **and** A_L6 to beat B by the same rule. Otherwise a pass is labelled "predictive; compatible with anticipation". If the anticipation simulation (§13.1) awards the label in 6 or more of 100 seeds, the label is not awarded on the real data whatever the real result ("predictive; anticipation not excluded by the lag rule"). If V4 fails (§6.2), the label is not awarded either (v2.1, N1). A label fit (commit pair, A_L6) that fails the D46 protocol leaves the label not awarded.
- **B_rec** (§5.3) is compared with A by the same score, reported: if B_rec scores at least as well as A, the report states that the receiver's own kinematics predict as well as the race covariates.
- B\* is reported the same way: if A beats B but not B\*, the gain is the average closing over time, not the observed race.

## 9. Events per parameter

Events per cause at risk: dribble 1,036, pass 981, shoot 572, other 145, drive 106; `recovered` 487–769 (§1). Per cause, model A has 8 at-catch coefficients + 1 missing indicator + 2 race coefficients (+3 in the spline sensitivity), a walk, and three partially pooled group effects (14 + 5 + 10 levels). Drive: 106 events for 11 non-intercept coefficients, 9.6 per coefficient before the shrunk terms (Pate et al. 2023's per-sub-model count); de Jong et al. 2019's EPV_m = 106 / (5 × 11) = 1.9. Both are at or below the rule of 10, which the sources call too crude in either direction (van Smeden et al. 2019; Riley et al. 2019; Pate et al. 2023), and de Jong et al. recommend penalisation for multinomial models [MCR §5]. Hence hierarchical shrinkage and no further covariates; drive and `other` coefficients are reported with this caveat. B\* adds 2 and B_rec 3 coefficients per cause. The second transition's drive equation (6–34 events) is not interpreted (§4.4).

## 10. Outputs for steps 6–7

1. Per catch and row: posterior draws (thinned to min bulk-ESS, D48) of the five cause-specific hazards and of survival, from the full-data fit and from the held-out fit of its game (the held-out values are the ones step 6/7 regressions may use without double use of the data).
2. PLAN output 2 (§4.4): per tenth after the catch, by context, the probabilities of shot, pass, drive (and dribble, other) made from `open`, of "advantage lost" (recovered first), and of the decisions after recovery, with the time-zero component, at each G* of the grid and later at G\*_ACB; model-free Aalen–Johansen curves next to them.
3. From model B + time-zero: probabilities from the catch by context (`CIF_k(t) = sum_{s<=t} S(s-1) h_k(s)`, Putter et al. / Heyard eq. 11), valid because B uses only time-fixed covariates.
4. From model A: (i) the hazard surface `h_k(j, g, r | context)` with intervals, on a grid of the observed g and r quantiles (5/25/50/75/95%, D49's quantile convention extended to the tails, Flag); (ii) conditional curves "if the gap followed path p" for observed path quantiles, labelled as conditional on the path. No unconditional probabilities from A (no gap after a decision; no path model, D51). Landmark predictions are left to step 7, which defines the waiting window (Cortese et al. 2013; Putter & van Houwelingen; [MCR §6]).
5. Intervals: every curve carries the NUTS new-game interval (D49) and, from the MAP engine, the per-game pairs-cluster bootstrap interval (§10.1).

### 10.1 Per-game cluster bootstrap (PLAN "intervals per bootstrap per partit")

Resample the 10 games with replacement (pairs cluster bootstrap; a game drawn twice enters as two distinct game levels), refit with the MAP engine every model whose curves are reported (time-zero, B, A, the first-event models at each G*), and take percentile intervals. B = 999: Cameron, Gelbach & Miller's "the recommended B = 999 or higher" [MCR §9.5]. Caveats stated with the result, from the same source: with "few (5-30) clusters" standard methods over-reject, and percentile intervals, unlike bootstrap-t, have no asymptotic refinement; their setting is OLS tests, not curves from a hierarchical multinomial model. With 10 games the bootstrap interval is therefore reported next to the new-game interval, not instead of it. This resolves for step 5 the deviation step 4 recorded (D49): the PLAN's bootstrap is run, with its limits stated.

## 11. Compute

Synthetic timing probe of the full specification (review M6), `plans/probe_scripts/step5_timing_full.py`, outputs `step5_timing_full.out`, `step5_timing_full_target0975.out`, `step5_timing_full_seed0_target0.95.json` and `step5_timing_full_seed0_target0.975.json` (v2 cited a non-existent `step5_timing_full_seed0.json`; corrected in v2.1, N3). Design: the real covariate paths of the 2,858 at-risk catches (all 11 covariates of model A, the real zones, preceding actions and games); outcomes drawn sequentially so that a catch leaves the risk set at its simulated event; true baselines set to the descriptive per-row logit hazards by cause (binned outcome counts, no model fit), true coefficients N(0, 0.25), zone sd 0.4, preceding sd 0.3 and game sd 0.02 (a group sd near 0, the D52 funnel case). Because simulated decisions do not stop at the real path end, paths are extended past their last observed row by carrying that row forward (timing only). Result: 24,385 rows, 2,858 events (none censored), event rate 11.7% per row against the real 10.5%.

Measured (one machine, 14 cores; outputs `step5_timing_full.out` at target 0.95 and `step5_timing_full_target0975.out` at 0.975):

| Fit | Wall time | Diagnostics |
|---|---|---|
| NUTS, model A full spec, all rows, 4 × (1,000 + 1,000), target 0.95, dense globals, everything non-centred | 363 s (VI initialisation 7 s; about 6 cores busy) | **1 divergence**; max split R-hat 1.004; min ESS 1,011; mean 159 leapfrog steps; 52 of 55 coefficient 95% intervals cover the truth |
| Same at target 0.975 (what the D46 protocol does after a divergence) | 388 s | 0 divergences; max split R-hat 1.006; min ESS 850; mean 175 leapfrog steps; 52 of 55 cover |
| MAP (LAML + Fellner–Schall), model A, all rows | 20.4 s (140 outer iterations, 334 Newton steps; about 2 cores) | converged |
| MAP, model B, all rows | 18.4 s | converged |
| MAP, model A, one LOGO training set (9 games) | 9.2 s | converged |
| MAP vs NUTS (0.975 fit) | — | all 55 fixed coefficients inside the NUTS 95% interval (max |difference| 0.36 posterior sd); walk and zone sds inside; 2 of 10 preceding/game sds outside (MAP at the boundary 0, true values 0.3 and 0.02) |

So the full specification fits in about 6 minutes per pass, and needs one restart (12.5 minutes in total) when the first pass diverges, as here: one divergence at 0.95 on synthetic data with a near-zero game sd is the D52 risk seen again, and the protocol's restart removed it. The diagnostics above are NumPyro's split R-hat and ESS, not the rank-normalised and tail versions of D46; they show feasibility, not a protocol pass. The prototype MAP engine printed RuntimeWarnings from `np.linalg.slogdet` ("divide by zero", "overflow", "invalid value"). v2 called them overflow at early iterations; that was inaccurate (v2.1, N2): the verification's instrumented rerun found that all 338 `slogdet` calls returned sign +1 and a finite log-determinant, that a Cholesky factorisation succeeded at every call, and that 2 Σ log diag(L) matched `slogdet` to 1.5e-11; the warnings are floating-point status flags raised by the Accelerate LAPACK on valid results, and the probe's MAP numbers are valid. The implementation computes log |H| as 2 Σ log diag(L) of a Cholesky factor L and fails the fit when the factorisation raises `LinAlgError` or the diagonal is not finite and positive; RuntimeWarnings are never the failure signal. Test §13.1.6 covers the iteration and the failure path. v1's 78 s came from a model without game and preceding-action effects, without at-catch covariates, with a 23.5% event rate and without person-period exit (review M6); it is withdrawn.

Budget (wall time, 14 cores; the per-fit times are the synthetic measurements above, so the budget is an estimate):

| Stage | Fits | Per fit (measured, synthetic) | Wall time |
|---|---|---|---|
| NUTS: gate (22), label (commit A/B 22, A_L6 11), B\* and B_rec (22), first-event models (6 full + 30 first-transition folds), time-zero (11), sensitivities (13 full + S5 pair 22; v2.1 count below) | 159 | 6.1 min per pass, 12.5 min with one restart; 2 fits in parallel (each uses about 6 cores) | 8–17 h |
| NUTS integration seeds (3 seeds × null 20 + power 20 fold fits) | 120 | as above | 6–13 h |
| NUTS recovery coverage (§13.1.1, 3 seeds × model A full data; v2.1, N5) | 3 | as above | 0.2–0.6 h |
| MAP bootstrap: 999 resamples × 9 fits (time-zero, B, A, 2 transitions × 3 G\*) | 8,991 | about 20 s; 7 processes × 2 cores | about 7 h |
| MAP simulations: 100 seeds × (110 fold fits + 1 truth fit), plus 100 recovery fits | about 11,200 | 9.2 s per fold fit, 18–20 s per full fit | about 4 h |
| MAP bias analysis (v2.1, N5): 100 replicates × 4 data sets (unperturbed, E1, E2, E3) × 24 fits (A, first transition at 3 G\*, A and B by LOGO), plus the position recomputation | 9,600 | 9.2–20 s | about 4–5 h |
| Per-fold episode rebuild (m2; `fit_episode_parameters`, reused from step 4's cache `closing/logo` when present) | 10 rebuilds | minutes when not cached | < 0.5 h |
| Total | | | about 30–47 h, against step 4's 30 h |

v2.1 (N5): v2's total (26–42 h) omitted the NUTS recovery-coverage fits, the paired unperturbed fits and the LOGO difference of the bias analysis, and the per-fold episode rebuild; they are added above. The sensitivity count is 13 (S1 1, S2 2, S6 1, S7 1, S8 1, S9 1, S10 1, S12 3, S13 2: time-zero and B refitted), not 12. The upper end still assumes at most one restart per NUTS fit and no draw extension; step 4 needed both (D52), so a longer run is possible and is not a reason to shorten any stage. The estimate is replaced by the measured time of each stage as it runs; no stage is shortened after seeing a result.

## 12. Sensitivity analyses (pre-declared, full data, NUTS)

S1 defender/receiver split of the closing speed (descriptive, §7.2); S2 race terms lagged by 1 and 2 keyframes (descriptive only, carried over from v1: the two shortest lags on the keyframe grid, no claim rests on them; the label uses L = 6, §8.3); S3 commit definition (also in the label rule, with its own LOGO pair); S5 assigned-at-catch gap, fitted on catches with an assigned defender, A and B compared on the same rows, and A and B also scored on the excluded rows (review m10); S6 Franks gap; S7 `action_risk`; S8 `risk_touch_end_censored`; S9 censored recoded as `other`; S10 penalised-spline form of g; S11 prior power-scaling (D45); S12 second transition with log(1 + time since recovery), at each G\* of the grid (3 fits); S13 row-0 decisions moved to the time-zero class (§5.6): the time-zero component and model B are refitted (B on rows from row 1, delayed entry, the clock unchanged), 2 fits. Measurement error: the bias analysis of §7.3 (MAP).

## 13. Test plan (tests check behaviour, not tuned to pass)

### 13.1 Simulation studies (MAP engine, 100 seeds each; NUTS on 3 seeds of the null and of the first power process as an integration check)

All on the real covariate paths, zones, preceding actions and games of the full-data person-period rows (episode parameters fitted on all ten games: simulated outcomes are defined on one set of paths, so the per-fold rebuild of §2 is not repeated inside a simulation; Flag); outcomes simulated; catches leave the risk set at their simulated event; a catch whose real path ends first is censored there (no fabricated covariates; the censoring depends on the real decision, which is independent of the simulated one given the covariate path, so censoring is independent; it lowers the number of events below the 2,858 the uncensored timing probe had, so power estimates are conservative). v2 gave "about 1,600" events without a computation (verification N4); the number of simulated events and censored catches is computed and reported for every process and seed instead.

Every simulation truth and count has a stated source (v2.1, N4):

| Number | Source or derivation |
|---|---|
| 100 seeds per MAP process, 100 bias replicates | engineering bound on run time (§11), each reported mean with its Monte Carlo se |
| 3 NUTS seeds (null, first power process, recovery coverage) | engineering bound on run time: one seed of the null and power processes is 40 NUTS fold fits, about 2–4 h (§11) |
| 6 of 100 (null and label consequences) | smallest k with P(X ≥ k \| 100, 0.025) ≤ 0.05 (§8.2) |
| truth of the null, power and anticipation processes | the MAP fit of model B on the real data (as v2) |
| -0.146 per sd | step 4 reference value (D52), applied per sd of the model's own race covariate, i.e. as the coefficient of the standardised log(1 + g) (a reference size, not a prior) |
| `delta_k` in the second power process | the same -0.146 per sd of the standardised closing speed: D52 has no closing-speed coefficient, so this is a **declared grid point** (the only hazard effect size this project has measured, transferred to the second race term), not an estimate |
| recovery truths | below |

1. **Recovery (V4):** truths with stated sources (v2.1, N4, replacing v2's "drawn as in the timing probe", whose N(0, 0.25), 0.4 and 0.3 had no source; those values stay only as what the timing probe of §11 used, with no inferential role): (a) baselines: for each cause, the descriptive per-row logit hazard log(e_kj / n0_j) (e_kj events of cause k on row j, n0_j at-risk rows of row j without an event; outcome counts, no model fit) on the finest pooling with a finite logit: rows grouped from row 0 upward into the shortest consecutive runs that contain at least one event of that cause, the last run absorbing every later row; (b) fixed coefficients: a declared grid {0, +0.146, -0.146} (no effect, and the step 4 reference size of D52 in both directions), assigned to (cause, coefficient) pairs by cycling through the grid in cause-major order; (c) group sds: per group (zone, preceding action, game) and cause, the method-of-moments between-level sd of the descriptive logit, sqrt(max(0, Var_levels(log(e_kl / n0_l)) - mean_levels(1/e_kl + 1/n0_l))) over levels with e_kl ≥ 1 (the delta-method sampling variance of a log ratio of counts; a truth of 0 is the boundary case of D52), and the group effects of each seed drawn from N(0, sd²) and projected to zero sum. Fit A on 100 seeds with MAP; MAP estimates unbiased (two-sided t-test over seeds of the error standardised by the Laplace se, Bonferroni over coefficients at family rate 0.05); on 3 seeds, NUTS intervals cover the truths at the Bonferroni-adjusted family rate (as `tests/test_closing_model.py`).
2. **Null (type-I error of the gate):** truth = the MAP fit of model B on the real data (a parametric bootstrap under "no race effect"; B is the baseline, so this reveals nothing about A). Fit A and B on each simulated data set by LOGO; count passes of the §8.1 rule. Consequence: §8.2 outcome 2.
3. **Power:** truth = B's fit plus `phi_k` equal to the step 4 reference value -0.146 per sd of the gap (D52, a reference value, not a prior; D51) for every decision cause with `delta_k` = 0, and a second process with `delta_k` = -0.146 per sd of r and `phi_k` = 0 (declared grid point, table above). Pass rate reported.
4. **Anticipation (review B1.4; window rule changed in v2.1 after the verification note on B1):** truth = B's fit (hazards do not depend on g or r); then, in the W keyframes before each simulated decision of cause k (leads 0, …, W − 1, lead 0 being the decision row's own start keyframe), the receiver part and the defender part of r are shifted by their observed event-aligned excess (for each cause and lead, the mean of each part on the rows that lead before a real decision of that cause minus its mean on all at-risk rows at the same row index; descriptive, from the real rows of all ten games, the same data the truth is fitted to), and the gap is moved consistently (gap change = -r × 0.1 s, accumulated over the window). W is drawn independently for each simulated decision from D29's empirical distribution of shot gather-to-release leads (release frame minus gather frame of every shot with both, converted to keyframes as ceil(frames / 2.5)), including its tail; v2's fixed W = 6 = L could not, by construction, reach A_L6's lagged terms, so the label test measured only A_L6's null false-pass rate (verification note B1). The shot lead distribution is the only measured preparation lead (D29: pass wind-up "about 12 frames" from a median profile, drive preparation not measured), so it is used for every cause (Flag). A lead with no real decision of that cause at that lead or a row index without at-risk rows gets excess 0. The catch table (gap and approach speed at row 0, B's view of the start) is rebuilt from the shifted rows, so A and B share the shifted starting state (§17.1). Count passes of A over B, of A_L6 over B, and of the full label rule (with the commit timing simulated by moving each simulated shot's stamp to the start of its anticipation window; a shot whose window starts before row 0 is decided at or before the catch under the commit definition and leaves that risk set). Consequence: §8.3.
5. **Measurement error (replaces v1's SIMEX test):** (a) on a linear regression with classical error of known variance, the forward-simulation bias analysis reproduces the known attenuation factor (Carroll & Ruppert's "Slope is attenuated by the factor λ", [MCR §6]) within Monte Carlo error; (b) the E2/E3 calibration returns a perturbation whose recomputed closing-speed change variance equals its target within Monte Carlo error; (c) under a misspecified structure (truth E3, analysis E1) the report states the difference instead of passing silently.
6. **MAP engine:** the Fellner–Schall iteration does not decrease lr by more than the tolerance at any step on the synthetic recovery data (reported if it does: the source's guarantee does not hold exactly, §6.2); on a Gaussian random-intercept model the MAP variance equals the REML-type closed form of the balanced one-way layout.

### 13.2 Unit and integration tests

1. CIF arithmetic: with constant hazards the discrete CIF equals `h_k/H (1 - (1 - H)^t)`; CIFs sum with survival to one at every t; time-zero plus hazard probabilities sum to one with "still holding the ball" at every t; first-event and second-transition occupation probabilities sum to one at every t.
2. Person-period construction: one event per catch on its last row; censored catches have no event; the D40 rule through `closing_data.live_ball_rows` (identity with step 4's risk set on the same cache).
3. First events: `recovered` is on row j only if the gap at row j + 1 is ≤ G* and every earlier gap > G*; a decision on row j wins the tie; catches with g_0 ≤ G* start `contested`; second-transition rows start at the entry row.
4. Causality: perturbing positions after row j leaves every hazard covariate at rows ≤ j unchanged (D31's test), including the lagged A_L6 terms and the B_rec kinematics.
5. Carry-forward of missing values never uses later rows.
6. Spec identities: B is A minus the race columns; B\*, B_rec and A_L6 differ from B only by their declared columns; the defender part plus the receiver part equals r.
7. LOGO: training data never contain the held-out game; episode parameters of the held-out game are rebuilt with `fit_episode_parameters` on the other nine (review m2); covariates standardised with training statistics; the held-out game maps to the unseen slot; the horizon is computed from training folds only (D47's test, extended).
8. Held-out score: equals the sum of row log probabilities averaged at the catch level; the new-game integration checked against quadrature on a toy example (D47's test), for both engines.
9. Zones: `backcourt` maps to the unseen slot (deviation, §17.1: the missing slot, population mean in both engines).
10. Cache keys: step 5's code digest is separate from step 4's (`closing_report.code_digest` must not change); adding step 5 modules must not invalidate step 4 checkpoints.

## 14. Decisions still needing the user

None. Everything above is decided by the user's decisions of §0, by a cited source, by a number computed from data, or by an engineering bound labelled as such. Two items are conditional by design, not open: G\*_ACB arrives from step 6 (§4.3), and SIMEX stays blocked until a primary source can be read (§7.3).

## 15. Notes that affect other documents

- `docs/design/PLAN.md` updated: step 5 row (no attractor; recovered first event; G* grid and G\*_ACB from step 6; engines; bootstrap), novelty paragraph narrowed (Cervone et al. 2016 compare with constant hazards, their Table 1), gate 2 outcomes and label, step 10 persistent-error test.
- `docs/research/methods_advantage_race.md`: novelty claim superseded. `docs/research/methods_competing_risks.md`: §8's Cervone statement corrected; §1's "intermediate state, not a competing risk" superseded; §9 added.
- `advantage-race/docs/decisions.md`: Flag on D42 added (code digest unchanged, §0).
- `advantage-race` git state: nothing in `src/` or `tests/` changed; nothing committed.

## 16. Changelog v1 → v2 (review finding → resolution)

| Finding | Resolution | Where |
|---|---|---|
| B1 gate can pass through anticipation | Adopted: label "race signal" needs pass under the commit definition and with race terms lagged L = 6 keyframes (from D29's 14-frame gather lead); B_rec comparator; anticipation simulation over 100 seeds with a pre-declared consequence | §5.3, §8.3, §13.1.4 |
| B2 misread of Putter; output 2 dropped | Adopted (user decision 1): recovered as competing first event + illness–death second transition; G* grid with honest source status; G\*_ACB from step 6; primary for output 2, secondary for gate 2, with evidence | §4 |
| M1 finding 1 overstated, not new | Adopted: cites D19/D21/D23; three-way ambiguity; roughness bounds computed (OU ≥ 11.0 s, SE ≥ 0.30 s); velocity bound conditional, "no correction" withdrawn; D52 band effect in the Flag | §1, decisions.md Flags |
| M2 SIMEX mis-specified | Primary SIMEX sources not obtainable → SIMEX blocked (user rule); replaced by a forward-simulation bias analysis on positions under data-compatible structures, labelled bounding | §7.3, MCR §9.3 |
| M3 gate decided by the sampler | Adopted: pass / fail / inconclusive (convergence); parameterisation declared from synthetic data; MAP secondary reported for every outcome | §6.1, §8.2 |
| M4 horizon ambiguous | Adopted third reading; row 29 computed and recorded; per fold from training data | §2 |
| M5 tests lack error rates, power, anticipation | Adopted: 100 seeds per process on MAP, 3 NUTS seeds each; binomial consequence for the null and the label; power at the step 4 reference effect; bias-analysis tests | §13.1 |
| M6 timing not representative | Adopted: full-specification synthetic probe with real event rate, person-period exit and a near-zero group sd; measured times | §11 |
| M7 time-zero learns from receiver motion | Adopted: receiver part excluded; boundary sensitivity S13; commit counts (84) recorded | §5.6 |
| m1 multiplier | Adopted 2.262; catch-level se and games won reported | §8.1 |
| m2 D37 refit in LOGO | Adopted, with a test | §2, §13.2.7 |
| m3 row-0 gap transform | Adopted log(1 + g_0) in A and B; collinearity at row 0 stated | §5.1 |
| m4 missing indicator | Adopted: not interpreted | §5.1 |
| m5 straw-man alternative | Adopted: v1's "not frequentist MNLogit with fixed effects" removed; the real alternative (penalised MNLogit with Laplace smoothing selection) is now the secondary engine | §6.2 |
| m6 Cervone statement in MCR | Adopted: corrected against Table 1; PLAN and methods_advantage_race novelty narrowed | MCR §8, §9.2; PLAN |
| m7 B\* not estimable | Adopted linear-in-time interaction | §5.3 |
| m8 `other` | Adopted: not interpreted | §3 |
| m9 r data-suggested | Adopted: disclosed | §5.1 |
| m10 S5 subset | Adopted: same rows, plus scores on excluded rows | §12 |
| m11 backcourt | Adopted: unseen slot by a declared rule (outside the frontcourt population) | §2 |
| Decision 13 (step 4 error model) | Flag recorded (digest check first); step 10 test added to PLAN | §0, decisions.md, PLAN |
| Decision 14 (engine) | NUTS primary + MAP secondary with LAML/Fellner–Schall, justification and agreement criteria V1–V4 | §6 |
| Decision 8 (bootstrap) | Run on MAP, B = 999 (Cameron et al.), with few-cluster caveats; resolves the PLAN deviation for step 5 | §10.1 |

## 17. Changelog v2 → v2.1 (verification `plans/verify_step5_design_v2.md`)

Written before any step 5 code and before any model was fitted to the real outcomes.

| Item | Resolution | Where |
|---|---|---|
| N1 (V4 failure left gate branches open) | V4 failure ⇒ gate outcome 2 "inconclusive (rule not calibrated)" and the race-signal label not awarded; power reported as from a non-validated engine | §6.2, §8.2, §8.3 |
| N2 (slogdet warnings misdescribed) | Corrected: spurious status flags on valid results; implementation uses Cholesky log-det and fails on `LinAlgError` or a non-finite or non-positive diagonal, never on warnings | §11 |
| N3 (stale references) | Timing JSON file names corrected; PLAN gate paragraph lists the four outcomes; MCR §9.5 points to design §10.1 | §11, `docs/design/PLAN.md`, MCR §9.5 |
| N4 (unsourced or unlabelled numbers) | Source table for every simulation truth and count; recovery truths replaced by descriptive baselines, a declared coefficient grid {0, ±0.146} and method-of-moments group sds; second power process labelled a declared grid point; "about 1,600" removed (computed per run); 3 NUTS seeds labelled an engineering bound; V3's reuse of the CV-FAQ rule stated; the choice of 6 stated; S2 lags labelled descriptive | §6.2, §8.2, §12, §13.1 |
| N5 (budget omissions) | NUTS coverage fits, paired unperturbed fits, LOGO difference of the bias analysis and per-fold rebuild added; 13 sensitivity fits; total about 30–47 h | §7.3, §11 |
| Note on B1 (anticipation window equal to L) | Window lengths drawn per simulated decision from D29's empirical shot lead distribution, tail included | §13.1.4 |
| Note on B2 (step 6 estimator not frozen) | Step 6's G\*_ACB estimator written here and frozen | §4.3 |
| Simulation paths | Simulations use the full-data rows; the per-fold episode rebuild is not repeated inside a simulation (Flag) | §13.1 |
| Implementation deviation (before any outcome fit; was labelled a clarification, corrected after statistical review m1) | Bias-analysis perturbation uses each player's per-catch median sigma (stationary error) instead of the sigma at each keyframe; real-data evidence that it is immaterial in D62 | §7.3 |

### 17.1 Changes after the implementation reviews (`plans/review_step5_impl_stats.md`, `plans/review_step5_impl_eng.md`), 2026-11-19

Written before any model was fitted to the real outcomes and before any real-data stage ran. Each change is recorded in `advantage-race/docs/decisions.md` with its reason.

| Item | Change | Where |
|---|---|---|
| Stats M1 | A failed MAP recovery seed fails V4 (no longer dropped from the t-tests) | §6.2 V4; D58 |
| Stats M2 | The anticipation simulation rebuilds the catch table from the shifted rows, so B sees the shifted row-0 state that A and A_L6 see | §13.1.4; D60 |
| Stats M3 | The §6.2 consequences of a V1–V3 failure (and of V4 for power) are implemented in the generated report | §6.2; D58 |
| Stats M4 | E2 and E3 roughness calibrated per player (one common roughness c), not one pooled scale | §7.3; D62 |
| Stats m1 | Median-sigma change recorded as a deviation with real-data evidence; original wording restored above | §7.3; D62 |
| Stats m4 | `backcourt` maps to the missing (population-mean, effect 0) zone slot in both engines instead of the unseen slot, which NUTS would estimate from the 4 backcourt catches | §2; D55 |
| Eng M2 | `--thresholds` lets step 6 rerun this code unchanged at G\*_ACB; thresholds are in every affected cache key | §4.3; D61, D62, D64 |
| Eng m4, m5 | Held-out rows beyond the training walk use its last value (declared convention, counts reported); Franks carry-forward share declared (2.68% of S6 rows) | §5.1, §12; D54, D57 |
| Eng m6 | The illness–death Aalen–Johansen check of §4.4 is implemented in-sample (pooled and per game); the held-out check covers the open state, the only transition with LOGO fits in §11's budget | §4.4; D56 |
