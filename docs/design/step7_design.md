# Step 7 — the cost of hesitating: pre-registered design, v1.2 — closed for implementation

v1.2 (2026-12-08) applies the final verification `plans/verify_step7_design_v11.md` (N-1..N-5, verifier's texts) and records the user's decisions of 2026-12-08 (§17). v1.1 was a local working copy and is not retained.

v1.1 (2026-12-08) applies the verification `plans/verify_step7_design_v1.md` (READY AFTER FIXES: 0 blockers, 5 majors, 13 minors) with the verifier's correction texts; sources read by the verifier are in `research/verify_methods_step7.md` [VM7]. Changelog in §19. v1 was a local working copy and is not retained.

Written 2026-12-08, before any step 7 code exists and before any outcome (points, makes, turnovers) was looked at against decision time in this step. Step 6's implementation has not delivered its outputs yet (no `value/outputs/` JSON exists under `advantage-race/` on 2026-12-08, checked with `find`), so nothing from step 6's fits has been seen either. Every real-data look taken for this design is listed in §1.2. Method sources read for this design are in `research/methods_step7.md` [M7]; earlier reports are cited as in step 6 ([MCR] `docs/research/methods_competing_risks.md`, [MV3] `research/methods_step6_v3.md`, [EPV] `docs/research/basketball_epv_value.md`).

What this design must not do: reopen the user's decisions of 2026-12-04 and 2026-12-08 (§0.5); change step 5's frozen definitions (catch, decision, commit timing, horizon row 29) or step 6's outputs; use instrumental variables (rejected in the PLAN); choose a specification, a benchmark or a support after seeing an outcome result; give a causal sentence the data cannot carry; leave a threshold without data or a source.

## 0. Inputs that bind this design

1. **PLAN, step 7 row:** "Efectes fixos jugador-partit + sensibilitat Cinelli & Hazlett 2020; dosi-resposta. IV descartada (exclusió dubtosa)". PLAN norms: every parameter estimated and validated or cited; leave-one-game-out (LOGO) for every model; per-game bootstrap; negative results reported; causal language limited to "compatible with".
2. **Step 5 (frozen):** catch episodes, decision definitions (primary = release, `commit_` = gather for shots, `action_`), person-period rows of 0.1 s, the horizon row 29 (2.9 s), the at-catch covariate set of `race_data.time_zero_table`, the race terms log(1 + gap) and closing speed, D28 (decided before the catch), D29 (commit timing), D34 (at-catch against `post_` descriptors), D39/D51 (immortal-cohort curves "for inspection and reference"). Step 5 §7.1: "Step 7 must not read phi_k and delta_k as causal". Step 5 §10: "Landmark predictions are left to step 7, which defines the waiting window".
3. **Step 6 (design v3.5, outputs not yet delivered):** §3.2 and §13 fix what step 7 may read; per-shot sums use scenario L, scenario G beside it; a per-tenth figure from a slope is never a headline; "the pass value is a constant ... any cost of waiting in step 7 comes from the shot, not from the pass" (§17); the DV-e closeout-origin band is a sensitivity (§6.9); only step 6 outcome (a) gives a headline value of space; one set of 999 game resamples from `numpy.random.SeedSequence(seed)` (§15b.11). That rule concerns step 6's derived per-tenth value (gap slope × closing speed × 0.1); E1's per-tenth figure is its estimand in its own unit, not derived from a gap slope.
4. **Scope:** the association between decision time after a catch and the points of the rest of the possession, within receiver and game, its dose-response, its sensitivity to unobserved confounding, and its decomposition through step 6's option values. Not in scope: per-player hesitation costs for step 8 (§17 Q8), any model of why players hesitate.
5. **User decisions taken as given (`plans/STATUS.md`):** (2026-12-04) the defender distance at gather (commit timing) is the main version and release is beside it; the horizon is the possession for shot, pass and drive; the DV-e band is a sensitivity; only step 6 outcome (a) gives a headline; (2026-12-08) no scope cuts.

## 1. Data facts that constrain the design

### 1.1 Descriptive facts (counts and covariates only)

All from `plans/probe_scripts/step7_counts.py` → `step7_counts.out` (2026-12-08) unless stated. No outcome column was read (the script's `ALLOWED` list).

| Fact | Value |
|---|---|
| Catch episodes, games | 3,411 rows in the episodes table (137 columns), 10 games; panel 300,360 rows × 55 (`step7_columns.out`) |
| Commit definition (main) | 612 decided at or before the catch (T := 0); 2,784 at risk and decided; T median 0.48 s among the at-risk (shoot 0.32 s) |
| Release definition (beside) | 553 decided at or before the catch; 2,843 at risk and decided; T quantiles 5/25/50/75/95/99% = 0.08/0.28/0.60/1.12/2.64/4.24 s, max 6.76 s; 119 (4.19%) above 2.9 s |
| Step 5 commit person-period | 2,799 at-risk catches; 18 censored on the last row, 14 of them by a dead ball (as in `race_results.md`) |
| Commit population used here | 3,393 catches not censored with T defined; T == 0 for 612; T ≤ 2.9 s for 3,278 (the primary population, §4); T quantiles 5/25/50/75/95/99% = 0/0.08/0.36/0.88/2.48/4.12 s |
| Receiver × game cells | 199 receivers, 224 cells; catches per cell median 14 (5–95%: 3–29, max 41); 220 cells with ≥ 2 catches hold 3,389 catches; 4 singletons; 174 receivers play one game, 25 play two |
| Variance of T inside cells | total sd 0.852 s; within-cell share of the variance 0.896, within-cell sd 0.806 s; for T ≤ 2.9 s: share 0.892, sd 0.587 s; for T > 0 only: share 0.869, sd 0.817 s |
| At-catch covariates and T | n = 3,375 with covariates; within-cell R² of T on all at-catch covariates 0.058 (residual sd 0.783 s); partial R² of T: log(1 + gap at catch) 0.0017, shot clock 0.0037, defender part 0.0000, pass distance 0.0010, zone group 0.0228 |
| Possessions | 1,266 possessions with a catch; catches per possession {1: 390, 2: 309, 3: 229, 4: 160, 5: 92, 6: 42, 7: 24, 8: 11, 9: 4, 10: 3, 12: 2}; 3,003 catches share their possession with another catch; 481 (possession, receiver) pairs with ≥ 2 catches hold 1,031 catches |
| Landmark rows (commit, rows 0..29) | at risk by row: 0: 2,799; 1: 2,636; 2: 2,285; 3: 1,983; 5: 1,433; 10: 792; 15: 462; 20: 276; 25: 177; 29: 122; 23,988 stacked rows; gap quantiles 5/25/50/75/95/99% = 2.11/3.97/5.70/7.65/12.04/16.02 ft; closing speed −3.54/−0.28/1.43/3.77/8.85/12.93 ft/s |
| Post-catch defence and T | correlation between T and the change in log(1 + gap) from the catch to the last at-risk row: −0.263 |
| Defender × game cells | 226, median 15 catches |
| Decision by T band (commit; counts) | T = 0: dribble 280, drive 167, other 31, pass 50, shoot 84; (0, 0.5]: 432, 66, 53, 486, 389; (0.5, 1]: 260, 16, 44, 196, 99; (1, 1.5]: 141, 7, 33, 103, 20; (1.5, 2]: 90, 7, 3, 79, 2; (2, 2.9]: 64, 5, 3, 65, 3; > 2.9: 49, 5, 8, 52, 1 |
| Per game | 303–397 catches; 20–24 cells with ≥ 2 catches |
| Primary design matrix (`step7_sims.out`) | 3,278 catches, 28 columns after within-cell demeaning (T, nine at-catch covariates, a missing indicator, zone and preceding-action dummies); landmark design: 20,162 rows of 2,666 catches (T ≤ 2.9 s, rows 0..29) |

What these facts decide. (i) Nine tenths of the variance of T is inside receiver × game cells, so the within-cell design keeps most of the information. (ii) At-catch covariates explain 6% of T inside cells; the zone is the strongest of them, the gap at the catch one of the weakest: under Cinelli & Hazlett's warning against weak benchmarks [M7 §1.3], the gap is not the benchmark that carries the sensitivity argument (§7). (iii) Shots are almost all decided within 1 s; late decisions are passes and dribbles. A cost of waiting can therefore come from the change of option (fewer shots) as well as from the decay of the option itself (§3.4). (iv) Catches of one possession share their outcome: the game is the cluster for all inference (§8). (v) With ten games, inference uses few-cluster methods (§8.2).

### 1.2 Looks taken before this freeze (forking paths)

No real outcome was tabulated against decision time, by player or by any covariate in this step.

| Look | What was seen | What it could have influenced |
|---|---|---|
| **2026-10-26 exploratory probe** (`research/probe_scripts/deep_A/d6.py`, `build_D.py`): OLS of `chancePts` on hold time (touch duration clipped at p99) with gap, zone, hoop distance and shot clock, player and player-game fixed effects, 2SLS with pass-speed, pass-distance and gather instruments, Sargan test, game bootstrap | the figure carried into the PLAN: "cada segon amb la pilota ≈ −0,05 punts/possessió (robust a efectes fixos jugador-partit)"; its output file was not found and the probe was not rerun | the PLAN's choice of a player-game fixed-effects estimator and the rejection of IV; here only as one point (−0.05 per second) of the simulation grid (§12). This design differs from it in the decision time (commit timing, step 5's), the outcome (possession, not chance), the population (step 5's catches), the cells (receiver × game) and the inference (§8). It is an outcome look and it is the reason a "detected" sentence here can be no stronger than (a) of §8.3 |
| Step 5 results (`advantage-race/docs/race_results.md`, read 2026-12-08) | decision hazards against gap and closing speed (gate passed, A−B 67.4 against threshold 27.1, 9/10 games; B_rec beats A by 202.6; +52 of the gain from shoot); no points | that receiver kinematics anticipate the decision (B_rec), so they enter the landmark model only as a sensitivity (§6.2) |
| Step 6 design facts (`docs/design/step6_design.md` §1.1) | ten-game drive, closeout and shot counts; league marginal outcome totals already declared there | nothing new |
| This design's probes: `step7_columns.py` (column names), `step7_counts.py` (§1.1), `step7_sims.py` and `step7_wild.py` (synthetic outcomes only on the real T, cells, possessions and covariates, §12.1) | §1.1 and §12.1 | the population, the support, the benchmarks, the choice of the wild cluster bootstrap-t (§8.2) and the expected power |

Status of each choice: **fixed before any look by a source or a prior step**: decision definitions, horizon, at-catch covariates, race terms, cluster = game, LOGO scoring (step 5's per-game held-out log score). **Fixed after the counts and synthetic looks above, before any outcome look**: the support T ≤ 2.9 s, the inclusion of T = 0, the benchmarks, the classifying test, the outcomes of §8.3 and their sentences, the held-out direction Σ d_g > 0 as the LOGO condition (after the synthetic looks; verifier M-1).

### 1.3 Status of the statements in this document

| Status | What |
|---|---|
| **Verified by an executed probe** (output file next to the script) | every count of §1.1; the simulation tables of §12.1 |
| **Derived here** | the within-cell estimator through the per-game cross-products (§6.1); the LOGO score of within-cell contrasts (§8.1); the score form of the wild bootstrap for one coefficient (§8.2); the bootstrap of the bias-adjusted estimate (§7.3); the mechanism decomposition (§3.4) |
| **Cited from a source that was read** | Cinelli & Hazlett 2020 and Cameron, Gelbach & Miller 2008 [M7]; landmarking, Cervone's EPV martingale, He et al., the working-paper version of Cameron et al. [MCR, EPV, MV3, quoted in M7 §3] |
| **Read in code, not executed** | `race_data.person_period`, `time_zero_table`, `race_simulation.gate_rule` and `calibration_threshold`, `value_report.streams` / `resamples`, `value_outputs.shot_value` and the REQUIRED keys of the step 6 outputs (the step 6 code is being fixed by another agent; key names may change, §16b.6) |
| **Assumed, with the check that will be run** | no unobserved confounding given cell and at-catch covariates (the causal reading only; §7 measures how much would matter); that the commit frame is measured without error that depends on the outcome (§10) |
| **Not known until the real fits** | every outcome result. No power statement is a result |

## 2. Standard method and what is done here

The question "how many points does an extra tenth of a second before deciding cost?" is a dose-response question about a continuous, non-randomised exposure with repeated measures per player. The standard toolkit in observational econometrics is a regression with unit fixed effects (here receiver × game), cluster-robust inference at the level where outcomes are dependent (the game, because possessions and games share outcomes), a flexible dose-response (spline), and a sensitivity analysis to unobserved confounding; Cinelli & Hazlett's partial-R² framework is the one built for OLS [M7 §1]. With ten clusters the cluster-robust t can over-reject and the wild cluster bootstrap-t with the null imposed is the method with refinement [M7 §2] and the restricted wild cluster bootstrap (WCR) is the recommended default (MacKinnon, Nielsen & Webb 2023 [VM7 §2]). In basketball the closest precedent is Cervone et al.'s EPV, which shows that the change in expected value along a holding spell averages zero [EPV §1, M7 §3]: the cost of holding is not the decline of the value of the possession while a player holds; it is the contrast between possessions where the decision came early and possessions where it came late. That contrast is what E1 estimates. Time-varying confounding (the defence closes, the player waits because the defence closes) is the reason for the landmark estimator E2, which adjusts for the state at each landmark (landmarking: "a more pragmatic approach that avoids modelling the marker process" [MCR §6]). Instrumental variables are rejected by the PLAN; g-methods with a modelled decision regime (IPW of the decision hazard) are listed as rejected alternatives in §6.4 with the reason.

## 3. Estimands

### 3.1 E1, primary: within receiver × game slope at the catch

Population: the catches of the commit definition that are not censored, with T ≤ 2.9 s (3,278; §4.2). T = seconds from the catch frame to the commit frame (gather for shots, release for passes, the action frame otherwise; step 5 D29); T = 0 for catches decided at or before the catch. Outcome Y = `possession_points_after_catch` (points the offence scores from the catch to the end of the possession; horizon = possession, user decision). Estimand:

β₁ = the coefficient of T in the linear projection of Y on T and the at-catch covariates X (§5), within receiver × game cells,

reported as **β₁/10 points per tenth of a second** ("points per extra tenth"); the "cost" is −β₁/10 when β₁ < 0. It is the average, over the catches of the ten games weighted by the within-cell variance of T, of how the possession's points change with a later decision among catches of the same receiver in the same game with the same at-catch situation. It is an association adjusted for observed confounders; its causal reading needs the assumption of §7 and the sentences of §13.

Beside it (same estimator, reported, not classifying): the release-time version (T from the primary definition; 553 at catch), the chance horizon (`chance_points_after_catch`), the action definition.

**Split of β₁, printed in sentences (a) and (b):** the same estimator with an indicator of T = 0 added (within cell): its T coefficient β₁⁺ is the slope among catches decided after the catch, its indicator coefficient the jump between decided-at-catch and just-after; both with the wild interval. In simulation with a linear truth β₁⁺ has power 18.5–28% at −0.05 per second and 62–75% at −0.1 (`verify7_indep.out`).

### 3.2 E2, secondary: landmark slope (decide now against keep holding, given the state now)

For each landmark row s = 0..29 (0.1 s apart, step 5's horizon), among the catches still undecided at s (at risk at row s, T ≤ 2.9 s), regress Y on the remaining delay D_s = T − t_s, adjusting for the state at s (log(1 + gap_s), closing speed_s: step 5 model A's terms), the landmark row (dummies), the at-catch covariates, within receiver × game. Stacked over s (20,162 rows of 2,666 catches), one coefficient β₂. It answers: holding the situation at the moment s fixed, how do the points change with how much longer the player holds? It removes the confounding by the defence's evolution up to s, not after s. Receiver kinematics (step 5's B_rec terms) anticipate the decision and enter only as a sensitivity (§11).

### 3.3 E3, modelled outcome (sensitivity; uses step 6)

Y_V = the step 6 value of the option chosen at the decision, on the possession horizon: for a shot, the held-out per-shot `V_h` (§13.4 of step 6; for threes scenario L at the gather gap, scenario G beside it, plus the held-out free-throw constant `scenario_curves.free_throw_constant.gather.leave_one_game_out[g]`, because the scenario columns exclude free throws while `v_h` of twos includes them); for a drive, `V_drive(p) = θ_p + c` (possession) with the DV-e closeout-origin band added at its lower and upper ends for drives whose drive event has category closeout (step 6 §6.9); for a pass, PV0-possession (LOGO version); for a dribble and for "other", two constants declared here, DB0 and OT0 = the mean possession points after a catch that ends in that decision, LOGO (each game scored with the mean of the other nine), built exactly as PV0. Same estimator as E1 with Y_V instead of Y. By construction E3 sees the value of the option taken at its own decision-time state (the shot's gap at gather) and the change of option (shot → pass), but not any loss inside the pass, drive or dribble options (they are constants or player values). It is a sensitivity and a mechanism, never a headline.

### 3.4 E4, mechanism: decay of the shot option per tenth

Along the person-period rows of the at-risk catches, the change of the shot option's value from row j to row j+1: V(g_{i,j+1}) − V(g_{i,j}) with V the step 6 scenario curve `V_h^FG` for threes (scenario L; scenario G beside) and V1's `V_h` for twos (hoop distance and other covariates at their row values), averaged over (i) all at-risk rows and (ii) the rows of catches that end in a shot. This is the finite-difference form of step 6's "slope × closing speed × 0.1" and inherits its two assumptions, which are printed with the number (step 6 §3.2): no selection on unobservables given x, and an unchanged shot type. It is reported in a table, never as a headline (step 6 §6.2(5)). Optional addition (Q7): the same decay under step 4's immortal-cohort mean gap curve (D39/D51), labelled "shape undetermined (D52)". The immortal-cohort curve is the step 4 primary `free_shape` (frozen); if step 10's Q1 changes the README model, its curve is printed beside, labelled. E4's immortal-cohort variant takes the step 4 draws file as an argument (D50 format, path), so step 10 can recompute it with the fit its Q1 selects (or R1, R3, R3+ when λ is not identified); E1's headline uses no step 4 curve, so step 10 §7.3's 'step 7's headline' reduces to this table.

### 3.5 Dose-response (E1 and E3)

The linear slope is the summary; the dose-response is (i) a restricted cubic spline in T with knots at the 5/25/50/75/95% quantiles of T among the catches with T > 0 in the primary population (step 5's S10 convention, decisions.md: D49's quantiles extended to the tails; the restricted cubic basis is Harrell's, not read in this project, Flag), plus an indicator of T = 0, all demeaned within cell; the curve is printed relative to T = 0 with pointwise per-game pairs bootstrap bands; and (ii) bins: T = 0 and the quintiles of T among T > 0, each bin's within-cell coefficient against T = 0. The spline and the bins are described, not tested; a non-linearity is reported as seen.

## 4. Unit, population, outcome

### 4.1 Unit

The catch episode of step 5 (one row per catch). In E2 the unit is the (catch, landmark row) pair, inference clustered by game.

### 4.2 Population

- Commit definition, not censored (step 5's 18 censored catches, 14 by a dead ball, are excluded: their decision is not observed), T defined: 3,393.
- No immortal time: points cannot be scored while the receiver holds, and a turnover or a foul while holding ends T as decision 'other' (Y = its points). The 18 censored catches are excluded on an event after the catch; sensitivity 13 includes them with T = their censoring time.
- **Support T ≤ 2.9 s** (3,278; 115 excluded): step 5's horizon row 29 is the support where decision hazards and the state of the race were modelled; the 5% of catches beyond it are long holds whose T is dominated by the tail (max 6.76 s release). Sensitivity: all 3,393 with the spline (§11).
- **T = 0 included** (612 under commit): a catch decided at the catch is the zero dose; excluding them would leave a population that waited at least one frame. Sensitivity: T > 0 only (§11). Q2.
- Singletons (4 cells) drop out of the within-cell estimator by construction.

### 4.3 Outcome and horizon

`possession_points_after_catch` (horizon = possession, user decision 2026-12-04); `chance_points_after_catch` beside it. Turnovers are part of the outcome (0 points); no separate turnover model in this step.

## 5. Covariates

At-catch covariates of step 5 (`race_data.time_zero_table(episodes, panel, COMMIT)`): log pass flight time, pass distance, maximum ball height of the pass, log(1 + gap at catch), defender body part at catch, inbound pass, passer drove, shot clock (missing filled with the mean plus a missing indicator), zone and preceding action (dummies). These describe the situation at the catch and cannot be caused by T. Not used as covariates: any `post_` descriptor, the decision type, the decision-time gap, the shot type: all are consequences of T or of the decision (D34). The defender identity enters only as a sensitivity (defender × game cells, §11).

## 6. Models

### 6.1 Primary estimator (E1)

OLS of Y on T and X after demeaning every column within receiver × game cells (Frisch–Waugh–Lovell; equivalent to a dummy per cell). Because cells nest in games, the per-game cross-products X̃_g'X̃_g and X̃_g'ỹ_g are computed once and every resample and every leave-one-game-out fit is a sum of them (a game drawn twice contributes its cells twice as distinct cells). Least squares solved with `lstsq` (a resample can make a rare dummy constant; `step7_sims.py` needed this).

Why fixed effects and not a random intercept: the receiver's tendency to hold is likely correlated with his scoring context, and a random intercept mixes between- and within-receiver information when the cluster effect is correlated with the covariate [MV3 §1, M7 §3]. Why receiver × game and not receiver: the PLAN's player-game cells, and 174 of 199 receivers play one game (the two coincide for most).

### 6.2 E2

The same estimator on the stacked landmark rows, columns D_s, log(1 + gap_s), closing speed_s, row dummies and X, within receiver × game; clustered by game. B_rec terms in a sensitivity.

### 6.3 E3, E4

E3: the E1 estimator with Y_V. E4: averages of differences of a delivered function; no model.

### 6.4 Rejected alternatives

| Alternative | Reason |
|---|---|
| Instrumental variables (pass speed, distance, gather) | rejected by the PLAN: exclusion doubtful (pass features change the catch situation and the points directly); the 2026-10-26 probe ran a Sargan test, an outcome look not reused |
| Random intercept per receiver | mixes between- and within-receiver information [MV3 §1] |
| Oster's δ | criticised by Cinelli & Hazlett §6.3 for not corresponding to the plausibility claims it is used for [M7 §1.3]; Oster not read |
| Informal benchmarking (comparing the estimate's change when a covariate is dropped) | Cinelli & Hazlett §6.2 [M7 §1.3] |
| IPW / g-formula for a "decide by time t" regime | needs a correctly specified decision hazard with time-varying confounders; step 5 found that receiver kinematics anticipate the decision (B_rec beats A by 202.6), so the hazard model is a mixture of cause and anticipation and positivity fails at late rows (122 at risk at row 29). The landmark estimator E2 adjusts for the state without modelling the hazard |
| A count or ordinal model for points | the estimand is a mean difference in points; OLS gives it directly; the outcome's discreteness enters only the inference, which is cluster-based |
| Pooling the T > 2.9 s tail with a linear term | the tail is 3.4% of catches with a long right tail; covered by the spline sensitivity |

## 7. Sensitivity to unobserved confounding (Cinelli & Hazlett 2020)

### 7.1 What is reported for E1 (and E2)

1. **RV₁** (eq. 18, q = 1) and **R²_{Y~T|X}** (the extreme-scenario statistic) [M7 §1.1], computed from the within-cell regression's t-value and residual degrees of freedom (n − number of cells − number of columns). Both are identification quantities: they use the t-value only as a partial R², so they do not depend on the clustering.
2. **RV_{1,α}** is not reported: it uses the classical standard error, which ignores the game clustering the paper does not treat ([M7 §1.4]). It is replaced by 7.3.
3. **Bounds from observed covariates** (eq. 21, the partial-R² bound with k_D = k_Y = k, groups of covariates allowed, Supplement B): for each benchmark of 7.2, the bias-adjusted estimate at k = 1 and **k\***, the multiple at which the adjusted estimate reaches zero (solved numerically; ∞ if never reached below the bound k < 1/f²_{T~X_j|X_{−j}} of the paper's eq. 65). k\* is data-derived, so no grid of multiples is chosen.
4. No threshold: the paper "do[es] not propose any arbitrary thresholds" [M7 §1.3]; neither does this design. The numbers are printed with the sentence of §13.3.

### 7.2 Benchmarks (fixed now, before any outcome)

Cinelli & Hazlett: benchmarks must be "among the strongest predictors of the outcome or treatment assignment"; "weak covariates can make the apparent bounds look better" [M7 §1.3]. From §1.1, inside cells: zone group (partial R² with T 0.0228), shot clock (0.0037), log(1 + gap at catch) (0.0017), and all at-catch covariates as one group (within-cell R² 0.058). Their strength for Y is unknown until the fit. Declared benchmarks: (B1) the zone group; (B2) all at-catch covariates as one group; (B3) shot clock; (B4) log(1 + gap at catch), printed with the label "weak benchmark for T (partial R² 0.0017); shown because it is the step 5 race variable, not as evidence of robustness". Each row prints the benchmark's partial R² with T and with Y next to k\*. A fifth row (B5) is an extreme scenario, not a covariate: a confounder as associated with T as the post-catch change in log(1 + gap) (the within-cell partial R² of that change with T, computed at the run; |corr| 0.263 overall in §1.1) and with Y as that change is (computed at the run). That change is a consequence of holding as well as a cause, so it cannot be adjusted for; it is the most plausible form of the unobserved confounder (the defence closing makes the player wait and lowers the points), and B5 says what a confounder of that strength would do. B5 is an upper bound on what this confounder could remove, not an estimate of bias: to the extent that the closing is caused by the hold, adjusting for it removes part of the association the step wants to measure.

### 7.3 Uncertainty of the bias-adjusted estimate (derived here)

The bias-adjusted estimate at k = 1 for B1–B4 and the B5 scenario is recomputed on each of the 999 game resamples of §8.2 (cells re-demeaned, partial R² recomputed); its 2.5–97.5% percentiles are printed. This is the design's replacement for RV_{q,α} under clustering; it is not in the paper. The pairs resamples under-cover in simulation (null exclusion 7–13% at nominal 5%, §12.1); the band is printed with that label.

### 7.4 What the pre-freeze simulation says about this section (§12.1)

Under a confounded null (no effect of T; Y depends on the standardised post-catch gap change with a strength that makes the naive within-cell slope −0.05 per second): mean estimate −0.052 per second, RV₁ median 0.021, and k\* for the gap benchmark median 21 (adjusted estimate at k = 1 still away from zero). The RV correctly says that a confounder explaining 2% of the residual variance of T and Y removes the estimate; the gap benchmark alone would have suggested robustness. This is the case Cinelli & Hazlett warn about and the reason for B5 and for the weak-benchmark label. The planted w is built from the defence's closing after the catch, which a longer hold itself allows: in that synthetic world it is a confounder by construction; in the real game it is partly a mediator.

## 8. Validation and rules

### 8.1 LOGO (the PLAN norm)

For each game g: fit on the other nine games (sum of their cross-products), score the held-out game's within-cell contrasts with the Gaussian log score summed per cell, −(n_c − 1)/2 · log(2πσ̂²) − RSS_c/(2σ̂²) with σ̂² the training residual variance (residual df = n − cells − columns), under the model with T and under the model without T; d_g = difference. The rule is step 5's (`race_simulation.gate_rule`): Σ d_g > 4 and > t_{0.975,9} × sqrt(10 · var(d_g)). Held-out within-cell contrasts are the right object because the estimand is a within-cell slope: the cell means of a held-out game are not predicted by the training games and are removed exactly by demeaning.

What the simulation says (§12.1): under no effect the rule passed in 0 of 200 seeds in every configuration; with a true slope of −0.05 per second it passed in 0.0–1.5%, with −0.1 per second in 4–17%. A slope of −0.1 per second with a within-cell sd of T of 0.59 s explains about 0.2–0.3% of the within-cell variance of a synthetic Y with σ = 1.0–1.4; the summed held-out log-score gain was 2.2–4.9 nats on average (`step7_wild.out`), around the rule's threshold of 4 and well inside its t × se term. The step 5 rule is computed and printed with its simulated power in every outcome, but it does not classify: with gains of 2–5 nats it passes in 0–1.5% of seeds at −0.05 per second, so as a gate it would make outcome (a) unreachable. The LOGO condition that classifies is the direction of the held-out score, Σ_g d_g > 0 (the model with T predicts the held-out within-cell contrasts better in total). In every simulated truth (34 in `step7_wild.out` and `verify7_indep.out`) the share of seeds with the wild interval excluding zero and Σ d_g > 0 equals the share with the wild interval excluding zero, so the condition costs no power; it can bind on real data if the association is carried by few games.

### 8.2 Inference: per-game bootstrap and the classifying test (declared deviation)

- **Classifying test and interval: wild cluster bootstrap-t with the null imposed** (Cameron, Gelbach & Miller 2008, appendix B, [M7 §2]), clusters = games, Rademacher weights, **all 2^10 = 1,024 sign patterns enumerated** (no random draw), cluster-robust variance with ũ_g = sqrt(G/(G − 1)) û_g. p-value = share of patterns with |t\*| ≥ |t|. The 95% interval is the set of β₀ not rejected at 5% (null β = β₀ imposed by regressing Y − β₀T on X within cells; limits by bisection to 1e-6 points per second, started from a grid of β₀ every 0.005 points per second over the estimate ± 6 pairs-bootstrap sd; if the non-rejected set on the grid is not an interval, the printed interval is its hull and the fact is printed). With 1,024 patterns the smallest attainable two-sided p-value is 2/1,024. MacKinnon & Webb (2017, §2) advise against Rademacher weights below about 12 clusters because only 2^G sign patterns exist; Webb's six-point weights are the alternative [VM7 §1–2]. With G = 10 there are 512 distinct |t\*| values, and in the verifier's simulation (`verify7_indep.out`, 400 seeds) Rademacher, Webb six-point (B = 1,999) and CV3 with t(9) had the same size (3.7–5.0%) and power (within 2.5 points). Rademacher with full enumeration classifies because it is deterministic. Printed beside it, not classifying: the WCR p-value with Webb six-point weights (B = 9,999, generator from a step 7 own seed stream, not `value_report.streams`, so step 6's code and digest are unchanged; user decision of 2026-12-08) and the CV3 (cluster jackknife) t-test with t(9). If either companion's p-value is on the other side of 0.05 from the classifier's, the sentence adds: 'The few-cluster tests disagree (Rademacher p = [..], six-point p = [..], CV3 p = [..]).'
- Games are not fully independent: 25 receivers and 3 of 17 teams appear in two games. Sensitivity 15: the WCR test with clusters = connected components of games that share a team (counted at run; all 2^G patterns enumerated).
- **Per-game pairs bootstrap** (the PLAN norm, B = 999, the step 6 game resamples, percentile intervals): reported beside every estimate and used for the dose-response bands and §7.3; not classifying.
- **Why the deviation.** In the pre-freeze simulation (§12.1) the pairs percentile interval excluded zero in 7.0–11.0% of null seeds for E1 and 10.0–13.0% for E2 (nominal 5%), as Cameron et al. found for standard methods with few clusters ("Rejection rates of 10% using standard methods can be reduced to the nominal size of 5% using our methods" [M7 §2]); the wild cluster bootstrap-t rejected in 1.5–5.5% (E1) and 4.0–5.5% (E2), and in 5.0% under a skewed possession outcome (§12.1). The percentile interval has no refinement; the bootstrap-t does [M7 §2]. Step 6 used the percentile interval and printed its null rate in the sentence; here a test whose size is near nominal exists at no cost, so it classifies.

### 8.3 Outcomes, in this order

1. **Inconclusive (test not calibrated)** if, in the implementation null simulation (§12.2.1, 400 seeds), the wild test rejects at 5% in 28 or more seeds (`calibration_threshold(400, 0.05)`). The step 5 rule's pass count under the same null is printed (`calibration_threshold(400, 0.025)` = 16 for reference), not used.
2. Otherwise one of three outcomes, by whether the wild 95% interval of β₁ excludes zero and whether the held-out score favours the model with T (Σ_g d_g > 0):

| Outcome, value of `evidence` | Condition | Exact sentence (bracketed numbers are filled by the run; power numbers by §12.2) |
|---|---|---|
| (a) `confirmed` | interval excludes 0 and Σ d_g > 0 | "Among catches of the same player in the same game, with the same situation at the catch, a later decision went with [x] points per extra tenth of a second over the rest of the possession (95% interval [l, u]); the model with decision time also predicts the held-out games better (summed held-out log-score gain [Σd] nats; the stricter step 5 rule [passed / did not pass], which in simulation passed in [p₁]% of samples with a true slope of −0.05 points per second). This is compatible with a cost of hesitating; it is not proof of one: an unobserved factor explaining [RV]% of the remaining variation of both decision time and points would remove it. Among catches decided after the catch only, the slope is [x⁺] points per extra tenth (95% interval [l⁺, u⁺]); the catches decided at the catch differ from the rest by [j] points." |
| (b) `estimated_not_confirmed` | interval excludes 0 and Σ d_g ≤ 0 | "Among catches of the same player in the same game, with the same situation at the catch, a later decision went with [x] points per extra tenth of a second over the rest of the possession (95% interval [l, u], which excludes zero). The held-out games do not confirm it: the model with decision time predicts them worse in total (summed held-out log-score difference [Σd] nats). In simulation the interval excluded zero in [p₀]% of samples with no slope. An unobserved factor explaining [RV]% of the remaining variation of both decision time and points would remove it. Among catches decided after the catch only, the slope is [x⁺] points per extra tenth (95% interval [l⁺, u⁺]); the catches decided at the catch differ from the rest by [j] points." |
| (c) `not_detected` | interval includes 0 | "No association between decision time and the possession's points is detected in ten games: [x] points per extra tenth of a second (95% interval [l, u]). In simulation the interval excluded zero in [p₂]% of samples with a true cost of 0.05 points per second and in [p₃]% with 0.1; [if l ≤ −0.005:] a cost of the size suggested earlier (0.05 points per second) cannot be ruled out. [if l > −0.005:] the interval excludes a cost of 0.05 points per second, the size suggested earlier." |

`evidence` has one more value: `inconclusive_not_calibrated`. `rule_only` is not a value. The sign is the estimate's: with a positive estimate under (a) or (b) the sentence reads "a later decision went with [x] more points per extra tenth", and the words "cost" and "hesitating" are not used.

**Headline.** Only (a) gives the step a headline "cost of hesitating" figure. Under (b) the sentence (b) is the lead result with its number, not called a cost (Q5 asks whether (b) may carry the headline; the recommendation is no, for consistency with step 6's decision of 2026-12-04). Under (c) the sentence (c) is the result. E2, E3 and E4 never change the outcome; they are printed beside it in all four cases.

### 8.4 E2 rule

The same wild test and held-out direction on the stacked rows, with the step 5 rule printed (clusters = games), named "landmark check"; reported with its own simulated power, does not override §8.3.

## 9. Step 6 inputs and the propagation of their uncertainty

### 9.1 What E1 and E2 need from step 6

Nothing. They use step 5's data objects and the realised points.

### 9.2 What E3 and E4 read (format: step 6's JSON files under `value/outputs/`, D77)

| Step 6 output (§13 of its design) | Field used | Where |
|---|---|---|
| `shot_predictions` (§13.4) | one row per ten-game shot, keyed by the shot `id`, with the column `episode_id` (the 596 episode-decision shots are the rows with a non-null `episode_id`): held-out `v_h` (twos and threes, includes `p_fouled × m_FT`); for threes the scenario columns `label_sufficient_gather_v_h_fg` and `gap_only_gather_v_h_fg` (field goal plus continuation, **without** free throws) | E3 shots |
| `scenario_curves` (§13.2) | `curves[moment][scenario][horizon]` with scenario names `label_sufficient` (L) and `gap_only` (G); `label_model[moment]` (mapping, draws, `curve_gaps`); `free_throw_constant[moment]` with its `leave_one_game_out` values | E4 threes |
| `shot_value` (§13.3) | the pure function `shot_value(...)` → `V_h` and thinned posterior draws of V1 | E4 twos |
| `drive_value` (§13.8) | `continuation[version][horizon]` with versions `rebuild`, `ten_game_mean_minus_league_theta`, `drive_decision_catch_episodes` (`estimate`, `resamples`, `leave_one_game_out`; the constant c of 3.3 is `rebuild`'s `estimate`, to be confirmed against step 6's design at implementation); θ_p draws in the file named by `theta_draws_file[horizon]` (`drive_value_theta_{horizon}.npz`); `origin_differences[horizon]` (DV-e) | E3 drives |
| `pass_value` (§13.9) | `pv0_possession` (`estimate`, `resamples`, `leave_one_game_out`) | E3 passes |
| `leave_one_game_out` (§13.11) | `pass_value`, `drive_continuation`, `shot_continuation`, `free_throws`, `label_model[moment]` (π_g and δ_g by held-out game), `origin_differences` | E3 scored per game with the values that did not see it |
| `shot_continuation` (§13.13) | `draws` (game-resample values of ρ), `cells` | E3/E4 draws |
| `verdicts` / `label_value` (§13.1, §13.6) | `evidence` of step 6 §8.1 | the label of every E3/E4 number |

DB0 and OT0 are computed in step 7 from the ten games (§3.3) with their LOGO versions and the same game resamples.

### 9.3 Propagation

- **Game side:** step 7's replicate b uses step 6's game resample b exactly (same seed, `value_report.streams(seed)` in its fixed spawn order, `resamples()`; game index matrix drawn on sorted game ids). Constants estimated on the ten games (PV0, `c`, ρ, π_g, δ_g, DB0, OT0) are taken at replicate b from step 6's delivered draws, and the step 7 estimate is recomputed on the same games: the two sides of each replicate see the same data.
- **Season side:** step 6's player-resample draws (Δ_three, `p_con`, scenario curves) are paired with game resample b by index, as in step 6 §15b.11; they come from data disjoint from the ten games.
- **Posterior draws of V1:** draw b mod (number of thinned draws), labelled "posterior draw paired with resample b; independence of the tracking posterior and the game resample is an approximation".
- **DV-e band:** every E3 number that uses `V_drive` for a closeout-origin drive episode (category closeout; 89 of 273 drive episodes in step 6 §1.1) is printed three times: unadjusted, with the lower end and with the upper end of the DV-e closeout interval added. A sensitivity, not an adjustment (step 6 §6.9).
- **Step 6's outcome.** E3 and E4 numbers are printed with step 6's `evidence`. Under step 6 outcomes other than (a), step 6 says step 7 receives the draws and scenario curves "for sensitivity tables only"; E3 and E4 are sensitivity tables in every case, so nothing changes except the label "the value of space was not confirmed in step 6" next to the scenario-based numbers.

## 10. Measurement error in T

T is a difference of two frames on the 25 fps index (0.04 s), but positions are linear interpolations of 10 Hz keyframes (D19), so any frame located from positions has an information resolution of about 0.1 s, the size of the unit of the estimand; the commit frame comes from step 5's event-to-tracking alignment (D27, D29). Error that is classical and independent of Y attenuates β₁ towards zero; error that depends on the outcome (e.g. a made shot's gather detected differently) does not. No correction is made (no validation sample; SIMEX not read, [MCR]). Reported: E1 under the three definitions (commit, release, action) side by side; the difference between commit and release estimates is a description, not an error estimate.

## 11. Sensitivity analyses (pre-declared; none selects a model)

1. T > 0 only (at-risk catches). 2. All T (3,393) with the spline. 3. Release and action definitions. 4. Chance horizon. 5. Defender × game cells added (two-way demeaning by alternating projections to 1e-10). 6. E2 with B_rec receiver kinematics at s. 7. E2 with the at-risk rows up to the last observed row of each catch instead of row 29. 8. Leave-one-game-out estimates of β₁ (ten numbers, printed). 9. Excluding possessions with a single catch (the 390 possessions where the outcome is not shared). 10. Shot-clock-missing catches excluded. 11. E3 with scenario G instead of L. 12. E3 with the DV-e band (§9.3). 13. The 18 censored catches included with T = censoring time. 14. Landmark target-trial contrast: at each row s, the within-cell coefficient of an indicator 'decided in this row' against 'still undecided after it', adjusted as E2, stacked over s, clustered by game (Hernán et al. 2016, sequence of nested trials [VM7 §3]). It uses no information after s; it measures the points of deciding now against holding on, not a per-tenth slope. 15. Clusters merged by shared team (§8.2).

## 12. Simulation studies

### 12.1 Measured before the freeze (synthetic outcomes on the real T, cells, possessions and covariates; 200 seeds per truth)

`plans/probe_scripts/step7_sims.py` → `step7_sims.out` and `step7_wild.py` → `step7_wild.out` (2026-12-08). Truth: Y = u_possession + β·T (+ κ·w for the confounded null), u_possession ~ Normal(0, σ²) shared by every catch of a possession (the possession dependence of the real outcome), σ ∈ {1.0, 1.2, 1.4} points (a declared grid with no source: a possession's points range over 0–3 and more; replaced at implementation by the real outcome, §12.2), β ∈ {0, −0.025, −0.05, −0.1} points per second (−0.05 is the earlier probe's figure, §1.2, the others its half and double). Confounded null: β = 0, w = standardised change of log(1 + gap) from the catch to the last at-risk row (real), κ = 0.085 so that the naive within-cell slope is −0.05 per second. Skewed null (`step7_wild` only): u_possession = σ (Exp(1) − 1). Bootstrap B = 199 for the pairs interval (a Monte Carlo stand-in, [M7 §3]); wild: 1,024 patterns.

| Truth (β per s, σ) | E1 mean (sd) | E1 pairs interval excl. 0 | E1 wild test p<0.05 | E1 LOGO rule | E2 mean (sd) | E2 pairs excl. 0 | E2 wild p<0.05 | E2 LOGO rule |
|---|---|---|---|---|---|---|---|---|
| null (0.0, 1.0) | -0.000 (0.029) | 7.0% | 1.5% | 0.0% | -0.001 (0.038) | 10.0% | 4.0% | 0.0% |
| effect (-0.025, 1.0) | -0.024 (0.032) | 22.5% | 12.0% | 0.0% | -0.021 (0.042) | 17.5% | 10.0% | 0.0% |
| effect (-0.05, 1.0) | -0.048 (0.032) | 49.0% | 33.5% | 0.5% | -0.050 (0.042) | 34.5% | 21.5% | 0.5% |
| effect (-0.1, 1.0) | -0.104 (0.030) | 93.5% | 84.0% | 17.0% | -0.102 (0.040) | 74.5% | 56.5% | 4.0% |
| null (0.0, 1.2) | -0.004 (0.037) | 9.5% | 5.5% | 0.0% | -0.000 (0.050) | 13.0% | 5.5% | 0.0% |
| effect (-0.025, 1.2) | -0.029 (0.037) | 20.0% | 11.5% | 0.0% | -0.030 (0.054) | 14.5% | 6.5% | 0.0% |
| effect (-0.05, 1.2) | -0.046 (0.038) | 37.0% | 21.5% | 1.5% | -0.046 (0.051) | 26.5% | 18.5% | 1.0% |
| effect (-0.1, 1.2) | -0.101 (0.036) | 81.0% | 67.0% | 9.5% | -0.104 (0.050) | 55.0% | 39.0% | 3.0% |
| null (0.0, 1.4) | -0.002 (0.044) | 10.0% | 4.0% | 0.0% | -0.001 (0.060) | 10.0% | 4.5% | 0.0% |
| effect (-0.025, 1.4) | -0.029 (0.045) | 20.5% | 11.0% | 0.0% | -0.031 (0.056) | 15.0% | 8.5% | 0.5% |
| effect (-0.05, 1.4) | -0.046 (0.042) | 25.0% | 16.5% | 0.0% | -0.046 (0.059) | 14.5% | 8.5% | 0.5% |
| effect (-0.1, 1.4) | -0.097 (0.041) | 69.5% | 53.0% | 4.0% | -0.096 (0.057) | 51.5% | 38.0% | 1.5% |
| confounded null (0.0, 1.2) | -0.052 (0.036) | 43.5% | 27.0% | 1.5% | -0.042 (0.050) | 21.5% | 10.5% | 0.5% |
| skewed null (0.0, 1.2) | — | 11.0% | 5.0% | — | — | 11.0% | 5.0% | — |

Means, sds and LOGO rule rates from `step7_sims.out`; interval and test rates from `step7_wild.out` (same seeds within that file). Simulation standard error of a rate near 5% with 200 seeds: 1.5 percentage points. Also measured in `step7_wild.out` and not used: the share of seeds in which all ten leave-one-game-out slopes have the sign of the full slope (53–64% under the null: uninformative) and the share with a positive summed held-out score difference (16–20% under the null).

Read: (i) the estimator is unbiased under the unconfounded truths (mean estimates within simulation error of β); sd 0.029–0.044 per second (E1) and 0.038–0.060 (E2). (ii) The pairs percentile interval over-rejects under the null (7–13%); the wild bootstrap-t is at or below nominal (1.5–5.5%), also with a skewed outcome. (iii) The LOGO rule never passed under a null and has almost no power at the sizes of interest (0–1.5% at −0.05 per second, 4–17% at −0.1). (iv) Power of the classifying wild test for E1: 16.5–33.5% at −0.05 per second, 53–84% at −0.1, 11–12% at −0.025: "not detected" is the most likely outcome if the earlier figure is right, and its sentence says what it does not rule out. (v) Under the confounded null E1 is biased by the full planted amount (−0.052) and the wild test rejects in 27%; E2, which adjusts for the gap and closing speed at each landmark, is less biased (−0.042) and rejects in 10.5%. No estimator here removes that confounding; E2 reduces it, §7 measures it, and a disagreement between E1 and E2 is printed as such. If the closing is a mediator, E2's smaller estimate is a smaller estimand (holding from s on, given the state at s), not a less biased one.

### 12.2 Run at implementation (real outcome, after the freeze; 400 seeds unless stated)

1. **Null calibration on the real outcome:** T permuted within receiver × game cell (keeps Y, its possession and game dependence and the cell structure exactly; breaks T's link with Y and with X). 400 seeds. The wild rejection count enters outcome 1 of §8.3; the step 5 rule's pass count and the joint count (wild and Σ d_g > 0) are printed.
2. **Power on the real outcome (plasmode):** Y + β·T with β ∈ {−0.025, −0.05, −0.1} per second on the permuted-T data; fills the sentences of §8.3 as follows: [p₀] = share of the 400 permutation seeds of 12.2.1 in which the wild interval excludes zero (sentence (b)); [p₁] = share of seeds with β = −0.05 per second in which the step 5 rule (Σ d_g > 4 and > t × se) passes (sentence (a)); [p₂] and [p₃] = share of seeds with β = −0.05 and −0.1 per second in which the wild interval excludes zero (sentence (c)). The pairs-interval exclusion rate under 12.2.1 is printed for the record.
3. **E2 and the spline** under the same two designs.
4. **Bias of E1 under a confounded truth** on the real outcome: the 12.1 confounded construction added to the permuted-T data; RV, k\* and the 7.3 interval recorded.

## 13. Causal language

### 13.1 Allowed

"went with", "is associated with", "among catches of the same player in the same game with the same situation at the catch", "compatible with a cost of hesitating" (only under (a)), "an unobserved factor explaining [RV]% of ... would remove it", "if no factor stronger than [benchmark] is missing, the estimate stays [above / below] zero", "the shot option loses [z] points per tenth along the observed gap paths, under the assumptions [list]" (E4, table only).

### 13.2 Forbidden

"causes", "the effect of hesitating", "hesitating costs [x] points" without "is associated with" or "compatible with", "if players decided faster they would score [x] more", "players lose [x] points by hesitating", any per-player cost or ranking, any sentence that turns E4's per-tenth decay into the cost of hesitating, "robust to confounding" (no threshold exists [M7 §1.3]), "no effect" or "hesitating does not matter" under (c).

### 13.3 Sensitivity sentence (printed under every outcome)

"To remove the estimate, an unobserved factor would need to explain [RV₁]% of the variation of both decision time and points left after the player-game cell and the situation at the catch; a factor that explained all the remaining variation of points would need to explain [R²_{Y~T|X}]% of decision time. A factor [k\*_B1] times as strong as the court zone, or [k\*_B2] times as strong as all at-catch covariates together, would remove it. A factor as related to decision time and points as the defence's closing after the catch would leave [adjusted estimate B5] (interval [..])."

## 14. Outputs (schema)

One JSON file `hesitation/outputs/cost_of_hesitation.json` plus per-section files, written by a new CLI subcommand `advantage-race hesitation` (§16b):

1. `estimand`: E1 text, population counts (catches, cells, games, T = 0 count, excluded tail), decision definition, horizon.
2. `primary`: β₁ (points per second and per tenth), wild p-value and 95% interval, Webb six-point p-value, CV3 p-value, pairs bootstrap 999 values and percentile interval, LOGO per-game differences d_g and their sum, step 5 rule result (printed, not classifying), the split (β₁⁺ and the T = 0 jump, with wild intervals), `evidence`, sentence, `causal = false`.
3. `dose_response`: spline knots, curve on a grid of T (every 0.05 s over the support) with pointwise bands; bins with coefficients.
4. `sensitivity_confounding`: RV₁, R²_{Y~T|X}, per benchmark {partial R² with T, with Y, adjusted estimate at k = 1, its 7.3 interval, k\*}, the B5 scenario, the §13.3 sentence.
5. `landmark` (E2), `modelled_outcome` (E3, with the DV-e triple and step 6's `evidence`), `mechanism` (E4, scenario L and G, assumptions list), `sensitivities` (§11, one entry each).
6. `simulation`: §12.2 counts and rates.
7. `inputs`: step 6 file names, their hashes and the keys read; seed; step 5 definition constants.

## 15. Compute

Measured in the probes: one full set of 13 truths × 200 seeds with a 199-resample pairs bootstrap, LOGO and the landmark estimator took 270 s on 2 threads (`step7_sims.out`); 14 truths × 200 seeds of both estimators with the 1,024-pattern wild test took 306 s (`step7_wild.out`). Measured: 200 seeds of 13 truths with E1, E2, LOGO and 199 pairs resamples took 257–270 s on 2 threads; 400 seeds of 6 truths × 2 specifications with the 1,024-pattern WCR, Webb B = 1,999, CV3 and LOGO took 97 s. Estimated for the real run (not measured): main fits, intervals by bisection, 999 pairs resamples, §7.3 on 999 resamples, two-way demeaning, §11 and §12.2 at 400 seeds: 15–40 min on 2 threads; E4 evaluates `value_outputs.shot_value` with the V1 posterior draws on about 24,000 at-risk rows, not measured (bounded by the number of draws × rows). No NUTS.

## 16. Test plan (behaviour)

1. Within-cell demeaning equals the dummy-variable OLS on a small synthetic table (coefficient to 1e-10).
2. Per-game cross-product sums equal a direct fit on the concatenated resample (a game drawn twice = two distinct cells).
3. Wild bootstrap: with all 1,024 patterns the p-value is invariant to pattern order; under H0 imposed exactly (β₀ = estimate) p = 1; the interval contains the estimate.
4. RV formula against Cinelli & Hazlett's eq. 18 on a hand-computed t and df; k\* solves adjusted = 0.
5. LOGO score: a model with T on data generated without T loses in expectation on a large synthetic set.
6. Step 6 input loader rejects files missing a REQUIRED key and prints the missing keys.
7. Replicate b uses step 6's game index row b (same seed → same matrix).
8. No `post_` column, decision type or decision-time gap enters X (a guard on column names). The T = 0 indicator enters only the split, never the classifying E1.
9. The sentence builder never prints "cost" with a positive estimate and never prints a sentence for an outcome other than the one computed. Outcome (a) is impossible when Σ d_g ≤ 0. Sentence (c) chooses its last clause by comparing l with −0.005 points per tenth.

### 16b. Implementation conventions and reuse

1. **Data:** `race_data.person_period(episodes, panel, definition=COMMIT)` for the rows, censoring and landmark states; `race_data.time_zero_table(episodes, panel, COMMIT)` for X; the loaders used by step 5 (`step5_common.load_all` in the probes shows the call).
2. **Rule:** `race_simulation.gate_rule(per_game)`; `race_simulation.calibration_threshold(400, 0.05)` (28, outcome 1 of §8.3) and `(400, 0.025)` (16, printed for reference).
3. **Resamples:** `value_report.streams(seed)` and `value_report.resamples(...)` so that game resample b is step 6's; default seed 0.
4. **Shot values:** `value_outputs.shot_value(...)` for E4 twos; the delivered JSON for everything else.
5. **New modules** (names only): `hesitation_data.py` (population, T, Y, X, landmark rows), `hesitation_models.py` (within-cell OLS, wild test, LOGO, Cinelli–Hazlett), `hesitation_report.py` (outcomes, sentences, JSON), a `hesitation` subcommand in the existing CLI; tests in `advantage-race/tests/`.
6. **Step 6 schema:** step 6's code was being fixed on 2026-12-08; step 7 validates the keys it reads (§9.2) at load and fails with the list of missing keys instead of guessing. Key names checked against `value_outputs.REQUIRED` and the builders on 2026-12-08; the loader checks the REQUIRED keys and, separately, every non-REQUIRED key listed in §9.2 (`episode_id` and the scenario columns of `shot_predictions`, `pv0_possession`, `theta_draws_file`), and fails with the list of missing ones.
7. **Numerics:** `lstsq` for every solve; within-cell demeaning in float64; bisection tolerance 1e-6 points per second; two-way demeaning to 1e-10.

## 17. Decisions for the user (with recommendation and the user's answer)

All answered on 2026-12-08, before any real outcome: Q1–Q8 as recommended. Also decided that day: (1) the LOGO condition Σ d_g > 0 is accepted as the classifying held-out condition, with the step 5 rule printed, not classifying (§8.1, §8.3); (2) the Webb six-point draws use a step 7 own seed stream, not `value_report.streams` (§8.2).

| Q | Question | Recommendation and reason |
|---|---|---|
| Q1 | Primary estimator: E1 (at the catch) or E2 (landmark)? | **E1**, with E2 printed beside it in every outcome. E1 is the PLAN's estimator and has the smaller sd (0.029–0.044 against 0.038–0.060 per second) and more power (16.5–33.5% against 8.5–21.5% at −0.05 per second over σ = 1.0–1.4). E2 conditions on the state at each landmark: if the defence's closing is a confounder it is less biased (rejects 10.5% against 27% under the synthetic confounded null); if the closing is caused by the hold it answers a narrower question (the cost of holding on from s, given how far the defence has already closed). The data cannot tell the two apart; E1 is the PLAN's estimand and E2 is printed beside it. **User's answer (2026-12-08, before any real outcome): as recommended — E1 primary, E2 beside it.** |
| Q2 | Include the 612 catches decided at the catch (T = 0)? | **Yes.** They are the zero dose; T > 0 only is sensitivity 1. Verifier M-4: the linear slope mixes deciding before the catch with deciding later after it, so sentences (a) and (b) print the split (§3.1: β₁⁺ among catches decided after the catch, and the jump at T = 0). **User's answer (2026-12-08, before any real outcome): as recommended — yes, with the split printed.** |
| Q3 | Support T ≤ 2.9 s (step 5's horizon)? | **Yes.** All T with the spline is sensitivity 2. **User's answer (2026-12-08, before any real outcome): as recommended — yes.** |
| Q4 | DB0 and OT0 (constants for dribble and other decisions in E3)? | **Yes**, built as PV0, LOGO; without them E3 covers only three of five decisions. **User's answer (2026-12-08, before any real outcome): as recommended — yes.** |
| Q5 | May outcome (b) carry the headline? | **No**, as step 6 (2026-12-04). The difference from step 6 (here the classifying test is calibrated) is noted in §8.2 if the user prefers yes. Verifier: with M-1, (a) becomes reachable, so "no" costs less. **User's answer (2026-12-08, before any real outcome): as recommended — no.** |
| Q6 | Classifying interval: wild cluster bootstrap-t instead of the pairs percentile interval (deviation from the per-game percentile norm)? | **Yes**, §8.2 and §12.1; the per-game pairs bootstrap is still reported. Verifier M-3: Rademacher with full enumeration classifies because it is deterministic; printed beside it, not classifying, the WCR p-value with Webb six-point weights and the CV3 t-test with t(9), with the disagreement sentence of §8.2. **User's answer (2026-12-08, before any real outcome): as recommended — yes, Webb six-point and CV3 beside it.** |
| Q7 | Immortal-cohort decay (step 4 curves) as an E4 addition? | **Yes, as a labelled sensitivity** (D51 says the immortal curve is the right object for step 7, D52 that its shape is undetermined). No scope cut. The immortal-cohort curve is the step 4 primary `free_shape` (frozen); if step 10's Q1 changes the README model, its curve is printed beside, labelled. (Step 10's Q1, user's answer of 2026-12-08, `docs/design/step10_design.md` v1.3 §12: the README's step 4 numbers move to R1 if R1 passes D46 in its full-data fit and in all ten held-out fits and beats R0 by the D44 rule; R2 instead only under the further conditions there.) E4's immortal-cohort variant takes the step 4 draws file as an argument (D50 format, path), so step 10 can recompute it with the fit its Q1 selects (or R1, R3, R3+ when λ is not identified); E1's headline uses no step 4 curve, so step 10 §7.3's 'step 7's headline' reduces to this table. **User's answer (2026-12-08, before any real outcome): as recommended — yes, labelled sensitivity, as written.** |
| Q8 | Per-player hesitation costs for step 8? | **No.** Median 14 catches per cell; a per-player slope would be noise and invites the forbidden causal ranking. **User's answer (2026-12-08, before any real outcome): as recommended — no.** |

## 18. Flags

1. The earlier −0.05 per second figure (§1.2) came from a different specification and an outcome look; it is not a prior, not a hypothesis test target, only a simulation point.
2. Possession outcomes are shared by catches of the same possession; any analysis that clusters below the game (by possession or player) would understate uncertainty.
3. E3 is blind to losses inside the pass, drive and dribble options by construction (step 6 §17 note on the pass constant).
4. The LOGO rule's low power is a property of the effect sizes of interest, not of the implementation; it is printed with every outcome.
5. A positive association (later decisions with more points) is a possible result: players may wait when waiting pays. The sentences handle the sign.

## 19. Changelog

### 19.1 v1 → v1.1: verification `plans/verify_step7_design_v1.md`

| ID | Section(s) changed |
|---|---|
| M-1 | §8.1 (last paragraph), §8.3 items 1 and 2, the outcome table (row (a′) deleted; conditions of (a), (b), (c); sentences (a) and (b)), the `evidence` note, §8.4, §12.2.1, §16 test 9, §1.2 "Status of each choice" |
| M-2 | §8.3 sentence (c); §16 test 9 |
| M-3 | §8.2 first bullet; §2; §14 item 2; `research/methods_step7.md` §0; §17 Q6 |
| M-4 | §3.1 (split of β₁); §8.3 sentences (a) and (b); §16 test 8; §17 Q2 |
| M-5 | §7.2 B5; §7.4; §12.1 read (v); §17 Q1 |
| m-1 | §9.2 table rows; §3.3; §16b.6 |
| m-2 | §4.2 (no immortal time; censored catches); §11 item 13 |
| m-3 | §11 item 14 |
| m-4 | §8.2 (cross-game dependence); §11 item 15 |
| m-5 | §3.5 (knots source) |
| m-6 | §0 item 3 |
| m-7 | §12.2 heading (400 seeds); §12.2.1 and §8.3 item 1 via M-1 |
| m-8 | §7.3 |
| m-9 | §17 Q1 |
| m-10 | §15 |
| m-11 | §3.4; §17 Q7 (with the step 10 Q1 answer, `docs/design/step10_design.md` v1.3 §12) |
| m-12 | §8.2 (interval by test inversion) |
| m-13 | `research/methods_step7.md` §0; §6.4 Oster row |
| Verifier's answers to Q1–Q8 | §17 Q5 note |

### 19.2 v1.1 → v1.2: verification `plans/verify_step7_design_v11.md` and the user's decisions

| ID | Section(s) changed |
|---|---|
| N-1 | §12.2.2 (definition of [p₀]..[p₃]; (b) uses the wild interval) |
| N-2 (i) | §9.2 `drive_value` row (`estimate`, version names; c = `rebuild`'s `estimate`, to be confirmed at implementation) |
| N-2 (ii) | §16b.6 (REQUIRED and non-REQUIRED keys checked) |
| N-3 | §16b.2 (`calibration_threshold(400, 0.05)` = 28, `(400, 0.025)` = 16) |
| N-4 | §3.4 end and §17 Q7 (E4 immortal variant takes a D50 draws file; step 7 only, step 10 v1.3 unchanged) |
| N-5 | §14 item 2 |
| User decision (1), 2026-12-08 | §17 preamble (Σ d_g > 0 accepted; step 5 rule printed, not classifying) |
| User decision (2), 2026-12-08 | §8.2 (Webb draws from a step 7 own seed stream, not `value_report.streams`); §17 preamble |
| User decision (3), 2026-12-08 | §17 Q1–Q8 answers |

Deferred notes from the verifier (no exact correction text given, not applied): (i) step 10 §7.3 asks that step 7 exclude catches with an extrapolated at-risk keyframe (194 of step 4's 2,858) as a sensitivity; whether it applies to E1 or only to the E4 immortal-cohort variant is to be decided in §11 or in step 10 §7.3. (ii) The content of `leave_one_game_out.label_model[moment]` (π_g, δ_g) was read only as a key. (iii) The count of 596 episode-decision shots in §9.2 was not re-checked. (The verifier's note on the child index of the `simulations` stream is moot after user decision (2).)

