# Step 8 — player and team cards: pre-registered design, v1.2 — closed for implementation

v1.2 (2026-12-08) applies the verification `plans/verify_step8_design_v11.md` (READY AFTER FIXES, text only) with the verifier's texts pasted literally, and records the user's decisions of 2026-12-08 on Q1–Q12 and Q3b, taken before any fit (§17). Closed for implementation: no open item remains. Deferred by the verifier (explicitly out of scope, to be handled at implementation): a status-2 clause in the §13 sentence, the τ²_low null rate for defenders and adjusted/teammate-relative versions (§12.2 item 1 at implementation), `research/methods_step8.md` §0 Spearman 1910 / Eisinga 2013 rows still say NOT READ. Changelog §19.2. v1.1 was a local working copy and is not retained.

v1.1 (2026-12-08) applies the verification `plans/verify_step8_design_v1.md` (NOT READY — one process blocker, then READY AFTER FIXES: 1 blocker, 5 majors, 11 minors) with the verifier's correction texts, pasted literally; new user questions Q3b and Q11 (§17); changelog in §19. v1 was a local working copy and is not retained. Verifier probe: `plans/probe_scripts/verify8_indep.py` → `verify8_indep.out`, `verify8_level2.out`.

Written 2026-12-08, before any step 8 code exists and before any per-player value of any card metric was computed on real data. Steps 6 and 7 have not delivered outputs yet (no `value/outputs/` and no `hesitation/outputs/` under `advantage-race/.cache/advantage_race/` on 2026-12-08), so no per-player step 6 value has been seen either. Every real-data look taken for this design is listed in §1.2. Method sources read for this design are in `research/methods_step8.md` [M8]; earlier reports are cited as in steps 6 and 7 ([MV3] `research/methods_step6_v3.md`, [M7] `research/methods_step7.md`).

What this design must not do: reopen the user's decisions (§0.5), in particular step 7 Q8 (no per-player hesitation costs); change the frozen definitions of steps 5–7; re-shrink or re-fit step 6's per-player values; choose a metric, a threshold or a display rule after seeing a per-player result; rank players by anything the data cannot separate; give a causal or "skill" sentence the data cannot carry; leave a threshold without data, a source or a declared convention with its stated meaning.

## 0. Inputs that bind this design

1. **PLAN, step 8 row:** "Fitxes jugador/equip — Shrinkage bayesià empíric; reliability split-half i entre partits". **Output 3:** "Fitxa de jugador: velocitat de decisió vs cost (shrinkage); resum d'equip descriptiu". **Risks:** "10 partits, 17 equips (15 amb 1 partit): equip i jugador descriptius" (the probe counts 14 teams with one game and 3 with two, §1.1). PLAN norms: every parameter estimated and validated or cited; LOGO for every model; per-game bootstrap; negative results reported.
2. **Step 4 / D44:** receiver and defender effects were dropped from every step 4 model; "Player-level effects are step 8's subject (PLAN: empirical-Bayes shrinkage with split-half reliability)". PLAN: "Habilitat de tancament per defensor no identificable amb 10 partits (resultat negatiu a reportar)".
3. **Step 5 (frozen):** catch episodes, the commit decision definition (D29), the five decisions (shoot, pass, dribble, drive, other), the horizon row 29 (2.9 s), the at-catch covariate set of `race_data.time_zero_table`, the person-period rows (`gap`, `approach_speed`).
4. **Step 6 (design v3.5 §13.7, outputs not yet delivered):** "For step 8: posterior shooter effects with intervals (LC-m and V1); per-shooter curves with the per-shooter free-throw probability (§6.6); per-player drive values, turnover and kick-out shares with their shrinkage factors." These are already shrunk by step 6's hierarchical models; step 8 displays them and applies its display rule (§7), it does not re-estimate them.
5. **Step 7 (v1.2, closed) Q8, user's answer 2026-12-08:** "Per-player hesitation costs for step 8? **No.** Median 14 catches per cell; a per-player slope would be noise and invites the forbidden causal ranking." Step 7 §13.2 forbids "any per-player cost or ranking". So Output 3's "vs cost" cannot be a per-player cost (Q1, §17).
6. **Step 10 (v1.3) Q1 (R1):** changes which step 4 error model the README uses. Step 8 uses no step 4 model output, so Q1 does not reach the card. Step 10 §3's persistent per-player measurement error does reach one card metric (openness at the catch, §3.1 P6) and is printed as a bound (§11 item 6).
7. **User decisions taken as given (`plans/STATUS.md`):** (2026-12-08) no scope cuts; step 7 Q1–Q8 as recommended; (2026-12-04) open source = package + Streamlit viewer; README ≤ 1000 words and ≤ 2 figures, both already taken by figures 1 and 2.

## 1. Data facts that constrain the design

### 1.1 Descriptive facts (structure only)

From `plans/probe_scripts/step8_counts.py` → `step8_counts.out` (2026-12-08). Columns read: identifiers, the commit decision time and censoring (to rebuild step 7's population), season attempt and drive counts. No outcome, no decision type per player.

| Fact | Value |
|---|---|
| Population (commit definition, not censored, T defined; step 7's) | 3,393 catches, 10 games |
| Receivers | 199; 174 in one game, 25 in two; none for two teams |
| Catches per receiver | 5/25/50/75/95% = 3 / 10 / 16 / 23 / 34; max 53; mean 17.05 |
| Possessions with a catch per receiver | 5/25/50/75/95% = 3 / 8 / 13 / 19 / 29; 1.193 catches per (receiver, possession) |
| Receivers by volume | ≥ 2 possessions: 195; ≥ 10 catches: 151; ≥ 18: 85; ≥ 20: 76; ≥ 22: 65; ≥ 25: 41; ≥ 28: 26; ≥ 30: 19 |
| Two-game receivers | 25; catches in their smaller game 5/50/95% = 3 / 11 / 24, minimum 2 |
| Harmonic mean of catches, receivers with ≥ 2 possessions (`step8_power.out`) | 10.72 |
| Teams (offence) | **17: 14 with one game, 3 with two (20 team-games)**; the PLAN's "15 amb 1 partit" is off by one |
| Per team-game | catches 5/50/95% = 133 / 171 / 201; possessions with a catch 58 / 64 / 70; receivers 10 / 11 / 12 |
| Closest defender at the catch | 201 defenders (176 one game, 25 two); catches per defender median 16; at-risk catches (rows 0..29) per defender median 13 |
| Season files, ten-game receivers | 199 of 199 have a season shots row, 191 a drives row; season attempts median 140 (5–95%: 17–318), gross of the ten games; catch-and-shoot attempts median 63 |
| Season catch-and-shoot split | `cns_attempts + od_attempts` = 35,907 of 38,029 attempts league-wide (the rest have no catch-and-shoot flag); equal to `attempts` on 14 of 199 receivers. The denominator used is `cns + od` (§3.3 S5) (league sums of the aggregate without the total rows: cns 17,357, od 18,550, attempts 38,029; recomputed by the verifier) |

League decision shares used in the synthetic probe were already published (step 7 `step7_counts.out` §G, summed over T bands): shoot 598, pass 1,031, dribble 1,316, drive 273, other 175 of 3,393; decided at the catch 612.

What these facts decide. (i) A card for one player is a card for one player-game for 87% of receivers: every number is labelled "in the games observed" (§13). (ii) With a median of 16 catches (13 possessions), a per-player mean is reliable only if players differ a lot (§1.3, §12.1). (iii) Two-game players are too few (25) for a precise between-game reliability (§6.4). (iv) Teams are one game each except three: the team summary is descriptive and describes the game (§9). (v) Season counts exist for every receiver and give the only per-player signal from many games (S5, §8.2).

### 1.2 Looks taken before this freeze (forking paths)

No per-player value of any card metric was computed on real data. One metric-level reliability quantity was: the step 7 design probe (`plans/probe_scripts/step7_counts.py`, section B, run on the real decision times of the 3,393 catches, 2026-12-08) printed the within-cell share of the variance of T (0.892 for T ≤ 2.9 s by receiver × game cell; 0.896 for all T) and the within-receiver share (0.902, all T). These shares are one minus the raw between-player share of P1; with the cell sizes they fix P1's expected reliability. This is a real-data look at the quantity Level 1 of §7 classifies for P1, taken before this design.

| Look | What was seen | What it could have influenced |
|---|---|---|
| Step 7 design probe on real T (`step7_counts.py` section B → `step7_design.md` §1.1, read 2026-12-08) | decision time T (commit) inside receiver × game cells: within-cell share of the variance 0.892, within-cell sd 0.587 s (T ≤ 2.9 s, n = 3,278, 224 cells) | the expectation for decision time below. **Inferred here by one-way ANOVA moments from those real-data shares (the arithmetic is new; its inputs are a real-data probe of T):** between-cell variance τ² ≈ 0.017 s², σ² ≈ 0.370 s², ICC ≈ 0.043; reliability ≈ 0.32 at the harmonic-mean receiver and ≈ 0.42 at the median; stabilization point n\* = σ²/τ² ≈ 22 catches. The rule of §7 was fixed with this expectation known; it was not tuned to it (the threshold 0.5 is a declared convention with a stated meaning, §7.1, set before the expectation was inferred). It also informed the choice of the classifying estimator (split-half rather than model-based, Q3) and the grid point ICC 0.05 of §12.1. |
| Step 5 / step 7 league decision counts | the five decision counts and 612 decided at the catch (league totals only) | the base rates of the synthetic binary metrics (§12.1) |
| This design's probes: `step8_counts.py` (§1.1), `step8_power.py` (synthetic metrics on the real identifiers, §12.1) | §1.1, §12.1 | the population, the split unit (possessions), the classifying reliability estimator, the interval method (HB, not plug-in EB), the expected power |

Status of each choice: **fixed by a source or a prior step**: population and decision definition (step 7), metrics' raw definitions (step 5 columns), shrinkage family (Efron & Morris, Brown [M8 §1–2]), step 6 values as delivered. **Fixed after the counts and synthetic looks above, before any per-player look**: the list of card metrics and exclusions (§3), split by possessions, the threshold and its two levels (§7), the validation (§8), the sentences (§13).

### 1.3 Status of the statements in this document

| Status | What |
|---|---|
| **Verified by an executed probe** (output next to the script) | every count of §1.1; the simulation tables of §12.1 |
| **Derived here** | the Spearman–Brown step and its harmonic-mean target with unequal n [M8 §4]; the step 6 shooter-effect reliability from posterior summaries (§3.3) |
| **Inferred from a real-data probe of T (not blind)** | the expectation for decision time (§1.2, §7.4) |
| **Declared convention, with its interpretation** | the 0.5 threshold (§7.1) |
| **Cited from a source that was read** | Efron & Morris 1975, Brown 2008, Franks et al. 2016 [M8]; Koo & Li 2016 (read by the verifier from the PMC HTML), only for a label |
| **Read in code, not executed** | step 6 `value_outputs.step_8`, `value_drive.player_table` / `binomial_shrinkage`, `value_shots.shooter_effects`; step 7 `hesitation_report` (`primary.json` keys); `value_binomial.fit_binomial_nuts`; key names may change while step 6 is being fixed (§10) |
| **Assumed, with the check that will be run** | a player's catches are exchangeable within a possession half (checked by comparing possession and alternate-catch splits, §6.1); that the season catch-and-shoot flag measures the same tendency as ten-game decision time (§8.2 is the check, not an assumption used elsewhere) |
| **Not known until the real fits** | every per-player value, every reliability, every rule outcome. No power statement is a result |

## 2. Standard method and what is done here

Estimating many players' rates from few observations is the textbook case for empirical Bayes: each player's estimate is pulled to the league value by an amount set by his number of observations and by how much players really differ, and this predicts held-out performance better than the player's own average [M8 §1, §2: Efron & Morris's 18 batters, efficiency 3.50; Brown's 567 batters, EB(MM) 0.593 of the naive error]. The size of the pull for player p is one minus the reliability of his raw mean, R_p = τ²/(τ² + σ²/n_p) [M8 §4]; so shrinkage and reliability are one quantity seen twice. Sports analytics measures whether a metric separates players with a variance decomposition ("discrimination") and whether it repeats across contexts ("stability") [M8 §3, Franks et al.]; the PLAN asks for the classical model-free version, split-half reliability with the Spearman–Brown step, and for a between-game version. Here: each card metric is fitted by a hierarchical model (Normal or Binomial player effect, NUTS, D46), its reliability is measured three ways (split-half by possession halves, classifying; model-based; Franks's bootstrap discrimination) plus the between-game version on the 25 two-game players, and a pre-declared rule (§7) decides what the card shows. Step 6's season values are already hierarchical estimates; step 8 computes their reliability from what step 6 delivers and applies the same rule.

**What a winning solution would do differently, and what is taken from that.** (1) It would not show 199 noisy numbers: it shows a number only where the data separate players, says so in one sentence, and shows the stabilization point (how many catches a player needs). Taken (§7, §13). (2) It would validate a ten-game tracking metric against something independent and larger: here the season catch-and-shoot share over 293 games (§8.2). Taken. (3) It would put the season tendencies, which are reliable, next to the ten-game tracking ones, which may not be (S5, step 6 values). Taken. (4) It would make the card interactive (viewer) and keep the README to one idea; the card lives in the viewer and a docs table, not in a third README figure (Q8). (5) It would not invent per-player costs (step 7 Q8). Kept.

## 3. Estimands: what enters the card and what does not

### 3.1 Ten-game tracking metrics, per receiver (P) and per closest defender (D)

Population: step 7's 3,393 catches (commit definition, not censored, T defined). Unit: the catch; the player effect is defined over the catches he made in the games observed. Primary = the player's **raw tendency** shrunk to the league (unadjusted for the situation); the situation-adjusted version is printed beside (Q2, §5.2).

| ID | Metric (per catch, then the player's mean) | Likelihood | Why on the card |
|---|---|---|---|
| P1 | **Decision time**, capped: min(T, 2.9 s), T = 0 for catches decided at or before the catch | Normal | the "velocitat de decisió" of Output 3; the cap is step 5's horizon (row 29), so the mean is a restricted mean over the support where the race was modelled; all 3,393 catches kept |
| P2 | **Decided at the catch** (T = 0) | Binomial | the zero-dose share (612 of 3,393), separately from P1 because step 7 found it a distinct group (split of β₁) |
| P3a–P3e | **Decision mix**: share of catches ending in shoot / pass / dribble / drive / other (commit definition) | Binomial, one versus the rest, each | what the player does with the ball; the role is the signal here [M8 §3: attribution vs acquisition] |
| P6 | **Openness at the catch**: log(1 + gap at catch) (`log1p_first_gap`), shown back-transformed in ft | Normal | how open he is when he receives; it is the start of the race |
| D1 | **Closing speed of the closest defender** (per catch: mean `approach_speed` over the at-risk rows 0..29 of step 5's person-period table in which the row's `defenderId` equals the catch's closest defender, ft/s; rows where another defender has become the closest are excluded and their count is printed; catches decided at the catch, or with no such row, do not enter) | Normal | the PLAN's negative result, now measured with the same rule as the offence (§7); expected to fail (D44) |

P4 and P5 are reserved for the adjusted versions (P1-adj, P6-adj; §5.2) and are not separate metrics.

### 3.2 What is excluded, and why

| Candidate | Excluded because |
|---|---|
| Per-player cost of hesitating (slope of points on T per player) | step 7 Q8 (user's decision), step 7 §13.2 |
| Per-player "implied cost" = league slope × the player's decision time | it is a monotone transform of P1 that reads as a per-player cost; same reason |
| Points after the catch per player (any horizon) | an outcome; with 16 catches its reliability is at the level of three-point percentage or worse [M8 §3: "over 50% of the variation in three point percentage ... is due to chance"]; and it would carry a causal reading |
| Per-player closing-curve parameters (half-life, amplitude) of step 4 | D44: not identifiable and dropped from every step 4 model; D1 is the descriptive check |
| Defender metrics other than D1 (gap allowed at the catch) | the gap at the catch is set mostly by the offence's action and the help defence; it is the same column as P6 seen from the other side and has no defensive reading |
| Ranks or percentiles of players | never printed; a viewer may sort only by a metric whose status is `separates_players` (§7.2), with intervals shown |

### 3.3 Season metrics (S), from step 6 and from the season shots file

| ID | Metric | Source and shrinkage | Reliability used by the rule (§7) |
|---|---|---|---|
| S1 | Drive value θ_p (DV1) and `V_drive(p)`, possession horizon | step 6 `step_8.json` → `drive_players` (DV1 hierarchical Binomial, NUTS) | step 6's `shrinkage` per player (`value_drive.binomial_shrinkage`: τ²/(τ² + 1/(n q(1 − q))), logit scale, averaged over draws), which is R_p in the sense of [M8 §4] |
| S2 | Turnover share and kick-out share of drives | step 6 `end_type_shares` (α, τ) and `end_type_draws_files` (season drives as trials, not net of the ten games, step 6 D74 (i); the card says 'season including these ten games') | `value_drive.binomial_shrinkage` on the draws file (it holds `alpha`, `tau`, `effect`), as S1 |
| S3 | Shooter effects, twos and threes (V1; LC-m companion) | step 6 `shooter_effects.tracking.{shooter_two, shooter_three}` (`player_id`, `mean`, `low`, `high`) and `label_contrast_companion` | R_p = 1 − Var_post(b_p)/τ̂², τ̂² the posterior median of the shooter (S3: `shot_value.draws.V1.sd_draws` for the block) or player (S4: `free_throws.player_sd`) sd squared; Var_post(b_p) from the 95% interval ends as ((high − low)/(2 × 1.96))², labelled; the law-of-total-variance τ̂² of the v1 is printed beside as a check |
| S4 | Per-shooter free-throw probability | step 6 `free_throws.per_player` (`mean`, `low`, `high`, `attempts`) and `player_sd` | R_p = 1 − Var_post(b_p)/τ̂², τ̂² the posterior median of the shooter (S3: `shot_value.draws.V1.sd_draws` for the block) or player (S4: `free_throws.player_sd`) sd squared; Var_post(b_p) from the 95% interval ends as ((high − low)/(2 × 1.96))², labelled; the law-of-total-variance τ̂² of the v1 is printed beside as a check |
| S5 | **Season catch-and-shoot share** of classified shots = `cns_attempts / (cns_attempts + od_attempts)`, **net of the ten games** (subtract the player's ten-game shots with `catchAndShoot` true / false from the events `shots` table) | new here: hierarchical Binomial (logit-Normal) with `value_binomial.fit_binomial_nuts`; counts only, no makes | model-based R_p (as S1); no split-half (totals only) |

S5 is the only season tendency directly about how fast a player gets rid of the ball, from 293 games; it is defined by the provider as "release ≤ 1.5s or complexShotType = catchAndShoot" (`opendata-basketball/docs/data_dictionary/shots.md`), so it concerns shots only. It enters the card and the convergent-validity check of §8.2.

### 3.4 Team summary (TM)

Per team-game (20) and per team (17): catches, possessions with a catch, P1, P2, P3a–e, P6 (offence) and D1 and the mean gap at the catch allowed (defence), as plain means with possession-cluster bootstrap intervals within the game(s) (§9). Descriptive; no shrinkage, no ranking, no team "skill".

## 4. Unit, population, horizon

- Unit: the catch (P, D); the drive, shot or free-throw attempt for S (step 6's units); the team-game for TM.
- Population: step 7's (§1.1); the 18 censored catches are excluded (their decision is not observed), as in step 7.
- No outcome enters any P or D metric. The decision type is the race's outcome in step 5 and is used here only as a description of what the player did (P3), never as a dependent variable of a test.
- No horizon: card metrics are at or after the catch, before the end of the decision.

## 5. Models

### 5.1 Primary fit per metric (hierarchical Bayes, NUTS)

- Normal metrics (P1, P6, D1): y_pi = α + u_p + e_pi, u_p ~ Normal(0, τ), e_pi ~ Normal(0, σ). Binomial metrics (P2, P3a–e): y_pi ~ Bernoulli(logit⁻¹(α + u_p)), u_p ~ Normal(0, τ) (the existing `value_binomial` layout with one block). Priors as D45 (data-scale half-Normal on τ and σ, Normal on α at the league mean). D46 convergence protocol; a fit that fails D46 is reported as failed and the metric gets status `fit_failed` (no card number).
- Displayed per player: posterior mean of α + u_p (Normal) or logit⁻¹(α + u_p) (Binomial) and its 2.5–97.5% posterior interval; R_p = τ²/(τ² + σ²/n_p) at the posterior median of (τ, σ) for Normal metrics, and for Binomial metrics R_p = τ²/(τ² + 1/(n_p q̄ (1 − q̄))) with q̄ = logit⁻¹(α) (the same formula step 6 uses, `binomial_shrinkage`), averaged over draws.
- Why HB for the displayed numbers and not plug-in EB: the probe (§12.1) shows the plug-in EB 95% interval covering the true player value in only 47–80% of players when the reliability at the median is 0.10–0.25 (τ̂ often 0); the hierarchical posterior carries the uncertainty of τ. Morris's corrected EB interval (Morris 1983, eqs. 4.1–4.2; read by the verifier: 'too wide, not too narrow, when S is small') is printed beside the HB interval for Normal metrics as a cross-check; both have coverage that is an average over players ('not frequentist confidence intervals because for fixed θ they have very low probability of covering θ_i' for an outlying player).
- EB(MM) (Brown eq. 4.6–4.7 [M8 §2]) on player means with v_p = s²_within/n_p is used where speed matters: the model-based reliability in §6.2, the validation of §8.1, the simulations. It is printed beside the HB τ.
- Printed for every metric: the Spearman correlation across players of n_p with the raw mean and its player-bootstrap interval; if it excludes zero, a sensitivity refit with log n_p in α (centred) is printed beside, labelled 'shrinkage target depends on volume'.

### 5.2 Adjusted versions (printed beside, never classifying)

P1-adj and P6-adj: the same model on the residual of a within-player (fixed-effects) regression of y on step 7's at-catch controls (`hesitation_data.add_controls`, excluding `log1p_first_gap` for P6), i.e. "compared with other players in similar situations at the catch"; the within-player slope keeps the player's tendency out of the adjustment (step 7 §6.1 reasoning). P3a–e-adj: zone and preceding action as fixed effects in the logit. Step 7 found the at-catch covariates explain 5.8% of T inside cells (zone 2.3%), so P1-adj is expected to be close to P1; the difference is printed.

### 5.3 Teammate-relative sensitivity

Every P metric refitted with team-game fixed effects (y minus the team-game mean before the player model): "compared with team-mates in the same game". It removes the team's system and the opponent from the player's number; it is printed in the viewer as a second line, labelled.

### 5.4 Rejected alternatives

| Alternative | Reason |
|---|---|
| Raw player means with confidence intervals | worse than the league mean at predicting held-out halves when reliability is low (Brown Table 2, noise-corrected TSE; probe §12.1 raw SSPE ratios) |
| Fixed-effect player estimates | same; no pooling |
| Positional groups as shrinkage targets (Brown's pitchers vs non-pitchers) | no position field in the data; a data-derived grouping (e.g. by S5) would be fitted on the same players; listed as a possible extension, not done |
| A per-player hazard (step 5 MNLogit with receiver effects) for decision speed | D44: player effects in the race models failed convergence and cannot be scored LOGO; P1 and P2 describe the same behaviour without a model of the race |
| Thresholds from guidelines (Koo & Li 0.5/0.75/0.9; Nunnally's 0.7) | Koo & Li: "there are no standard values for acceptable reliability using ICC" [M8 §4]; the threshold is a declared convention with a stated meaning (§7.1) |
| Ranking by posterior mean | rank uncertainty with these reliabilities spans most of the list; ranks are not printed (§3.2) |

## 6. Reliability

All on the real data, after the freeze, for every P and D metric (primary and adjusted).

### 6.1 Split-half by possession halves (classifying)

For each player with ≥ 2 possessions containing his catches (195 receivers; 192 defenders for D1 after the population and row filter of §3.1, 2,781 catches of 199 defenders, `step8_d1_counts.out`; the 201 / 195 / 11.9 figures are for all catches; the §12.1 defender rows used all catches and overstate D1's power), assign his possessions at random to two halves of equal count (±1); compute the two half-means; Pearson r across players (unweighted); repeat for 200 random splits (seeded); R_split = 2r̄/(1 + r̄) with r̄ the mean r over splits [M8 §4]. Possessions, not catches, are split because catches of one possession share the defence, the score and the clock (1.193 catches per receiver-possession); the alternate-catch split is printed beside it (the probe found it 0.00–0.03 higher with a planted possession component, §12.1). **Estimand:** the reliability of the raw mean of a player with the harmonic-mean number of catches (10.7 receivers; 10.3 defenders for D1, 11.9 for all catches), not the median [M8 §4; probe §12.1: split-half 0.523 against 0.544 at the harmonic mean and 0.640 at the median for ICC 0.10]. Interval: game-cluster bootstrap, 999 resamples of the ten games (a game drawn twice gives its players twice as distinct players), 50 splits per resample, percentile 95%.

### 6.2 Model-based (printed)

R(n) = τ̂²/(τ̂² + σ̂²/n) from the HB posterior medians, at the harmonic mean, the median and per player (R_p); EB(MM)'s τ̃² beside it. The stabilization point n\* = σ̂²/τ̂² (catches needed for R_p = 0.5; ∞ if τ̂ = 0) is printed for every metric. n\*_up (Level 2) and its game-bootstrap 95% interval are printed beside n\*.

### 6.3 Bootstrap discrimination (printed)

Franks et al.'s D = 1 − mean(BV_p)/Var(x̄_p) [M8 §3] with BV_p the variance of the player's mean over 200 resamples of his possessions (their game resampling one level down). Labelled "biased upward when players have few possessions" (probe §12.1: 0.325 against a true 0.246 at the median).

### 6.4 Between games (the PLAN's "entre partits"; printed, not classifying)

The 25 receivers (and 25 defenders) seen in two games: r between the two games' means, R_games = 2r/(1 + r), game-cluster bootstrap interval. This is a stability in Franks's sense (other opponent, other game script), and with 25 players it is imprecise: across simulated truths its sd was 0.09–0.43 (§12.1). Also printed: the split by halves of the game (periods 1–2 against 3–4, overtime with the second half) for every player with catches in both, a within-game temporal split that keeps all 195 players (192 defenders for D1).

## 7. Display rule (pre-declared)

### 7.1 Threshold 0.5, a declared convention

Under the model of §5.1 the card's point estimate for player p is R_p × (his own mean) + (1 − R_p) × (the league mean) [M8 §1, eq. 3.3; §2, eq. 4.4]. R_p ≥ 0.5 is the point at which the player's own catches weigh at least as much as the league average in his number, equivalently at which between-player variance is at least the sampling variance of his mean (signal ≥ noise), equivalently at which the card number's error variance, (1 − R_p)τ², is at most half the league mean's, τ². Below it the number on the card is mostly the league's. Choosing this break-even as the display point is a declared convention with that interpretation; it is not derived from a loss function; Koo & Li's label for ICC < 0.5 ("poor reliability") is the same number [M8 §4], quoted only as the conventional name. Step 6 used the same point ("half signal") for its drive reference grid (§12.2 item 8 there).

Koo & Li recommend evaluating reliability on the 95% interval, not the point [M8 §4]; Level 1 uses the point R_split and prints its interval beside it (an interval rule would make `separates_players` reachable only when the truth at the harmonic mean is well above 0.5 with ten games); Level 2 uses a lower quantile of τ² (§7.2), which is the interval-based part. At Level 2 the same 0.5 is applied to R_p^low, so a displayed player has R_p ≥ 0.5 at every τ² at or above τ²_low.

### 7.2 Two levels, one threshold

**Level 1, metric.** Status of each metric, in this order:
1. `fit_failed` if the HB fit fails D46.
2. `separates_players` if R_split ≥ 0.5 (point estimate; interval printed): a player with the harmonic-mean number of catches already has R ≥ 0.5.
3. `separates_high_volume_players` if R_split < 0.5 and at least one player has R_p^low ≥ 0.5 (i.e. n_p ≥ n\*_up).
4. `does_not_separate_players` otherwise (τ̂ ≈ 0 or n\*_up above every player's n).

**Level 2, player.** Within a metric of status 2 or 3, a player's number is shown in full when R_p^low ≥ 0.5, where R_p^low = τ²_low/(τ²_low + σ̂²/n_p), τ²_low is the 5% quantile of τ̃² (EB(MM), Brown eq. 4.6) over the 999 game-cluster resamples of §6.1, and σ̂² the pooled within-player variance (for Binomial metrics, 1/(n_p q̄(1 − q̄)) in place of σ̂²/n_p, on the logit scale as `binomial_shrinkage`). The corresponding stabilization point n\*_up = σ̂²/τ²_low (∞ if τ²_low = 0) is the number of catches printed in the sentences; otherwise it is shown greyed with "few catches: mostly the league average" (status 2) or not shown, with the same text (status 3). Under status 4 no player number is shown; the league value and the sentence of §13 are. For Binomial metrics τ̃² is the EB(MM) value on the logit scale with sampling variance 1/(n_p q̄(1 − q̄)), the same scale as σ̂²/n_p above.

R_p at the HB posterior median (§5.1) is still printed on every player line as the own-catch weight; it does not decide display. Why the lower quantile: with the point estimate, a no-effect metric displays at least one player in 16.5–21.7% of simulated seeds (verifier probe), above the 28/400 gate of §12.2.1; with τ²_low it displays none under the Normal null (0.0%) and in 1.0% of seeds under the binary null.

For S metrics there is no split-half (season totals): Level 1 uses the model-based R at the harmonic mean of the players' attempts or drives, with the same order and threshold; the card says "model-based reliability (season totals; no split-half possible)". Model-based reliability is less conservative than split-half (§12.1: at ICC 0.05, 35% against 5.5% of seeds pass at the median); S statuses are not comparable one-to-one with P/D statuses and the card says so: 'season status from the model (no split-half possible); less conservative than the ten-game split-half'. Level 2 for S metrics uses R_p^low with τ²_low the 5% quantile of the posterior of τ² (HB draws: step 6 draws files for S1-S2, the sd draws squared for S3-S4, the S5 fit); no game bootstrap exists for season totals. This is not simulated; §12.2 item 4 prints its false-display rate on synthetic Binomial totals with the real attempts per player. For S3 and S4, R_p^low = max(0, 1 − Var_post(b_p)/τ²_low) with Var_post(b_p) from the interval ends as in §3.3; for S1, S2 and S5, `binomial_shrinkage` with τ²_low in place of τ².

### 7.3 What the rule may and may not do

It decides what is displayed and which sentence is printed. It never changes a fit, never removes a player from a fit, and is not a hypothesis test (no multiplicity adjustment; nine P/D metrics and five S metrics each get a status; the family-wise null false-display rate of §12.2.1 is printed once for the nine P/D metrics). A metric that fails is a reported negative result, with its numbers in `docs/player_cards.md`.

### 7.4 Expected outcome, stated before the fit (not a result)

From §1.2: decision time P1 has an inferred ICC ≈ 0.04; at ICC 0.05 the probe's split-half passes 0.5 in 5.5% of seeds (§12.1), so `separates_high_volume_players` or `does_not_separate_players` are the likely statuses; at ICC 0.043 the point n\* has a 5–95% simulation range of 12–65 catches (0–134 receivers above it), and with n\*_up (Level 2, §7.2) at least one receiver is shown in about 31% of seeds at that ICC (median 0; verifier probe), so P1's card most likely shows the league value and the stabilization point only. Decision-mix shares (P3) depend on how much roles differ, which is unknown; at base 0.30 the rule passes in 0–24% of seeds for τ_logit ≤ 0.6 and 99.5% at 1.0. D1 is expected to fail (D44). **P1 is therefore not a blind test.** Its Level 1 status (expected 3 or 4) was predictable from a real-data look before the freeze (§1.2); the card and `docs/player_cards.md` say so in one sentence next to P1's status: 'An earlier look at the spread of decision times between players (step 7 design) made status [3 or 4] the expected result; the status found is [status]. The look was taken before the fit, so this is not a blind test.' The other metrics (P2, P3a–e, P6, D1) had no such look.

## 8. Validation

### 8.1 Held-out prediction (Brown's criterion, the LOGO substitute)

LOGO cannot validate player estimates: 174 of 199 receivers are in one game, so a held-out game's players are new (the D44 argument). **Declared deviation:** the held-out unit is a possession half within player. For each of the 200 splits of §6.1: fit EB(MM) on half A, predict half B's raw mean; Brown's estimated total squared error, TSE = SSPE − Σ_p s²_B,p/n_B,p (SSPE = sum over players with both halves of the squared difference between the prediction and half B's raw mean; the subtracted term is the expected SSPE of an oracle, Brown eq. 3.4–3.5, with s²_B the pooled within-player variance of half B; for Binomial metrics q̄_B(1 − q̄_B)/n_B,p) of EB, of the naive half-A mean and of the league mean; the raw SSPE ratios are printed beside; ratios TSE_EB/TSE_naive and TSE_mean/TSE_naive averaged over splits, game-cluster bootstrap interval. Pre-declared reading: "shrinkage validated" if the game-bootstrap 95% interval of TSE_EB/TSE_naive lies below 1 and that of (TSE_EB − TSE_mean)/TSE_naive does not lie above 0 (Brown's two comparators; the second condition allows a tie with the league mean, which the probe shows when reliability is low); otherwise "shrinkage not better than [the naive mean / the league mean] on held-out halves". The probe (raw SSPE ratios, not Brown's TSE): EB/naive 0.57–0.82 in every truth, mean/naive 0.57–1.28 (§12.1); the TSE ratios are further from 1.

### 8.2 Convergent validity against the season (S5)

Spearman correlation, across receivers with ≥ 1 net classified season attempt, between the posterior mean of P1 (decision time) and of S5 (season catch-and-shoot share); also P2 against S5. Interval: player bootstrap (999 resamples of receivers; the two sources are from disjoint games, so the game is not the cluster). Expected sign negative for P1 (faster deciders take more catch-and-shoot shots) and positive for P2. Sentences: interval excludes zero with the expected sign → "Players who decide faster after the catch in these ten games also take a larger share of their season shots as catch-and-shoot (Spearman [ρ], 95% interval [l, u]; [k] players)." Interval includes zero → "Decision time in ten games does not line up with the season catch-and-shoot share (Spearman [ρ], interval [l, u])." Wrong sign excluded from zero → the same numbers with "the opposite direction to the expected one". It never changes a status of §7 (it is evidence about validity, not reliability); no power is stated (it depends on an unknown link between the two measures).

### 8.3 Calibration of the rule and of the intervals (implementation, §12.2)

## 9. Team summary (descriptive)

- Per team-game: the metrics of §3.4 as plain means, 95% possession-cluster bootstrap intervals within the game (999 resamples of possessions), labelled "variation within this game, not the team's level over a season".
- The 3 two-game teams: both games and the pooled mean; the difference between their two games is printed with its interval as the only team-level look at game-to-game variation.
- Opponent: each team-game row names the opponent; the defensive columns are the opponent's offence seen from the defence.
- League reference line: the mean over all 20 team-games and its game-cluster bootstrap interval.
- Not done: team shrinkage (one game per team for 14 of 17; a team effect is confounded with the game and the opponent), team ranking, any team "style" label.

## 10. Dependencies (files and exact keys)

Step 8 validates every key at load and fails with the list of missing keys (step 7 §16b.6 convention); key names below were read in code on 2026-12-08 while step 6 was being fixed.

| Source | File | Keys read |
|---|---|---|
| Step 5 data | via `race_data.person_period(episodes, panel, COMMIT)`, `time_zero_table` | `episode_id`, `row`, `cause`, `dead_ball_censored`, `approach_speed`; `log1p_first_gap`, `zone`, `preceding_action` |
| Step 7 data code | `hesitation_data.catch_population(episodes, panel, rows, "commit")`, `add_controls` | `T`, `decided_at_catch`, `decision`, `censored`, `receiverId`, `defenderId`, `gameId`, `offTeamId`, `possession`, `cell` (after step 7 is merged to master); step 8 drops `censored == True` itself (3,393 after the drop; checked at load against §1.1) |
| Step 6 | `<cache>/value/outputs/step_8.json` | `shooter_effects.label_contrast_companion` (`player_id` + columns), `shooter_effects.tracking.shooter_two` / `.shooter_three` (`player_id`, `mean`, `low`, `high`), `shooter_curves`, `free_throws.per_player` (`player_id`, `mean`, `low`, `high`, `attempts`), `free_throws.player_sd`, `drive_players.possession.players[]` (`player_id`, `drives`, `rate`, `theta`, `v_drive`, `v_drive_dv_k`, `shrinkage`, `league_posterior`), `drive_players.possession.average_player`, `end_type_shares.turnover` / `.kickout` (`alpha`, `tau`, `diagnostics`), `end_type_draws_files`; `shot_value.draws.V1.sd_draws` |
| Step 6 | `<cache>/value/outputs/drive_value.json`, `verdicts.json` | `horizon`, `causal`, `population`; `verdicts.drive` (the DV rules' outcomes, printed next to S1) |
| Step 7 | `<cache>/hesitation/outputs/primary.json` | `evidence`, `sentence`, `headline`, `causal` (league footer only, Q7); `dose_response` (spline curve and band; read only when `evidence` ∈ {a, b}) |
| Step 10 | `<cache>/robustness/...` (name fixed by step 10's implementation) | the λ estimate or λ_max (§11 item 6); optional: if absent, item 6 prints "step 10 not run" |
| Season files | `opendata-basketball/data/aggregates/acb_shotsaggregates_20252026.csv` | `player_id`, `team_name` (rows "total" dropped), `cns_attempts`, `od_attempts`; events `shots` table `playerId`, `gameId`, `catchAndShoot` for the ten-game subtraction |

Every step 6/7/10 file is rejected if its `synthetic` flag is true (as step 7's loader of step 6, review M5).

The step 6 player ids follow the project's alias table (D17); a ten-game receiver without a step 6 row gets "no season value" (never the league value presented as his).

## 11. Sensitivity analyses (pre-declared; none changes a status)

1. Adjusted versions (§5.2). 2. Teammate-relative versions (§5.3). 3. Alternate-catch split-half. 4. Release definition of T (step 5 primary) for P1, P2, P3. 5. Excluding catches with an extrapolated receiver or gap-defender keyframe at the catch (step 10 T4-c's flag; 3.6% of keyframes are extrapolated in step 4's data). 6. **Persistent tracking error and P6:** step 10 (§3) tests a per-player offset in the gap error; with λ from step 10 (or λ_max ≈ 2.1 if λ is not identified), the variance a per-player offset of λ × D22 sigma would add to the between-player variance of P6, printed as the share of τ̂² it could explain (an upper bound on the part of P6's "signal" that is tracking error). 7. P1 without the cap (all T, the 3.4% tail included). 8. Defender D1 restricted to the defender's own matchup (`assigned`) instead of the closest (step 4 D38 definition), (`person_period(..., gap=ASSIGNED_AT_CATCH)`, `closing_data.ASSIGNED_AT_CATCH`; the column `assigned_defenderId` exists).

## 12. Simulation studies

### 12.1 Measured before the freeze (synthetic metrics on the real identifiers; 200 seeds per truth)

`plans/probe_scripts/step8_power.py` → `step8_power.out` (2026-12-08, 63 s on 2 threads). Normal truths: y = u_p (+ w_possession) + e with ICC ∈ {0.02, 0.05, 0.10, 0.20} and a possession share ∈ {0, 0.10} (a declared grid with no source; 0.05 is near the ICC inferred for decision time, §1.2). Binary truths: logit-Normal player effects, base ∈ {0.08, 0.18, 0.30} (the league shares of drive/other, decided at catch/shoot, pass, §1.1), τ_logit ∈ {0.3, 0.6, 1.0}. Estimators as §6 (20 splits per seed instead of 200; 50 possession resamples).

| Truth (receivers) | true R at harmonic / median | split-half mean (sd); P(≥ 0.5) | model at median (sd); P(≥ 0.5) | Franks D | between games mean (sd) | SSPE EB/naive; mean/naive (raw, not Brown's TSE) | plug-in EB coverage |
|---|---|---|---|---|---|---|---|
| ICC 0.02 | 0.180 / 0.246 | 0.170 (0.138); 0.000 | 0.227 (0.160); 0.055 | 0.325 | 0.227 (0.369) | 0.594; 0.598 | 0.753 |
| ICC 0.05 | 0.361 / 0.457 | 0.366 (0.098); 0.055 | 0.453 (0.102); 0.345 | 0.489 | 0.502 (0.230) | 0.652; 0.691 | 0.932 |
| ICC 0.10 | 0.544 / 0.640 | 0.523 (0.076); 0.675 | 0.626 (0.057); 0.985 | 0.618 | 0.662 (0.167) | 0.710; 0.835 | 0.943 |
| ICC 0.20 | 0.728 / 0.800 | 0.715 (0.043); 1.000 | 0.796 (0.025); 1.000 | 0.774 | 0.825 (0.088) | 0.781; 1.189 | 0.951 |
| ICC 0.05 + possession 0.10 | 0.353 / 0.449 | 0.328 (0.109); 0.045 (catch split 0.354) | 0.448 (0.112); 0.355 | 0.463 | 0.425 (0.265) | 0.629; 0.662 | 0.926 |
| ICC 0.10 + possession 0.10 | 0.535 / 0.632 | 0.526 (0.072); 0.645 (catch split 0.545) | 0.637 (0.061); 0.980 | 0.621 | 0.680 (0.135) | 0.701; 0.826 | 0.942 |
| binary base 0.08, τ 0.3 / 0.6 / 1.0 | 0.070 / 0.100; 0.256 / 0.339; 0.537 / 0.634 | 0.068; 0.256; 0.533 — P 0.000 / 0.030 / 0.645 | 0.168; 0.299; 0.605 | 0.237; 0.388; 0.621 | 0.078; 0.301; 0.658 | EB/naive 0.58–0.72 | 0.474 / 0.738 / 0.931 |
| binary base 0.18, τ 0.3 / 0.6 / 1.0 | 0.127 / 0.178; 0.377 / 0.474; 0.634 / 0.721 | 0.109; 0.370; 0.625 — P 0.005 / 0.080 / 0.960 | 0.183; 0.462; 0.720 | 0.274; 0.491; 0.701 | 0.176; 0.472; 0.735 | 0.57–0.74 | 0.649 / 0.926 / 0.943 |
| binary base 0.30, τ 0.3 / 0.6 / 1.0 | 0.167 / 0.231; 0.440 / 0.540; 0.674 / 0.755 | 0.158; 0.422; 0.664 — P 0.000 / 0.235 / 0.995 | 0.226; 0.530; 0.754 | 0.318; 0.534; 0.734 | 0.230; 0.579; 0.804 | 0.60–0.75 | 0.802 / 0.944 / 0.948 |
| defenders, ICC 0.02 / 0.05 / 0.10 / 0.20 | 0.195 / 0.246; 0.385 / 0.457; 0.569 / 0.640; 0.748 / 0.800 | 0.183; 0.361; 0.551; 0.741 — P 0.000 / 0.045 / 0.800 / 1.000 | 0.234; 0.420; 0.626; 0.796 | 0.308; 0.463; 0.625; 0.785 | 0.217 (0.424); 0.458; 0.696; 0.823 | 0.61–0.81 | 0.780–0.948 |

Read: (i) the split-half estimates the reliability at the harmonic-mean player (within 0.03 of it, below it in all but one truth) and is the conservative of the estimators; it passes 0.5 when the truth at the harmonic mean is about 0.53–0.54 in about two thirds of seeds, and in at most 8% of seeds when it is ≤ 0.39. (ii) The model-based estimate is unbiased for the reliability at the median, with sd 0.03–0.21 (largest for rare binary metrics). (iii) Franks's bootstrap discrimination is biased upward by up to 0.14 at low reliability (few possessions per player), so it is printed, not classifying. (iv) The between-game estimate on 25 players has sd 0.09–0.43: it cannot classify. (v) Shrinkage beats the naive mean on held-out halves in every truth (raw SSPE ratio 0.57–0.82); it is within 0.01 of the league mean when the reliability at the median is ≤ 0.25 (slightly worse in two binary truths: 0.579 against 0.572 and 0.574 against 0.573) and better otherwise; the league mean beats the naive mean whenever reliability at the median is below about 0.7. (vi) The plug-in EB interval under-covers (47–80%) when the reliability is ≤ 0.25, which is why the card's intervals come from the hierarchical posterior. (vii) A possession component makes the alternate-catch split slightly optimistic (+0.02 to +0.03), which is why possessions are split. P3e (other, base 0.052) is rarer than any simulated truth; its Level 1 pass probability is lower than the base-0.08 row's (0–65%); §12.2 item 3 measures it.

### 12.2 Run at implementation (real structure, after the freeze; 400 seeds unless stated)

1. **Null calibration of the rule:** each metric's values permuted across catches within game (keeps the game and the metric's distribution, breaks the player link); share of seeds with R_split ≥ 0.5 (Level 1 false pass) and with any player R_p^low ≥ 0.5 (Level 2 false display); also printed: the share with any player R_p ≥ 0.5 at the point estimate (not used), and the family-wise share of seeds in which at least one of the nine P/D metrics falsely displays a player. If either exceeds `race_simulation.calibration_threshold(400, 0.05)` (28 of 400), the metric's status is printed with "rule not calibrated for this metric" and the card shows the league value only.
2. **HB interval coverage** (plasmode): synthetic player effects at the fitted τ̂ and at τ̂/2 added to the permuted data, 100 seeds (NUTS cost), share of players whose 95% interval covers the truth; printed. Coverage is printed overall and for the players in the top and bottom decile of the synthetic truth.
3. **Power of Level 1 at the fitted values** (post-fit description, labelled as such, as step 6 §12.2 item 8(c′)).
4. **S1-S5 and the step 6 values:** on synthetic Binomial totals with the real attempts or drives per player and a known τ: (a) the model-based reliability against the true one (for S3/S4 also the law-of-total-variance value of §3.3, printed beside); (b) with no player effect, the share of seeds with any player R_p^low ≥ 0.5 (Level 2 false display, posterior 5% quantile of τ², §7.2); it must be ≤ 28 of 400, else the metric is printed with "rule not calibrated for this metric".

## 13. Sentences (exact; bracketed numbers filled by the run)

Scope line on every player card: "Ten-game numbers describe [name] in the [g] game(s) observed ([n] catches, [m] possessions), with those team-mates and against those opponents. They are not season ratings. Season numbers come from ACB 2025-26 outside these ten games."

| Status | Sentence |
|---|---|
| `separates_players` | "[Metric] separates players in these ten games: for a player with [n_h] catches, [R_split]% of the spread between players is not chance (split-half by possessions; 95% interval [l, u]). Each player's value is pulled toward the league average ([league]) in proportion to how few catches he has." |
| `separates_high_volume_players` | "[Metric] does not separate most players in ten games: for a player with [n_h] catches only [R_split]% of the spread is not chance. Allowing for the uncertainty in how much players differ, a player needs about [n\*_up] catches (about [n\*] at the point estimate) for his own catches to count as much as the league average; [k] players reach that and are shown." |
| `does_not_separate_players` | "[Metric] does not separate players in ten games: the differences between players are no larger than chance would make them (split-half [R_split], 95% interval [l, u]). The league value is [league]." |
| `fit_failed` | "[Metric]: the model did not converge ([diagnostic]); no player values are shown." |
| player line, R_p^low ≥ 0.5 | "[value] (95% interval [l, u]; own-catch weight [R_p]%)" |
| player line, R_p^low < 0.5 | "[n] catches: too few to show his own value with confidence; the league average ([league]) is the better guide (model weight on his own catches [R_p]%)" (status 2, greyed) / "fewer than [n\*_up] catches: not shown" (status 3) |
| between games (always) | "Players seen in two games ([k]): the agreement between their two games is [R_games] (95% interval [l, u]); with [k] players this is imprecise." |
| P1 status note (always, next to P1's status) | "An earlier look at the spread of decision times between players (step 7 design) made status [3 or 4] the expected result; the status found is [status]. The look was taken before the fit, so this is not a blind test." |
| D1 under status 4 | "Closing speed does not separate defenders in ten games, as the closing-curve model already found (D44)." |
| step 7 footer (Q7) | "League result (step 7): [step 7 sentence]. This is an average over all catches; it is not a cost for this player." |

Forbidden: "better/worse decision-maker", "skill", "elite", "hesitates too much", any per-player cost, "causes", any rank or percentile, "reliable" for a metric below 0.5, "fast/slow" for a player whose R_p^low < 0.5 (the posterior mean may be printed, the adjective may not).

## 14. Outputs (schema)

New CLI subcommand `advantage-race cards`, outputs under `<cache>/cards/outputs/`:

1. `player_cards.json`: per metric {`id`, `definition`, `likelihood`, `league` (posterior of α), `tau`, `sigma`, `n_star`, `tau2_low`, `reliability` {`split_half` (estimate, interval, harmonic n), `split_catch`, `model` (at harmonic, median), `franks`, `between_games` (k, estimate, interval), `game_halves`}, `status`, `sentence`, `validation` (§8.1), `calibration` (§12.2.1), `adjusted`, `teammate_relative`, `players` [{`player_id`, `name`, `team`, `games`, `catches`, `possessions`, `mean`, `low`, `high`, `raw_mean`, `reliability`, `n_star_up`, `reliability_low`, `shown`}]}; `causal = false`.
2. `season_cards.json`: S1–S5 with their source keys, reliabilities and statuses; `convergent_validity` (§8.2).
3. `team_summary.json`: §9.
4. `inputs.json`: step 6/7/10 file hashes and keys read; seed; population counts.
5. `docs/player_cards.md` (written by the command): the metric table with statuses and sentences, the reliability table, the validation, the team table; per-player rows only for shown players.
6. Viewer: a "Players" page (worktree `viewer` design) reading these files: pick a player → scope line, P metrics with status badges, S metrics, the league footer; pick a team → §9. If step 7's `evidence` is (a) or (b): the player's histogram of capped T over the league E1 spline and band from step 7's `dose_response` section, with the Q7 label; no per-player value is computed from them (test: the cards JSON holds no field combining a player's T with step 7's slope).

## 15. Compute

Measured: the counts probe 1.8 s; the power probe (20 truths × 200 seeds × 20 splits, 50 bootstrap resamples) 63 s on 2 threads. Estimated, not measured: HB fits (about 9 primary + 9 adjusted + 9 teammate-relative + 5 S metrics, Normal or Binomial, ≤ 3,393 rows, ≤ 201 effects) at seconds to a minute each with the D46 protocol: 10–40 min; split-half with 200 splits and 999 game resamples × 50 splits per metric: 2–6 min per metric (bincount operations, scaled from the probe), 20–60 min in total; §12.2 items 1, 3, 4 at 400 seeds: under 30 min; item 2 (100 NUTS plasmodes × 2 τ values × the passing metrics): 1–3 h. Total 2–5 h on 2 workers, after steps 6 and 7 deliver; it fits the run order of `docs/design/step10_design.md` §9 (step 8 run after step 7 and tier B).

## 16. Test plan (behaviour)

1. Split-half: on synthetic data with no player effect the mean r is 0 within Monte Carlo error; with σ = 0 it is 1; halves never split a possession; each player's halves differ by at most one possession.
2. Spearman–Brown and harmonic target: on synthetic unequal-n data the split-half estimate matches τ²/(τ² + σ²/n_harmonic) within 3 Monte Carlo se.
3. EB(MM) equals Brown's eq. 4.6–4.7 on a hand-computed example (5 players); τ̃² = 0 when the spread is below the sampling variance.
4. R_p for Binomial metrics equals `value_drive.binomial_shrinkage` on the same draws.
5. Display rule: a function maps (fit converged, R_split, max R_p^low) to the four statuses exactly; a player with R_p^low < 0.5 never gets a full line; status 4 prints no player number; the sentence builder never prints a forbidden word (list in §13) and never prints "separates" for a status other than 2. Under a synthetic metric with no player effect (400 seeds on the real structure), the Level 2 false-display rate is ≤ 28/400.
6. No outcome column (`*points*`, `shot_made`, `*turnover*` of the episodes table) enters any P or D metric (guard on column names, as step 7 test 8).
7. Season subtraction: on a synthetic season and ten-game table the net counts equal the hand count; "total" rows never enter; a player with a negative net count fails loudly and is listed. and on the real data the ten-game `catchAndShoot` counts are ≤ the season `cns_attempts` (and the complement ≤ `od_attempts`) for every receiver; a violation is listed and the player gets 'no season value'
8. Step 6/7 loaders reject files missing a key of §10 and print the missing keys. and reject a file with `synthetic: true`.
9. Team summary: the possession bootstrap resamples possessions within the team-game only; the league line uses all 20 team-games.
10. The game-cluster bootstrap of R_split treats a game drawn twice as two sets of distinct players.
11. D1 never averages a row whose `defenderId` differs from the catch's closest defender.
12. The P1 card always prints the P1 status note of §13, whatever the status.

## 17. Decisions for the user (with recommendation)

| Q | Question | Recommendation and reason |
|---|---|---|
| Q1 | Output 3 says "velocitat de decisió vs cost". Step 7 Q8 (your decision) excludes per-player costs. What does the card set decision speed against? | **Against what the player does and how open he is (P2, P3, P6) and against his season tendencies and option values (S1–S5); and, in the viewer only and only if step 7's outcome is (a) or (b), the player's raw distribution of decision times drawn over step 7's league dose–response curve (no number derived from the pair, the curve labelled 'league average over all catches, not this player's cost'); under step 7 outcome (c) or inconclusive, the footer sentence only (Q7).** Any per-player "cost" axis, even league slope × his time, is a per-player cost in disguise (§3.2). PLAN Output 3 text to be amended: "velocitat de decisió (amb shrinkage i reliability), què fa i com d'obert rep, valors de temporada; al visor, la seva distribució sobre la corba de lliga del pas 7 si n'hi ha; resum d'equip descriptiu". Verifier (M-5): the replacement axis is compliant; the conditional overlay on step 7's league curve is the better Q8-compliant reading of Output 3. **User decision (2026-12-08, before any fit):** as recommended. |
| Q2 | Primary = raw tendency (unadjusted) with the situation-adjusted and team-mate-relative versions beside? | **Yes.** The card describes what the player does in his catches (attribution in Franks's sense [M8 §3]); adjustment changes little for decision time (covariates explain 5.8% of T inside cells, step 7) and removes the role for the decision mix. **User decision (2026-12-08, before any fit):** yes, as recommended. |
| Q3 | Display rule: one threshold, 0.5, at two levels; split-half by possessions classifies the metric, R_p^low the player? | **Yes.** 0.5 is the break-even of the shrinkage weight, a declared convention with a stated meaning (§7.1). Alternative: classify with the model-based reliability at the median (less conservative: at ICC 0.05 it passes in 35% of seeds against 5.5% for split-half, §12.1). Verifier (M-3, B-1): one threshold and split-half at Level 1, with M-3's wording; decide it knowing B-1 (Q11). Level 2 is decided in Q3b. **User decision (2026-12-08, before any fit):** yes, as recommended (one threshold 0.5; split-half classifies the metric, R_p^low the player), taken knowing B-1 (Q11). |
| Q3b | Level 2 (which players are shown under status 3): point τ̂ (shows the right high-volume players more often; displays someone for a no-effect metric in ~17% of seeds, failing §12.2.1) or the 5% game-bootstrap quantile of τ² (calibrated, 0–1% under the null; at decision time's expected ICC, shows players in about one seed in three)? | **τ²_low** (M-1). The point rule would be switched off by §12.2.1 for every metric. **User decision (2026-12-08, before any fit):** τ²_low. |
| Q4 | Intervals from the hierarchical-Bayes posterior (NUTS) instead of plug-in EB? | **Yes.** Plug-in EB covers 47–80% when reliability is low (§12.1). Cost: minutes per metric. Verifier (m-3): yes, with Morris's interval beside. **User decision (2026-12-08, before any fit):** yes, as recommended (HB intervals, Morris's interval beside). |
| Q5 | Include the defender metric D1 (closing speed), expected to fail? | **Yes.** It turns the PLAN's negative result into a measured one with the same rule as the offence, at no extra method; no-cuts decision. Verifier (M-2): yes, after M-2's attribution fix (only rows where the closest defender is the catch's closest defender). **User decision (2026-12-08, before any fit):** yes, as recommended (with M-2's row filter). |
| Q6 | Add the season catch-and-shoot share (S5) to the card and use it as the convergent-validity check of decision time (§8.2)? | **Yes.** It is the only per-player signal about quickness from 293 games; counts only (no makes), net of the ten games. **User decision (2026-12-08, before any fit):** yes, as recommended. |
| Q7 | Show step 7's league sentence in the card footer? | **Yes, with the fixed text "This is an average over all catches; it is not a cost for this player".** Without it, a reader asks why speed matters; with a per-player number it would break Q8. **User decision (2026-12-08, before any fit):** yes, as recommended, with the fixed text. |
| Q8 | README: keep the two figures (court map, race); the cards live in the viewer and `docs/player_cards.md`, with one README sentence? | **Yes.** The README limit is 2 figures and both are taken; the lesson recorded in the PLAN ("una idea, una figura, eina interactiva") puts the card in the tool. **User decision (2026-12-08, before any fit):** yes, as recommended. |
| Q9 | Accept possession halves within player as the held-out validation (declared deviation from LOGO)? | **Yes.** LOGO cannot score players who appear in one game (174 of 199; D44's argument); Brown's held-out-part validation is the published one for player rates [M8 §2]. Verifier (M-4): yes, with Brown's TSE (noise-corrected), raw SSPE ratios beside. **User decision (2026-12-08, before any fit):** yes, as recommended (Brown's TSE, raw SSPE ratios beside). |
| Q10 | Correct the PLAN's risk line "17 equips (15 amb 1 partit)" to "(14 amb 1 partit, 3 amb 2)"? | **Yes**, from `step8_counts.out`; the same figure is in step 7 §8.2. Note: the verifier reproduced 17 teams, 14 with one game and 3 with two, 20 team-games, identical on offence and defence; PLAN.md line 45 says "15 amb 1 partit": the PLAN is wrong. PLAN.md is not edited by this design; the user or the coordinator applies it. **User decision (2026-12-08, before any fit):** yes, as recommended; PLAN.md line 45 already corrected to "17 equips (14 amb 1 partit, 3 amb 2)" (checked 2026-12-08). |
| Q11 | The decision-time ICC used in §1.2 and §7.4 comes from a real-data probe of T (step 7 design, `step7_counts.py`), i.e. a look at the quantity the rule classifies. Accept it as disclosed, with P1 labelled 'status expected before the fit', and confirm Q3 knowing it? | **Yes**, with the label. The look pushes toward the negative result (the conservative estimator was kept); the alternative, dropping P1 from the card, loses the PLAN's main metric for no gain. **User decision (2026-12-08, before any fit):** YES: the prior look at real T from the step 7 design probe is accepted as disclosed; it is declared in the README; P1 is labelled 'status expected before the fit' (wording on the card: the P1 status note of §13). |
| Q12 | Level 2 for the season metrics S1–S5 (§7.2, S paragraph, text R5 of `plans/verify_step8_design_v11.md`): τ²_low = the 5% quantile of the posterior of τ² (no game bootstrap exists for season totals). The verifier flags this as a new choice that needs explicit acceptance. Accept it? | **Yes** (verifier's text, applied in §7.2): it is the season analogue of Q3b's lower quantile; it is not simulated, and §12.2 item 4 prints its false-display rate. Alternative: the posterior median of τ² (the point rule Q3b rejected for P/D). **User decision (2026-12-08, before any fit):** YES — Level 2 for S1–S5 uses the posterior 5% quantile of τ² (R5), consistent with Q3b. |

## 18. Flags

1. Most card numbers are player-in-these-games numbers (87% of receivers have one game). The card cannot separate a player's habit from his team's system or his opponent that night; §5.3 shows the team-mate-relative version and §6.4 the two-game agreement, both labelled.
2. The decision-time expectation of §1.2 is inferred, by one-way ANOVA moments, from step 7's real-data cell-level variance shares (a look at the quantity Level 1 classifies for P1, B-1); if it holds, the card's main tracking metric will show few or no players (Level 2 uses τ²_low, §7.2, and shows at least one receiver in about 31% of seeds). That is the result to report, not a reason to change the threshold, which is a declared convention (§7.1).
3. P6 (openness) can carry persistent per-player tracking error (step 10 §3); §11 item 6 prints how much.
4. S1–S4 are step 6's estimates; their reliability comes from step 6's model (no split-half on season totals). S3/S4 reliability uses step 6's posterior sd and a Normal approximation of each player's posterior variance from the interval ends.
5. Decision types (P3) are step 5's race outcome; on the card they are descriptions of what was done, never tested against anything.
6. Step 6 keys were read while step 6's code was being fixed; the loader enforces §10 at run time.

## 19. Changelog

### 19.1 v1 → v1.1: verification `plans/verify_step8_design_v1.md`

| ID | Section(s) changed |
|---|---|
| B-1 | §1.2 (opening sentence; first row of the table: label, inference wording, last cell), §7.4 (P1 not a blind test), §17 Q11 (new) |
| M-1 | §7.2 (Level 1 item 3; Level 2; paragraph after Level 2), §6.2, §7.4 (expected outcome), §12.2 item 1, §16 test 5, §17 Q3b (new) |
| M-2 | §3.1 D1, §11 item 8, §16 test 11 (new), §17 Q5 note |
| M-3 | §7.1 (interpretation; Koo & Li paragraph), §1.3 (threshold moved to "Declared convention"), §17 Q3, `research/methods_step8.md` §0 Koo & Li row |
| M-4 | §8.1 (TSE definition; probe sentence), §17 Q9 note |
| M-5 | §17 Q1 (recommendation and PLAN Output 3 amendment text), §14 item 6, §10 Step 7 row |
| m-1 | §5.1 (volume check), §7.3 |
| m-2 | §7.2 (S metrics paragraph) |
| m-3 | §5.1 (Morris interval beside), §12.2 item 2, §17 Q4 note, `research/methods_step8.md` §0 Morris row |
| m-4 | §3.3 S2, S3, S4 rows; §10 Step 6 row; §18 Flag 4 |
| m-5 | §3.3 S2 row (source cell) |
| m-6 | §10 (paragraph after the table), §16 test 8 |
| m-7 | §10 Step 7 data row |
| m-8 | §12.1 read |
| m-9 | §12.1 read (i) |
| m-10 | §1.1 last row |
| m-11 | §16 test 7 |
| Verifier's task answers 6–7 | §17 Q1, Q3, Q4, Q5, Q9 notes; Q10 note (PLAN.md not edited here) |

Applied in the second pass (v1.1.1, `verify_step8_design_v11.md`): the §7.1 heading, §1.2 row 1, preamble and §5.4 now call 0.5 a declared convention; §18 Flag 2 states the real-data origin of the expectation; §1.3 separates it from "Derived here"; Level 2 (R_p^low) carried to §7.2 item 4, §13, §14, §16 test 5, Q3 and the S metrics; §5.4 and §12.1 label raw SSPE ratios as such; the P1 label sentence is in §13 and §16.

### 19.2 v1.1 → v1.2: verification `plans/verify_step8_design_v11.md` and the user's decisions

| ID | Section(s) changed |
|---|---|
| T1 | §7.1 heading |
| T2 | §1.2 table, first row, last cell |
| T3 | preamble, "What this design must not do" |
| T4 | §5.4 row "Thresholds from guidelines" |
| T5 | §18 Flag 2 |
| T6 | §1.3 ("Derived here" row; new row "Inferred from a real-data probe of T"; Koo & Li source wording) |
| T7 | §19.1 last paragraph |
| T8 | `research/methods_step8.md` §4 last paragraph |
| T9 | `research/methods_step8.md` §5 rows "Threshold 0.5" and "Interval method" (optional header "v1" → "v1.1" not applied: the design is now v1.2) |
| T10 | §5.4 row "Raw player means with confidence intervals" |
| T11 | §12.1 table header; read (v) |
| T12 | §7.4 quoted P1 sentence |
| T13 | §13 new row "P1 status note"; §16 test 12 (new); §7.1 last paragraph |
| T14 | none (per the verifier) |
| R1 | §7.2 Level 1 item 4 |
| R2 | §13 `separates_high_volume_players` sentence |
| R3 | §13 player-line rows |
| R4 | §13 Forbidden list; §16 test 5; §17 Q3 |
| R5 | §7.2 S paragraph (appended); §17 Q12 (new; accepted by the user 2026-12-08) |
| R6 | §7.2 Level 2 (Binomial logit-scale sentence); §7.2 paragraph after Level 2 (null rates) |
| R7 | §14 item 1 (`tau2_low`; `n_star_up`, `reliability_low`) |
| R8 | §6.1 (D1 counts recomputed after the row filter). Structure-only recount: `plans/probe_scripts/step8_d1_counts.py` → `step8_d1_counts.out` (identifiers and row positions only; no speed value, no outcome). Without the filter it reproduces §6.1 (201 defenders, 195 with ≥ 2 possessions, harmonic mean 11.87); D1's population (not decided at the catch, ≥ 1 at-risk row whose `defenderId` is the closest defender): 2,781 catches, 199 defenders, 192 with ≥ 2 possessions, harmonic mean 10.30 catches; the row filter itself removes 2,312 of 23,612 at-risk rows and no catch, the drop comes from catches decided at the catch. |
| User decisions 2026-12-08 | §17 Q1–Q11 and Q3b, one "User decision" note each (Q1–Q10 as recommended, Q3b τ²_low, Q11 yes with the README declaration and the P1 label) |
| User decision Q12 (2026-12-08) | §17 Q12: YES, Level 2 for S1–S5 uses the posterior 5% quantile of τ² (R5), consistent with Q3b |
| Header | "v1.2 — closed for implementation"; the verifier's deferred items listed in the preamble |

### 19.3 v1.2 → v1.2.1: verification `plans/verify_step8_design_v12.md` (header unchanged: closed for implementation)

| ID | Section(s) changed |
|---|---|
| F1 (R8) | §6.1 D1 counts (192 defenders, 2,781 catches of 199 defenders; estimand 10.3 for D1, 11.9 for all catches); "keeps all 195 players (192 defenders for D1)" (optional §1.1 clause not applied) |
| F2 (R5/Q12) | §12.2 item 4 replaced (S1–S5, Level 2 false display); removed from the deferred list in the preamble, which the verifier says it discharges |
| F3 (R5) | §7.2 S paragraph: R_p^low for S3/S4 and for S1, S2, S5 |
