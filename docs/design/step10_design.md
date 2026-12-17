# Step 10 — robustness: pre-registered design, v1.3 — closed for implementation

## Changelog

### v1.2 → v1.3 (2026-12-08)

v1.3 applies the residual edits of `plans/verify_step10_design_v12.md` (verdict on v1.2: READY AFTER FIXES; P-8 and P-9 accepted) with the verifier's text verbatim, and records the user's answers to Q1–Q6 of 2026-12-08, given before any fit of §3. No other content was added.

| ID | Corrected in |
|---|---|
| R-1 (N-M1 omission) | §3.4 first sentence |
| R-2 (P-2 not propagated) | §3.2 last sentence; §4 item 1; §7.3; §3.1 heteroscedastic-start bullet; §3.3 white part; §5 row D22 |
| P-8, P-9 (accepted by the verifier) | removed from §13 |
| Deferred items of the verifier (no exact text given) | listed in §13 as deferred notes, not applied |
| User's answers of 2026-12-08 | §12, under each question |

### v1.1 → v1.2 (2026-12-08)

v1.2 applies the corrections of `plans/verify_step10_design_v11.md` (verdict on v1.1: READY AFTER FIXES; 0 blockers, 6 majors, 8 minors, text for P-1..P-7). Each correction uses the verifier's proposed text verbatim; no other content was added. Remaining open points: §13.

| Verifier ID | Corrected in |
|---|---|
| N-M1 (R1 − R0 mixes κ and γ) | §3.1 row R1₀ and heteroscedastic-start bullet; §3.4 "Moves" paragraph and LOGO (i); §3.5 S-B0 question; §4.3; §4 "Plus"; §9 A1 |
| N-M2 (γ's form still informs λ) | §3.2 route (3); §3.5 row S-ID3 and rule; §11 new flag; §9 A2 |
| N-M3 (identification rule cannot pass at λ = 0) | §3.5 rules |
| N-M4 (band (a) left in tests) | §10 tests; §3.5 rules |
| N-M5 (qualifier and R3+ timing) | §4.5; §3.1 R3+ tier A; §9 A1 and B |
| N-M6 (README sentence vs Q1 model) | §12 Q1 (verifier's substitute text); §8 (via P-4's text, see §13 P-8) |
| P-1 | §4.2 |
| P-2 | §3.6 |
| P-3 | §6; §7.1; §7.2; §9 B |
| P-4 | §8 |
| P-5 | §10 outputs and sampler |
| P-6 | superseded by N-M5; marker removed from Q6 |
| P-7 | `research/methods_step10.md` line 3 and §1 Cook & Stefanski row (§3.1 → §2) |
| N-m1 | §3.4 attribution sentence |
| N-m2 | §9 table (3× applied to LOGO too); §0 item 1 |
| N-m3 | §9 A1 wall; §9 order |
| N-m4 | §9 order |
| N-m5 | §3.6 |
| N-m6 | §3.5 row S-ID2 |
| N-m7 | §3.1 table header (Tier column) |
| N-m8 | no change (Q1 text already calls the number a toy) |

### v1 → v1.1 (2026-12-08)

v1.1 applies the corrections of `plans/verify_step10_design_v1.md` (verdict on v1: NOT READY). Each correction uses the verifier's proposed text verbatim; no other content was added. Where a correction leaves another passage of v1 inconsistent and the verifier gives no text for it, the passage is kept and marked `[open: P-n]`, and the point is listed in §13 "Preguntes per a l'usuari".

| Verifier ID | Corrected in |
|---|---|
| B-1 (κ and λ never separated) | §3.4 out-of-sample paragraph, check 4, "Moves" sentence; §3.5 row S-B0 and S-B1's question; §4 sentences 2–4 and "Plus, always printed"; §12 Q1 |
| B-2 (both §3.6 safeguards can pass falsely) | §3.1 heteroscedastic start (γ); §3.2 routes (2)–(4); §3.5 row S-ID2; §3.6 truncation check; §3.4 prior sensitivity |
| M-1 (band of check 3) | §3.4 check 3; §4.2; §4.3 |
| M-2 (ends do not span the range) | §3.1 row R3+; §4.5; §12 Q2 |
| M-3 (scope of λ_max) | §3.3 second bullet; §11 second flag |
| M-4 (cascade of Q1) | new §8.1 |
| M-5 (T5-a rule and sentence) | §5 row L; §8 |
| M-6 (compute with 2 workers) | §9 table, concurrency sentence and order; §0 item 1 (tier A figure taken from the new §9) |
| M-7 (c_openness not attenuated) | §3.2 second paragraph |
| m-1 | §3.5 generator |
| m-2, m-3, m-4 | §10 |
| m-5 | §6 T4-c |
| m-6 | §3.3 S-J |
| m-7, m-8 | §3.1 |
| m-9 | §9 (note under the table) |
| m-10 | `research/methods_step10.md` §1 and §4 cross-references |
| m-11 | §7.3 |
| m-12 | §1.2 |

v1 written 2026-12-08, before any step 10 code exists and before any step 10 fit. Nothing in `advantage-race/` was edited. Primary sources, read status and literal quotes: `research/methods_step10.md` (cited [M10 §n]); earlier method files are cited where their quotes are reused. Descriptive numbers from the new probe are marked [probe: `plans/probe_scripts/step10_extrapolated.out`]; everything else is copied from `advantage-race/docs/decisions.md` (D-numbers), `docs/closing_results.md` [CR] and `docs/race_results.md` [RR]. Status of each statement: §1.3.

PLAN row 10: "LOGO, bootstrap per partit, sensibilitat de cada paràmetre estimat, efecte de frames extrapolats; test d'un error de mesura persistent per recepció al model del pas 4 (...), amb el seu efecte sobre la corba i el gate del pas 4". User decisions binding here (`plans/STATUS.md`): the D42 Flag is tested in step 10, step 4 is not reopened (2026-11-19); nothing of steps 7, 8, 10 is cut (2026-12-08); MAP for exploration and bootstrap, NUTS with D46 for README numbers (2026-12-04); machine limits while another project runs: at most 2 processes, BLAS threads 2, `nice`.

What this design must not do: change step 4's or step 5's frozen code (digests `26b1783202052bdf`, `9953e02215df5af3`); re-seed, replace chains of, or hand-edit any fit (D46); choose an error model, a prior range or a sentence after seeing a step 10 result; duplicate a sensitivity a step already runs (§5 lists them).

## 0. Summary

1. **Priority 1, the D42 test (§3).** The step 4 primary (`free_shape`, full specification, shared dropout) is refitted with a gap error made of a white part with free scale κ and a per-catch persistent offset with scale λ, integrated out exactly in the Kalman filter. κ and λ are estimated; λ is only weakly identified by the model (§3.2), so its identification is tested by simulation before its posterior is read, and its range is bounded by the data (§3.3). The effect on the curve (amplitude, half-life, attractor) and on each of the four gate checks is reported against five pre-declared outcomes with fixed sentences (§4). Minimum compute that answers the question (tier A): 22–65 fit-hours, 11–33 h wall at 2 workers (§9).
2. **The rest of row 10 (§5–§7).** An inventory of every estimated parameter of steps 4–7 with the sensitivity each step already runs and the ones missing; the extrapolated-position analysis, which matters less than the PLAN's "~20%" suggests: in the closing-curve data only 3.6% of at-risk keyframes have an extrapolated receiver or gap defender [probe]; LOGO and per-game bootstrap where they are absent.
3. **README vs appendix (§8), conventions and outputs (§10), decisions for the user (§12).**

## 1. Data facts, looks taken, status

### 1.1 Facts that constrain the design

- D42's error model: `e_ij ~ N(0, sigma_ij^2)` independent between keyframes, sigma from `predError` (radial reading, D22), median 0.547 ft [CR Data]. Contradicted (Flag, `docs/decisions.md` Flags, "raised by the step 5 design"): on 23,620 consecutive same-defender at-risk keyframes the variance of the change in closing speed is 1.085 (ft/s)², so the independent part of the gap error is at most 0.0425 ft (all true acceleration attributed to error); detected rows 0.0403 ft against median sigma 0.540, rows with an extrapolated player 0.0812 ft against 1.224 [`plans/probe_scripts/step5_rate_error.out`]. The data do not separate (i) `predError` overstating the error, (ii) a per-catch offset, (iii) an error smooth within the catch.
- Step 5 already measured, by forward simulation on positions, how a per-player offset (E1), an Ornstein–Uhlenbeck error (E2) and a squared-exponential error (E3) at the documented sigma move the race model (D62, [RR "Measurement-error bias analysis"]). A per-player offset at the documented sigma contributes 0.249 (ft/s)² (calibration run) and 0.253 ± 0.044 (100 replicates) of the observed 1.085 to the variance of the change in closing speed; E2 calibrates to correlation times 7.1 / 12.8 / 20.7 s and E3 to length scales 0.28 / 0.32 / 0.37 s at the 25/50/75% per-axis sigma (D62). Nothing of this touches step 4's model.
- Step 4's typical-catch amplitude is `b_typical − c`, with `b_typical` fixed at the sample mean first gap (D49); `c_i` and `log tau_i` depend on the latent start `b_i` through `c_openness` 0.876 [0.727, 1.023] and `log_tau_openness` 0.266 [0.217, 0.314] [CR primary]. The gate's band is `1.96 × √2 × median sigma` = 1.52 ft (`closing_report.measurement_band`), the 95% band of a difference of two independent errors; its amplitude check passed at 3.38 ft [CR Gate].
- Run times of the primary's fits [CR protocol table]: full data 1,140 s; the ten held-out fits 758–10,663 s, sum 25,461 s (7.1 h); reduced, MAR and assigned-gap full-data fits 1,020–1,125 s; the Franks-gap fit failed after 29,306 s.
- Extrapolated positions in the step 4 data [probe, covariates only, step 5 person-period file = the 26,970 at-risk keyframes of the 2,858 catches of step 4]: receiver extrapolated on 2.38% of keyframes, gap defender on 1.85%, either on 3.64%; 194 catches have at least one such keyframe, 35 have it on every keyframe, 159 switch detection inside the at-risk window; median gap sigma 0.540 ft when both are detected, 1.224 ft otherwise; per-catch median gap sigma quartiles 0.432 / 0.561 / 0.714 ft, 99% 2.01 ft. The "~20%" of PLAN is the share over all positions (D23: 17–24% of rows), dominated by players far from the ball (median distance to the ball 24–31 ft for extrapolated rows).
- Free throws cannot anchor the absolute error: dead-ball frames carry empty player arrays (`opendata-basketball/docs/data_dictionary/tracking_data.md`, "Dead time"). No reference instrument or independent repeat measurement exists (the 25 fps rows interpolate the same keyframes, D19).

### 1.2 Looks taken before this freeze (forking paths)

Read before writing: every generated result of step 4 [CR] and step 5 [RR], including step 5's bias analysis table; D1–D78 and the Flags; the step 5 probe outputs. No step 6 or step 7 real-data result exists. New look: `step10_extrapolated.py` (covariate counts above; no outcome, no fit). No pilot of any model of §3 was run, so nothing in §3–§4 is tuned to a result. The probe's count (3.6%) made §6 put the extrapolated analysis of step 4 as a keyframe-masking refit rather than a re-weighting; that choice is stated before any fit. Verifier's look: first-gap variance by quartile of `s_i` and the raw-gap second-difference bound (`step10_verify_extrapolated.out`), taken before the freeze; they motivated γ (§3.1).

### 1.3 Status of statements

Verified by reading code: the step 4 curve, Kalman filter, decision gap, gate and LOGO task (`closing_model.py` lines 389–570, `closing_report.py` lines 625–660 and 771–786); LOGO fits store only scores, not typical-catch quantities (`_logo_task`). Verified by running: the probe counts. Inferred, not computed: λ_max ≈ 2.1 (§3.3, assumes the offset's contribution scales with λ²); every run time of §9 (scaled from step 4's measured times; the new error model may sample faster or slower); the expected directions in §3.2.

## 2. Standard method and what is done here

With no reference instrument and no independent replicates, the measurement-error literature recommends sensitivity or bias analysis over a stated range of error structures, starting from what is known about the instrument [M10 §2: Shaw et al., "If not available, sensitivity analyses, or bias analyses, can generally still be conducted"; "at least some information about measurement properties ... can be used as a starting point"]. Correction methods (regression calibration, SIMEX) need a known or validated error variance [M10 §3, Lederer & Küchenhoff] and are not used. Here the "known information" is `predError` and the roughness bound; the analysis is both model-based (the error structure is put in the likelihood and its scales estimated where the data allow) and simulation-based (does D42's model, fitted to data with a persistent error, move the curve or the gate?).

## 3. The D42 test

### 3.1 Models

Observation model for catch i, keyframe j (everything else exactly as the step 4 primary: `free_shape`, full specification, shared dropout, D44–D46 priors and protocol, seed 0, the same sampler settings and draw budget):

`y_ij = m_i(t_j) + u_i(t_j) + δ_i + ε_ij`, `ε_ij ~ N(0, (κ sigma_ij)²)` independent, `δ_i ~ N(0, (λ s_i)²)`, `s_i` = median of `sigma_ij` over the catch's at-risk keyframes (D62's convention for a stationary per-catch error).

| Fit | κ | λ | Answers | Tier |
|---|---|---|---|---|
| R0 (exists, not refitted) | 1 | 0 | D42 as fitted in step 4 | A |
| R1 | Uniform(0, 1) | 0 | reading (i): `predError` overstated, no persistent part | A |
| R1₀ | Uniform(0, 1) | 0 | (i) alone, without the heteroscedastic start (γ = 0): separates κ from γ | A |
| **R2 (test model)** | Uniform(0, 1) | Uniform(0, λ_max) | (i) and (ii) together, both scales estimated | A |
| R3 | Uniform(0, 1) | 1 | (ii) at face value: the documented sigma is all persistent | A |
| R3+ | Uniform(0, 1) | λ_max | (ii) at the data bound | A |

- δ is integrated out exactly: it is a static Kalman state with prior mean 0 and variance `(λ s_i)²`, loading 1, reset at each catch, the same construction step 4 already uses for its static velocity component (D44, `kalman_filter`). `free_shape` has no velocity, so the filter has two states (Brownian deviation u, offset δ). No per-catch latent is added to the sampler.
- The decision hazard uses the filtered true gap, `G_ij = m_i(t_j) + E[u_i(t_j) | y_i0..y_ij]`, excluding δ: the receiver sees the true gap, not the tracking offset (the D43 argument applied to the new error).
- Priors. κ: Uniform(0, 1); the upper end is D42 itself (κ = 1 means the documented sigma is all white), so R0 is nested at the boundary (κ = 1, λ = 0). λ: Uniform(0, λ_max), a uniform prior on the scale of a per-catch effect over 2,858 catches, Gelman's recommendation when the number of groups is not small [M10 §3]; λ_max is the data bound of §3.3. These priors are top-level and are included in the power-scaling of D45. Uniform(0, 1) for κ is a convention; its lower end is not binding (float16 rounding alone gives a white floor of about 0.006 ft in the gap, D19).
- **Heteroscedastic start (R1, R2, R3, R3+ and the generator of §3.5; R1₀ has γ = 0).** `b_episode_sd_i = b_episode_sd × exp(γ z_i)`, `z_i` = log `s_i` standardised over the 2,858 catches, `γ ~ Normal(0, 5.10)` (D45's log-scale mapping of Gelman's "less than 10"). Without it the variance of the observed start rising with `s_i` (first-gap variance 10.3 → 13.8 ft² across quartiles of `s_i`, [probe: step10_verify_extrapolated.out]) would be read as λ. R0 is unchanged (it is the step 4 fit). R1₀ (κ free, λ = 0, γ = 0) is always fitted and printed, so that R1₀ − R0 is the effect of the white scale and R1 − R1₀ the effect of the heteroscedastic start.
- OU and smooth errors. An Ornstein–Uhlenbeck error with D62's correlation times (7.1–20.7 s) keeps a correlation of at least exp(−0.6/7.1) = 0.92 over a median catch (7 keyframes, 0.6 s), so R2's offset is its within-catch approximation for catches up to 2 s; longer catches (share printed) are less well approximated; a squared-exponential error is not a Markov state and cannot be put in the filter. Both enter through the simulation of §3.5 (S-E3, tier B).

### 3.2 What is identified (algebra, ours [M10 §4])

The curve is closed under a constant shift: `c + δ + ((b + δ) − (c + δ)) f(t) = m(t) + δ`. A per-catch δ is therefore not separated from the catch's own start and attractor by its trajectory; λ is informed only through the model's structure: (1) `c_i` and `log tau_i` depend on the latent `b_i` through the openness coefficients, so an offset that moves the observed start without moving the true start leaves a signature in those regressions; (2) δ moves the observed start and attractor together but not log tau, so with the openness slopes free the only over-identifying restriction is a negative residual covariance between the attractor and log-tau episode effects, `−(1 − β_c) β_τ var(δ)` with the slopes per ft (`β_c` = 0.876 / 3.434 = 0.255, `β_τ` = 0.266 / 3.434 = 0.077, gap scale 3.434 ft [probe]), about −0.017 at λ = 1 against episode sds 1.645 and 0.542: weak; (3) the variance of δ grows with `s_i`, which the heteroscedastic start (§3.1) absorbs only in part: `exp(2γ z_i)` is a power of `s_i`, so the difference between that family and `b_sd² + λ² s_i²` still informs λ, and so does any departure of the real heteroscedasticity from a power of `s_i` (synthetic probe, `plans/verify_step10_design_v11.md` N-M2); (4) the hazard uses the gap without δ, a weak route. A genuine positive correlation between start and attractor (a defender who starts far may stay far) would be read as δ. **Consequence, declared now:** λ's posterior is read as an estimate only if the identification simulation (§3.5, S-ID) recovers it and power-scaling shows it is not prior-dominated (§3.6); otherwise the answer is the three endpoints R1, R3 and R3+ (§4.5), and λ is reported as not identified.

Expected directions, algebra only, not a prediction of the fit: a zero-mean offset leaves the population mean of b and c, and hence the typical-catch amplitude, unchanged in expectation; it inflates the episode sd of b, pulls `c_openness` toward the gap scale (slope 1 per ft; about +10% at λ = 1: 0.255 → 0.280 per ft) and attenuates `log_tau_openness` by about var(δ) / (var(b) + var(δ)) ≈ 0.30 / 8.83 ≈ 3.4% (episode sd of b 2.92 ft [CR]; slopes per ft = per-scale value / 3.434 ft [probe]). The white scale κ is a different matter: with κ near the data bound (≈ 0.08) the first keyframe pins b_i and the Brownian deviation and the curve must carry what D42 assigned to noise; its effect on τ, `drift_sd` and the hazard coefficient is not predictable from algebra and is what the refit measures.

### 3.3 Magnitude from the data (not assumed)

- **White part:** estimated as κ in R1₀, R1, R2, R3 and R3+. Data bound for reference: κ ≤ 0.0425 / 0.547 ≈ 0.078 (§1.1). Reported: κ's posterior against this bound.
- **Persistent part, upper bound λ_max (computed before any fit, covariates only):** the largest λ such that per-player offsets of scale λ × each player's per-axis D22 sigma, alone, do not exceed the observed variance of the change in closing speed (1.0846 (ft/s)²). Computed with step 5's code path (`race_bias.error_rate_change_variance` with the offset structure scaled by λ, root by `brentq` with SciPy's default tolerances as D62, averaged over the same number of innovation seeds as D62's Monte Carlo check, 100). Inferred value from D62's numbers: sqrt(1.0846 / 0.253) ≈ 2.07. It is an upper bound on λ under the mechanism that R2's δ approximates, a per-player positional offset (D62 E1), whose gap projection varies only through the rotation of the receiver–defender direction; a constant offset of the gap itself is not bounded by the roughness statistic. True acceleration in the observed variance makes it an upper bound; no data give a lower bound above 0.
- **Persistent part, estimated:** λ's posterior in R2, read only under §3.2's conditions.
- **Auxiliary, extrapolated positions only (S-J, descriptive, enters no rule):** at every keyframe where a player's `isDetected` switches from extrapolated to detected inside a live segment (all ten games, all live play, D19 keyframes), the per-axis residual of the position against the linear extrapolation of the two previous keyframes, at horizons h = 1..5 keyframes after the switch, compared with the same residual at detected→detected keyframes of the same players: `sd_jump(h) = sqrt(var_switch(h) − var_baseline(h))`. It estimates the correction applied when an extrapolated track is re-anchored, i.e. the persistent error of extrapolated positions, and is printed next to their median documented per-axis sigma. Caveat printed with it: how the provider re-anchors (one keyframe or spread) is undocumented; the horizon profile shows which. `sd_jump(h)` is printed as 0 with the two variances when the difference is not positive. Number of switches and of baseline keyframes per h printed.

### 3.4 Effect on the curve and on the gate

For R1₀, R1, R2, R3 and R3+ (each full data, D46 protocol; R1₀ has no gate row) and R0 (from its draws file), reported side by side: typical-catch half-life, attractor, amplitude (median, 95% interval), the new-game typical values, `drift_sd`, episode sds of b, c, log tau, `c_openness`, `log_tau_openness`, the hazard-on-gap coefficient, κ, λ, the filtered-gap reliability (D43, recomputed with the new filter), and the court map by zone (D49). "Moves" is defined now: a quantity moves if its R2 median lies outside R0's 95% interval. Every row of the table also prints R1₀ − R0 (effect of the white scale), R1 − R1₀ (effect of the heteroscedastic start) and R2 − R1 (effect of the persistent part); a quantity that moves is attributed to each step of the chain R0 → R1₀ → R1 → R2 whose later fit's median lies outside the earlier fit's 95% interval; if no single step does, it is attributed to the components jointly.

Gate under R_k, the four checks of `gate_verdict` re-evaluated with R_k as the primary:
1. `primary_converged`: R_k full-data passes D46.
2. `reported_quantities_converged`: derived quantities pass.
3. `amplitude_lower_bound_exceeds_measurement_band`, against **two** bands, both reported: (a) the band the check claims to be, the 95% band of the error of a within-catch difference of two gaps under R_k's error model: `1.96 × √2 × κ̂ × median sigma` (the offset cancels in a within-catch difference; κ̂ = posterior median); (b) the original 1.52 ft. The verdict uses (b), step 4's pre-registered band; (a) is printed as the band implied by R_k's error model. Because κ ≤ 1, (a) ≤ (b), so a pass on (b) is a pass on both.
4. `leave_one_game_out_fits_converged`: the ten held-out R_k fits pass D46. Run for R1 and R2 (tier A); R3 LOGO is tier C.

Out-of-sample comparison of error models, two paired comparisons by LOGO log score (D47; both are densities of the same keyframe gaps and decision times [M10 §3, Vehtari]) with D44's rule (> 4 and > 1.96 se of the paired per-game difference): (i) **R1 against R0** (does freeing the white scale and the start's heteroscedasticity help; R1₀ is not scored out of sample, so the LOGO gain is not split between κ and γ); (ii) **R2 against R1** (does the persistent part add anything once the white scale is free: reading (ii)). R0's per-game scores are reused from the step 4 cache (`closing/tasks/logo_*.json`, per-game sums; same held-out tables, `closing/logo/`).

Prior sensitivity: power-scaling D_CJS (D45) of R2 for the reported quantities and for κ and λ (D_CJS for κ and λ is reported but not interpreted, §3.6).

### 3.5 Simulations (pre-registered)

Generator (new, generative, not `posterior_replicates`, which reuses the fitted latents): globals at R2's posterior medians, the real covariates, zones, games and preceding actions of the 2,858 catches; per-catch b, c, log tau and Brownian path drawn from the fitted population; δ and ε from the truth's κ and λ; decisions drawn from the fitted hazard on `G_ij = m_i(t_j) + E[u_i(t_j) | y_i0..y_ij]`, computed by the R2 filter from the simulated observations with the truth's κ, λ (the model's own definition, D43); a catch that has not decided by the end of its real at-risk path is censored there (D60's convention). If R2 fails D46, R3's medians are the truth instead (declared now).

| Id | Truth | Fitted with | Question | Tier |
|---|---|---|---|---|
| S-ID0 | λ = 0, κ = κ̂ | R2 | λ recovered at 0? | A |
| S-ID1 | λ = 1, κ = κ̂ | R2 | λ recovered at 1? | A |
| S-B0 | λ = 0, κ = κ̂ (the S-ID0 data sets) | R0 | bias of D42's model from the white scale and the heteroscedastic start (R0 has neither) | A |
| S-B1 | λ = 1, κ = κ̂ | R0 | bias from white scale and offset together; S-B1 − S-B0 is the part due to the offset | A |
| S-ID2 | λ = 0, κ = κ̂, γ at R2's posterior median (the S-ID0 data sets) | R2 without γ (γ = 0) | is the confounding route real: does a fit that ignores heteroscedasticity report λ > 0? (descriptive, not in the rule) | A |
| S-ID3 | λ = 0, κ = κ̂, start variance `b_sd²(1 + 0.30 · 1[s_i > q75(s)])` (not a power of s_i; size from the q4 jump of the first-gap variance, §3.1) | R2 | does a heteroscedasticity outside γ's family produce λ > 0? | A |
| S-E3 | squared-exponential gap error at sigma s_i, length scale D62's median 0.32 s, κ = κ̂ | R0 and R2 | the smooth error the filter cannot represent | B |

Seeds: 3 per row (engineering bound, the project's precedent for NUTS simulations, D60 [M10 §4]). The 3 S-ID0 / S-ID1 data sets are reused, so S-B0 and S-B1 add 3 + 3 fits, no new data. Rules: λ is **identified** if in every S-ID1 seed the equal-tailed 95% interval of λ contains 1, in every S-ID0 seed the one-sided interval [0, 95% quantile] is used (an equal-tailed interval of a parameter on (0, λ_max) never contains 0) and, in each seed pair, the S-ID0 95% quantile lies below the S-ID1 2.5% quantile. S-B1's bias is the mean over seeds of (fitted median − truth) for each quantity, printed with the seeds' spread; check 3 is evaluated against band (b), with the truth's band (a) printed. A seed whose fit fails D46 is reported as failed and counts as "not identified" (conservative: a failing engine cannot certify identification). λ is not read (§3.6) if, in any S-ID3 seed, λ's posterior median exceeds the largest S-ID0 95% quantile (a heteroscedasticity outside γ's family is then indistinguishable from an offset).

### 3.6 When λ is read

λ is reported as an estimate only if S-ID says "identified" **and** λ's posterior is not bound-dominated: R2's draws restricted to λ ≤ 1 (the exact posterior under the prior Uniform(0, 1), because the prior is uniform) give for λ's own interval and for amplitude, half-life and attractor values that do not "move" (§3.4 definition) against the unrestricted draws, and less than 5% of λ's posterior mass lies above 0.95 λ_max. Power-scaling is not used for κ and λ: it cannot detect the influence of a uniform prior. The 5% and 0.95 are conventions of this check, entered as such in `decisions.md`. If Q2 is answered λ ≤ 1, read λ_max as 1 in this check and restrict to λ ≤ 0.5; R3+ is then not fitted. Otherwise the result states "λ not identified by these data" and the curve and gate are reported for R1, R3 and R3+ as the ends (§4.5), with R2's numbers printed as integrating over λ's prior range.

## 4. Pre-declared outcomes of the D42 test (evaluated in this order; sentences fixed)

Placeholders in angle brackets are filled by the code from the results; nothing else in the sentence changes.

1. **Not conclusive (convergence).** R2's full-data fit fails D46. → "The test of a persistent per-catch tracking error is not conclusive: the model with that error did not pass the convergence protocol (<cause>). Step 4's curve and gate stand as reported, with the D42 Flag still open." R1, R3 and R3+ are still reported, labelled as such.
2. **Gate falls.** Any of the four checks fails under R2 (check 3 against band (b), step 4's 1.52 ft, §3.4), with R2 converged. → "With the tracking error's white scale and persistent part estimated from the data, step 4's gate does not pass: <failed check(s)>. The closing signal <is / is not> above step 4's error band (amplitude lower bound <x> ft against step 4's band <y_b> ft; the band implied by the fitted error model is <y_a> ft)." If only check 4 fails, the sentence adds: "The failure is one of convergence of the held-out fits, not of the signal."
3. **Gate holds, the curve moves.** All four checks pass; at least one of amplitude, half-life, attractor moves (§3.4). → "With the tracking error's white scale and persistent part estimated from the data, step 4's gate still passes (amplitude lower bound <x> ft against step 4's band <y_b> ft; the band implied by the fitted error model is <y_a> ft), but the size or time scale of the closing changes: <quantity> <R0 value> → <R2 value>, of which <R1₀ − R0> from the white scale, <R1 − R1₀> from the heteroscedastic start and <R2 − R1> from the persistent part."
4. **Gate holds, the curve is stable.** All four checks pass, nothing moves. → "With the tracking error's white scale and persistent part estimated from the data, step 4's closing curve and gate are unchanged: amplitude <x> [..] ft, half-life <z> [..] s, gate passed."
5. **Qualifier, appended to 2–4 when §3.6 fails:** "The size of the persistent error is not identified by these data; with no persistent part (R1), with one of the documented size (R3) and at the data bound (R3+) the gate <passes in all three / passes for <list> and not for <list>> (checks 1–3 on the full-data fits; check 4 printed for R1 and, once tier C has run, R3; not run for R3+), and R2, which averages over that range, gives <R2 summary>." A fit among R1, R3, R3+ that fails D46 is named in the sentence as "not converged" and is not interpreted.

Plus, always printed: R1 − R0 and R2 − R1 LOGO differences and whether each is "better" by D44's rule; the bias sentence: "If the error had no persistent part (and the start's spread grows with sigma as fitted), D42's model would bias the amplitude by <b0> ft and the half-life by <h0> s; with a persistent part of the documented size, by <b1> ft and <h1> s (3 simulated data sets each)." What follows from "better" is decision Q1 (§12), taken before the run.

## 5. Inventory: estimated parameters of steps 4–7 and their sensitivities

"Done" = already run or already pre-registered by that step; "step 10" = added here (§6); "not run" = declared and costed, with whether it can change a conclusion.

| Step | Parameter / choice (source) | Done | Step 10 | Can it change a conclusion? |
|---|---|---|---|---|
| 2→4–7 | Butterworth cutoff 5 Hz (D20) | probe half-life identical to 2nd decimal under 4 filters (D21) | — | no (D21) |
| 2→4–7 | glitch rule threshold (D23) | probe without glitch frames (D21 table) | — | no (D21) |
| 2→4–7 | sigma reading radial vs per-axis (D22) | not in step 4 (sigma enters its likelihood absolutely) | κ free in R1₀–R3+ rescales the white part | only through D42; answered by §3 |
| 3→4 | catch frame: Rolland 1.6 ft radius or end-of-approach bound (D26, 25% of catches) | no | **T4-a**: primary refitted on the catches whose radius was reached | half-life could move by up to the origin offset; gate unlikely (amplitude does not depend on origin) |
| 3→4 | 39 catches whose clock never runs (D40) | no | **T4-b**: primary refitted without them | unlikely (1.4% of catches) |
| 4 | error model (D42) | Flag | **§3** | yes: the priority |
| 4 | curve family (D41) | all five fitted; primary by rule | R2 also on `second_order` full data (Q5) | the shape was already "not pinned down" (D52) |
| 4 | structure, dropout link, gap definition, priors (D44, D43, D38, D45) | reduced, MAR, assigned (Franks failed), power-scaling | power-scaling for R2 | no new run needed |
| 4 | extrapolated keyframes | no | **T4-c** (§6) | possibly the attractor (extrapolated tails) |
| 4 | per-game bootstrap (PLAN) | replaced by game random effects + new-game interval (D49) | delete-one-game influence (§7.2); 999-fit bootstrap not run (Q4) | no new information on the gate; describes game leverage |
| 5 | G* grid (cited) and G*_ACB (step 6, reported only) | grid of three; D72 | — | — |
| 5 | lag L = 6 = ceil(q5% of gather lead / 2.5) (§8.3 of step 5) | no; margin narrow (17.4 vs 16.2 NUTS; MAP fails 22.3 vs 22.9, D65) | **T5-a**: game-cluster bootstrap of the 5% quantile of the gather-to-release lead, B = 999 [M10 §3, CGM], percentile 95% interval; L(b) = ceil(q(b) / 2.5) for each resample; for every integer L in the interval other than 6, A_L full data and ten folds (NUTS, D46) and the lag comparison of D59 against B. | reports the label's sensitivity; step 5's label is not changed |
| 5 | episode parameters of the training folds fitted on all ten games (Flag) | no | **T5-b**: MAP gate with nine-game parameters for the training games | unlikely (no outcomes used) |
| 5 | extrapolated rows | bias analysis perturbs all rows at their sigma (D62) | **T5-c** (§6) | the gate margin could move |
| 5 | MAP fits with decreasing LAML (18 of 62, D65) | flagged | **T5-d**: list which reported numbers come from those fits; their NUTS counterpart where one exists | only if a README number rests on one |
| 5 | covariates, priors, censoring, commit, gap definitions | S1–S13, bootstrap 999, bias E1–E3, 3-seed NUTS checks | — | — |
| 6 | all of step 6 §11 (LC-*, S1–S17, DV-*, r-*, c, PV1/PV2), bootstrap §8.4, measurement error §10, detected-only S16 and mapping on detected shots | pre-registered in step 6 v3.5 | collate only | per step 6 |
| 7 | (not designed yet) | — | §7.3 requirements | — |

## 6. Extrapolated positions

- **T4-c (step 4, NUTS, full data):** the primary refitted with every keyframe on which the receiver or the gap defender is extrapolated marked unobserved (`observed = False`; the filter already skips such rows; the hazard still uses the filtered G). Unit = keyframe, not catch, so no catch is selected out; `b_typical`, `gap_center` and `gap_scale` stay those of the primary (all first gaps); the 35 catches with every keyframe masked enter through the hazard only; also reported: the refit dropping the 194 catches with any such keyframe (selection on catches, printed as such). If Q1 replaces R0 by R1 or R2, T4-c (full data, and the catch-drop variant) is repeated under the model Q1 selects (declared now; tier B, 2 fits). Reported: the §3.4 quantities against the primary's.
- **T5-c (step 5, MAP, exploratory engine as the user decided):** the gate (A vs B by LOGO) and the label pairs on catches without any extrapolated gap keyframe, and the same with the 194 catches only scored (not trained); MAP numbers are printed next to the real MAP gate (68.8, [RR]).
- **Step 6:** S16 and "mapping on tracking-detected shots only" already pre-registered; nothing added.
- **Step 7:** §7.3.
- Can it change a conclusion: the share is small (3.6% of keyframes), so a change of a gate verdict would itself be a finding and is reported as such; no outcome is pre-assumed.

## 7. LOGO and per-game bootstrap where absent

### 7.1 LOGO

Present in steps 4 (D47), 5 (D59) and 6 (player folds, declared deviation). Step 10 adds LOGO for R1 and R2 (§3.4, tier A) and R3 (tier C); no other step 10 fit is scored out of sample.

### 7.2 Step 4 per-game bootstrap

A pairs-cluster bootstrap with the recommended B = 999 [M10 §3, CGM] of a NUTS model that takes 13–180 min per fit is about 200–3,000 h (999 × 13–180 min); not run (Q4, with D49's reasoning kept). Added instead, descriptive: the typical-catch half-life, amplitude and attractor of each delete-one-game fit, printed as a table of game leverage (no variance formula is attached: no source on a jackknife was read [M10 §1]). For R1 and R2 this costs nothing extra (their LOGO fits store their typical-catch summary); for R0 it needs the ten folds refitted with summaries stored, 7.1 h (Q3).

### 7.3 What step 7 must contain (to reconcile with `docs/design/step7_design.md` when it exists)

LOGO or a declared deviation; per-game bootstrap (B = 999) on whatever engine is feasible; the exclusion of catches with any at-risk keyframe on which the receiver or the closest defender is extrapolated (194 of step 4's 2,858); Cinelli & Hazlett sensitivity (PLAN); and, because step 7 uses step 4's immortal curve (D51), step 7 exposes its headline as a function of a D50-format draws file, so that step 10 recomputes it with the fit chosen by Q1 (or with R1, R3 and R3+ when λ is not identified); the cost of that recomputation is that of step 7's post-processing (not known until step 7 is designed).

## 8. README and appendix

README (the user writes it; we supply): one sentence, the §4 outcome sentence; then the selected model's sentence of Q1; if Q1 selects R1 or R2, figure 1, the viewer and the README's step 4 numbers come from that fit as §8.1 says, and the text says why; on the label's robustness to L (T5-a), the pre-declared sentence: "The race-signal label of step 5 holds with the lag at every value in its 95% range (L = <list>)" or "... holds with L = <list> and not with L = <list>"; a fit that fails D46 is named as such; one sentence that only 3.6% of the closing keyframes are extrapolated and what T4-c/T5-c found. Everything else goes to the appendix `docs/robustness_results.md`, generated by the code: the §3.4 table, S-ID/S-B1, λ_max, S-J, every T-item, the inventory of §5 with links to each step's own results file.

### 8.1 If Q1 switches the error model

Unchanged: every number of steps 5 and 6 (they use no step 4 curve, D51; checked by import). Changed: figure 1 and the viewer read the switched fit's summary and draws (`closing/robust/`, D50 format plus κ, λ, γ); the figures and viewer code take the summary path as an argument instead of the step 4 glob; the README's step 4 numbers and D52's sentence are restated from `docs/robustness_results.md`; step 7's headline uses the switched draws (§7.3). Not re-run: the family and structure rules (D41, D44); the switched model keeps `free_shape`, full specification, and Q5 prints `second_order` under R2 as the only indication. The switch is decided by the rule of Q1 before any fit of §3.

## 9. Compute

Times scaled from step 4's measured fits (§1.1); inferred, replaced by measured times as stages run; no stage is shortened after a result. Plan as proposed by the verifier (M-6).

| Phase | Content | Fits | Fit-hours | Wall (2 workers) |
|---|---|---|---|---|
| 0 | λ_max (100 seeds × brentq; inferred 0.2–1 h, one process), S-J | 0 | — | ≤ 1 h |
| A1, the main question on full data | R1, R1₀, R2, R3, R3+ full (R1₀ without γ) | 5 | 2–5 | 1–3 h |
| A2, can λ be read, and who causes a move | S-ID0, S-ID1 (R2 fits, 3 seeds each), S-B0, S-B1 (R0 on the same data), S-ID2, S-ID3 | 18 | 6–17 | 3–9 h |
| A3, out of sample | R1 LOGO, R2 LOGO | 20 | 14–43 | 7–21 h |
| **Tier A total** | answers the D42 Flag, Q1 and the gate | 43 | **22–65** | **11–33 h** |
| B | T5-a first (0–22 NUTS), T4-a/b/c (+ catch-drop), T4-c under the model Q1 selects (§6), T5-b/c (MAP), T5-d, S-E3 | 12–34 NUTS + about 60 MAP | 6–19 | 3–9 h |
| C | R3 LOGO, R0 LOGO with summaries (Q3), R2 on `second_order` (Q5) | 21 | 16–33 | 8–17 h |
| **All** | | 76–98 NUTS + about 60 MAP | **44–117** | **22–59 h** |

Fit-hours from the measured step 4 times (full `free_shape` 1,020–1,140 s; its ten folds 25,461 s; up to 3× for the new geometry). The MAP part of tier B, including the 10 episode rebuilds of T5-b, is inferred, not measured. Machine: two workers, each one NUTS fit with 4 chains; wall ≈ fit-hours / 2 (per-fit times were measured under 3 concurrent workers). Shared until about 11 December (2 workers, BLAS 2, `nice`), then the user may allow 3 workers as step 4 used. Step 6's real run (6–10 h, unmeasured) and steps 7–8 compete for the same workers.

Order across the project: step 10 code and tests (no fit) in parallel with step 6's fixes → step 6 real run as soon as it is committed (README headline) → user's answers to Q1 and Q2 → step 10 phases 0, A1, A2 (one evening and night, ≤ 13 h) → A3 overnight → step 7 run when designed and implemented → tier B → step 8 run → tier C last (it adds interpretation, not verdicts). Nothing is cut; only C waits behind the steps that produce README numbers.

## 10. Implementation conventions and outputs (no code here)

- New modules only (e.g. `robust_closing.py` for §3, `robust_report.py` for orchestration), importing step 4 and step 5 functions; no edit to `closing_*`, `race_*`, `value_*` (digests unchanged and checked by a test). New CLI command `advantage-race robustness --stages ... --results-file docs/robustness_results.md`, checkpointed per fit and resumable like step 4 (D50 cache keys: code digest of the new modules + the step 4 digest + data keys + sampler settings + error-model spec); new decisions from the first free number after step 6's last (D88 at this writing) in `docs/decisions.md` at implementation.
- Tests before code (behaviour, not tuned): the extended filter equals the dense Gaussian with covariance `Σ_u + (λ s)² 11ᵀ + κ² diag(σ²)`; κ = 1, λ = 0 reproduces step 4's log density on the same arrays; the decision gap excludes δ; λ_max root reproduces the target variance; with λ = 0, κ = 1 and the per-catch latents passed in (not drawn), the generator's gap paths and decisions have the distribution of `posterior_replicates` for the same draw (two-sample KS per keyframe, Bonferroni over keyframes, as D56's binomial test); the R2 held-out score with κ = 1, λ = 0 equals `held_out_log_score` on the same draws, and with λ > 0 agrees with a quadrature over b and δ on a 3-catch example (as D47's test); the gate re-evaluation uses band (b) (1.52 ft) for the verdict and prints band (a); a failed S-ID seed counts as "not identified".
- Outputs: `closing/robust/` (draws `.npz` per fit in D50's format plus κ, λ, γ), `robust_summary_<key>.json` with keys `error_models` {R0, R1₀, R1, R2, R3, R3+: typical, new_game, parameters, diagnostics, gate_checks, band_a, band_b}, `logo` {per-game R0, R1, R2; differences R1 − R0 and R2 − R1 with se and rule}, `q1` {rule inputs, selected model, sentence}, `identification` {S-ID0, S-ID1, S-ID2, S-ID3 seed rows, identified, truncation check of §3.6}, `bias` {S-B0, S-B1, S-B1 − S-B0}, `lambda_max`, `redetection_jump`, `outcome` {id, sentence}, `t_items` {T4-a..T5-d}, `inventory`; `docs/robustness_results.md` rendered only from the summary; `plans/verify_step10.py` asserts every number of the results file against the summary.
- Sampler: step 4's settings verbatim (4 chains, 1,000 + 1,000, target 0.95 raised to ≤ 0.99, budget 20,000, seed 0, variational starts, dense block on globals incl. κ, λ and γ).

## 11. Flags

- λ is identified only through model structure (§3.2); a real start–attractor correlation is indistinguishable from an offset.
- λ_max is an upper bound under the per-player-offset mechanism only, inferred at ≈ 2.1 until computed.
- R2 approximates an OU error by a per-catch constant; the smooth (squared-exponential) error is covered only by simulation (S-E3, tier B).
- The minimum of noisy distances (D38) is biased low and not zero-mean; no model of §3 corrects it.
- S-J depends on undocumented provider re-anchoring.
- The identification rule's seed count (3) is an engineering bound.
- γ's log-linear form absorbs heteroscedasticity only when the real dependence is a power of `s_i`; a departure is read as λ. S-ID3 tests one departure, not all.

## 12. Decisions for the user (with recommendation)

- **Q1 — reversal of the user's decision of 2026-11-19 that step 4 is not reopened (recorded in `docs/design/step5_design.md` §0 item 2 and `plans/review_step5_design.md`, "Resolution (2026-11-19, design v2)"); the user must answer it explicitly before phase A1 (§9).** Which error model do the README's step 4 numbers use (figure 1, viewer, D52's sentence, step 7's headline; §8.1)? *Recommended rule, in this order:* (1) R1 if R1 passes D46 in its full-data fit and in all ten held-out fits and beats R0 by more than 4 log-score units and by more than 1.96 se of the paired per-game difference (D44 (a); §3.4 comparison (i)); otherwise R0 stays, R1 and R2 are reported beside it, and the rule stops. (2) R2 instead of R1 only if, in addition, R2 passes D46 in its full-data fit and all ten held-out fits, beats R1 by the same rule (§3.4 comparison (ii)) and λ is read as an estimate (§3.6). R1 and R2 are the fits with γ (§3.1). Whatever the rule selects, the README prints the §4 sentence (about R2) followed by: "The step 4 numbers shown are from <R0 / R1 / R2>: amplitude <x> [..] ft, half-life <z> [..] s, gate <passed / failed: <checks>> (check 3 against step 4's band <y_b> ft)." Expected effect, stated so the answer is informed: freeing κ is expected to beat R0 by thousands of log-score units (round-1 toy, `plans/probe_scripts/step10_verify_kappa_score.out`: +11,279), so a yes is in practice a switch to R1 unless R1 fails D46; R1's win shows that D42's independent error at the documented sigma is wrong, not which of readings (i)–(iii) of the Flag holds, which is why the §4.5 qualifier accompanies R1's numbers when λ is not identified. Consequences: §8.1.
  - **User's answer (2026-12-08, before any fit): YES** — the rule above as written; explicit reversal of the 2026-11-19 decision that step 4 is not reopened.
- **Q2.** λ's prior range: data bound λ_max (≈ 2.1) or the documentation (λ ≤ 1)? *Recommended: λ_max*, because the documentation's sigma is itself not verified and the data allow more. R3+ makes the upper end of the prior an explicit end of the qualifier.
  - **User's answer (2026-12-08, before any fit):** λ_max from the data (prior Uniform(0, λ_max)).
- **Q3.** Refit R0's ten LOGO folds to get its game-leverage table (7.1 h)? *Recommended: yes, tier C*, since R0 is what the README cites unless Q1 applies.
  - **User's answer (2026-12-08, before any fit):** yes.
- **Q4.** Accept that step 4 has no 999-resample bootstrap (≈ 200–3,000 h) and keep D49's substitute plus §7.2? *Recommended: accept.*
  - **User's answer (2026-12-08, before any fit):** accept.
- **Q5.** Fit R2 also on `second_order` (the only other family whose full-data fit converged), full data only, 1.6 h? *Recommended: yes, tier C, as an indication*; not on the failed families.
  - **User's answer (2026-12-08, before any fit):** yes.
- **Q6.** Run tier B items (T4-a/b/c, T5-a..d, S-E3) after tier A even if tier A outcome is 4 (stable)? *Recommended: yes* (user rule: no cuts), T5-a first because it bears on the README label.
  - **User's answer (2026-12-08, before any fit):** yes.

## 13. Preguntes per a l'usuari

No open questions: P-1..P-9 are closed (P-8 and P-9 accepted in `plans/verify_step10_design_v12.md`); Q1–Q6 answered by the user on 2026-12-08 (§12).

Deferred notes from `plans/verify_step10_design_v12.md` ("DEFERRED / OUT OF SCOPE"; the verifier gives no replacement text, so nothing was changed):
- Tier A wall "11–33 h" (§0, §9) excludes phase 0 (≤ 1 h), while the order sentence's "≤ 13 h" includes it; with phase 0 the single figure would be 12–34 h.
- S-ID3 has no generator test in §10 (not required by N-M2's text).
- The "q75 / +30%" size of S-ID3 is a single toy-probe value; already flagged in §11.
