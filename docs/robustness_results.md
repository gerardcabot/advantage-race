# Step 10: robustness results

## Run status (partial run, stopped 2026-12-15)

Step 10 was stopped by user decision on 2026-12-15, before the 2026-12-18 deadline (decision record in `docs/decisions.md`). This report was rendered from the cached fits only; no model was fitted to produce it.

| phase | task | status |
|---|---|---|
| 0 | λ_max and re-detection jump | ran |
| A1 | R0 (step 4 primary fit, read, not refitted) | read from step 4 |
| A1 | R1₀ | ran: fail_budget (~30 h) |
| A1 | R1 | ran: fail_budget (~39 h) |
| A1 | R2 | ran: fail_divergent (~17.4 h); design §7 outcome 1, "not conclusive (convergence)" |
| A1 | R3, R3+ | not run (stopped) |
| A2 | identification and bias simulations | not run |
| A3 | leave-one-game-out fits of R1, R2 | not run; the Q1 rule below therefore has no result |
| B | T4-a, T4-b, T4-c, T5-b, T5-c, S-E3 fits | not run |
| B | T5-a, T5-d | descriptive, read from step 5's cached fits; no new fit |
| C | R3 and R0-with-summaries LOGO, R2 second_order | not run |

Sections below that say "waiting", "have not finished" or "0 of N tasks available" refer to tasks that were not run.

Generated from the run summary. Mode `real`, step 10 code `5f52568cc9edd2e3` (model code `ef4d312281912da6`), step 4 code `26b1783202052bdf`, step 5 code `9953e02215df5af3`.

## Outcome of the D42 test

The test of a persistent per-catch tracking error is not conclusive: the model with that error did not pass the convergence protocol (outcome fail_divergent). Step 4's curve and gate stand as reported, with the D42 Flag still open.

Q1 rule: waiting for complete held-out fits of R1, R2.

λ_max = 7.199 (target variance 1.0846 (ft/s)², 100 seeds).

## Error models (§3.4)

| fit | outcome | amplitude ft | half-life s | attractor ft | new-game amplitude ft | drift_sd | c_openness | log_tau_openness | hazard_gap | κ | λ | γ | filtered-gap reliability | share of catches > 2 s | band (a) ft | band (b) ft | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R0 | accept | 3.61 [3.38, 3.85] | 0.56 [0.53, 0.59] | 3.89 [3.65, 4.12] | 3.60 [2.95, 4.27] | 0.720 [0.701, 0.740] | 0.876 [0.727, 1.023] | 0.266 [0.217, 0.314] | -0.146 [-0.196, -0.097] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.991 | 0.098 | 1.52 | 1.52 | passed |
| R1_0 | fail_budget | 3.23 [3.08, 3.36] | 0.47 [0.46, 0.49] | 4.26 [4.14, 4.42] | 3.21 [2.93, 3.53] | 0.615 [0.612, 0.619] | 1.371 [1.207, 1.432] | 0.273 [0.255, 0.295] | -0.138 [-0.161, -0.121] | 0.003 [0.003, 0.004] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 | 0.098 | nan | nan | — |
| R1 | fail_budget | 3.21 [3.16, 3.25] | 0.47 [0.46, 0.48] | 4.29 [4.25, 4.34] | 2.98 [2.88, 3.27] | 0.614 [0.611, 0.620] | 1.278 [1.208, 1.393] | 0.270 [0.247, 0.305] | -0.138 [-0.167, -0.106] | 0.003 [0.003, 0.004] | 0.000 [0.000, 0.000] | 0.041 [0.032, 0.062] | 1.000 | 0.098 | 0.01 | 1.52 | failed on checks 1–3 (check 4 not run) |
| R2 | fail_divergent | 3.29 [3.09, 3.49] | 0.46 [0.44, 0.49] | 4.21 [4.01, 4.41] | 3.29 [2.90, 3.67] | 0.612 [0.605, 0.618] | 0.651 [0.415, 0.903] | 0.468 [0.383, 0.549] | -0.227 [-0.293, -0.162] | 0.001 [0.000, 0.003] | 2.339 [1.896, 2.682] | -0.014 [-0.049, 0.020] | 1.000 | 0.098 | 0.00 | 1.52 | failed on checks 1–3 (check 4 not run) |

### Attribution along R0 → R1₀ → R1 → R2 (§3.4)

| quantity | R0 | R1_0 | R1 | R2 | R1₀ − R0 | R1 − R1₀ | R2 − R1 | R2 outside R0's 95% interval | attributed to |
|---|---|---|---|---|---|---|---|---|---|
| typical.half_life_s | 0.562 | 0.475 | 0.474 | 0.464 | -0.087 | -0.001 | -0.010 | yes | R1_0 |
| typical.attractor_ft | 3.890 | 4.264 | 4.286 | 4.213 | 0.374 | 0.022 | -0.073 | yes | R1_0, R2 |
| typical.amplitude_ft | 3.609 | 3.235 | 3.213 | 3.286 | -0.374 | -0.022 | 0.073 | yes | R1_0, R2 |
| typical.gap_at_horizon_ft | 3.890 | 4.264 | 4.286 | 4.213 | 0.374 | 0.022 | -0.073 | yes | R1_0, R2 |
| new_game.half_life_s | 0.562 | 0.468 | 0.475 | 0.464 | -0.093 | 0.007 | -0.011 | yes | R1_0 |
| new_game.attractor_ft | 3.894 | 4.292 | 4.521 | 4.213 | 0.397 | 0.230 | -0.308 | no | R2 |
| new_game.amplitude_ft | 3.604 | 3.207 | 2.977 | 3.286 | -0.397 | -0.230 | 0.308 | no | R2 |
| new_game.gap_at_horizon_ft | 3.894 | 4.292 | 4.521 | 4.213 | 0.397 | 0.230 | -0.308 | no | R2 |
| parameters.b_episode_sd | 2.920 | 2.878 | 2.890 | 2.574 | -0.042 | 0.012 | -0.315 | yes | R2 |
| parameters.b_intercept | 7.088 | 7.084 | 7.025 | 6.965 | -0.004 | -0.059 | -0.060 | no | joint |
| parameters.b_zone_enew | -0.015 | -0.280 | 0.384 | -0.001 | -0.264 | 0.664 | -0.385 | no | R1 |
| parameters.b_zone_sd | 1.616 | 1.550 | 1.827 | 1.530 | -0.065 | 0.276 | -0.297 | no | joint |
| parameters.c_episode_sd | 1.645 | 1.890 | 1.926 | 1.603 | 0.245 | 0.037 | -0.324 | no | R1_0, R1, R2 |
| parameters.c_game_sd | 0.263 | 0.092 | 0.199 | 0.130 | -0.171 | 0.106 | -0.069 | no | R1_0, R1 |
| parameters.c_game_znew | -0.002 | 0.513 | 1.131 | -0.003 | 0.515 | 0.618 | -1.134 | no | joint |
| parameters.c_intercept | 3.890 | 4.264 | 4.286 | 4.213 | 0.374 | 0.022 | -0.073 | yes | R1_0, R2 |
| parameters.c_openness | 0.876 | 1.371 | 1.278 | 0.651 | 0.495 | -0.093 | -0.627 | yes | R1_0, R2 |
| parameters.c_preceding_sd | 0.191 | 0.317 | 0.363 | 0.256 | 0.126 | 0.047 | -0.107 | no | joint |
| parameters.c_preceding_znew | 0.007 | 0.532 | 0.014 | 0.001 | 0.525 | -0.518 | -0.013 | no | joint |
| parameters.c_zone_enew | -0.006 | -0.340 | -0.145 | 0.001 | -0.335 | 0.196 | 0.146 | no | joint |
| parameters.c_zone_sd | 0.562 | 0.498 | 0.498 | 0.594 | -0.064 | 0.000 | 0.096 | no | R2 |
| parameters.drift_sd | 0.720 | 0.615 | 0.614 | 0.612 | -0.105 | -0.001 | -0.002 | yes | R1_0 |
| parameters.hazard_gap | -0.146 | -0.138 | -0.138 | -0.227 | 0.008 | 0.000 | -0.089 | yes | R2 |
| parameters.hazard_intercept | -2.846 | -2.877 | -2.877 | -2.851 | -0.032 | -0.000 | 0.027 | no | joint |
| parameters.hazard_sd | 0.614 | 0.747 | 0.631 | 0.608 | 0.133 | -0.116 | -0.023 | no | R1 |
| parameters.log_tau_episode_sd | 0.542 | 0.748 | 0.759 | 0.738 | 0.206 | 0.012 | -0.021 | yes | R1_0, R1, R2 |
| parameters.log_tau_game_sd | 0.088 | 0.081 | 0.133 | 0.111 | -0.007 | 0.052 | -0.021 | no | R1 |
| parameters.log_tau_game_znew | -0.014 | -0.487 | -0.002 | -0.005 | -0.473 | 0.485 | -0.003 | no | joint |
| parameters.log_tau_intercept | 0.437 | 0.317 | 0.158 | 0.231 | -0.120 | -0.159 | 0.073 | no | R1 |
| parameters.log_tau_openness | 0.266 | 0.273 | 0.270 | 0.468 | 0.006 | -0.002 | 0.198 | yes | R2 |
| parameters.log_tau_preceding_sd | 0.064 | 0.037 | 0.044 | 0.042 | -0.027 | 0.007 | -0.003 | no | joint |
| parameters.log_tau_preceding_znew | -0.015 | -0.007 | -0.666 | -0.001 | 0.008 | -0.659 | 0.665 | no | R1, R2 |
| parameters.log_tau_zone_sd | 0.056 | 0.098 | 0.115 | 0.123 | 0.043 | 0.017 | 0.008 | no | R1 |
| parameters.log_tau_zone_znew | -0.002 | -0.088 | -0.126 | 0.004 | -0.087 | -0.037 | 0.130 | no | joint |
| parameters.shape_sd | 0.997 | 1.006 | 1.022 | 0.913 | 0.009 | 0.016 | -0.108 | no | joint |
| parameters.kappa | 1.000 | 0.003 | 0.003 | 0.001 | -0.997 | -0.000 | -0.002 | yes | R1_0, R2 |
| parameters.lambda | 0.000 | 0.000 | 0.000 | 2.339 | 0.000 | 0.000 | 2.339 | yes | R2 |
| parameters.gamma | 0.000 | 0.000 | 0.041 | -0.014 | 0.000 | 0.041 | -0.054 | yes | R1, R2 |
| reliability.kappa_median | 1.000 | 0.003 | 0.003 | 0.001 | -0.997 | -0.000 | -0.002 | — | — |
| reliability.lambda_median | 0.000 | 0.000 | 0.000 | 2.339 | 0.000 | 0.000 | 2.339 | — | — |
| reliability.observed_gap_variance | 9.810 | 9.810 | 9.810 | 9.810 | 0.000 | 0.000 | 0.000 | — | — |
| reliability.mean_white_variance | 0.688 | 0.000 | 0.000 | 0.000 | -0.688 | -0.000 | -0.000 | — | — |
| reliability.mean_persistent_variance | 0.000 | 0.000 | 0.000 | 3.489 | 0.000 | 0.000 | 3.489 | — | — |
| reliability.reliability_observed_gap | 0.930 | 1.000 | 1.000 | 0.644 | 0.070 | 0.000 | -0.356 | — | — |
| reliability.mean_filtered_deviation_variance_without_velocity | 0.085 | 0.000 | 0.000 | 0.000 | -0.085 | -0.000 | -0.000 | — | — |
| reliability.reliability_filtered_deviation_without_velocity | 0.991 | 1.000 | 1.000 | 1.000 | 0.009 | 0.000 | 0.000 | — | — |

### Prior sensitivity (power scaling)

| fit | quantity | sensitivity | weight efficiency | flagged |
|---|---|---|---|---|
| R0 | half_life_s | 0.007 | 1.000 | no |
| R0 | attractor_ft | 0.005 | 1.000 | no |
| R0 | amplitude_ft | 0.005 | 1.000 | no |
| R1_0 | half_life_s | 0.009 | 1.000 | no |
| R1_0 | attractor_ft | 0.022 | 1.000 | no |
| R1_0 | amplitude_ft | 0.022 | 1.000 | no |
| R1_0 | kappa | 0.027 | 1.000 | no |
| R1 | half_life_s | 0.020 | 1.000 | no |
| R1 | attractor_ft | 0.018 | 1.000 | no |
| R1 | amplitude_ft | 0.018 | 1.000 | no |
| R1 | kappa | 0.018 | 1.000 | no |
| R1 | gamma | 0.012 | 1.000 | no |
| R2 | half_life_s | 0.007 | 1.000 | no |
| R2 | attractor_ft | 0.005 | 1.000 | no |
| R2 | amplitude_ft | 0.005 | 1.000 | no |
| R2 | kappa | 0.001 | 1.000 | no |
| R2 | lambda | 0.002 | 1.000 | no |
| R2 | gamma | 0.000 | 1.000 | no |

## Identification of λ (§3.5, §3.6)

Identification simulations have not finished.

## Out of sample (D44 rule)

Held-out fits present (of 10): R0 10, all converged: True.

## Re-detection jump (S-J, descriptive)

| h | switches | baseline keyframes | var switch ft² | var baseline ft² | sd_jump ft |
|---|---|---|---|---|---|
| 1 | 22294 | 2646219 | 0.0580 | 0.0030 | 0.235 |
| 2 | 22275 | 2645145 | 0.1747 | 0.0211 | 0.392 |
| 3 | 22256 | 2643912 | 0.3845 | 0.0772 | 0.554 |
| 4 | 22234 | 2642502 | 0.7119 | 0.2017 | 0.714 |
| 5 | 22216 | 2640818 | 1.1781 | 0.4320 | 0.864 |
Median documented per-axis sigma of extrapolated positions: 1.658 ft. How the provider re-anchors is undocumented.

## Tier B items


T5-a lag interval [6, 6] over 999 game-cluster resamples; L = 6: holding.
The race-signal label of step 5 holds with the lag at every value in its 95% range (L = 6).

T5-d: 18 of 62 MAP fits whose LAML decreased beyond tolerance (D65 count {'flagged': 18, 'fits': 62}; matches: True); reported numbers resting on them: gate, V1, V2, V3.
T5-b: 0 of 20 tasks available.
T5-c: 0 of 100 tasks available.

## Tier C items


Every leave-one-game-out fold present and passed the convergence protocol: R0 yes.

## Inventory (§5)

| step | parameter | step 10 | summary key |
|---|---|---|---|
| 2→4–7 | Butterworth cutoff 5 Hz (D20) | done (D21) | — |
| 2→4–7 | glitch rule threshold (D23) | done (D21) | — |
| 2→4–7 | sigma reading radial vs per-axis (D22) | κ free in R1₀–R3+ | error_models |
| 3→4 | catch frame: Rolland radius or end of approach (D26) | T4-a | t_items.T4-a |
| 3→4 | catches whose clock never runs (D40) | T4-b | t_items.T4-b |
| 4 | error model (D42) | §3 | error_models |
| 4 | curve family (D41) | R2 on second_order (tier C) | tier_c |
| 4 | structure, dropout link, gap definition, priors (D44, D43, D38, D45) | power-scaling of R2 | error_models.R2 |
| 4 | extrapolated keyframes | T4-c | t_items.T4-c |
| 4 | per-game bootstrap | delete-one-game leverage (§7.2) | logo.leverage |
| 5 | lag L = 6 | T5-a | t_items.T5.T5-a |
| 5 | episode parameters of training folds (Flag) | T5-b | t_items.T5.T5-b |
| 5 | extrapolated rows | T5-c | t_items.T5.T5-c |
| 5 | MAP fits with decreasing LAML | T5-d | t_items.T5.T5-d |
| 6 | step 6 §11 sensitivities | collate only | docs/value_results.md |
| 7 | not designed yet | §7.3 requirements | — |
