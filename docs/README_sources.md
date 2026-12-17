# Where each number in the README comes from

Every path is relative to the repository root.

- 3,411 catches, 10 games: `docs/race_results.md`, section "Data" (catches=3411, games=10).
- Step 4, 0.56 s [0.53, 0.59] and 3.89 ft [3.65, 4.12]: `docs/closing_results.md`, the "Typical catch" row "primary free_shape".
- Step 4, half-life 0.49-0.51 s at a 5.0 ft gap and 0.60-0.63 s at 9.4 ft, attractor 3.09 ft in the key and 5.01 ft far from the basket, family range 0.40-0.77 s: `docs/figures/NOTES.md`, section "Figure 1", from `docs/closing_results.md` and D52 in `docs/decisions.md`.
- Step 4, no detected zone effect on closing speed (zone sd 0.056 [0.004, 0.167]): `docs/closing_results.md`, row `log_tau | zone`, and D52 in `docs/decisions.md`.
- Closing speed per defender, split-half reliability 0.24 [-0.09, 0.47]: `docs/cards_results.md`, metric D1 and section "Sentences".
- Step 5, gate label "race signal", 67.4 (se 12.0), better in 9 of 10 games: `docs/race_results.md`, section "Gate 2", NUTS row "gate".
- Step 5, 52.1 for shots: `docs/race_results.md`, "per-outcome decomposition" (52.14).
- Step 5, -202.6 and "the receiver's own movement predicts even better": `docs/race_results.md`, the `a_vs_b_rec` value and the statement "B_rec scores at least as well as A" in the same section.
- Step 5, recovered first by 3 s at 3.5, 4 and 6 ft (0.161, 0.246, 0.650 with intervals): `docs/race_results.md`, section "First event", third value of each `first_event` line; also `docs/figures/NOTES.md`, section "Figure 2".
- Step 6, 0.130 [0.083, 0.179], 15,021 threes, 240 players, held-out confirmation: `docs/value_results.md`, section "Primary" (outcome confirmed; Delta_pts^h; 15,021 = attempts_both_cells).
- Step 6, no gap separates contested from open shots: `docs/value_results.md`, section "G*_ACB: the frozen estimator".
- Step 7 sentence (verbatim): the `sentence` field of the step 7 primary output, reproduced in `docs/cards_results.md`. It is outcome (c), "not detected", of `docs/design/step7_design.md` §8.3, and §13.2 of that design forbids reading it as "no effect".
- Step 8, dribble share and openness at the catch separate players, decision time does not: `docs/cards_results.md`, section "Ten-game metrics" (P3c and P6 `separates_players`, P1 `does_not_separate_players`).
- 17 teams: `docs/cards_results.md`, section "Team summary" (17 distinct teams), and `docs/design/step8_design.md` §1.1.
- Closing-curve model chosen by a convergence rule: `docs/closing_results.md`, section "Selection". No family passes the posterior predictive check: D52 in `docs/decisions.md`.
- Step 10 stopped, "not conclusive (convergence)": `docs/robustness_results.md`, sections "Run status" and "Outcome of the D42 test"; D111 in `docs/decisions.md`.
- Run times for fetch, build, validate-sync, episodes and pytest: `docs/quickstart.md` (measured on a 14-core laptop). closing-curve about 30 h and race 131,220 s (36.5 h): `docs/quickstart.md` and the headers of `docs/closing_results.md` and `docs/race_results.md`.
- value about 3 h: computed in the `advantage-race value` output (`runtime_s` 9,586 in the run summary under the cache; 330 of 6,812 tasks were reused from an interrupted first attempt).
- hesitation about 20 min and cards about 50 min: computed in the `advantage-race hesitation` and `advantage-race cards` output (times of the real runs' log files).
- `--closing-draws` path: `docs/closing_results.md`, section "Posterior draws (cache-relative paths)", line `free_shape`.
- Viewer sha256: the digest of the `viewer_results_v1.npz` asset of release v1.0.0; see `docs/viewer.md`.
- Data licence: MIT, as stated by the `SkillCorner/opendata-basketball` repository.
