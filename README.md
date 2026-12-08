# advantage-race

How long an offensive advantage lasts and what hesitation costs, on SkillCorner ACB open data. This is the step 1 repository and data layer; the full competition README comes later. Method decisions and their evidence are in `docs/decisions.md`.

## Reproduce from a clean environment

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). The data (about 361 MB of tracking for 10 games) is downloaded into `.cache/` and is never committed.

```bash
uv sync
uv run advantage-race fetch
uv run advantage-race build
uv run advantage-race validate-sync
uv run advantage-race episodes
uv run advantage-race closing-curve
uv run advantage-race race
uv run pytest -q
uv run pytest -q --run-integration
```

- `fetch` downloads the pinned dataset commit and verifies every tracking file against its git-lfs sha256. Use `--clone-dir <path to a local SkillCorner/opendata-basketball clone>` to reuse local files: it avoids the tracking downloads only if the git-lfs content is present in that clone (a clone without `git lfs pull` holds pointer files, so the tracking is still downloaded); a git clone must be at the pinned commit with no changes under `data/`. `--seed-dir` takes pre-downloaded tracking files. Network behaviour is opt-in: `--timeout <seconds>`, and `--max-attempts <n>` together with `--backoff <seconds>` to retry transient failures (HTTP 408, 429, 503, truncated or reset connections), honouring `Retry-After`; by default there is no timeout and one attempt.
- `build` parses tracking into parquet and builds the smoothed player table (step 2), printing the per-game keyframe rate, cutoff and glitch share.
- `smoothing-report` reproduces the step 2 evidence (keyframe cadence and quantisation, spectra, Winter residual analysis, hold-out comparison of derivative methods, glitch flag, speed/acceleration distributions, closing half-life per method). About 25 s per game.
- `validate-sync` checks tracking against events and exits non-zero on failure.
- `pytest` skips the integration tests, with the reason printed, if the data is not cached; `--run-integration` makes them fail instead.
- Lint: `uv run ruff check` and `uv run ruff format --check`.

## Smoothed positions and measurement error (step 2)

```python
from advantage_race import load_smoothed_tracking
from advantage_race.paths import DEFAULT_CACHE_DIR, GamePaths

smoothed = load_smoothed_tracking(GamePaths(DEFAULT_CACHE_DIR, 114086))
```

`smoothed.players` has one row per player-frame with `x, y, vx, vy, speed, accel, sigma, isDetected, predError, glitch` and more. The 25 fps positions are linear interpolations of 10 Hz keyframes; `smoothed.source_rate_hz` is that keyframe rate, detected from the data, and `smoothed.cutoff_hz` (its Nyquist frequency) is the Butterworth cutoff. Units are feet and seconds. `sigma` is the per-axis position standard deviation implied by `predError` (`reading="per_axis"` gives the alternative reading); `detection_transition` marks frames next to an `isDetected` switch and `glitch` marks frames around keyframes with outlying acceleration. Method and evidence: `docs/decisions.md`, D18-D24.

## Catch episodes (step 3)

```python
from advantage_race import load_game_episodes
from advantage_race.paths import DEFAULT_CACHE_DIR, GamePaths

result = load_game_episodes(GamePaths(DEFAULT_CACHE_DIR, 114086))
```

`result.episodes` has one row per frontcourt catch after a completed pass: catch frame (first entry of the ball within Rolland et al.'s 1.6 ft of the receiver) and event stamp; the first decision under three definitions (`risk`: shoot / pass / drive / dribble / other / censored, timed when the ball leaves the hands or the drive starts; `action_risk`, where dribbles, isolations and posts are not terminal; `commit_risk`, with shots timed at the gather), each with `*_decided_before_catch` for decisions at or before the catch, which are outside the hazard risk set; `AT_CATCH_COVARIATES` (openness, assigned defender, pass, preceding actions, clocks, score), `post_*` descriptors that use information after the catch, and value outcomes (`shot_quality`, `shot_made`, chance and possession points from shots and free throws). `result.panel` has one hazard row per episode, 10 Hz keyframe interval and defender; every covariate is computed causally from the delivered keyframes up to the start of the interval (`covariate_frame`; no zero-phase smoothing, velocities are backward keyframe differences) and the `*_event` / `*_at_risk` columns give the outcome. `result.guarding` holds the per-game Franks et al. guarding weights used for `assigned` and `help`. For leave-one-game-out, `fit_episode_parameters([other.samples for other in other_games])` pools the guarding, region and timing-offset samples of other games and `build_game_episodes(context, parameters)` applies them. `uv run advantage-race episodes` builds every game and prints the data-quality table. Method and evidence: `docs/decisions.md`, D25-D37.

## Closing curve (step 4)

```python
from advantage_race.closing_model import ModelSpec, SamplerSettings, fit_closing_model
from advantage_race.closing_report import concatenate, load_games, prepare
```

`prepare(episodes, panel, gap)` turns the step 3 panel into one trajectory per at-risk catch: the gap to the closest defender (`gap="closest"`; `assigned_at_catch` and `franks` are sensitivity variants) at each 10 Hz keyframe from the catch to the first decision, its per-observation sigma (D22) and the decision indicator; a catch is censored when the game clock stops after having run (dead ball). `fit_closing_model` fits, with NumPyro NUTS, a joint model: a per-catch approach curve (`shape`: exponential; second order with the catch's own initial closing velocity, critically damped or with an estimated damping ratio; Weibull; or a flexible keyframe-grid shape) with partial pooling by zone, preceding action and game plus at-catch covariates (`structure="full"`, or the `"reduced"` variant without group effects on the closing speed and the initial velocity), a Brownian deviation anchored at the catch, measurement error, and a discrete-time decision hazard on the filtered current gap (shared parameters), so that decisions taken earlier on catches that close faster do not bias the curve. Every fit follows one convergence protocol: divergent runs restart at a higher target acceptance, otherwise the same four chains are extended and all their draws pooled until R-hat < 1.01 and bulk/tail ESS > 400 or the draw budget is spent, and every check is recorded with the seed.

`uv run advantage-race closing-curve --results-file docs/closing_results.md` runs the whole step in one command: every family on all games and per held-out game, the family with the best leave-one-game-out log score among fully converged ones, the full or reduced specification by the rule of D44, then the missing-at-random and alternative-gap sensitivity fits; it prints and writes the generated results report (`docs/closing_results.md`: estimates with posterior intervals, court map, effects of zone and preceding action, posterior predictive checks, the step 4 gate and the convergence record of every fit). Every finished fit is cached under `.cache/advantage_race/closing/` (JSON checkpoint plus posterior draws in `closing/draws/*.npz`, read back with `read_posterior_draws`), keyed by the code digest, data and sampler settings only, so rerunning with other workers or stages reuses them. `--shapes`, `--no-logo` and `--no-sensitivity` restrict the run. Method and decisions: `docs/decisions.md`, D38-D52.

## The race (step 5)

```python
from advantage_race.race_data import person_period, catch_table, first_event_rows, time_zero_table
from advantage_race.race_model import MODEL_A, MODEL_B, build_design, fit_race_nuts
from advantage_race.race_map import fit_race_map
```

`person_period(episodes, panel)` turns the step 3 panel into discrete-time person-period rows (one per 0.1 s keyframe interval from the catch to the decision, live-ball rule of step 4) with the closest-defender gap, the closing speed and its defender and receiver parts, and the decision cause. Model A (`MODEL_A`) is a cause-specific multinomial logit with random-walk baselines, at-catch covariates, zone, preceding-action and game effects, and the current gap and closing speed; model B (`MODEL_B`) is the same without the two race terms. `fit_race_nuts` fits with NumPyro NUTS under step 4's convergence protocol; `fit_race_map` is the penalised MAP engine (Laplace marginal likelihood, Fellner-Schall updates) used for simulations, the per-game bootstrap and the measurement-error bias analysis. `first_event_rows(rows, threshold)` builds the "recovered" first-event and post-recovery rows, `time_zero_table` the catches decided at or before the catch.

`caffeinate -i uv run advantage-race race --results-file docs/race_results.md` runs the pre-registered step in stages, in this order: `simulations` (null calibration, power, anticipation and recovery studies; frozen to `race/simulations_*.json` before any real-data fit), `gate` (A and B, NUTS and MAP, all games and per held-out game), `label` (commit definition, lagged race terms, B* and B_rec), `first_event` (time-zero component, first and second transitions at G* = 3.5, 4 and 6 ft), `sensitivity`, `bootstrap` (999 per-game resamples, MAP) and `bias` (error-structure bias analysis, MAP). Expected wall time is about 30-47 h on 14 cores (design estimate; longer if NUTS fits need restarts or extensions). Every task is cached under `.cache/advantage_race/race/`, so an interrupted run resumes where it stopped (it prints "tasks: N cached, M to run"); `--stages` runs a subset (the simulations must exist for the same code first), `--workers` and `--map-workers` set the parallelism. If a task raises, no further task is started, every finished task stays cached and the run stops with the failed tasks named; rerunning resumes. The generated report is written to `--results-file`; curve tables, per-row hazard draws and bootstrap intervals are in `race/`, and the run summary (`race/race_summary_*.json`, its path is printed in the report) re-renders the report without running anything: `uv run advantage-race race --from-summary .cache/advantage_race/race/race_summary_<key>.json --results-file docs/race_results.md`. `uv run python ../plans/verify_step5.py` checks every number of `docs/race_results.md` against that summary and recomputes the gate, calibration, V4, outcome and label rules.

Step 6's rerun at its estimated threshold uses the same code with another G* grid, for example `uv run advantage-race race --stages first_event bootstrap bias --thresholds 4.7 4.2 5.3 --results-file docs/race_results_acb.md`: the frozen simulations and the gate, label and sensitivity fits are reused, the first-event fits, bootstrap resamples and bias replicates are keyed by the grid and run again.

Disk: the per-row hazard draws are the largest output. Every retained posterior draw of the four per-row hazard sets (A and B, full data and held out, 4 x 26,970 rows x 5 causes, float32) takes 2.16 MB, about 1.98 MB compressed (measured compression 0.92 on synthetic hazards); a fit keeps floor(min bulk-ESS) draws (D48), at most chains x draws = 4,000. So the hazard files take about 0.8 GB at the protocol's minimum ESS of 400, about 2 GB at the ESS of 850-1,011 of the synthetic timing probe, and at most 7.9 GB. The 999 bootstrap resamples add 0.24 GB (60,990 float32 curve points each), the posterior draws of the nine full-data fits that keep them about 13 MB each at 4,000 draws (estimated from model A's parameter count); figures and measurement in D63. A hard kill of the driver (`kill -9`, the out-of-memory killer) leaves its spawn workers running with parent pid 1; list them with `pgrep -P 1 -fl multiprocessing.spawn` and stop them with `pkill -P 1 -f multiprocessing.spawn` before resuming. Interrupted writes leave `*.part` files, which the next run removes. Method and decisions: `docs/decisions.md`, D53-D64.

## Step 6: space to points

`caffeinate -i uv run advantage-race value --clone-dir ../opendata-basketball --results-file docs/value_results.md` runs the pre-registered step 6 (`plans/step6_design.md` v3.5) in stages, in this order: `truths` (the five null-truth fits, D78), `simulations` (the studies of design §12.2, frozen to `value/simulations_*.json` before any real-data fit), `label` (the season contrast between contested and uncontested threes within player: conditional likelihood, its companions, player folds, the mapping to feet under the two named scenarios), `frozen` (G*_ACB, reported and not fed back to step 5), `tracking` (the tracking-only value model and its sensitivities), `drive`, `pass` and `bias` (measurement-error analysis). The real-data stages refuse to start before the simulations are frozen. Expected wall time is about 6-10 h on 14 cores (the sum of the design's §14 estimates, most of them not measured). Every task is cached under `.cache/advantage_race/value/`, so an interrupted run resumes where it stopped ("tasks: N cached, M to run"); `--stages` runs a subset; `--workers` (default 2) sets the NUTS fits in parallel, each in a fresh worker process, and `--map-workers` the MAP processes; `--from-summary PATH --results-file FILE` renders the report again without running. The outputs for step 7 are written to `.cache/advantage_race/value/outputs/` (`--outputs-dir`), one JSON file each plus the draws of the drive value (`drive_value_theta_<horizon>.npz`); the command exits with 1 if an output breaks its declared schema. `uv run advantage-race value --synthetic 0 --simulation-seeds 2 --nuts-seeds 1 --bootstrap-resamples 6 --bias-replicates 2 --block-imputations 2 --map-refit-resamples 2 --coverage-resamples 2 --chains 1 --warmup 30 --draws 30 --max-draws 30 --cache-dir /tmp/value_check` runs every stage on a small generated data set (no real data is read; the run is marked as not pre-registered and as synthetic in its summary, in every output and at the head of the report; its outputs go to `value/outputs_synthetic-0/` and it refuses to replace a results file or outputs of a real run). `uv run python ../plans/verify_step6.py SUMMARY_JSON RESULTS_MD` checks a results file against its run summary and fails on a synthetic summary unless `--synthetic` is given. A run is pre-registered only with the declared counts and the default seed and sampler settings. Method and readings of the design: `docs/decisions.md`, D66-D89.

Tests: `uv run pytest` runs the unit tests; `uv run pytest --run-integration` adds the real-data checks and the heavy synthetic tests (NUTS recovery, the end-to-end pipeline test of step 5, about 11 minutes, and that of step 6, about 7 minutes; the whole run about 39 minutes, measured 2026-12-04).

## License

MIT, see `LICENSE.md`.
