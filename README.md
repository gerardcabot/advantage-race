# advantage-race

How long an offensive advantage lasts and what hesitation costs, on SkillCorner ACB open data. This is the step 1 repository and data layer; the full competition README comes later. Method decisions and their evidence are in `docs/decisions.md`.

## Reproduce from a clean environment

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). The data (about 361 MB of tracking for 10 games) is downloaded into `.cache/` and is never committed.

```bash
uv sync
uv run advantage-race fetch
uv run advantage-race build
uv run advantage-race validate-sync
uv run advantage-race episodes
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

## License

MIT, see `LICENSE.md`.
