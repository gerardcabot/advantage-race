# advantage-race

How long an offensive advantage lasts and what hesitation costs, on SkillCorner ACB open data. This is the step 1 repository and data layer; the full competition README comes later. Method decisions and their evidence are in `docs/decisions.md`.

## Reproduce from a clean environment

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). The data (about 361 MB of tracking for 10 games) is downloaded into `.cache/` and is never committed.

```bash
uv sync
uv run advantage-race fetch
uv run advantage-race build
uv run advantage-race validate-sync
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

## License

MIT, see `LICENSE.md`.
