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
- `build` parses tracking into parquet.
- `validate-sync` checks tracking against events and exits non-zero on failure.
- `pytest` skips the integration tests, with the reason printed, if the data is not cached; `--run-integration` makes them fail instead.
- Lint: `uv run ruff check` and `uv run ruff format --check`.

## License

MIT, see `LICENSE.md`.
