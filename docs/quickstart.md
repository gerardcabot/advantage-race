# Quickstart: reproduce from a clean environment

Everything below starts from an empty machine with `git` and [uv](https://docs.astral.sh/uv/) installed. uv downloads Python itself if the system has none; every step marked Run below was executed on Python 3.12. No data is stored in the repository: the SkillCorner ACB open data is downloaded and checked against its git-lfs sha256 on the first run.

Each step is marked with how it was checked:

- **Run**: executed from a clean environment while preparing this page, with the duration measured (Apple silicon laptop, 14 cores, BLAS threads limited to 2).
- **Not run**: copied from the CLI and from the recorded durations of the real runs; it takes more than a day, so it was not repeated for this page.

## Short version for the README

```bash
git clone https://github.com/gerardcabot/advantage-race
cd advantage-race
uv sync --locked
uv run advantage-race fetch
uv run advantage-race build
uv run advantage-race episodes
uv run pytest -q
```

This downloads about 360 MB, runs the data layer and the unit tests in a few minutes, and needs no configuration. The two long statistical runs (steps 4 and 5 below) are separate commands.

## Steps

### 1. Clone and install (Run)

```bash
git clone https://github.com/gerardcabot/advantage-race
cd advantage-race
uv sync --locked
```

`uv sync --locked` creates `.venv/` from `uv.lock` (runtime and dev dependencies) and fails instead of re-resolving if the lock is out of date. To use the package without cloning, `uv pip install .` from a checkout or from a built wheel (`uv build`) installs the `advantage-race` command; it is then run as `advantage-race <command>` instead of `uv run advantage-race <command>`.

### 2. Download the data (Run, 32 s)

```bash
uv run advantage-race fetch
```

Downloads the 10 games (events, game data and tracking, about 360 MB) of the pinned commit of `SkillCorner/opendata-basketball` into `.cache/advantage_race/raw/` and verifies every tracking file. Already verified games are skipped, so after a failed or interrupted download the same command can be run again. On an unreliable connection, add `--timeout 60 --max-attempts 3 --backoff 5` (see the README for what is retried). `--games <id> ...` restricts every command to some games, for example `--games 114086` for one game (about 5 s).

### 3. Parse and check the data (Run)

```bash
uv run advantage-race build            # parquet and smoothed positions, 39 s
uv run advantage-race validate-sync    # tracking against events, 4 s, non-zero exit on failure
uv run advantage-race episodes         # catch episodes and the data-quality table, 130 s
```

After `build` the cache is about 1.1 GB.

### 4. Defender closing curve (Not run, about 30 h)

```bash
uv run advantage-race closing-curve --results-file docs/closing_results.md
```

Fits every curve family on all games and leave-one-game-out with NumPyro NUTS, then the sensitivity fits, and writes the report. The real run took about 30 h on a 14-core machine, in two invocations (the first was interrupted); the last one took 70,290 s (19.5 h), as recorded in the header of `docs/closing_results.md`. Finished fits are cached under `.cache/advantage_race/closing/`, so an interrupted run resumes where it stopped. On macOS, prefix `caffeinate -i` to keep the machine awake. Use `--logo-workers <n>` to limit parallelism on a smaller machine.

The committed `docs/closing_results.md` is the result of the original run; this command overwrites it, and `git diff docs/closing_results.md` shows how a rerun differs.

### 5. The race (Not run, about 36.5 h)

```bash
uv run advantage-race race --results-file docs/race_results.md
```

Runs the pre-registered stages (simulations, gate, label, first event, sensitivity, bootstrap, bias). The recorded run took 131,220 s (36.5 h) on 14 cores (header of `docs/race_results.md`). It is cached per task and resumable; `--stages` runs a subset, `--workers` and `--map-workers` set the parallelism, and the report can be re-rendered without any computation from a cached run summary:

```bash
uv run advantage-race race --from-summary .cache/advantage_race/race/race_summary_<key>.json --results-file docs/race_results.md
```

The per-row hazard draws are the largest output (the README gives the disk figures, from under 1 GB to at most 7.9 GB).

### 6. Tests

```bash
uv run pytest -q                       # Run, no data needed: 304 passed, 37 skipped in 166 s (Python 3.12)
uv run pytest -q --run-integration     # Not run here
uv run ruff check                      # Run
uv run ruff format --check             # Run
```

Without downloaded data, the 37 skipped tests are the real-data integration tests (the skip reason names the missing data) and two heavy synthetic ones. With the data from step 2 in `.cache/advantage_race/`, the integration tests run on their own; `--run-integration` makes missing data a failure instead of a skip and also enables the heavy synthetic tests (the README gives about 18 minutes).

## Continuous integration

`.github/workflows/ci.yml` runs `ruff check`, `ruff format --check` and `pytest -q` (no data, so the integration tests are skipped) on Python 3.12 and 3.13 for every push to `master` and every pull request. `.github/workflows/smoke.yml` is started by hand (Actions tab, "Download smoke test") and downloads one game and runs `validate-sync` on it.
