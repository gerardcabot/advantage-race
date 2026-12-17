# Advantage race: how long an open catch lasts in the ACB

Video: https://youtu.be/W5zjc4Bzbkk

## The idea

When a player catches the ball with space, a race starts: the closest defender closes out while the receiver decides to shoot, pass, drive or dribble. I use SkillCorner's open tracking data of ten ACB games (3,411 catches after a completed pass) to measure how fast that space disappears, which decisions happen while it lasts, what it is worth in points, and whether deciding later goes with fewer points.

Why I chose this: I have played basketball for many years and coached for some of them. I really love the game, and I wanted to bring it together with data science and analytics to improve performance analysis and scouting.

I fixed each step's rules and result sentences before running it on real data, and report negative results too.

## What I found

![Figure 1](docs/figures/figure1_court_map.png)

### Step 4: Closing

For a typical catch, the gap to the closest defender halves in 0.56 s [0.53, 0.59] and settles at 3.89 ft [3.65, 4.12]. More open catches close more slowly: the half-life is 0.49–0.51 s at a 5.0 ft gap and 0.60–0.63 s at 9.4 ft. Zone has no detected effect on closing speed, but it changes where the defender settles, from 3.09 ft in the key to 5.01 ft far from the basket. Levels depend on the curve family (half-life 0.40 to 0.77 s).

With ten games, closing speed does not separate defenders (split-half reliability 0.24 [-0.09, 0.47]).

![Figure 2](docs/figures/figure2_race.png)

### Step 5: The race

The pre-registered gate passed with the label "race signal". Adding the current gap and closing speed improves the held-out log score by 67.4 (se 12.0, better in 9 of 10 games), mostly for shots (52.1). But a model with the receiver's own movement predicts even better (−202.6), so these terms are not uniquely informative.

How often the defender recovers first within 3 s depends on where I draw the "contested" line: 0.161 [0.115, 0.212] at 3.5 ft, 0.246 [0.183, 0.316] at 4 ft and 0.650 [0.550, 0.728] at 6 ft.

### Step 6: Space in points

An uncontested three goes with 0.130 more points per shot [0.083, 0.179] than a contested three by the same shooter. It uses 15,021 season threes from 240 players, counts points over the possession, is confirmed by the held-out rule and is not causal. No gap in the ACB data separates contested from open shots, so I use published thresholds.

### Step 7: Deciding later

Sentence fixed before the run:

"No association between decision time and the possession's points is detected in ten games: -0.0043 points per extra tenth of a second (95% interval [-0.0120, 0.0026]). In simulation the interval excluded zero in 22.5% of samples with a true cost of 0.05 points per second and in 72.5% with 0.1; a cost of the size suggested earlier (0.05 points per second) cannot be ruled out."

### Step 8: Player cards

In ten games, dribble share and how open the player is at the catch separate players. Decision time does not.

## How I did it

I download the data at a pinned commit (tracking checked by sha256) instead of storing it. I smooth positions with a cutoff estimated from the data, and the provider's error estimate enters the models as measurement error.

The closing is a Bayesian hierarchical curve and the decisions a discrete-time competing risks model. For the value of space I compare season threes within each player, for decision time I use a within player-game regression with a sensitivity analysis for unobserved confounding, and the cards use shrinkage.

I validate every model leaving one game out, bootstrap over games for the intervals, and froze the null and power simulations before any real-data fit.

No value is hardcoded: every threshold is estimated or cited from a primary source. Each decision is in `docs/decisions.md` and the pre-registered designs in `docs/design/`.

## Limitations

With ten games and 17 teams, team and player results are descriptive, with wide intervals. Everything here is an association, not a cause. I chose the closing-curve model by a convergence rule declared beforehand, not because it predicts best, and no curve family passes the posterior predictive check.

Step 10 (`advantage-race robustness`) was stopped early (`docs/robustness_results.md`). The model with a persistent per-catch tracking error did not converge with 10 games, so the pre-registered outcome is "not conclusive (convergence)".

## Reproduce

You only need `git` and [uv](https://docs.astral.sh/uv/), which installs Python 3.12+ itself. The data (about 360 MB) downloads and is verified on the first run.

```bash
git clone https://github.com/gerardcabot/advantage-race
cd advantage-race
uv sync --locked
uv run advantage-race fetch            # 32 s
uv run advantage-race build            # 39 s
uv run advantage-race validate-sync    # 4 s
uv run advantage-race episodes         # 130 s
uv run pytest -q                       # 166 s
uv run advantage-race closing-curve --results-file docs/closing_results.md   # ~30 h
uv run advantage-race race --results-file docs/race_results.md               # ~36.5 h
uv run advantage-race value --results-file docs/value_results.md             # ~3 h
uv run advantage-race hesitation --closing-draws .cache/advantage_race/closing/draws/free_shape_8afdf7c694a80fe7.npz  # ~20 min
uv run advantage-race cards --results-file docs/cards_results.md             # ~50 min
uv run advantage-race figures
```

The `--closing-draws` file is listed under "Posterior draws" in `docs/closing_results.md`.

Long runs are cached and resume where they stopped.

## Viewer

The Streamlit viewer shows each catch frame by frame, with the closing curve and decision probabilities.

Live viewer: https://advantage-race.streamlit.app

```bash
uv sync --extra viewer
export ADVANTAGE_RACE_RESULTS_URL=https://github.com/gerardcabot/advantage-race/releases/download/v1.0.0/viewer_results_v1.npz
export ADVANTAGE_RACE_RESULTS_SHA256=59ccac49202c1e41d5e948261a8685efccfa7490a1a9305adc1b43c457d01723
uv run streamlit run viewer/streamlit_app.py
```

Without the two variables it only shows the tracking.

## Open-source potential

The package works for any game in SkillCorner's open-data format: it builds the catch episodes and fits the closing curve and the race model. More games or leagues could test what ten games can't, like closing skill per defender.

## License

MIT, see `LICENSE.md`. Data: SkillCorner's open data (`SkillCorner/opendata-basketball`, MIT). Libraries: NumPyro, JAX, NumPy, SciPy, pandas, matplotlib, ArviZ, PyArrow, and Streamlit and Plotly for the viewer (full list in `uv.lock`).
