# Viewer

An interactive Streamlit viewer of the catch episodes, frame by frame. For each frontcourt catch after a completed pass it shows:

- the court: smoothed positions of the ten players (step 2) and the ball, from the pass release to the decision plus one second on each side, with play/pause and a slider; the receiver and the defender closest at the catch are ringed and joined by a dotted line;
- the advantage: the distance from the closest defender to the receiver at every 10 Hz keyframe (with the per-observation measurement sd of D22), the distance to the defender assigned at the catch, and the step 4 closing curve (primary `free_shape` model) started at the catch's observed gap, with the catch's zone effect or for the typical catch, median and 95% interval;
- the decision taken (shoot, pass, drive, dribble or other, with the event type, e.g. `other (turnover)`), the time to decide and the possession points after the catch;
- step 5: model A's probability of each decision in the next 0.1 s along the catch, posterior mean and 95% interval (in-sample, the model was fitted on all 10 games);
- step 6, when its outputs exist: the expected points of passing (PV0 on the delivered horizon) and of driving (the receiver's shrunk value, or the league-average driver), labelled not causal.

Selection: game, attacking team, receiver, decision, and whether to keep only catches in the race model's risk set (catches decided at or before the catch have no gap trajectory).

## Run it locally

```bash
uv sync --extra viewer
uv run streamlit run viewer/streamlit_app.py
```

No configuration is needed. On start the viewer downloads the list of games and then, for the selected game only, its events and tracking from SkillCorner's open-data repository at the pinned commit, verifying the tracking file against its git-lfs sha256 (the same code as `advantage-race fetch`). It then builds the smoothed tracks and the catch episodes in a separate process, so that their memory is returned when it ends, and caches everything under `.cache/advantage_race/` (`ADVANTAGE_RACE_CACHE_DIR` overrides the folder). The first visit to a game shows each stage; later visits read the cache.

Without model results the viewer shows the tracking, the observed gaps and the decisions, and says that the model overlays are not loaded.

## Model results bundle

The step 4 curve and the step 5 risks come from fits that take hours, so the viewer reads them from a small file, `viewer_results_v1.npz` (3.7 MB with the step 6 outputs), instead of refitting:

```bash
uv run advantage-race viewer-export --race-summary .cache/advantage_race/race/race_summary_7c5a88a0e181628f.json
```

It needs the cached step 4 and step 5 runs and writes `.cache/advantage_race/viewer/viewer_results_v1.npz`, printing its sha256. It holds no tracking or event data, only model output:

- step 4: the 4,000 posterior draws of the primary fit's attractor and time-constant terms (intercept, openness slope and zone effects) and of the free shape's integrated rate on the 0.1 s grid. The export recomputes every zone and three openness values with the step 4 code (`closing_model.context_curves`) and stops if the viewer's curve differs by more than 0.001 ft (measured difference on the current run: 1.2e-6 ft);
- step 5: model A's per-row hazards of the 26,970 person-periods summarised over its 1,092 retained draws (mean, 2.5% and 97.5% per cause);
- the code digests of steps 4 and 5, the gate 2 outcome and label, and the episodes cache key of each game. The viewer shows the overlays of a game only if the key of the episodes it built equals the recorded one, so a change in the data or in the episode code hides them instead of misaligning them (on game 114243 all 3,781 rows matched);
- step 6, if `.cache/advantage_race/value/outputs/` exists when exporting: the delivered pass value and the per-player drive values. Rerun the export after the step 6 run to include them.

Locally the viewer finds the bundle in the cache. A deployed viewer downloads it from `ADVANTAGE_RACE_RESULTS_URL` and checks it against `ADVANTAGE_RACE_RESULTS_SHA256` (environment variables or Streamlit secrets); a file with another checksum is rejected.

## Deploy to Streamlit Community Cloud

This needs your GitHub and Streamlit accounts; nothing below has been run.

1. Merge the viewer into the branch you want to deploy and push it.
2. Export the bundle (above) and publish it where it can be downloaded without authentication. Recommended: a GitHub release asset of the public repository, which keeps model output out of the git history:
   ```bash
   gh release create viewer-results-v1 .cache/advantage_race/viewer/viewer_results_v1.npz --title "Viewer results v1" --notes "Step 4 and step 5 model output for the viewer (no tracking data)."
   ```
   The download URL is `https://github.com/gerardcabot/advantage-race/releases/download/viewer-results-v1/viewer_results_v1.npz`. Committing the 3.7 MB file to the repository would also work; that is your call.
3. Go to https://share.streamlit.io, sign in with GitHub, and choose **Create app** → **Deploy a public app from GitHub**. Repository `gerardcabot/advantage-race`, the branch from step 1, main file path `viewer/streamlit_app.py`.
4. Open **Advanced settings**: choose Python 3.13 (the version the viewer was tested with) and paste the secrets:
   ```toml
   ADVANTAGE_RACE_RESULTS_URL = "https://github.com/gerardcabot/advantage-race/releases/download/viewer-results-v1/viewer_results_v1.npz"
   ADVANTAGE_RACE_RESULTS_SHA256 = "<the sha256 printed by viewer-export>"
   ```
5. Deploy. The platform installs `viewer/requirements.txt` (it reads the dependency file next to the entry point before the repository root, so the root `uv.lock` with JAX and NumPyro is not installed); the entry point puts `src/` on the import path, so the package is not installed either. The first visit downloads and builds the selected game.
6. Open the app, pick a catch and check that the court, the gap chart with the dashed step 4 curve and the step 5 risk chart appear. Put the app URL in the README.

`viewer/requirements.txt` pins the versions the viewer was tested with; `pyproject.toml` has the same packages as the optional group `viewer`, and a test checks that the two lists agree.

## Does it fit the free tier?

Streamlit's documentation lists, for Community Cloud, "CPU: 0.078 cores minimum, 2 cores maximum", "Memory: 690MB minimum, 2.7GBs maximum" and "Storage: No minimum, 50GB maximum", approximate as of February 2024 (https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app, read 2026-12-08). Apps without traffic for 12 hours go to sleep; the first visit wakes them.

Measured locally (macOS, Python 3.13, the machine under a load average of about 11 from other work) with Streamlit's headless app test on an empty cache:

- first load of one game (game list, 40 MB download with sha256 check, smoothing and episodes): 25 s; switching catches afterwards: 0.3 s;
- peak memory: 0.36 GB for the app process and 0.95 GB for the build process, which runs alone and exits; one cold build measured on its own peaked at 1.15 GB;
- disk: about 110 MB per game, so about 1.1 GB for all ten.

So one game at a time fits the 2.7 GB memory limit with room, and all ten games fit the storage limit. The viewer keeps at most three games in memory and builds one game at a time. On the platform's smaller CPU share the first load of a game will be slower than 25 s; that was not measured. The platform's disk is not permanent: after a reboot the games are downloaded and built again on first use.

## Court drawing

Dimensions of the FIBA court (28 m by 15 m; basket 1.575 m from the end line; three-point arc of 6.75 m and lines 0.90 m from the side lines; key 4.90 m wide to the free-throw line at 5.80 m; circles of 1.80 m; no-charge semicircle of 1.25 m), from the Western Australian government's sports dimensions guide, which cites FIBA's Official Basketball Rules (https://cits.wa.gov.au/sport-and-recreation/sports-dimensions-guide/basketball, read 2026-12-08). They are used only to draw the lines; positions are SkillCorner's, in feet from the centre of the court (D2). The basket position this gives, 40.76 ft from the centre, is within 0.01 ft of the hoop fitted from the shots' `distance` field (`orientation.estimate_hoop`: x = -40.75 ft in game 114243, checked on that game only).

## Reading the charts with care

- The step 4 curve is the expected closing path of a catch with the same gap at the catch (and zone, if selected). It is not fitted to the catch shown, and it starts at the observed gap, which carries measurement error.
- The step 5 risks are in-sample. The gate 2 gain of model A over model B comes mostly from shots (`docs/race_results.md`).
- The time axis of the charts is the step 4 and 5 keyframe grid, starting at the first keyframe interval after the catch; the court slider shows time from the catch frame. They can differ by less than one keyframe (0.1 s).
- `other` groups isolations, posts, fouls drawn, turnovers and touch ends, as in step 3.
