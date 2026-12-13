# Figures 1 and 2: what they say and where each number comes from

Regenerate with `uv run advantage-race figures` (reads the cached step 4 and step 5 run summaries whose code digests match the current code, `26b1783202052bdf` and `9953e02215df5af3`; no fitting, no network). Each figure is written as PNG and SVG with its data table as CSV (`figure1_court_map.csv`, `figure2_race.csv`, and `figure2_values.csv` once step 6 has run).

## Change from the PLAN

The PLAN asked for a court map of the advantage half-life by zone and openness. Step 4 does not support a map of half-life differences between zones: no zone effect on the closing speed is detected (D52), so a half-life map would be a flat map that looks like a finding. Figure 1 keeps the planned quantity (half-life by zone and openness, panel b) and maps the quantity that zone does move, the attractor (panel a). The PLAN's figure 2 asked for shot, pass and drive probabilities and "advantage lost" per tenth: step 5 gives them, but "advantage lost" depends on a published threshold G* that is not estimated for ACB, so the figure shows the three thresholds side by side instead of picking one.

## Figure 1 (`figure1_court_map`)

**Claim (one sentence):** in these ten games no zone effect on how fast the closest defender closes is detected; openness at the catch changes the half-life, and the zone changes the gap the defender settles at.

Numbers and sources (all from `docs/closing_results.md`, primary `free_shape`):
- Half-life by zone at the median gap at the catch (7.1 ft): 0.54 to 0.56 s in every zone; at the 25%/75% gap quantiles (5.0 / 9.4 ft) 0.49-0.51 s and 0.60-0.63 s. Section "Court map and preceding action (primary)".
- Zone effect on the time constant: sd on the log scale 0.056 [0.004, 0.167]; all 14 zone ratios contain 1 (0.972 to 1.037). Section "Primary and alternative structure", first two tables; D52.
- Openness effect: `log_tau_openness` 0.266 [0.217, 0.314] per sd of the first gap. Same section, "parameters" line.
- Attractor at the median gap: from 3.09 [2.69, 3.47] ft (key) to 5.01 [4.73, 5.27] ft (far); zone sd of the attractor 0.562 [0.351, 0.965] ft. Court map table; D52.
- Across curve families (typical catch): attractor 2.97 to 5.00 ft, half-life 0.40 to 0.77 s. Section "Typical catch and convergence of every full-data fit"; D52. The footnote computes these ranges from the run summary.

Limitations to state next to it:
- "Not detected" is not "no effect": the data allow small zone effects (upper bound 0.167 on the log scale).
- Size and shape of the curve are not pinned down (D52, gate bullet): levels depend on the curve family; only within-family zone contrasts are shown. The primary was chosen by the pre-declared rule (only family with all fits converged), not because it predicts best (`free_damping` scores 1412.7, se 42.6, higher out of sample).
- No family passes the posterior predictive check (section "Posterior predictive check by eventual length").
- Ten games; zones with few catches (corner twos 30-31, `ra` 49) have wide intervals. Backcourt (4 catches) is in panel b but not drawn on the map.
- The zone outlines are the nearest-neighbour regions of the events' own region labels (D33), pooled over the cached games, on a 0.25 ft grid and smoothed for display (Gaussian weight per zone, sd 1 ft, largest weight wins; each zone is filled as the vector contour where its weight equals the largest other weight, so the borders are smooth curves, not grid cells); the provider publishes no geometric zone definition, so the borders are approximate. They are a drawing aid, not court markings.

Drawing (figure 1):
- Court lines are FIBA's (`research/court_dimensions_fiba.md`: Official Basketball Rules 2024 Art. 2; backboard and ring from Basketball Equipment 2026, the 2024 equipment file was unreachable). The FIBA basket (1.575 m from the endline) lands at x = -40.76 ft in the data frame, against -40.75 ft estimated from the shots (D8).
- Orientation: basket at the bottom, the usual shot-chart view from above, so the half court reads as a top-down map. Seen from above with the attacker facing the basket, the attacker's left (positive y in the data, the provider's "left" zones) is on the right of the picture; the map carries no zone names, so this matters only when matching it to the CSV.
- `far` (beyond the three-point zones up to the centre line) is grey with its values written in its label, so the colour scale covers the zones inside the three-point area; far's attractor (5.0 ft) is the largest.
- Panel b is a slope chart: one line per zone (14, backcourt included) through the half-life at the three openness levels, and a band spanning all their 95% intervals. Per-zone values with intervals are in `figure1_court_map.csv`.

Proposed caption: *Figure 1. How fast the closest defender closes and where he settles, by zone (ten ACB games, 2,858 catches). (a) Fill: gap the defender closes to (attractor, ft); label: half-life of the closing (s), both at the median gap at the catch. (b) Half-life at three openness levels, one line per zone; band: span of the zones' 95% intervals. Zone shifts where the defender settles; no zone effect on the speed of closing is detected, while a more open catch closes more slowly. Levels depend on the curve family; zone differences are within the primary family.*

## Figure 2 (`figure2_race`)

**Claim (one sentence):** after a typical open catch most of the race is decided within about 1.5 s, and how often the defender "recovers first" depends mostly on where the contested line is drawn (G*).

Numbers and sources (`docs/race_results.md`, section "First event: recovered against the five decisions", curves at the population context and median gap at the catch, to row 29, NUTS, new-game 95% intervals; the full curves are in `race/curves_7c5a88a0e181628f.json` under the cache):
- Defender recovered first by 3.0 s: 0.161 [0.115, 0.212] at G* = 3.5 ft, 0.246 [0.183, 0.316] at 4 ft, 0.650 [0.550, 0.728] at 6 ft (third value of each `first_event` line).
- Shot while open by 3.0 s: 0.181 [0.108, 0.287], 0.148 [0.091, 0.222], 0.014 [0.004, 0.043] (fourth value).
- Pass while open: 0.222, 0.203, 0.107; dribble while open: 0.240, 0.226, 0.092 (fifth and seventh values).
- "Within about 1.5 s": the sum of the six medians at 1.5 s is 0.780 / 0.813 / 0.875 (G* 3.5 / 4 / 6 ft) against 0.854 / 0.865 / 0.875 at 3.0 s (computed from `figure2_race.csv`; a sum of medians, so approximate).
- G* definitions: 3.5 ft NBA.com, 4 and 6 ft Daly-Grafstein & Bornn (D56).
- Time axis: value *i* is the state after keyframe row *i*, i.e. at (i + 1) × 0.1 s (D54 row definition, `race_outputs.first_event_curves`); 0 s is added as the start.

Limitations to state next to it:
- These curves come from the first-transition illness-death model, whose covariates are measured at the catch; the gate-2 result (the time-varying gap and closing speed improve prediction, A − B +67.4, label "race signal") is about a different model and is not what this figure shows. Most of that gain is in shots (+52.1 of +67.4), and B_rec, with the receiver's own kinematics, predicts better than A (−202.6): say both if the gate is mentioned beside the figure.
- The curves are for one context (population, median gap 7.1 ft, other covariates at their means, a new game), not the average catch.
- G* is a published definition for shots, not an ACB estimate; step 6's G*_ACB is not fed back to step 5. The 6 ft panel is not "worse defence": a looser line makes recovery happen earlier.
- Probabilities are shares of all catches in that context: catches decided at or before the catch and catches still open at 3.0 s make up the rest.
- The model-free held-out check of the open state is not perfect: inside share 0.72 to 0.89 per game at G* = 3.5 ft (same section).
- Descriptive, not causal.

Proposed caption: *Figure 2. The race after an open catch (median gap at the catch 7.1 ft). Cumulative probability that the receiver has shot, passed, driven or dribbled while still open, or that the closest defender got within G* first, by time after the catch; one panel per published contested threshold G*. Bands: 95% intervals for a new game. Ten ACB games; descriptive.*

## Step 6 value layer

The right-hand panel of figure 2 shows the expected points of each option from the real step 6 run (`docs/value_results.md`, possession horizon, 95% intervals; not causal). `figures.read_value_layer` reads, from `<cache>/value/outputs/`:
- `pass_value.json`: `pv0_<horizon>` estimate and interval (PV0, constant by declaration): 1.164 [1.113, 1.210] (row "PV0-possession (delivered)");
- `drive_value.json`: `players.<horizon>.average_player.v_drive` (mean and interval, average driver): 1.178 [1.117, 1.242] (line "Average player");
- `shot_value.json`: `curves.three` / `curves.two`, `v_h` at the middle of the delivered `gaps` (the median shot gap), only when the curve has an interval: three at 5.6 ft 1.142 [0.995, 1.291], two at 2.9 ft 1.218 [1.039, 1.394] (shot value table, possession column).

The plotted values are in `figure2_values.csv`. When a file is missing the figure is drawn without that part and the footnote names it; outputs marked `synthetic` are refused. Values per tenth (combining the option values with the curves) are step 7's job and are not computed here.

## Presentation

- Race series use the Okabe-Ito palette; "other while open" is dark grey and dashed. `tests/test_figures.py` checks that every pair of series colours stays at least 10 CIELAB ΔE apart under simulated protanopia, deuteranopia and tritanopia (Machado et al. 2009, severity 1). The figure 1 fill is a single-hue sequential blue scale.
- Figure 1 zone labels are moved, after layout, to stay inside the court panel and off the ring and backboard; tests check both, and that the fill is vector shapes coloured by each zone's attractor.
- Interval levels in the labels come from the shared coverage constant, and the value panel says "not causal" only when every step 6 output it reads has `causal = false`.
- Figure 2 uses matplotlib's constrained layout with fixed space for the title, legend and footnote; tests check that nothing drawn leaves the canvas and that the legend and panels sit below the title.
