# Decisions log (step 1: repository and data layer)

Format: decision, justification, source or data evidence. Evidence numbers come from `advantage-race validate-sync` and `tests/test_integration_sync.py` run on all 10 published games (pinned commit in D11).

## D1. Frame rate, join key and timeline
- Decision: tracking and events are joined on `frameIdx` == `startFrame`/`frame`, never on row position. No frame-rate constant is hardcoded in step 1.
- Justification: events' frame counts are on the same 25 fps index as tracking `frameIdx`; dead-time rows are present so row order is not time.
- Source: `opendata-basketball/docs/PRIMER.md`, section "Frame rate, clocks and periods"; `docs/data_dictionary/tracking_data.md`, "Join key" and "Dead time". Tests: `test_join_uses_frame_idx_not_row_position`, `test_frame_idx_is_preserved_not_row_index`.

## D2. Units and origin
- Decision: all coordinates stay in feet with origin at court centre; no unit conversion.
- Source: `PRIMER.md`, section "Coordinate system and units"; `data_dictionary/README.md`, section "Markings / coordinate system".

## D3. Event frame is offence-normalised; tracking is raw (documented-vs-observed inconsistency)
- Documentation claim: `opendata-basketball/docs/data_dictionary/README.md` line 62 says the offensive hoop is at negative x for every `location` field "and is the same coordinate system used by `tracking_data`"; `PRIMER.md` line 15 says the same for `location` and `xyz`. This project does not rely on that claim for tracking.
- Observed: event `location` is offence-normalised (see evidence below), but tracking `xyz` is not: relative to events it is rotated 180 degrees (x and y negated) for 41 of the 82 (game, period, team) keys (4 or 5 of 8-10 keys per game). So the documented statement is false for tracking in these 10 games.
- Evidence that events are offence-normalised: the `shots.distance` field equals the distance from `location` to one fixed point at negative x in all 1433 located shots of the 10 games (max absolute difference <= 1e-8 ft, the scipy solver tolerance, `test_event_distance_field_is_computed_from_event_location`). Evidence that tracking needs the rotation: without orientation the median shooter error is 32-44 ft in games 114086, 114234, 114243, 179612 and 0.27-2.4 ft in the others; after orientation the median is 0.0000 ft in all 10 games; and the orientation estimated from shots agrees with the independently documented `possessions.leftHoop` flag in 1.000 of (period, team) keys in all 10 games (D5).
- Decision: treat events as the offence frame, treat tracking as raw and orient it per (game, period, team) (D4). Never assume the documented shared coordinate system.
- Source: `shots.md` fields `location`, `distance`; `sync.oriented_shooter_errors`; `advantage-race validate-sync` output.

## D4. Attacking direction estimated from shots, per (game, period, team)
- Decision: for each shot with a `location`, compare the shooter's tracking position at `startFrame` with the event location and with the position rotated 180 degrees; the (period, offTeamId) flip is the sign of the summed distance margin over its shots.
- Justification: direction is not assumed. Data evidence: 82 (game, period, team) keys over 10 games, all resolved from shots (minimum 9 shots per key), per-shot agreement with the key's vote is exactly 1.0 in every key. Weighting by margin removes the need for a distance threshold to drop ambiguous shots near half court.
- Source: `shots.md` fields `location`, `startFrame` ("release of the shot"), `shooterId`; `orientation.estimate_attacking_directions`.

## D5. Independent cross-check with `possessions.leftHoop`
- Decision: shot-derived directions are validated against `possessions.leftHoop` (offensive team shooting at the left broadcast hoop => no rotation needed). Not used to define the direction.
- Justification: tracking `xyz` x is "left to right from the camera's point of view", so the left hoop is at negative raw x. Data evidence: agreement 1.000 in all 10 games.
- Source: `data_dictionary/possessions.md` field `leftHoop`; `data_dictionary/tracking_data.md` field `xyz`; test `test_direction_agrees_with_documented_left_hoop_flag`.

## D6. Fallback by opponent when a team has no located shot in a period
- Decision: if a (period, team) has no shot with location, its flip is the negation of the opponent's flip in the same period; if the opponent is also unknown, the flip is left missing (`unresolved`) and `to_offense_frame` returns NaN there. The source of each row is recorded.
- Justification: the two teams attack opposite hoops within a period (rule of the game; also in `PRIMER.md`: offensive hoop negative x, defensive hoop positive x). Data evidence: on the 10 games the fallback is never used (all 82 keys have shots), and in every period the two teams have opposite flips (`test_direction_votes_are_unanimous_and_opponents_oppose`). Flagged: the fallback is unvalidated on real data because it never triggers.
- Source: `PRIMER.md` "Coordinate system and units"; unit test `test_opponent_fallback_when_team_has_no_located_shots`.

## D7. Direction constant within a period
- Decision: one flip per (period, team), not per possession.
- Justification: unanimity of shot votes within each (period, team) (D4) shows no within-period switch. Evidence on all 10 games: for each of the 20 team-games the flip is constant in periods 1-2 and constant and inverted in periods 3-4 (20 of 20; game 178442 has an overtime period 5 with the same flip as period 4). Example, game 114086 team 1326: True, True, False, False; team 1328: False, False, True, True.

## D8. Hoop position estimated from data
- Decision: the offensive hoop position in the event frame is fitted by least squares from shot `location` and `distance` (distance from shooter to hoop at release). It is not hardcoded.
- Justification: `PRIMER.md` gives the side (negative x) but not the coordinates, and no dataset document gives them. Data evidence: the fit gives x = -40.75, y = 0.00 in each of the 10 games with median absolute residual <= 1.6e-11 ft, i.e. `distance` is computed from `location` against one fixed hoop point. Tests assert the estimate is identical across games within the solver tolerance (`scipy.optimize.least_squares` default `xtol`, read from its signature, not a tuned value), that y is 0 within that tolerance, and that `distance` is reproduced from `location`; no prior value is hard-coded in tests.
- Source: `shots.md` fields `location`, `distance`; `orientation.estimate_hoop`.

## D9. Sync check definition and the cause of non-zero sync errors
- Decision: for each shot with a `location`, error = distance between event location and the shooter's oriented tracking position at `startFrame`. Shots whose direction is unresolved get NaN error (never an unrotated error) and are counted in `n_unresolved`. "Within predError" = error <= the shooter's `predError` at that frame.
- Justification: `predError` is documented (`tracking_data.md`, field `predError`) as the radius within which tracking is within ground truth in 90% of cases, so a share above 0.90 is the documented expectation; that 0.90 is the only test/validation threshold. Evidence: 1433 of 1433 located shots find the shooter at `startFrame`; median error exactly 0.0 ft in each game; per-game p95 0 to 0.71 ft, max 0.65 to 2.88 ft; share within predError 0.948 to 0.994 per game.
- Non-zero errors, explained: 81 of 1433 shots (5.7%; 3 to 11 per game) have a non-zero error. Errors are exactly 0.0 or at least 0.19 ft, so "non-zero" needs no tuned threshold: it is error > float64 epsilon times the largest coordinate (`sync.float_zero_tolerance`). All 81 are `shotType == jumper`; their event-location distance from the hoop is 21.59 to 22.41 ft (band edges are the observed min and max, `sync.residual_band`; tracking distance 19.50 to 24.12 ft). The residual (event minus tracking) is radial about the hoop: aggregate radial energy share 0.9990, max tangential component 0.20 ft, and every shot has radial share above 0.5 (the isotropic expectation, E[cos^2] = 1/2). The direction of the shift matches the `three` flag in 81 of 81: 75 three-pointers whose tracked position is inside the line are moved outward (+0.19 to +2.88 ft) and 6 two-pointers whose tracked position is outside are moved inward (-1.98 to -0.19 ft). 41 other jumpers with shot distance between 21.5 and 22.5 ft have zero error (their tracked position already lies on the flagged side). Conclusion: event `location` is snapped radially to the side of the 3-point line that matches the `three` flag; the dataset docs do not state this, the line geometry is not in the docs and is not asserted here, this is the observed mechanism. Tests: `test_nonzero_sync_errors_are_radial_arc_jumpers_snapped_toward_their_three_flag`, unit tests of `sync.classify_residuals`.
- A leave-one-game-out check of the band edges was tried and failed (one extreme shot in game 114243 at 21.59 ft is outside the band of the other nine games); the band is therefore reported as observed, not claimed to generalise.
- Source: `tracking_data.md` field `predError`; `shots.md`; `sync.sync_report`, `sync.classify_residuals`.

## D10. Tracking schema and cache
- Decision: long player-frame table (`frameIdx, period, teamId, side, playerId, x, y, speed, isDetected, predError`) plus a frame table (clocks, ball `x, y, z, speed, isDetected, predError`, roster counts). Dead-time frames carry no player rows and NaN ball. Cached as parquet (zstd) per game. `x, y` stay float64 (exact match with events); `speed, predError` are float32.
- Cache key: `<first 16 hex of tracking oid>_<schema version>_<game_data identity>`. Schema version is a hash of the column lists, dtypes, compression and the source of `parse_tracking`, so any parser or schema change invalidates the cache automatically; game_data identity is a hash of the home/away team ids that the parser uses to set `teamId`. Files are written to `.part` and renamed, unreadable or wrong-schema parquet is deleted and rebuilt, and stale keys are removed after a successful rebuild.
- Source: `tracking_data.md` field tables. Known property kept as documented: ball `isDetected` is delivered as float; players `z` always 0 so not stored.
- Not decided here: smoothing, treatment of extrapolated positions (step 2).

## D11. Data acquisition and verification
- Decision: the dataset is pinned to commit `4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66` of `SkillCorner/opendata-basketball` (HEAD of the local clone used for this work; verified to exist on GitHub with `gh api repos/SkillCorner/opendata-basketball/commits/<sha>`, and the raw and media URLs for it return HTTP 200). Events, game_data and `data/player_id_aliases.csv` come from a local clone (`--clone-dir`, whose git HEAD must equal the pin when it is a git checkout) or from `https://raw.githubusercontent.com/SkillCorner/opendata-basketball/<commit>/...`. Tracking comes from `https://media.githubusercontent.com/media/SkillCorner/opendata-basketball/<commit>/data/matches/<gameId>/<gameId>_tracking_data.jsonl.gz`, unless a real (non-pointer) LFS file in the clone or `--seed-dir` already matches.
- The expected sha256 and size are read from the git-lfs pointer of the same repo path (clone pointer, or the raw URL). A file that does not match is never accepted (download deleted, `ChecksumError`). Size is compared before hashing. A successful verification is recorded in `<gameId>_tracking_data.verified.json` (oid, size, mtime_ns of the file); while size and mtime match, the 38 MB file is not re-hashed. Seeded or cloned files are hard-linked (copy as fallback) to avoid duplicating data.
- Small files (events, game_data, matches index, aliases) are checked to parse (JSON, or the alias CSV columns) before being written, are written via `.part` then rename, and a cached copy that no longer parses is fetched again.
- Network: every request has a timeout and up to a limited number of attempts with exponential backoff; only transport errors, timeouts and HTTP 429/500/502/503/504 are retried, other HTTP errors fail immediately. Values are configurable (`--timeout`, `--max-attempts`, `--backoff`); defaults in D12.
- Size: one game's tracking is about 38 MB (39,842,015 bytes for game 114086); the 10 games total 360,725,256 bytes (about 361 MB), the sum of the LFS pointer sizes. The earlier "~350 MB" referred to the 10-game total and is the right order of magnitude; it is stated here per game and in total.
- Source: git-lfs pointer file format (https://github.com/git-lfs/git-lfs/blob/main/docs/spec.md); `opendata-basketball/.gitattributes` (`*.jsonl.gz` is LFS); `opendata-basketball/data/matches/*/*_tracking_data.jsonl.gz` pointers; game list from `data/matches.json` (10 games).
- Data never committed: `.gitignore` excludes `.cache/`, `data_cache/`, parquet and jsonl files.

## D12. Engineering constants
- `HASH_CHUNK_BYTES = 1 MiB` is an I/O buffer size with no analytical effect. `LFS_SPEC_HEADER` is the literal version line of the git-lfs spec. `CACHE_KEY_HEX_CHARS = 16` is the length of cache-key fragments (64 bits, collision-free for a 10-file cache).
- `DEFAULT_TIMEOUT_S = 60`, `DEFAULT_MAX_ATTEMPTS = 3`, `DEFAULT_BACKOFF_S = 2`: operational choices with no analytical effect and no external source; deliberately conservative (a 38 MB download that stalls for a minute is abandoned, at most three tries, waits of 2 s and 4 s) and overridable from the CLI. `RETRYABLE_HTTP_STATUS = {429, 500, 502, 503, 504}` are the HTTP statuses defined as rate limiting or transient server failure (RFC 6585, RFC 9110).
- Parquet compression `zstd` is a storage choice (one game is about 20 MB in parquet versus about 38 MB gzipped JSON).
- `DOCUMENTED_PRED_ERROR_COVERAGE = 0.90` comes from `tracking_data.md` field `predError`. Test constants: `LEAST_SQUARES_XTOL` is the default `xtol` of `scipy.optimize.least_squares`; `ISOTROPIC_NULL_RADIAL_SHARE = 0.5` is E[cos^2] for a uniformly random direction.

## D13. Never use event `location` as ground truth near the 3-point line
- Decision: downstream steps take positions from oriented tracking, not from event `location`. Event `location` is acceptable only for the shooter-position sync check and for orientation (where the margin is voted over all shots, D4). Near the arc (observed band 21.59-22.41 ft from the hoop, jumpers) the event location is snapped to the side of the line matching the `three` flag (D9), so a shot's location can differ from the real shooter position by up to 2.88 ft; `three` remains a valid label, the location does not.
- Evidence: D9.

## D14. Unresolved direction is missing, not "no rotation"
- Decision: a (period, team) with no shot and no resolved opponent keeps `flip` missing; `sync` gives NaN error for its shots and counts them in `n_unresolved`; `to_offense_frame` yields NaN coordinates. Previously the sync check silently treated them as not flipped.
- Justification: treating unknown as "not flipped" would produce an error that is arbitrarily large or arbitrarily accepted. Not exercised on the 10 games (no unresolved keys, D6); covered by `test_unresolved_direction_gives_nan_error_not_unflipped_error`.

## D15. Strictness of joins and lookups
- Decision: `orientation.shooter_positions` raises `DuplicateShooterFrameError` when two located shots share a (startFrame, shooter) or tracking has several rows for a (frame, player) of a shot, instead of letting the merge fail opaquely or dropping data. `to_offense_frame` raises `MissingDirectionError` when the table has a period with no row for the requested team in `directions`; unresolved rows (present, flip missing) give NaN, not an error.
- Justification: a missing direction is a pipeline error, not a data value. On the 10 games neither error occurs (integration tests build the offence frame for every team and all frame periods).

## D16. `validate-sync` pass/fail
- Decision: `advantage-race validate-sync` exits 1 and prints `FAIL` lines to stderr if, for any game: a located shot has no tracking row at `startFrame`; any direction is unresolved; the share within `predError` is below the documented 0.90; or the agreement with `possessions.leftHoop` is not 1.0 (or is undefined).
- Justification: the first three follow D4, D9 and the `predError` definition. The fourth: shot-derived direction and `leftHoop` are two independent estimates of the same binary quantity (D5), so any disagreement means one of them is wrong; observed 1.000 in all 10 games. Exits 0 on all 10 games.

## D17. Player id aliases
- Decision: `data/player_id_aliases.csv` (fetched with the pinned dataset, validated for its `player_id` and `canonical_player_id` columns) is loaded by `aliases.load_player_aliases` and applied in the loaders: tracking `playerId`, `game_data` player ids, and every player-id column of the event tables (`aliases.PLAYER_ID_COLUMNS`, plus the list columns `offPlayerIds` and `defPlayerIds`) are mapped to the canonical id. Loaders require the alias table (`FileNotFoundError` if missing) rather than silently skipping it.
- Justification: `docs/KNOWN_ISSUES.md` ("Player identity"): 9 players appear under two ids across games and the CSV maps every affected id to one canonical id. Evidence in the 10 games: ids 446 and 59237 (game 179612) and 59094 (game 114169) are non-canonical and occur in many event tables; the column list was enumerated from every `*Id`/`*Ids` field of the 20 event families in the 10 games. Test: `test_aliases_are_canonical_everywhere`.

## Flags (not justified or unverified)
- The plan's phrase "cistella (+/-40,75, 0) segons PRIMER" is not in PRIMER; D8 derives it from data instead.
- D6 fallback never exercised on real data.
- Release-frame uncertainty (prior probe, not re-verified here: 23% of shots change defender distance by >= 1.5 ft within +/-3 frames) is not handled in step 1; the sync check only shows the shooter position equals the event location at `startFrame`.
- D9 mechanism (radial snap to the `three` side of the line) is observed and reproduced in code, but the dataset does not document it and the line geometry is not asserted.
- The documented shared coordinate system for tracking and events is contradicted by the data (D3).
