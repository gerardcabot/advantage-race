# Decisions log (step 1: repository and data layer)

Format: decision, justification, source or data evidence. Evidence numbers come from `advantage-race validate-sync` and `tests/test_integration_sync.py` run on the 10 published games.

## D1. Frame rate, join key and timeline
- Decision: tracking and events are joined on `frameIdx` == `startFrame`/`frame`, never on row position. No frame-rate constant is hardcoded in step 1.
- Justification: events' frame counts are on the same 25 fps index as tracking `frameIdx`; dead-time rows are present so row order is not time.
- Source: `opendata-basketball/docs/PRIMER.md`, section "Frame rate, clocks and periods"; `docs/data_dictionary/tracking_data.md`, "Join key" and "Dead time". Tests: `test_join_uses_frame_idx_not_row_position`, `test_frame_idx_is_preserved_not_row_index`.

## D2. Units and origin
- Decision: all coordinates stay in feet with origin at court centre; no unit conversion.
- Source: `PRIMER.md`, section "Coordinate system and units"; `data_dictionary/README.md`, section "Markings / coordinate system".

## D3. Event frame is offence-normalised; tracking is raw
- Decision: event `location` fields are treated as offence-normalised (offensive hoop at negative x, left of attacking team is positive y). Tracking is treated as a raw broadcast frame that must be rotated 180 degrees (x and y negated) for some (period, team) combinations.
- Justification: `PRIMER.md` states the offensive hoop for a given event is on the negative x side. Data evidence: without orientation the median shooter error is 32-44 ft in games 114086, 114234, 114243, 179612 and 0.27-2.4 ft in the others; after orientation the median is 0.0000 ft in all 10 games.
- Source: `PRIMER.md` "Coordinate system and units"; `data_dictionary/README.md` "Markings / coordinate system"; `sync.oriented_shooter_errors`.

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
- Justification: unanimity of shot votes within each (period, team) (D4) shows no within-period switch in the 10 games. Evidence that teams change baskets at half time: in all games a team's flip is constant in periods 1-2 and inverted in periods 3-4 (checked on the first 4 games printed; periods 1-2 vs 3-4 pattern, e.g. game 114086 True,True,False,False).

## D8. Hoop position estimated from data
- Decision: the offensive hoop position in the event frame is fitted by least squares from shot `location` and `distance` (distance from shooter to hoop at release). It is not hardcoded.
- Justification: `PRIMER.md` gives the side (negative x) but not the coordinates; the plan's (-40.75, 0) value is not in the dataset docs. Data evidence: fit gives x = -40.75, y = 0.00 (to two decimals) in each of the 10 games, median absolute residual reported in `Hoop.median_abs_residual`. The integration test compares to the prior probe value with tolerance 0.05 ft only as a regression check.
- Source: `shots.md` fields `location`, `distance`; `orientation.estimate_hoop`.

## D9. Sync check definition
- Decision: for each shot with a `location`, error = distance between event location and the shooter's oriented tracking position at `startFrame`. "Within predError" = error <= the shooter's `predError` at that frame.
- Justification: `predError` is documented as the radius within which the tracking is inside ground truth in 90% of cases, so a share well above 0.90 is the documented expectation. Test threshold is that documented 0.90. Evidence: 1433 of 1433 located shots find the shooter at `startFrame` (prior probe: 1,433); median error 0.0000 ft in each game; per-game p95 0 to 0.71 ft, max 0.65 to 2.88 ft; share within predError 0.948 to 0.994 per game.
- Source: `tracking_data.md` field `predError`; `shots.md`; `sync.sync_report`.

## D10. Tracking schema and cache
- Decision: long player-frame table (`frameIdx, period, teamId, side, playerId, x, y, speed, isDetected, predError`) plus a frame table (clocks, ball `x, y, z, speed, isDetected, predError`, roster counts). Dead-time frames carry no player rows and NaN ball. Cached as parquet (zstd) per game, keyed by the first 16 hex chars of the tracking oid, so a different file never reuses a stale cache. `x, y` stay float64 (exact match with events); `speed, predError` are float32.
- Source: `tracking_data.md` field tables. Known property kept as documented: ball `isDetected` is delivered as float; players `z` always 0 so not stored.
- Not decided here: smoothing, treatment of extrapolated positions (step 2).

## D11. Data acquisition and verification
- Decision: events and game_data come from a local clone (`--clone-dir`) or `https://raw.githubusercontent.com/SkillCorner/opendata-basketball/main/...`. Tracking comes from `https://media.githubusercontent.com/media/SkillCorner/opendata-basketball/main/data/matches/<gameId>/<gameId>_tracking_data.jsonl.gz`. The expected sha256 and size are read from the git-lfs pointer of the same repo path (local clone pointer, or the raw URL). A file that does not match is never accepted (download is deleted and `ChecksumError` raised). Seeding from a local directory (`--seed-dir`, files `<id>.jsonl.gz` or `<id>_tracking_data.jsonl.gz`) is accepted only if it matches the pointer, and is hard-linked (copy as fallback) to avoid duplicating ~350 MB.
- Source: task specification; git-lfs pointer file format (https://github.com/git-lfs/git-lfs/blob/main/docs/spec.md); `opendata-basketball/.gitattributes` (`*.jsonl.gz` is LFS); `opendata-basketball/data/matches/*/*_tracking_data.jsonl.gz` pointers. The game list is read from `data/matches.json` (10 games).
- Data never committed: `.gitignore` excludes `.cache/`, `data_cache/`, parquet and jsonl files.

## D12. Engineering constants
- `HASH_CHUNK_BYTES = 1 MiB` is an I/O buffer size with no analytical effect. `LFS_SPEC_HEADER` is the literal version line of the git-lfs spec.
- Parquet compression `zstd` is a storage choice (one game is about 20 MB in parquet versus about 38 MB gzipped JSON).

## Flags (not justified or unverified)
- The plan's phrase "cistella (+/-40,75, 0) segons PRIMER" is not in PRIMER; D8 derives it from data instead.
- D6 fallback never exercised on real data.
- Release-frame uncertainty (prior probe: 23% of shots change defender distance by >= 1.5 ft within +/-3 frames) is not handled in step 1; the sync check only shows the shooter position equals the event location at `startFrame`.
- 81 of 1433 shots (5.7%) have a non-zero sync error (> 0.01 ft; median 0.70 ft, max 2.88 ft); 95% of those are at frames where the shooter is detected, so it is not simply extrapolation. Cause unexplained (candidate: event location taken from a neighbouring frame); left for step 2/3 where the release frame is refined.
