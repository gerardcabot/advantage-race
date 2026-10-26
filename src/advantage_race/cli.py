from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from advantage_race.acquisition import (
    DEFAULT_BACKOFF_S,
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_TIMEOUT_S,
    HttpTransport,
    NetworkPolicy,
    acquire_games,
    list_game_ids,
)
from advantage_race.loaders import load_events, load_game_data, load_tracking
from advantage_race.orientation import (
    agreement_with_possessions,
    estimate_attacking_directions,
    estimate_hoop,
)
from advantage_race.paths import DEFAULT_CACHE_DIR
from advantage_race.sync import (
    classify_residuals,
    oriented_shooter_errors,
    residual_band,
    sync_report,
    validation_failures,
)


def build_parser() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    shared.add_argument("--clone-dir", type=Path, default=None)
    shared.add_argument("--seed-dir", type=Path, default=None)
    shared.add_argument("--games", type=int, nargs="+", default=None)
    shared.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="seconds per HTTP request")
    shared.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS, help="attempts per HTTP request")
    shared.add_argument("--backoff", type=float, default=DEFAULT_BACKOFF_S, help="first retry delay in seconds, doubled each retry")
    parser = argparse.ArgumentParser(prog="advantage-race")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "build", "validate-sync"):
        commands.add_parser(name, parents=[shared])
    return parser


def run(arguments: argparse.Namespace) -> int:
    transport = HttpTransport(NetworkPolicy(arguments.timeout, arguments.max_attempts, arguments.backoff))
    game_ids = arguments.games or list_game_ids(transport, arguments.clone_dir)
    acquired = acquire_games(game_ids, arguments.cache_dir, arguments.clone_dir, arguments.seed_dir, transport)
    if arguments.command == "fetch":
        return 0
    failed = False
    for game_id, paths in acquired.items():
        game_data = load_game_data(paths)
        tracking = load_tracking(paths, game_data)
        if arguments.command == "build":
            print(f"{game_id}: frames={len(tracking.frames)} player_rows={len(tracking.players)}")
            continue
        events = load_events(paths)
        shots = events["shots"]
        directions = estimate_attacking_directions(shots, tracking.players)
        hoop = estimate_hoop(shots)
        report = sync_report(shots, tracking.players, directions)
        possession_agreement = agreement_with_possessions(directions, events["possessions"])
        residuals = classify_residuals(oriented_shooter_errors(shots, tracking.players, directions), shots, hoop)
        band = "none"
        if len(residuals):
            low, high = residual_band(residuals)
            band = f"{low:.2f}-{high:.2f}"
        print(
            f"{game_id}: hoop=({hoop.x:.2f},{hoop.y:.2f}) "
            f"possessions_leftHoop_agreement={possession_agreement:.3f} {report.as_text()} "
            f"nonzero_residuals={len(residuals)} residual_event_distance_band_ft={band}"
        )
        failures = validation_failures(report, directions, possession_agreement)
        for failure in failures:
            print(f"{game_id}: FAIL {failure}", file=sys.stderr)
        failed = failed or bool(failures)
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
