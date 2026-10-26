from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from advantage_race.acquisition import acquire_games, list_game_ids
from advantage_race.loaders import load_events, load_game_data, load_tracking
from advantage_race.orientation import (
    agreement_with_possessions,
    estimate_attacking_directions,
    estimate_hoop,
)
from advantage_race.paths import DEFAULT_CACHE_DIR
from advantage_race.sync import sync_report


def build_parser() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    shared.add_argument("--clone-dir", type=Path, default=None)
    shared.add_argument("--seed-dir", type=Path, default=None)
    shared.add_argument("--games", type=int, nargs="+", default=None)
    parser = argparse.ArgumentParser(prog="advantage-race")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "build", "validate-sync"):
        commands.add_parser(name, parents=[shared])
    return parser


def run(arguments: argparse.Namespace) -> int:
    game_ids = arguments.games or list_game_ids(clone_dir=arguments.clone_dir)
    acquired = acquire_games(game_ids, arguments.cache_dir, arguments.clone_dir, arguments.seed_dir)
    if arguments.command == "fetch":
        return 0
    for game_id, paths in acquired.items():
        game_data = load_game_data(paths)
        tracking = load_tracking(paths, game_data)
        if arguments.command == "build":
            print(f"{game_id}: frames={len(tracking.frames)} player_rows={len(tracking.players)}")
            continue
        events = load_events(paths)
        directions = estimate_attacking_directions(events["shots"], tracking.players)
        hoop = estimate_hoop(events["shots"])
        report = sync_report(events["shots"], tracking.players, directions)
        possession_agreement = agreement_with_possessions(directions, events["possessions"])
        print(
            f"{game_id}: hoop=({hoop.x:.2f},{hoop.y:.2f}) "
            f"possessions_leftHoop_agreement={possession_agreement:.3f} {report.as_text()}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
