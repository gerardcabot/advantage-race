from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpyro

from advantage_race.acquisition import (
    HttpTransport,
    NetworkPolicy,
    RetryPolicy,
    acquire_games,
    list_game_ids,
)
from advantage_race.aliases import load_player_aliases
from advantage_race.closing_data import CLOSEST, GAP_DEFINITIONS
from advantage_race.closing_model import SHAPES, SamplerSettings
from advantage_race.closing_report import ClosingConfig, closing_curve, load_games, results_markdown
from advantage_race.episode_report import format_quality, game_quality
from advantage_race.episode_store import load_game_episodes
from advantage_race.io_utils import write_text_atomic
from advantage_race.loaders import load_events, load_game_data, load_tracking
from advantage_race.orientation import (
    agreement_with_possessions,
    estimate_attacking_directions,
    estimate_hoop,
)
from advantage_race.paths import DEFAULT_CACHE_DIR
from advantage_race.race_data import THRESHOLDS_FT
from advantage_race.race_markdown import results_markdown as race_results_markdown
from advantage_race.race_report import MAP_THREADS, NUTS_CORES_PER_FIT, STAGES, RaceConfig, load_race_data, race
from advantage_race.robust_markdown import OFFICIAL_RESULTS_FILE
from advantage_race.robust_markdown import results_markdown as robust_results_markdown
from advantage_race.robust_report import PHASES, RobustConfig, robustness
from advantage_race.robust_tasks import synthetic_data
from advantage_race.smoothing import load_smoothed_tracking
from advantage_race.smoothing_report import GameReport, format_report, game_report
from advantage_race.sync import (
    classify_residuals,
    oriented_shooter_errors,
    residual_band,
    sync_report,
    validation_failures,
)

DEFAULT_CHAINS = 4
DEFAULT_WARMUP = 1000
DEFAULT_DRAWS = 1000
DEFAULT_TARGET_ACCEPT = 0.95
DEFAULT_MAX_TARGET_ACCEPT = 0.99
DEFAULT_MAX_DRAWS = 20000
DEFAULT_ROBUST_WORKERS = 2


def build_parser() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    shared.add_argument("--clone-dir", type=Path, default=None)
    shared.add_argument("--seed-dir", type=Path, default=None)
    shared.add_argument("--games", type=int, nargs="+", default=None)
    shared.add_argument("--timeout", type=float, default=None, help="seconds per blocking socket operation; default: no timeout")
    shared.add_argument(
        "--max-attempts", type=int, default=None, help="attempts per HTTP request; requires --backoff; default: one attempt"
    )
    shared.add_argument(
        "--backoff",
        type=float,
        default=None,
        help="seconds to wait between attempts when the server sends no Retry-After; requires --max-attempts",
    )
    parser = argparse.ArgumentParser(prog="advantage-race")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "build", "validate-sync", "smoothing-report", "episodes"):
        commands.add_parser(name, parents=[shared])
    closing = commands.add_parser("closing-curve", parents=[shared])
    closing.add_argument("--gap", choices=GAP_DEFINITIONS, default=CLOSEST)
    closing.add_argument("--chains", type=int, default=DEFAULT_CHAINS)
    closing.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    closing.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    closing.add_argument("--max-draws", type=int, default=DEFAULT_MAX_DRAWS)
    closing.add_argument("--target-accept", type=float, default=DEFAULT_TARGET_ACCEPT)
    closing.add_argument("--max-target-accept", type=float, default=DEFAULT_MAX_TARGET_ACCEPT)
    closing.add_argument("--shapes", nargs="+", choices=SHAPES, default=list(SHAPES))
    closing.add_argument("--logo-workers", type=int, default=max(1, (os.cpu_count() or 1) // DEFAULT_CHAINS))
    closing.add_argument("--seed", type=int, default=0)
    closing.add_argument("--no-logo", action="store_true")
    closing.add_argument("--no-sensitivity", action="store_true")
    closing.add_argument("--results-file", type=Path, default=None, help="also write the generated results report (Markdown) here")
    racing = commands.add_parser("race", parents=[shared])
    racing.add_argument("--chains", type=int, default=DEFAULT_CHAINS)
    racing.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    racing.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    racing.add_argument("--max-draws", type=int, default=DEFAULT_MAX_DRAWS)
    racing.add_argument("--target-accept", type=float, default=DEFAULT_TARGET_ACCEPT)
    racing.add_argument("--max-target-accept", type=float, default=DEFAULT_MAX_TARGET_ACCEPT)
    racing.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) // NUTS_CORES_PER_FIT), help="NUTS fits in parallel")
    racing.add_argument("--map-workers", type=int, default=max(1, (os.cpu_count() or 1) // MAP_THREADS), help="MAP processes in parallel")
    racing.add_argument("--seed", type=int, default=0)
    racing.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    racing.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=list(THRESHOLDS_FT),
        help="G* grid in feet for the first-event analysis; default: the three sourced definitions (design §4.3)",
    )
    racing.add_argument("--results-file", type=Path, default=None, help="also write the generated results report (Markdown) here")
    racing.add_argument(
        "--from-summary", type=Path, default=None, help="render the report from this cached run summary (JSON) without running anything"
    )
    robust = commands.add_parser("robustness", parents=[shared])
    robust.add_argument("--chains", type=int, default=DEFAULT_CHAINS)
    robust.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    robust.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    robust.add_argument("--max-draws", type=int, default=DEFAULT_MAX_DRAWS)
    robust.add_argument("--target-accept", type=float, default=DEFAULT_TARGET_ACCEPT)
    robust.add_argument("--max-target-accept", type=float, default=DEFAULT_MAX_TARGET_ACCEPT)
    robust.add_argument("--workers", type=int, default=DEFAULT_ROBUST_WORKERS, help="NUTS fits in parallel, one process per fit")
    robust.add_argument("--seed", type=int, default=0)
    robust.add_argument(
        "--stages", nargs="+", choices=PHASES, default=list(PHASES), help="phases of design §9 to run; others are only read"
    )
    robust.add_argument("--synthetic", action="store_true", help="run on a small simulated data set (no real data, no real fit)")
    robust.add_argument("--force-select", action="store_true", help="allow --select to contradict a completed Q1 selection")
    robust.add_argument("--select", choices=("R0", "R1", "R2"), default=None, help="override the Q1 selection used by the T4-c repeat")
    robust.add_argument("--results-file", type=Path, default=None, help="also write the generated results report (Markdown) here")
    return parser


def robust_config(arguments: argparse.Namespace) -> RobustConfig:
    settings = SamplerSettings(
        arguments.chains,
        arguments.warmup,
        arguments.draws,
        arguments.seed,
        arguments.target_accept,
        arguments.max_draws,
        arguments.max_target_accept,
    )
    return RobustConfig(
        settings=settings,
        workers=arguments.workers,
        phases=tuple(arguments.stages),
        selected=arguments.select,
        force_select=arguments.force_select,
    )


def is_official_results_file(path: Path) -> bool:
    return path.name == OFFICIAL_RESULTS_FILE.name and path.resolve().parent.name == OFFICIAL_RESULTS_FILE.parent.name


def run_robustness(arguments: argparse.Namespace) -> int:
    if arguments.synthetic and arguments.results_file is not None and is_official_results_file(arguments.results_file):
        print(f"refusing to write a synthetic rehearsal to {OFFICIAL_RESULTS_FILE}; choose another --results-file", flush=True)
        return 2
    numpyro.set_host_device_count(arguments.chains)
    config = robust_config(arguments)
    if arguments.synthetic:
        data = synthetic_data(arguments.seed)
    else:
        from advantage_race.robust_real import build_real_data

        transport = HttpTransport(network_policy(arguments))
        game_ids = arguments.games or list_game_ids(transport, arguments.clone_dir)
        acquired = acquire_games(game_ids, arguments.cache_dir, arguments.clone_dir, arguments.seed_dir, transport)
        aliases = load_player_aliases(next(iter(acquired.values()))) if acquired else {}
        games = load_games(arguments.cache_dir, list(acquired), aliases)
        data = build_real_data(arguments.cache_dir, games, aliases, config.settings, config.workers)
    summary_dir = arguments.cache_dir / ("closing" if not arguments.synthetic else "robust_synthetic") / "robust"

    def write(summary: Mapping[str, Any]) -> None:
        write_text_atomic(summary_dir / f"robust_summary_{summary['run_key']}.json", json.dumps(summary, indent=1, default=str))
        if arguments.results_file is not None:
            write_text_atomic(arguments.results_file, robust_results_markdown(summary))

    summary = robustness(arguments.cache_dir, data, config, lambda message: print(message, flush=True), write)
    print(robust_results_markdown(summary))
    return 0


def closing_config(arguments: argparse.Namespace) -> ClosingConfig:
    settings = SamplerSettings(
        arguments.chains,
        arguments.warmup,
        arguments.draws,
        arguments.seed,
        arguments.target_accept,
        arguments.max_draws,
        arguments.max_target_accept,
    )
    return ClosingConfig(
        gap=arguments.gap,
        settings=settings,
        shapes=tuple(arguments.shapes),
        logo_workers=arguments.logo_workers,
        run_logo=not arguments.no_logo,
        run_sensitivity=not arguments.no_sensitivity,
    )


def race_config(arguments: argparse.Namespace) -> RaceConfig:
    settings = SamplerSettings(
        arguments.chains,
        arguments.warmup,
        arguments.draws,
        arguments.seed,
        arguments.target_accept,
        arguments.max_draws,
        arguments.max_target_accept,
    )
    return RaceConfig(
        settings=settings,
        workers=arguments.workers,
        map_workers=arguments.map_workers,
        stages=tuple(arguments.stages),
        thresholds=tuple(arguments.thresholds),
    )


def render_race_summary(source: Path, results_file: Path | None) -> int:
    report = race_results_markdown(json.loads(source.read_text()))
    print(report)
    if results_file is not None:
        write_text_atomic(results_file, report)
    return 0


def network_policy(arguments: argparse.Namespace) -> NetworkPolicy:
    if (arguments.max_attempts is None) != (arguments.backoff is None):
        raise SystemExit("--max-attempts and --backoff must be given together")
    retry = None if arguments.max_attempts is None else RetryPolicy(arguments.max_attempts, arguments.backoff)
    return NetworkPolicy(arguments.timeout, retry)


def run(arguments: argparse.Namespace) -> int:
    if arguments.command == "robustness":
        return run_robustness(arguments)
    if arguments.command == "race" and arguments.from_summary is not None:
        return render_race_summary(arguments.from_summary, arguments.results_file)
    transport = HttpTransport(network_policy(arguments))
    game_ids = arguments.games or list_game_ids(transport, arguments.clone_dir)
    acquired = acquire_games(game_ids, arguments.cache_dir, arguments.clone_dir, arguments.seed_dir, transport)
    if arguments.command == "fetch":
        return 0
    failed = False
    reports: list[GameReport] = []
    quality: list[dict[str, object]] = []
    aliases = load_player_aliases(next(iter(acquired.values()))) if acquired else {}
    if arguments.command == "closing-curve":
        numpyro.set_host_device_count(arguments.chains)
        games = load_games(arguments.cache_dir, list(acquired), aliases)
        summary = closing_curve(arguments.cache_dir, games, aliases, closing_config(arguments), lambda message: print(message, flush=True))
        report = results_markdown(summary)
        print(report)
        if arguments.results_file is not None:
            write_text_atomic(arguments.results_file, report)
        return 0
    if arguments.command == "race":
        numpyro.set_host_device_count(arguments.chains)
        games = load_games(arguments.cache_dir, list(acquired), aliases)
        data = load_race_data(arguments.cache_dir, games, aliases)
        summary = race(arguments.cache_dir, data, race_config(arguments), lambda message: print(message, flush=True))
        report = race_results_markdown(summary)
        print(report)
        if arguments.results_file is not None:
            write_text_atomic(arguments.results_file, report)
        return 0
    for game_id, paths in acquired.items():
        game_data = load_game_data(paths, aliases)
        tracking = load_tracking(paths, game_data, aliases)
        if arguments.command == "build":
            smoothed = load_smoothed_tracking(paths, game_data, aliases)
            print(
                f"{game_id}: frames={len(tracking.frames)} player_rows={len(tracking.players)} "
                f"keyframe_rate={smoothed.source_rate_hz:g}Hz cutoff={smoothed.cutoff_hz:g}Hz "
                f"glitch_frames={smoothed.players['glitch'].mean():.4f}"
            )
            continue
        events = load_events(paths, aliases)
        if arguments.command == "episodes":
            quality.append(game_quality(game_id, load_game_episodes(paths, game_data, aliases), events))
            continue
        if arguments.command == "smoothing-report":
            reports.append(game_report(game_id, tracking, events, load_smoothed_tracking(paths, game_data, aliases)))
            continue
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
    if reports:
        print(format_report(reports))
    if quality:
        print(format_quality(quality))
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
